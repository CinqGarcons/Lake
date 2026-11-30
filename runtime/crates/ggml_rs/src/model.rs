//! Loading the weights for one contiguous range of transformer layers (MIS `load`).

use std::ffi::CString;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;

use anyhow::{Context as _, Result, bail, ensure};

use crate::backend::{Backend, Buffer, Context};
use crate::ffi;
use crate::gguf::GgufFile;

/// Model hyperparameters read from the GGUF metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct Hparams {
    /// Width of the hidden state (2048 for SmolLM2-1.7B).
    pub n_embd: u32,
    /// Number of transformer layers in the whole model.
    pub n_layer: u32,
    /// Number of attention (query) heads.
    pub n_head: u32,
    /// Number of key/value heads (fewer than `n_head` when the model uses grouped-query attention).
    pub n_head_kv: u32,
    /// Hidden width of the feed-forward block.
    pub n_ff: u32,
    /// Number of tokens in the vocabulary.
    pub n_vocab: u32,
    /// Context length the model was trained with.
    pub n_ctx_train: u32,
    /// RoPE base frequency.
    pub rope_freq_base: f32,
    /// Epsilon used by RMS normalisation.
    pub rms_eps: f32,
}

impl Hparams {
    fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let arch = gguf.get_str("general.architecture")?;
        ensure!(
            arch == "llama",
            "unsupported model architecture {arch:?} (only llama)"
        );
        let key = |k: &str| format!("{arch}.{k}");
        let n_vocab = match gguf.get_u32(&key("vocab_size")) {
            Ok(n) => n,
            // Older files don't store vocab_size; the embedding table has one row per token.
            Err(_) => u32::try_from(gguf.tensor_info("token_embd.weight")?.ne[1])?,
        };
        Ok(Self {
            n_embd: gguf.get_u32(&key("embedding_length"))?,
            n_layer: gguf.get_u32(&key("block_count"))?,
            n_head: gguf.get_u32(&key("attention.head_count"))?,
            n_head_kv: gguf.get_u32(&key("attention.head_count_kv"))?,
            n_ff: gguf.get_u32(&key("feed_forward_length"))?,
            n_vocab,
            n_ctx_train: gguf.get_u32(&key("context_length"))?,
            rope_freq_base: gguf.get_f32(&key("rope.freq_base"))?,
            rms_eps: gguf.get_f32(&key("attention.layer_norm_rms_epsilon"))?,
        })
    }

    /// Size of one attention head.
    #[inline]
    pub fn head_dim(&self) -> u32 {
        self.n_embd / self.n_head
    }

    /// Width of the keys and values for one token (all KV heads together).
    #[inline]
    pub fn n_embd_kv(&self) -> u32 {
        self.head_dim() * self.n_head_kv
    }

    /// Number of partition units (SRS S.9): the embedding, every transformer layer, and the output
    /// head. 26 for SmolLM2-1.7B's 24 layers.
    #[inline]
    pub fn n_units(&self) -> u32 {
        self.n_layer + 2
    }
}

/// The GGUF block numbers (`blk.N`) of the transformer layers inside partition units
/// `first..=last` of a model with `n_units` units.
///
/// Partition units are numbered as in SRS S.9: unit 1 is the embedding, units 2 to `n_units - 1`
/// are the transformer layers, and unit `n_units` is the output head. GGUF numbers the layers from
/// 0, so unit 2 is `blk.0` and unit `u` is `blk.{u - 2}`. A node holding only the embedding or
/// only the output head has no layers, and gets an empty range.
pub(crate) fn blk_range(first: u32, last: u32, n_units: u32) -> Range<u32> {
    let start = first.max(2) - 2;
    let end = last.min(n_units - 1).saturating_sub(1);
    start..end.max(start)
}

/// The names of the GGUF tensors a node holding partition units `first..=last` of a model with
/// `n_units` units needs.
///
/// Unit 1 needs the token embedding table, each transformer layer its 9 weights, and unit
/// `n_units` the output norm and the output head. SmolLM2 has no separate `output.weight`: it reuses
/// the embedding table as the output head, so a node holding both ends loads it once.
pub(crate) fn tensor_names(first: u32, last: u32, n_units: u32) -> Vec<String> {
    let mut names = Vec::new();
    if first == 1 || last == n_units {
        names.push("token_embd.weight".to_owned());
    }
    for i in blk_range(first, last, n_units) {
        for t in LAYER_TENSORS {
            names.push(format!("blk.{i}.{t}.weight"));
        }
    }
    if last == n_units {
        names.push("output_norm.weight".to_owned());
    }
    names
}

const LAYER_TENSORS: [&str; 9] = [
    "attn_norm",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_norm",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// Pointers to one layer's weights. They point into [`Model`]'s context, so they're only valid
/// while the `Model` is alive; that's why this type never leaves the crate.
pub(crate) struct LayerWeights {
    pub attn_norm: *mut ffi::ggml_tensor,
    pub wq: *mut ffi::ggml_tensor,
    pub wk: *mut ffi::ggml_tensor,
    pub wv: *mut ffi::ggml_tensor,
    pub wo: *mut ffi::ggml_tensor,
    pub ffn_norm: *mut ffi::ggml_tensor,
    pub w_gate: *mut ffi::ggml_tensor,
    pub w_up: *mut ffi::ggml_tensor,
    pub w_down: *mut ffi::ggml_tensor,
}

/// The weights for partition units `first..=last` of a model, loaded into a ggml backend and ready
/// to run.
pub struct Model {
    pub(crate) hparams: Hparams,
    pub(crate) first: u32,
    pub(crate) last: u32,
    /// Token embedding table (first node) / output head (last node).
    pub(crate) tok_embd: Option<*mut ffi::ggml_tensor>,
    /// Final RMS norm weight (last node only).
    pub(crate) output_norm: Option<*mut ffi::ggml_tensor>,
    pub(crate) layers: Vec<LayerWeights>,
    loaded: Vec<String>,
    // Rust drops fields in the order they're declared: the weight memory and the tensor
    // descriptions go first, then the backend they belong to.
    weights_buf: Buffer,
    _ctx: Context,
    pub(crate) backend: Backend,
}

/// A requested partition range outside the model's one-based, inclusive unit bounds.
#[derive(Debug)]
pub struct InvalidPartitionRange {
    first: u32,
    last: u32,
    n_units: u32,
}

impl fmt::Display for InvalidPartitionRange {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            first,
            last,
            n_units,
        } = self;
        write!(
            f,
            "partition units {first}-{last} are not inside 1-{n_units}"
        )
    }
}

impl std::error::Error for InvalidPartitionRange {}

impl Model {
    /// Load partition units `first..=last` (1-based, inclusive, SRS S.9) of the GGUF model at
    /// `path`, reading only those units' weights from disk. Unit 1 is the embedding, units 2 to
    /// `n_units - 1` are the transformer layers, and the last unit is the output head.
    pub fn load(path: impl AsRef<Path>, first: u32, last: u32) -> Result<Self> {
        let path = path.as_ref();
        let gguf = GgufFile::open(path)?;
        let hparams = Hparams::from_gguf(&gguf)?;
        let n_units = hparams.n_units();
        if first == 0 || first > last || last > n_units {
            return Err(InvalidPartitionRange {
                first,
                last,
                n_units,
            }
            .into());
        }

        let names = tensor_names(first, last, n_units);
        let backend = Backend::cpu(default_threads())?;
        let ctx = Context::new(names.len(), 0)?;

        // Describe each tensor we need (shape and type, no data yet).
        let mut infos = Vec::with_capacity(names.len());
        for name in &names {
            let info = gguf.tensor_info(name)?;
            let c_name = CString::new(name.as_str())?;
            // SAFETY: ctx is live and was sized for names.len() tensors; info.ne has 4 values.
            unsafe {
                let t = ffi::ggml_new_tensor(ctx.as_ptr(), info.dtype, 4, info.ne.as_ptr());
                ensure!(!t.is_null(), "ggml could not describe tensor {name}");
                ffi::ggml_set_name(t, c_name.as_ptr());
            }
            infos.push(info);
        }

        // Allocate backend memory for all of them at once, then fill it from the file.
        let weights_buf = Buffer::alloc_ctx_tensors(&ctx, &backend)?;
        let mut file =
            File::open(path).with_context(|| format!("could not open {}", path.display()))?;
        let mut bytes = Vec::new();
        for (name, info) in names.iter().zip(&infos) {
            let t = get_tensor(&ctx, name)?;
            // SAFETY: t is a tensor in ctx, which is alive.
            let nbytes = unsafe { ffi::ggml_nbytes(t) };
            ensure!(nbytes == info.size, "size mismatch for tensor {name}");
            bytes.resize(info.size, 0);
            file.seek(SeekFrom::Start(info.file_offset))?;
            file.read_exact(&mut bytes)
                .with_context(|| format!("could not read tensor {name}"))?;
            // SAFETY: t has backend memory (weights_buf) of exactly bytes.len() bytes.
            unsafe { ffi::ggml_backend_tensor_set(t, bytes.as_ptr().cast(), 0, bytes.len()) };
        }

        let is_first = first == 1;
        let is_last = last == n_units;
        let tok_embd = if is_first || is_last {
            Some(get_tensor(&ctx, "token_embd.weight")?)
        } else {
            None
        };
        let output_norm = if is_last {
            Some(get_tensor(&ctx, "output_norm.weight")?)
        } else {
            None
        };
        let layers = blk_range(first, last, n_units)
            .map(|i| {
                let w = |t: &str| get_tensor(&ctx, &format!("blk.{i}.{t}.weight"));
                Ok(LayerWeights {
                    attn_norm: w("attn_norm")?,
                    wq: w("attn_q")?,
                    wk: w("attn_k")?,
                    wv: w("attn_v")?,
                    wo: w("attn_output")?,
                    ffn_norm: w("ffn_norm")?,
                    w_gate: w("ffn_gate")?,
                    w_up: w("ffn_up")?,
                    w_down: w("ffn_down")?,
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            hparams,
            first,
            last,
            tok_embd,
            output_norm,
            layers,
            loaded: names,
            weights_buf,
            _ctx: ctx,
            backend,
        })
    }

    /// The model's hyperparameters.
    #[inline]
    pub fn hparams(&self) -> &Hparams {
        &self.hparams
    }

    /// The partition units this node holds, 1-based and inclusive.
    #[inline]
    pub fn units(&self) -> (u32, u32) {
        (self.first, self.last)
    }

    /// True if this node holds unit 1 (the embedding), so it takes token IDs as input.
    #[inline]
    pub fn is_first(&self) -> bool {
        self.first == 1
    }

    /// True if this node holds the last unit (the output head), so it produces logits.
    #[inline]
    pub fn is_last(&self) -> bool {
        self.last == self.hparams.n_units()
    }

    /// Names of the GGUF tensors this node loaded.
    #[inline]
    pub fn loaded_tensors(&self) -> &[String] {
        &self.loaded
    }

    /// Bytes of backend memory the loaded weights take up.
    #[inline]
    pub fn weights_bytes(&self) -> usize {
        self.weights_buf.size()
    }

    /// Create an empty KV cache for one request, with room for `n_ctx` tokens.
    #[inline]
    pub fn new_cache(&self, n_ctx: u32) -> Result<KvCache> {
        KvCache::new(self, n_ctx)
    }
}

fn get_tensor(ctx: &Context, name: &str) -> Result<*mut ffi::ggml_tensor> {
    let c_name = CString::new(name)?;
    // SAFETY: ctx is live; c_name is a valid C string for the duration of the call.
    let t = unsafe { ffi::ggml_get_tensor(ctx.as_ptr(), c_name.as_ptr()) };
    if t.is_null() {
        bail!("tensor {name} was not loaded");
    }
    Ok(t)
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// The keys and values of every token seen so far in one request, for this node's layers only.
///
/// Attention needs these for every new token. Keeping them means each new token only has to run
/// itself through the layers instead of the whole conversation again.
pub struct KvCache {
    pub(crate) k: Vec<*mut ffi::ggml_tensor>,
    pub(crate) v: Vec<*mut ffi::ggml_tensor>,
    pub(crate) n_ctx: u32,
    pub(crate) n_past: u32,
    /// `None` when this node holds no transformer layers (only the embedding or only the output
    /// head), so there's nothing to cache. ggml can't allocate an empty buffer.
    mem: Option<(Buffer, Context)>,
}

impl KvCache {
    fn new(model: &Model, n_ctx: u32) -> Result<Self> {
        ensure!(n_ctx > 0, "KV cache needs room for at least one token");
        let n_layers = model.layers.len();
        if n_layers == 0 {
            return Ok(Self {
                k: Vec::new(),
                v: Vec::new(),
                n_ctx,
                n_past: 0,
                mem: None,
            });
        }
        let ctx = Context::new(2 * n_layers, 0)?;
        let n_embd_kv = i64::from(model.hparams.n_embd_kv());
        let mut k = Vec::with_capacity(n_layers);
        let mut v = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            // SAFETY: ctx is live and was sized for 2 tensors per layer.
            unsafe {
                k.push(ffi::ggml_new_tensor_2d(
                    ctx.as_ptr(),
                    ffi::GGML_TYPE_F16,
                    n_embd_kv,
                    i64::from(n_ctx),
                ));
                v.push(ffi::ggml_new_tensor_2d(
                    ctx.as_ptr(),
                    ffi::GGML_TYPE_F16,
                    n_embd_kv,
                    i64::from(n_ctx),
                ));
            }
        }
        let buf = Buffer::alloc_ctx_tensors(&ctx, &model.backend)?;
        buf.clear();
        Ok(Self {
            k,
            v,
            n_ctx,
            n_past: 0,
            mem: Some((buf, ctx)),
        })
    }

    /// Number of tokens already in the cache (the position of the next token).
    #[inline]
    pub fn n_past(&self) -> u32 {
        self.n_past
    }

    /// Maximum number of tokens the cache can hold.
    #[inline]
    pub fn n_ctx(&self) -> u32 {
        self.n_ctx
    }

    /// Bytes of backend memory the cache takes up.
    #[inline]
    pub fn bytes(&self) -> usize {
        self.mem.as_ref().map_or(0, |(buf, _)| buf.size())
    }

    /// Forget every token, so the cache can be reused for a new request.
    #[inline]
    pub fn clear(&mut self) {
        self.n_past = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_only_its_layers() {
        // SmolLM2-1.7B: 24 transformer layers, so 26 partition units. Demo split 1-13 / 14-26.
        let n = 26;

        // Units 1-13: the embedding table and layers 1-12 (blk.0..=blk.11), nothing else.
        let names = tensor_names(1, 13, n);
        assert!(names.contains(&"token_embd.weight".to_owned()));
        assert!(names.contains(&"blk.0.attn_q.weight".to_owned()));
        assert!(names.contains(&"blk.11.ffn_down.weight".to_owned()));
        assert!(!names.iter().any(|n| n.starts_with("blk.12.")));
        assert!(!names.contains(&"output_norm.weight".to_owned()));
        assert_eq!(names.len(), 1 + 12 * LAYER_TENSORS.len());

        // Units 14-26: layers 13-24 (blk.12..=blk.23), the output norm and the (shared) head.
        let names = tensor_names(14, 26, n);
        assert!(!names.iter().any(|n| n.starts_with("blk.11.")));
        assert!(names.contains(&"blk.12.attn_q.weight".to_owned()));
        assert!(names.contains(&"blk.23.attn_q.weight".to_owned()));
        assert!(names.contains(&"output_norm.weight".to_owned()));
        assert!(names.contains(&"token_embd.weight".to_owned()));
        assert_eq!(names.len(), 2 + 12 * LAYER_TENSORS.len());

        // A middle segment (units 5-8 = blk.3..=blk.6) needs neither end.
        let names = tensor_names(5, 8, n);
        assert!(!names.contains(&"token_embd.weight".to_owned()));
        assert!(!names.contains(&"output_norm.weight".to_owned()));
        assert!(names.contains(&"blk.3.attn_q.weight".to_owned()));
        assert!(names.contains(&"blk.6.attn_q.weight".to_owned()));
        assert_eq!(names.len(), 4 * LAYER_TENSORS.len());

        // The embedding alone, and the output head alone, hold no transformer layers.
        assert_eq!(tensor_names(1, 1, n), vec!["token_embd.weight"]);
        assert_eq!(tensor_names(26, 26, n), vec![
            "token_embd.weight",
            "output_norm.weight"
        ]);

        // The whole model loads every layer, and the embedding table once.
        let names = tensor_names(1, 26, n);
        assert_eq!(
            names.iter().filter(|n| *n == "token_embd.weight").count(),
            1
        );
        assert_eq!(names.len(), 2 + 24 * LAYER_TENSORS.len());
    }

    #[test]
    fn unit_to_block_mapping() {
        assert_eq!(blk_range(1, 13, 26), 0..12);
        assert_eq!(blk_range(14, 26, 26), 12..24);
        assert_eq!(blk_range(1, 26, 26), 0..24);
        assert_eq!(blk_range(2, 2, 26), 0..1);
        assert_eq!(blk_range(1, 1, 26).len(), 0);
        assert_eq!(blk_range(26, 26, 26).len(), 0);
    }
}
