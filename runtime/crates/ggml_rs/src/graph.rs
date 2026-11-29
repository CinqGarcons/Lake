//! Running this node's partition units on a batch of tokens (MIS `compute`).
//!
//! Each call builds a fresh ggml compute graph (the shapes change with the number of tokens and
//! the cache length), allocates memory for it, copies the inputs in, runs it, and copies the
//! output out. The math follows llama.cpp's Llama graph.

use anyhow::{Result, bail, ensure};

use crate::backend::{Context, GraphAllocator};
use crate::model::{KvCache, LayerWeights, Model};
use crate::{DTYPE_F32, DTYPE_I32, Tensor, ffi, write_into};

/// Most nodes a graph may have. One layer is about 40 nodes, so this covers ~200 layers.
const GRAPH_SIZE: usize = 8192;

impl Model {
    /// Run this node's partition units on `input` and return what should be sent on.
    ///
    /// - First node: `input` is i32 token IDs with shape `[n_tokens, 1, 1, 1]`. Otherwise it's
    ///   the previous node's f32 hidden state, `[n_embd, n_tokens, 1, 1]`.
    /// - Last node: returns f32 logits for the **last** token only, `[n_vocab, 1, 1, 1]`.
    ///   Otherwise returns the f32 hidden state, `[n_embd, n_tokens, 1, 1]`.
    ///
    /// The tokens are placed after the `cache.n_past()` tokens already in `cache`, and their keys
    /// and values are added to it.
    pub fn forward(&self, cache: &mut KvCache, input: &Tensor) -> Result<Tensor> {
        let hp = &self.hparams;
        ensure!(
            cache.k.len() == self.layers.len(),
            "KV cache was made for a different layer range"
        );
        let n_tokens = if self.is_first() {
            ensure!(
                input.dtype == DTYPE_I32 && input.ne[1..] == [1, 1, 1],
                "the first node expects i32 token IDs of shape [n_tokens, 1, 1, 1]"
            );
            input.ne[0]
        } else {
            ensure!(
                input.dtype == DTYPE_F32
                    && input.ne[0] == i64::from(hp.n_embd)
                    && input.ne[2..] == [1, 1],
                "expected an f32 hidden state of shape [{}, n_tokens, 1, 1]",
                hp.n_embd
            );
            input.ne[1]
        };
        ensure!(n_tokens > 0, "input has no tokens");
        let n_past = i64::from(cache.n_past);
        let n_kv = n_past + n_tokens;
        if n_kv > i64::from(cache.n_ctx) {
            bail!(
                "KV cache is full: {n_past} + {n_tokens} tokens > {} slots",
                cache.n_ctx
            );
        }

        let ctx = Context::new(GRAPH_SIZE, GRAPH_SIZE)?;
        let c = ctx.as_ptr();

        // SAFETY: (covers this whole block) every ggml call gets `c`, a live no_alloc context with
        // room for GRAPH_SIZE tensors, and tensors that were created either in `c` or in this
        // model's / cache's contexts, which outlive this function. The ops only describe the
        // computation; nothing touches tensor data until the graph is allocated and computed.
        let (graph, inp, attn_inputs, out) = unsafe {
            let graph = ffi::ggml_new_graph_custom(c, GRAPH_SIZE, false);

            // Input: token IDs (first node) or the hidden state from the previous node.
            let (inp, mut x) = match self.tok_embd.filter(|_| self.is_first()) {
                Some(tok_embd) => {
                    let inp = ffi::ggml_new_tensor_1d(c, ffi::GGML_TYPE_I32, n_tokens);
                    // Look up one row of the embedding table per token.
                    (inp, ffi::ggml_get_rows(c, tok_embd, inp))
                }
                None => {
                    let inp = ffi::ggml_new_tensor_2d(
                        c,
                        ffi::GGML_TYPE_F32,
                        i64::from(hp.n_embd),
                        n_tokens,
                    );
                    (inp, inp)
                }
            };
            ffi::ggml_set_input(inp);

            // Only attention uses these, so a node holding just the embedding or just the output
            // head (no transformer layers) leaves them out. ggml only allocates tensors that are
            // part of the graph, so writing to an unused input would fail.
            let attn_inputs = (!self.layers.is_empty()).then(|| {
                // Position of each new token, for RoPE.
                let pos = ffi::ggml_new_tensor_1d(c, ffi::GGML_TYPE_I32, n_tokens);
                ffi::ggml_set_input(pos);
                // Causal mask: token i may only look at cache slots 0..=n_past+i.
                let mask = ffi::ggml_new_tensor_2d(c, ffi::GGML_TYPE_F32, n_kv, n_tokens);
                ffi::ggml_set_input(mask);
                (pos, mask)
            });

            for (il, layer) in self.layers.iter().enumerate() {
                // attn_inputs is Some whenever there is at least one layer.
                let Some((inp_pos, inp_mask)) = attn_inputs else {
                    break;
                };
                let k_cache = cache.k[il];
                let v_cache = cache.v[il];
                x = self.layer(
                    c, graph, layer, x, inp_pos, inp_mask, k_cache, v_cache, n_tokens, n_past,
                );
            }

            let out = match (self.output_norm, self.tok_embd) {
                (Some(output_norm), Some(output)) => {
                    // Only the last token's logits are needed to pick the next token.
                    let last = ffi::ggml_view_2d(
                        c,
                        x,
                        i64::from(hp.n_embd),
                        1,
                        (*x).nb[1],
                        (*x).nb[1] * (n_tokens as usize - 1),
                    );
                    let normed =
                        ffi::ggml_mul(c, ffi::ggml_rms_norm(c, last, hp.rms_eps), output_norm);
                    ffi::ggml_mul_mat(c, output, normed)
                }
                _ => x,
            };
            ffi::ggml_set_output(out);
            ffi::ggml_build_forward_expand(graph, out);
            (graph, inp, attn_inputs, out)
        };

        let allocr = GraphAllocator::new(&self.backend)?;
        // SAFETY: `graph` was built above in `ctx`, which is still alive, from tensors in `ctx` and
        // in this model's and cache's contexts, which outlive this function.
        unsafe { allocr.alloc_graph(graph)? };

        // Copy the inputs into the graph. Built outside the `unsafe` block so only the copies are
        // inside it.
        let attn_values = attn_inputs.map(|_| {
            let positions: Vec<i32> = (n_past..n_kv).map(|p| p as i32).collect();
            let mut mask = vec![f32::NEG_INFINITY; (n_kv * n_tokens) as usize];
            for i in 0..n_tokens {
                let row = (i * n_kv) as usize;
                let visible = (n_past + i + 1) as usize;
                mask[row..row + visible].fill(0.0);
            }
            (
                Tensor::from_i32(&positions),
                Tensor::from_f32(&mask, [n_kv, n_tokens, 1, 1]),
            )
        });
        // SAFETY: `inp`, `inp_pos` and `inp_mask` are input tensors in `ctx` (alive), and
        // `alloc_graph` above gave them backend memory in `allocr` (alive). Nothing is computing.
        unsafe {
            write_into(inp, input)?;
            if let (Some((inp_pos, inp_mask)), Some((positions, mask))) =
                (attn_inputs, &attn_values)
            {
                write_into(inp_pos, positions)?;
                write_into(inp_mask, mask)?;
            }
        }

        // SAFETY: the graph and all its tensors were allocated by `allocr`, and the backend is
        // the one they were allocated for.
        let status = unsafe { ffi::ggml_backend_graph_compute(self.backend.as_ptr(), graph) };
        if status != ffi::GGML_STATUS_SUCCESS {
            bail!("ggml graph compute failed with status {status}");
        }

        cache.n_past += n_tokens as u32;
        // SAFETY: `out` is the graph's output tensor in `ctx` (alive), marked as an output so
        // `allocr` (alive) kept its memory, and the compute above has finished.
        Ok(unsafe { Tensor::from_ggml(out) })
    }

    /// One transformer layer (pre-norm attention then a SwiGLU feed-forward, each with a residual
    /// connection). Also writes this step's keys and values into the cache.
    ///
    /// # Safety
    /// All pointers must be live tensors and `c`/`graph` a live context and graph from `forward`.
    #[allow(clippy::too_many_arguments)]
    unsafe fn layer(
        &self,
        c: *mut ffi::ggml_context,
        graph: *mut ffi::ggml_cgraph,
        w: &LayerWeights,
        x: *mut ffi::ggml_tensor,
        pos: *mut ffi::ggml_tensor,
        mask: *mut ffi::ggml_tensor,
        k_cache: *mut ffi::ggml_tensor,
        v_cache: *mut ffi::ggml_tensor,
        n_tokens: i64,
        n_past: i64,
    ) -> *mut ffi::ggml_tensor {
        let hp = &self.hparams;
        let head_dim = i64::from(hp.head_dim());
        let n_head = i64::from(hp.n_head);
        let n_head_kv = i64::from(hp.n_head_kv);
        let n_embd_kv = i64::from(hp.n_embd_kv());
        let n_kv = n_past + n_tokens;

        // SAFETY: the caller guarantees every pointer is live (see the function's contract).
        unsafe {
            // --- attention ---
            let cur = ffi::ggml_mul(c, ffi::ggml_rms_norm(c, x, hp.rms_eps), w.attn_norm);

            let q = ffi::ggml_reshape_3d(
                c,
                ffi::ggml_mul_mat(c, w.wq, cur),
                head_dim,
                n_head,
                n_tokens,
            );
            let k = ffi::ggml_reshape_3d(
                c,
                ffi::ggml_mul_mat(c, w.wk, cur),
                head_dim,
                n_head_kv,
                n_tokens,
            );
            let v = ffi::ggml_mul_mat(c, w.wv, cur); // [n_embd_kv, n_tokens]

            let rope = |t| {
                ffi::ggml_rope_ext(
                    c,
                    t,
                    pos,
                    std::ptr::null_mut(),
                    head_dim as i32,
                    ffi::GGML_ROPE_TYPE_NORMAL as i32,
                    hp.n_ctx_train as i32,
                    hp.rope_freq_base,
                    1.0,  // freq_scale
                    0.0,  // ext_factor (no YaRN)
                    1.0,  // attn_factor
                    32.0, // beta_fast
                    1.0,  // beta_slow
                )
            };
            let q = rope(q);
            let k = rope(k);

            // Write this step's K and V into cache slots n_past..n_past+n_tokens. Adding the
            // copies to the graph *before* the attention below makes them run first.
            let row = ffi::ggml_row_size(ffi::GGML_TYPE_F16, n_embd_kv);
            let k_dst = ffi::ggml_view_1d(c, k_cache, n_tokens * n_embd_kv, row * n_past as usize);
            let v_dst = ffi::ggml_view_1d(c, v_cache, n_tokens * n_embd_kv, row * n_past as usize);
            ffi::ggml_build_forward_expand(graph, ffi::ggml_cpy(c, k, k_dst));
            ffi::ggml_build_forward_expand(graph, ffi::ggml_cpy(c, v, v_dst));

            // Read back all cached keys/values (old tokens + this step) as [head_dim, n_head_kv, n_kv].
            let head_row = ffi::ggml_row_size(ffi::GGML_TYPE_F16, head_dim);
            let k_all = ffi::ggml_view_3d(c, k_cache, head_dim, n_head_kv, n_kv, head_row, row, 0);
            let v_all = ffi::ggml_view_3d(c, v_cache, head_dim, n_head_kv, n_kv, head_row, row, 0);

            // Scores = K·Q per head: [n_kv, n_tokens, n_head]. With grouped-query attention ggml
            // broadcasts each KV head across n_head / n_head_kv query heads.
            let q = ffi::ggml_permute(c, q, 0, 2, 1, 3); // [head_dim, n_tokens, n_head]
            let k_all = ffi::ggml_permute(c, k_all, 0, 2, 1, 3); // [head_dim, n_kv, n_head_kv]
            let kq = ffi::ggml_mul_mat(c, k_all, q);
            let kq = ffi::ggml_soft_max_ext(c, kq, mask, 1.0 / (head_dim as f32).sqrt(), 0.0);

            // Weighted sum of values: [head_dim, n_tokens, n_head], then merge the heads back.
            let v_all = ffi::ggml_cont(c, ffi::ggml_permute(c, v_all, 1, 2, 0, 3)); // [n_kv, head_dim, n_head_kv]
            let kqv = ffi::ggml_mul_mat(c, v_all, kq);
            let kqv = ffi::ggml_permute(c, kqv, 0, 2, 1, 3); // [head_dim, n_head, n_tokens]
            let attn = ffi::ggml_cont_2d(c, kqv, head_dim * n_head, n_tokens);

            let x = ffi::ggml_add(c, x, ffi::ggml_mul_mat(c, w.wo, attn));

            // --- feed-forward (SwiGLU) ---
            let cur = ffi::ggml_mul(c, ffi::ggml_rms_norm(c, x, hp.rms_eps), w.ffn_norm);
            let gate = ffi::ggml_silu(c, ffi::ggml_mul_mat(c, w.w_gate, cur));
            let up = ffi::ggml_mul_mat(c, w.w_up, cur);
            let ffn = ffi::ggml_mul_mat(c, w.w_down, ffi::ggml_mul(c, gate, up));

            ffi::ggml_add(c, x, ffn)
        }
    }
}
