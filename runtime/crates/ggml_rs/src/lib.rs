//! The ggml_rs crate contains Lake's Rust bindings for ggml.
//!
//! It loads the weights for a range of partition units (the embedding, transformer layers and output
//! head, numbered as in SRS S.9) from a GGUF file ([`Model::load`]), reading only those units'
//! weights. Activations go in and out as [`Tensor`]s, the type Tensor I/O sends between nodes.
//! ggml's own tensors and pointers never leave this crate.

mod backend;
mod ffi;
mod gguf;
mod model;

use anyhow::{Result, ensure};

pub use crate::model::{Hparams, Model};

/// ggml type number for 32-bit floats (hidden states, logits).
pub const DTYPE_F32: u32 = to_dtype(ffi::GGML_TYPE_F32);
/// ggml type number for 32-bit signed integers (token IDs).
pub const DTYPE_I32: u32 = to_dtype(ffi::GGML_TYPE_I32);

// `Tensor::dtype` is a `u32`, but bindgen gives ggml's `enum ggml_type` the C compiler's enum type:
// unsigned (`u32`) with clang and gcc, signed (`i32`) with MSVC on Windows. `to_dtype` is the one
// place that converts ggml's type to ours. The cast does nothing on macOS and Linux, which clippy
// would flag, hence the `allow`. ggml's type numbers are small and non-negative, so the conversion
// never changes a value.

/// A ggml tensor type as `Tensor::dtype` stores it.
#[allow(
    clippy::unnecessary_cast,
    reason = "only a no-op on macOS/Linux; i32 -> u32 on Windows"
)]
const fn to_dtype(t: ffi::ggml_type) -> u32 {
    t as u32
}

/// Hello world placeholder.
pub fn hello() {
    println!("Hello from GGML bindings!")
}

/// Placeholder Tensor struct
#[derive(PartialEq, Eq, Clone, Debug)]
pub struct Tensor {
    /// Placeholder data
    pub data: Vec<u8>,
    /// Placeholder ne
    pub ne: [i64; 4],
    /// Placeholder nb
    pub nb: [u64; 4],
    /// Placeholder dtype
    pub dtype: u32,
}

impl Tensor {
    /// Placeholder method for copying a tensor out of GGML
    #[inline]
    pub fn read_all(&self) -> Vec<u8> {
        self.data.clone()
    }

    /// Placeholder method for getting GGML tensor ne metadata
    /// GGML uses ne metadata in conjunction with nb metadata to keep track of the shape of the
    /// tensor.
    #[inline]
    pub fn ne(&self) -> [i64; 4] {
        self.ne
    }

    /// Placeholder method for getting GGML tensor nb metadata
    /// GGML uses nb metadata in conjunction with ne metadata to keep track of the shape of the
    /// tensor.
    #[inline]
    pub fn nb(&self) -> [u64; 4] {
        self.nb
    }

    /// Placeholder method for getting GGML tensor dtype metadata
    #[inline]
    pub fn dtype(&self) -> u32 {
        self.dtype
    }

    /// A 1-D i32 tensor, e.g. the tokenized prompt (or the next token) sent to the first node.
    pub fn from_i32(values: &[i32]) -> Self {
        let n = values.len() as i64;
        Self {
            data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            ne: [n, 1, 1, 1],
            nb: contiguous_nb(4, [n, 1, 1, 1]),
            dtype: DTYPE_I32,
        }
    }

    /// An f32 tensor of shape `ne`. `values.len()` must equal the product of `ne`.
    pub fn from_f32(values: &[f32], ne: [i64; 4]) -> Self {
        debug_assert_eq!(values.len() as i64, ne.iter().product::<i64>());
        Self {
            data: values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            ne,
            nb: contiguous_nb(4, ne),
            dtype: DTYPE_F32,
        }
    }

    /// The values of an i32 tensor, or `None` if it isn't one.
    pub fn to_i32(&self) -> Option<Vec<i32>> {
        (self.dtype == DTYPE_I32).then(|| {
            self.data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| i32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        })
    }

    /// The values of an f32 tensor, or `None` if it isn't one.
    pub fn to_f32(&self) -> Option<Vec<f32>> {
        (self.dtype == DTYPE_F32).then(|| {
            self.data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_ne_bytes([b[0], b[1], b[2], b[3]]))
                .collect()
        })
    }

    /// Index of the largest value in an f32 tensor: the greedy next token when this holds logits.
    pub fn argmax(&self) -> Option<i32> {
        let values = self.to_f32()?;
        let (index, _) = values
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))?;
        i32::try_from(index).ok()
    }

    /// Copy a finished ggml tensor's data and shape out of ggml.
    ///
    /// # Safety
    ///
    /// `t` must point to a live `ggml_tensor` (its context hasn't been freed) whose data has been
    /// allocated in a backend buffer that is still alive, e.g. a tensor in an allocated
    /// `Buffer` or a graph output after the graph was computed. No graph may be computing
    /// on it during the call.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "used by Model::forward and KvCache, which come in the next PR"
        )
    )]
    pub(crate) unsafe fn from_ggml(t: *const ffi::ggml_tensor) -> Self {
        // SAFETY: the caller guarantees `t` is live with allocated backend data (see `# Safety`).
        // We read exactly ggml_nbytes(t) bytes into a Vec of that length.
        unsafe {
            let size = ffi::ggml_nbytes(t);
            let mut data = vec![0u8; size];
            ffi::ggml_backend_tensor_get(t, data.as_mut_ptr().cast(), 0, size);
            let t = &*t;
            Self {
                data,
                ne: t.ne,
                nb: t.nb.map(|n| n as u64),
                dtype: to_dtype(t.type_),
            }
        }
    }
}

/// Byte strides of a contiguous tensor with elements of `elem_size` bytes.
fn contiguous_nb(elem_size: u64, ne: [i64; 4]) -> [u64; 4] {
    let mut nb = [elem_size; 4];
    for i in 1..4 {
        nb[i] = nb[i - 1] * ne[i - 1] as u64;
    }
    nb
}

/// Copy a received Tensor's bytes into a ggml tensor (e.g. a graph input) before running the
/// layers. The type and shape must match exactly; otherwise nothing is written and an error is
/// returned.
///
/// # Safety
///
/// `dst` must point to a live `ggml_tensor` (its context hasn't been freed) whose data has been
/// allocated in a backend buffer that is still alive, and no graph may be computing on it during
/// the call.
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "used by Model::forward and KvCache, which come in the next PR"
    )
)]
pub(crate) unsafe fn write_into(dst: *mut ffi::ggml_tensor, src: &Tensor) -> Result<()> {
    // SAFETY: the caller guarantees `dst` is live with allocated backend data (see `# Safety`).
    let (ne, dtype, size) = unsafe { ((*dst).ne, (*dst).type_, ffi::ggml_nbytes(dst)) };
    ensure!(
        to_dtype(dtype) == src.dtype && ne == src.ne,
        "tensor mismatch: ggml expects dtype {dtype} shape {ne:?}, got dtype {} shape {:?}",
        src.dtype,
        src.ne
    );
    ensure!(
        src.data.len() == size,
        "tensor has {} bytes, expected {size}",
        src.data.len()
    );
    // SAFETY: dst has exactly `size` bytes of backend memory, and src.data is `size` bytes long.
    unsafe { ffi::ggml_backend_tensor_set(dst, src.data.as_ptr().cast(), 0, size) };
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, Buffer, Context};

    #[test]
    fn tensor_roundtrip() {
        let backend = Backend::cpu(1).unwrap();
        let ctx = Context::new(2, 0).unwrap();
        // SAFETY: ctx is live and has room for 2 tensors.
        let (hidden, ids) = unsafe {
            (
                ffi::ggml_new_tensor_2d(ctx.as_ptr(), ffi::GGML_TYPE_F32, 8, 3),
                ffi::ggml_new_tensor_1d(ctx.as_ptr(), ffi::GGML_TYPE_I32, 5),
            )
        };
        let _buf = Buffer::alloc_ctx_tensors(&ctx, &backend).unwrap();

        let values: Vec<f32> = (0..24).map(|i| i as f32 * 0.5 - 3.0).collect();
        let sent = Tensor::from_f32(&values, [8, 3, 1, 1]);
        // SAFETY: hidden is a tensor in ctx, which is alive, and its data is in _buf (allocated
        // above, still alive). Nothing is computing.
        let back = unsafe {
            write_into(hidden, &sent).unwrap();
            Tensor::from_ggml(hidden)
        };
        assert_eq!(back, sent);

        let sent = Tensor::from_i32(&[1, 2, 3, 49151, -1]);
        // SAFETY: as above, for ids.
        let back = unsafe {
            write_into(ids, &sent).unwrap();
            Tensor::from_ggml(ids)
        };
        assert_eq!(back, sent);
        assert_eq!(back.to_i32().unwrap(), vec![1, 2, 3, 49151, -1]);
    }

    #[test]
    fn write_into_rejects_wrong_shape() {
        let backend = Backend::cpu(1).unwrap();
        let ctx = Context::new(1, 0).unwrap();
        // SAFETY: ctx is live and has room for 1 tensor.
        let t = unsafe { ffi::ggml_new_tensor_2d(ctx.as_ptr(), ffi::GGML_TYPE_F32, 8, 3) };
        let _buf = Buffer::alloc_ctx_tensors(&ctx, &backend).unwrap();
        let wrong = Tensor::from_f32(&[0.0; 24], [3, 8, 1, 1]);
        // SAFETY: t is a tensor in ctx, which is alive, and its data is in _buf (allocated above,
        // still alive). Nothing is computing.
        unsafe {
            assert!(write_into(t, &wrong).is_err());
            assert!(write_into(t, &Tensor::from_i32(&[0; 24])).is_err());
        }
    }

    #[test]
    fn argmax_picks_largest() {
        let logits = Tensor::from_f32(&[0.1, 2.5, -1.0, 2.4], [4, 1, 1, 1]);
        assert_eq!(logits.argmax(), Some(1));
        assert_eq!(Tensor::from_i32(&[1]).argmax(), None);
    }
}
