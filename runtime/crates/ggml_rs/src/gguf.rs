//! Reading GGUF model files: metadata (MIS `readMetadata`) and tensor locations (MIS
//! `readTensors`).
//!
//! We open the file with `no_alloc`, so ggml only parses the header. No weights are read here;
//! [`crate::Model`] reads just the byte ranges of the tensors it needs.

use std::ffi::{CStr, CString};
use std::path::Path;
use std::ptr::NonNull;

use anyhow::{Context as _, Result, bail};

use crate::ffi;

/// Where one tensor lives in the file and what it looks like.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorInfo {
    /// Number of elements in each dimension (unused dimensions are 1).
    pub ne: [i64; 4],
    /// ggml type number (e.g. 0 = f32, 8 = q8_0).
    pub dtype: ffi::ggml_type,
    /// Absolute byte offset of the tensor's data from the start of the file.
    pub file_offset: u64,
    /// Size of the tensor's data in bytes.
    pub size: usize,
}

/// An open GGUF file header.
pub(crate) struct GgufFile {
    raw: NonNull<ffi::gguf_context>,
}

impl GgufFile {
    /// Parse the header of the GGUF file at `path`.
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let c_path = CString::new(path.as_os_str().as_encoded_bytes())
            .context("model path contains a NUL byte")?;
        let params = ffi::gguf_init_params {
            no_alloc: true,
            ctx: std::ptr::null_mut(),
        };
        // SAFETY: c_path is a valid NUL-terminated string that outlives this call. With
        // no_alloc and a null ctx, ggml only reads the header. Returns null on failure.
        let raw = unsafe { ffi::gguf_init_from_file(c_path.as_ptr(), params) };
        let Some(raw) = NonNull::new(raw) else {
            bail!("could not read GGUF file {}", path.display());
        };
        Ok(Self { raw })
    }

    fn key_id(&self, key: &str) -> Result<i64> {
        let c_key = CString::new(key)?;
        // SAFETY: raw is live; c_key is a valid C string for the duration of the call.
        let id = unsafe { ffi::gguf_find_key(self.raw.as_ptr(), c_key.as_ptr()) };
        if id < 0 {
            bail!("GGUF file has no metadata key {key}");
        }
        Ok(id)
    }

    fn check_kv_type(&self, key: &str, id: i64, want: ffi::gguf_type) -> Result<()> {
        // SAFETY: raw is live and id was returned by gguf_find_key for this file.
        let got = unsafe { ffi::gguf_get_kv_type(self.raw.as_ptr(), id) };
        if got != want {
            bail!("GGUF key {key} has type {got}, expected {want}");
        }
        Ok(())
    }

    /// Read an unsigned 32-bit metadata value.
    pub(crate) fn get_u32(&self, key: &str) -> Result<u32> {
        let id = self.key_id(key)?;
        self.check_kv_type(key, id, ffi::GGUF_TYPE_UINT32)?;
        // SAFETY: id is valid and we checked the value is a u32.
        Ok(unsafe { ffi::gguf_get_val_u32(self.raw.as_ptr(), id) })
    }

    /// Read a 32-bit float metadata value.
    pub(crate) fn get_f32(&self, key: &str) -> Result<f32> {
        let id = self.key_id(key)?;
        self.check_kv_type(key, id, ffi::GGUF_TYPE_FLOAT32)?;
        // SAFETY: id is valid and we checked the value is an f32.
        Ok(unsafe { ffi::gguf_get_val_f32(self.raw.as_ptr(), id) })
    }

    /// Read a string metadata value.
    pub(crate) fn get_str(&self, key: &str) -> Result<String> {
        let id = self.key_id(key)?;
        self.check_kv_type(key, id, ffi::GGUF_TYPE_STRING)?;
        // SAFETY: id is valid and we checked the value is a string. ggml returns a pointer into
        // the context's own memory, which stays valid while self is alive; we copy it out.
        let s = unsafe { CStr::from_ptr(ffi::gguf_get_val_str(self.raw.as_ptr(), id)) };
        Ok(s.to_str()?.to_owned())
    }

    /// Look up where the tensor called `name` is stored.
    pub(crate) fn tensor_info(&self, name: &str) -> Result<TensorInfo> {
        let c_name = CString::new(name)?;
        let ctx = self.raw.as_ptr();
        // SAFETY: ctx is live; c_name is a valid C string for the duration of the call.
        let id = unsafe { ffi::gguf_find_tensor(ctx, c_name.as_ptr()) };
        if id < 0 {
            bail!("GGUF file has no tensor {name}");
        }
        // SAFETY: id is a valid tensor id for this file. gguf_get_tensor_ne returns a pointer to
        // GGML_MAX_DIMS (4) values owned by ctx, which we copy before returning.
        let (ne, dtype, offset, size, data_offset) = unsafe {
            let ne_ptr = ffi::gguf_get_tensor_ne(ctx, id);
            let ne = std::slice::from_raw_parts(ne_ptr, 4);
            (
                [ne[0], ne[1], ne[2], ne[3]],
                ffi::gguf_get_tensor_type(ctx, id),
                ffi::gguf_get_tensor_offset(ctx, id),
                ffi::gguf_get_tensor_size(ctx, id),
                ffi::gguf_get_data_offset(ctx),
            )
        };
        Ok(TensorInfo {
            ne,
            dtype,
            file_offset: (data_offset + offset) as u64,
            size,
        })
    }
}

impl Drop for GgufFile {
    fn drop(&mut self) {
        // SAFETY: raw came from gguf_init_from_file and is freed only here, once.
        unsafe { ffi::gguf_free(self.raw.as_ptr()) };
    }
}
