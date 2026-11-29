//! Owned wrappers around ggml's C handles.
//!
//! Each struct holds one raw pointer that ggml gave us and frees it in `Drop`, so the memory is
//! released exactly once, when the Rust value goes out of scope, on every return path.

use std::ptr::NonNull;

use anyhow::{Result, bail};

use crate::ffi;

/// A ggml compute backend (where tensors live and graphs run). Only the CPU backend for now.
pub(crate) struct Backend {
    raw: NonNull<ffi::ggml_backend>,
}

impl Backend {
    /// Start the CPU backend with `n_threads` worker threads.
    pub(crate) fn cpu(n_threads: usize) -> Result<Self> {
        // SAFETY: ggml_backend_cpu_init has no preconditions; it returns null on failure.
        let raw = unsafe { ffi::ggml_backend_cpu_init() };
        let Some(raw) = NonNull::new(raw) else {
            bail!("ggml could not start the CPU backend");
        };
        let n_threads = i32::try_from(n_threads.max(1)).unwrap_or(i32::MAX);
        // SAFETY: raw is a live CPU backend we just created.
        unsafe { ffi::ggml_backend_cpu_set_n_threads(raw.as_ptr(), n_threads) };
        Ok(Self { raw })
    }

    /// Raw handle, for passing to ggml functions.
    pub(crate) fn as_ptr(&self) -> ffi::ggml_backend_t {
        self.raw.as_ptr()
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        // SAFETY: raw came from ggml_backend_cpu_init and is freed only here, once.
        unsafe { ffi::ggml_backend_free(self.raw.as_ptr()) };
    }
}

/// A ggml context: one block of memory that tensor *descriptions* (shape, type, name) are carved
/// out of one after another, all freed together by `ggml_free`. We always create contexts with
/// `no_alloc`, so the tensor data itself lives in a backend buffer instead.
pub(crate) struct Context {
    raw: NonNull<ffi::ggml_context>,
}

impl Context {
    /// A context with room for `n_tensors` tensor descriptions plus, if `graph_size > 0`, one
    /// compute graph of up to `graph_size` nodes.
    pub(crate) fn new(n_tensors: usize, graph_size: usize) -> Result<Self> {
        // SAFETY: both functions only compute sizes; they have no preconditions.
        let mut mem_size = unsafe { ffi::ggml_tensor_overhead() } * n_tensors;
        if graph_size > 0 {
            // SAFETY: as above.
            mem_size += unsafe { ffi::ggml_graph_overhead_custom(graph_size, false) };
        }
        let params = ffi::ggml_init_params {
            mem_size,
            mem_buffer: std::ptr::null_mut(),
            no_alloc: true,
        };
        // SAFETY: params is fully initialised; ggml allocates its own memory block since mem_buffer is
        // null. Returns null on failure.
        let raw = unsafe { ffi::ggml_init(params) };
        let Some(raw) = NonNull::new(raw) else {
            bail!("ggml_init failed to create a context of {mem_size} bytes");
        };
        Ok(Self { raw })
    }

    /// Raw handle, for passing to ggml functions.
    pub(crate) fn as_ptr(&self) -> *mut ffi::ggml_context {
        self.raw.as_ptr()
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: raw came from ggml_init and is freed only here, once.
        unsafe { ffi::ggml_free(self.raw.as_ptr()) };
    }
}

/// Memory on a backend that holds the data of every tensor in one [`Context`].
pub(crate) struct Buffer {
    raw: NonNull<ffi::ggml_backend_buffer>,
}

impl Buffer {
    /// Allocate backend memory for all tensors described in `ctx`.
    pub(crate) fn alloc_ctx_tensors(ctx: &Context, backend: &Backend) -> Result<Self> {
        // SAFETY: ctx and backend are live (we hold references to their owners).
        let raw = unsafe { ffi::ggml_backend_alloc_ctx_tensors(ctx.as_ptr(), backend.as_ptr()) };
        let Some(raw) = NonNull::new(raw) else {
            bail!("ggml could not allocate a backend buffer for the context's tensors");
        };
        Ok(Self { raw })
    }

    /// Size of the buffer in bytes.
    pub(crate) fn size(&self) -> usize {
        // SAFETY: raw is a live buffer owned by self.
        unsafe { ffi::ggml_backend_buffer_get_size(self.raw.as_ptr()) }
    }

    /// Fill the whole buffer with zeros.
    pub(crate) fn clear(&self) {
        // SAFETY: raw is a live buffer owned by self.
        unsafe { ffi::ggml_backend_buffer_clear(self.raw.as_ptr(), 0) };
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        // SAFETY: raw came from ggml_backend_alloc_ctx_tensors and is freed only here, once.
        unsafe { ffi::ggml_backend_buffer_free(self.raw.as_ptr()) };
    }
}

/// Allocates memory for the intermediate tensors of a compute graph.
pub(crate) struct GraphAllocator {
    raw: NonNull<ffi::ggml_gallocr>,
}

impl GraphAllocator {
    /// An allocator that places graph tensors in `backend`'s default memory.
    pub(crate) fn new(backend: &Backend) -> Result<Self> {
        // SAFETY: backend is live; the buffer type it returns lives as long as the backend.
        let raw = unsafe {
            ffi::ggml_gallocr_new(ffi::ggml_backend_get_default_buffer_type(backend.as_ptr()))
        };
        let Some(raw) = NonNull::new(raw) else {
            bail!("ggml could not create a graph allocator");
        };
        Ok(Self { raw })
    }

    /// Give every tensor in `graph` a place in memory.
    ///
    /// # Safety
    ///
    /// `graph` must point to a live `ggml_cgraph`: one built in a ggml context that the caller
    /// still holds (not freed), whose tensors were all created in live contexts.
    pub(crate) unsafe fn alloc_graph(&self, graph: *mut ffi::ggml_cgraph) -> Result<()> {
        // SAFETY: raw is live (owned by self) and the caller guarantees `graph` is live (see
        // `# Safety`).
        if !unsafe { ffi::ggml_gallocr_alloc_graph(self.raw.as_ptr(), graph) } {
            bail!("ggml could not allocate memory for the compute graph");
        }
        Ok(())
    }
}

impl Drop for GraphAllocator {
    fn drop(&mut self) {
        // SAFETY: raw came from ggml_gallocr_new and is freed only here, once.
        unsafe { ffi::ggml_gallocr_free(self.raw.as_ptr()) };
    }
}
