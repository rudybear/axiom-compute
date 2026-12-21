//! Compiling and loading kernels, and binding buffers to them.

use crate::args::{validate_bindings, RangeFacts};
use crate::buffer::{Allocation, BufferRange};
use crate::cache::{cache_key, cache_load, cache_store};
use crate::context::{CudaContext, Inner};
use crate::error::CudaError;
use crate::ffi::Handle;
use crate::nvrtc::{select_image, CompiledImage, CudaCompileOptions};
use axc_codegen_cuda::{CudaKernelArtifact, CudaKernelMeta, CUDA_META_SCHEMA_VERSION};
use std::ffi::CString;
use std::sync::Arc;

pub(crate) struct KernelInner {
    pub(crate) ctx: Arc<Inner>,
    pub(crate) module: Handle,
    pub(crate) func: Handle,
    pub(crate) meta: CudaKernelMeta,
    pub(crate) image: CompiledImage,
    pub(crate) log: String,
    /// E1: the `@hoist_index_base` claims, resolved at load so that a launch allocates nothing.
    pub(crate) hoists: Box<[crate::index_base::PreparedHoist]>,
}

// SAFETY: the module and function handles are only used through the thread-safe driver API.
unsafe impl Send for KernelInner {}
// SAFETY: as above; `KernelInner` has no interior mutability.
unsafe impl Sync for KernelInner {}

impl Drop for KernelInner {
    fn drop(&mut self) {
        if self.ctx.make_current().is_ok() {
            // SAFETY: `module` came from cuModuleLoadData and is unloaded exactly once, after the
            // last stream that launched from it has dropped its reference.
            let rc = unsafe { (self.ctx.driver.module_unload)(self.module) };
            let _ = self.ctx.check("cuModuleUnload", rc); // records poisoning; a destructor cannot report
        }
    }
}

/// A compiled and loaded kernel. Cheap to clone.
#[derive(Clone)]
pub struct CudaKernel {
    pub(crate) inner: Arc<KernelInner>,
}

impl CudaKernel {
    /// The sidecar the kernel was emitted with.
    pub fn meta(&self) -> &CudaKernelMeta {
        &self.inner.meta
    }

    /// Whether the image is a cubin or PTX, and for which architecture.
    pub fn image(&self) -> CompiledImage {
        self.inner.image
    }

    /// The NVRTC log (warnings), empty on a cache hit.
    pub fn compile_log(&self) -> &str {
        &self.inner.log
    }

    /// Bind one range per buffer binding, in binding order, validating each (see `validate_bindings`).
    pub fn bind(&self, ranges: &[BufferRange<'_>]) -> Result<BoundKernel, CudaError> {
        let facts: Vec<RangeFacts> = ranges
            .iter()
            .map(|r| RangeFacts { alloc_id: r.buffer.alloc.ptr, alloc_len: r.buffer.alloc.len, offset: r.offset, len: r.len })
            .collect();
        for r in ranges {
            check_same_device(self.inner.ctx.ordinal, r.buffer.alloc.ctx.ordinal)?;
        }
        validate_bindings(&self.inner.meta, &facts)?;
        let ptrs: Vec<u64> = ranges.iter().map(|r| r.buffer.alloc.ptr + r.offset).collect();
        let allocs: Vec<Arc<Allocation>> = ranges.iter().map(|r| r.buffer.alloc.clone()).collect();
        Ok(BoundKernel { inner: Arc::new(BoundInner { kernel: self.inner.clone(), ptrs, allocs }) })
    }
}

/// A buffer may only be bound to a kernel of the same device (W5).
pub(crate) fn check_same_device(kernel_ordinal: u32, buffer_ordinal: u32) -> Result<(), CudaError> {
    if kernel_ordinal == buffer_ordinal {
        Ok(())
    } else {
        Err(CudaError::InvalidArgument {
            what: format!("a buffer of device {buffer_ordinal} cannot be bound to a kernel of device {kernel_ordinal}"),
        })
    }
}

pub(crate) struct BoundInner {
    pub(crate) kernel: Arc<KernelInner>,
    pub(crate) ptrs: Vec<u64>,
    pub(crate) allocs: Vec<Arc<Allocation>>,
}

/// A kernel with its buffers bound: device pointers plus the allocations that keep them alive.
#[derive(Clone)]
pub struct BoundKernel {
    pub(crate) inner: Arc<BoundInner>,
}

/// The schema a sidecar must carry (E1, design 4): 1002 if it has `index_base_hoists`, else 1001. A pre-E1 runtime
/// compares against 1001 strictly, so it refuses 1002: fail closed.
pub(crate) fn expected_schema(meta: &CudaKernelMeta) -> u32 {
    if meta.index_base_hoists.is_empty() {
        CUDA_META_SCHEMA_VERSION
    } else {
        axc_codegen_cuda::CUDA_META_SCHEMA_INDEX_BASE
    }
}

/// The load rule for the sidecar schema (E1, design 4): accepted iff `schema_version == expected_schema(meta)`.
pub(crate) fn check_schema(meta: &CudaKernelMeta) -> Result<(), CudaError> {
    let want: u32 = expected_schema(meta);
    if meta.schema_version != want {
        return Err(CudaError::MetaSchemaMismatch { got: meta.schema_version, expected: want });
    }
    Ok(())
}

/// E1 (design 3.9): for a schema-1002 sidecar (one with `index_base_hoists`), `xxh3_64(source)` must equal
/// `meta.source_hash`, so the launch check is tied to the text it was emitted with. A 1001 sidecar is not checked: R5's
/// hand variants load their text with the port's 1001 meta on purpose.
pub(crate) fn check_source_hash(art: &CudaKernelArtifact) -> Result<(), CudaError> {
    if art.meta.schema_version != axc_codegen_cuda::CUDA_META_SCHEMA_INDEX_BASE {
        return Ok(());
    }
    let got: u64 = xxhash_rust::xxh3::xxh3_64(art.source.as_bytes());
    if got != art.meta.source_hash {
        return Err(CudaError::SourceHashMismatch { kernel: art.meta.kernel_name.clone(), expected: art.meta.source_hash, got });
    }
    Ok(())
}

impl CudaContext {
    /// Compile CUDA C text for this device without loading it (the compile check of AT-3057).
    /// Returns the image kind and the compiler log; an NVRTC error is `NvrtcCompile`.
    pub fn compile_check(&self, source: &str, opts: &CudaCompileOptions) -> Result<(CompiledImage, String), CudaError> {
        let nvrtc = self.inner.nvrtc.as_ref().ok_or(CudaError::InvalidArgument { what: "this context has no NVRTC".to_owned() })?;
        let image = select_image(opts.arch_override.unwrap_or(self.inner.info.compute_capability), &self.inner.supported_archs)?;
        let (_, log) = nvrtc.compile(source, image, opts)?;
        Ok((image, log))
    }

    /// Compile `art` with NVRTC (through the cubin cache) and load it.
    pub fn load_kernel(&self, art: &CudaKernelArtifact, opts: &CudaCompileOptions) -> Result<CudaKernel, CudaError> {
        let inner = &self.inner;
        check_schema(&art.meta)?;
        check_source_hash(art)?;
        let hoists = crate::index_base::prepare_index_base(&art.meta)?;
        let nvrtc = inner.nvrtc.as_ref().ok_or(CudaError::InvalidArgument { what: "this context has no NVRTC".to_owned() })?;
        let cc = opts.arch_override.unwrap_or(inner.info.compute_capability);
        if cc < art.meta.min_compute_capability {
            return Err(CudaError::UnsupportedComputeCapability {
                cc,
                reason: format!("the kernel needs {}.{}", art.meta.min_compute_capability.0, art.meta.min_compute_capability.1),
            });
        }
        let image = select_image(cc, &inner.supported_archs)?;

        // Block-size limits of the device.
        let wg = art.meta.workgroup_size;
        let product: u64 = u64::from(wg[0]) * u64::from(wg[1]) * u64::from(wg[2]);
        let mb = inner.info.max_block_dim;
        if product > u64::from(inner.info.max_threads_per_block) || wg[0] > mb[0] || wg[1] > mb[1] || wg[2] > mb[2] {
            return Err(CudaError::BlockExceedsDeviceLimit { requested: wg, max: mb });
        }

        let key = cache_key(&art.source, opts, image, inner.info.nvrtc_version, inner.info.driver_version);
        let cached: Option<Vec<u8>> = inner.cache_dir.as_deref().and_then(|d| cache_load(d, key));
        let (bytes, log): (Vec<u8>, String) = match cached {
            Some(b) => (b, String::new()),
            None => {
                let (b, log) = nvrtc.compile(&art.source, image, opts)?;
                if let Some(d) = inner.cache_dir.as_deref() {
                    if let Err(e) = cache_store(d, key, &b) {
                        tracing::debug!("cubin cache write failed: {e}");
                    }
                }
                (b, log)
            }
        };

        inner.enter()?;
        let mut module: Handle = std::ptr::null_mut();
        // SAFETY: `bytes` is a cubin, or NUL-terminated PTX, which cuModuleLoadData accepts.
        let rc = unsafe { (inner.driver.module_load_data)(&mut module, bytes.as_ptr() as *const std::ffi::c_void) };
        inner.check("cuModuleLoadData", rc)?;
        let entry = CString::new(art.meta.entry_point.clone())
            .map_err(|_| CudaError::InvalidArgument { what: "entry point contains NUL".to_owned() })?;
        let mut func: Handle = std::ptr::null_mut();
        // SAFETY: valid module and name.
        let rc = unsafe { (inner.driver.module_get_function)(&mut func, module, entry.as_ptr()) };
        if let Err(e) = inner.check("cuModuleGetFunction", rc) {
            // SAFETY: the module was just loaded and nothing else refers to it.
            unsafe { (inner.driver.module_unload)(module) };
            return Err(e);
        }
        // The kernel's own thread limit can be below the device's (register pressure).
        let mut fmax: i32 = 0;
        // SAFETY: valid function and out-pointer.
        let rc = unsafe { (inner.driver.func_get_attribute)(&mut fmax, crate::ffi::attr::FUNC_MAX_THREADS_PER_BLOCK, func) };
        let limit_check = inner.check("cuFuncGetAttribute", rc).and_then(|()| {
            if product > fmax.max(0) as u64 {
                Err(CudaError::BlockExceedsDeviceLimit { requested: wg, max: [fmax.max(0) as u32, 1, 1] })
            } else {
                Ok(())
            }
        });
        if let Err(e) = limit_check {
            // SAFETY: the module was just loaded and nothing else refers to it.
            unsafe { (inner.driver.module_unload)(module) };
            return Err(e);
        }
        Ok(CudaKernel {
            inner: Arc::new(KernelInner { ctx: inner.clone(), module, func, meta: art.meta.clone(), image, log, hoists }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // W5: the device check `bind` applies, tested directly (one GPU on this box).
    #[test]
    fn w5_bind_rejects_a_buffer_of_another_device() {
        assert!(check_same_device(0, 0).is_ok());
        assert!(matches!(check_same_device(0, 1), Err(CudaError::InvalidArgument { .. })));
        assert!(matches!(check_same_device(3, 0), Err(CudaError::InvalidArgument { .. })));
    }
}
