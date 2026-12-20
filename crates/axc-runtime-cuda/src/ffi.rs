//! Raw CUDA driver bindings, resolved at run time through `cuGetProcAddress_v2`.
//!
//! Only `cuInit`, `cuDriverGetVersion` and `cuGetProcAddress_v2` are looked up by name. Every
//! other entry point is requested for CUDA 12.0, which resolves the versioned symbols
//! (`cuMemAlloc` to `cuMemAlloc_v2`, and so on) without caring which `_vN` the installed
//! header would have picked.

use crate::error::CudaError;
use libloading::Library;
use std::ffi::{c_char, c_void, CStr, CString};
use std::path::Path;

pub(crate) type CuResult = i32;
pub(crate) type Handle = *mut c_void;

/// `CUDA_SUCCESS`.
pub(crate) const CUDA_SUCCESS: CuResult = 0;
/// `CUDA_ERROR_NOT_READY`: the work an event stands for has not finished. Not an error; never sticky.
pub(crate) const CUDA_ERROR_NOT_READY: CuResult = 600;

/// The CUDA version `cuGetProcAddress_v2` resolves symbols for.
const PROC_ADDRESS_CUDA_VERSION: i32 = 12000;

/// `CU_STREAM_NON_BLOCKING`.
pub(crate) const STREAM_NON_BLOCKING: u32 = 1;
/// `CU_EVENT_DEFAULT`.
pub(crate) const EVENT_DEFAULT: u32 = 0;
/// `CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING`.
pub(crate) const EVENT_BLOCKING_NO_TIMING: u32 = 1 | 2;

/// Device attributes (`CUdevice_attribute`).
pub(crate) mod attr {
    /// `CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK` (a function attribute, not a device one).
    pub const FUNC_MAX_THREADS_PER_BLOCK: i32 = 0;
    pub const MAX_THREADS_PER_BLOCK: i32 = 1;
    pub const MAX_BLOCK_DIM_X: i32 = 2;
    pub const MAX_BLOCK_DIM_Y: i32 = 3;
    pub const MAX_BLOCK_DIM_Z: i32 = 4;
    pub const MAX_GRID_DIM_X: i32 = 5;
    pub const MAX_GRID_DIM_Y: i32 = 6;
    pub const MAX_GRID_DIM_Z: i32 = 7;
    pub const MAX_SHARED_MEMORY_PER_BLOCK: i32 = 8;
    pub const WARP_SIZE: i32 = 10;
    pub const MULTIPROCESSOR_COUNT: i32 = 16;
    pub const COMPUTE_CAPABILITY_MAJOR: i32 = 75;
    pub const COMPUTE_CAPABILITY_MINOR: i32 = 76;
}

/// Errors after which the context cannot be trusted any more (the CUDA "sticky" errors).
pub(crate) fn is_sticky(code: CuResult) -> bool {
    matches!(code, 214 | 700 | 702 | 710 | 714 | 715 | 716 | 717 | 718 | 719 | 999)
}

/// Declares the driver function table, its loader, and (in tests) a table of stubs.
macro_rules! driver_api {
    ($( $field:ident = $sym:literal ( $($an:ident : $at:ty),* ); )*) => {
        /// The resolved driver entry points.
        pub(crate) struct Driver {
            $( pub(crate) $field: unsafe extern "C" fn($($at),*) -> CuResult, )*
            _lib: Option<Library>,
        }

        // SAFETY: the table holds plain function pointers and the library handle that keeps them valid.
        unsafe impl Send for Driver {}
        // SAFETY: as above; the driver API is thread-safe and the table is never mutated after load.
        unsafe impl Sync for Driver {}

        impl Driver {
            fn resolve_all(
                lib: Library,
                get_proc: unsafe extern "C" fn(*const c_char, *mut *mut c_void, i32, u64, *mut i32) -> CuResult,
                label: &str,
            ) -> Result<Driver, CudaError> {
                $(
                    let $field: unsafe extern "C" fn($($at),*) -> CuResult = {
                        let name = CString::new($sym).expect("symbol names have no NUL");
                        let mut p: *mut c_void = std::ptr::null_mut();
                        let mut status: i32 = 0;
                        // SAFETY: `name` is NUL-terminated and `p`/`status` are valid out-pointers.
                        let rc = unsafe { get_proc(name.as_ptr(), &mut p, PROC_ADDRESS_CUDA_VERSION, 0, &mut status) };
                        if rc != CUDA_SUCCESS || p.is_null() {
                            return Err(CudaError::SymbolMissing { lib: label.to_owned(), symbol: $sym.to_owned() });
                        }
                        // SAFETY: the driver returned the address of `$sym`, whose C signature
                        // is the one declared here.
                        unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($at),*) -> CuResult>(p) }
                    };
                )*
                Ok(Driver { $( $field, )* _lib: Some(lib) })
            }
        }

        /// Stub table for host-logic unit tests: every call counts itself and succeeds.
        #[cfg(test)]
        pub(crate) mod fake {
            use super::*;
            pub(crate) static CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            $(
                #[allow(unused_variables)]
                pub(crate) unsafe extern "C" fn $field($($an: $at),*) -> CuResult {
                    CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    CUDA_SUCCESS
                }
            )*
            pub(crate) fn table() -> Driver {
                Driver { $( $field: $field, )* _lib: None }
            }
        }
    };
}

driver_api! {
    device_get_count = "cuDeviceGetCount"(n: *mut i32);
    device_get = "cuDeviceGet"(dev: *mut i32, ordinal: i32);
    device_get_name = "cuDeviceGetName"(name: *mut c_char, len: i32, dev: i32);
    device_get_attribute = "cuDeviceGetAttribute"(out: *mut i32, attrib: i32, dev: i32);
    device_total_mem = "cuDeviceTotalMem"(bytes: *mut usize, dev: i32);
    device_get_pci_bus_id = "cuDeviceGetPCIBusId"(out: *mut c_char, len: i32, dev: i32);
    primary_ctx_retain = "cuDevicePrimaryCtxRetain"(ctx: *mut Handle, dev: i32);
    primary_ctx_release = "cuDevicePrimaryCtxRelease"(dev: i32);
    ctx_set_current = "cuCtxSetCurrent"(ctx: Handle);
    module_load_data = "cuModuleLoadData"(module: *mut Handle, image: *const c_void);
    module_unload = "cuModuleUnload"(module: Handle);
    module_get_function = "cuModuleGetFunction"(func: *mut Handle, module: Handle, name: *const c_char);
    func_get_attribute = "cuFuncGetAttribute"(out: *mut i32, attrib: i32, func: Handle);
    mem_alloc = "cuMemAlloc"(ptr: *mut u64, bytes: usize);
    mem_free = "cuMemFree"(ptr: u64);
    memcpy_htod_async = "cuMemcpyHtoDAsync"(dst: u64, src: *const c_void, bytes: usize, stream: Handle);
    memcpy_dtoh_async = "cuMemcpyDtoHAsync"(dst: *mut c_void, src: u64, bytes: usize, stream: Handle);
    memset_d8_async = "cuMemsetD8Async"(dst: u64, value: u8, bytes: usize, stream: Handle);
    stream_create = "cuStreamCreate"(stream: *mut Handle, flags: u32);
    stream_destroy = "cuStreamDestroy"(stream: Handle);
    stream_synchronize = "cuStreamSynchronize"(stream: Handle);
    launch_kernel = "cuLaunchKernel"(f: Handle, gx: u32, gy: u32, gz: u32, bx: u32, by: u32, bz: u32, shared: u32, stream: Handle, params: *mut *mut c_void, extra: *mut *mut c_void);
    event_create = "cuEventCreate"(ev: *mut Handle, flags: u32);
    event_destroy = "cuEventDestroy"(ev: Handle);
    event_record = "cuEventRecord"(ev: Handle, stream: Handle);
    event_synchronize = "cuEventSynchronize"(ev: Handle);
    event_query = "cuEventQuery"(ev: Handle);
    event_elapsed_time = "cuEventElapsedTime"(ms: *mut f32, start: Handle, end: Handle);
    get_error_name = "cuGetErrorName"(code: i32, out: *mut *const c_char);
}

/// The candidate names tried for libcuda, in order, after an explicit path or the environment.
pub(crate) fn driver_lib_candidates(explicit: Option<&Path>) -> Vec<String> {
    if let Some(p) = explicit {
        return vec![p.to_string_lossy().into_owned()];
    }
    if let Ok(p) = std::env::var("AXC_CUDA_DRIVER_LIB") {
        if !p.is_empty() {
            return vec![p];
        }
    }
    vec!["libcuda.so.1".to_owned()]
}

impl Driver {
    /// Open libcuda and resolve every entry point.
    pub(crate) fn load(explicit: Option<&Path>) -> Result<(Driver, i32), CudaError> {
        let tried: Vec<String> = driver_lib_candidates(explicit);
        let mut lib: Option<(Library, String)> = None;
        for name in &tried {
            // SAFETY: loading libcuda runs its initialisers, which is the point.
            if let Ok(l) = unsafe { Library::new(name) } {
                lib = Some((l, name.clone()));
                break;
            }
        }
        let (lib, label) = lib.ok_or(CudaError::LibraryNotFound { lib: "libcuda".to_owned(), tried })?;
        type InitFn = unsafe extern "C" fn(u32) -> CuResult;
        type VerFn = unsafe extern "C" fn(*mut i32) -> CuResult;
        type ProcFn = unsafe extern "C" fn(*const c_char, *mut *mut c_void, i32, u64, *mut i32) -> CuResult;
        let missing = |s: &str| CudaError::SymbolMissing { lib: label.clone(), symbol: s.to_owned() };
        // SAFETY: the three named symbols have exactly these C signatures.
        let (init, ver, get_proc): (InitFn, VerFn, ProcFn) = unsafe {
            let init = *lib.get::<InitFn>(b"cuInit\0").map_err(|_| missing("cuInit"))?;
            let ver = *lib.get::<VerFn>(b"cuDriverGetVersion\0").map_err(|_| missing("cuDriverGetVersion"))?;
            let gp = *lib
                .get::<ProcFn>(b"cuGetProcAddress_v2\0")
                .map_err(|_| missing("cuGetProcAddress_v2"))?;
            (init, ver, gp)
        };
        // SAFETY: plain calls with valid arguments.
        let rc = unsafe { init(0) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::Driver { call: "cuInit", code: rc, name: format!("error {rc}") });
        }
        let mut v: i32 = 0;
        // SAFETY: `v` is a valid out-pointer.
        let rc = unsafe { ver(&mut v) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError::Driver { call: "cuDriverGetVersion", code: rc, name: format!("error {rc}") });
        }
        let d = Driver::resolve_all(lib, get_proc, &label)?;
        Ok((d, v))
    }

    /// `cuGetErrorName` for `code`, or a generic text.
    pub(crate) fn error_name(&self, code: CuResult) -> String {
        let mut p: *const c_char = std::ptr::null();
        // SAFETY: `p` is a valid out-pointer; the driver returns a static string or null.
        let rc = unsafe { (self.get_error_name)(code, &mut p) };
        if rc == CUDA_SUCCESS && !p.is_null() {
            // SAFETY: non-null, NUL-terminated static string owned by the driver.
            unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
        } else {
            format!("CUDA error {code}")
        }
    }
}

/// Parse a NUL-terminated buffer written by the driver.
pub(crate) fn c_buf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf.iter().take_while(|&&c| c != 0).map(|&c| c as u8).collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

