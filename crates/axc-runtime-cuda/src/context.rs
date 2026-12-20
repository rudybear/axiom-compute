//! The context: device selection, the process-wide allocation cap and device poisoning.

use crate::buffer::{Allocation, DeviceBuffer};
use crate::cache::default_cache_dir;
use crate::error::CudaError;
use crate::ffi::{self, attr, c_buf_to_string, CuResult, Driver, Handle, CUDA_SUCCESS};
use crate::nvml::{IdleReport, IdleSamples, Nvml};
use crate::nvrtc::{self, Nvrtc};
use crate::stream::CommandStream;
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::ffi::c_char;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// Default process-wide cap on live device bytes: 40 GiB (42.9e9 bytes, below 50 GB either way).
pub const DEFAULT_ALLOC_CAP_BYTES: u64 = 40 << 30;

static ALLOC_CAP: AtomicU64 = AtomicU64::new(DEFAULT_ALLOC_CAP_BYTES);
static LIVE_BYTES: AtomicU64 = AtomicU64::new(0);

/// Set the process-wide allocation cap (hard rule: tests set 1 GiB).
pub fn set_process_alloc_cap(bytes: u64) {
    ALLOC_CAP.store(bytes, Ordering::SeqCst);
}

/// The current process-wide allocation cap.
pub fn process_alloc_cap() -> u64 {
    ALLOC_CAP.load(Ordering::SeqCst)
}

/// Device bytes currently allocated through this runtime, across all contexts.
pub fn process_live_alloc_bytes() -> u64 {
    LIVE_BYTES.load(Ordering::SeqCst)
}

/// Reserve `bytes` against the cap, or fail without touching the driver.
pub(crate) fn reserve_bytes(bytes: u64) -> Result<(), CudaError> {
    let cap = ALLOC_CAP.load(Ordering::SeqCst);
    let mut live = LIVE_BYTES.load(Ordering::SeqCst);
    loop {
        let wanted = live.checked_add(bytes);
        if wanted.is_none_or(|w| w > cap) {
            return Err(CudaError::AllocationCapExceeded { requested: bytes, live, cap });
        }
        match LIVE_BYTES.compare_exchange(live, live + bytes, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return Ok(()),
            Err(now) => live = now,
        }
    }
}

/// Give back a reservation.
pub(crate) fn release_bytes(bytes: u64) {
    LIVE_BYTES.fetch_sub(bytes, Ordering::SeqCst);
}

/// Check that `bytes` more (host copies, for example) would still fit under the cap, without
/// reserving anything.
pub(crate) fn check_headroom(bytes: u64) -> Result<(), CudaError> {
    let cap = ALLOC_CAP.load(Ordering::SeqCst);
    let live = LIVE_BYTES.load(Ordering::SeqCst);
    if live.checked_add(bytes).is_none_or(|w| w > cap) {
        return Err(CudaError::AllocationCapExceeded { requested: bytes, live, cap });
    }
    Ok(())
}

/// First sticky error per CUDA ordinal. The primary context is shared process-wide, so one
/// sticky error poisons every `CudaContext` on that device.
static POISONED: Mutex<BTreeMap<u32, String>> = Mutex::new(BTreeMap::new());

fn poison(ordinal: u32, first_error: String) {
    POISONED.lock().entry(ordinal).or_insert(first_error);
}

/// The device ordinal: the option, else the `AXC_CUDA_DEVICE_INDEX` value, else 0. An unparsable
/// variable is an error, never a silent fall back to device 0 (W13).
pub(crate) fn device_ordinal(option: Option<u32>, env: Option<&str>) -> Result<u32, CudaError> {
    if let Some(i) = option {
        return Ok(i);
    }
    match env {
        None => Ok(0),
        Some(s) => s.trim().parse::<u32>().map_err(|_| CudaError::InvalidArgument {
            what: format!("AXC_CUDA_DEVICE_INDEX=`{s}` is not a device ordinal (a non-negative integer)"),
        }),
    }
}

/// Options for [`CudaContext::new`].
#[derive(Clone, Debug, Default)]
pub struct CudaContextOptions {
    /// CUDA ordinal; else `AXC_CUDA_DEVICE_INDEX`, else 0.
    pub device_index: Option<u32>,
    /// libcuda path; else `AXC_CUDA_DRIVER_LIB`, else `libcuda.so.1`.
    pub driver_lib: Option<PathBuf>,
    /// libnvrtc path; else `AXC_NVRTC_LIB`, else the candidate sonames.
    pub nvrtc_lib: Option<PathBuf>,
    /// Cubin cache directory; else `$XDG_CACHE_HOME/axc/cuda`. Use [`CudaContextOptions::no_cache`]
    /// to disable.
    pub cubin_cache_dir: Option<PathBuf>,
    /// Disable the cubin cache entirely.
    pub disable_cache: bool,
}

impl CudaContextOptions {
    /// These options with the cubin cache turned off.
    pub fn no_cache(mut self) -> Self {
        self.disable_cache = true;
        self
    }
}

/// What the device and toolchain are.
#[derive(Clone, Debug)]
pub struct CudaDeviceInfo {
    pub name: String,
    pub compute_capability: (u32, u32),
    pub sm_count: u32,
    pub warp_size: u32,
    pub max_threads_per_block: u32,
    pub max_block_dim: [u32; 3],
    pub max_grid_dim: [u32; 3],
    pub shared_mem_per_block: u32,
    pub total_mem_bytes: u64,
    pub driver_version: u32,
    pub nvrtc_version: (u32, u32),
    pub nvrtc_path: PathBuf,
    pub pci_bus_id: String,
}

pub(crate) struct Inner {
    pub(crate) driver: Driver,
    pub(crate) ctx: Handle,
    pub(crate) dev: i32,
    pub(crate) ordinal: u32,
    pub(crate) info: CudaDeviceInfo,
    pub(crate) nvrtc: Option<Nvrtc>,
    pub(crate) supported_archs: Vec<u32>,
    pub(crate) cache_dir: Option<PathBuf>,
    nvml: OnceLock<Option<Nvml>>,
}

// SAFETY: raw handles of the shared primary context; all use goes through the driver, which is thread-safe.
unsafe impl Send for Inner {}
// SAFETY: as above; the fields are immutable after construction (`nvml` is a `OnceLock`).
unsafe impl Sync for Inner {}

impl Inner {
    /// Translate a driver result, poisoning the device on a sticky error.
    pub(crate) fn check(&self, call: &'static str, rc: CuResult) -> Result<(), CudaError> {
        if rc == CUDA_SUCCESS {
            return Ok(());
        }
        let name = self.driver.error_name(rc);
        if ffi::is_sticky(rc) {
            poison(self.ordinal, format!("{call}: {name} ({rc})"));
        }
        Err(CudaError::Driver { call, code: rc, name })
    }

    /// `ContextPoisoned` when an earlier sticky error hit this device.
    pub(crate) fn ensure_healthy(&self) -> Result<(), CudaError> {
        match POISONED.lock().get(&self.ordinal) {
            Some(first) => Err(CudaError::ContextPoisoned { first_error: first.clone() }),
            None => Ok(()),
        }
    }

    /// Poison check, then make this device's primary context current on the calling thread.
    pub(crate) fn enter(&self) -> Result<(), CudaError> {
        self.ensure_healthy()?;
        self.make_current()
    }

    /// Make this device's primary context current on the calling thread. Always calls the driver:
    /// a cached "already current" flag goes stale when another library (torch, say) changes the
    /// thread's current context in between, and `cuCtxSetCurrent` is cheap.
    pub(crate) fn make_current(&self) -> Result<(), CudaError> {
        // SAFETY: `ctx` is the retained primary context of this device.
        let rc = unsafe { (self.driver.ctx_set_current)(self.ctx) };
        self.check("cuCtxSetCurrent", rc)
    }

    fn nvml(&self) -> Option<&Nvml> {
        self.nvml.get_or_init(Nvml::open).as_ref()
    }

    /// One idle look (about a second when NVML is there).
    pub(crate) fn idle_samples(&self) -> IdleSamples {
        match self.nvml() {
            Some(n) => n.sample(&self.info.pci_bus_id),
            None => IdleSamples { own_pid: std::process::id(), ..IdleSamples::default() },
        }
    }

    pub(crate) fn idle_report(&self) -> IdleReport {
        IdleReport::from_samples(&self.idle_samples())
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        // SAFETY: balances the retain in `new`.
        unsafe { (self.driver.primary_ctx_release)(self.dev) };
    }
}

/// A CUDA device, its primary context, and the NVRTC used to compile for it. Cheap to clone.
#[derive(Clone)]
pub struct CudaContext {
    pub(crate) inner: Arc<Inner>,
}

impl CudaContext {
    /// Open libcuda, pick the device, retain its primary context, and load NVRTC.
    pub fn new(opts: CudaContextOptions) -> Result<Self, CudaError> {
        let (driver, driver_version) = Driver::load(opts.driver_lib.as_deref())?;
        let ordinal: u32 = device_ordinal(opts.device_index, std::env::var("AXC_CUDA_DEVICE_INDEX").ok().as_deref())?;
        let chk = |call: &'static str, rc: CuResult| -> Result<(), CudaError> {
            if rc == CUDA_SUCCESS {
                Ok(())
            } else {
                Err(CudaError::Driver { call, code: rc, name: driver.error_name(rc) })
            }
        };
        let mut count: i32 = 0;
        // SAFETY (all driver calls below): valid out-pointers and buffers of the stated sizes.
        chk("cuDeviceGetCount", unsafe { (driver.device_get_count)(&mut count) })?;
        if ordinal as i32 >= count {
            return Err(CudaError::NoDevice);
        }
        let mut dev: i32 = 0;
        chk("cuDeviceGet", unsafe { (driver.device_get)(&mut dev, ordinal as i32) })?;
        let attribute = |a: i32| -> Result<u32, CudaError> {
            let mut v: i32 = 0;
            chk("cuDeviceGetAttribute", unsafe { (driver.device_get_attribute)(&mut v, a, dev) })?;
            Ok(v.max(0) as u32)
        };
        let cc = (attribute(attr::COMPUTE_CAPABILITY_MAJOR)?, attribute(attr::COMPUTE_CAPABILITY_MINOR)?);
        if cc < (8, 0) {
            return Err(CudaError::UnsupportedComputeCapability {
                cc,
                reason: "the CUDA backend needs compute capability 8.0 or newer".to_owned(),
            });
        }
        let warp_size = attribute(attr::WARP_SIZE)?;
        if warp_size != 32 {
            return Err(CudaError::UnsupportedWarpSize { got: warp_size });
        }
        let mut name_buf = [0 as c_char; 256];
        chk("cuDeviceGetName", unsafe { (driver.device_get_name)(name_buf.as_mut_ptr(), 256, dev) })?;
        let mut bus_buf = [0 as c_char; 64];
        chk("cuDeviceGetPCIBusId", unsafe { (driver.device_get_pci_bus_id)(bus_buf.as_mut_ptr(), 64, dev) })?;
        let mut total: usize = 0;
        chk("cuDeviceTotalMem", unsafe { (driver.device_total_mem)(&mut total, dev) })?;

        let nv: Nvrtc = nvrtc::open_best(opts.nvrtc_lib.as_deref(), driver_version.max(0) as u32)?;
        let supported_archs: Vec<u32> = nv.supported_archs()?;

        let info = CudaDeviceInfo {
            name: c_buf_to_string(&name_buf),
            compute_capability: cc,
            sm_count: attribute(attr::MULTIPROCESSOR_COUNT)?,
            warp_size,
            max_threads_per_block: attribute(attr::MAX_THREADS_PER_BLOCK)?,
            max_block_dim: [attribute(attr::MAX_BLOCK_DIM_X)?, attribute(attr::MAX_BLOCK_DIM_Y)?, attribute(attr::MAX_BLOCK_DIM_Z)?],
            max_grid_dim: [attribute(attr::MAX_GRID_DIM_X)?, attribute(attr::MAX_GRID_DIM_Y)?, attribute(attr::MAX_GRID_DIM_Z)?],
            shared_mem_per_block: attribute(attr::MAX_SHARED_MEMORY_PER_BLOCK)?,
            total_mem_bytes: total as u64,
            driver_version: driver_version.max(0) as u32,
            nvrtc_version: nv.version(),
            nvrtc_path: nv.path().to_path_buf(),
            pci_bus_id: c_buf_to_string(&bus_buf),
        };
        let mut ctx: Handle = std::ptr::null_mut();
        chk("cuDevicePrimaryCtxRetain", unsafe { (driver.primary_ctx_retain)(&mut ctx, dev) })?;

        let cache_dir = if opts.disable_cache { None } else { opts.cubin_cache_dir.or_else(default_cache_dir) };
        let inner = Inner {
            driver,
            ctx,
            dev,
            ordinal,
            info,
            nvrtc: Some(nv),
            supported_archs,
            cache_dir,
            nvml: OnceLock::new(),
        };
        let ctx = CudaContext { inner: Arc::new(inner) };
        ctx.inner.enter()?;
        Ok(ctx)
    }

    /// A context over the stub driver table of the unit tests; no GPU is touched.
    #[cfg(test)]
    pub(crate) fn fake(ordinal: u32) -> CudaContext {
        CudaContext::fake_with(ordinal, |_| {})
    }

    /// As [`CudaContext::fake`], and `tweak` may replace driver entries (programmable stubs).
    /// Every test that uses this, the stub table or `ffi::fake::CALLS` holds [`FAKE_DRIVER_LOCK`].
    #[cfg(test)]
    pub(crate) fn fake_with(ordinal: u32, tweak: impl FnOnce(&mut ffi::Driver)) -> CudaContext {
        let mut driver = ffi::fake::table();
        tweak(&mut driver);
        let inner = Inner {
            driver,
            ctx: 0x10 as Handle,
            dev: 0,
            ordinal,
            info: CudaDeviceInfo {
                name: "fake".to_owned(),
                compute_capability: (12, 0),
                sm_count: 1,
                warp_size: 32,
                max_threads_per_block: 1024,
                max_block_dim: [1024, 1024, 64],
                max_grid_dim: [u32::MAX, 65535, 65535],
                shared_mem_per_block: 49152,
                total_mem_bytes: 1 << 30,
                driver_version: 13000,
                nvrtc_version: (12, 9),
                nvrtc_path: PathBuf::new(),
                pci_bus_id: String::new(),
            },
            nvrtc: None,
            supported_archs: Vec::new(),
            cache_dir: None,
            nvml: OnceLock::new(),
        };
        CudaContext { inner: Arc::new(inner) }
    }

    /// The device and toolchain this context uses.
    pub fn device_info(&self) -> &CudaDeviceInfo {
        &self.inner.info
    }

    /// Allocate exactly `bytes` of device memory (zero is rejected).
    ///
    /// Fails with `AllocationCapExceeded` before calling the driver when the process-wide
    /// live total plus `bytes` would pass the cap.
    pub fn alloc(&self, bytes: u64) -> Result<DeviceBuffer, CudaError> {
        if bytes == 0 {
            return Err(CudaError::InvalidArgument { what: "cannot allocate 0 bytes".to_owned() });
        }
        reserve_bytes(bytes)?;
        let result = (|| {
            self.inner.enter()?;
            let mut ptr: u64 = 0;
            // SAFETY: valid out-pointer.
            let rc = unsafe { (self.inner.driver.mem_alloc)(&mut ptr, bytes as usize) };
            self.inner.check("cuMemAlloc", rc)?;
            Ok(ptr)
        })();
        match result {
            Ok(ptr) => Ok(DeviceBuffer::from_allocation(Allocation::new(self.inner.clone(), ptr, bytes))),
            Err(e) => {
                release_bytes(bytes);
                Err(e)
            }
        }
    }

    /// A new private non-blocking stream.
    pub fn command_stream(&self) -> Result<CommandStream, CudaError> {
        CommandStream::new(self.inner.clone())
    }
}

/// The one lock of every unit test that touches the fake driver table, `ffi::fake::CALLS` or a
/// programmable stub's statics (B2): they all share process-global counters.
#[cfg(test)]
pub(crate) static FAKE_DRIVER_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::Ordering::SeqCst;

    /// Restores the default cap when a test ends, even by panic.
    struct CapGuard;
    impl Drop for CapGuard {
        fn drop(&mut self) {
            set_process_alloc_cap(DEFAULT_ALLOC_CAP_BYTES);
        }
    }

    unsafe extern "C" fn fake_alloc_ok(ptr: *mut u64, _bytes: usize) -> CuResult {
        ffi::fake::CALLS.fetch_add(1, SeqCst);
        *ptr = 0x7000_0000;
        CUDA_SUCCESS
    }

    // AT-3062: the process-wide cap, with a fake driver that records every call.
    #[test]
    fn at_3062_a_2_mib_alloc_under_a_1_mib_cap_fails_before_any_driver_call() {
        let _l = FAKE_DRIVER_LOCK.lock();
        let _g = CapGuard;
        set_process_alloc_cap(1 << 20);
        let ctx = CudaContext::fake(0);
        ffi::fake::CALLS.store(0, SeqCst);
        let live_before = process_live_alloc_bytes();
        match ctx.alloc(2 << 20) {
            Err(CudaError::AllocationCapExceeded { requested, cap, .. }) => {
                assert_eq!(requested, 2 << 20);
                assert_eq!(cap, 1 << 20);
            }
            Err(other) => panic!("expected AllocationCapExceeded, got {other:?}"),
            Ok(_) => panic!("expected AllocationCapExceeded, got a buffer"),
        }
        assert_eq!(ffi::fake::CALLS.load(SeqCst), 0, "the driver must not be called");
        assert_eq!(process_live_alloc_bytes(), live_before, "a refused allocation reserves nothing");
    }

    #[test]
    fn at_3062_the_counter_is_shared_by_two_contexts() {
        let _l = FAKE_DRIVER_LOCK.lock();
        let _g = CapGuard;
        set_process_alloc_cap(1 << 20);
        let mut a = CudaContext::fake(0);
        let mut b = CudaContext::fake(1);
        for c in [&mut a, &mut b] {
            let inner = Arc::get_mut(&mut c.inner).expect("sole owner");
            inner.driver.mem_alloc = fake_alloc_ok;
        }
        let base = process_live_alloc_bytes();
        let first = a.alloc(600 << 10).expect("600 KiB fits under 1 MiB");
        assert_eq!(process_live_alloc_bytes(), base + (600 << 10));
        ffi::fake::CALLS.store(0, SeqCst);
        match b.alloc(600 << 10) {
            Err(CudaError::AllocationCapExceeded { live, .. }) => assert_eq!(live, base + (600 << 10)),
            Err(other) => panic!("expected AllocationCapExceeded, got {other:?}"),
            Ok(_) => panic!("the second context must see the first one's bytes"),
        }
        assert_eq!(ffi::fake::CALLS.load(SeqCst), 0);
        drop(first);
        assert_eq!(process_live_alloc_bytes(), base, "dropping the buffer gives its bytes back");
        let _ok = b.alloc(600 << 10).expect("fits again after the first was freed");
    }

    #[test]
    fn at_3062_headroom_check_counts_host_copies() {
        let _l = FAKE_DRIVER_LOCK.lock();
        let _g = CapGuard;
        set_process_alloc_cap(1 << 20);
        assert!(check_headroom(1 << 19).is_ok());
        assert!(matches!(check_headroom(2 << 20), Err(CudaError::AllocationCapExceeded { .. })));
    }

    // W13: an unparsable AXC_CUDA_DEVICE_INDEX is an error.
    #[test]
    fn w13_device_ordinal_parsing() {
        assert_eq!(device_ordinal(None, None).unwrap(), 0);
        assert_eq!(device_ordinal(None, Some("2")).unwrap(), 2);
        assert_eq!(device_ordinal(Some(1), Some("garbage")).unwrap(), 1, "the option wins");
        for bad in ["x", "", "-1", "1.5", "0x1"] {
            assert!(matches!(device_ordinal(None, Some(bad)), Err(CudaError::InvalidArgument { .. })), "{bad:?}");
        }
    }

    #[test]
    fn poisoning_is_per_device_and_sticky() {
        let _l = FAKE_DRIVER_LOCK.lock();
        let a = CudaContext::fake(900);
        let b = CudaContext::fake(900);
        let other = CudaContext::fake(901);
        assert!(a.inner.ensure_healthy().is_ok());
        poison(900, "first".to_owned());
        poison(900, "second".to_owned());
        for c in [&a, &b] {
            match c.inner.ensure_healthy() {
                Err(CudaError::ContextPoisoned { first_error }) => assert_eq!(first_error, "first"),
                other => panic!("expected ContextPoisoned, got {other:?}"),
            }
        }
        assert!(other.inner.ensure_healthy().is_ok());
    }
}
