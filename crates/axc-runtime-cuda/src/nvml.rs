//! NVML, used only by the idle policy. Optional: without it the policy cannot measure.

use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};

/// What the device was doing when it was checked.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdleReport {
    /// Process ids (other than this process) with a compute context on the device.
    pub other_compute_pids: Vec<u32>,
    /// Process ids (other than this process) with a graphics context on the device, which is what
    /// Vulkan compute in another process shows up as.
    pub other_graphics_pids: Vec<u32>,
    /// GPU utilisation in percent, when NVML could say.
    pub gpu_util_percent: Option<u32>,
    /// Whether NVML was available at all.
    pub nvml_available: bool,
}

impl IdleReport {
    /// NVML answered, no foreign compute or graphics process, and utilisation was **read** as 0.
    /// An unavailable utilisation reading is not idle (W3: the check fails closed).
    pub fn is_idle(&self) -> bool {
        self.nvml_available
            && self.other_compute_pids.is_empty()
            && self.other_graphics_pids.is_empty()
            && self.gpu_util_percent == Some(0)
    }

    /// Whether the report carries everything `is_idle` needs: NVML answered and utilisation was read.
    pub fn is_complete(&self) -> bool {
        self.nvml_available && self.gpu_util_percent.is_some()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ProcessInfo {
    pid: c_uint,
    used_gpu_memory: u64,
    gpu_instance_id: c_uint,
    compute_instance_id: c_uint,
}

#[repr(C)]
#[derive(Default)]
struct Utilization {
    gpu: c_uint,
    memory: c_uint,
}

const NVML_SUCCESS: c_int = 0;
const NVML_ERROR_INSUFFICIENT_SIZE: c_int = 7;

/// An initialised NVML.
pub(crate) struct Nvml {
    handle_by_bus_id: unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int,
    procs: unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut ProcessInfo) -> c_int,
    graphics_procs: unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut ProcessInfo) -> c_int,
    util: unsafe extern "C" fn(*mut c_void, *mut Utilization) -> c_int,
    shutdown: unsafe extern "C" fn() -> c_int,
    _lib: Library,
}

// SAFETY: plain function pointers plus the library that keeps them valid; NVML is thread-safe.
unsafe impl Send for Nvml {}
// SAFETY: as above; no state is mutated after `open`.
unsafe impl Sync for Nvml {}

impl Nvml {
    /// Open `libnvidia-ml.so.1` and initialise it; `None` when anything is missing.
    pub(crate) fn open() -> Option<Nvml> {
        // SAFETY: loading NVML runs its initialisers.
        let lib = unsafe { Library::new("libnvidia-ml.so.1") }.ok()?;
        // SAFETY: the named symbols have these C signatures (nvml.h).
        unsafe {
            let init = *lib.get::<unsafe extern "C" fn() -> c_int>(b"nvmlInit_v2\0").ok()?;
            let handle_by_bus_id = *lib
                .get::<unsafe extern "C" fn(*const c_char, *mut *mut c_void) -> c_int>(b"nvmlDeviceGetHandleByPciBusId_v2\0")
                .ok()?;
            let procs = *lib
                .get::<unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut ProcessInfo) -> c_int>(b"nvmlDeviceGetComputeRunningProcesses_v3\0")
                .ok()?;
            let graphics_procs = *lib
                .get::<unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut ProcessInfo) -> c_int>(b"nvmlDeviceGetGraphicsRunningProcesses_v3\0")
                .ok()?;
            let util = *lib
                .get::<unsafe extern "C" fn(*mut c_void, *mut Utilization) -> c_int>(b"nvmlDeviceGetUtilizationRates\0")
                .ok()?;
            let shutdown = *lib.get::<unsafe extern "C" fn() -> c_int>(b"nvmlShutdown\0").ok()?;
            if init() != NVML_SUCCESS {
                return None;
            }
            Some(Nvml { handle_by_bus_id, procs, graphics_procs, util, shutdown, _lib: lib })
        }
    }

    /// Measure the device with PCI bus id `bus_id`, ignoring this process.
    pub(crate) fn report(&self, bus_id: &str) -> IdleReport {
        let mut rep = IdleReport { nvml_available: true, ..IdleReport::default() };
        let Ok(c_id) = CString::new(bus_id) else { return IdleReport::default() };
        let mut dev: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid C string and out-pointer.
        if unsafe { (self.handle_by_bus_id)(c_id.as_ptr(), &mut dev) } != NVML_SUCCESS {
            return IdleReport::default();
        }
        let (Some(compute), Some(graphics)) = (self.pids(dev, self.procs), self.pids(dev, self.graphics_procs)) else {
            // A failed process query means we cannot say what else is running: report "unavailable".
            return IdleReport::default();
        };
        rep.other_compute_pids = compute;
        rep.other_graphics_pids = graphics;
        let mut u = Utilization::default();
        // SAFETY: valid out-pointer.
        if unsafe { (self.util)(dev, &mut u) } == NVML_SUCCESS {
            rep.gpu_util_percent = Some(u.gpu);
        }
        rep
    }
}

impl Nvml {
    /// The pids other than ours that `query` lists for `dev`; `None` if NVML failed.
    fn pids(&self, dev: *mut c_void, query: unsafe extern "C" fn(*mut c_void, *mut c_uint, *mut ProcessInfo) -> c_int) -> Option<Vec<u32>> {
        let mut cap: usize = 16;
        loop {
            let mut count: c_uint = cap as c_uint;
            let mut infos: Vec<ProcessInfo> = vec![ProcessInfo::default(); cap];
            // SAFETY: `infos` holds `count` entries.
            let rc = unsafe { query(dev, &mut count, infos.as_mut_ptr()) };
            if rc == NVML_ERROR_INSUFFICIENT_SIZE {
                cap = (count as usize).max(cap * 2);
                continue;
            }
            if rc != NVML_SUCCESS {
                return None;
            }
            let me = std::process::id();
            return Some(infos.iter().take(count as usize).map(|i| i.pid).filter(|&p| p != me).collect());
        }
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        // SAFETY: balances the nvmlInit_v2 in `open`.
        unsafe { (self.shutdown)() };
    }
}
