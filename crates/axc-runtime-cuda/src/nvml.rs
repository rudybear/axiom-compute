//! NVML, used only by the idle policy. Optional: without it the policy cannot measure.

use libloading::Library;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};

/// Utilisation samples per look, and the gap between them (a 1 s window).
pub const IDLE_SAMPLES: usize = 10;
pub const IDLE_SAMPLE_GAP_MS: u64 = 100;
/// The window's maximum utilisation may be this high and still count as idle (display compositors).
pub const IDLE_MAX_UTIL_PERCENT: u32 = 2;

/// Raw readings of one idle look, before any decision (design section 7.1, r4.4 idle rule).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdleSamples {
    /// Whether NVML answered at all.
    pub nvml_available: bool,
    /// This process's id; compute processes with this pid are not foreign.
    pub own_pid: u32,
    /// Every process listed by `nvmlDeviceGetComputeRunningProcesses`, ours included.
    pub compute_pids: Vec<u32>,
    /// Every process listed by `nvmlDeviceGetGraphicsRunningProcesses`. Recorded, never decisive.
    pub graphics_pids: Vec<u32>,
    /// GPU utilisation in percent, one entry per sample; `None` for a failed reading.
    pub util_samples: Vec<Option<u32>>,
}

/// What one look means for `IdlePolicy::Require`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdleVerdict {
    Idle,
    Busy,
    /// NVML is missing, or a sample is missing or failed: not idle, and not measurable.
    Unavailable,
}

/// The idle rule as a pure function. Idle only if NVML is available, no foreign compute process is
/// listed, and every one of the utilisation samples was read and the maximum is at most
/// [`IDLE_MAX_UTIL_PERCENT`]. Graphics processes never decide: a GPU that drives a display has them.
pub fn evaluate_idle(s: &IdleSamples) -> IdleVerdict {
    if !s.nvml_available || s.util_samples.len() < IDLE_SAMPLES || s.util_samples.iter().any(|u| u.is_none()) {
        return IdleVerdict::Unavailable;
    }
    let foreign_compute = s.compute_pids.iter().any(|&p| p != s.own_pid);
    let max_util = s.util_samples.iter().flatten().copied().max().unwrap_or(0);
    if foreign_compute || max_util > IDLE_MAX_UTIL_PERCENT {
        IdleVerdict::Busy
    } else {
        IdleVerdict::Idle
    }
}

/// What the device was doing when it was checked.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct IdleReport {
    /// Process ids (other than this process) with a compute context on the device.
    pub other_compute_pids: Vec<u32>,
    /// Process ids with a graphics context on the device (Xorg, a compositor, Vulkan in another
    /// process). Recorded only; they do not fail the idle gate by themselves.
    pub graphics_pids: Vec<u32>,
    /// The utilisation samples of the look, `None` for a failed reading.
    pub util_samples: Vec<Option<u32>>,
    /// Whether NVML was available at all.
    pub nvml_available: bool,
}

impl IdleReport {
    pub(crate) fn from_samples(s: &IdleSamples) -> IdleReport {
        IdleReport {
            other_compute_pids: s.compute_pids.iter().copied().filter(|&p| p != s.own_pid).collect(),
            graphics_pids: s.graphics_pids.clone(),
            util_samples: s.util_samples.clone(),
            nvml_available: s.nvml_available,
        }
    }

    /// The same verdict `Require` reaches on this report.
    pub fn verdict(&self) -> IdleVerdict {
        evaluate_idle(&IdleSamples {
            nvml_available: self.nvml_available,
            own_pid: u32::MAX,
            compute_pids: self.other_compute_pids.clone(),
            graphics_pids: self.graphics_pids.clone(),
            util_samples: self.util_samples.clone(),
        })
    }

    /// True when the verdict is [`IdleVerdict::Idle`].
    pub fn is_idle(&self) -> bool {
        self.verdict() == IdleVerdict::Idle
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

    /// Take one look at the device with PCI bus id `bus_id`: both process lists once, then
    /// [`IDLE_SAMPLES`] utilisation samples [`IDLE_SAMPLE_GAP_MS`] apart. Anything NVML refuses to
    /// answer is recorded as missing, never as zero.
    pub(crate) fn sample(&self, bus_id: &str) -> IdleSamples {
        let own_pid = std::process::id();
        let unavailable = IdleSamples { own_pid, ..IdleSamples::default() };
        let Ok(c_id) = CString::new(bus_id) else { return unavailable };
        let mut dev: *mut c_void = std::ptr::null_mut();
        // SAFETY: valid C string and out-pointer.
        if unsafe { (self.handle_by_bus_id)(c_id.as_ptr(), &mut dev) } != NVML_SUCCESS {
            return unavailable;
        }
        let (Some(compute_pids), Some(graphics_pids)) = (self.pids(dev, self.procs), self.pids(dev, self.graphics_procs)) else {
            return unavailable;
        };
        let mut util_samples = Vec::with_capacity(IDLE_SAMPLES);
        for i in 0..IDLE_SAMPLES {
            if i > 0 {
                std::thread::sleep(std::time::Duration::from_millis(IDLE_SAMPLE_GAP_MS));
            }
            let mut u = Utilization::default();
            // SAFETY: valid out-pointer.
            let ok = unsafe { (self.util)(dev, &mut u) } == NVML_SUCCESS;
            util_samples.push(ok.then_some(u.gpu));
        }
        IdleSamples { nvml_available: true, own_pid, compute_pids, graphics_pids, util_samples }
    }
}

impl Nvml {
    /// The pids `query` lists for `dev` (ours included); `None` if NVML failed.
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
            return Some(infos.iter().take(count as usize).map(|i| i.pid).collect());
        }
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        // SAFETY: balances the nvmlInit_v2 in `open`.
        unsafe { (self.shutdown)() };
    }
}
