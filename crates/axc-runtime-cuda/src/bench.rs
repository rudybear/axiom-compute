//! The idle policy and the launch-plan benchmark (the E0-CUDA method: events around a pass).

use crate::context::Inner;
use crate::error::CudaError;
use crate::module::BoundKernel;
use crate::nvml::IdleReport;
use crate::stream::{elapsed_ns, CommandStream};
use std::time::{Duration, Instant};

/// What to do about other work on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdlePolicy {
    /// Do not look.
    Ignore,
    /// Measure idleness before and after and report it.
    Record,
    /// Wait up to `wait_secs` for no foreign compute process and 0% utilisation, else fail.
    Require { wait_secs: u32 },
}

/// A benchmark: how many untimed and timed passes, and the idle policy.
#[derive(Clone, Copy, Debug)]
pub struct CudaBenchConfig {
    pub warmup_passes: u32,
    pub timed_passes: u32,
    pub idle: IdlePolicy,
}

/// The measured passes.
#[derive(Clone, Debug)]
pub struct CudaBenchResult {
    /// One entry per timed pass, nanoseconds.
    pub pass_ns: Vec<u64>,
    /// The upper median of `pass_ns`.
    pub median_ns: u64,
    pub min_ns: u64,
    pub max_ns: u64,
    pub idle_before: Option<IdleReport>,
    pub idle_after: Option<IdleReport>,
}

/// The upper median: element `len / 2` of the sorted values.
pub fn upper_median(values: &[u64]) -> u64 {
    let mut v: Vec<u64> = values.to_vec();
    v.sort_unstable();
    v.get(v.len() / 2).copied().unwrap_or(0)
}

/// What one idle look means under `Require`: idle, busy, or impossible to tell (W3).
pub(crate) enum IdleVerdict {
    Idle,
    Busy,
    Unavailable,
}

pub(crate) fn idle_verdict(r: &IdleReport) -> IdleVerdict {
    if !r.is_complete() {
        IdleVerdict::Unavailable
    } else if r.is_idle() {
        IdleVerdict::Idle
    } else {
        IdleVerdict::Busy
    }
}

fn require_idle(ctx: &Inner, wait_secs: u32) -> Result<IdleReport, CudaError> {
    let deadline = Instant::now() + Duration::from_secs(u64::from(wait_secs));
    loop {
        let r = ctx.idle_report();
        match idle_verdict(&r) {
            IdleVerdict::Idle => return Ok(r),
            IdleVerdict::Unavailable => return Err(CudaError::IdleCheckUnavailable),
            IdleVerdict::Busy => {}
        }
        if Instant::now() >= deadline {
            return Err(CudaError::DeviceBusy { report: r });
        }
        // Sleep between looks: never busy-wait.
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// Time `cfg.timed_passes` passes of `plan` on `stream`. One pass launches every entry
/// `(kernel, groups, push constants)` once, back to back, between two events.
pub fn bench(
    stream: &mut CommandStream,
    plan: &[(&BoundKernel, [u32; 3], &[u8])],
    cfg: &CudaBenchConfig,
) -> Result<CudaBenchResult, CudaError> {
    if cfg.timed_passes == 0 || plan.is_empty() {
        return Err(CudaError::InvalidArgument { what: "a benchmark needs at least one timed pass and one launch".to_owned() });
    }
    let ctx = stream.context_inner();
    let idle_before: Option<IdleReport> = match cfg.idle {
        IdlePolicy::Ignore => None,
        IdlePolicy::Record => Some(ctx.idle_report()),
        IdlePolicy::Require { wait_secs } => Some(require_idle(&ctx, wait_secs)?),
    };
    let run_pass = |s: &mut CommandStream| -> Result<(), CudaError> {
        for (bound, groups, push) in plan {
            s.dispatch(bound, *groups, push)?;
        }
        Ok(())
    };
    for _ in 0..cfg.warmup_passes {
        run_pass(stream)?;
    }
    stream.submit_and_wait()?;
    let mut events = Vec::with_capacity(cfg.timed_passes as usize * 2);
    for _ in 0..cfg.timed_passes {
        let start = stream.timestamp()?;
        run_pass(stream)?;
        let end = stream.timestamp()?;
        events.push((start, end));
    }
    stream.submit_and_wait()?;
    let pass_ns: Vec<u64> = events.iter().map(|(s, e)| elapsed_ns(s, e)).collect::<Result<_, _>>()?;
    let idle_after = match cfg.idle {
        IdlePolicy::Ignore => None,
        _ => Some(ctx.idle_report()),
    };
    Ok(CudaBenchResult {
        median_ns: upper_median(&pass_ns),
        min_ns: pass_ns.iter().copied().min().unwrap_or(0),
        max_ns: pass_ns.iter().copied().max().unwrap_or(0),
        pass_ns,
        idle_before,
        idle_after,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upper_median_picks_the_upper_of_two() {
        assert_eq!(upper_median(&[4, 1, 3, 2]), 3);
        assert_eq!(upper_median(&[5, 1, 9]), 5);
        assert_eq!(upper_median(&[7]), 7);
        assert_eq!(upper_median(&[]), 0);
    }

    #[test]
    fn idle_report_needs_nvml_and_nothing_else_running() {
        let mut r = IdleReport { nvml_available: true, ..IdleReport::default() };
        assert!(!r.is_idle(), "no utilisation reading is not idle (W3)");
        r.gpu_util_percent = Some(3);
        assert!(!r.is_idle());
        r.gpu_util_percent = Some(0);
        assert!(r.is_idle());
        r.other_compute_pids = vec![42];
        assert!(!r.is_idle());
        r.other_compute_pids.clear();
        r.other_graphics_pids = vec![43];
        assert!(!r.is_idle(), "a foreign graphics process (Vulkan compute) counts");
        assert!(!IdleReport::default().is_idle(), "without NVML nothing is known");
    }

    // W3: under `Require`, a missing reading is IdleCheckUnavailable, never "0 %".
    #[test]
    fn w3_idle_verdicts() {
        let nvml_no_util = IdleReport { nvml_available: true, gpu_util_percent: None, ..IdleReport::default() };
        assert!(matches!(idle_verdict(&nvml_no_util), IdleVerdict::Unavailable));
        assert!(matches!(idle_verdict(&IdleReport::default()), IdleVerdict::Unavailable));
        let busy = IdleReport { nvml_available: true, gpu_util_percent: Some(40), ..IdleReport::default() };
        assert!(matches!(idle_verdict(&busy), IdleVerdict::Busy));
        let gfx = IdleReport { nvml_available: true, gpu_util_percent: Some(0), other_graphics_pids: vec![7], ..IdleReport::default() };
        assert!(matches!(idle_verdict(&gfx), IdleVerdict::Busy));
        let idle = IdleReport { nvml_available: true, gpu_util_percent: Some(0), ..IdleReport::default() };
        assert!(matches!(idle_verdict(&idle), IdleVerdict::Idle));
    }
}
