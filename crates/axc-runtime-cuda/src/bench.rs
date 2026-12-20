//! The idle policy and the launch-plan benchmark (the E0-CUDA method: events around a pass).

use crate::context::Inner;
use crate::error::CudaError;
use crate::module::BoundKernel;
use crate::nvml::{evaluate_idle, IdleReport, IdleVerdict};
use crate::stream::{elapsed_ns, CommandStream, HostWait};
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

/// How often `Require` repeats the whole rule (window included) while it waits.
const REQUIRE_RETRY_SECS: u64 = 20;

fn require_idle(ctx: &Inner, wait_secs: u32) -> Result<IdleReport, CudaError> {
    let deadline = Instant::now() + Duration::from_secs(u64::from(wait_secs));
    loop {
        let samples = ctx.idle_samples();
        let report = IdleReport::from_samples(&samples);
        match evaluate_idle(&samples) {
            IdleVerdict::Idle => return Ok(report),
            IdleVerdict::Unavailable => return Err(CudaError::IdleCheckUnavailable),
            IdleVerdict::Busy => {}
        }
        let now = Instant::now();
        if now >= deadline {
            return Err(CudaError::DeviceBusy { report });
        }
        // Sleep between looks: never busy-wait.
        std::thread::sleep((deadline - now).min(Duration::from_secs(REQUIRE_RETRY_SECS)));
    }
}

/// Time `cfg.timed_passes` passes of `plan` on `stream`. One pass launches every entry
/// `(kernel, groups, push constants)` once, back to back, between two events.
///
/// All warm-up and timed passes are enqueued back to back and waited for once, so only the first
/// pass starts on an empty stream. See [`bench_sync_each_pass`] for the other structure.
pub fn bench(
    stream: &mut CommandStream,
    plan: &[(&BoundKernel, [u32; 3], &[u8])],
    cfg: &CudaBenchConfig,
) -> Result<CudaBenchResult, CudaError> {
    bench_impl(stream, plan, cfg, PassSync::Once)
}

/// As [`bench`], but the stream is waited for after every pass (warm-up passes included), so every
/// pass starts on an empty stream and its time includes the submission latency of its first launch.
/// This is the timing structure of the E0-CUDA reference `mv.cu` (`cudaEventSynchronize` after each
/// pass); use it when a time is compared with that program's.
pub fn bench_sync_each_pass(
    stream: &mut CommandStream,
    plan: &[(&BoundKernel, [u32; 3], &[u8])],
    cfg: &CudaBenchConfig,
) -> Result<CudaBenchResult, CudaError> {
    bench_impl(stream, plan, cfg, PassSync::EachSleep)
}

/// As [`bench_sync_each_pass`], but every host wait of the benchmark (the two bookend waits too) spins
/// on `cuEventQuery` instead of sleeping. It occupies one host core for the whole call and has no
/// timeout. Use it when a time is compared with a program whose `cudaEventSynchronize` spins.
pub fn bench_sync_each_pass_spin(
    stream: &mut CommandStream,
    plan: &[(&BoundKernel, [u32; 3], &[u8])],
    cfg: &CudaBenchConfig,
) -> Result<CudaBenchResult, CudaError> {
    bench_impl(stream, plan, cfg, PassSync::EachSpin)
}

/// Where `bench_impl` waits for the host, and how.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PassSync {
    /// Back to back, waited for at the two bookends only.
    Once,
    /// A sleeping wait after every pass.
    EachSleep,
    /// A spinning wait after every pass; the bookends spin too.
    EachSpin,
}

impl PassSync {
    fn each_pass(self) -> bool {
        self != PassSync::Once
    }
    fn how(self) -> HostWait {
        match self {
            PassSync::EachSpin => HostWait::Spin,
            PassSync::Once | PassSync::EachSleep => HostWait::Sleep,
        }
    }
}

fn bench_impl(
    stream: &mut CommandStream,
    plan: &[(&BoundKernel, [u32; 3], &[u8])],
    cfg: &CudaBenchConfig,
    sync: PassSync,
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
    let how = sync.how();
    for _ in 0..cfg.warmup_passes {
        run_pass(stream)?;
        if sync.each_pass() {
            stream.submit_and_wait_with(how)?;
        }
    }
    stream.submit_and_wait_with(how)?;
    let mut events = Vec::with_capacity(cfg.timed_passes as usize * 2);
    for _ in 0..cfg.timed_passes {
        let start = stream.timestamp()?;
        run_pass(stream)?;
        let end = stream.timestamp()?;
        events.push((start, end));
        if sync.each_pass() {
            stream.submit_and_wait_with(how)?;
        }
    }
    stream.submit_and_wait_with(how)?;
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
    use crate::nvml::{IdleSamples, IDLE_SAMPLES};

    #[test]
    fn upper_median_picks_the_upper_of_two() {
        assert_eq!(upper_median(&[4, 1, 3, 2]), 3);
        assert_eq!(upper_median(&[5, 1, 9]), 5);
        assert_eq!(upper_median(&[7]), 7);
        assert_eq!(upper_median(&[]), 0);
    }

    fn samples(util: &[Option<u32>]) -> IdleSamples {
        IdleSamples { nvml_available: true, own_pid: 100, util_samples: util.to_vec(), ..IdleSamples::default() }
    }
    fn all(v: u32) -> Vec<Option<u32>> {
        vec![Some(v); IDLE_SAMPLES]
    }

    // R2-W1: the idle rule, with injected readings.
    #[test]
    fn idle_graphics_pids_with_all_samples_at_zero_are_idle() {
        let s = IdleSamples { graphics_pids: vec![7, 8], ..samples(&all(0)) };
        assert_eq!(evaluate_idle(&s), IdleVerdict::Idle);
    }

    #[test]
    fn idle_graphics_pids_with_one_sample_at_3_percent_are_busy() {
        let mut u = all(0);
        u[4] = Some(3);
        let s = IdleSamples { graphics_pids: vec![7], ..samples(&u) };
        assert_eq!(evaluate_idle(&s), IdleVerdict::Busy);
    }

    #[test]
    fn idle_one_foreign_compute_pid_at_zero_percent_is_busy() {
        let s = IdleSamples { compute_pids: vec![4242], ..samples(&all(0)) };
        assert_eq!(evaluate_idle(&s), IdleVerdict::Busy);
    }

    #[test]
    fn idle_one_missing_sample_is_unavailable() {
        let mut u = all(0);
        u[9] = None;
        assert_eq!(evaluate_idle(&samples(&u)), IdleVerdict::Unavailable);
        assert_eq!(evaluate_idle(&samples(&all(0)[..IDLE_SAMPLES - 1])), IdleVerdict::Unavailable, "too few samples");
        assert_eq!(evaluate_idle(&samples(&[])), IdleVerdict::Unavailable);
    }

    #[test]
    fn idle_nvml_unavailable_is_unavailable() {
        let s = IdleSamples { nvml_available: false, ..samples(&all(0)) };
        assert_eq!(evaluate_idle(&s), IdleVerdict::Unavailable);
        assert_eq!(evaluate_idle(&IdleSamples::default()), IdleVerdict::Unavailable);
    }

    #[test]
    fn idle_our_own_pid_in_the_compute_list_is_ignored() {
        let s = IdleSamples { compute_pids: vec![100], ..samples(&all(0)) };
        assert_eq!(evaluate_idle(&s), IdleVerdict::Idle);
        let s = IdleSamples { compute_pids: vec![100, 5], ..samples(&all(0)) };
        assert_eq!(evaluate_idle(&s), IdleVerdict::Busy, "a foreign pid next to ours still counts");
    }

    #[test]
    fn idle_exactly_two_percent_is_idle_and_three_is_not() {
        assert_eq!(evaluate_idle(&samples(&all(2))), IdleVerdict::Idle);
        assert_eq!(evaluate_idle(&samples(&all(3))), IdleVerdict::Busy);
    }

    #[test]
    fn idle_report_verdict_matches_the_rule() {
        let s = IdleSamples { compute_pids: vec![100], graphics_pids: vec![9], ..samples(&all(1)) };
        let r = IdleReport::from_samples(&s);
        assert!(r.other_compute_pids.is_empty() && r.graphics_pids == vec![9]);
        assert!(r.is_idle());
        assert!(!IdleReport::default().is_idle(), "without NVML nothing is known");
    }
}
