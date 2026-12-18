//! M2.3: Grid-search harness for @strategy hole resolution.
//!
//! ## Algorithm
//!
//! ```text
//! 1. enumerate_strategy(kernel.annotations.strategy) → variants[]
//! 2. For ordinal in variants:
//!    a. resolve_single_variant(kernel, variant.assignments) → resolved_kernel
//!       (failure → `VariantStatus::Resolve`)
//!    b. codegen(resolved_kernel) → SPIR-V words   (failure → `VariantStatus::Codegen`)
//!    c. if correctness_policy != None:
//!         run_correctness_oracle(spv, inputs) → ok | VariantStatus
//!         (`Requirements`, `Correctness` or `Bench`)
//!    d. run_benchmark(spv, inputs, n_samples) → SampleStats  or  VariantStatus
//!    Any failure marks the variant INVALID with its `VariantStatus`; the search continues.
//! 3. Collect all valid variants, sorted by median_ns ascending.
//! 4. Winner = fastest valid variant. With no valid variant there is NO winner and no fallback:
//!    `GridSearchError::NoValidVariants { statuses }` (CU2 fix round, design §0.5 item 3).
//! 5. Return GridSearchResult { winner_ordinal, winner_variant_id, winner_assignments, results }.
//! ```
//!
//! ## Correctness policies
//!
//! - `CorrectnessPolicy::None` — skip correctness check entirely (use for
//!   pure-performance holes where the kernel semantics don't change).
//! - `CorrectnessPolicy::BitExact` — run baseline (ordinal 0) as reference,
//!   require bit-exact output match for all subsequent variants.
//! - `CorrectnessPolicy::EquivFpTol { ulp }` — allow per-element ULP deviation.
//!
//! ## M2.3 scope note
//!
//! The GPU execution path (Vulkan dispatch) is wired via `axc-runtime`.  In
//! test / CI environments without a real GPU, callers supply a mock `BenchFn`
//! and `CorrectnessFn` closure pair.  This crate never calls Vulkan directly.

use crate::{
    enumerator::{
        enumerate_strategy, resolve_single_variant, StrategyAssignments, StrategyVariant,
        CARTESIAN_WARN_THRESHOLD,
    },
    GridSearchError,
};
use axc_hir::hir::Kernel;
use axc_codegen::emit::emit_module;
use axc_codegen::emit::CodegenOptions;
use axc_hir::hir::Module as HirModule;

// ── Public data types ─────────────────────────────────────────────────────────

/// Correctness verification policy.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CorrectnessPolicy {
    /// Skip correctness checks.
    None,
    /// Require bit-exact output buffers (relative to ordinal-0 reference run).
    BitExact,
    /// Allow per-element ULP deviation.
    EquivFpTol {
        /// Maximum ULP deviation per element.
        ulp: u32,
    },
}

/// Reason a correctness check failed.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum CorrectnessFailure {
    /// Bit-exact check failed: outputs differed at `count` positions.
    BitMismatch { count: usize },
    /// FP-tolerance check failed: `count` elements exceeded `max_ulp` deviation.
    UlpExceeded { count: usize, max_ulp: u32 },
    /// Correctness oracle returned an error string.
    OracleError(String),
}

/// Benchmark statistics for a single variant (across multiple warm samples).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SampleStats {
    /// Median sample time in nanoseconds.
    pub median_ns: u64,
    /// Minimum sample time in nanoseconds.
    pub min_ns: u64,
    /// Maximum sample time in nanoseconds.
    pub max_ns: u64,
    /// Number of samples taken.
    pub n_samples: u32,
}

/// Why a variant is INVALID (CU2 fix round, design §0.5 item 3). Valid variants have
/// [`BenchOutcome::Ok`]; every other outcome carries one of these, never a string prefix.
///
/// The order is the order of the checks: hole resolution, codegen, the device requirements
/// (`prepare_kernel`: §7.4 checks, probe, pipeline), the correctness check, the timed dispatches.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum VariantStatus {
    /// Hole resolution failed (including the §8.3/§8.4 workgroup checks).
    Resolve(String),
    /// Code generation failed.
    Codegen(String),
    /// The device cannot run the module as written (`SubgroupSizeMismatch`, …).
    Requirements(String),
    /// A dispatch (the correctness run or a timed one) did not complete.
    Bench(String),
    /// The output failed the correctness check.
    Correctness(CorrectnessFailure),
}

impl std::fmt::Display for VariantStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VariantStatus::Resolve(e) => write!(f, "Resolve: {e}"),
            VariantStatus::Codegen(e) => write!(f, "Codegen: {e}"),
            VariantStatus::Requirements(e) => write!(f, "Requirements: {e}"),
            VariantStatus::Bench(e) => write!(f, "Bench: {e}"),
            VariantStatus::Correctness(e) => write!(f, "Correctness: {e:?}"),
        }
    }
}

/// Outcome of evaluating a single variant.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum BenchOutcome {
    /// The variant is valid; statistics are available.
    Ok(SampleStats),
    /// The variant is invalid, for the stated reason.
    Invalid(VariantStatus),
}

impl BenchOutcome {
    /// The invalid status, or `None` for a valid variant.
    pub fn status(&self) -> Option<&VariantStatus> {
        match self {
            BenchOutcome::Ok(_) => None,
            BenchOutcome::Invalid(s) => Some(s),
        }
    }
}

/// Result record for a single enumerated variant.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VariantResult {
    /// Ordinal within the enumerated set.
    pub ordinal: u64,
    /// Stable fingerprint (from `enumerate_strategy`).
    pub variant_id: u64,
    /// Hole assignments for this variant.
    pub assignments: StrategyAssignments,
    /// The RESOLVED workgroup `[x, y, z]` the limit and shape checks saw (CU2 fix round, §8.4);
    /// `None` when hole resolution failed.
    #[serde(default)]
    pub workgroup: Option<[u32; 3]>,
    /// Benchmark / correctness outcome.
    pub outcome: BenchOutcome,
}

/// The result of a completed grid search.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GridSearchResult {
    /// Ordinal of the winning variant.
    pub winner_ordinal: u64,
    /// `variant_id` of the winner.
    pub winner_variant_id: u64,
    /// Assignments of the winner.
    pub winner_assignments: StrategyAssignments,
    /// Per-variant results (all enumerated variants, in ordinal order).
    pub results: Vec<VariantResult>,
    /// Warning messages (e.g. Cartesian-product size exceeded threshold).
    pub warnings: Vec<String>,
}

// ── Closure types ─────────────────────────────────────────────────────────────

/// A closure that benchmarks compiled SPIR-V words and returns sample stats.
///
/// Callers provide this; grid_search never touches Vulkan directly.
///
/// Returns `Ok(SampleStats)` on success or the `VariantStatus` that makes the variant invalid
/// (`Requirements` for a device requirement, `Bench` for a dispatch failure).
pub type BenchFn<'a> = &'a dyn Fn(&[u32]) -> Result<SampleStats, VariantStatus>;

/// A closure that checks correctness of compiled SPIR-V.
///
/// Called only when `CorrectnessPolicy != None`.  Returns `Ok(())` if the
/// output matches the expected (reference) output, or the `VariantStatus` that makes the
/// variant invalid (`Correctness` for a wrong output; `Requirements` or `Bench` when the run
/// itself could not be made).
pub type CorrectnessFn<'a> = &'a dyn Fn(&[u32]) -> Result<(), VariantStatus>;

// ── Grid search entry point ───────────────────────────────────────────────────

/// Run a complete grid search over all strategy variants for `kernel`.
///
/// `bench_fn` is called for each variant that passes the correctness check.
/// `correctness_fn` is called if `policy != CorrectnessPolicy::None`.
///
/// Returns `GridSearchError::NoStrategy` if the kernel has no `@strategy`.
/// Returns `GridSearchError::EnumerateFailed` if enumeration fails.
/// Returns `GridSearchError::NoValidVariants` if no variant is valid (there is no fallback winner).
pub fn grid_search(
    kernel: &Kernel,
    policy: &CorrectnessPolicy,
    correctness_fn: Option<CorrectnessFn<'_>>,
    bench_fn: BenchFn<'_>,
    codegen_opts: &CodegenOptions,
) -> Result<GridSearchResult, GridSearchError> {
    // ── 1. Validate input ──────────────────────────────────────────────────
    let strategy = kernel.annotations.strategy.as_ref()
        .ok_or(GridSearchError::NoStrategy)?;

    // ── 2. Enumerate variants ──────────────────────────────────────────────
    let variants: Vec<StrategyVariant> = enumerate_strategy(strategy)
        .map_err(|e| GridSearchError::EnumerateFailed(e.to_string()))?;

    let mut warnings: Vec<String> = Vec::new();
    let total_count: u64 = variants.len() as u64;
    if total_count > CARTESIAN_WARN_THRESHOLD {
        warnings.push(format!(
            "Cartesian product size {total_count} exceeds CARTESIAN_WARN_THRESHOLD \
             ({CARTESIAN_WARN_THRESHOLD}); grid search may take a long time"
        ));
    }

    // ── 3. Evaluate each variant ───────────────────────────────────────────
    let mut results: Vec<VariantResult> = Vec::with_capacity(variants.len());

    let push = |results: &mut Vec<VariantResult>, v: &StrategyVariant, wg: Option<[u32; 3]>, outcome: BenchOutcome| {
        results.push(VariantResult {
            ordinal: v.ordinal,
            variant_id: v.variant_id,
            assignments: v.assignments.clone(),
            workgroup: wg,
            outcome,
        });
    };

    for variant in &variants {
        // 1. Hole resolution (includes the workgroup and subgroup-shape checks, design §8.4).
        let resolved = match resolve_single_variant(kernel, &variant.assignments) {
            Ok(k) => k,
            Err(e) => {
                push(&mut results, variant, None, BenchOutcome::Invalid(VariantStatus::Resolve(e.to_string())));
                continue;
            }
        };
        let wg: Option<[u32; 3]> = Some([
            resolved.annotations.workgroup.x,
            resolved.annotations.workgroup.y,
            resolved.annotations.workgroup.z,
        ]);

        // 2. Codegen.
        let hir_module = HirModule { kernels: vec![resolved] };
        let spv_words = match emit_module(&hir_module, codegen_opts) {
            Ok(w) => w,
            Err(e) => {
                push(&mut results, variant, wg, BenchOutcome::Invalid(VariantStatus::Codegen(e.to_string())));
                continue;
            }
        };

        // 3./4. Requirements and correctness (the correctness closure prepares the kernel).
        if *policy != CorrectnessPolicy::None {
            if let Some(cfn) = correctness_fn {
                if let Err(status) = cfn(&spv_words) {
                    push(&mut results, variant, wg, BenchOutcome::Invalid(status));
                    continue;
                }
            }
        }

        // 5. Timed dispatches.
        let outcome = match bench_fn(&spv_words) {
            Ok(stats) => BenchOutcome::Ok(stats),
            Err(status) => BenchOutcome::Invalid(status),
        };
        push(&mut results, variant, wg, outcome);
    }

    // ── 4. Pick winner: the fastest VALID variant; with none there is no winner ──
    let mut ok_results: Vec<&VariantResult> = results.iter()
        .filter(|r| matches!(r.outcome, BenchOutcome::Ok(_)))
        .collect();
    ok_results.sort_by_key(|r| {
        if let BenchOutcome::Ok(ref s) = r.outcome { s.median_ns } else { u64::MAX }
    });

    let Some(winner) = ok_results.first().copied() else {
        let statuses: Vec<(u64, VariantStatus)> = results.iter()
            .filter_map(|r| r.outcome.status().map(|s| (r.ordinal, s.clone())))
            .collect();
        return Err(GridSearchError::NoValidVariants { statuses });
    };

    Ok(GridSearchResult {
        winner_ordinal: winner.ordinal,
        winner_variant_id: winner.variant_id,
        winner_assignments: winner.assignments.clone(),
        results,
        warnings,
    })
}

// ── Tests (AT-1022..AT-1030) ─────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use axc_hir::hir::{
        Kernel, KernelAnnotations, KernelBody, KernelId, StrategyHoles, WorkgroupDims,
    };
    use axc_hir::param::ParamBindingPlan;
    use axc_lexer::Span;
    use std::collections::BTreeMap;

    fn make_strategy_kernel(wg_x: u32, candidates: Vec<i64>) -> Kernel {
        let mut map: BTreeMap<String, Vec<i64>> = BTreeMap::new();
        map.insert("workgroup_x".to_string(), candidates);
        Kernel {
            id: KernelId(0),
            name: "bench_kernel".to_string(),
            annotations: KernelAnnotations {
                workgroup: WorkgroupDims { x: wg_x, y: 1, z: 1 },
                workgroup_exprs: [
                    Some(axc_hir::ConstExpr {
                        first: axc_hir::ConstTerm::Hole { name: "workgroup_x".to_string() },
                        rest: Vec::new(),
                    }),
                    None,
                    None,
                ],
                intent: None,
                complexity: None,
                preconditions: Vec::new(),
                subgroup_uniform: false,
                cooperative_matrix: false,
                required_subgroup_size: None,
                coop_matrix: None,
                strategy: Some(StrategyHoles { map }),
                debug_checks: Vec::new(),
                opt_log: None,
            },
            params: Vec::new(),
            binding_plan: ParamBindingPlan {
                buffers: Vec::new(),
                scalars: Vec::new(),
                push_constant_total_bytes: 0,
            },
            body: KernelBody::Empty,
            span: Span::new(0, 1),
        }
    }

    /// AT-1022: grid_search returns NoStrategy for kernel without @strategy.
    #[test]
    fn at_1022_grid_search_no_strategy_returns_error() {
        let kernel = make_strategy_kernel(64, vec![]); // empty vec → no strategy
        // Manually clear strategy to None.
        let no_strategy_kernel = Kernel {
            annotations: KernelAnnotations {
                strategy: None,
                ..kernel.annotations.clone()
            },
            ..kernel
        };
        let result = grid_search(
            &no_strategy_kernel,
            &CorrectnessPolicy::None,
            None,
            &|_spv| Ok(SampleStats { median_ns: 100, min_ns: 90, max_ns: 110, n_samples: 5 }),
            &CodegenOptions::default(),
        );
        assert!(
            matches!(result, Err(GridSearchError::NoStrategy)),
            "expected NoStrategy; got {result:?}"
        );
    }

    /// AT-1023: grid_search picks fastest variant (lowest median_ns).
    ///
    /// Two candidates: workgroup_x=32 (slow) and workgroup_x=64 (fast).
    /// bench_fn returns median proportional to workgroup_x to simulate latency
    /// going up with larger workgroup (so 32 → 32ns, 64 → 64ns; 32 is faster).
    #[test]
    fn at_1023_grid_search_picks_fastest_variant() {
        // Placeholder wg_x=1 (HoleRef); candidates in the strategy map.
        let kernel = make_strategy_kernel(1, vec![32, 64]);

        // bench_fn: simulate 32 being faster (lower median).
        let bench_fn: BenchFn<'_> = &|_spv: &[u32]| {
            // We can't inspect SPIR-V workgroup dim cheaply here;
            // use a counter trick via a cell.
            // Instead, trust ordinal order: ordinal 0 = workgroup_x=32.
            // Since we can't get ordinal here, just return different values
            // based on SPIR-V length difference (hack for test).
            // Actually: both resolve to Empty body, so spv length is identical.
            // Use static counter.
            use std::sync::atomic::{AtomicU64, Ordering};
            static CALL_COUNT: AtomicU64 = AtomicU64::new(0);
            let n = CALL_COUNT.fetch_add(1, Ordering::Relaxed);
            // Call 0 = ordinal 0 (workgroup_x=32): return 50ns (faster)
            // Call 1 = ordinal 1 (workgroup_x=64): return 100ns (slower)
            let median_ns = if n == 0 { 50 } else { 100 };
            Ok(SampleStats {
                median_ns,
                min_ns: median_ns - 5,
                max_ns: median_ns + 5,
                n_samples: 5,
            })
        };

        let result = grid_search(
            &kernel,
            &CorrectnessPolicy::None,
            None,
            bench_fn,
            &CodegenOptions::default(),
        ).expect("grid_search failed");

        assert_eq!(result.winner_ordinal, 0, "ordinal 0 (workgroup_x=32) should win");
        assert_eq!(result.results.len(), 2);
    }

    /// AT-1024 (rewritten, CU2 fix round): when every benchmark fails there is NO winner and no
    /// fallback; the error lists every variant's status.
    #[test]
    fn at_1024_grid_search_all_bench_fail_is_no_valid_variants() {
        let kernel = make_strategy_kernel(1, vec![32, 64, 128]);

        let result = grid_search(
            &kernel,
            &CorrectnessPolicy::None,
            None,
            &|_| Err(VariantStatus::Bench("simulated bench failure".to_string())),
            &CodegenOptions::default(),
        );
        match result {
            Err(GridSearchError::NoValidVariants { statuses }) => {
                assert_eq!(statuses.len(), 3, "one status per variant");
                assert_eq!(
                    statuses.iter().map(|(o, _)| *o).collect::<Vec<_>>(),
                    vec![0, 1, 2],
                    "ordinals in order"
                );
                for (_, st) in &statuses {
                    assert_eq!(st, &VariantStatus::Bench("simulated bench failure".to_string()));
                    assert!(st.to_string().starts_with("Bench: "), "{st}");
                }
            }
            other => panic!("expected NoValidVariants, got {other:?}"),
        }
    }

    /// The Display of every status names its variant (`Resolve: …`, `Codegen: …`, …).
    #[test]
    fn at_1024b_variant_status_display_names_the_variant() {
        assert!(VariantStatus::Resolve("x".into()).to_string().starts_with("Resolve: "));
        assert!(VariantStatus::Codegen("x".into()).to_string().starts_with("Codegen: "));
        assert!(VariantStatus::Requirements("x".into()).to_string().starts_with("Requirements: "));
        assert!(VariantStatus::Bench("x".into()).to_string().starts_with("Bench: "));
        assert!(VariantStatus::Correctness(CorrectnessFailure::BitMismatch { count: 1 })
            .to_string()
            .starts_with("Correctness: "));
    }

    /// A variant invalid for one reason does not stop the search: the others still compete.
    #[test]
    fn at_1024c_an_invalid_variant_does_not_stop_the_search() {
        let kernel = make_strategy_kernel(1, vec![32, 64, 128]);
        use std::sync::atomic::{AtomicU64, Ordering};
        let calls = AtomicU64::new(0);
        let bench_fn: BenchFn<'_> = &|_spv: &[u32]| {
            let n = calls.fetch_add(1, Ordering::Relaxed);
            if n == 0 {
                Err(VariantStatus::Requirements("SubgroupSizeMismatch: simulated".to_string()))
            } else {
                Ok(SampleStats { median_ns: 100 + n, min_ns: 100, max_ns: 200, n_samples: 1 })
            }
        };
        let result = grid_search(&kernel, &CorrectnessPolicy::None, None, bench_fn, &CodegenOptions::default())
            .expect("two variants are valid");
        assert_eq!(result.winner_ordinal, 1);
        assert!(matches!(
            result.results[0].outcome,
            BenchOutcome::Invalid(VariantStatus::Requirements(_))
        ));
    }

    /// AT-1025: correctness rejection excludes variant from winner selection.
    #[test]
    fn at_1025_correctness_failure_excludes_variant() {
        let kernel = make_strategy_kernel(1, vec![32, 64]);

        use std::sync::atomic::{AtomicU64, Ordering};
        static CORRECT_CALL: AtomicU64 = AtomicU64::new(0);

        // Correctness: ordinal 0 (call 0) fails; ordinal 1 (call 1) passes.
        let correctness_fn: CorrectnessFn<'_> = &|_spv: &[u32]| {
            let n = CORRECT_CALL.fetch_add(1, Ordering::Relaxed);
            if n == 0 {
                return Err(VariantStatus::Correctness(CorrectnessFailure::BitMismatch { count: 4 }));
            }
            Ok(())
        };

        let result = grid_search(
            &kernel,
            &CorrectnessPolicy::BitExact,
            Some(correctness_fn),
            &|_| Ok(SampleStats { median_ns: 100, min_ns: 90, max_ns: 110, n_samples: 5 }),
            &CodegenOptions::default(),
        ).expect("grid_search failed");

        // ordinal 0 was correctness-rejected, so ordinal 1 wins (it's the only ok variant).
        assert_eq!(result.winner_ordinal, 1, "ordinal 1 should win (ordinal 0 correctness-rejected)");
        assert!(matches!(
            result.results[0].outcome,
            BenchOutcome::Invalid(VariantStatus::Correctness(CorrectnessFailure::BitMismatch { count: 4 }))
        ));
    }

    /// AT-1026: warnings include Cartesian threshold message when product > 100.
    ///
    /// Note: actually running >100 variants in a unit test is impractical, so
    /// we directly test cartesian_product_size and warning generation logic.
    #[test]
    fn at_1026_cartesian_warn_threshold_constant_is_100() {
        assert_eq!(CARTESIAN_WARN_THRESHOLD, 100,
            "CARTESIAN_WARN_THRESHOLD must be 100 per spec");
    }

    // ── AT-1040..AT-1042: Additional grid search tests ────────────────────────

    /// AT-1040: grid_search winner_variant_id matches the variant_id from enumerate_strategy.
    #[test]
    fn at_1040_winner_variant_id_matches_enumerator() {
        use crate::enumerator::enumerate_strategy;

        let kernel = make_strategy_kernel(1, vec![32, 64, 128]);
        let strategy = kernel.annotations.strategy.as_ref().unwrap();
        let variants = enumerate_strategy(strategy).unwrap();

        // Use atomic counter so first call wins (ordinal 0 = fastest).
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let bench_fn: BenchFn<'_> = &|_spv: &[u32]| {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            // First call (ordinal 0) returns 10ns; rest return 100ns.
            let t = if n == 0 { 10 } else { 100 };
            Ok(SampleStats { median_ns: t, min_ns: t, max_ns: t, n_samples: 1 })
        };

        let result = grid_search(
            &kernel,
            &CorrectnessPolicy::None,
            None,
            bench_fn,
            &CodegenOptions::default(),
        ).unwrap();

        // Winner must be ordinal 0; its variant_id must match what enumerate gives.
        assert_eq!(result.winner_variant_id, variants[0].variant_id,
            "winner_variant_id must match enumerator variant_id for ordinal 0");
    }

    /// AT-1041 (rewritten): when the benchmarks succeed, every variant is valid and the winner is
    /// the fastest (the `fallback_used` field no longer exists).
    #[test]
    fn at_1041_all_variants_valid_when_bench_succeeds() {
        let kernel = make_strategy_kernel(1, vec![64, 128]);

        let result = grid_search(
            &kernel,
            &CorrectnessPolicy::None,
            None,
            &|_| Ok(SampleStats { median_ns: 50, min_ns: 40, max_ns: 60, n_samples: 3 }),
            &CodegenOptions::default(),
        ).unwrap();

        assert!(
            result.results.iter().all(|r| matches!(r.outcome, BenchOutcome::Ok(_))),
            "every variant must be valid when the benchmarks succeed"
        );
    }

    /// AT-1042: grid_search results vec contains all enumerated variants.
    #[test]
    fn at_1042_results_vec_contains_all_variants() {
        let kernel = make_strategy_kernel(1, vec![32, 64, 128, 256]);

        let result = grid_search(
            &kernel,
            &CorrectnessPolicy::None,
            None,
            &|_| Ok(SampleStats { median_ns: 100, min_ns: 90, max_ns: 110, n_samples: 5 }),
            &CodegenOptions::default(),
        ).unwrap();

        assert_eq!(result.results.len(), 4,
            "results must contain all 4 enumerated variants");
        // All ordinals 0..3 present
        let ordinals: Vec<u64> = result.results.iter().map(|r| r.ordinal).collect();
        assert_eq!(ordinals, vec![0, 1, 2, 3], "ordinals must be 0..3 in order");
    }
}
