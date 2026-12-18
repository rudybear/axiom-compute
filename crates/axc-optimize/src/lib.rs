//! `axc-optimize` — AXIOM-Compute autotuner for M2.3 @strategy holes.
//!
//! This crate provides:
//! - [`enumerator`] — Cartesian product enumeration of strategy holes.
//! - [`grid_search`] — Grid-search harness that evaluates all variants and
//!   selects the fastest correct one.
//!
//! # Typical usage
//!
//! ```rust,ignore
//! use axc_optimize::{enumerator::enumerate_strategy, grid_search::grid_search};
//! use axc_optimize::grid_search::{CorrectnessPolicy, SampleStats};
//! use axc_codegen::emit::CodegenOptions;
//!
//! // kernel is an axc_hir::hir::Kernel with Some(strategy).
//! let result = grid_search(
//!     &kernel,
//!     &CorrectnessPolicy::None,
//!     None,
//!     &|spv| Ok(SampleStats { median_ns: 100, min_ns: 90, max_ns: 110, n_samples: 5 }),
//!     &CodegenOptions::default(),
//! ).expect("grid_search failed");
//!
//! println!("winner ordinal: {}", result.winner_ordinal);
//! println!("winner assignments: {:?}", result.winner_assignments);
//! ```

pub mod enumerator;
pub mod grid_search;

// ── Error types ───────────────────────────────────────────────────────────────

/// Errors from the strategy hole enumerator.
#[derive(Debug, thiserror::Error)]
pub enum EnumerateError {
    #[error("strategy map is empty (no holes to enumerate)")]
    EmptyStrategy,
    #[error("unknown strategy hole name `{name}`")]
    UnknownHole { name: String },
    /// CU2 fix B1 (design §0.5 item 1, §8.3): after hole resolution the workgroup of a
    /// `@subgroup_size(32)` kernel is not `(X, 1, 1)` with `X % 32 == 0`. Has no source span.
    #[error("SubgroupSizeWorkgroupShape: @subgroup_size(32) needs a workgroup of (X, 1, 1) with X a multiple of 32; this variant resolves to ({x}, {y}, {z})")]
    SubgroupSizeWorkgroupShape { x: u32, y: u32, z: u32 },
    /// CU2 fix B1: the resolved workgroup has a zero dimension or exceeds the invocation ceiling.
    #[error("BadResolvedWorkgroupDim: the resolved workgroup ({x}, {y}, {z}) has {product} invocations (every dimension must be >= 1 and the product at most {max})")]
    BadResolvedWorkgroupDim { x: u32, y: u32, z: u32, product: u64, max: u32 },
    /// CU2 fix round (§8.4): a `@workgroup` dimension expression cannot be folded for this
    /// variant (`dim` 0 = X). Has no source span.
    #[error("WorkgroupConstExpr: @workgroup argument {dim} (0 = X, 1 = Y, 2 = Z): {error}")]
    WorkgroupConstExpr { dim: u8, error: axc_hir::ConstExprError },
    /// M3.21 (FG.9): a hole name declared with a candidate list in >=2 kernels'
    /// `@strategy` blocks (module-global sharing by name) must have a
    /// BYTE-IDENTICAL candidate list in every declaration — else "shared" is
    /// ambiguous (which kernel's list wins?).
    #[error("strategy hole `{name}` is declared with conflicting candidate lists across kernels in this module")]
    ConflictingHoleCandidates { name: String },
    /// M3.21 (FG.9) F1 defense-in-depth: a module declares both `?WG` and
    /// `?WG2` (one hole name is a byte-prefix of another). The boundary-safe
    /// substitution (F1) already makes this safe to substitute, but the
    /// authoring pattern is ambiguous/confusing, so discovery fails closed.
    #[error("strategy hole name `{shorter}` is a prefix of `{longer}`; rename one to avoid an ambiguous authoring pattern")]
    PrefixCollidingHoleNames { shorter: String, longer: String },
}

/// Errors from the grid search harness.
#[derive(Debug, thiserror::Error)]
pub enum GridSearchError {
    #[error("kernel has no @strategy annotation")]
    NoStrategy,
    #[error("strategy enumeration failed: {0}")]
    EnumerateFailed(String),
    /// No variant is valid (CU2 fix round): there is no winner and no fallback. `statuses` lists
    /// every variant's reason, in ordinal order.
    #[error("no valid variant: {}", format_statuses(statuses))]
    NoValidVariants { statuses: Vec<(u64, grid_search::VariantStatus)> },
}

/// `ordinal N: <status>; ...` for the `NoValidVariants` message.
pub fn format_statuses(statuses: &[(u64, grid_search::VariantStatus)]) -> String {
    statuses.iter().map(|(o, s)| format!("variant {o}: {s}")).collect::<Vec<_>>().join("; ")
}

#[cfg(test)]
mod tests {
    // Smoke test: confirm modules are reachable.
    #[test]
    fn modules_are_present() {
        // If this compiles, the modules are wired up.
        let _ = crate::enumerator::CARTESIAN_WARN_THRESHOLD;
    }
}
