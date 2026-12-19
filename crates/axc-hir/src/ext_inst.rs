//! HIR data types for the GLSL.std.450 extended-instruction builtin family (M3.2c).
//!
//! This module mirrors `crates/axc-hir/src/q4_0.rs` in layout and discipline.
//! It contains pure HIR data: no codegen dependency, no type-checking logic.
//!
//! These builtins lower to a SPIR-V `OpExtInst` referencing the `GLSL.std.450`
//! extended instruction set (the FIRST `OpExtInstImport` ever emitted by codegen).
//! The import is emitted ONCE per module (cached set-id) — see
//! `axc-codegen/src/ext_inst.rs` and `ScalarTypeCache::get_or_emit_glsl450_set`.
//!
//! M3.2c-exp shipped one variant: `Exp` (GLSL.std.450 instruction 27). The scalar-cast
//! change adds the f32 rounding / clamping helpers a quantizing kernel needs:
//! `floor` (Floor = 8), `round` (RoundEven = 2), `abs` (FAbs = 4), `fmin` (FMin = 37)
//! and `fmax` (FMax = 40). Other ext-insts (exp2=29, log=28, ...) stay OUT OF
//! SCOPE (anti-pattern #4: no feature without a test).
//!
//! Naming: the two-operand ones are `fmin` / `fmax`, not `min` / `max`, because builtin
//! names are reserved identifiers and shipped kernels already bind `min` as a variable.

use crate::ty::ScalarTy;

// ── ExtInstBuiltin ────────────────────────────────────────────────────────────

/// The GLSL.std.450 extended-instruction builtin family (M3.2c).
///
/// Every variant takes `f32` operands, returns `f32` and lowers to a single
/// `OpExtInst %f32 %glsl450_set <opcode> %operands...` in codegen.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExtInstBuiltin {
    /// `exp(x: f32) -> f32` — natural exponential via GLSL.std.450 `Exp` (=27).
    ///
    /// Lowers to `%r = OpExtInst %f32 %glsl450_set 27 %x`. Needs NO new SPIR-V
    /// capability (`GLSL.std.450` is an `OpExtInstImport`, not an `OpCapability`;
    /// `OpExtInst Exp` on an f32 operand needs only `Shader` + `Float32`, both
    /// baseline). Replaces the M3.2b Taylor `exp` approximation, faithful only for
    /// near-uniform attention (post-max logit gaps ≲ 0.7), with a true exp valid
    /// over the full real attention logit range.
    Exp,
    /// `floor(x: f32) -> f32` — GLSL.std.450 `Floor` (=8): largest integer <= x.
    Floor,
    /// `round(x: f32) -> f32` — GLSL.std.450 `RoundEven` (=2): nearest integer, ties
    /// to even (`round(2.5) == 2.0`, `round(3.5) == 4.0`).
    ///
    /// Deliberately NOT GLSL.std.450 `Round` (=1), whose tie direction is
    /// implementation-defined and would make a quantizer differ between vendors.
    Round,
    /// `abs(x: f32) -> f32` — GLSL.std.450 `FAbs` (=4).
    Abs,
    /// `fmin(a: f32, b: f32) -> f32` — GLSL.std.450 `FMin` (=37).
    ///
    /// The result is undefined when either operand is NaN, and which of `-0.0` /
    /// `+0.0` is returned for a mixed-zero pair is unspecified.
    Fmin,
    /// `fmax(a: f32, b: f32) -> f32` — GLSL.std.450 `FMax` (=40). Same NaN and
    /// signed-zero caveats as `fmin`.
    Fmax,
    /// `sqrt(x: f32) -> f32` — GLSL.std.450 `Sqrt` (=31); CUDA `sqrtf`, which is correctly rounded.
    ///
    /// For NORMAL operands the special values agree on CUDA, NVIDIA Vulkan and Lavapipe:
    /// `sqrt(+-0) = +-0`, `sqrt(inf) = inf`, and a negative, `-inf` or NaN operand gives NaN.
    /// (GLSL.std.450 leaves `Sqrt` undefined only for `x < 0`.) Accuracy: within 3 ULP of the f64
    /// reference on every backend tested (measured worst: CUDA 0, NVIDIA Vulkan 1, Lavapipe 0).
    ///
    /// **Denormal operands.** The SPIR-V does not declare `DenormPreserve`, so a Vulkan device may
    /// flush them. NVIDIA does: `sqrt(denormal) = 0`, and a negative denormal gives `-0` rather than
    /// NaN. CUDA (`--ftz=false`) and Lavapipe return the finite result (NaN for a negative one).
    Sqrt,
    /// `inverse_sqrt(x: f32) -> f32` — GLSL.std.450 `InverseSqrt` (=32); CUDA `rsqrtf` (2 ULP).
    ///
    /// For NORMAL operands the special values agree on all three backends: `inverse_sqrt(+-0) = +-inf`,
    /// `inverse_sqrt(inf) = 0`, and a negative, `-inf` or NaN operand gives NaN. (GLSL.std.450 leaves
    /// `InverseSqrt` undefined for `x <= 0`; the three backends tested agree anyway.) Accuracy: within
    /// 3 ULP of the f64 reference (measured worst: 2 integer ULP, 1.51 ULP before rounding, on CUDA and
    /// NVIDIA Vulkan, near 1.0156; Lavapipe 1).
    ///
    /// **Denormal operands** are flushed on NVIDIA Vulkan: `inverse_sqrt(denormal) = +inf` (a negative
    /// denormal gives `-inf`), where CUDA and Lavapipe return the finite value. A normalisation such as
    /// `inverse_sqrt(mean_square + eps)` must therefore add an `eps >= FLT_MIN` (2^-126).
    InverseSqrt,
}

impl ExtInstBuiltin {
    /// Every variant, in declaration order.
    pub const ALL: [ExtInstBuiltin; 8] = [
        ExtInstBuiltin::Exp,
        ExtInstBuiltin::Floor,
        ExtInstBuiltin::Round,
        ExtInstBuiltin::Abs,
        ExtInstBuiltin::Fmin,
        ExtInstBuiltin::Fmax,
        ExtInstBuiltin::Sqrt,
        ExtInstBuiltin::InverseSqrt,
    ];

    /// The canonical source-code name for this builtin.
    pub fn source_name(self) -> &'static str {
        match self {
            ExtInstBuiltin::Exp   => "exp",
            ExtInstBuiltin::Floor => "floor",
            ExtInstBuiltin::Round => "round",
            ExtInstBuiltin::Abs   => "abs",
            ExtInstBuiltin::Fmin  => "fmin",
            ExtInstBuiltin::Fmax  => "fmax",
            ExtInstBuiltin::Sqrt  => "sqrt",
            ExtInstBuiltin::InverseSqrt => "inverse_sqrt",
        }
    }

    /// Parse a source-level call name into an `ExtInstBuiltin`, or `None`.
    pub fn from_source_name(s: &str) -> Option<ExtInstBuiltin> {
        ExtInstBuiltin::ALL.into_iter().find(|b| b.source_name() == s)
    }

    /// Number of source-level arguments accepted by this builtin (all `f32`).
    ///
    /// - `Exp`, `Floor`, `Round`, `Abs`: 1
    /// - `Fmin`, `Fmax`: 2
    pub fn arity(self) -> usize {
        match self {
            ExtInstBuiltin::Exp
            | ExtInstBuiltin::Floor
            | ExtInstBuiltin::Round
            | ExtInstBuiltin::Abs
            | ExtInstBuiltin::Sqrt
            | ExtInstBuiltin::InverseSqrt => 1,
            ExtInstBuiltin::Fmin | ExtInstBuiltin::Fmax => 2,
        }
    }

    /// HIR return type for this builtin: always F32.
    pub fn return_ty(self) -> ScalarTy {
        ScalarTy::F32
    }

    /// The GLSL.std.450 extended-instruction opcode (the literal passed to
    /// `OpExtInst`).
    ///
    /// - `Exp`: 27 (GLSL.std.450 `Exp`; `Log`=28, `Exp2`=29, `Sqrt`=31 are distinct).
    /// - `Round`: 2 (`RoundEven`, not `Round`=1), `Abs`: 4 (`FAbs`), `Floor`: 8,
    ///   `Fmin`: 37 (`FMin`), `Fmax`: 40 (`FMax`).
    pub fn glsl450_opcode(self) -> u32 {
        match self {
            ExtInstBuiltin::Exp   => 27,
            ExtInstBuiltin::Floor => 8,
            ExtInstBuiltin::Round => 2,
            ExtInstBuiltin::Abs   => 4,
            ExtInstBuiltin::Fmin  => 37,
            ExtInstBuiltin::Fmax  => 40,
            ExtInstBuiltin::Sqrt  => 31,
            ExtInstBuiltin::InverseSqrt => 32,
        }
    }
}

// ── RESERVED_EXT_INST_BUILTIN_NAMES ───────────────────────────────────────────

/// Sorted-for-binary-search list of the GLSL.std.450 ext-inst builtin names.
///
/// Used by the HIR reserved-name check to reject `let exp = ...` etc.
/// MUST remain sorted lexicographically; verified by the unit test below.
pub const RESERVED_EXT_INST_BUILTIN_NAMES: &[&str] = &[
    "abs",
    "exp",
    "floor",
    "fmax",
    "fmin",
    "inverse_sqrt",
    "round",
    "sqrt",
];

/// Returns `true` if `name` is a reserved GLSL.std.450 ext-inst builtin identifier.
///
/// Uses binary search on the sorted `RESERVED_EXT_INST_BUILTIN_NAMES` slice.
pub fn is_reserved_ext_inst_builtin(name: &str) -> bool {
    RESERVED_EXT_INST_BUILTIN_NAMES.binary_search(&name).is_ok()
}

// ── Tests ──────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ext_inst_builtin_from_source_name_exp() {
        assert_eq!(ExtInstBuiltin::from_source_name("exp"), Some(ExtInstBuiltin::Exp));
    }

    #[test]
    fn ext_inst_builtin_from_source_name_unknown_is_none() {
        assert_eq!(ExtInstBuiltin::from_source_name("exp2"), None);
        assert_eq!(ExtInstBuiltin::from_source_name("log"), None);
        assert_eq!(ExtInstBuiltin::from_source_name(""), None);
        assert_eq!(ExtInstBuiltin::from_source_name("Exp"), None);
    }

    #[test]
    fn ext_inst_builtin_source_name_round_trip() {
        for builtin in ExtInstBuiltin::ALL {
            let name = builtin.source_name();
            assert_eq!(
                ExtInstBuiltin::from_source_name(name),
                Some(builtin),
                "round-trip failed for {name}"
            );
        }
    }

    #[test]
    fn ext_inst_builtin_arity_correct() {
        assert_eq!(ExtInstBuiltin::Exp.arity(), 1, "Exp arity must be 1");
        assert_eq!(ExtInstBuiltin::Floor.arity(), 1);
        assert_eq!(ExtInstBuiltin::Round.arity(), 1);
        assert_eq!(ExtInstBuiltin::Abs.arity(), 1);
        assert_eq!(ExtInstBuiltin::Fmin.arity(), 2);
        assert_eq!(ExtInstBuiltin::Fmax.arity(), 2);
        assert_eq!(ExtInstBuiltin::Sqrt.arity(), 1);
        assert_eq!(ExtInstBuiltin::InverseSqrt.arity(), 1);
    }

    #[test]
    fn ext_inst_builtin_return_ty_correct() {
        for builtin in ExtInstBuiltin::ALL {
            assert_eq!(builtin.return_ty(), ScalarTy::F32, "{}", builtin.source_name());
        }
    }

    #[test]
    fn ext_inst_builtin_glsl450_opcode_correct() {
        // GLSL.std.450 Exp = 27 (Log=28, Exp2=29, Sqrt=31 are distinct).
        assert_eq!(ExtInstBuiltin::Exp.glsl450_opcode(), 27);
        // Values from the GLSL.std.450 extended instruction set specification.
        assert_eq!(ExtInstBuiltin::Round.glsl450_opcode(), 2, "RoundEven, not Round (=1)");
        assert_eq!(ExtInstBuiltin::Abs.glsl450_opcode(), 4, "FAbs");
        assert_eq!(ExtInstBuiltin::Floor.glsl450_opcode(), 8, "Floor");
        assert_eq!(ExtInstBuiltin::Fmin.glsl450_opcode(), 37, "FMin");
        assert_eq!(ExtInstBuiltin::Fmax.glsl450_opcode(), 40, "FMax");
        assert_eq!(ExtInstBuiltin::Sqrt.glsl450_opcode(), 31, "Sqrt");
        assert_eq!(ExtInstBuiltin::InverseSqrt.glsl450_opcode(), 32, "InverseSqrt");
    }

    #[test]
    fn ext_inst_builtin_names_do_not_reserve_min_or_max() {
        // Shipped kernels bind `min` as a variable (examples/q4km_matmul_genome_best.axc).
        assert!(!is_reserved_ext_inst_builtin("min"));
        assert!(!is_reserved_ext_inst_builtin("max"));
        assert_eq!(RESERVED_EXT_INST_BUILTIN_NAMES.len(), ExtInstBuiltin::ALL.len());
        for builtin in ExtInstBuiltin::ALL {
            assert!(is_reserved_ext_inst_builtin(builtin.source_name()));
        }
    }

    #[test]
    fn is_reserved_ext_inst_builtin_positive() {
        assert!(is_reserved_ext_inst_builtin("exp"));
    }

    #[test]
    fn is_reserved_ext_inst_builtin_negative() {
        assert!(!is_reserved_ext_inst_builtin("exp2"));
        assert!(!is_reserved_ext_inst_builtin("log"));
        assert!(!is_reserved_ext_inst_builtin("band"));
        assert!(!is_reserved_ext_inst_builtin(""));
        assert!(!is_reserved_ext_inst_builtin("EXP"));
    }

    #[test]
    fn reserved_ext_inst_builtin_names_is_sorted_for_binary_search() {
        let mut sorted = RESERVED_EXT_INST_BUILTIN_NAMES.to_vec();
        sorted.sort_unstable();
        assert_eq!(
            RESERVED_EXT_INST_BUILTIN_NAMES,
            sorted.as_slice(),
            "RESERVED_EXT_INST_BUILTIN_NAMES must be sorted lexicographically"
        );
        for name in RESERVED_EXT_INST_BUILTIN_NAMES {
            assert!(
                RESERVED_EXT_INST_BUILTIN_NAMES.binary_search(name).is_ok(),
                "{name} not found via binary_search"
            );
        }
        assert!(
            RESERVED_EXT_INST_BUILTIN_NAMES.binary_search(&"band").is_err(),
            "band must NOT be found in RESERVED_EXT_INST_BUILTIN_NAMES"
        );
    }
}
