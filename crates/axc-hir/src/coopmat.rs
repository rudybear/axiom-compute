//! HIR data types for cooperative-matrix operations (M2.1).
//!
//! This module mirrors `crates/axc-hir/src/subgroup.rs` in layout and discipline.
//! It contains pure HIR data: no codegen dependency, no type-checking logic.
//!
//! M2.1 scope:
//! - `CoopMatUse`: the three matrix roles (A, B, Accumulator).
//! - `CoopMatBuiltin`: the builtin call names (load / store / zero / mul_add, the
//!   column-major store, and the element-wise add / sub / mul / neg / scale / convert).
//! - `CoopMatConvertKind` + `coopmat_convert_kind`: which conversion instruction a
//!   `coopmat_convert` between two component types lowers to.
//! - `CoopMatrixShapeKind`: typed shape-mismatch descriptors for diagnostics.
//! - `CoopMatKey`: cache key used by both HIR (expr annotation) and codegen type cache.
//! - `RESERVED_COOPMAT_BUILTIN_NAMES`: sorted slice for binary_search reserved-name checks.
//! - `is_allowed_coopmat_element`: gate for M2.1's permitted element type set.
//!
//! NOTE: axc-lexer does NOT depend on axc-hir (it is the lowest crate). The
//! `RESERVED_COOPMAT_BUILTIN_NAMES` constant is duplicated in
//! `axc_lexer::token` for the lexer-layer reserved-name check. Two copies of a
//! 4-element constant is acceptable; a future single-source-of-truth helper crate
//! is a documented tech debt item.

use crate::ty::ScalarTy;

// ── CoopMatScopeHir ───────────────────────────────────────────────────────────

/// The scope of a cooperative-matrix operation (HIR level).
///
/// M3.1 adds this to `CoopMatrixShape` and the metadata sidecar so the runtime
/// can verify the device supports the required scope at preflight time.
///
/// Only `Subgroup` is emitted by M3.1 codegen (Scope = 3 in SPIR-V).
/// `Workgroup` is reserved for future milestones.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CoopMatScopeHir {
    /// Subgroup scope (SPIR-V Scope = 3): `matrix[T, M, N, use]` or
    /// `matrix[T, M, N, use, subgroup]`.
    Subgroup,
    /// Workgroup scope (SPIR-V Scope = 2): `matrix[T, M, N, use, workgroup]`.
    /// Needs SPV_NV_cooperative_matrix2 (`cooperativeMatrixWorkgroupScope`).
    Workgroup,
}

impl CoopMatScopeHir {
    /// Source-level keyword: `"subgroup"` or `"workgroup"`.
    pub fn source_name(self) -> &'static str {
        match self {
            CoopMatScopeHir::Subgroup => "subgroup",
            CoopMatScopeHir::Workgroup => "workgroup",
        }
    }
}

// ── CoopMatUse ────────────────────────────────────────────────────────────────

/// The `use` tag carried on every cooperative-matrix value.
///
/// Per SPV_KHR_cooperative_matrix:
/// - `MatrixAKHR  = 0`
/// - `MatrixBKHR  = 1`
/// - `MatrixAccumulatorKHR = 2`
///
/// The raw SPIR-V u32 values are NOT spelled out in tests; tests compare against
/// rspirv's typed `CooperativeMatrixUse` enum (via `use_to_rspirv` in axc-codegen).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum CoopMatUse {
    MatrixA,
    MatrixB,
    Accumulator,
}

impl CoopMatUse {
    /// Source-level keyword used in the `matrix[T, M, N, use]` type.
    ///
    /// Returns `"a"`, `"b"`, or `"accumulator"`.
    pub fn source_name(self) -> &'static str {
        match self {
            CoopMatUse::MatrixA => "a",
            CoopMatUse::MatrixB => "b",
            CoopMatUse::Accumulator => "accumulator",
        }
    }

    /// Parse the source-level keyword; `None` for unknown strings.
    ///
    /// This is case-sensitive: `"A"` returns `None`.
    pub fn from_source_name(s: &str) -> Option<CoopMatUse> {
        match s {
            "a" => Some(CoopMatUse::MatrixA),
            "b" => Some(CoopMatUse::MatrixB),
            "accumulator" => Some(CoopMatUse::Accumulator),
            _ => None,
        }
    }
}

impl std::fmt::Display for CoopMatUse {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.source_name())
    }
}

// ── CoopMatrixShapeKind ───────────────────────────────────────────────────────

/// Descriptor carried in `CoopMatrixShapeMismatch` diagnostic payloads.
///
/// Variant-per-failure-mode rather than a single string — strings are for humans,
/// enums are for machines (§AXIOM-Compute anti-pattern #7).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatrixShapeKind {
    /// The K dimension of mul_add did not match: `a.n != b.m`.
    KDimMismatch { a_n: u32, b_m: u32 },
    /// The accumulator M did not match `a.m`.
    AccumulatorMMismatch { c_m: u32, a_m: u32 },
    /// The accumulator N did not match `b.n`.
    AccumulatorNMismatch { c_n: u32, b_n: u32 },
    /// The A argument was not tagged `MatrixA`.
    AUseMismatch { found: CoopMatUse },
    /// The B argument was not tagged `MatrixB`.
    BUseMismatch { found: CoopMatUse },
    /// The C argument was not tagged `Accumulator`.
    CUseMismatch { found: CoopMatUse },
    /// The element types of A and B do not match.
    ABElementMismatch { a_elem: ScalarTy, b_elem: ScalarTy },
    /// A, B and the accumulator do not all have the same scope (`subgroup` / `workgroup`).
    ScopeMismatch { a: CoopMatScopeHir, b: CoopMatScopeHir, c: CoopMatScopeHir },
}

// ── CoopMatLoadSource ─────────────────────────────────────────────────────────

/// Discriminates the source of a coopmat_load / coopmat_store operation (M3.2).
///
/// - `Buffer(slot)`: load from an SSBO buffer parameter (the M2.1 default).
///   Uses a TWO-index access chain `[%0, %element_offset]` (struct member 0 + array index).
///   Byte-identical to the pre-M3.2 emit path — existing call sites use this variant.
///
/// - `Shared(id)`: load from a workgroup-shared array (M3.2 PART B).
///   Uses a SINGLE-index access chain `[%element_offset]` with Workgroup pointer class.
///   Uses `emit_coopmat_load_shared_inline` / `emit_coopmat_store_shared_inline`.
///   The stride is in ELEMENTS of the shared row (differs from SSBO row stride).
///
/// Adding this as an additive enum is safe: existing construction sites build
/// `Buffer(..)` — the Buffer path is byte-identical to M2.1 (AT-1613 guards this).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatLoadSource {
    /// Load/store via a buffer SSBO parameter (M2.1 default). `u32` is the 0-based
    /// buffer-parameter slot (buffer_position), same as the old `buf_param_index`.
    Buffer(u32),
    /// Load/store via a workgroup-shared array (M3.2 PART B). `u32` is the SharedId.0.
    Shared(u32),
    /// `coopmat_load_decode` only: the buffer-parameter slot the load points at and the
    /// decode function (`DecodeFn::id`) that produces each element.
    BufferDecode { slot: u32, decode_fn: u32 },
}

impl CoopMatLoadSource {
    /// True if this is a Buffer source (SSBO path, M2.1 default).
    pub fn is_buffer(&self) -> bool {
        matches!(self, CoopMatLoadSource::Buffer(_))
    }

    /// True if this is a Shared source (Workgroup path, M3.2).
    pub fn is_shared(&self) -> bool {
        matches!(self, CoopMatLoadSource::Shared(_))
    }
}

// ── CoopMatBuiltin ────────────────────────────────────────────────────────────

/// The five cooperative-matrix builtin call names (M2.1 + M4.2a `StoreCol`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatBuiltin {
    /// `coopmat_zero() -> matrix[T, M, N, use]` — result from expected-type context.
    Zero,
    /// `coopmat_load(buf, element_offset, stride) -> matrix[T, M, N, use]`.
    Load,
    /// `coopmat_store(m, buf, element_offset, stride)` — void; statement-only. Row-major layout.
    Store,
    /// `coopmat_mul_add(a, b, c) -> matrix[T, M, N, accumulator]`.
    MulAdd,
    /// `coopmat_add(a, b)` — component-wise add; operands must have identical matrix types.
    Add,
    /// `coopmat_sub(a, b)` — component-wise subtract; operands must have identical matrix types.
    Sub,
    /// `coopmat_mul(a, b)` — COMPONENT-WISE multiply (not a matrix product); identical types.
    Mul,
    /// `coopmat_neg(a)` — component-wise negate. Float or signed-integer components only.
    Neg,
    /// `coopmat_scale(a, s)` — every component times the scalar `s` of the component type.
    ///
    /// REQUIREMENT (SPV_KHR_cooperative_matrix): `s` must have the same value in every
    /// invocation of the matrix's scope (the subgroup). A scalar that differs between
    /// lanes is undefined behaviour. The compiler has no sound uniformity analysis; it
    /// only warns (`HirWarning::CoopMatScaleScalarNotProvablyUniform`, see
    /// `coopmat_flow`) when the scalar visibly depends on a per-invocation builtin.
    /// `subgroup_broadcast_first(s)` makes a value uniform.
    Scale,
    /// `coopmat_convert(a)` — component-type conversion. The target type is the declared type
    /// of the `let` / assignment target; rows, columns and use must be unchanged.
    Convert,
    /// `coopmat_store_col(m, buf, element_offset, stride)` — void; statement-only (M4.2a).
    ///
    /// Identical arity/typing to `Store`; differs ONLY in the emitted SPIR-V layout operand
    /// (`CooperativeMatrixLayoutColumnMajorKHR = 1` instead of `RowMajorKHR = 0`). Added for the
    /// ggml-ABI-matched Q4_K_M variant, whose D output is column-major (§3, M4.2a spec).
    StoreCol,
    /// `coopmat_load_tensor(buf, dim0, dim1, off0, off1)` (SPV_NV_cooperative_matrix2):
    /// `buf` is a row-major `dim0 x dim1` tensor; element `(r, c)` of the result is
    /// `buf[(off0 + r) * dim1 + (off1 + c)]`.
    LoadTensor,
    /// `coopmat_load_tensor_t(buf, dim0, dim1, off0, off1)`: the transposed read, through a
    /// tensor view: element `(r, c)` of the result is `buf[(off0 + c) * dim1 + (off1 + r)]`.
    LoadTensorT,
    /// `coopmat_load_decode(buf, decode_fn, dim0, dim1, block0, block1, off0, off1)`:
    /// element `(r, c)` of the result is `decode_fn(b0, b1, i0, i1)` where
    /// `off0 + r = b0 * block0 + i0` and `off1 + c = b1 * block1 + i1`.
    LoadDecode,
}

impl CoopMatBuiltin {
    /// Return the canonical source-code name for this builtin.
    pub fn source_name(self) -> &'static str {
        match self {
            CoopMatBuiltin::Zero => "coopmat_zero",
            CoopMatBuiltin::Load => "coopmat_load",
            CoopMatBuiltin::Store => "coopmat_store",
            CoopMatBuiltin::MulAdd => "coopmat_mul_add",
            CoopMatBuiltin::StoreCol => "coopmat_store_col",
            CoopMatBuiltin::Add => "coopmat_add",
            CoopMatBuiltin::Sub => "coopmat_sub",
            CoopMatBuiltin::Mul => "coopmat_mul",
            CoopMatBuiltin::Neg => "coopmat_neg",
            CoopMatBuiltin::Scale => "coopmat_scale",
            CoopMatBuiltin::Convert => "coopmat_convert",
            CoopMatBuiltin::LoadTensor => "coopmat_load_tensor",
            CoopMatBuiltin::LoadTensorT => "coopmat_load_tensor_t",
            CoopMatBuiltin::LoadDecode => "coopmat_load_decode",
        }
    }

    /// Parse a source-level call name into a `CoopMatBuiltin`, or `None`.
    pub fn from_source_name(s: &str) -> Option<CoopMatBuiltin> {
        match s {
            "coopmat_zero" => Some(CoopMatBuiltin::Zero),
            "coopmat_load" => Some(CoopMatBuiltin::Load),
            "coopmat_store" => Some(CoopMatBuiltin::Store),
            "coopmat_mul_add" => Some(CoopMatBuiltin::MulAdd),
            "coopmat_store_col" => Some(CoopMatBuiltin::StoreCol),
            "coopmat_add" => Some(CoopMatBuiltin::Add),
            "coopmat_sub" => Some(CoopMatBuiltin::Sub),
            "coopmat_mul" => Some(CoopMatBuiltin::Mul),
            "coopmat_neg" => Some(CoopMatBuiltin::Neg),
            "coopmat_scale" => Some(CoopMatBuiltin::Scale),
            "coopmat_convert" => Some(CoopMatBuiltin::Convert),
            "coopmat_load_tensor" => Some(CoopMatBuiltin::LoadTensor),
            "coopmat_load_tensor_t" => Some(CoopMatBuiltin::LoadTensorT),
            "coopmat_load_decode" => Some(CoopMatBuiltin::LoadDecode),
            _ => None,
        }
    }

    /// Number of source-level arguments accepted by this builtin.
    ///
    /// - `Zero`:      0 args.
    /// - `Load`:      3 args (buf, element_offset, stride).
    /// - `Store`:     4 args (m, buf, element_offset, stride).
    /// - `MulAdd`:    3 args (a, b, c).
    /// - `StoreCol`:  4 args (m, buf, element_offset, stride) — same arity as `Store`.
    pub fn arity(self) -> usize {
        match self {
            CoopMatBuiltin::Zero => 0,
            CoopMatBuiltin::Load => 3,
            CoopMatBuiltin::Store => 4,
            CoopMatBuiltin::MulAdd => 3,
            CoopMatBuiltin::StoreCol => 4,
            CoopMatBuiltin::Add | CoopMatBuiltin::Sub | CoopMatBuiltin::Mul => 2,
            CoopMatBuiltin::Neg => 1,
            CoopMatBuiltin::Scale => 2,
            CoopMatBuiltin::Convert => 1,
            CoopMatBuiltin::LoadTensor | CoopMatBuiltin::LoadTensorT => 5,
            CoopMatBuiltin::LoadDecode => 8,
        }
    }

    /// True if this builtin's return type is determined by expected-type context
    /// (Zero and Load) rather than by arguments (MulAdd) or is void (Store / StoreCol).
    pub fn needs_expected_type(self) -> bool {
        match self {
            CoopMatBuiltin::Zero | CoopMatBuiltin::Load | CoopMatBuiltin::Convert
            | CoopMatBuiltin::LoadTensor | CoopMatBuiltin::LoadTensorT
            | CoopMatBuiltin::LoadDecode => true,
            CoopMatBuiltin::Store | CoopMatBuiltin::MulAdd | CoopMatBuiltin::StoreCol
            | CoopMatBuiltin::Add | CoopMatBuiltin::Sub | CoopMatBuiltin::Mul
            | CoopMatBuiltin::Neg | CoopMatBuiltin::Scale => false,
        }
    }
}

// ── CoopMatStoreLayout ────────────────────────────────────────────────────────

/// Discriminates the SPIR-V layout operand emitted by a `coopmat_store*` statement (M4.2a).
///
/// `RowMajor` is the M2.1 default (`coopmat_store`, `RowMajorKHR = 0`); `ColMajor` is the M4.2a
/// addition (`coopmat_store_col`, `ColumnMajorKHR = 1`) — both are legal layout operands of the
/// core `SPV_KHR_cooperative_matrix` store instruction (no new capability).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatStoreLayout {
    /// `RowMajorKHR = 0` — `coopmat_store`.
    RowMajor,
    /// `ColumnMajorKHR = 1` — `coopmat_store_col` (M4.2a).
    ColMajor,
}

// ── CoopMatConvertKind ────────────────────────────────────────────────────────

/// Which SPIR-V conversion instruction a `coopmat_convert` lowers to.
///
/// SPV_KHR_cooperative_matrix allows `OpConvertFToU`, `OpConvertFToS`, `OpConvertSToF`,
/// `OpConvertUToF`, `OpUConvert`, `OpSConvert` and `OpFConvert` on cooperative matrices
/// "if the component types are appropriate", and `OpBitcast` between integer component
/// types of the same width. The result must keep the operand's scope, rows, columns and use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatConvertKind {
    /// float → float of a different width (`OpFConvert`).
    FConvert,
    /// float → signed integer (`OpConvertFToS`).
    FToS,
    /// float → unsigned integer (`OpConvertFToU`).
    FToU,
    /// signed integer → float (`OpConvertSToF`).
    SToF,
    /// unsigned integer → float (`OpConvertUToF`).
    UToF,
    /// signed integer → signed integer of a different width (`OpSConvert`).
    SConvert,
    /// unsigned integer → unsigned integer of a different width (`OpUConvert`).
    UConvert,
    /// integer → integer of the same width and the other signedness (`OpBitcast`).
    Bitcast,
}

/// Why a component-type pair has no `coopmat_convert` lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatConvertRejection {
    /// Source and target component types are the same type.
    SameType,
    /// Integer → integer changing BOTH width and signedness. Not one SPIR-V instruction
    /// (`OpUConvert` needs an unsigned result, `OpSConvert` sign-extends); convert the width
    /// first and the signedness second, in two `coopmat_convert` steps.
    WidthAndSignChange,
    /// One of the types is not a numeric cooperative-matrix component type.
    NotNumeric,
}

/// Select the conversion instruction for `from` → `to` component types.
///
/// Both types must already have passed `is_allowed_coopmat_element`.
pub fn coopmat_convert_kind(
    from: ScalarTy,
    to: ScalarTy,
) -> Result<CoopMatConvertKind, CoopMatConvertRejection> {
    if from == to {
        return Err(CoopMatConvertRejection::SameType);
    }
    let numeric = |t: ScalarTy| t.is_integer() || t.is_float();
    if !numeric(from) || !numeric(to) {
        return Err(CoopMatConvertRejection::NotNumeric);
    }
    match (from.is_float(), to.is_float()) {
        (true, true) => Ok(CoopMatConvertKind::FConvert),
        (true, false) => Ok(if to.is_signed_integer() {
            CoopMatConvertKind::FToS
        } else {
            CoopMatConvertKind::FToU
        }),
        (false, true) => Ok(if from.is_signed_integer() {
            CoopMatConvertKind::SToF
        } else {
            CoopMatConvertKind::UToF
        }),
        (false, false) => {
            let same_width = from.bit_width() == to.bit_width();
            let same_sign = from.is_signed_integer() == to.is_signed_integer();
            match (same_width, same_sign) {
                // Same width and same sign is the same type, handled above.
                (true, _) => Ok(CoopMatConvertKind::Bitcast),
                (false, true) => Ok(if from.is_signed_integer() {
                    CoopMatConvertKind::SConvert
                } else {
                    CoopMatConvertKind::UConvert
                }),
                (false, false) => Err(CoopMatConvertRejection::WidthAndSignChange),
            }
        }
    }
}

// ── RESERVED_COOPMAT_BUILTIN_NAMES ───────────────────────────────────────────

/// Sorted-for-binary-search list of the five cooperative-matrix builtin names
/// (`coopmat_store_col` added M4.2a).
///
/// Used by the HIR reserved-name check to reject `let coopmat_load = ...` etc.
/// MUST remain sorted lexicographically. The lexer-layer copy in
/// `axc_lexer::token` must stay in sync whenever this list changes.
pub const RESERVED_COOPMAT_BUILTIN_NAMES: &[&str] = &[
    "coopmat_add",
    "coopmat_convert",
    "coopmat_load",
    "coopmat_load_decode",
    "coopmat_load_tensor",
    "coopmat_load_tensor_t",
    "coopmat_mul",
    "coopmat_mul_add",
    "coopmat_neg",
    "coopmat_scale",
    "coopmat_store",
    "coopmat_store_col",
    "coopmat_sub",
    "coopmat_zero",
];

/// Returns `true` if `name` is a reserved cooperative-matrix builtin identifier.
///
/// Uses binary search on the sorted `RESERVED_COOPMAT_BUILTIN_NAMES` slice.
pub fn is_reserved_coopmat_builtin(name: &str) -> bool {
    RESERVED_COOPMAT_BUILTIN_NAMES.binary_search(&name).is_ok()
}

// ── is_allowed_coopmat_element ────────────────────────────────────────────────

/// M2.1 permitted cooperative-matrix element type set: F16, F32, I8, U8, I32, U32.
///
/// F64 and Bool matrix elements are explicitly rejected. bf16 as a matrix element
/// is also rejected (bf16 as a primitive type is out of scope for M2.1).
/// I16 / U16 are also rejected.
pub fn is_allowed_coopmat_element(ty: ScalarTy) -> bool {
    matches!(
        ty,
        ScalarTy::F16 | ScalarTy::F32
        | ScalarTy::I8 | ScalarTy::U8
        | ScalarTy::I32 | ScalarTy::U32
    )
}

// ── CoopMatKey ────────────────────────────────────────────────────────────────

/// Cache key for the codegen-side `CoopMatTypeCache` and `CoopMatNullCache`.
///
/// Placed in HIR because it composes HIR-level fields; codegen reuses it
/// without creating an additional indirection layer.
///
/// `PartialOrd + Ord` are required by `BTreeMap<CoopMatKey, Word>` (determinism
/// invariant: no HashMap-driven emission order — M1.3 precedent).
///
/// M3.1 adds `k` (the contraction dimension) and `result_type` (the accumulator
/// element type). These are internal-cache-key fields only; the EMITTED SPIR-V
/// `OpTypeCooperativeMatrixKHR` operands are (elem, scope, m, n, use_) — unchanged.
/// The new fields make the key self-describing for the driver/metadata path without
/// altering the emitted module (AT-1508).
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CoopMatKey {
    pub elem: ScalarTy,
    pub m: u32,
    pub n: u32,
    /// Contraction dimension K (a.n == b.m, guaranteed by KDimMismatch typecheck). M3.1.
    pub k: u32,
    pub use_: CoopMatUse,
    /// Accumulator result element type (== elem for all-f16 case). M3.1.
    pub result_type: ScalarTy,
    /// Scope of the matrix. Part of the type: two matrices of different scope never mix.
    pub scope: CoopMatScopeHir,
}

impl std::fmt::Display for CoopMatKey {
    /// Source-syntax spelling, e.g. `matrix[f16, 16, 16, a]` — used in diagnostics.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // The subgroup-scope type keeps its four-argument spelling.
        match self.scope {
            CoopMatScopeHir::Subgroup => {
                write!(f, "matrix[{}, {}, {}, {}]", self.elem.display_name(), self.m, self.n, self.use_)
            }
            CoopMatScopeHir::Workgroup => write!(
                f,
                "matrix[{}, {}, {}, {}, workgroup]",
                self.elem.display_name(), self.m, self.n, self.use_
            ),
        }
    }
}

// ── CoopMatrixShape ───────────────────────────────────────────────────────────

/// Full cooperative-matrix shape derived from the kernel body (M3.1).
///
/// Stored in `KernelAnnotations.coop_matrix` and serialized into the metadata
/// sidecar so the runtime can build `CoopMatRequiredShape` without hardcoding
/// any dimension or type. Derived during HIR lowering from the `coopmat_mul_add`
/// operand types (see `derive_coopmat_shape` in `lower.rs`).
///
/// Previously: annotation shape from `@cooperative_matrix(M, N, K, ...)`.
/// M3.1 extends it with `result_type` and `scope` and sources the values from
/// the TYPECHECKED body (so K = a.n = b.m is guaranteed by the existing
/// `KDimMismatch` typecheck — no new validation needed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoopMatrixShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_elem: ScalarTy,
    pub b_elem: ScalarTy,
    pub c_elem: ScalarTy,
    /// Accumulator result element type (== c_elem for all-f16 case). M3.1.
    pub result_type: ScalarTy,
    /// SPIR-V scope used for all cooperative-matrix ops in this kernel. M3.1.
    /// M3.1 codegen always emits Subgroup (scope = 3).
    pub scope: CoopMatScopeHir,
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coopmat_use_from_source_name_a() {
        assert_eq!(CoopMatUse::from_source_name("a"), Some(CoopMatUse::MatrixA));
    }

    #[test]
    fn coopmat_use_from_source_name_b() {
        assert_eq!(CoopMatUse::from_source_name("b"), Some(CoopMatUse::MatrixB));
    }

    #[test]
    fn coopmat_use_from_source_name_accumulator() {
        assert_eq!(CoopMatUse::from_source_name("accumulator"), Some(CoopMatUse::Accumulator));
    }

    #[test]
    fn coopmat_use_from_source_name_unknown_is_none() {
        // Case-sensitive: uppercase is not a valid use token.
        assert_eq!(CoopMatUse::from_source_name("x"), None);
        assert_eq!(CoopMatUse::from_source_name("A"), None);
        assert_eq!(CoopMatUse::from_source_name("Accumulator"), None);
        assert_eq!(CoopMatUse::from_source_name(""), None);
    }

    #[test]
    fn coopmat_builtin_from_source_name_happy() {
        // All five names round-trip via from_source_name / source_name.
        for &builtin in &[
            CoopMatBuiltin::Zero,
            CoopMatBuiltin::Load,
            CoopMatBuiltin::Store,
            CoopMatBuiltin::MulAdd,
            CoopMatBuiltin::StoreCol,
        ] {
            let name = builtin.source_name();
            let parsed = CoopMatBuiltin::from_source_name(name);
            assert_eq!(parsed, Some(builtin), "round-trip failed for {name}");
        }
    }

    #[test]
    fn coopmat_builtin_arity_correct() {
        assert_eq!(CoopMatBuiltin::Zero.arity(), 0);
        assert_eq!(CoopMatBuiltin::Load.arity(), 3);
        assert_eq!(CoopMatBuiltin::Store.arity(), 4);
        assert_eq!(CoopMatBuiltin::MulAdd.arity(), 3);
        assert_eq!(CoopMatBuiltin::StoreCol.arity(), 4);
        assert_eq!(CoopMatBuiltin::Add.arity(), 2);
        assert_eq!(CoopMatBuiltin::Sub.arity(), 2);
        assert_eq!(CoopMatBuiltin::Mul.arity(), 2);
        assert_eq!(CoopMatBuiltin::Neg.arity(), 1);
        assert_eq!(CoopMatBuiltin::Scale.arity(), 2);
        assert_eq!(CoopMatBuiltin::Convert.arity(), 1);
    }

    #[test]
    fn coopmat_elementwise_builtin_names_round_trip() {
        for op in [
            CoopMatBuiltin::Add, CoopMatBuiltin::Sub, CoopMatBuiltin::Mul,
            CoopMatBuiltin::Neg, CoopMatBuiltin::Scale, CoopMatBuiltin::Convert,
        ] {
            assert_eq!(CoopMatBuiltin::from_source_name(op.source_name()), Some(op));
            assert!(is_reserved_coopmat_builtin(op.source_name()), "{} must be reserved", op.source_name());
        }
        // Only Convert takes its result type from the declared type of the target.
        assert!(CoopMatBuiltin::Convert.needs_expected_type());
        for op in [CoopMatBuiltin::Add, CoopMatBuiltin::Sub, CoopMatBuiltin::Mul,
                   CoopMatBuiltin::Neg, CoopMatBuiltin::Scale] {
            assert!(!op.needs_expected_type(), "{} result type comes from its operands", op.source_name());
        }
    }

    #[test]
    fn coopmat_convert_kind_selects_the_right_instruction() {
        use ScalarTy::*;
        assert_eq!(coopmat_convert_kind(F16, F32), Ok(CoopMatConvertKind::FConvert));
        assert_eq!(coopmat_convert_kind(F32, F16), Ok(CoopMatConvertKind::FConvert));
        assert_eq!(coopmat_convert_kind(F32, I32), Ok(CoopMatConvertKind::FToS));
        assert_eq!(coopmat_convert_kind(F16, U8), Ok(CoopMatConvertKind::FToU));
        assert_eq!(coopmat_convert_kind(I8, F16), Ok(CoopMatConvertKind::SToF));
        assert_eq!(coopmat_convert_kind(U32, F32), Ok(CoopMatConvertKind::UToF));
        assert_eq!(coopmat_convert_kind(I8, I32), Ok(CoopMatConvertKind::SConvert));
        assert_eq!(coopmat_convert_kind(I32, I8), Ok(CoopMatConvertKind::SConvert));
        assert_eq!(coopmat_convert_kind(U8, U32), Ok(CoopMatConvertKind::UConvert));
        assert_eq!(coopmat_convert_kind(I32, U32), Ok(CoopMatConvertKind::Bitcast));
        assert_eq!(coopmat_convert_kind(U8, I8), Ok(CoopMatConvertKind::Bitcast));
        assert_eq!(coopmat_convert_kind(F32, F32), Err(CoopMatConvertRejection::SameType));
        assert_eq!(coopmat_convert_kind(U8, I32), Err(CoopMatConvertRejection::WidthAndSignChange));
        assert_eq!(coopmat_convert_kind(I8, U32), Err(CoopMatConvertRejection::WidthAndSignChange));
        assert_eq!(coopmat_convert_kind(Bool, F32), Err(CoopMatConvertRejection::NotNumeric));
    }

    #[test]
    fn coopmat_builtin_needs_expected_type() {
        assert!(CoopMatBuiltin::Zero.needs_expected_type(), "Zero needs expected type");
        assert!(CoopMatBuiltin::Load.needs_expected_type(), "Load needs expected type");
        assert!(!CoopMatBuiltin::Store.needs_expected_type(), "Store is void — no expected type");
        assert!(!CoopMatBuiltin::MulAdd.needs_expected_type(), "MulAdd result is from args");
        assert!(!CoopMatBuiltin::StoreCol.needs_expected_type(), "StoreCol is void — no expected type");
    }

    /// M4.2a: `coopmat_store_col` mirrors `coopmat_store`'s arity/void-ness exactly — only the
    /// emitted layout operand differs (codegen-level, not typing-level).
    #[test]
    fn coopmat_store_col_mirrors_store_arity_and_voidness() {
        assert_eq!(CoopMatBuiltin::StoreCol.arity(), CoopMatBuiltin::Store.arity());
        assert_eq!(
            CoopMatBuiltin::StoreCol.needs_expected_type(),
            CoopMatBuiltin::Store.needs_expected_type()
        );
    }

    #[test]
    fn reserved_coopmat_builtin_names_is_sorted_for_binary_search() {
        // The constant MUST be sorted for binary_search to work correctly.
        let mut sorted = RESERVED_COOPMAT_BUILTIN_NAMES.to_vec();
        sorted.sort_unstable();
        assert_eq!(
            RESERVED_COOPMAT_BUILTIN_NAMES,
            sorted.as_slice(),
            "RESERVED_COOPMAT_BUILTIN_NAMES must be sorted lexicographically"
        );
        // All four names are recoverable via binary_search.
        for name in RESERVED_COOPMAT_BUILTIN_NAMES {
            assert!(
                RESERVED_COOPMAT_BUILTIN_NAMES.binary_search(name).is_ok(),
                "{name} not found via binary_search"
            );
        }
    }

    #[test]
    fn is_allowed_coopmat_element_accepts_f16_f32_i8_u8_i32_u32() {
        // Allowed types.
        assert!(is_allowed_coopmat_element(ScalarTy::F16), "F16 should be allowed");
        assert!(is_allowed_coopmat_element(ScalarTy::F32), "F32 should be allowed");
        assert!(is_allowed_coopmat_element(ScalarTy::I8), "I8 should be allowed");
        assert!(is_allowed_coopmat_element(ScalarTy::U8), "U8 should be allowed");
        assert!(is_allowed_coopmat_element(ScalarTy::I32), "I32 should be allowed");
        assert!(is_allowed_coopmat_element(ScalarTy::U32), "U32 should be allowed");

        // Disallowed types.
        assert!(!is_allowed_coopmat_element(ScalarTy::F64), "F64 must be rejected");
        assert!(!is_allowed_coopmat_element(ScalarTy::Bool), "Bool must be rejected");
        assert!(!is_allowed_coopmat_element(ScalarTy::I16), "I16 must be rejected");
        assert!(!is_allowed_coopmat_element(ScalarTy::U16), "U16 must be rejected");
        assert!(!is_allowed_coopmat_element(ScalarTy::I64), "I64 must be rejected");
        assert!(!is_allowed_coopmat_element(ScalarTy::U64), "U64 must be rejected");
    }
}
