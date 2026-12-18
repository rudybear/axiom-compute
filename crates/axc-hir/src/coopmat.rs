//! HIR data types for cooperative-matrix operations (M2.1).
//!
//! This module mirrors `crates/axc-hir/src/subgroup.rs` in layout and discipline.
//! It contains pure HIR data: no codegen dependency, no type-checking logic.
//!
//! M2.1 scope:
//! - `CoopMatUse`: the three matrix roles (A, B, Accumulator).
//! - `CoopMatBuiltin`: the builtin call names (load / store / zero / mul_add, the
//!   column-major store, the element-wise add / sub / mul / neg / scale / convert, and
//!   the bit-reinterpreting `coopmat_load_bits` / `coopmat_store_bits`).
//! - `coopmat_bits_components_per_word` + `check_coopmat_bits_operands`: the layout and
//!   the static operand rules of the bit-reinterpreting load / store.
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

/// The sixteen cooperative-matrix builtin call names.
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
    /// `coopmat_load_bits(src, word_offset, word_stride) -> matrix[T, M, N, use]`: a
    /// row-major load that REINTERPRETS `u32` storage as packed matrix components.
    /// See [`coopmat_bits_components_per_word`] for the layout and the unit rules.
    ///
    /// Source-level name only: the typechecker lowers it to the same HIR node as `Load`
    /// (the SPIR-V instruction is identical; only the pointee type of the pointer differs,
    /// and that follows from the storage's declared element type).
    LoadBits,
    /// `coopmat_store_bits(m, dst, word_offset, word_stride)`: the row-major store
    /// counterpart of `LoadBits` (statement-only). Lowers to the same HIR as `Store`.
    StoreBits,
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
            CoopMatBuiltin::LoadBits => "coopmat_load_bits",
            CoopMatBuiltin::StoreBits => "coopmat_store_bits",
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
            "coopmat_load_bits" => Some(CoopMatBuiltin::LoadBits),
            "coopmat_store_bits" => Some(CoopMatBuiltin::StoreBits),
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
    /// - `LoadBits`:  3 args (src, word_offset, word_stride).
    /// - `StoreBits`: 4 args (m, dst, word_offset, word_stride).
    /// - `LoadTensor` / `LoadTensorT`: 5 args (buf, dim0, dim1, off0, off1).
    /// - `LoadDecode`: 8 args (buf, decode_fn, dim0, dim1, block0, block1, off0, off1).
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
            CoopMatBuiltin::LoadBits => 3,
            CoopMatBuiltin::StoreBits => 4,
            CoopMatBuiltin::LoadTensor | CoopMatBuiltin::LoadTensorT => 5,
            CoopMatBuiltin::LoadDecode => 8,
        }
    }

    /// True if this builtin's return type is determined by expected-type context
    /// (Zero and Load) rather than by arguments (MulAdd) or is void (Store / StoreCol).
    pub fn needs_expected_type(self) -> bool {
        match self {
            CoopMatBuiltin::Zero | CoopMatBuiltin::Load | CoopMatBuiltin::Convert
            | CoopMatBuiltin::LoadBits
            | CoopMatBuiltin::LoadTensor | CoopMatBuiltin::LoadTensorT
            | CoopMatBuiltin::LoadDecode => true,
            CoopMatBuiltin::Store | CoopMatBuiltin::MulAdd | CoopMatBuiltin::StoreCol
            | CoopMatBuiltin::StoreBits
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

/// Sorted-for-binary-search list of the sixteen cooperative-matrix builtin names.
///
/// Used by the HIR reserved-name check to reject `let coopmat_load = ...` etc.
/// MUST remain sorted lexicographically. The lexer-layer copy in
/// `axc_lexer::token` must stay in sync whenever this list changes.
pub const RESERVED_COOPMAT_BUILTIN_NAMES: &[&str] = &[
    "coopmat_add",
    "coopmat_convert",
    "coopmat_load",
    "coopmat_load_bits",
    "coopmat_load_decode",
    "coopmat_load_tensor",
    "coopmat_load_tensor_t",
    "coopmat_mul",
    "coopmat_mul_add",
    "coopmat_neg",
    "coopmat_scale",
    "coopmat_store",
    "coopmat_store_bits",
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

// ── Bit-reinterpreting ("punned") load / store ───────────────────────────────

/// Number of matrix components of type `component` held by ONE `storage` element in a
/// `coopmat_load_bits` / `coopmat_store_bits`, or `None` if the pair is not supported.
///
/// Supported: `u32` storage holding `f16` (2 per word), `i8` or `u8` (4 per word).
/// Component `k` of a word occupies bits `[k*w, (k+1)*w)` (`w` = component width), i.e.
/// the lowest-addressed component is in the LOW bits: Vulkan requires host and device
/// endianness to match and every supported target is little-endian. So for f16:
/// `word = bits(c0) | (bits(c1) << 16)`.
///
/// # What the specifications say
///
/// SPV_KHR_cooperative_matrix, `OpCooperativeMatrixLoadKHR` and (identically)
/// `OpCooperativeMatrixStoreKHR`:
///
/// > *Pointer* is a pointer. Its type must be an **OpTypePointer** whose *Type* operand
/// > is a scalar or vector type. If the **Shader** capability was declared, *Pointer*
/// > must point into an array and any **ArrayStride** decoration on *Pointer* is ignored.
///
/// Nothing ties that scalar type to the matrix's component type. Issues section:
///
/// > Should strides be in bytes or elements? [...] RESOLVED: Stride is in elements of
/// > the pointee type (which can be different than the matrix component type).
///
/// > Should we allow the Pointer type and matrix component type to mismatch?
/// > RESOLVED: Yes, this makes it easier to efficiently load matrix data into shared
/// > memory, which can be declared to use a larger type (e.g. uvec4). The *Stride*
/// > parameter is interpreted in units of the pointed-to type, not in units of the
/// > matrix's component type.
///
/// `RowMajorKHR` layout:
///
/// > Elements (row,*) of the result of load or store operations are taken in order from
/// > contiguous locations starting at *Pointer*[row\**Stride*] [...] *Stride* must be
/// > greater than 0 when passed to **OpCooperativeMatrixStoreKHR** and must be greater
/// > than or equal to 0 when passed to **OpCooperativeMatrixLoadKHR**.
///
/// GLSL_KHR_cooperative_matrix says the same at source level (`coopMatLoad` has overloads
/// for every 8..64-bit scalar and 2/4-vector array type, independent of the matrix type):
///
/// > [...] elements (row,*) of the result are taken in order from contiguous locations
/// > starting at buf[element + row*stride].
///
/// > (3) For the load/store functions, can the component type mismatch the array element
/// > type? RESOLVED: Yes [...] The stride parameter is interpreted in units of the
/// > pointed-to type, not in units of the matrix's component type.
///
/// `element` indexes `buf`, so it too counts ARRAY elements. Vulkan adds
/// VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986:
///
/// > the *Pointer* and *Stride* operands must be aligned to at least the lesser of 16
/// > bytes or the natural alignment of a row or column (depending on ColumnMajor) of the
/// > matrix (where the natural alignment is the number of columns/rows multiplied by the
/// > component size).
///
/// # Units in `.axc`
///
/// Both `word_offset` and `word_stride` therefore count `u32` WORDS of the storage, and
/// are passed to SPIR-V unchanged (the offset is the `OpAccessChain` index, the stride is
/// the *Stride* operand): no hidden arithmetic. A matrix row of `N` components occupies
/// `N / per_word` consecutive words starting at word `word_offset + row * word_stride`.
/// A consequence is that a row can only start on a word boundary.
pub fn coopmat_bits_components_per_word(storage: ScalarTy, component: ScalarTy) -> Option<u32> {
    if storage != ScalarTy::U32 {
        return None;
    }
    match component {
        ScalarTy::F16 => Some(2),
        ScalarTy::I8 | ScalarTy::U8 => Some(4),
        _ => None,
    }
}

/// Why a `coopmat_load_bits` / `coopmat_store_bits` with compile-time-known operands
/// cannot be right. Produced by [`check_coopmat_bits_operands`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatBitsOperandError {
    /// A row of `cols` components does not fill a whole number of storage words.
    RowNotWholeWords { cols: u32, per_word: u32 },
    /// The stride of a store is 0 (SPIR-V: "must be greater than 0" for a store).
    StoreStrideZero,
    /// `word_offset` or `word_stride` is not a multiple of `required_words`
    /// (VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986).
    Misaligned { is_stride: bool, value: u32, required_words: u32 },
    /// The last row ends past the end of a shared array of known length.
    OutOfBounds { last_word_end: u64, storage_len: u32 },
}

/// Statically check the operands of a punned load / store.
///
/// `offset` / `stride` are `Some` only when the argument is an integer literal;
/// `storage_len` is `Some` only for a shared array whose length is known. Every check is
/// skipped when the operand it needs is not known, so a `Some(err)` result is never a
/// false positive: each variant is a violation of the SPIR-V / Vulkan rule quoted on
/// [`coopmat_bits_components_per_word`] or an access outside the array.
///
/// The bounds check is what catches the likeliest mistake, a stride written in
/// COMPONENTS instead of words (twice too large for f16): the last row then lands
/// outside a tightly sized staging array.
pub fn check_coopmat_bits_operands(
    key: CoopMatKey,
    per_word: u32,
    is_store: bool,
    offset: Option<u32>,
    stride: Option<u32>,
    storage_len: Option<u32>,
) -> Option<CoopMatBitsOperandError> {
    if per_word == 0 || !key.n.is_multiple_of(per_word) {
        return Some(CoopMatBitsOperandError::RowNotWholeWords { cols: key.n, per_word });
    }
    let row_words: u32 = key.n / per_word;
    if is_store && stride == Some(0) {
        return Some(CoopMatBitsOperandError::StoreStrideZero);
    }
    // min(16 bytes, row bytes) expressed in 4-byte words. row bytes = row_words * 4, so
    // this is min(4, row_words) words; both are whole numbers of words.
    let required_words: u32 = row_words.min(4);
    for (is_stride, value) in [(false, offset), (true, stride)] {
        if let Some(v) = value {
            if !v.is_multiple_of(required_words) {
                return Some(CoopMatBitsOperandError::Misaligned { is_stride, value: v, required_words });
            }
        }
    }
    if let (Some(off), Some(st), Some(len)) = (offset, stride, storage_len) {
        let last_word_end: u64 =
            off as u64 + (key.m.saturating_sub(1)) as u64 * st as u64 + row_words as u64;
        if last_word_end > len as u64 {
            return Some(CoopMatBitsOperandError::OutOfBounds { last_word_end, storage_len: len });
        }
    }
    None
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

    fn f16_tile(m: u32, n: u32) -> CoopMatKey {
        CoopMatKey { elem: ScalarTy::F16, m, n, k: n, use_: CoopMatUse::MatrixA, result_type: ScalarTy::F16, scope: CoopMatScopeHir::Subgroup }
    }

    #[test]
    fn bits_pairs_are_u32_storage_with_f16_or_8_bit_components() {
        assert_eq!(coopmat_bits_components_per_word(ScalarTy::U32, ScalarTy::F16), Some(2));
        assert_eq!(coopmat_bits_components_per_word(ScalarTy::U32, ScalarTy::I8), Some(4));
        assert_eq!(coopmat_bits_components_per_word(ScalarTy::U32, ScalarTy::U8), Some(4));
        for (storage, component) in [
            (ScalarTy::U32, ScalarTy::U32), (ScalarTy::U32, ScalarTy::F32), (ScalarTy::U32, ScalarTy::I32),
            (ScalarTy::I32, ScalarTy::F16), (ScalarTy::F32, ScalarTy::F16), (ScalarTy::F16, ScalarTy::F16),
            (ScalarTy::U8, ScalarTy::U8),
        ] {
            assert_eq!(coopmat_bits_components_per_word(storage, component), None, "{storage:?} / {component:?}");
        }
    }

    #[test]
    fn bits_operand_checks_only_fire_on_known_operands() {
        use CoopMatBitsOperandError as E;
        let key = f16_tile(16, 16); // 8 words per row; alignment 4 words
        // Nothing known: nothing diagnosed, for a load and for a store.
        assert_eq!(check_coopmat_bits_operands(key, 2, false, None, None, None), None);
        assert_eq!(check_coopmat_bits_operands(key, 2, true, None, None, Some(1)), None);
        // A length alone, or a length with only one of offset / stride, proves nothing.
        assert_eq!(check_coopmat_bits_operands(key, 2, false, Some(0), None, Some(8)), None);
        assert_eq!(check_coopmat_bits_operands(key, 2, false, None, Some(16), Some(8)), None);
        // Exact fit, padded stride, zero-stride load.
        assert_eq!(check_coopmat_bits_operands(key, 2, false, Some(0), Some(8), Some(128)), None);
        assert_eq!(check_coopmat_bits_operands(key, 2, true, Some(128), Some(12), Some(316)), None);
        assert_eq!(check_coopmat_bits_operands(key, 2, false, Some(0), Some(0), Some(8)), None);
        // Violations.
        assert_eq!(check_coopmat_bits_operands(key, 2, true, None, Some(0), None), Some(E::StoreStrideZero));
        assert_eq!(
            check_coopmat_bits_operands(key, 2, false, None, Some(6), None),
            Some(E::Misaligned { is_stride: true, value: 6, required_words: 4 })
        );
        assert_eq!(
            check_coopmat_bits_operands(key, 2, false, Some(2), None, None),
            Some(E::Misaligned { is_stride: false, value: 2, required_words: 4 })
        );
        assert_eq!(
            check_coopmat_bits_operands(key, 2, false, Some(0), Some(16), Some(128)),
            Some(E::OutOfBounds { last_word_end: 248, storage_len: 128 })
        );
        assert_eq!(
            check_coopmat_bits_operands(key, 2, false, Some(u32::MAX - 3), Some(u32::MAX - 3), Some(u32::MAX)),
            Some(E::OutOfBounds { last_word_end: (u32::MAX - 3) as u64 * 16 + 8, storage_len: u32::MAX })
        );
        // A 4-column f16 row is 2 words = 8 bytes: the required alignment is one row.
        assert_eq!(check_coopmat_bits_operands(f16_tile(16, 4), 2, false, Some(2), Some(6), None), None);
        assert_eq!(
            check_coopmat_bits_operands(f16_tile(16, 4), 2, false, None, Some(3), None),
            Some(E::Misaligned { is_stride: true, value: 3, required_words: 2 })
        );
        // 3 f16 columns are one and a half words.
        assert_eq!(
            check_coopmat_bits_operands(f16_tile(16, 3), 2, false, None, None, None),
            Some(E::RowNotWholeWords { cols: 3, per_word: 2 })
        );
    }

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
