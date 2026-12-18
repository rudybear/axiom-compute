//! SPIR-V cooperative-matrix codegen for AXIOM-Compute M2.1.
//!
//! Implements code generation for the four cooperative-matrix builtins:
//!   - `coopmat_zero()`  → `OpConstantNull %mat_type_id`
//!   - `coopmat_load(buf, element_offset, stride)` → `OpAccessChain` + `OpCooperativeMatrixLoadKHR`
//!   - `coopmat_mul_add(a, b, c)` → `OpCooperativeMatrixMulAddKHR`
//!   - `coopmat_store(m, buf, element_offset, stride)` → `OpAccessChain` + `OpCooperativeMatrixStoreKHR`
//!   - `coopmat_load_bits` / `coopmat_store_bits` use the SAME two emitters: the typechecker
//!     lowers them to the load / store HIR, and the pointer type passed in is the storage's
//!     own element pointer (`u32`), which SPV_KHR_cooperative_matrix allows to differ from
//!     the matrix component type (see `axc_hir::coopmat::coopmat_bits_components_per_word`).
//!
//! Element-wise builtins (operands and result are cooperative matrices):
//!   - `coopmat_add` / `coopmat_sub` / `coopmat_mul` → `OpFAdd`/`OpFSub`/`OpFMul` (float)
//!     or `OpIAdd`/`OpISub`/`OpIMul` (integer)
//!   - `coopmat_neg` → `OpFNegate` / `OpSNegate`
//!   - `coopmat_scale(a, s)` → `OpMatrixTimesScalar`
//!   - `coopmat_convert(a)` → `OpFConvert` / `OpConvertFToS` / `OpConvertFToU` /
//!     `OpConvertSToF` / `OpConvertUToF` / `OpSConvert` / `OpUConvert` / `OpBitcast`
//!
//! # Caller contract
//!
//! Body.rs calls `emit_expr` on argument expressions FIRST, then passes the
//! resulting SPIR-V `Word` ids to these functions. The coopmat module only
//! needs `b`, `type_cache`, and `caps` — it never calls back into `emit_expr`.
//!
//! # SPIR-V extension requirements
//!
//! Any use of a cooperative-matrix builtin sets `CapabilitiesRequired::coopmat = true`.
//! The emit.rs pass observes this flag and emits:
//!   - `OpCapability CooperativeMatrixKHR`
//!   - `OpCapability VulkanMemoryModel`
//!   - `OpExtension "SPV_KHR_cooperative_matrix"`
//!   - `OpExtension "SPV_KHR_vulkan_memory_model"`
//!   - Changes `OpMemoryModel Logical Vulkan` (instead of GLSL450)
//!
//! # Scope
//!
//! All cooperative-matrix ops use Subgroup scope (3) per the SPIR-V 1.3 spec.
//! The scope is emitted as an OpConstant u32 (cached via `ScalarTypeCache`).
//!
//! # Matrix type caching (AT-619)
//!
//! `OpTypeCooperativeMatrixKHR` must not be duplicated for the same logical type.
//! `CoopMatTypeCache` deduplicates by `CoopMatKey` using a `BTreeMap`.
//!
//! # Memory layout
//!
//! All loads and stores use `RowMajorKHR` (0) layout (AT-613).
//!
//! # MulAdd operands
//!
//! The `Cooperative Matrix Operands` mask is derived from the operand types by
//! `mul_add_operands`: a `Matrix{A,B,C,Result}SignedComponentsKHR` bit for each signed
//! integer matrix, nothing for unsigned-integer or float ones (so an all-float
//! multiply-add still carries `NoneKHR`). Saturating accumulation is never requested.

use std::collections::BTreeMap;
use rspirv::dr::Builder;
use rspirv::spirv::{Word, CooperativeMatrixOperands};
use axc_hir::coopmat::{CoopMatKey, CoopMatUse};
use axc_hir::ty::ScalarTy;
use crate::body::{BodyCodegenError, ScalarTypeCache, CapabilitiesRequired};

// ── Capability helpers ────────────────────────────────────────────────────────

/// Set `caps.float16 = true` when the element type is F16.
///
/// Required because `OpConstantNull` and similar constant-forming instructions on
/// types that contain 16-bit floats are rejected by spirv-val unless `Float16`
/// capability is declared (see SPIR-V validation rule "Cannot form constants of
/// 8- or 16-bit types").
fn observe_coopmat_elem_caps(caps: &mut CapabilitiesRequired, key: CoopMatKey) {
    if key.elem == ScalarTy::F16 {
        caps.float16 = true;
    }
    // An 8-bit integer component type needs `OpCapability Int8` for the `OpTypeInt 8`
    // itself, independently of where the matrix is loaded from.
    if matches!(key.elem, ScalarTy::I8 | ScalarTy::U8) {
        caps.int8 = true;
    }
}

// ── SPIR-V constants ──────────────────────────────────────────────────────────

/// SPIR-V Scope::Subgroup = 3.
pub const SUBGROUP_SCOPE_VALUE: u32 = 3;

/// CooperativeMatrixUse::MatrixAKHR = 0.
const MATRIX_USE_A: u32 = 0;
/// CooperativeMatrixUse::MatrixBKHR = 1.
const MATRIX_USE_B: u32 = 1;
/// CooperativeMatrixUse::MatrixAccumulatorKHR = 2.
const MATRIX_USE_ACCUMULATOR: u32 = 2;

/// CooperativeMatrixLayout::RowMajorKHR = 0.
/// Used for all loads and (by default) stores (AT-613: all loads/stores use row major).
const ROW_MAJOR_LAYOUT: u32 = 0;

/// CooperativeMatrixLayout::ColumnMajorKHR = 1 (M4.2a).
///
/// A core `SPV_KHR_cooperative_matrix` layout OPERAND — no new capability or extension. Used
/// only by `coopmat_store_col` (the ggml-ABI-matched D-output store), never by loads.
const COL_MAJOR_LAYOUT: u32 = 1;

// ── CoopMatTypeCache ──────────────────────────────────────────────────────────

/// Cache of SPIR-V `OpTypeCooperativeMatrixKHR` type IDs, keyed by `CoopMatKey`.
///
/// Cooperative-matrix types must be deduplicated (AT-619).
/// `BTreeMap` is used for deterministic iteration order (AT-418 / AT-622).
#[derive(Debug, Default)]
pub struct CoopMatTypeCache {
    ids: BTreeMap<CoopMatKey, Word>,
}

impl CoopMatTypeCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Get or emit the `OpTypeCooperativeMatrixKHR` type ID for a given key.
    ///
    /// Parameters from the SPIR-V spec (SPIR-V 1.3 + SPV_KHR_cooperative_matrix):
    /// - `component_type`: scalar element type ID
    /// - `scope`: u32 constant ID for Subgroup scope (= 3)
    /// - `rows`, `columns`: u32 constant IDs for M, N dimensions
    /// - `usage`: u32 constant ID for MatrixAKHR/MatrixBKHR/MatrixAccumulatorKHR (0/1/2)
    pub fn get_or_emit(
        &mut self,
        b: &mut Builder,
        type_cache: &mut ScalarTypeCache,
        key: CoopMatKey,
    ) -> Word {
        if let Some(&id) = self.ids.get(&key) {
            return id;
        }

        let elem_type_id = type_cache.scalar_id(b, key.elem);

        // Subgroup scope = 3; workgroup scope = 2 (SPV_NV_cooperative_matrix2).
        let scope_id = type_cache.get_or_emit_u32_const(b, crate::coopmat2::scope_value(&key));

        // M and N dimensions as u32 constants.
        let rows_id = type_cache.get_or_emit_u32_const(b, key.m);
        let cols_id = type_cache.get_or_emit_u32_const(b, key.n);

        // Usage: 0=MatrixA, 1=MatrixB, 2=MatrixAccumulator.
        let usage_val: u32 = match key.use_ {
            CoopMatUse::MatrixA     => MATRIX_USE_A,
            CoopMatUse::MatrixB     => MATRIX_USE_B,
            CoopMatUse::Accumulator => MATRIX_USE_ACCUMULATOR,
        };
        let usage_id = type_cache.get_or_emit_u32_const(b, usage_val);

        // rspirv's type_cooperative_matrix_khr deduplicates by value internally.
        let id = b.type_cooperative_matrix_khr(
            elem_type_id,
            scope_id,
            rows_id,
            cols_id,
            usage_id,
        );

        self.ids.insert(key, id);
        id
    }
}

// ── coopmat_zero ─────────────────────────────────────────────────────────────

/// Emit `coopmat_zero()` → `OpConstantNull %mat_type_id`.
///
/// `result_ty` is the cooperative-matrix key from the let-binding context.
/// Sets `caps.coopmat = true`.
pub fn emit_coopmat_zero(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    coopmat_cache: &mut CoopMatTypeCache,
    caps: &mut CapabilitiesRequired,
    result_ty: CoopMatKey,
) -> Word {
    caps.coopmat = true;
    observe_coopmat_elem_caps(caps, result_ty);
    let mat_type_id = coopmat_cache.get_or_emit(b, type_cache, result_ty);
    b.constant_null(mat_type_id)
}

// ── coopmat_mul_add ──────────────────────────────────────────────────────────

/// Emit `coopmat_mul_add(a, b, c)` → `OpCooperativeMatrixMulAddKHR`.
///
/// `a_id`, `b_id`, `c_id` are pre-evaluated SPIR-V result ids.
/// `result_ty` is the accumulator type (from the HIR, validated to match `c`).
///
/// Sets `caps.coopmat = true`.
#[allow(clippy::too_many_arguments)]
pub fn emit_coopmat_mul_add(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    coopmat_cache: &mut CoopMatTypeCache,
    caps: &mut CapabilitiesRequired,
    result_ty: CoopMatKey,
    operand_tys: &[CoopMatKey],
    a_id: Word,
    b_id: Word,
    c_id: Word,
) -> Result<Word, BodyCodegenError> {
    caps.coopmat = true;
    observe_coopmat_elem_caps(caps, result_ty);
    for key in operand_tys {
        observe_coopmat_elem_caps(caps, *key);
    }

    let mat_type_id = coopmat_cache.get_or_emit(b, type_cache, result_ty);

    // One Matrix{A,B,C,Result}SignedComponentsKHR bit per SIGNED-integer matrix; nothing
    // for float or unsigned-integer matrices; SaturatingAccumulationKHR is never set.
    let operands = mul_add_operands(operand_tys, result_ty)?;

    let result_id = b.cooperative_matrix_mul_add_khr(
        mat_type_id,
        None,
        a_id,
        b_id,
        c_id,
        Some(operands),
    )
    .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    Ok(result_id)
}

// ── coopmat_store ────────────────────────────────────────────────────────────

/// Emit `coopmat_store(m, buf, element_offset, stride)` using pre-extracted buffer ids.
///
/// Used by body.rs which splits the borrow to extract `buf_var_id` and `elem_ptr_ty`
/// from `BufferBindings` before calling this function.
///
/// Lowers to:
/// ```text
/// %zero   = OpConstant u32 0
/// %ptr    = OpAccessChain %elem_ptr_ty %buf_var %zero %element_offset
/// %layout = OpConstant u32 0   ; RowMajorKHR
/// OpCooperativeMatrixStoreKHR %ptr %mat_val %layout %stride None []
/// ```
///
/// Sets `caps.coopmat = true`.
#[allow(clippy::too_many_arguments)]
pub fn emit_coopmat_store_inline(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    caps: &mut CapabilitiesRequired,
    buf_var_id: Word,
    elem_ptr_ty: Word,
    mat_val_id: Word,
    element_offset_id: Word,
    stride_id: Word,
) -> Result<(), BodyCodegenError> {
    caps.coopmat = true;

    // OpAccessChain into the buffer at element_offset (member 0 of the SSBO struct).
    let zero_id = type_cache.get_or_emit_u32_const(b, 0);
    let ptr_id = b.access_chain(elem_ptr_ty, None, buf_var_id, [zero_id, element_offset_id])
        .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    // RowMajorKHR layout constant.
    let layout_id = type_cache.get_or_emit_u32_const(b, ROW_MAJOR_LAYOUT);

    b.cooperative_matrix_store_khr(
        ptr_id,
        mat_val_id,
        layout_id,
        Some(stride_id),
        None,              // no MemoryAccess flags
        std::iter::empty(),
    )
    .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    Ok(())
}

/// Emit `coopmat_store_col(m, buf, element_offset, stride)` using pre-extracted buffer ids (M4.2a).
///
/// Byte-copy of [`emit_coopmat_store_inline`] with the layout `OpConstant` set to
/// `ColumnMajorKHR = 1` instead of `RowMajorKHR = 0` — the ONE difference. Used by the
/// ggml-ABI-matched Q4_K_M variant, whose D (output) buffer is stored column-major
/// (`mul_mm.comp:404`, `ggml-vulkan.cpp:8175`; see M4.2a spec §2.6, §3).
///
/// Lowers to:
/// ```text
/// %zero   = OpConstant u32 0
/// %ptr    = OpAccessChain %elem_ptr_ty %buf_var %zero %element_offset
/// %layout = OpConstant u32 1   ; ColumnMajorKHR
/// OpCooperativeMatrixStoreKHR %ptr %mat_val %layout %stride None []
/// ```
///
/// Sets `caps.coopmat = true`. No new capability: `ColumnMajorKHR` is a layout OPERAND of the
/// existing `SPV_KHR_cooperative_matrix` store instruction, not a distinct SPIR-V capability.
#[allow(clippy::too_many_arguments)]
pub fn emit_coopmat_store_col_inline(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    caps: &mut CapabilitiesRequired,
    buf_var_id: Word,
    elem_ptr_ty: Word,
    mat_val_id: Word,
    element_offset_id: Word,
    stride_id: Word,
) -> Result<(), BodyCodegenError> {
    caps.coopmat = true;

    // OpAccessChain into the buffer at element_offset (member 0 of the SSBO struct).
    let zero_id = type_cache.get_or_emit_u32_const(b, 0);
    let ptr_id = b.access_chain(elem_ptr_ty, None, buf_var_id, [zero_id, element_offset_id])
        .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    // ColumnMajorKHR layout constant (the ONLY delta vs emit_coopmat_store_inline).
    let layout_id = type_cache.get_or_emit_u32_const(b, COL_MAJOR_LAYOUT);

    b.cooperative_matrix_store_khr(
        ptr_id,
        mat_val_id,
        layout_id,
        Some(stride_id),
        None,              // no MemoryAccess flags
        std::iter::empty(),
    )
    .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    Ok(())
}

/// Emit `coopmat_load` using pre-extracted buffer ids.
///
/// Used by body.rs which splits the borrow to extract `buf_var_id` and `elem_ptr_ty`
/// from `BufferBindings` before calling this function.
///
/// Sets `caps.coopmat = true`.
#[allow(clippy::too_many_arguments)]
pub fn emit_coopmat_load_inline(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    coopmat_cache: &mut CoopMatTypeCache,
    caps: &mut CapabilitiesRequired,
    result_ty: CoopMatKey,
    buf_var_id: Word,
    elem_ptr_ty: Word,
    element_offset_id: Word,
    stride_id: Word,
) -> Result<Word, BodyCodegenError> {
    caps.coopmat = true;
    observe_coopmat_elem_caps(caps, result_ty);

    let mat_type_id = coopmat_cache.get_or_emit(b, type_cache, result_ty);

    // Access the element at element_offset in the SSBO (member 0 of the struct).
    let zero_id = type_cache.get_or_emit_u32_const(b, 0);
    let ptr_id = b.access_chain(elem_ptr_ty, None, buf_var_id, [zero_id, element_offset_id])
        .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    // RowMajorKHR = 0.
    let layout_id = type_cache.get_or_emit_u32_const(b, ROW_MAJOR_LAYOUT);

    let result_id = b.cooperative_matrix_load_khr(
        mat_type_id,
        None,
        ptr_id,
        layout_id,
        Some(stride_id),
        None,                  // no MemoryAccess flags
        std::iter::empty(),
    )
    .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    Ok(result_id)
}

// ── CRITICAL-3: Shared-source coopmat emit (SEPARATE from Buffer path) ─────────

/// Emit `coopmat_load` from a Workgroup-class shared array (M3.2 PART B).
///
/// CRITICAL arity difference vs `emit_coopmat_load_inline`:
/// - Buffer path: `access_chain(elem_ptr_ty, None, buf_var_id, [zero_id, element_offset_id])`
///   (TWO indices: struct member-0 + array index — SSBO wraps runtime array in OpTypeStruct).
/// - Shared path: `access_chain(wg_elem_ptr_ty, None, shared_var_id, [element_offset_id])`
///   (ONE index: direct array index — shared array has NO wrapping struct).
///
/// The `wg_elem_ptr_ty` MUST be a Workgroup-class pointer type (from `SharedBindings.elem_ptr_ids`),
/// NOT a StorageBuffer pointer. Using the wrong class or arity produces invalid SPIR-V.
///
/// Sets `caps.coopmat = true`. Also calls `observe_coopmat_elem_caps` for the result type.
/// AT-1614: the shared-source coopmat OpAccessChain has EXACTLY ONE index operand.
#[allow(clippy::too_many_arguments)]
pub fn emit_coopmat_load_shared_inline(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    coopmat_cache: &mut CoopMatTypeCache,
    caps: &mut CapabilitiesRequired,
    result_ty: CoopMatKey,
    shared_var_id: Word,
    wg_elem_ptr_ty: Word,
    element_offset_id: Word,
    stride_id: Word,
) -> Result<Word, BodyCodegenError> {
    caps.coopmat = true;
    observe_coopmat_elem_caps(caps, result_ty);

    let mat_type_id = coopmat_cache.get_or_emit(b, type_cache, result_ty);

    // SINGLE-index access chain: only element offset — NO leading struct-member-0.
    // wg_elem_ptr_ty is a Workgroup-class pointer (NOT StorageBuffer).
    let ptr_id = b.access_chain(wg_elem_ptr_ty, None, shared_var_id, [element_offset_id])
        .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    // RowMajorKHR = 0.
    let layout_id = type_cache.get_or_emit_u32_const(b, ROW_MAJOR_LAYOUT);

    let result_id = b.cooperative_matrix_load_khr(
        mat_type_id,
        None,
        ptr_id,
        layout_id,
        Some(stride_id),
        None,                  // no MemoryAccess flags
        std::iter::empty(),
    )
    .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    Ok(result_id)
}

/// Emit `coopmat_store` to a Workgroup-class shared array (M3.2 PART B).
///
/// Same CRITICAL arity difference: SINGLE-index access chain with Workgroup-class pointer.
/// Sets `caps.coopmat = true`.
#[allow(clippy::too_many_arguments)]
pub fn emit_coopmat_store_shared_inline(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    caps: &mut CapabilitiesRequired,
    shared_var_id: Word,
    wg_elem_ptr_ty: Word,
    mat_val_id: Word,
    element_offset_id: Word,
    stride_id: Word,
) -> Result<(), BodyCodegenError> {
    caps.coopmat = true;

    // SINGLE-index access chain: Workgroup-class pointer, no struct-member-0.
    let ptr_id = b.access_chain(wg_elem_ptr_ty, None, shared_var_id, [element_offset_id])
        .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    // RowMajorKHR layout constant.
    let layout_id = type_cache.get_or_emit_u32_const(b, ROW_MAJOR_LAYOUT);

    b.cooperative_matrix_store_khr(
        ptr_id,
        mat_val_id,
        layout_id,
        Some(stride_id),
        None,              // no MemoryAccess flags
        std::iter::empty(),
    )
    .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    Ok(())
}

// ── MulAdd signedness operands ────────────────────────────────────────────────

/// Compute the `Cooperative Matrix Operands` mask for `OpCooperativeMatrixMulAddKHR`.
///
/// SPV_KHR_cooperative_matrix: integer components of A / B / C / Result are treated as
/// SIGNED only if the matching `Matrix{A,B,C,Result}SignedComponentsKHR` bit is present and
/// as UNSIGNED otherwise, regardless of the `Signedness` of the `OpTypeInt`. The bits "can
/// only be used when the type of the corresponding matrix is an integer type", so float
/// matrices contribute nothing and an all-float multiply keeps `NoneKHR`.
///
/// `operand_tys` is `[a, b, c]` (from the typechecker); `result_ty` is the result type.
/// `SaturatingAccumulationKHR` is never set: the language has no saturating multiply-add.
pub fn mul_add_operands(
    operand_tys: &[CoopMatKey],
    result_ty: CoopMatKey,
) -> Result<CooperativeMatrixOperands, BodyCodegenError> {
    let [a, b_key, c] = operand_tys else {
        return Err(BodyCodegenError::UnexpectedHir(
            "coopmat_mul_add: expected exactly 3 operand types (a, b, c)"
        ));
    };
    let mut operands = CooperativeMatrixOperands::NONE_KHR;
    if a.elem.is_signed_integer() {
        operands |= CooperativeMatrixOperands::MATRIX_A_SIGNED_COMPONENTS_KHR;
    }
    if b_key.elem.is_signed_integer() {
        operands |= CooperativeMatrixOperands::MATRIX_B_SIGNED_COMPONENTS_KHR;
    }
    if c.elem.is_signed_integer() {
        operands |= CooperativeMatrixOperands::MATRIX_C_SIGNED_COMPONENTS_KHR;
    }
    if result_ty.elem.is_signed_integer() {
        operands |= CooperativeMatrixOperands::MATRIX_RESULT_SIGNED_COMPONENTS_KHR;
    }
    Ok(operands)
}

// ── Element-wise arithmetic ───────────────────────────────────────────────────

/// Which component-wise binary operation to emit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatBinaryOp {
    Add,
    Sub,
    /// Component-wise multiply (`OpFMul` / `OpIMul`), NOT a matrix product.
    Mul,
}

/// Emit `coopmat_add` / `coopmat_sub` / `coopmat_mul`.
///
/// Lowers to `OpFAdd` / `OpFSub` / `OpFMul` for float component types and to
/// `OpIAdd` / `OpISub` / `OpIMul` for integer ones. Both operands and the result have the
/// same cooperative-matrix type `ty` (guaranteed by the typechecker).
#[allow(clippy::too_many_arguments)]
pub fn emit_coopmat_binary(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    coopmat_cache: &mut CoopMatTypeCache,
    caps: &mut CapabilitiesRequired,
    op: CoopMatBinaryOp,
    ty: CoopMatKey,
    lhs_id: Word,
    rhs_id: Word,
) -> Result<Word, BodyCodegenError> {
    caps.coopmat = true;
    observe_coopmat_elem_caps(caps, ty);
    let mat_type_id = coopmat_cache.get_or_emit(b, type_cache, ty);
    let is_float = ty.elem.is_float();
    let result = match (op, is_float) {
        (CoopMatBinaryOp::Add, true)  => b.f_add(mat_type_id, None, lhs_id, rhs_id),
        (CoopMatBinaryOp::Sub, true)  => b.f_sub(mat_type_id, None, lhs_id, rhs_id),
        (CoopMatBinaryOp::Mul, true)  => b.f_mul(mat_type_id, None, lhs_id, rhs_id),
        (CoopMatBinaryOp::Add, false) => b.i_add(mat_type_id, None, lhs_id, rhs_id),
        (CoopMatBinaryOp::Sub, false) => b.i_sub(mat_type_id, None, lhs_id, rhs_id),
        (CoopMatBinaryOp::Mul, false) => b.i_mul(mat_type_id, None, lhs_id, rhs_id),
    };
    result.map_err(|e| BodyCodegenError::Rspirv(e.to_string()))
}

/// Emit `coopmat_neg(a)`: `OpFNegate` (float) or `OpSNegate` (integer).
pub fn emit_coopmat_neg(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    coopmat_cache: &mut CoopMatTypeCache,
    caps: &mut CapabilitiesRequired,
    ty: CoopMatKey,
    operand_id: Word,
) -> Result<Word, BodyCodegenError> {
    caps.coopmat = true;
    observe_coopmat_elem_caps(caps, ty);
    let mat_type_id = coopmat_cache.get_or_emit(b, type_cache, ty);
    let result = if ty.elem.is_float() {
        b.f_negate(mat_type_id, None, operand_id)
    } else {
        b.s_negate(mat_type_id, None, operand_id)
    };
    result.map_err(|e| BodyCodegenError::Rspirv(e.to_string()))
}

/// Emit `coopmat_scale(a, s)`: `OpMatrixTimesScalar %mat_type %a %s`.
///
/// `scalar_id` has the matrix component type (guaranteed by the typechecker).
pub fn emit_coopmat_scale(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    coopmat_cache: &mut CoopMatTypeCache,
    caps: &mut CapabilitiesRequired,
    ty: CoopMatKey,
    matrix_id: Word,
    scalar_id: Word,
) -> Result<Word, BodyCodegenError> {
    caps.coopmat = true;
    observe_coopmat_elem_caps(caps, ty);
    let mat_type_id = coopmat_cache.get_or_emit(b, type_cache, ty);
    b.matrix_times_scalar(mat_type_id, None, matrix_id, scalar_id)
        .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))
}

/// Emit `coopmat_convert(a)`: one conversion instruction whose result type is the target
/// cooperative-matrix type (same scope, rows, columns and use; different component type).
pub fn emit_coopmat_convert(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    coopmat_cache: &mut CoopMatTypeCache,
    caps: &mut CapabilitiesRequired,
    source_ty: CoopMatKey,
    result_ty: CoopMatKey,
    operand_id: Word,
) -> Result<Word, BodyCodegenError> {
    use axc_hir::coopmat::{coopmat_convert_kind, CoopMatConvertKind};

    caps.coopmat = true;
    observe_coopmat_elem_caps(caps, source_ty);
    observe_coopmat_elem_caps(caps, result_ty);

    let kind = coopmat_convert_kind(source_ty.elem, result_ty.elem).map_err(|_| {
        BodyCodegenError::UnexpectedHir(
            "coopmat_convert: component-type pair has no conversion (typecheck should have rejected it)"
        )
    })?;
    let mat_type_id = coopmat_cache.get_or_emit(b, type_cache, result_ty);
    let result = match kind {
        CoopMatConvertKind::FConvert => b.f_convert(mat_type_id, None, operand_id),
        CoopMatConvertKind::FToS     => b.convert_f_to_s(mat_type_id, None, operand_id),
        CoopMatConvertKind::FToU     => b.convert_f_to_u(mat_type_id, None, operand_id),
        CoopMatConvertKind::SToF     => b.convert_s_to_f(mat_type_id, None, operand_id),
        CoopMatConvertKind::UToF     => b.convert_u_to_f(mat_type_id, None, operand_id),
        CoopMatConvertKind::SConvert => b.s_convert(mat_type_id, None, operand_id),
        CoopMatConvertKind::UConvert => b.u_convert(mat_type_id, None, operand_id),
        CoopMatConvertKind::Bitcast  => b.bitcast(mat_type_id, None, operand_id),
    };
    result.map_err(|e| BodyCodegenError::Rspirv(e.to_string()))
}
