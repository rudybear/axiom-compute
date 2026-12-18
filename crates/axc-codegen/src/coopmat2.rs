//! Code generation for `SPV_NV_cooperative_matrix2` / `SPV_NV_tensor_addressing`.
//!
//! A kernel "uses cooperative-matrix 2" when it declares a workgroup-scope matrix or calls
//! one of the tensor / decode builtins. Such a module differs from every other module this
//! code generator emits in three ways, all decided here:
//!
//! 1. it is SPIR-V 1.6 (both extensions are written against 1.6, which Vulkan accepts
//!    from Vulkan 1.3), not 1.3;
//! 2. from SPIR-V 1.4 on, `OpEntryPoint` must list EVERY global variable the entry point
//!    references (storage buffers, the push-constant block, shared arrays), not only the
//!    `Input` ones;
//! 3. it declares `OpExtension "SPV_NV_cooperative_matrix2"` (and
//!    `"SPV_NV_tensor_addressing"` when it uses a tensor layout).
//!
//! A module that does not use cooperative-matrix 2 is emitted exactly as before.
//!
//! ## Instructions rspirv does not know
//!
//! rspirv 0.12 (SPIR-V headers 1.3.268) predates both extensions, and its `spirv::Op` is a
//! closed enum, so a `dr::Instruction` cannot carry their opcodes. They are emitted as
//! PLACEHOLDERS: an `OpNop` instruction (which rspirv assembles like any other: result
//! type, result id, operands) whose last two operands are the real opcode and
//! [`RAW_MARKER`]. After `Module::assemble`, [`patch_raw_instructions`] rewrites every
//! such placeholder in the word stream into the real instruction. A genuine `OpNop` has a
//! word count of 1 and this code generator never emits one, so a placeholder cannot be
//! mistaken for anything else. The NV capabilities, which rspirv's `Capability` enum
//! lacks, are pushed as `OpCapability` instructions with a literal operand.

use std::collections::BTreeMap;

use rspirv::dr::{Builder, InsertPoint, Instruction, Operand};
use rspirv::spirv::{Decoration, Op, StorageClass, Word};

use axc_hir::coopmat::{CoopMatBuiltin, CoopMatKey, CoopMatScopeHir};
use axc_hir::control_flow::HirElse;
use axc_hir::expr::{BindingTy, HirExpr, HirExprKind, HirStmt, KernelBodyTyped};
use axc_hir::ty::ScalarTy;

use crate::body::{BodyCodegenError, CapabilitiesRequired, ScalarTypeCache};
use crate::coopmat::CoopMatTypeCache;

/// SPIR-V `Scope::Workgroup`.
pub const WORKGROUP_SCOPE_VALUE: u32 = 2;
/// SPIR-V `Scope::Subgroup`.
pub const SUBGROUP_SCOPE_VALUE: u32 = 3;

/// SPIR-V version of a module that uses `SPV_NV_cooperative_matrix2`.
pub const COOPMAT2_SPIRV_VERSION: (u8, u8) = (1, 6);

/// True if `spirv-val` must check `words` against the Vulkan 1.3 environment: the module
/// is SPIR-V 1.6 or later (every cooperative-matrix-2 module is), which the validator's
/// default environment and the Vulkan 1.1 / 1.2 environments reject by version alone.
///
/// This is the one place that decision is made: the product's validation step
/// (`axc_driver::spirv_val`) and the test helpers all call it.
pub fn spirv_val_needs_vulkan_1_3(words: &[u32]) -> bool {
    let (major, minor) = COOPMAT2_SPIRV_VERSION;
    let threshold: u32 = (u32::from(major) << 16) | (u32::from(minor) << 8);
    words.get(1).is_some_and(|version| *version >= threshold)
}

// Opcodes (SPIR-V headers, `SPV_NV_cooperative_matrix2` / `SPV_NV_tensor_addressing`).
pub const OP_COOPERATIVE_MATRIX_LOAD_TENSOR_NV: u16 = 5367;
pub const OP_TYPE_TENSOR_LAYOUT_NV: u16 = 5370;
pub const OP_TYPE_TENSOR_VIEW_NV: u16 = 5371;
pub const OP_CREATE_TENSOR_LAYOUT_NV: u16 = 5372;
pub const OP_TENSOR_LAYOUT_SET_DIMENSION_NV: u16 = 5373;
pub const OP_TENSOR_LAYOUT_SLICE_NV: u16 = 5375;
pub const OP_CREATE_TENSOR_VIEW_NV: u16 = 5377;
pub const OP_TENSOR_LAYOUT_SET_BLOCK_SIZE_NV: u16 = 5384;

// Capabilities.
pub const CAPABILITY_COOPMAT_TENSOR_ADDRESSING_NV: u32 = 5433;
pub const CAPABILITY_COOPMAT_BLOCK_LOADS_NV: u32 = 5434;
pub const CAPABILITY_TENSOR_ADDRESSING_NV: u32 = 5439;

/// `TensorClampMode::Undefined`: the slice must lie inside the layout dimensions.
const TENSOR_CLAMP_MODE_UNDEFINED: u32 = 0;
/// `TensorAddressingOperands::TensorView`.
const TENSOR_ADDRESSING_TENSOR_VIEW: u32 = 0x1;
/// `TensorAddressingOperands::DecodeFunc`.
const TENSOR_ADDRESSING_DECODE_FUNC: u32 = 0x2;
/// Tensor layouts and views used here are all two-dimensional.
const TENSOR_DIM: u32 = 2;

/// Last operand of a placeholder instruction. See the module documentation.
pub const RAW_MARKER: u32 = 0x4158_4332; // "AXC2"

/// The SPIR-V `Scope` operand of `OpTypeCooperativeMatrixKHR` for a matrix type.
pub fn scope_value(key: &CoopMatKey) -> u32 {
    match key.scope {
        CoopMatScopeHir::Subgroup => SUBGROUP_SCOPE_VALUE,
        CoopMatScopeHir::Workgroup => WORKGROUP_SCOPE_VALUE,
    }
}

/// What a kernel body uses of cooperative-matrix 2. Every field is derived from an
/// instruction or type the module will contain, so the capability set declared from it is
/// exactly what the module needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoopMat2BodyUsage {
    /// A binding has a workgroup-scope matrix type.
    pub workgroup_scope: bool,
    /// The body contains a tensor-addressed load (`coopmat_load_tensor`,
    /// `coopmat_load_tensor_t` or `coopmat_load_decode`).
    pub tensor_addressing: bool,
    /// The body contains a `coopmat_load_tensor_t` (the load goes through a tensor view).
    pub tensor_view: bool,
    /// The body contains a `coopmat_load_decode`. A decode function that no load names
    /// (the typechecker rejects one) does not count and is not emitted.
    pub decode: bool,
}

impl CoopMat2BodyUsage {
    /// True if the module must be emitted as a cooperative-matrix-2 module.
    pub fn any(&self) -> bool {
        self.workgroup_scope || self.tensor_addressing || self.decode
    }
}

/// Scan a kernel body. Every matrix value is bound by a `let` with an explicit type, so
/// the binding table names every matrix type the body uses; the loads are found by
/// walking the statements.
pub fn scan_body(body: &KernelBodyTyped) -> CoopMat2BodyUsage {
    let mut usage = CoopMat2BodyUsage {
        workgroup_scope: body.bindings.iter().any(|b| {
            matches!(b.ty, BindingTy::CoopMatrix(key) if key.scope == CoopMatScopeHir::Workgroup)
        }),
        ..CoopMat2BodyUsage::default()
    };
    scan_stmts(&body.stmts, &mut usage);
    usage
}

fn scan_stmts(stmts: &[HirStmt], usage: &mut CoopMat2BodyUsage) {
    for stmt in stmts {
        match stmt {
            // Matrix-valued expressions only occur as the value of a `let` / assignment.
            HirStmt::Let { init: value, .. } | HirStmt::Assign { value, .. } => scan_expr(value, usage),
            HirStmt::If(hir_if) => {
                scan_stmts(&hir_if.then_block, usage);
                let mut else_arm: Option<&HirElse> = hir_if.else_arm.as_deref();
                while let Some(arm) = else_arm {
                    match arm {
                        HirElse::Block(stmts) => {
                            scan_stmts(stmts, usage);
                            else_arm = None;
                        }
                        HirElse::If(nested) => {
                            scan_stmts(&nested.then_block, usage);
                            else_arm = nested.else_arm.as_deref();
                        }
                    }
                }
            }
            HirStmt::ForRange(hir_for) => scan_stmts(&hir_for.body, usage),
            HirStmt::While(hir_while) => scan_stmts(&hir_while.body, usage),
            HirStmt::Return { .. }
            | HirStmt::BufferWrite { .. }
            | HirStmt::Break { .. }
            | HirStmt::Continue { .. }
            | HirStmt::Barrier { .. }
            | HirStmt::CoopMatStore { .. }
            | HirStmt::SharedWrite { .. }
            | HirStmt::SharedDeclMarker { .. }
            | HirStmt::LocalArrayWrite { .. }
            | HirStmt::VectorLoad4 { .. }
            | HirStmt::LocalArrayDeclMarker { .. } => {}
        }
    }
}

fn scan_expr(expr: &HirExpr, usage: &mut CoopMat2BodyUsage) {
    if let HirExprKind::CoopMatBuiltin { op, args, .. } = &expr.kind {
        match op {
            CoopMatBuiltin::LoadTensor => usage.tensor_addressing = true,
            CoopMatBuiltin::LoadTensorT => {
                usage.tensor_addressing = true;
                usage.tensor_view = true;
            }
            CoopMatBuiltin::LoadDecode => {
                usage.tensor_addressing = true;
                usage.decode = true;
            }
            _ => {}
        }
        for arg in args {
            scan_expr(arg, usage);
        }
    }
}

// ── Placeholder instructions ──────────────────────────────────────────────────

/// A placeholder for an instruction rspirv cannot represent.
fn raw_instruction(
    opcode: u16,
    result_type: Option<Word>,
    result_id: Option<Word>,
    mut operands: Vec<Operand>,
) -> Instruction {
    operands.push(Operand::LiteralBit32(u32::from(opcode)));
    operands.push(Operand::LiteralBit32(RAW_MARKER));
    Instruction::new(Op::Nop, result_type, result_id, operands)
}

/// Rewrite every placeholder of an assembled module into the instruction it stands for.
///
/// A placeholder is `OpNop` with a word count of at least 3 whose last word is
/// [`RAW_MARKER`]; the word before it is the real opcode. The two trailing words are
/// dropped and the first word is rebuilt. Everything else is copied unchanged.
pub fn patch_raw_instructions(words: &[u32]) -> Vec<u32> {
    const HEADER_WORDS: usize = 5;
    let mut out: Vec<u32> = Vec::with_capacity(words.len());
    if words.len() < HEADER_WORDS {
        return words.to_vec();
    }
    out.extend_from_slice(&words[..HEADER_WORDS]);
    let mut cursor: usize = HEADER_WORDS;
    while cursor < words.len() {
        let word_count: usize = (words[cursor] >> 16) as usize;
        let opcode: u32 = words[cursor] & 0xFFFF;
        if word_count == 0 || cursor + word_count > words.len() {
            // Not produced by `Module::assemble`; copy the rest verbatim.
            out.extend_from_slice(&words[cursor..]);
            break;
        }
        let inst: &[u32] = &words[cursor..cursor + word_count];
        if opcode == Op::Nop as u32 && word_count >= 3 && inst[word_count - 1] == RAW_MARKER {
            let real_opcode: u32 = inst[word_count - 2];
            let real_count: u32 = (word_count - 2) as u32;
            out.push((real_count << 16) | (real_opcode & 0xFFFF));
            out.extend_from_slice(&inst[1..word_count - 2]);
        } else {
            out.extend_from_slice(inst);
        }
        cursor += word_count;
    }
    out
}

fn push_to_block(b: &mut Builder, inst: Instruction) -> Result<(), BodyCodegenError> {
    b.insert_into_block(InsertPoint::End, inst)
        .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))
}

// ── Module-level types ────────────────────────────────────────────────────────

/// SPIR-V ids of one decode function, allocated before `main` is emitted so that the
/// loads in `main` can name the function; the function itself is emitted after `main`.
#[derive(Debug, Clone, Copy)]
pub struct DecodeFnIds {
    /// Result id of the `OpFunction`.
    pub fn_id: Word,
    /// `OpTypeFunction %ret %psb_ptr %coords %coords`.
    pub fn_ty: Word,
    /// The return type (a scalar).
    pub ret_ty: Word,
    /// `OpTypePointer PhysicalStorageBuffer %block`: type of the first parameter.
    pub psb_ptr_ty: Word,
    /// `OpTypeArray %uint 2`: type of the block-coordinate / in-block-coordinate parameters.
    pub coord_array_ty: Word,
}

/// Types and ids shared by the tensor-addressed loads of one module.
#[derive(Debug, Default)]
pub struct CoopMat2Globals {
    /// `OpTypeTensorLayoutNV 2 Undefined`. `None` when no tensor load is used.
    pub layout_ty: Option<Word>,
    /// `OpTypeTensorViewNV 2 false 1 0` (the transposing view). `None` unless
    /// `coopmat_load_tensor_t` is used.
    pub view_ty: Option<Word>,
    /// `DecodeFn::id` -> ids.
    pub decode_fns: BTreeMap<u32, DecodeFnIds>,
}

/// Emit the tensor layout / view types and allocate the decode-function ids.
///
/// Type instructions go to the module's type section whatever the builder's current
/// position is, so this may be called while `main` is open (before its first block).
pub fn emit_globals(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    caps: &mut CapabilitiesRequired,
    body: &KernelBodyTyped,
    usage: &CoopMat2BodyUsage,
) -> CoopMat2Globals {
    let mut globals = CoopMat2Globals::default();
    if usage.tensor_addressing {
        let dim_id = type_cache.get_or_emit_u32_const(b, TENSOR_DIM);
        let clamp_id = type_cache.get_or_emit_u32_const(b, TENSOR_CLAMP_MODE_UNDEFINED);
        let layout_ty = b.id();
        b.insert_types_global_values(
            InsertPoint::End,
            raw_instruction(
                OP_TYPE_TENSOR_LAYOUT_NV,
                None,
                Some(layout_ty),
                vec![Operand::IdRef(dim_id), Operand::IdRef(clamp_id)],
            ),
        );
        globals.layout_ty = Some(layout_ty);

        if usage.tensor_view {
            // Permutation (1, 0): view dimension 0 is layout dimension 1 and vice versa.
            let bool_ty = type_cache.scalar_id(b, ScalarTy::Bool);
            let false_id = b.constant_false(bool_ty);
            let one_id = type_cache.get_or_emit_u32_const(b, 1);
            let zero_id = type_cache.get_or_emit_u32_const(b, 0);
            let view_ty = b.id();
            b.insert_types_global_values(
                InsertPoint::End,
                raw_instruction(
                    OP_TYPE_TENSOR_VIEW_NV,
                    None,
                    Some(view_ty),
                    vec![
                        Operand::IdRef(dim_id),
                        Operand::IdRef(false_id),
                        Operand::IdRef(one_id),
                        Operand::IdRef(zero_id),
                    ],
                ),
            );
            globals.view_ty = Some(view_ty);
        }
    }

    if usage.decode {
        let u32_ty = type_cache.scalar_id(b, ScalarTy::U32);
        let dim_id = type_cache.get_or_emit_u32_const(b, TENSOR_DIM);
        let coord_array_ty = b.type_array(u32_ty, dim_id);
        // The block a DecodeFunc's pointer parameter points at. The decode functions this
        // code generator emits never dereference that pointer (they read the kernel's
        // buffers by index, from the block coordinates), so the pointee only has to be a
        // well-formed Block: one u32. An explicit id keeps rspirv from unifying it with
        // another one-u32 struct (the push-constant block), which is decorated differently.
        let block_id = b.id();
        let block_ty = b.type_struct_id(Some(block_id), [u32_ty]);
        b.decorate(block_ty, Decoration::Block, []);
        b.member_decorate(block_ty, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        let psb_ptr_ty = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, block_ty);
        for func in &body.coopmat2.decode_fns {
            caps.observe_type(func.ret);
            if func.ret == ScalarTy::F16 {
                caps.float16 = true;
            }
            if matches!(func.ret, ScalarTy::I8 | ScalarTy::U8) {
                caps.int8 = true;
            }
            let ret_ty = type_cache.scalar_id(b, func.ret);
            let fn_ty = b.type_function(ret_ty, [psb_ptr_ty, coord_array_ty, coord_array_ty]);
            let fn_id = b.id();
            globals.decode_fns.insert(func.id, DecodeFnIds { fn_id, fn_ty, ret_ty, psb_ptr_ty, coord_array_ty });
        }
    }
    globals
}

/// Declare the capabilities and extensions of a cooperative-matrix-2 module.
pub fn emit_capabilities_and_extensions(b: &mut Builder, usage: &CoopMat2BodyUsage) {
    if !usage.any() {
        return;
    }
    let raw_capability = |b: &mut Builder, value: u32| {
        b.module_mut().capabilities.push(Instruction::new(
            Op::Capability,
            None,
            None,
            vec![Operand::LiteralBit32(value)],
        ));
    };
    b.extension("SPV_NV_cooperative_matrix2");
    if usage.tensor_addressing {
        raw_capability(b, CAPABILITY_TENSOR_ADDRESSING_NV);
        raw_capability(b, CAPABILITY_COOPMAT_TENSOR_ADDRESSING_NV);
        b.extension("SPV_NV_tensor_addressing");
    }
    if usage.decode {
        raw_capability(b, CAPABILITY_COOPMAT_BLOCK_LOADS_NV);
        // The DecodeFunc's first parameter is a PhysicalStorageBuffer pointer.
        b.capability(rspirv::spirv::Capability::PhysicalStorageBufferAddresses);
    }
}

// ── Loads ─────────────────────────────────────────────────────────────────────

/// Emit `coopmat_load_tensor`, `coopmat_load_tensor_t` or `coopmat_load_decode`.
///
/// `args` are the evaluated u32 layout arguments in source order:
/// - `LoadTensor` / `LoadTensorT`: `[dim0, dim1, off0, off1]`
/// - `LoadDecode`: `[dim0, dim1, block0, block1, off0, off1]`
///
/// The emitted sequence (R x C result matrix):
///
/// ```text
/// %l0 = OpCreateTensorLayoutNV %layout
/// %l1 = OpTensorLayoutSetBlockSizeNV %layout %l0 %block0 %block1     ; decode only
/// %l2 = OpTensorLayoutSetDimensionNV %layout %l1 %dim0 %dim1         ; dense default strides
/// %l3 = OpTensorLayoutSliceNV %layout %l2 %off0 %R %off1 %C          ; (%C, %R for the view)
/// %m  = OpCooperativeMatrixLoadTensorNV %matrix %ptr %null %l3 None <mask> [%view] [%decode]
/// ```
///
/// `%ptr` is element 0 of the buffer, so it is a multiple of 16 bytes as the extension
/// requires (buffers are bound at offset 0). `%null` is the "Object" operand, whose
/// values only matter for elements a view clips away; nothing is clipped here.
#[allow(clippy::too_many_arguments)]
pub fn emit_tensor_load(
    b: &mut Builder,
    type_cache: &mut ScalarTypeCache,
    coopmat_cache: &mut CoopMatTypeCache,
    caps: &mut CapabilitiesRequired,
    globals: &CoopMat2Globals,
    op: CoopMatBuiltin,
    result_ty: CoopMatKey,
    buf_var_id: Word,
    elem_ptr_ty: Word,
    args: &[Word],
    decode_fn: Option<u32>,
) -> Result<Word, BodyCodegenError> {
    let layout_ty = globals.layout_ty.ok_or(BodyCodegenError::UnexpectedHir(
        "tensor load: the tensor layout type was not emitted",
    ))?;
    let (dim0, dim1, blocks, off0, off1) = match (op, args) {
        (CoopMatBuiltin::LoadTensor | CoopMatBuiltin::LoadTensorT, &[d0, d1, o0, o1]) => (d0, d1, None, o0, o1),
        (CoopMatBuiltin::LoadDecode, &[d0, d1, b0, b1, o0, o1]) => (d0, d1, Some((b0, b1)), o0, o1),
        _ => return Err(BodyCodegenError::UnexpectedHir("tensor load: unexpected builtin or argument count")),
    };

    // The matrix type and the null "Object" (emit_coopmat_zero also records the caps).
    let null_id = crate::coopmat::emit_coopmat_zero(b, type_cache, coopmat_cache, caps, result_ty);
    let mat_type_id = coopmat_cache.get_or_emit(b, type_cache, result_ty);

    let zero_id = type_cache.get_or_emit_u32_const(b, 0);
    let ptr_id = b
        .access_chain(elem_ptr_ty, None, buf_var_id, [zero_id, zero_id])
        .map_err(|e| BodyCodegenError::Rspirv(e.to_string()))?;

    let mut layout_id = b.id();
    push_to_block(b, raw_instruction(OP_CREATE_TENSOR_LAYOUT_NV, Some(layout_ty), Some(layout_id), vec![]))?;
    let mut step = |b: &mut Builder, opcode: u16, values: &[Word]| -> Result<(), BodyCodegenError> {
        let next = b.id();
        let mut operands = vec![Operand::IdRef(layout_id)];
        operands.extend(values.iter().map(|v| Operand::IdRef(*v)));
        push_to_block(b, raw_instruction(opcode, Some(layout_ty), Some(next), operands))?;
        layout_id = next;
        Ok(())
    };
    if let Some((block0, block1)) = blocks {
        step(b, OP_TENSOR_LAYOUT_SET_BLOCK_SIZE_NV, &[block0, block1])?;
    }
    step(b, OP_TENSOR_LAYOUT_SET_DIMENSION_NV, &[dim0, dim1])?;
    let rows_id = type_cache.get_or_emit_u32_const(b, result_ty.m);
    let cols_id = type_cache.get_or_emit_u32_const(b, result_ty.n);
    let (span0, span1) = if op == CoopMatBuiltin::LoadTensorT { (cols_id, rows_id) } else { (rows_id, cols_id) };
    step(b, OP_TENSOR_LAYOUT_SLICE_NV, &[off0, span0, off1, span1])?;

    let mut mask: u32 = 0;
    let mut trailing: Vec<Operand> = Vec::new();
    if op == CoopMatBuiltin::LoadTensorT {
        let view_ty = globals.view_ty.ok_or(BodyCodegenError::UnexpectedHir(
            "coopmat_load_tensor_t: the tensor view type was not emitted",
        ))?;
        let view_id = b.id();
        push_to_block(b, raw_instruction(OP_CREATE_TENSOR_VIEW_NV, Some(view_ty), Some(view_id), vec![]))?;
        mask |= TENSOR_ADDRESSING_TENSOR_VIEW;
        trailing.push(Operand::IdRef(view_id));
    }
    if op == CoopMatBuiltin::LoadDecode {
        let ids = decode_fn
            .and_then(|id| globals.decode_fns.get(&id))
            .ok_or(BodyCodegenError::UnexpectedHir("coopmat_load_decode: unknown decode function"))?;
        mask |= TENSOR_ADDRESSING_DECODE_FUNC;
        trailing.push(Operand::IdRef(ids.fn_id));
    }

    let result_id = b.id();
    let mut operands = vec![
        Operand::IdRef(ptr_id),
        Operand::IdRef(null_id),
        Operand::IdRef(layout_id),
        Operand::LiteralBit32(0),    // Memory Operands: None
        Operand::LiteralBit32(mask), // Tensor Addressing Operands
    ];
    operands.extend(trailing);
    push_to_block(
        b,
        raw_instruction(OP_COOPERATIVE_MATRIX_LOAD_TENSOR_NV, Some(mat_type_id), Some(result_id), operands),
    )?;
    Ok(result_id)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_rewrites_a_placeholder_and_keeps_everything_else() {
        let header = [0x0723_0203u32, 0x0001_0600, 0, 50, 0];
        let mut words: Vec<u32> = header.to_vec();
        // OpCapability Shader (2 words).
        words.extend_from_slice(&[(2 << 16) | 17, 1]);
        // Placeholder: result type %7, result %9, operand %4, then opcode + marker.
        words.extend_from_slice(&[(6 << 16), 7, 9, 4, u32::from(OP_TENSOR_LAYOUT_SET_DIMENSION_NV), RAW_MARKER]);
        // OpReturn.
        words.push((1 << 16) | 253);
        let patched = patch_raw_instructions(&words);
        let mut expected: Vec<u32> = header.to_vec();
        expected.extend_from_slice(&[(2 << 16) | 17, 1]);
        expected.extend_from_slice(&[(4 << 16) | u32::from(OP_TENSOR_LAYOUT_SET_DIMENSION_NV), 7, 9, 4]);
        expected.push((1 << 16) | 253);
        assert_eq!(patched, expected);
    }

    #[test]
    fn patch_leaves_a_real_nop_and_a_module_without_placeholders_alone() {
        let words = vec![0x0723_0203u32, 0x0001_0300, 0, 5, 0, 1 << 16, (2 << 16) | 17, 1];
        assert_eq!(patch_raw_instructions(&words), words);
        // A marker word inside an ordinary instruction is not a placeholder.
        let words = vec![0x0723_0203u32, 0x0001_0300, 0, 5, 0, (4 << 16) | 43, 2, 3, RAW_MARKER];
        assert_eq!(patch_raw_instructions(&words), words);
    }

    #[test]
    fn patch_survives_malformed_input() {
        assert_eq!(patch_raw_instructions(&[1, 2]), vec![1, 2]);
        let words = vec![0x0723_0203u32, 0x0001_0300, 0, 5, 0, (9 << 16) | 17, 1];
        assert_eq!(patch_raw_instructions(&words), words);
        let words = vec![0x0723_0203u32, 0x0001_0300, 0, 5, 0, 0, 0];
        assert_eq!(patch_raw_instructions(&words), words);
    }
}
