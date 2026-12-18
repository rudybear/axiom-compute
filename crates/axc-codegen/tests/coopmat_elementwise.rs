//! Element-wise cooperative-matrix builtins and integer cooperative matrices:
//! typecheck diagnostics, SPIR-V lowering and spirv-val validation (no GPU needed).
//!
//! Builtins covered: `coopmat_add`, `coopmat_sub`, `coopmat_mul`, `coopmat_neg`,
//! `coopmat_scale`, `coopmat_convert`, and the signed-component operands of
//! `coopmat_mul_add` for i8 / u8 operands with an i32 / u32 accumulator.
//!
//! GPU execution of the same builtins is in
//! `crates/axc-driver/tests/dispatch_coopmat_elementwise.rs`.

use axc_codegen::{emit_module, CodegenOptions};
use axc_hir::lower_module;
use axc_parser::parse;
use rspirv::spirv::Op;

// ── Helpers ───────────────────────────────────────────────────────────────────

fn compile_ok(src: &str) -> Vec<u32> {
    let (ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty(), "lex errors: {lex_errs:?}");
    assert!(parse_errs.is_empty(), "parse errors: {parse_errs:?}");
    let (hir, hir_errs, _warns) = lower_module(&ast);
    assert!(hir_errs.is_empty(), "hir errors: {hir_errs:?}");
    let words = emit_module(&hir, &CodegenOptions::default()).expect("codegen must succeed");
    spirv_val_check(&words);
    words
}

/// Lower a source that must parse but fail typechecking; returns the Debug text of the errors.
fn hir_errors(src: &str) -> String {
    let (ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty(), "lex errors: {lex_errs:?}");
    assert!(parse_errs.is_empty(), "parse errors: {parse_errs:?}");
    let (_hir, hir_errs, _warns) = lower_module(&ast);
    assert!(!hir_errs.is_empty(), "expected a typecheck error, but the source lowered cleanly:\n{src}");
    format!("{hir_errs:?}")
}

fn assert_rejected(src: &str, expected_fragments: &[&str]) {
    let errs = hir_errors(src);
    for frag in expected_fragments {
        assert!(errs.contains(frag), "expected `{frag}` in the errors; got: {errs}\nsource:\n{src}");
    }
}

fn spirv_val_check(words: &[u32]) {
    use spirv_tools::val::{create as create_validator, Validator};
    use spirv_tools::TargetEnv;
    let validator = create_validator(Some(TargetEnv::Vulkan_1_1));
    validator.validate(words, None).expect("spirv-val Vulkan_1_1 must pass");
}

/// All instructions as word slices (header word included). rspirv's loader does not
/// understand the cooperative-matrix opcodes, so scan the binary directly.
fn insts(words: &[u32]) -> Vec<&[u32]> {
    let mut out = Vec::new();
    let mut cursor = 5;
    while cursor < words.len() {
        let wc = (words[cursor] >> 16) as usize;
        assert!(wc > 0 && cursor + wc <= words.len(), "malformed SPIR-V at word {cursor}");
        out.push(&words[cursor..cursor + wc]);
        cursor += wc;
    }
    out
}

fn opcode(inst: &[u32]) -> u32 {
    inst[0] & 0xFFFF
}

fn with_op(words: &[u32], op: Op) -> Vec<&[u32]> {
    insts(words).into_iter().filter(|i| opcode(i) == op as u32).collect()
}

const OP_TYPE_COOPERATIVE_MATRIX_KHR: u32 = 4456;
const OP_COOPERATIVE_MATRIX_MUL_ADD_KHR: u32 = 4459;

/// (type id, component type id) for every OpTypeCooperativeMatrixKHR.
fn coopmat_types(words: &[u32]) -> Vec<(u32, u32)> {
    insts(words)
        .into_iter()
        .filter(|i| opcode(i) == OP_TYPE_COOPERATIVE_MATRIX_KHR)
        .map(|i| (i[1], i[2]))
        .collect()
}

/// Assert `words` has exactly `count` instructions `op`, each with a cooperative-matrix result type.
fn assert_coopmat_op(words: &[u32], op: Op, count: usize) {
    let types: Vec<u32> = coopmat_types(words).into_iter().map(|(id, _)| id).collect();
    let found = with_op(words, op);
    assert_eq!(found.len(), count, "expected {count} {op:?}, found {}", found.len());
    for inst in found {
        assert!(
            types.contains(&inst[1]),
            "{op:?} result type %{} is not an OpTypeCooperativeMatrixKHR (types: {types:?})",
            inst[1]
        );
    }
}

fn has_capability(words: &[u32], cap: rspirv::spirv::Capability) -> bool {
    with_op(words, Op::Capability).iter().any(|i| i[1] == cap as u32)
}

/// A kernel with two matrices `x`, `y` of type `ty` loaded from `buf_ty` buffers, running `body`.
fn kernel(buf_ty: &str, ty: &str, body: &str) -> String {
    format!(
        r#"
@kernel
@workgroup(32,1,1)
@intent("element-wise cooperative-matrix builtin test")
fn k(s: f32, n: i32, x_buf: readonly_buffer[{buf_ty}], y_buf: readonly_buffer[{buf_ty}], o_buf: buffer[{buf_ty}]) -> void {{
    let x: {ty} = coopmat_load(x_buf, 0u32, 16u32);
    let y: {ty} = coopmat_load(y_buf, 0u32, 16u32);
{body}
    return;
}}
"#
    )
}

const F32_ACC: &str = "matrix[f32, 16, 16, accumulator]";
const I32_ACC: &str = "matrix[i32, 16, 16, accumulator]";
const U32_ACC: &str = "matrix[u32, 16, 16, accumulator]";

// ── Lowering: float element-wise ──────────────────────────────────────────────

#[test]
fn float_add_sub_mul_neg_scale_lower_to_float_ops_on_matrix_types() {
    let words = compile_ok(&kernel("f32", F32_ACC, &format!(r#"
    let r0: {F32_ACC} = coopmat_add(x, y);
    let r1: {F32_ACC} = coopmat_sub(x, y);
    let r2: {F32_ACC} = coopmat_mul(x, y);
    let r3: {F32_ACC} = coopmat_neg(x);
    let r4: {F32_ACC} = coopmat_scale(x, s);
    coopmat_store(r0, o_buf, 0u32, 16u32);
    coopmat_store(r1, o_buf, 256u32, 16u32);
    coopmat_store(r2, o_buf, 512u32, 16u32);
    coopmat_store(r3, o_buf, 768u32, 16u32);
    coopmat_store(r4, o_buf, 1024u32, 16u32);"#)));
    assert_coopmat_op(&words, Op::FAdd, 1);
    assert_coopmat_op(&words, Op::FSub, 1);
    assert_coopmat_op(&words, Op::FMul, 1);
    assert_coopmat_op(&words, Op::FNegate, 1);
    assert_coopmat_op(&words, Op::MatrixTimesScalar, 1);
    // One matrix type for all of it (the type cache dedups).
    assert_eq!(coopmat_types(&words).len(), 1);
    assert!(with_op(&words, Op::IAdd).is_empty(), "no integer add for a float matrix");
    assert!(has_capability(&words, rspirv::spirv::Capability::CooperativeMatrixKHR));
    assert!(has_capability(&words, rspirv::spirv::Capability::VulkanMemoryModel));
}

#[test]
fn f16_matrices_emit_float16_capability() {
    let ty = "matrix[f16, 16, 16, a]";
    let words = compile_ok(&kernel("f16", ty, &format!(r#"
    let r: {ty} = coopmat_add(x, y);
    coopmat_store(r, o_buf, 0u32, 16u32);"#)));
    assert_coopmat_op(&words, Op::FAdd, 1);
    assert!(has_capability(&words, rspirv::spirv::Capability::Float16));
}

// ── Lowering: integer element-wise ────────────────────────────────────────────

#[test]
fn integer_add_sub_mul_neg_scale_lower_to_integer_ops() {
    let words = compile_ok(&kernel("i32", I32_ACC, &format!(r#"
    let r0: {I32_ACC} = coopmat_add(x, y);
    let r1: {I32_ACC} = coopmat_sub(x, y);
    let r2: {I32_ACC} = coopmat_mul(x, y);
    let r3: {I32_ACC} = coopmat_neg(x);
    let r4: {I32_ACC} = coopmat_scale(x, n);
    coopmat_store(r0, o_buf, 0u32, 16u32);
    coopmat_store(r1, o_buf, 256u32, 16u32);
    coopmat_store(r2, o_buf, 512u32, 16u32);
    coopmat_store(r3, o_buf, 768u32, 16u32);
    coopmat_store(r4, o_buf, 1024u32, 16u32);"#)));
    assert_coopmat_op(&words, Op::IAdd, 1);
    assert_coopmat_op(&words, Op::ISub, 1);
    assert_coopmat_op(&words, Op::IMul, 1);
    assert_coopmat_op(&words, Op::SNegate, 1);
    assert_coopmat_op(&words, Op::MatrixTimesScalar, 1);
    assert!(with_op(&words, Op::FAdd).is_empty(), "no float add for an integer matrix");
}

#[test]
fn nested_elementwise_calls_are_operands() {
    // total + partial * scale, written as one expression.
    let words = compile_ok(&kernel("f32", F32_ACC, &format!(r#"
    let r: {F32_ACC} = coopmat_add(x, coopmat_mul((y), coopmat_neg(x)));
    coopmat_store(r, o_buf, 0u32, 16u32);"#)));
    assert_coopmat_op(&words, Op::FAdd, 1);
    assert_coopmat_op(&words, Op::FMul, 1);
    assert_coopmat_op(&words, Op::FNegate, 1);
}

#[test]
fn elementwise_assignment_in_a_loop_emits_a_loop_carried_phi() {
    let words = compile_ok(&kernel("f32", F32_ACC, &format!(r#"
    let mut total: {F32_ACC} = coopmat_zero();
    for g in range(0u32, 4u32) {{
        total = coopmat_add(total, coopmat_mul(x, y));
    }}
    coopmat_store(total, o_buf, 0u32, 16u32);"#)));
    assert_coopmat_op(&words, Op::FAdd, 1);
    assert_coopmat_op(&words, Op::Phi, 1);
}

// ── Lowering: conversions ─────────────────────────────────────────────────────

#[test]
fn convert_selects_the_instruction_from_source_and_target_component_types() {
    let words = compile_ok(r#"
@kernel
@workgroup(32,1,1)
@intent("coopmat_convert lowering")
fn k(x_buf: readonly_buffer[f32], h_buf: buffer[f16], f_buf: buffer[f32], i_buf: buffer[i32], u_buf: buffer[u32]) -> void {
    let x: matrix[f32, 16, 16, accumulator] = coopmat_load(x_buf, 0u32, 16u32);
    let xh: matrix[f16, 16, 16, accumulator] = coopmat_convert(x);
    let xhf: matrix[f32, 16, 16, accumulator] = coopmat_convert(xh);
    let xi: matrix[i32, 16, 16, accumulator] = coopmat_convert(x);
    let xu: matrix[u32, 16, 16, accumulator] = coopmat_convert(x);
    let xif: matrix[f32, 16, 16, accumulator] = coopmat_convert(xi);
    let xuf: matrix[f32, 16, 16, accumulator] = coopmat_convert(xu);
    let xiu: matrix[u32, 16, 16, accumulator] = coopmat_convert(xi);
    coopmat_store(xh, h_buf, 0u32, 16u32);
    coopmat_store(xhf, f_buf, 0u32, 16u32);
    coopmat_store(xif, f_buf, 256u32, 16u32);
    coopmat_store(xuf, f_buf, 512u32, 16u32);
    coopmat_store(xi, i_buf, 0u32, 16u32);
    coopmat_store(xiu, u_buf, 0u32, 16u32);
    return;
}
"#);
    assert_coopmat_op(&words, Op::FConvert, 2);
    assert_coopmat_op(&words, Op::ConvertFToS, 1);
    assert_coopmat_op(&words, Op::ConvertFToU, 1);
    assert_coopmat_op(&words, Op::ConvertSToF, 1);
    assert_coopmat_op(&words, Op::ConvertUToF, 1);
    assert_coopmat_op(&words, Op::Bitcast, 1);
    // f16, f32, i32, u32 accumulator types.
    assert_eq!(coopmat_types(&words).len(), 4);
}

#[test]
fn integer_width_conversions_use_sconvert_and_uconvert() {
    let words = compile_ok(r#"
@kernel
@workgroup(32,1,1)
@intent("coopmat_convert integer widening")
fn k(s_buf: readonly_buffer[i8], u_buf: readonly_buffer[u8], so_buf: buffer[i32], uo_buf: buffer[u32]) -> void {
    let s: matrix[i8, 16, 16, accumulator] = coopmat_load(s_buf, 0u32, 16u32);
    let u: matrix[u8, 16, 16, accumulator] = coopmat_load(u_buf, 0u32, 16u32);
    let sw: matrix[i32, 16, 16, accumulator] = coopmat_convert(s);
    let uw: matrix[u32, 16, 16, accumulator] = coopmat_convert(u);
    coopmat_store(sw, so_buf, 0u32, 16u32);
    coopmat_store(uw, uo_buf, 0u32, 16u32);
    return;
}
"#);
    assert_coopmat_op(&words, Op::SConvert, 1);
    assert_coopmat_op(&words, Op::UConvert, 1);
}

// ── Lowering: integer multiply-add ────────────────────────────────────────────

fn int_mul_add_kernel(s8: &str, s32: &str) -> String {
    format!(
        r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("integer cooperative-matrix multiply-add")
fn k(a_buf: readonly_buffer[{s8}], b_buf: readonly_buffer[{s8}], c_buf: buffer[{s32}]) -> void {{
    shared a_tile: shared[{s8}, 512];
    let t: u32 = local_invocation_id(0u32);
    for it in range(0u32, 16u32) {{
        let ei: u32 = it * 32u32 + t;
        a_tile[ei] = a_buf[ei];
    }}
    workgroup_barrier();
    let a: matrix[{s8}, 16, 32, a] = coopmat_load(a_tile, 0u32, 32u32);
    let b: matrix[{s8}, 32, 16, b] = coopmat_load(b_buf, 0u32, 16u32);
    let z: matrix[{s32}, 16, 16, accumulator] = coopmat_zero();
    let r: matrix[{s32}, 16, 16, accumulator] = coopmat_mul_add(a, b, z);
    coopmat_store(r, c_buf, 0u32, 16u32);
    return;
}}
"#
    )
}

/// The `Cooperative Matrix Operands` word of the single OpCooperativeMatrixMulAddKHR.
fn mul_add_operands_word(words: &[u32]) -> u32 {
    let found: Vec<&[u32]> = insts(words)
        .into_iter()
        .filter(|i| opcode(i) == OP_COOPERATIVE_MATRIX_MUL_ADD_KHR)
        .collect();
    assert_eq!(found.len(), 1, "expected exactly one OpCooperativeMatrixMulAddKHR");
    // [head, result type, result id, A, B, C, operands]
    assert_eq!(found[0].len(), 7, "MulAdd must carry its Cooperative Matrix Operands word");
    found[0][6]
}

#[test]
fn signed_int8_mul_add_sets_all_four_signed_component_operands() {
    let words = compile_ok(&int_mul_add_kernel("i8", "i32"));
    // MatrixASigned 0x1 | MatrixBSigned 0x2 | MatrixCSigned 0x4 | MatrixResultSigned 0x8.
    assert_eq!(mul_add_operands_word(&words), 0xF);
    assert!(has_capability(&words, rspirv::spirv::Capability::Int8));
    assert!(has_capability(&words, rspirv::spirv::Capability::StorageBuffer8BitAccess));
}

#[test]
fn unsigned_int8_mul_add_sets_no_signed_component_operands() {
    let words = compile_ok(&int_mul_add_kernel("u8", "u32"));
    assert_eq!(mul_add_operands_word(&words), 0x0);
    assert!(has_capability(&words, rspirv::spirv::Capability::Int8));
}

#[test]
fn float_mul_add_keeps_no_operands_set() {
    let words = compile_ok(r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("float multiply-add keeps NoneKHR")
fn k(a_buf: readonly_buffer[f16], b_buf: readonly_buffer[f16], c_buf: buffer[f32]) -> void {
    let a: matrix[f16, 16, 16, a] = coopmat_load(a_buf, 0u32, 16u32);
    let b: matrix[f16, 16, 16, b] = coopmat_load(b_buf, 0u32, 16u32);
    let z: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let r: matrix[f32, 16, 16, accumulator] = coopmat_mul_add(a, b, z);
    coopmat_store(r, c_buf, 0u32, 16u32);
    return;
}
"#);
    assert_eq!(mul_add_operands_word(&words), 0x0);
}

#[test]
fn int8_matrix_without_an_8bit_buffer_still_emits_int8_capability() {
    // The only 8-bit type in this module is the matrix component type itself.
    let words = compile_ok(r#"
@kernel
@workgroup(32,1,1)
@intent("i8 matrix from coopmat_zero only")
fn k(o_buf: buffer[i32]) -> void {
    let z: matrix[i8, 16, 16, accumulator] = coopmat_zero();
    let w: matrix[i32, 16, 16, accumulator] = coopmat_convert(z);
    coopmat_store(w, o_buf, 0u32, 16u32);
    return;
}
"#);
    assert!(has_capability(&words, rspirv::spirv::Capability::Int8));
    assert!(!has_capability(&words, rspirv::spirv::Capability::StorageBuffer8BitAccess));
}

// ── Typecheck: operand type identity ──────────────────────────────────────────

#[test]
fn binary_ops_reject_operands_of_different_matrix_types() {
    for op in ["coopmat_add", "coopmat_sub", "coopmat_mul"] {
        // Different use.
        assert_rejected(&format!(r#"
@kernel
@workgroup(32,1,1)
@intent("mismatch")
fn k(x_buf: readonly_buffer[f16], o_buf: buffer[f16]) -> void {{
    let x: matrix[f16, 16, 16, a] = coopmat_load(x_buf, 0u32, 16u32);
    let y: matrix[f16, 16, 16, b] = coopmat_load(x_buf, 0u32, 16u32);
    let r: matrix[f16, 16, 16, a] = {op}(x, y);
    coopmat_store(r, o_buf, 0u32, 16u32);
    return;
}}
"#), &["CoopMatOperandTypeMismatch", op, "matrix[f16, 16, 16, a]", "matrix[f16, 16, 16, b]"]);
        // Different component type.
        assert_rejected(&format!(r#"
@kernel
@workgroup(32,1,1)
@intent("mismatch")
fn k(x_buf: readonly_buffer[f16], y_buf: readonly_buffer[f32], o_buf: buffer[f32]) -> void {{
    let x: matrix[f16, 16, 16, accumulator] = coopmat_load(x_buf, 0u32, 16u32);
    let y: matrix[f32, 16, 16, accumulator] = coopmat_load(y_buf, 0u32, 16u32);
    let r: matrix[f32, 16, 16, accumulator] = {op}(x, y);
    coopmat_store(r, o_buf, 0u32, 16u32);
    return;
}}
"#), &["CoopMatOperandTypeMismatch", "matrix[f16, 16, 16, accumulator]", "matrix[f32, 16, 16, accumulator]"]);
        // Different dimensions.
        assert_rejected(&format!(r#"
@kernel
@workgroup(32,1,1)
@intent("mismatch")
fn k(x_buf: readonly_buffer[f32], o_buf: buffer[f32]) -> void {{
    let x: matrix[f32, 16, 16, accumulator] = coopmat_load(x_buf, 0u32, 16u32);
    let y: matrix[f32, 16, 8, accumulator] = coopmat_load(x_buf, 0u32, 16u32);
    let r: matrix[f32, 16, 16, accumulator] = {op}(x, y);
    coopmat_store(r, o_buf, 0u32, 16u32);
    return;
}}
"#), &["CoopMatOperandTypeMismatch", "matrix[f32, 16, 8, accumulator]"]);
    }
}

#[test]
fn result_must_match_the_declared_target_type() {
    // Element-wise result bound to a different declared type.
    assert_rejected(&kernel("f32", F32_ACC, r#"
    let r: matrix[f16, 16, 16, accumulator] = coopmat_add(x, y);"#),
        &["CoopMatResultTypeMismatch", "coopmat_add", "matrix[f16, 16, 16, accumulator]", "matrix[f32, 16, 16, accumulator]"]);
    assert_rejected(&kernel("f32", F32_ACC, r#"
    let r: matrix[f32, 16, 16, a] = coopmat_neg(x);"#),
        &["CoopMatResultTypeMismatch", "coopmat_neg"]);
    assert_rejected(&kernel("f32", F32_ACC, r#"
    let r: matrix[f32, 16, 8, accumulator] = coopmat_scale(x, s);"#),
        &["CoopMatResultTypeMismatch", "coopmat_scale"]);
    // Assignment target of a different type.
    assert_rejected(&kernel("f32", F32_ACC, r#"
    let mut t: matrix[f16, 16, 16, accumulator] = coopmat_zero();
    t = coopmat_sub(x, y);"#),
        &["CoopMatResultTypeMismatch", "coopmat_sub"]);
    // A binding copy must not change the matrix type either.
    assert_rejected(&kernel("f32", F32_ACC, r#"
    let r: matrix[f16, 16, 16, accumulator] = x;"#),
        &["CoopMatResultTypeMismatch", "binding copy"]);
}

#[test]
fn mul_add_result_must_match_the_declared_target_type() {
    assert_rejected(r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("mul_add result bound to the wrong type")
fn k(a_buf: readonly_buffer[f16], b_buf: readonly_buffer[f16], c_buf: buffer[f16]) -> void {
    let a: matrix[f16, 16, 16, a] = coopmat_load(a_buf, 0u32, 16u32);
    let b: matrix[f16, 16, 16, b] = coopmat_load(b_buf, 0u32, 16u32);
    let z: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let r: matrix[f16, 16, 16, accumulator] = coopmat_mul_add(a, b, z);
    coopmat_store(r, c_buf, 0u32, 16u32);
    return;
}
"#, &["CoopMatResultTypeMismatch", "coopmat_mul_add"]);
}

// ── Typecheck: arity, operand kinds, positions ────────────────────────────────

#[test]
fn arity_errors_name_the_builtin() {
    let cases: [(&str, &str); 6] = [
        ("coopmat_add(x)", "coopmat_add"),
        ("coopmat_sub(x, y, x)", "coopmat_sub"),
        ("coopmat_mul()", "coopmat_mul"),
        ("coopmat_neg(x, y)", "coopmat_neg"),
        ("coopmat_scale(x)", "coopmat_scale"),
        ("coopmat_convert(x, y)", "coopmat_convert"),
    ];
    for (call, name) in cases {
        // coopmat_convert needs a different target type to get as far as the arity check
        // being the only possible complaint; f16 works for every case here.
        let errs = hir_errors(&kernel("f32", F32_ACC, &format!(
            "    let r: matrix[f16, 16, 16, accumulator] = {call};")));
        assert!(errs.contains("CoopMatArity") && errs.contains(name),
            "`{call}` must report CoopMatArity for {name}; got: {errs}");
    }
}

#[test]
fn operands_must_be_matrices() {
    // A scalar literal.
    assert_rejected(&kernel("f32", F32_ACC, &format!(r#"
    let r: {F32_ACC} = coopmat_add(x, 1.0f32);"#)), &["CoopMatOperandNotMatrix", "coopmat_add"]);
    // A scalar binding.
    assert_rejected(&kernel("f32", F32_ACC, &format!(r#"
    let r: {F32_ACC} = coopmat_mul(s, x);"#)), &["TypeMismatch", "matrix"]);
    // An unknown name.
    assert_rejected(&kernel("f32", F32_ACC, &format!(r#"
    let r: {F32_ACC} = coopmat_neg(nope);"#)), &["UnknownBinding", "nope"]);
    // Builtins that need a declared target type cannot be nested: no type inference.
    for nested in ["coopmat_zero()", "coopmat_load(x_buf, 0u32, 16u32)", "coopmat_convert(y)"] {
        assert_rejected(&kernel("f32", F32_ACC, &format!(r#"
    let r: {F32_ACC} = coopmat_add(x, {nested});"#)), &["CoopMatrixBuiltinRequiresExpectedType"]);
    }
}

#[test]
fn neg_rejects_unsigned_components() {
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let r: {U32_ACC} = coopmat_neg(x);"#)), &["CoopMatNegUnsigned", "u32"]);
}

#[test]
fn scale_scalar_must_have_the_component_type() {
    // i32 scalar for an f32 matrix.
    let errs = hir_errors(&kernel("f32", F32_ACC, &format!(r#"
    let r: {F32_ACC} = coopmat_scale(x, n);"#)));
    assert!(errs.contains("TypeMismatch") || errs.contains("CoopMatScaleScalarTypeMismatch"), "got: {errs}");
    // f32 scalar for an i32 matrix.
    let errs = hir_errors(&kernel("i32", I32_ACC, &format!(r#"
    let r: {I32_ACC} = coopmat_scale(x, s);"#)));
    assert!(errs.contains("TypeMismatch") || errs.contains("CoopMatScaleScalarTypeMismatch"), "got: {errs}");
    // A matrix where the scalar belongs: a matrix is never a scalar, at any depth of the
    // scalar expression (see tests/coopmat_value_discipline.rs).
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let r: {U32_ACC} = coopmat_scale(x, y);"#)), &["CoopMatrixInScalarContext", "`y`"]);
}

#[test]
fn elementwise_builtins_are_not_statements_or_scalars() {
    assert_rejected(&kernel("f32", F32_ACC, "    coopmat_add(x, y);"), &["UnsupportedStmtInM1_4"]);
    assert_rejected(&kernel("f32", F32_ACC, "    let v: f32 = coopmat_add(x, y);"),
        &["CoopMatrixBuiltinRequiresExpectedType", "coopmat_add"]);
    assert_rejected(&kernel("f32", F32_ACC, "    let v: f32 = coopmat_convert(x);"),
        &["CoopMatrixBuiltinRequiresExpectedType", "coopmat_convert"]);
}

// ── Typecheck: coopmat_convert ────────────────────────────────────────────────

#[test]
fn convert_changes_the_component_type_only() {
    // Use changes.
    assert_rejected(&kernel("f32", F32_ACC, r#"
    let r: matrix[f16, 16, 16, a] = coopmat_convert(x);"#),
        &["CoopMatConvertShapeMismatch", "matrix[f32, 16, 16, accumulator]", "matrix[f16, 16, 16, a]"]);
    // Columns change.
    assert_rejected(&kernel("f32", F32_ACC, r#"
    let r: matrix[f16, 16, 8, accumulator] = coopmat_convert(x);"#),
        &["CoopMatConvertShapeMismatch"]);
    // Rows change.
    assert_rejected(&kernel("f32", F32_ACC, r#"
    let r: matrix[f16, 8, 16, accumulator] = coopmat_convert(x);"#),
        &["CoopMatConvertShapeMismatch"]);
}

#[test]
fn convert_rejects_same_type_and_width_plus_sign_changes() {
    assert_rejected(&kernel("f32", F32_ACC, &format!(r#"
    let r: {F32_ACC} = coopmat_convert(x);"#)), &["CoopMatConvertUnsupported", "same"]);
    assert_rejected(&kernel("u8", "matrix[u8, 16, 16, accumulator]", &format!(r#"
    let r: {I32_ACC} = coopmat_convert(x);"#)), &["CoopMatConvertUnsupported", "two steps"]);
    assert_rejected(&kernel("i8", "matrix[i8, 16, 16, accumulator]", &format!(r#"
    let r: {U32_ACC} = coopmat_convert(x);"#)), &["CoopMatConvertUnsupported", "two steps"]);
}

#[test]
fn new_builtin_names_are_reserved() {
    for name in ["coopmat_add", "coopmat_sub", "coopmat_mul", "coopmat_neg", "coopmat_scale", "coopmat_convert"] {
        assert!(axc_lexer::is_reserved_coopmat_builtin(name), "lexer must reserve {name}");
        assert!(axc_hir::coopmat::is_reserved_coopmat_builtin(name), "HIR must reserve {name}");
    }
    assert_eq!(
        axc_lexer::RESERVED_COOPMAT_BUILTIN_NAMES,
        axc_hir::coopmat::RESERVED_COOPMAT_BUILTIN_NAMES,
        "the lexer and HIR copies of the reserved-name list must stay in sync"
    );
}
