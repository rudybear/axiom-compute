//! `SPV_NV_cooperative_matrix2` language surface: parsing, typechecking, SPIR-V lowering
//! and spirv-val validation (no GPU needed).
//!
//! GPU execution of the same features is in `crates/axc-driver/tests/dispatch_coopmat2.rs`.

use axc_codegen::{emit_module, CodegenOptions};
use axc_hir::lower_module;
use axc_parser::parse;

// ── Helpers ───────────────────────────────────────────────────────────────────

fn compile_unvalidated(src: &str) -> Vec<u32> {
    let (ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty(), "lex errors: {lex_errs:?}");
    assert!(parse_errs.is_empty(), "parse errors: {parse_errs:?}");
    let (hir, hir_errs, _warns) = lower_module(&ast);
    assert!(hir_errs.is_empty(), "hir errors: {hir_errs:?}");
    emit_module(&hir, &CodegenOptions::default()).expect("codegen must succeed")
}

/// Compile and validate. A cooperative-matrix-2 module is SPIR-V 1.6, which the Vulkan 1.1
/// environment used elsewhere in this workspace rejects by version; it is validated against
/// Vulkan 1.3 instead. The SPIRV-Tools bundled with the `spirv-tools` crate knows
/// SPV_NV_cooperative_matrix2 and SPV_NV_tensor_addressing, so nothing is skipped.
fn compile_ok(src: &str) -> Vec<u32> {
    let words = compile_unvalidated(src);
    use spirv_tools::val::{create as create_validator, Validator};
    use spirv_tools::TargetEnv;
    let env = if words[1] >= 0x0001_0600 { TargetEnv::Vulkan_1_3 } else { TargetEnv::Vulkan_1_1 };
    let validator = create_validator(Some(env));
    validator.validate(&words, None).unwrap_or_else(|e| panic!("spirv-val must pass: {e}\n{src}"));
    words
}

fn parse_errors(src: &str) -> String {
    let (_ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty(), "lex errors: {lex_errs:?}");
    assert!(!parse_errs.is_empty(), "expected a parse error:\n{src}");
    format!("{parse_errs:?}")
}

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

fn with_opcode(words: &[u32], op: u32) -> Vec<&[u32]> {
    insts(words).into_iter().filter(|i| opcode(i) == op).collect()
}

/// Decode a SPIR-V literal string starting at `words[0]`.
fn literal_string(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take_while(|b| *b != 0).collect();
    String::from_utf8(bytes).expect("utf-8 literal")
}

fn extensions(words: &[u32]) -> Vec<String> {
    with_opcode(words, OP_EXTENSION).iter().map(|i| literal_string(&i[1..])).collect()
}

fn capabilities(words: &[u32]) -> Vec<u32> {
    with_opcode(words, OP_CAPABILITY).iter().map(|i| i[1]).collect()
}

/// Value of the `OpConstant` with result id `id` (32-bit).
fn const_u32(words: &[u32], id: u32) -> u32 {
    insts(words)
        .into_iter()
        .find(|i| opcode(i) == OP_CONSTANT && i[2] == id)
        .unwrap_or_else(|| panic!("no OpConstant %{id}"))[3]
}

const OP_EXTENSION: u32 = 10;
const OP_ENTRY_POINT: u32 = 15;
const OP_CAPABILITY: u32 = 17;
const OP_CONSTANT: u32 = 43;
const OP_VARIABLE: u32 = 59;
const OP_TYPE_COOPERATIVE_MATRIX_KHR: u32 = 4456;

const SCOPE_WORKGROUP: u32 = 2;
const SCOPE_SUBGROUP: u32 = 3;

/// (scope, rows, cols, use) of every OpTypeCooperativeMatrixKHR, in emission order.
fn coopmat_types(words: &[u32]) -> Vec<(u32, u32, u32, u32)> {
    with_opcode(words, OP_TYPE_COOPERATIVE_MATRIX_KHR)
        .iter()
        .map(|i| (const_u32(words, i[3]), const_u32(words, i[4]), const_u32(words, i[5]), const_u32(words, i[6])))
        .collect()
}

fn kernel(workgroup: &str, params: &str, body: &str) -> String {
    format!(
        "@kernel @workgroup({workgroup}) @cooperative_matrix\n\
         fn k({params}) -> void {{\n{body}\n    return;\n}}\n"
    )
}

const MATMUL_PARAMS: &str = "A: readonly_buffer[f16], B: readonly_buffer[f16], C: buffer[f32], N: u32";

// ── Workgroup scope ───────────────────────────────────────────────────────────

const WG_MATMUL_BODY: &str = "
    let mut acc: matrix[f32, 64, 64, accumulator, workgroup] = coopmat_zero();
    let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load(A, 0u32, N);
    let b_mat: matrix[f16, 32, 64, b, workgroup] = coopmat_load(B, 0u32, N);
    acc = coopmat_mul_add(a_mat, b_mat, acc);
    coopmat_store(acc, C, 0u32, N);";

#[test]
fn workgroup_scope_types_carry_scope_workgroup_and_their_dimensions() {
    let words = compile_ok(&kernel("256, 1, 1", MATMUL_PARAMS, WG_MATMUL_BODY));
    let mut types = coopmat_types(&words);
    types.sort_unstable();
    assert_eq!(
        types,
        vec![
            (SCOPE_WORKGROUP, 32, 64, 1), // B
            (SCOPE_WORKGROUP, 64, 32, 0), // A
            (SCOPE_WORKGROUP, 64, 64, 2), // accumulator
        ]
    );
}

#[test]
fn workgroup_scope_module_is_spirv_1_6_with_the_nv_extension() {
    let words = compile_ok(&kernel("256, 1, 1", MATMUL_PARAMS, WG_MATMUL_BODY));
    assert_eq!(words[1], 0x0001_0600, "a cooperative-matrix-2 module is SPIR-V 1.6");
    let exts = extensions(&words);
    assert!(exts.contains(&"SPV_NV_cooperative_matrix2".to_owned()), "extensions: {exts:?}");
    assert!(exts.contains(&"SPV_KHR_cooperative_matrix".to_owned()), "extensions: {exts:?}");
    // Workgroup scope alone needs no NV capability.
    assert!(capabilities(&words).iter().all(|c| !(5430..=5439).contains(c)));
}

/// SPIR-V 1.4+: every global variable the entry point references is in its interface.
#[test]
fn workgroup_scope_module_lists_every_global_in_the_entry_point_interface() {
    let src = kernel(
        "256, 1, 1",
        MATMUL_PARAMS,
        "
    shared stage: shared[f16, 2048];
    stage[local_invocation_id(0u32)] = A[local_invocation_id(0u32)];
    workgroup_barrier();
    let mut acc: matrix[f32, 64, 64, accumulator, workgroup] = coopmat_zero();
    let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load(stage, 0u32, 32u32);
    let b_mat: matrix[f16, 32, 64, b, workgroup] = coopmat_load(B, 0u32, N);
    acc = coopmat_mul_add(a_mat, b_mat, acc);
    coopmat_store(acc, C, 0u32, N);",
    );
    let words = compile_ok(&src);
    let entry = with_opcode(&words, OP_ENTRY_POINT);
    assert_eq!(entry.len(), 1);
    // OpEntryPoint: model, function id, name (literal string), interface ids.
    let name_words = entry[0][3..].iter().position(|w| w.to_le_bytes().contains(&0)).unwrap() + 1;
    let interface: std::collections::BTreeSet<u32> = entry[0][3 + name_words..].iter().copied().collect();
    // Module-level OpVariables are the ones outside any function: storage class != Function (7).
    let globals: std::collections::BTreeSet<u32> = with_opcode(&words, OP_VARIABLE)
        .iter()
        .filter(|i| i[3] != 7)
        .map(|i| i[2])
        .collect();
    assert!(globals.len() >= 5, "3 buffers, the push-constant block, the shared array, inputs: {globals:?}");
    assert_eq!(interface, globals, "the interface must be exactly the module's global variables");
}

/// A subgroup-scope kernel is not a cooperative-matrix-2 module: still SPIR-V 1.3, no NV
/// extension. The explicit `subgroup` tag is the same type as the four-argument form.
#[test]
fn subgroup_scope_module_is_unchanged() {
    let four = kernel(
        "32, 1, 1",
        MATMUL_PARAMS,
        "
    let mut acc: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let a_mat: matrix[f16, 16, 16, a] = coopmat_load(A, 0u32, N);
    let b_mat: matrix[f16, 16, 16, b] = coopmat_load(B, 0u32, N);
    acc = coopmat_mul_add(a_mat, b_mat, acc);
    coopmat_store(acc, C, 0u32, N);",
    );
    let five = four.replace(", accumulator]", ", accumulator, subgroup]").replace(", a]", ", a, subgroup]").replace(", b]", ", b, subgroup]");
    assert_ne!(four, five);
    let words = compile_ok(&four);
    assert_eq!(words[1], 0x0001_0300);
    assert!(!extensions(&words).contains(&"SPV_NV_cooperative_matrix2".to_owned()));
    assert!(coopmat_types(&words).iter().all(|t| t.0 == SCOPE_SUBGROUP));
    assert_eq!(words, compile_ok(&five), "`subgroup` is the default scope");
}

#[test]
fn scope_tag_must_be_subgroup_or_workgroup() {
    let src = kernel(
        "256, 1, 1",
        MATMUL_PARAMS,
        "    let acc: matrix[f32, 64, 64, accumulator, device] = coopmat_zero();",
    );
    let errs = parse_errors(&src);
    assert!(errs.contains("CoopMatrixScopeMustBeSubgroupOrWorkgroup"), "{errs}");
    assert!(errs.contains("device"), "{errs}");
}

#[test]
fn mul_add_rejects_operands_of_different_scope() {
    let src = kernel(
        "256, 1, 1",
        MATMUL_PARAMS,
        "
    let mut acc: matrix[f32, 16, 16, accumulator, workgroup] = coopmat_zero();
    let a_mat: matrix[f16, 16, 16, a] = coopmat_load(A, 0u32, N);
    let b_mat: matrix[f16, 16, 16, b, workgroup] = coopmat_load(B, 0u32, N);
    acc = coopmat_mul_add(a_mat, b_mat, acc);",
    );
    assert_rejected(&src, &["ScopeMismatch", "a: Subgroup", "b: Workgroup", "c: Workgroup"]);
}

#[test]
fn elementwise_and_convert_reject_a_scope_change() {
    let add = kernel(
        "256, 1, 1",
        MATMUL_PARAMS,
        "
    let x: matrix[f32, 16, 16, accumulator, workgroup] = coopmat_zero();
    let y: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let z: matrix[f32, 16, 16, accumulator, workgroup] = coopmat_add(x, y);",
    );
    assert_rejected(&add, &["CoopMatOperandTypeMismatch", "matrix[f32, 16, 16, accumulator, workgroup]"]);

    let convert = kernel(
        "256, 1, 1",
        MATMUL_PARAMS,
        "
    let x: matrix[f32, 16, 16, accumulator, workgroup] = coopmat_zero();
    let y: matrix[f16, 16, 16, accumulator] = coopmat_convert(x);",
    );
    assert_rejected(&convert, &["CoopMatConvertShapeMismatch"]);
}

/// The declared type of a `let` / assignment target includes the scope.
#[test]
fn binding_a_value_of_another_scope_is_rejected() {
    let src = kernel(
        "256, 1, 1",
        MATMUL_PARAMS,
        "
    let acc: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let a_mat: matrix[f16, 16, 16, a] = coopmat_load(A, 0u32, N);
    let b_mat: matrix[f16, 16, 16, b] = coopmat_load(B, 0u32, N);
    let out: matrix[f32, 16, 16, accumulator, workgroup] = coopmat_mul_add(a_mat, b_mat, acc);",
    );
    let errs = hir_errors(&src);
    assert!(errs.contains("workgroup") || errs.contains("Workgroup"), "{errs}");
}
