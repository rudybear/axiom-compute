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
    let env = if axc_codegen::coopmat2::spirv_val_needs_vulkan_1_3(&words) {
        TargetEnv::Vulkan_1_3
    } else {
        TargetEnv::Vulkan_1_1
    };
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

// ── Tensor-addressed loads ────────────────────────────────────────────────────

const OP_COOPERATIVE_MATRIX_LOAD_TENSOR_NV: u32 = 5367;
const OP_TYPE_TENSOR_LAYOUT_NV: u32 = 5370;
const OP_TYPE_TENSOR_VIEW_NV: u32 = 5371;
const OP_CREATE_TENSOR_LAYOUT_NV: u32 = 5372;
const OP_TENSOR_LAYOUT_SET_DIMENSION_NV: u32 = 5373;
const OP_TENSOR_LAYOUT_SLICE_NV: u32 = 5375;
const OP_CREATE_TENSOR_VIEW_NV: u32 = 5377;
const OP_TENSOR_LAYOUT_SET_BLOCK_SIZE_NV: u32 = 5384;
const OP_MEMORY_MODEL: u32 = 14;
const OP_FUNCTION: u32 = 54;
const OP_TYPE_FUNCTION: u32 = 33;
const OP_TYPE_POINTER: u32 = 32;

const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;
const CAP_COOPMAT_TENSOR_ADDRESSING_NV: u32 = 5433;
const CAP_COOPMAT_BLOCK_LOADS_NV: u32 = 5434;
const CAP_TENSOR_ADDRESSING_NV: u32 = 5439;

const TENSOR_PARAMS: &str =
    "A: readonly_buffer[f16], BT: readonly_buffer[f16], C: buffer[f32], M: u32, N: u32, K: u32";

const TENSOR_BODY: &str = "
    let mut acc: matrix[f32, 64, 64, accumulator, workgroup] = coopmat_zero();
    let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load_tensor(A, M, K, 0u32, 32u32);
    let b_mat: matrix[f16, 32, 64, b, workgroup] = coopmat_load_tensor_t(BT, N, K, 64u32, 32u32);
    acc = coopmat_mul_add(a_mat, b_mat, acc);
    coopmat_store(acc, C, 0u32, N);";

#[test]
fn tensor_loads_lower_to_layout_slice_and_load_tensor() {
    let words = compile_ok(&kernel("256, 1, 1", TENSOR_PARAMS, TENSOR_BODY));
    assert_eq!(words[1], 0x0001_0600);
    let caps = capabilities(&words);
    assert!(caps.contains(&CAP_TENSOR_ADDRESSING_NV) && caps.contains(&CAP_COOPMAT_TENSOR_ADDRESSING_NV), "{caps:?}");
    assert!(!caps.contains(&CAP_COOPMAT_BLOCK_LOADS_NV) && !caps.contains(&CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES), "{caps:?}");
    let exts = extensions(&words);
    assert!(exts.contains(&"SPV_NV_tensor_addressing".to_owned()), "{exts:?}");
    // No decode function: the addressing model stays Logical (0).
    assert_eq!(with_opcode(&words, OP_MEMORY_MODEL)[0][1], 0);

    // One layout type (dimension 2, clamp mode Undefined = 0) and one view type
    // (dimension 2, hasDimensions false, permutation 1, 0).
    let layout_types = with_opcode(&words, OP_TYPE_TENSOR_LAYOUT_NV);
    assert_eq!(layout_types.len(), 1);
    assert_eq!((const_u32(&words, layout_types[0][2]), const_u32(&words, layout_types[0][3])), (2, 0));
    let view_types = with_opcode(&words, OP_TYPE_TENSOR_VIEW_NV);
    assert_eq!(view_types.len(), 1);
    assert_eq!(view_types[0].len(), 6);
    assert_eq!(const_u32(&words, view_types[0][2]), 2);
    assert_eq!((const_u32(&words, view_types[0][4]), const_u32(&words, view_types[0][5])), (1, 0));

    assert_eq!(with_opcode(&words, OP_CREATE_TENSOR_LAYOUT_NV).len(), 2);
    assert_eq!(with_opcode(&words, OP_TENSOR_LAYOUT_SET_DIMENSION_NV).len(), 2);
    assert_eq!(with_opcode(&words, OP_TENSOR_LAYOUT_SET_BLOCK_SIZE_NV).len(), 0);
    assert_eq!(with_opcode(&words, OP_CREATE_TENSOR_VIEW_NV).len(), 1);

    // Slices: (off0, span0, off1, span1). The plain load spans (rows, cols) = (64, 32);
    // the transposed load spans (cols, rows) = (64, 32) of its 32x64 matrix.
    let slices = with_opcode(&words, OP_TENSOR_LAYOUT_SLICE_NV);
    assert_eq!(slices.len(), 2);
    let slice_consts = |i: usize| -> (u32, u32, u32, u32) {
        let s = slices[i];
        (const_u32(&words, s[4]), const_u32(&words, s[5]), const_u32(&words, s[6]), const_u32(&words, s[7]))
    };
    assert_eq!(slice_consts(0), (0, 64, 32, 32));
    assert_eq!(slice_consts(1), (64, 64, 32, 32));

    // Loads: result type, result, pointer, object, layout, memory operands, tensor operands [, view].
    let loads = with_opcode(&words, OP_COOPERATIVE_MATRIX_LOAD_TENSOR_NV);
    assert_eq!(loads.len(), 2);
    assert_eq!(loads[0].len(), 8, "plain load: no trailing operand");
    assert_eq!((loads[0][6], loads[0][7]), (0, 0), "memory operands None, tensor operands None");
    assert_eq!(loads[0][5], slices[0][2], "the load uses the sliced layout");
    assert_eq!(loads[1].len(), 9, "view load: one trailing id");
    assert_eq!((loads[1][6], loads[1][7]), (0, 1), "tensor operands = TensorView");
    assert_eq!(loads[1][8], with_opcode(&words, OP_CREATE_TENSOR_VIEW_NV)[0][2]);
}

#[test]
fn tensor_load_requires_a_buffer_of_the_matrix_component_type() {
    let body = "
    let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load_tensor(C, M, K, 0u32, 0u32);";
    assert_rejected(&kernel("256, 1, 1", TENSOR_PARAMS, body), &["CoopMatTensorLoadInvalid", "ElementTypeMismatch"]);
    let body = "
    let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load_tensor(M, M, K, 0u32, 0u32);";
    assert_rejected(&kernel("256, 1, 1", TENSOR_PARAMS, body), &["SourceNotBufferParam"]);
    let body = "
    shared s: shared[f16, 2048];
    let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load_tensor(s, M, K, 0u32, 0u32);";
    assert_rejected(&kernel("256, 1, 1", TENSOR_PARAMS, body), &["SourceNotBufferParam"]);
}

#[test]
fn tensor_load_arguments_are_u32_and_counted() {
    let body = "
    let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load_tensor(A, M, K, 0u32);";
    assert_rejected(&kernel("256, 1, 1", TENSOR_PARAMS, body), &["CoopMatArity", "coopmat_load_tensor", "expected: 5", "found: 4"]);
    let body = "
    let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load_tensor(A, M, K, 0i32, 0u32);";
    let errs = hir_errors(&kernel("256, 1, 1", TENSOR_PARAMS, body));
    assert!(errs.contains("i32") || errs.contains("I32"), "{errs}");
}

#[test]
fn tensor_loads_need_a_typed_let() {
    let body = "
    let x: u32 = coopmat_load_tensor(A, M, K, 0u32, 0u32);";
    let errs = hir_errors(&kernel("256, 1, 1", TENSOR_PARAMS, body));
    assert!(errs.contains("coopmat_load_tensor"), "{errs}");
    let body = "
    coopmat_load_tensor(A, M, K, 0u32, 0u32);";
    let errs = hir_errors(&kernel("256, 1, 1", TENSOR_PARAMS, body));
    assert!(errs.contains("coopmat_load_tensor"), "{errs}");
}

// ── Decode functions ──────────────────────────────────────────────────────────

const DECODE_PARAMS: &str =
    "Q: readonly_buffer[u32], B: readonly_buffer[f16], C: buffer[f32], M: u32, N: u32, K: u32, WPR: u32";

const NIB_FN: &str = "
    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 {
        let word: u32 = Q[b0 * WPR + b1];
        let code: u32 = band(lshr(word, i1 * 4u32), 15u32);
        return f32_to_f16(f32_from_u32(code) - 8.0f32);
    }";

fn decode_kernel(decode_fn: &str, rest: &str) -> String {
    kernel("256, 1, 1", DECODE_PARAMS, &format!("{decode_fn}\n{rest}"))
}

const DECODE_USE: &str = "
    let mut acc: matrix[f32, 64, 64, accumulator, workgroup] = coopmat_zero();
    let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load_decode(Q, nib, M, K, 1u32, 8u32, 0u32, 32u32);
    let b_mat: matrix[f16, 32, 64, b, workgroup] = coopmat_load(B, 0u32, N);
    acc = coopmat_mul_add(a_mat, b_mat, acc);
    coopmat_store(acc, C, 0u32, N);";

#[test]
fn decode_load_lowers_to_a_decode_function_and_block_load() {
    let words = compile_ok(&decode_kernel(NIB_FN, DECODE_USE));
    let caps = capabilities(&words);
    for cap in [
        CAP_TENSOR_ADDRESSING_NV,
        CAP_COOPMAT_TENSOR_ADDRESSING_NV,
        CAP_COOPMAT_BLOCK_LOADS_NV,
        CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES,
    ] {
        assert!(caps.contains(&cap), "capability {cap} missing: {caps:?}");
    }
    // PhysicalStorageBuffer64 (5348) addressing, Vulkan (3) memory model.
    assert_eq!(&with_opcode(&words, OP_MEMORY_MODEL)[0][1..], &[5348, 3]);

    // Two functions: main and the decode function.
    let functions = with_opcode(&words, OP_FUNCTION);
    assert_eq!(functions.len(), 2);
    let decode = functions[1];
    // Its type: return f16, then (PhysicalStorageBuffer pointer, uint[2], uint[2]).
    let fn_ty = insts(&words).into_iter().find(|i| opcode(i) == OP_TYPE_FUNCTION && i[1] == decode[4]).unwrap();
    assert_eq!(fn_ty.len(), 6, "return type + three parameters");
    assert_eq!(fn_ty[4], fn_ty[5], "both coordinate parameters have the same array type");
    let ptr_ty = insts(&words).into_iter().find(|i| opcode(i) == OP_TYPE_POINTER && i[1] == fn_ty[3]).unwrap();
    assert_eq!(ptr_ty[2], 5349, "first parameter: PhysicalStorageBuffer storage class");

    // The load: block size (1, 8), DecodeFunc operand = the function.
    let blocks = with_opcode(&words, OP_TENSOR_LAYOUT_SET_BLOCK_SIZE_NV);
    assert_eq!(blocks.len(), 1);
    assert_eq!((const_u32(&words, blocks[0][4]), const_u32(&words, blocks[0][5])), (1, 8));
    let loads = with_opcode(&words, OP_COOPERATIVE_MATRIX_LOAD_TENSOR_NV);
    assert_eq!(loads.len(), 1);
    assert_eq!(loads[0].len(), 9);
    assert_eq!((loads[0][6], loads[0][7]), (0, 2), "tensor operands = DecodeFunc");
    assert_eq!(loads[0][8], decode[2], "the DecodeFunc operand is the decode function's id");
}

#[test]
fn decode_function_signature_is_four_u32_and_a_component_type() {
    let three = NIB_FN.replace("b0: u32, b1: u32, i0: u32, i1: u32", "b0: u32, b1: u32, i1: u32").replace("b0 * WPR + b1", "b0 + b1");
    assert_rejected(&decode_kernel(&three, ""), &["DecodeFnInvalid", "WrongParamCount { found: 3 }"]);
    let float_param = NIB_FN.replace("i0: u32", "i0: f32");
    assert_rejected(&decode_kernel(&float_param, ""), &["ParamNotU32 { index: 2 }"]);
    let bad_ret = "
    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f64 {
        return 1.0f64;
    }";
    assert_rejected(&decode_kernel(bad_ret, ""), &["ReturnTypeUnsupported"]);
    let shadow = NIB_FN.replace("b0", "WPR");
    assert_rejected(&decode_kernel(&shadow, ""), &["ParamNameCollision"]);
}

#[test]
fn decode_function_body_is_lets_then_one_return() {
    let cases: [(&str, &str); 5] = [
        ("{ return; }", "MissingReturnValue"),
        ("{ let x: u32 = b0; }", "MissingReturnValue"),
        ("{ let mut x: u32 = b0; return f32_to_f16(1.0f32); }", "BodyStatementNotAllowed"),
        ("{ if b0 == 0u32 { let y: u32 = 1u32; } return f32_to_f16(1.0f32); }", "BodyStatementNotAllowed"),
        ("{ workgroup_barrier(); return f32_to_f16(1.0f32); }", "BodyStatementNotAllowed"),
    ];
    for (body, expected) in cases {
        let f = format!("\n    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 {body}");
        assert_rejected(&decode_kernel(&f, ""), &["DecodeFnInvalid", expected]);
    }
    let wrong_type = "
    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 { return 1.0f32; }";
    let errs = hir_errors(&decode_kernel(wrong_type, ""));
    assert!(errs.contains("f16") || errs.contains("F16"), "{errs}");
}

#[test]
fn decode_function_is_pure() {
    let f = |expr: &str| format!("\n    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 {{ return f32_to_f16(f32_from_u32({expr})); }}");
    assert_rejected(&decode_kernel(&f("gid(0u32)"), ""), &["ReadsInvocationIdentity"]);
    assert_rejected(&decode_kernel(&f("local_invocation_id(0u32)"), ""), &["ReadsInvocationIdentity"]);
    assert_rejected(&decode_kernel(&f("subgroup_invocation_id()"), ""), &["SubgroupBuiltin"]);
    // A buffer the kernel may write is not readable from a decode function.
    let reads_c = "
    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 { return f32_to_f16(C[b0]); }";
    assert_rejected(&decode_kernel(reads_c, ""), &["ReadsWritableBuffer"]);
    // A kernel `let` is not in scope.
    let reads_local = "
    let outer: u32 = 3u32;
    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 { return f32_to_f16(f32_from_u32(outer)); }";
    assert_rejected(&decode_kernel(reads_local, ""), &["UnknownBinding", "outer"]);
}

#[test]
fn decode_function_must_be_declared_at_kernel_scope_with_a_free_name() {
    let nested = format!("\n    if M == 0u32 {{ {NIB_FN} }}");
    assert_rejected(&decode_kernel(&nested, ""), &["NotAtKernelScope"]);
    assert_rejected(&decode_kernel(NIB_FN, NIB_FN), &["NameCollision"]);
    assert_rejected(&decode_kernel(&NIB_FN.replace("fn nib", "fn WPR"), ""), &["NameCollision"]);
    // A cooperative-matrix builtin name has its own typed error (it used to be reported as
    // a NameCollision; it is still rejected).
    assert_rejected(
        &decode_kernel(&NIB_FN.replace("fn nib", "fn coopmat_load"), ""),
        &["ReservedCoopMatBuiltinName", "coopmat_load"],
    );
}

#[test]
fn decode_load_checks_the_function_and_its_return_type() {
    let unknown = DECODE_USE.replace("(Q, nib,", "(Q, missing,");
    assert_rejected(&decode_kernel(NIB_FN, &unknown), &["CoopMatTensorLoadInvalid", "NotADecodeFn"]);
    // Used before its declaration.
    assert_rejected(&decode_kernel("", &format!("{DECODE_USE}\n{NIB_FN}")), &["NotADecodeFn"]);
    let f32_fn = "
    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f32 { return f32_from_u32(Q[b0]); }";
    assert_rejected(&decode_kernel(f32_fn, DECODE_USE), &["DecodeReturnTypeMismatch"]);
}

/// A decode function that reads a shared array needs every invocation's writes to be
/// visible at the load: a `workgroup_barrier()` between the writes and the load.
#[test]
fn decode_load_needs_a_barrier_after_writes_to_a_shared_array_it_reads() {
    let shared_fn = "
    shared scales: shared[f32, 256];
    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 {
        return f32_to_f16(scales[b0] * f32_from_u32(band(lshr(Q[b0 * WPR + b1], i1 * 4u32), 15u32)));
    }
    scales[local_invocation_id(0u32)] = 2.0f32;";
    let with_barrier = format!("{shared_fn}\n    workgroup_barrier();\n{DECODE_USE}");
    compile_ok(&kernel("256, 1, 1", DECODE_PARAMS, &with_barrier));
    let without = format!("{shared_fn}\n{DECODE_USE}");
    assert_rejected(&kernel("256, 1, 1", DECODE_PARAMS, &without), &["DecodeReadsSharedBeforeBarrier", "scales"]);
}

/// The reserved builtin names are the same in the lexer and the HIR.
#[test]
fn new_builtins_are_reserved_in_both_layers() {
    for name in ["coopmat_load_tensor", "coopmat_load_tensor_t", "coopmat_load_decode"] {
        assert!(axc_lexer::is_reserved_coopmat_builtin(name), "lexer must reserve {name}");
        assert!(axc_hir::coopmat::is_reserved_coopmat_builtin(name), "HIR must reserve {name}");
    }
    assert_eq!(axc_lexer::RESERVED_COOPMAT_BUILTIN_NAMES, axc_hir::coopmat::RESERVED_COOPMAT_BUILTIN_NAMES);
}

// ── Review findings (cooperative-matrix-2 review, 2026-12) ────────────────────
//
// The reviewer's reproducers are embedded verbatim (`REVIEW_T*`); each must now fail to
// compile with the typed error named next to it.

fn lowers_cleanly(src: &str) {
    let (ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty() && parse_errs.is_empty(), "{lex_errs:?} {parse_errs:?}");
    let (_hir, hir_errs, _warns) = lower_module(&ast);
    assert!(hir_errs.is_empty(), "expected no typecheck error; got {hir_errs:?}\nsource:\n{src}");
}

const REVIEW_T1: &str = r#"@kernel
@workgroup(256, 1, 1)
@cooperative_matrix
@intent("t")
@complexity(O(n))
fn k(q: readonly_buffer[u32], C: buffer[f32], n: u32) -> void {
    @decode fn d(a: u32, b: u32, c: u32, e: u32) -> f16 { return f32_to_f16(f32_from_u32(q[a])); }
    let acc: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    coopmat_store(acc, C, 0u32, 16u32);
    return;
}
"#;

const REVIEW_T2: &str = r#"@kernel
@workgroup(64, 1, 1)
@intent("t")
@complexity(O(n))
fn k(q: readonly_buffer[u32], C: buffer[f32], n: u32) -> void {
    @decode fn d(a: u32, b: u32, c: u32, e: u32) -> f16 { return f32_to_f16(f32_from_u32(q[a])); }
    C[gid(0u32)] = 1.0f32;
    return;
}
"#;

const REVIEW_T4: &str = r#"@kernel
@workgroup(256, 1, 1)
@cooperative_matrix
@intent("t")
@complexity(O(n))
fn k(q: readonly_buffer[u32], C: buffer[f32], n: u32) -> void {
    shared s: shared[f16, 256];
    @decode fn d(a: u32, b: u32, c: u32, e: u32) -> f16 { return s[c * 16u32 + e]; }
    let z: matrix[f16, 16, 16, a] = coopmat_zero();
    coopmat_store(z, s, 0u32, 16u32);
    let m: matrix[f16, 16, 16, a] = coopmat_load_decode(q, d, 16u32, 16u32, 16u32, 16u32, 0u32, 0u32);
    return;
}
"#;

const REVIEW_T5: &str = r#"@kernel
@workgroup(256, 1, 1)
@cooperative_matrix
@intent("t")
@complexity(O(n))
fn k(q: readonly_buffer[u32], C: buffer[f32], n: u32) -> void {
    shared s: shared[f32, 256];
    @decode fn d(a: u32, b: u32, c: u32, e: u32) -> f32 { let s: u32 = a; let n: u32 = b; let q: u32 = 1u32; return f32_from_u32(s + n + q); }
    let m: matrix[f32, 16, 16, accumulator] = coopmat_load_decode(q, d, 16u32, 16u32, 16u32, 16u32, 0u32, 0u32);
    return;
}
"#;

const REVIEW_T15: &str = r#"@kernel
@workgroup(256, 1, 1)
@cooperative_matrix
@intent("t")
@complexity(O(n))
fn k(q: readonly_buffer[u32], C: buffer[f32], n: u32) -> void {
    shared s: shared[f32, 256];
    @decode fn d(a: u32, b: u32, c: u32, e: u32) -> f32 { return s[band(a * 16u32 + b, 255u32)]; }
    for it in range(0u32, n) {
        let m: matrix[f32, 16, 16, accumulator] = coopmat_load_decode(q, d, 16u32, 16u32, 1u32, 1u32, 0u32, 0u32);
        coopmat_store(m, C, 0u32, 16u32);
        s[local_invocation_id(0u32)] = f32_from_u32(it);
    }
    return;
}
"#;

const REVIEW_T30: &str = r#"@kernel
@workgroup(256, 1, 1)
@cooperative_matrix
@intent("t")
@complexity(O(n))
fn k(q: readonly_buffer[f16], C: buffer[f16], n: u32) -> void {
    if local_invocation_id(0u32) < 7u32 {
        let m: matrix[f16, 32, 32, a, workgroup] = coopmat_load_tensor(q, 8u32, 8u32, 100u32, 100u32);
        coopmat_store(m, C, 0u32, 32u32);
    }
    return;
}
"#;

const REVIEW_T31: &str = r#"@kernel
@workgroup(256, 1, 1)
@cooperative_matrix
@intent("t")
@complexity(O(n))
fn k(q: readonly_buffer[u32], C: buffer[f32], n: u32) -> void {
    shared s: shared[f32, 256];
    @decode fn d(a: u32, b: u32, c: u32, e: u32) -> f32 { return s[band(a * 16u32 + b, 255u32)]; }
    let m: matrix[f32, 16, 16, accumulator] = coopmat_load_decode(q, d, 16u32, 16u32, 0u32, 0u32, 0u32, 0u32);
    s[local_invocation_id(0u32)] = 2.0f32;
    coopmat_store(m, C, 0u32, 16u32);
    return;
}
"#;

const REVIEW_T50: &str = r#"@kernel
@workgroup(64, 1, 1)
@intent("t")
@complexity(O(n))
fn k(C: buffer[u32], n: u32) -> void {
    let coopmat_load_tensor: u32 = 3u32;
    let coopmat_store_bits: u32 = coopmat_load_tensor + 1u32;
    C[gid(0u32)] = coopmat_store_bits;
    return;
}
"#;

#[test]
fn reviewer_reproducers_are_rejected_with_typed_errors() {
    assert_rejected(REVIEW_T1, &["DecodeFnInvalid", "name: \"d\"", "Unused"]);
    assert_rejected(REVIEW_T2, &["DecodeFnInvalid", "name: \"d\"", "Unused"]);
    assert_rejected(REVIEW_T4, &["CoopMatTensorLoadInvalid", "DecodeReadsSharedBeforeBarrier { shared: \"s\" }"]);
    assert_rejected(REVIEW_T5, &["LetNameCollision { name: \"s\" }", "LetNameCollision { name: \"n\" }", "LetNameCollision { name: \"q\" }"]);
    assert_rejected(REVIEW_T15, &["SharedWriteRacesDecodeLoad", "shared: \"s\"", "AfterDecodeLoad"]);
    assert_rejected(
        REVIEW_T30,
        &[
            "CoopMatWorkgroupOpInDivergentContext { name: \"coopmat_load_tensor\"",
            "CoopMatWorkgroupOpInDivergentContext { name: \"coopmat_store\"",
            "SliceOutsideLayout { axis: 0, offset: Some(100), extent: 32, dim: 8 }",
            "SliceOutsideLayout { axis: 1, offset: Some(100), extent: 32, dim: 8 }",
        ],
    );
    assert_rejected(
        REVIEW_T31,
        &["BlockSizeZero { axis: 0 }", "BlockSizeZero { axis: 1 }", "SharedWriteRacesDecodeLoad", "AfterDecodeLoad"],
    );
    assert_rejected(
        REVIEW_T50,
        &["ReservedCoopMatBuiltinName { name: \"coopmat_load_tensor\"", "ReservedCoopMatBuiltinName { name: \"coopmat_store_bits\""],
    );
}

// ── 1. An unused decode function; the capability set ──────────────────────────

const CAP_COOPERATIVE_MATRIX_KHR: u32 = 6022;

#[test]
fn an_unused_decode_function_is_a_typecheck_error() {
    // Declared, never named by a load: with and without other matrix operations.
    assert_rejected(&decode_kernel(NIB_FN, ""), &["DecodeFnInvalid", "Unused"]);
    assert_rejected(&decode_kernel(NIB_FN, WG_MATMUL_BODY.replace("(A, ", "(B, ").as_str()), &["Unused"]);
    // Two functions, one used: only the other is reported.
    let second = NIB_FN.replace("fn nib", "fn spare");
    let errs = hir_errors(&decode_kernel(&format!("{NIB_FN}\n{second}"), DECODE_USE));
    assert!(errs.contains("name: \"spare\"") && errs.contains("Unused"), "{errs}");
    assert!(!errs.contains("name: \"nib\""), "the used function must not be reported: {errs}");
    // A function whose only load is itself rejected is not ALSO reported as unused.
    let bad_load = DECODE_USE.replace("matrix[f16, 64, 32, a, workgroup] = coopmat_load_decode", "matrix[f32, 64, 32, a, workgroup] = coopmat_load_decode");
    let errs = hir_errors(&decode_kernel(NIB_FN, &bad_load));
    assert!(errs.contains("DecodeReturnTypeMismatch"), "{errs}");
    assert!(!errs.contains("Unused"), "{errs}");
}

/// The code generator's side of the same finding: even when handed a body whose decode
/// function no load names (the typechecker's errors ignored), it emits none of the
/// cooperative-matrix-2 module features.
#[test]
fn codegen_emits_nothing_for_a_decode_function_no_load_uses() {
    let (ast, lex_errs, parse_errs) = parse(REVIEW_T2);
    assert!(lex_errs.is_empty() && parse_errs.is_empty());
    let (hir, hir_errs, _warns) = lower_module(&ast);
    assert!(!hir_errs.is_empty(), "the typechecker rejects the kernel");
    let words = emit_module(&hir, &CodegenOptions::default()).expect("codegen of the recovered HIR");
    assert_eq!(words[1], 0x0001_0300, "not a SPIR-V 1.6 module");
    let caps = capabilities(&words);
    for cap in [CAP_COOPMAT_BLOCK_LOADS_NV, CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES, CAP_TENSOR_ADDRESSING_NV, CAP_COOPMAT_TENSOR_ADDRESSING_NV] {
        assert!(!caps.contains(&cap), "capability {cap} must not be declared: {caps:?}");
    }
    assert!(!extensions(&words).iter().any(|e| e.starts_with("SPV_NV_")), "{:?}", extensions(&words));
    assert_eq!(with_opcode(&words, OP_FUNCTION).len(), 1, "only main");
    // Logical (0) addressing, GLSL450 (1) memory model.
    assert_eq!(&with_opcode(&words, OP_MEMORY_MODEL)[0][1..], &[0, 1]);
}

/// The capability set is exactly what the instructions of the module need.
#[test]
fn capability_set_matches_the_instructions_used() {
    let nv_caps = [CAP_TENSOR_ADDRESSING_NV, CAP_COOPMAT_TENSOR_ADDRESSING_NV, CAP_COOPMAT_BLOCK_LOADS_NV, CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES];
    let declared = |words: &[u32]| -> Vec<u32> {
        let caps = capabilities(words);
        nv_caps.iter().copied().filter(|c| caps.contains(c)).collect()
    };
    // Workgroup scope only: no tensor instruction, no decode function.
    let wg = compile_ok(&kernel("256, 1, 1", MATMUL_PARAMS, WG_MATMUL_BODY));
    assert_eq!(declared(&wg), Vec::<u32>::new());
    assert!(with_opcode(&wg, OP_COOPERATIVE_MATRIX_LOAD_TENSOR_NV).is_empty());
    // Tensor loads: the two tensor capabilities, no block loads.
    let tensor = compile_ok(&kernel("256, 1, 1", TENSOR_PARAMS, TENSOR_BODY));
    assert_eq!(declared(&tensor), vec![CAP_TENSOR_ADDRESSING_NV, CAP_COOPMAT_TENSOR_ADDRESSING_NV]);
    // Decode load: all four, and always together with CooperativeMatrixKHR.
    let decode = compile_ok(&decode_kernel(NIB_FN, DECODE_USE));
    assert_eq!(declared(&decode), nv_caps.to_vec());
    for words in [&wg, &tensor, &decode] {
        assert!(capabilities(words).contains(&CAP_COOPERATIVE_MATRIX_KHR));
    }
}

// ── 3. Decode loads against shared-memory writes ──────────────────────────────

/// `scales` (f32) is read by `nib`. `{LOAD}` is a subgroup-scope decode load, so that it
/// may also be placed inside an `if` (a workgroup-scope one may not).
const RACE_PRELUDE: &str = "
    shared scales: shared[f32, 4096];
    shared other: shared[f32, 256];
    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 {
        return f32_to_f16(scales[band(b0, 255u32)] * f32_from_u32(band(lshr(Q[b0 * WPR + b1], i1 * 4u32), 15u32)));
    }
    let t: u32 = local_invocation_id(0u32);";
const LOAD: &str = "let a_mat: matrix[f16, 16, 16, a] = coopmat_load_decode(Q, nib, M, K, 1u32, 8u32, 0u32, 0u32);";
const WRITE: &str = "scales[t] = 2.0f32;";
const BARRIER: &str = "workgroup_barrier();";

fn race_kernel(body: &str) -> String {
    let body = body.replace("{LOAD}", LOAD).replace("{WRITE}", WRITE).replace("{BARRIER}", BARRIER);
    kernel("256, 1, 1", DECODE_PARAMS, &format!("{RACE_PRELUDE}\n{body}"))
}

#[test]
fn decode_load_and_shared_write_need_a_barrier_between_them_in_either_order() {
    // Accepted.
    for body in [
        "{WRITE} {BARRIER} {LOAD}",
        "{LOAD} {BARRIER} {WRITE}",
        "{WRITE} {BARRIER} {LOAD} {BARRIER} {WRITE} {BARRIER} scales[t + 256u32] = 1.0f32;",
        // A shared array the decode function does not read.
        "other[t] = 1.0f32; {LOAD} other[t] = 2.0f32;",
        "{LOAD}",
    ] {
        lowers_cleanly(&race_kernel(body));
    }
    // Write, then load.
    assert_rejected(&race_kernel("{WRITE} {LOAD}"), &["DecodeReadsSharedBeforeBarrier { shared: \"scales\" }"]);
    // Load, then write (the reverse order).
    assert_rejected(&race_kernel("{LOAD} {WRITE}"), &["SharedWriteRacesDecodeLoad { shared: \"scales\", race: AfterDecodeLoad"]);
    // A barrier before the pair does not help.
    assert_rejected(&race_kernel("{BARRIER} {LOAD} {WRITE}"), &["AfterDecodeLoad"]);
    assert_rejected(&race_kernel("{WRITE} {BARRIER} {LOAD} {WRITE}"), &["AfterDecodeLoad"]);
}

#[test]
fn coopmat_stores_into_a_shared_array_count_as_writes() {
    let store = "let z: matrix[f32, 16, 16, accumulator] = coopmat_zero(); coopmat_store(z, scales, 0u32, 16u32);";
    lowers_cleanly(&race_kernel(&format!("{store} {{BARRIER}} {{LOAD}}")));
    assert_rejected(&race_kernel(&format!("{store} {{LOAD}}")), &["DecodeReadsSharedBeforeBarrier { shared: \"scales\" }"]);
    assert_rejected(&race_kernel(&format!("{{LOAD}} {store}")), &["SharedWriteRacesDecodeLoad", "AfterDecodeLoad"]);
    // (`coopmat_store_col` takes a buffer only, so it cannot write a shared array.)

    // coopmat_store_bits: f16 components into a u32 shared array the function reads.
    let bits = |body: &str| {
        kernel(
            "256, 1, 1",
            DECODE_PARAMS,
            &format!(
                "
    shared packed: shared[u32, 256];
    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 {{
        return f32_to_f16(f32_from_u32(band(packed[band(b0, 255u32)], Q[b1])));
    }}
    let h: matrix[f16, 16, 16, a] = coopmat_zero();
    {body}"
            ),
        )
    };
    let store_bits = "coopmat_store_bits(h, packed, 0u32, 8u32);";
    lowers_cleanly(&bits(&format!("{store_bits} {BARRIER} {LOAD}")));
    assert_rejected(&bits(&format!("{store_bits} {LOAD}")), &["DecodeReadsSharedBeforeBarrier { shared: \"packed\" }"]);
    assert_rejected(&bits(&format!("{LOAD} {store_bits}")), &["SharedWriteRacesDecodeLoad { shared: \"packed\", race: AfterDecodeLoad"]);
}

#[test]
fn a_loop_body_end_flows_into_its_start() {
    // Each of these is clean on a single pass through the body; only the back edge
    // (iteration N's end into iteration N+1's start) makes it a conflict.
    assert_rejected(
        &race_kernel("for it in range(0u32, N) { {LOAD} {BARRIER} {WRITE} }"),
        &["DecodeReadsSharedBeforeBarrier { shared: \"scales\" }"],
    );
    assert_rejected(
        &race_kernel("for it in range(0u32, N) { {WRITE} {BARRIER} {LOAD} }"),
        &["SharedWriteRacesDecodeLoad", "AfterDecodeLoad"],
    );
    assert_rejected(
        &race_kernel("let mut i: u32 = 0u32; while i < N { {LOAD} {BARRIER} {WRITE} i = i + 1u32; }"),
        &["DecodeReadsSharedBeforeBarrier"],
    );
    // The conflict crosses an inner loop that does nothing to the array.
    assert_rejected(
        &race_kernel("for it in range(0u32, N) { {LOAD} {BARRIER} for j in range(0u32, 4u32) { other[t] = 1.0f32; } {WRITE} }"),
        &["DecodeReadsSharedBeforeBarrier"],
    );
    // Write in an inner loop, load after it, no barrier.
    assert_rejected(
        &race_kernel("for j in range(0u32, 4u32) { scales[j * 256u32 + t] = 1.0f32; } {LOAD}"),
        &["DecodeReadsSharedBeforeBarrier"],
    );
    // A loop's state survives it: load in the loop, write after it.
    assert_rejected(&race_kernel("for it in range(0u32, N) { {BARRIER} {LOAD} } {WRITE}"), &["AfterDecodeLoad"]);
    // `break` leaves the loop with the state it is reached in.
    assert_rejected(
        &race_kernel("for it in range(0u32, N) { {LOAD} if it == 3u32 { break; } {BARRIER} } {WRITE}"),
        &["AfterDecodeLoad"],
    );
    // Accepted: a barrier on every path between the two, the back edge included.
    for body in [
        "for it in range(0u32, N) { {WRITE} {BARRIER} {LOAD} {BARRIER} }",
        "for it in range(0u32, N) { {BARRIER} {WRITE} {BARRIER} {LOAD} }",
        "for it in range(0u32, N) { for j in range(0u32, 4u32) { scales[j * 256u32 + t] = 1.0f32; } {BARRIER} {LOAD} {BARRIER} }",
        "for it in range(0u32, N) { {LOAD} } {BARRIER} {WRITE}",
    ] {
        lowers_cleanly(&race_kernel(body));
    }
}

#[test]
fn branches_are_joined_conservatively() {
    // A write under a condition still conflicts with a later load, and vice versa.
    assert_rejected(&race_kernel("if N > 3u32 { {WRITE} } {LOAD}"), &["DecodeReadsSharedBeforeBarrier"]);
    assert_rejected(&race_kernel("if N > 3u32 { {LOAD} } {WRITE}"), &["AfterDecodeLoad"]);
    assert_rejected(&race_kernel("if N > 3u32 { other[t] = 0.0f32; } else { {WRITE} } {LOAD}"), &["DecodeReadsSharedBeforeBarrier"]);
    // A write in one arm and a load in the other.
    assert_rejected(
        &race_kernel("if N > 3u32 { {WRITE} } else { {LOAD} }"),
        &["SharedWriteRacesDecodeLoad { shared: \"scales\", race: InAnotherBranch"],
    );
    assert_rejected(
        &race_kernel("if N > 3u32 { {LOAD} } else if N > 1u32 { other[t] = 0.0f32; } else { {WRITE} }"),
        &["InAnotherBranch"],
    );
    // Accepted: both arms write, a barrier follows.
    lowers_cleanly(&race_kernel("if N > 3u32 { {WRITE} } else { scales[t] = 3.0f32; } {BARRIER} {LOAD}"));
}

/// The shipped example and a machine-generated kernel (representative of ~2,400
/// variants) must keep compiling: the first stages its scales in shared memory between
/// barriers inside a `for`, the second uses no shared memory at all.
#[test]
fn the_example_and_a_generated_kernel_are_accepted() {
    compile_ok(include_str!("../../../examples/q4km_matmul_cm2.axc"));
    let words = compile_ok(GENERATED_KERNEL);
    assert!(axc_codegen::coopmat2::spirv_val_needs_vulkan_1_3(&words));
    assert_eq!(with_opcode(&words, OP_COOPERATIVE_MATRIX_LOAD_TENSOR_NV).len(), 4);
}

const GENERATED_KERNEL: &str = r#"@kernel
@workgroup(256, 1, 1)
@cooperative_matrix
@intent("Q4_K_M by f16 matmul, weights decoded in the matrix load")
@complexity(O(n))
fn q4km_matmul(
    q: readonly_buffer[u32],
    qs: readonly_buffer[f32],
    x: readonly_buffer[f16],
    C: buffer[f32],
    M: u32,
    N: u32,
    K: u32,
    n_blocks_per_row: u32
) -> void {
    @decode fn dequant(row: u32, gsub: u32, in_row: u32, wk: u32) -> f16 {
        let ci: u32 = (row * 56u32 * 8u32 + gsub) * 2u32;
        let code: u32 = band(lshr(q[row * (14336u32 / 8u32) + gsub * 4u32 + wk / 8u32], band(wk, 7u32) * 4u32), 15u32);
        return f32_to_f16(qs[ci] * f32_from_u32(code) - qs[ci + 1u32]);
    }
    let mm: u32 = 4096u32;
    let nn: u32 = 512u32;
    let kk: u32 = 14336u32;
    let nbr: u32 = 56u32;
    let t: u32 = local_invocation_id(0u32);
    let row0: u32 = gid(1u32) * 128u32;
    let col0: u32 = (gid(0u32) / 256u32) * 128u32;
    let mut acc: matrix[f32, 128, 128, accumulator, workgroup] = coopmat_zero();
    let sb0: u32 = gid(2u32) * (nbr / 4u32);
    for block in range(sb0, sb0 + nbr / 4u32) {
        let k0: u32 = block * 256u32;
        let a0: matrix[f16, 128, 128, a, workgroup] = coopmat_load_decode(q, dequant, 4096u32, 14336u32, 1u32, 32u32, row0, k0);
        let b0: matrix[f16, 128, 128, b, workgroup] = coopmat_load_tensor(x, 14336u32, 512u32, k0, col0);
        acc = coopmat_mul_add(a0, b0, acc);
        let a1: matrix[f16, 128, 128, a, workgroup] = coopmat_load_decode(q, dequant, 4096u32, 14336u32, 1u32, 32u32, row0, k0 + 128u32);
        let b1: matrix[f16, 128, 128, b, workgroup] = coopmat_load_tensor(x, 14336u32, 512u32, k0 + 128u32, col0);
        acc = coopmat_mul_add(a1, b1, acc);
    }
    coopmat_store(acc, C, gid(2u32) * mm * nn + row0 * nn + col0, nn);
    return;
}
"#;

// ── 4. Operand diagnostics ────────────────────────────────────────────────────

#[test]
fn literal_block_sizes_and_slices_are_checked() {
    let decode = |layout: &str| {
        let use_ = format!("\n    let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load_decode(Q, nib, {layout});");
        decode_kernel(NIB_FN, &use_)
    };
    assert_rejected(&decode("M, K, 0u32, 8u32, 0u32, 0u32"), &["CoopMatTensorLoadInvalid", "BlockSizeZero { axis: 0 }"]);
    assert_rejected(&decode("M, K, 1u32, 0u32, 0u32, 0u32"), &["BlockSizeZero { axis: 1 }"]);
    // 64 rows from row 1 of a 64-row tensor; 32 columns from column 100 of 128.
    assert_rejected(&decode("64u32, K, 1u32, 8u32, 1u32, 0u32"), &["SliceOutsideLayout { axis: 0, offset: Some(1), extent: 64, dim: 64 }"]);
    assert_rejected(&decode("M, 128u32, 1u32, 8u32, 0u32, 100u32"), &["SliceOutsideLayout { axis: 1, offset: Some(100), extent: 32, dim: 128 }"]);
    // The matrix alone is larger than the stated dimension, whatever the offset is.
    assert_rejected(&decode("M, 16u32, 1u32, 8u32, 0u32, N"), &["SliceOutsideLayout { axis: 1, offset: None, extent: 32, dim: 16 }"]);
    // In bounds, and anything that is not a literal, is accepted.
    lowers_cleanly(&decode("64u32, 128u32, 1u32, 8u32, 0u32, 96u32"));
    lowers_cleanly(&decode("64u32, 128u32, 1u32, 8u32, M, gid(0u32) / 256u32 * 32u32"));
    lowers_cleanly(&decode("M, K, WPR, N, 4000000000u32, 4000000000u32"));

    let tensor = |call: &str| {
        kernel("256, 1, 1", TENSOR_PARAMS, &format!("\n    let m: matrix[f16, 64, 32, a, workgroup] = {call};"))
    };
    assert_rejected(&tensor("coopmat_load_tensor(A, 64u32, 32u32, 1u32, 0u32)"), &["SliceOutsideLayout { axis: 0, offset: Some(1), extent: 64, dim: 64 }"]);
    lowers_cleanly(&tensor("coopmat_load_tensor(A, 64u32, 32u32, 0u32, 0u32)"));
    // The transposed load reads COLUMNS along dimension 0 and ROWS along dimension 1.
    lowers_cleanly(&tensor("coopmat_load_tensor_t(A, 32u32, 64u32, 0u32, 0u32)"));
    assert_rejected(&tensor("coopmat_load_tensor_t(A, 64u32, 32u32, 0u32, 0u32)"), &["SliceOutsideLayout { axis: 1, offset: Some(0), extent: 64, dim: 32 }"]);
    // offset + extent does not wrap.
    assert_rejected(&tensor("coopmat_load_tensor(A, 4294967295u32, 32u32, 4294967290u32, 0u32)"), &["SliceOutsideLayout { axis: 0"]);
}

#[test]
fn workgroup_scope_operations_are_rejected_inside_a_conditional() {
    let wrap = |inner: &str| {
        kernel(
            "256, 1, 1",
            "A: readonly_buffer[f16], B: readonly_buffer[f16], C: buffer[f16], Q: readonly_buffer[u32], N: u32",
            &format!(
                "
    @decode fn one(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 {{ return f32_to_f16(f32_from_u32(Q[b0])); }}
    let keep: matrix[f16, 32, 32, a, workgroup] = coopmat_load_decode(Q, one, N, N, 1u32, 1u32, 0u32, 0u32);
    let outer: matrix[f16, 32, 32, accumulator, workgroup] = coopmat_zero();
    if N > 3u32 {{
        {inner}
    }}"
            ),
        )
    };
    let cases: [(&str, &str); 9] = [
        ("let z: matrix[f16, 32, 32, accumulator, workgroup] = coopmat_zero();", "coopmat_zero"),
        ("let l: matrix[f16, 32, 32, a, workgroup] = coopmat_load(A, 0u32, N);", "coopmat_load"),
        ("let l: matrix[f16, 32, 32, a, workgroup] = coopmat_load_tensor(A, N, N, 0u32, 0u32);", "coopmat_load_tensor"),
        ("let l: matrix[f16, 32, 32, a, workgroup] = coopmat_load_tensor_t(A, N, N, 0u32, 0u32);", "coopmat_load_tensor_t"),
        ("let l: matrix[f16, 32, 32, a, workgroup] = coopmat_load_decode(Q, one, N, N, 1u32, 1u32, 0u32, 0u32);", "coopmat_load_decode"),
        ("let s: matrix[f16, 32, 32, accumulator, workgroup] = coopmat_add(outer, outer);", "coopmat_add"),
        ("let s: matrix[f16, 32, 32, accumulator, workgroup] = coopmat_neg(outer);", "coopmat_neg"),
        ("coopmat_store(outer, C, 0u32, N);", "coopmat_store"),
        (
            "let b: matrix[f16, 32, 32, b, workgroup] = coopmat_load(B, 0u32, N);",
            "coopmat_load",
        ),
    ];
    for (inner, name) in cases {
        let expected = format!("CoopMatWorkgroupOpInDivergentContext {{ name: \"{name}\"");
        assert_rejected(&wrap(inner), &[&expected]);
    }
    // In the `else` arm too, and in a nested conditional inside a loop.
    let in_else = wrap("let u: u32 = 1u32; } else { coopmat_store(outer, C, 0u32, N);");
    assert_rejected(&in_else, &["CoopMatWorkgroupOpInDivergentContext"]);
    let in_loop_if = wrap("let u: u32 = 1u32; } for i in range(0u32, N) { if i > 1u32 { coopmat_store(outer, C, 0u32, N); }");
    assert_rejected(&in_loop_if, &["CoopMatWorkgroupOpInDivergentContext"]);
    // The multiply: all three operands are workgroup-scope.
    let mul = kernel("256, 1, 1", MATMUL_PARAMS, &WG_MATMUL_BODY.replace(
        "acc = coopmat_mul_add(a_mat, b_mat, acc);",
        "if N > 3u32 { let r: matrix[f32, 64, 64, accumulator, workgroup] = coopmat_mul_add(a_mat, b_mat, acc); }",
    ));
    assert_rejected(&mul, &["CoopMatWorkgroupOpInDivergentContext { name: \"coopmat_mul_add\""]);

    // Accepted: the same operations in a `for` body (uniform loops carry the
    // accumulators of every shipped kernel), and SUBGROUP-scope operations in an `if`.
    lowers_cleanly(&wrap("let u: u32 = 1u32; } for i in range(0u32, N) { coopmat_store(outer, C, i * 32u32, N);"));
    let subgroup_in_if = kernel(
        "64, 1, 1",
        "A: readonly_buffer[f16], C: buffer[f16], N: u32",
        "
    if N > 3u32 {
        let l: matrix[f16, 16, 16, a] = coopmat_load(A, 0u32, N);
        coopmat_store(l, C, 0u32, N);
    }",
    );
    lowers_cleanly(&subgroup_in_if);
}

// ── 5. Reserved names ─────────────────────────────────────────────────────────

#[test]
fn every_coopmat_builtin_name_is_reserved_for_every_kind_of_declaration() {
    assert_eq!(axc_hir::coopmat::RESERVED_COOPMAT_BUILTIN_NAMES.len(), 16);
    let plain = |params: &str, body: &str| {
        format!("@kernel @workgroup(64, 1, 1)\nfn k({params}) -> void {{\n{body}\n    return;\n}}\n")
    };
    for name in axc_hir::coopmat::RESERVED_COOPMAT_BUILTIN_NAMES {
        let expected = format!("ReservedCoopMatBuiltinName {{ name: \"{name}\"");
        let cases: [String; 8] = [
            // let, at kernel scope and in a nested block; `for` induction variable.
            plain("C: buffer[u32], n: u32", &format!("    let {name}: u32 = 3u32;")),
            plain("C: buffer[u32], n: u32", &format!("    if n > 1u32 {{ let mut {name}: u32 = 3u32; }}")),
            plain("C: buffer[u32], n: u32", &format!("    for {name} in range(0u32, n) {{ C[0u32] = 1u32; }}")),
            // kernel parameters: scalar and buffer.
            plain(&format!("C: buffer[u32], {name}: u32"), "    C[0u32] = 1u32;"),
            plain(&format!("{name}: buffer[u32], n: u32"), "    let x: u32 = n;"),
            // shared array, local array.
            plain("C: buffer[u32], n: u32", &format!("    shared {name}: shared[u32, 64];")),
            plain("C: buffer[u32], n: u32", &format!("    array {name}: array[u32, 4];")),
            // decode-function parameter.
            decode_kernel(&NIB_FN.replace("i0: u32", &format!("{name}: u32")), DECODE_USE),
        ];
        for src in &cases {
            assert_rejected(src, &[&expected]);
        }
        // decode-function name.
        assert_rejected(&decode_kernel(&NIB_FN.replace("fn nib", &format!("fn {name}")), ""), &[&expected]);
    }
}

// ── 6. Names inside a decode function ─────────────────────────────────────────

#[test]
fn a_decode_function_let_may_not_shadow_a_kernel_parameter_or_shared_array() {
    let with_let = |let_name: &str| {
        format!(
            "
    shared stage: shared[f32, 64];
    @decode fn nib(b0: u32, b1: u32, i0: u32, i1: u32) -> f16 {{
        let {let_name}: u32 = b0 + b1;
        return f32_to_f16(f32_from_u32({let_name}));
    }}"
        )
    };
    // A scalar parameter, a readonly buffer, a writable buffer, a shared array.
    for name in ["WPR", "Q", "C", "stage"] {
        let expected = format!("LetNameCollision {{ name: \"{name}\" }}");
        assert_rejected(&decode_kernel(&with_let(name), DECODE_USE), &["DecodeFnInvalid", &expected]);
    }
    // A parameter of the same name is rejected the same way it always was.
    assert_rejected(&decode_kernel(&NIB_FN.replace("b0", "stage").replace("@decode", "shared stage: shared[f32, 64];\n    @decode"), DECODE_USE), &["ParamNameCollision { name: \"stage\" }"]);
    // Any other name is fine.
    compile_ok(&decode_kernel(&with_let("mine"), DECODE_USE));
}
