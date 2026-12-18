//! `coopmat_load_bits` / `coopmat_store_bits` (cooperative-matrix load / store that
//! reinterprets `u32` storage as packed components) and `f16_bits_from_f32`:
//! typecheck diagnostics, SPIR-V lowering and spirv-val validation (no GPU needed).
//!
//! The unit rule under test: the offset and the stride count u32 WORDS of the storage
//! and reach SPIR-V unchanged (SPV_KHR_cooperative_matrix: "Stride is in elements of the
//! pointee type (which can be different than the matrix component type)"). The spec
//! sentences are quoted on `axc_hir::coopmat::coopmat_bits_components_per_word`.
//!
//! GPU execution is in `crates/axc-driver/tests/dispatch_coopmat_bits.rs`.

use axc_codegen::{emit_module, CodegenOptions};
use axc_hir::lower_module;
use axc_parser::parse;
use rspirv::spirv::{Capability, Op, StorageClass};

// ── Helpers ───────────────────────────────────────────────────────────────────

fn compile_ok(src: &str) -> Vec<u32> {
    let (ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty(), "lex errors: {lex_errs:?}");
    assert!(parse_errs.is_empty(), "parse errors: {parse_errs:?}");
    let (hir, hir_errs, _warns) = lower_module(&ast);
    assert!(hir_errs.is_empty(), "hir errors: {hir_errs:?}\nsource:\n{src}");
    let words = emit_module(&hir, &CodegenOptions::default()).expect("codegen must succeed");
    spirv_val_check(&words);
    words
}

fn spirv_val_check(words: &[u32]) {
    use spirv_tools::val::{create as create_validator, Validator};
    use spirv_tools::TargetEnv;
    let validator = create_validator(Some(TargetEnv::Vulkan_1_1));
    validator.validate(words, None).expect("spirv-val Vulkan_1_1 must pass");
}

/// Debug text of the typecheck errors of a source that must parse but not lower.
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

/// All instructions as word slices. rspirv's loader does not understand the
/// cooperative-matrix opcodes, so scan the binary directly.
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

fn with_opcode(words: &[u32], opcode: u32) -> Vec<&[u32]> {
    insts(words).into_iter().filter(|i| i[0] & 0xFFFF == opcode).collect()
}

fn with_op(words: &[u32], op: Op) -> Vec<&[u32]> {
    with_opcode(words, op as u32)
}

fn has_capability(words: &[u32], cap: Capability) -> bool {
    with_op(words, Op::Capability).iter().any(|i| i[1] == cap as u32)
}

const OP_TYPE_COOPERATIVE_MATRIX_KHR: u32 = 4456;
const OP_COOPERATIVE_MATRIX_LOAD_KHR: u32 = 4457;
const OP_COOPERATIVE_MATRIX_STORE_KHR: u32 = 4458;

/// A scalar type as (is_float, width, signedness).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Scalar {
    float: bool,
    width: u32,
    signed: bool,
}

const U32: Scalar = Scalar { float: false, width: 32, signed: false };
const F16: Scalar = Scalar { float: true, width: 16, signed: false };
const I8: Scalar = Scalar { float: false, width: 8, signed: true };
const U8: Scalar = Scalar { float: false, width: 8, signed: false };

fn scalar_of(words: &[u32], type_id: u32) -> Scalar {
    for i in insts(words) {
        if i[0] & 0xFFFF == Op::TypeInt as u32 && i[1] == type_id {
            return Scalar { float: false, width: i[2], signed: i[3] == 1 };
        }
        if i[0] & 0xFFFF == Op::TypeFloat as u32 && i[1] == type_id {
            return Scalar { float: true, width: i[2], signed: false };
        }
    }
    panic!("%{type_id} is not a scalar type");
}

fn u32_constant(words: &[u32], id: u32) -> u32 {
    with_op(words, Op::Constant)
        .into_iter()
        .find(|i| i[2] == id)
        .map(|i| i[3])
        .unwrap_or_else(|| panic!("%{id} is not an OpConstant"))
}

/// What one cooperative-matrix load or store addresses.
#[derive(Debug, PartialEq, Eq)]
struct Access {
    /// Pointee type of the Pointer operand (the storage element type).
    pointee: Scalar,
    storage_class: u32,
    /// Component type of the matrix loaded or stored.
    component: Scalar,
    /// The LAST index of the access chain that produced the pointer (a constant).
    offset: u32,
    /// MemoryLayout operand (0 = RowMajorKHR).
    layout: u32,
    /// Stride operand (a constant).
    stride: u32,
}

fn describe(words: &[u32], pointer: u32, matrix_ty: u32, layout: u32, stride: u32) -> Access {
    let chain = with_op(words, Op::AccessChain)
        .into_iter()
        .find(|i| i[2] == pointer)
        .expect("the Pointer operand must come from an OpAccessChain");
    let ptr_ty = with_op(words, Op::TypePointer)
        .into_iter()
        .find(|i| i[1] == chain[1])
        .expect("pointer type");
    let component_ty = with_opcode(words, OP_TYPE_COOPERATIVE_MATRIX_KHR)
        .into_iter()
        .find(|i| i[1] == matrix_ty)
        .expect("matrix type")[2];
    Access {
        pointee: scalar_of(words, ptr_ty[3]),
        storage_class: ptr_ty[2],
        component: scalar_of(words, component_ty),
        offset: u32_constant(words, *chain.last().unwrap()),
        layout: u32_constant(words, layout),
        stride: u32_constant(words, stride),
    }
}

/// Every OpCooperativeMatrixLoadKHR, in module order.
fn loads(words: &[u32]) -> Vec<Access> {
    with_opcode(words, OP_COOPERATIVE_MATRIX_LOAD_KHR)
        .into_iter()
        .map(|i| {
            assert_eq!(i.len(), 6, "load: result type, result, pointer, layout, stride and no memory operand");
            describe(words, i[3], i[1], i[4], i[5])
        })
        .collect()
}

/// Every OpCooperativeMatrixStoreKHR, in module order.
fn stores(words: &[u32]) -> Vec<Access> {
    // Every object stored in these tests is the result of a cooperative-matrix load.
    let value_type = |id: u32| -> u32 {
        with_opcode(words, OP_COOPERATIVE_MATRIX_LOAD_KHR)
            .into_iter()
            .find(|i| i[2] == id)
            .expect("stored object")[1]
    };
    with_opcode(words, OP_COOPERATIVE_MATRIX_STORE_KHR)
        .into_iter()
        .map(|i| {
            assert_eq!(i.len(), 5, "store: pointer, object, layout, stride and no memory operand");
            describe(words, i[1], value_type(i[2]), i[3], i[4])
        })
        .collect()
}

const WORKGROUP: u32 = StorageClass::Workgroup as u32;
const STORAGE_BUFFER: u32 = StorageClass::StorageBuffer as u32;

// ── Lowering ──────────────────────────────────────────────────────────────────

/// The motivating shape: two 16x16 f16 tiles staged as packed words in `shared[u32, N]`.
const SHARED_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("f16 matmul whose operands are loaded from u32-typed shared memory")
fn k(a_buf: readonly_buffer[u32], b_buf: readonly_buffer[u32], c_buf: buffer[f32]) -> void {
    shared a_tile: shared[u32, 128];
    shared b_tile: shared[u32, 256];
    let t: u32 = local_invocation_id(0u32);
    for it in range(0u32, 4u32) {
        let w: u32 = it * 32u32 + t;
        a_tile[w] = a_buf[w];
        b_tile[128u32 + w] = b_buf[w];
    }
    workgroup_barrier();
    let a: matrix[f16, 16, 16, a] = coopmat_load_bits(a_tile, 0u32, 8u32);
    let b: matrix[f16, 16, 16, b] = coopmat_load_bits(b_tile, 128u32, 8u32);
    let zero: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let c: matrix[f32, 16, 16, accumulator] = coopmat_mul_add(a, b, zero);
    coopmat_store(c, c_buf, 0u32, 16u32);
    return;
}
"#;

#[test]
fn load_bits_from_shared_u32_points_at_u32_and_passes_offset_and_stride_unchanged() {
    let words = compile_ok(SHARED_SRC);
    assert_eq!(
        loads(&words),
        vec![
            Access { pointee: U32, storage_class: WORKGROUP, component: F16, offset: 0, layout: 0, stride: 8 },
            Access { pointee: U32, storage_class: WORKGROUP, component: F16, offset: 128, layout: 0, stride: 8 },
        ],
        "the pointer keeps the storage's u32 pointee type, and the offset (access-chain index) \
         and the stride are the source literals: both count u32 words, with no hidden scaling"
    );
    assert!(has_capability(&words, Capability::Float16));
    // No f16 lives in memory, so no 16-bit storage capability is needed for the operands.
    assert!(!has_capability(&words, Capability::StorageBuffer16BitAccess));
}

#[test]
fn load_bits_from_buffers_and_store_bits_to_buffer_and_shared() {
    let words = compile_ok(r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("punned loads from both buffer kinds; punned stores to a buffer and a shared array")
fn k(ro: readonly_buffer[u32], rw: buffer[u32], out: buffer[u32]) -> void {
    shared tile: shared[u32, 256];
    let x: matrix[f16, 16, 16, a] = coopmat_load_bits(ro, 16u32, 8u32);
    let y: matrix[f16, 16, 16, a] = coopmat_load_bits(rw, 4u32, 12u32);
    coopmat_store_bits(x, tile, 128u32, 8u32);
    workgroup_barrier();
    coopmat_store_bits(y, out, 0u32, 8u32);
    return;
}
"#);
    assert_eq!(
        loads(&words),
        vec![
            Access { pointee: U32, storage_class: STORAGE_BUFFER, component: F16, offset: 16, layout: 0, stride: 8 },
            Access { pointee: U32, storage_class: STORAGE_BUFFER, component: F16, offset: 4, layout: 0, stride: 12 },
        ]
    );
    assert_eq!(
        stores(&words),
        vec![
            Access { pointee: U32, storage_class: WORKGROUP, component: F16, offset: 128, layout: 0, stride: 8 },
            Access { pointee: U32, storage_class: STORAGE_BUFFER, component: F16, offset: 0, layout: 0, stride: 8 },
        ]
    );
}

#[test]
fn load_bits_of_8_bit_components_packs_four_per_word() {
    let words = compile_ok(r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("i8 and u8 matrices loaded from u32 words, four components per word")
fn k(s_buf: readonly_buffer[u32], u_buf: readonly_buffer[u32], so: buffer[i32], uo: buffer[u32]) -> void {
    let sa: matrix[i8, 16, 32, a] = coopmat_load_bits(s_buf, 0u32, 8u32);
    let sb: matrix[i8, 32, 16, b] = coopmat_load_bits(s_buf, 128u32, 4u32);
    let ua: matrix[u8, 16, 32, a] = coopmat_load_bits(u_buf, 0u32, 8u32);
    let ub: matrix[u8, 32, 16, b] = coopmat_load_bits(u_buf, 128u32, 4u32);
    let sz: matrix[i32, 16, 16, accumulator] = coopmat_zero();
    let uz: matrix[u32, 16, 16, accumulator] = coopmat_zero();
    let sc: matrix[i32, 16, 16, accumulator] = coopmat_mul_add(sa, sb, sz);
    let uc: matrix[u32, 16, 16, accumulator] = coopmat_mul_add(ua, ub, uz);
    coopmat_store(sc, so, 0u32, 16u32);
    coopmat_store(uc, uo, 0u32, 16u32);
    return;
}
"#);
    let got = loads(&words);
    assert_eq!(got.len(), 4);
    assert_eq!(got.iter().map(|a| a.component).collect::<Vec<_>>(), vec![I8, I8, U8, U8]);
    assert!(got.iter().all(|a| a.pointee == U32 && a.storage_class == STORAGE_BUFFER));
    assert_eq!(got.iter().map(|a| (a.offset, a.stride)).collect::<Vec<_>>(), vec![(0, 8), (128, 4), (0, 8), (128, 4)]);
}

#[test]
fn non_literal_offset_and_stride_are_accepted() {
    // Nothing is known statically, so nothing is diagnosed; the values reach SPIR-V as written.
    compile_ok(r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("punned load with run-time offset and stride")
fn k(off: u32, pitch: u32, src: readonly_buffer[u32], out: buffer[u32]) -> void {
    let x: matrix[f16, 16, 16, a] = coopmat_load_bits(src, off * 8u32, pitch);
    coopmat_store_bits(x, out, off, pitch);
    return;
}
"#);
}

#[test]
fn a_zero_stride_load_is_allowed() {
    // SPIR-V: Stride "must be greater than or equal to 0 when passed to OpCooperativeMatrixLoadKHR".
    compile_ok(r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("every row of the matrix is the same 8 words")
fn k(src: readonly_buffer[u32], out: buffer[u32]) -> void {
    shared row: shared[u32, 8];
    let x: matrix[f16, 16, 16, a] = coopmat_load_bits(row, 0u32, 0u32);
    coopmat_store_bits(x, out, 0u32, 8u32);
    return;
}
"#);
}

#[test]
fn f16_bits_from_f32_lowers_to_fconvert_bitcast_uconvert() {
    let words = compile_ok(r#"
@kernel
@workgroup(32,1,1)
@intent("pack two f16 bit patterns into one u32 word")
fn k(x_buf: readonly_buffer[f32], o_buf: buffer[u32]) -> void {
    let i: u32 = gid(0u32);
    let lo: u32 = f16_bits_from_f32(x_buf[2u32 * i]);
    let hi: u32 = f16_bits_from_f32(x_buf[2u32 * i + 1u32]);
    o_buf[i] = bor(lo, shl(hi, 16u32));
    return;
}
"#);
    let fconverts = with_op(&words, Op::FConvert);
    let bitcasts = with_op(&words, Op::Bitcast);
    let uconverts = with_op(&words, Op::UConvert);
    assert_eq!((fconverts.len(), bitcasts.len(), uconverts.len()), (2, 2, 2));
    for ((f, b), u) in fconverts.iter().zip(&bitcasts).zip(&uconverts) {
        assert_eq!(scalar_of(&words, f[1]), F16, "OpFConvert narrows to f16");
        assert_eq!(b[3], f[2], "OpBitcast takes the f16");
        assert_eq!(scalar_of(&words, b[1]), Scalar { float: false, width: 16, signed: false });
        assert_eq!(u[3], b[2], "OpUConvert takes the u16");
        assert_eq!(scalar_of(&words, u[1]), U32, "the result is a u32 with the high 16 bits zero");
    }
    assert!(has_capability(&words, Capability::Float16));
    assert!(has_capability(&words, Capability::Int16));
    assert!(!has_capability(&words, Capability::StorageBuffer16BitAccess));
}

// ── Diagnostics ───────────────────────────────────────────────────────────────

/// One punned statement `stmt` in a kernel with `shared tile: shared[{elem}, {len}]`,
/// a `readonly_buffer[u32]` `ro` and a `buffer[u32]` `rw`.
fn one(elem: &str, len: u32, stmt: &str) -> String {
    format!(
        r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("coopmat_load_bits / coopmat_store_bits diagnostics")
fn k(ro: readonly_buffer[u32], rw: buffer[u32], h: readonly_buffer[f16]) -> void {{
    shared tile: shared[{elem}, {len}];
    let m: matrix[f16, 16, 16, a] = coopmat_load(h, 0u32, 16u32);
    {stmt}
    return;
}}
"#
    )
}

#[test]
fn plain_load_and_store_still_require_the_component_type() {
    // The punning is opt-in by name: the ordinary builtins keep their mismatch diagnostic.
    assert_rejected(
        &one("u32", 128, "let x: matrix[f16, 16, 16, a] = coopmat_load(tile, 0u32, 8u32);"),
        &["CoopMatLoadElementTypeMismatch"],
    );
    assert_rejected(&one("u32", 128, "coopmat_store(m, rw, 0u32, 8u32);"), &["CoopMatStoreElementTypeMismatch"]);
}

#[test]
fn bits_builtins_reject_unsupported_storage_and_component_pairs() {
    let pair = "CoopMatBitsElementPairUnsupported";
    // Storage of the component type itself: use the builtin without `_bits`.
    assert_rejected(
        &one("f16", 256, "let x: matrix[f16, 16, 16, a] = coopmat_load_bits(tile, 0u32, 16u32);"),
        &[pair, "coopmat_load_bits", "storage_elem: \"f16\""],
    );
    assert_rejected(&one("f16", 256, "coopmat_store_bits(m, tile, 0u32, 16u32);"), &[pair, "coopmat_store_bits"]);
    // Storage that is not u32.
    for elem in ["i32", "f32", "u8"] {
        assert_rejected(
            &one(elem, 256, "let x: matrix[f16, 16, 16, a] = coopmat_load_bits(tile, 0u32, 8u32);"),
            &[pair],
        );
    }
    // A component as wide as the word is not a packing.
    for comp in ["f32", "u32", "i32"] {
        assert_rejected(
            &one("u32", 256, &format!("let x: matrix[{comp}, 16, 16, accumulator] = coopmat_load_bits(ro, 0u32, 16u32);")),
            &[pair],
        );
    }
}

#[test]
fn literal_stride_or_offset_that_breaks_the_vulkan_alignment_rule_is_rejected() {
    // 16 f16 columns = 32 bytes per row, so offset and stride must be multiples of
    // min(16 bytes, 32 bytes) = 4 words (VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986).
    assert_rejected(
        &one("u32", 256, "let x: matrix[f16, 16, 16, a] = coopmat_load_bits(ro, 0u32, 9u32);"),
        &["CoopMatBitsOperandInvalid", "stride 9 must be a multiple of 4 words"],
    );
    assert_rejected(
        &one("u32", 256, "let x: matrix[f16, 16, 16, a] = coopmat_load_bits(ro, 6u32, 8u32);"),
        &["CoopMatBitsOperandInvalid", "offset 6 must be a multiple of 4 words"],
    );
    assert_rejected(
        &one("u32", 256, "coopmat_store_bits(m, rw, 0u32, 10u32);"),
        &["CoopMatBitsOperandInvalid", "coopmat_store_bits", "stride 10"],
    );
}

#[test]
fn a_zero_stride_store_is_rejected() {
    assert_rejected(
        &one("u32", 256, "coopmat_store_bits(m, rw, 0u32, 0u32);"),
        &["CoopMatBitsOperandInvalid", "the stride of a store must be greater than 0"],
    );
}

#[test]
fn a_stride_written_in_components_overruns_a_tight_shared_array() {
    // The likeliest mistake: 16 (the row pitch in f16 components) instead of 8 (in words).
    // Rows then start at words 0, 16, ..., 240 and the last one ends at word 248 > 128.
    assert_rejected(
        &one("u32", 128, "let x: matrix[f16, 16, 16, a] = coopmat_load_bits(tile, 0u32, 16u32);"),
        &["CoopMatBitsOperandInvalid", "the last row ends at word 248 but `tile` has 128 words"],
    );
    assert_rejected(
        &one("u32", 128, "coopmat_store_bits(m, tile, 8u32, 8u32);"),
        &["CoopMatBitsOperandInvalid", "the last row ends at word 136"],
    );
    // The exact fit is accepted.
    compile_ok(&one("u32", 128, "let x: matrix[f16, 16, 16, a] = coopmat_load_bits(tile, 0u32, 8u32);"));
}

#[test]
fn a_row_that_does_not_fill_whole_words_is_rejected() {
    assert_rejected(
        r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("a row of 6 i8 is one and a half words")
fn k(ro: readonly_buffer[u32]) -> void {
    let x: matrix[i8, 16, 6, a] = coopmat_load_bits(ro, 0u32, 4u32);
    return;
}
"#,
        &["CoopMatBitsOperandInvalid", "does not fill a whole number of u32 words"],
    );
}

/// A punned load / store of a WORKGROUP-scope matrix (VK_NV_cooperative_matrix2) is a
/// typecheck error: the specification text the punning relies on and the GPU evidence for it
/// are for subgroup-scope matrices. Every path is covered: load from shared, load from a
/// buffer, store to shared, store to a buffer. The ordinary builtins stay available at
/// workgroup scope, and the punned ones stay available at (explicit) subgroup scope.
#[test]
fn bits_builtins_reject_workgroup_scope_matrices() {
    let wg = |stmt: &str| -> String {
        format!(
            r#"
@kernel
@workgroup(64,1,1)
@cooperative_matrix
@intent("coopmat_load_bits / coopmat_store_bits at workgroup scope")
fn k(ro: readonly_buffer[u32], rw: buffer[u32], h: readonly_buffer[f16]) -> void {{
    shared tile: shared[u32, 1024];
    let m: matrix[f16, 64, 32, a, workgroup] = coopmat_load(h, 0u32, 32u32);
    {stmt}
    return;
}}
"#
        )
    };
    let err = "CoopMatBitsWorkgroupScopeUnsupported";
    let ty = "matrix[f16, 64, 32, a, workgroup]";
    for src in ["tile", "ro", "rw"] {
        assert_rejected(
            &wg(&format!("let x: matrix[f16, 64, 32, a, workgroup] = coopmat_load_bits({src}, 0u32, 16u32);")),
            &[err, "coopmat_load_bits", ty],
        );
    }
    for dst in ["tile", "rw"] {
        assert_rejected(
            &wg(&format!("coopmat_store_bits(m, {dst}, 0u32, 16u32);")),
            &[err, "coopmat_store_bits", ty],
        );
    }
    // Non-literal operands do not bypass the scope check (it is not an operand check).
    assert_rejected(
        &wg("let off: u32 = 16u32;\n    let x: matrix[f16, 64, 32, a, workgroup] = coopmat_load_bits(ro, off, off);"),
        &[err],
    );
    // The scope check comes first: a pair that is ALSO unsupported reports the scope.
    assert_rejected(
        &wg("let x: matrix[f16, 64, 32, a, workgroup] = coopmat_load_bits(h, 0u32, 16u32);"),
        &[err],
    );
    // The message says what to do instead.
    let rendered: String = {
        let (ast, _lex_errs, _parse_errs) = parse(&wg("coopmat_store_bits(m, rw, 0u32, 16u32);"));
        let (_hir, errors, _warnings) = lower_module(&ast);
        errors.iter().map(|e| e.to_string()).collect::<Vec<String>>().join("\n")
    };
    assert!(
        rendered.contains("supports subgroup-scope matrices only") && rendered.contains("coopmat_load_decode"),
        "the diagnostic must state the restriction and the alternatives; got: {rendered}"
    );
    // An explicitly subgroup-scope matrix is still accepted, and still lowers to a load
    // through a u32 pointer.
    let ok = compile_ok(
        r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("explicit subgroup scope keeps the punned load and store")
fn k(ro: readonly_buffer[u32], rw: buffer[u32]) -> void {
    let x: matrix[f16, 16, 16, a, subgroup] = coopmat_load_bits(ro, 0u32, 8u32);
    coopmat_store_bits(x, rw, 0u32, 8u32);
    return;
}
"#,
    );
    spirv_val_check(&ok);
    assert_eq!(loads(&ok).len(), 1);
    assert_eq!(stores(&ok).len(), 1);
}

#[test]
fn store_bits_keeps_the_ordinary_store_rules() {
    assert_rejected(&one("u32", 256, "coopmat_store_bits(m, ro, 0u32, 8u32);"), &["CoopMatStoreToReadonlyBuffer"]);
    assert_rejected(&one("u32", 256, "coopmat_store_bits(m, rw, 0u32);"), &["CoopMatArity", "coopmat_store_bits"]);
    assert_rejected(
        &one("u32", 256, "let x: matrix[f16, 16, 16, a] = coopmat_load_bits(ro, 0u32);"),
        &["CoopMatArity", "coopmat_load_bits"],
    );
    assert_rejected(
        &one("u32", 256, "let x: matrix[f16, 16, 16, a] = coopmat_load_bits(ro, 0i32, 8u32);"),
        &["CoopMatLoadStrideMustBeU32"],
    );
}

#[test]
fn bits_builtins_are_reserved_and_position_checked() {
    assert_rejected(&one("u32", 256, "let f16_bits_from_f32: u32 = 1u32;"), &["f16_bits_from_f32"]);
    // A load is not a statement; a store is not an expression.
    assert_rejected(&one("u32", 256, "coopmat_load_bits(ro, 0u32, 8u32);"), &["coopmat_load_bits"]);
    assert_rejected(
        &one("u32", 256, "let x: matrix[f16, 16, 16, a] = coopmat_store_bits(m, rw, 0u32, 8u32);"),
        &["coopmat_store_bits must appear at statement position"],
    );
    assert_rejected(
        &one("u32", 256, "let x: u32 = coopmat_load_bits(ro, 0u32, 8u32);"),
        &["coopmat_load_bits"],
    );
}

#[test]
fn f16_bits_from_f32_takes_exactly_one_f32_and_returns_u32() {
    let src = |stmt: &str| format!(
        r#"
@kernel
@workgroup(32,1,1)
@intent("f16_bits_from_f32 diagnostics")
fn k(x: f32, n: u32, o_buf: buffer[u32]) -> void {{
    {stmt}
    return;
}}
"#
    );
    assert_rejected(&src("let b: u32 = f16_bits_from_f32(n);"), &["f16_bits_from_f32", "got_ty: \"u32\""]);
    assert_rejected(&src("let b: u32 = f16_bits_from_f32(x, x);"), &["f16_bits_from_f32"]);
    assert_rejected(&src("let b: f32 = f16_bits_from_f32(x);"), &["TypeMismatch", "expected: \"f32\", got: \"u32\""]);
    compile_ok(&src("o_buf[0u32] = f16_bits_from_f32(x);"));
}
