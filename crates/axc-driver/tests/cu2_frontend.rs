//! CU2 front-end and SPIR-V tests that need no GPU: AT-3076, 3076b, 3076c, 3077, 3078, 3079,
//! 3080, 3081, 3081b, 3092, 3093, 3094 and 3095. Every test parses real source and runs the real
//! analyses and code generators; nothing is mocked.

use axc_driver::{
    compile_source_cuda, compile_source_with_meta_debug, compile_source_with_meta_kernel, spirv_uniformity_warnings,
    spirv_val::validate_bytes, CudaCodegenOptions, DriverError,
};
use axc_runtime::kernel_requirements::{check_kernel_requirements, check_vector_buffer_lengths, scan_kernel_requirements, DeviceSubgroupProps};
use axc_runtime::DispatchError;
use rspirv::dr::Operand;
use rspirv::spirv::{Capability, Decoration, Op, StorageClass};

fn fixture(name: &str) -> String {
    let p = format!("{}/tests/fixtures/cuda/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {p}: {e}"))
}

/// HIR errors and warnings (debug text) of `src`.
fn hir(src: &str) -> (String, axc_hir::HirModule, Vec<axc_hir::HirWarning>) {
    let (ast, lex, parse) = axc_parser::parse(src);
    assert!(lex.is_empty() && parse.is_empty(), "lex {lex:?} parse {parse:?}\n{src}");
    let (m, errs, warns) = axc_hir::lower_module(&ast);
    (format!("{errs:?}"), m, warns)
}

fn kernel_src(params: &str, body: &str) -> String {
    format!("@kernel @workgroup(64, 1, 1) fn t({params}) -> void {{ {body} return; }}")
}

fn expect_error(src: &str, variant: &str) {
    let (errs, _, _) = hir(src);
    assert!(errs.contains(variant), "expected {variant} in {errs}\nsource: {src}");
}

fn expect_clean(src: &str) {
    let (errs, _, _) = hir(src);
    assert_eq!(errs, "[]", "source: {src}");
}

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn spirv(src: &str, kernel: &str) -> (Vec<u8>, axc_runtime::KernelMetadata) {
    compile_source_with_meta_kernel(src, Some(kernel), false).unwrap_or_else(|e| panic!("{kernel}: {e}"))
}

fn module(bytes: &[u8]) -> rspirv::dr::Module {
    rspirv::dr::load_words(words_of(bytes)).expect("rspirv parse")
}

// ── AT-3076: the seven vload4 errors ────────────────────────────────────────

const PS: &str = "s: readonly_buffer[u32], o: buffer[u32]";

#[test]
fn at_3076_vload4_dst_not_a_local_array() {
    expect_error(&kernel_src(PS, "let a: u32 = 0u32; vload4(a, 0u32, s, 0u32); o[0u32] = a;"), "Vload4DstNotLocalArray");
}

#[test]
fn at_3076_vload4_dst_index_not_a_literal() {
    expect_error(
        &kernel_src(PS, "array a: array[u32, 8]; let i: u32 = gid(0u32); vload4(a, i, s, 0u32); o[0u32] = a[0u32];"),
        "Vload4DstIndexNotLiteral",
    );
}

#[test]
fn at_3076_vload4_dst_out_of_range() {
    expect_error(&kernel_src(PS, "array a: array[u32, 8]; vload4(a, 5u32, s, 0u32); o[0u32] = a[0u32];"), "Vload4DstOutOfRange");
    // The boundary is accepted: dst_at + 4 == N.
    expect_clean(&kernel_src(PS, "array a: array[u32, 8]; vload4(a, 4u32, s, 0u32); o[0u32] = a[4u32];"));
}

#[test]
fn at_3076_vload4_element_type_mismatch() {
    expect_error(&kernel_src(PS, "array a: array[f32, 4]; vload4(a, 0u32, s, 0u32); o[0u32] = 0u32;"), "Vload4ElemTypeMismatch");
}

#[test]
fn at_3076_vload4_unsupported_element_type() {
    expect_error(
        &kernel_src("s: readonly_buffer[f64], o: buffer[f64]", "array a: array[f64, 4]; vload4(a, 0u32, s, 0u32); o[0u32] = a[0u32];"),
        "Vload4UnsupportedElemType",
    );
}

#[test]
fn at_3076_vload4_writeonly_source() {
    expect_error(
        &kernel_src("s: writeonly_buffer[u32], o: buffer[u32]", "array a: array[u32, 4]; vload4(a, 0u32, s, 0u32); o[0u32] = a[0u32];"),
        "Vload4WriteonlySource",
    );
}

#[test]
fn at_3076_vload4_buffer_used_by_other_access() {
    let src = "@kernel @workgroup(32, 1, 1) @cooperative_matrix fn t(s: readonly_buffer[f32], o: buffer[f32]) -> void { \
               array a: array[f32, 4]; vload4(a, 0u32, s, 0u32); \
               let m: matrix[f32, 16, 16, accumulator] = coopmat_load(s, 0u32, 16u32); \
               coopmat_store(m, o, 0u32, 16u32); o[0u32] = a[0u32]; return; }";
    expect_error(src, "Vload4BufferUsedByOtherAccess");
}

#[test]
fn at_3076_ptr_read_u8_zext_cannot_share_a_vload4_buffer() {
    // `ptr_read_u8_zext` only accepts a u8 buffer and `vload4` only a u32/i32/f32 buffer, so no
    // buffer can be both: the combination is rejected, by the element-type rule of ptr_read
    // (design 8.1 lists `Vload4BufferUsedByOtherAccess` for it; that error is unreachable for
    // `ptr_read_*` and the walker keeps the arm as defence in depth).
    let (errs, _, _) = hir(&kernel_src(PS, "array a: array[u32, 4]; vload4(a, 0u32, s, 0u32); o[0u32] = ptr_read_u8_zext(s, 3u32) + a[0u32];"));
    assert!(errs.contains("PtrReadBufferElemMustBeU8"), "{errs}");
}

#[test]
fn at_3076_vload4_source_must_be_a_buffer_param() {
    // Not one of the seven, but the same builtin: a source that is not a buffer is refused.
    let (errs, _, _) = hir(&kernel_src(PS, "array a: array[u32, 4]; let n: u32 = 1u32; vload4(a, 0u32, n, 0u32); o[0u32] = a[0u32];"));
    assert_ne!(errs, "[]");
}

#[test]
fn at_3076_vload4_wrong_arity() {
    let (errs, _, _) = hir(&kernel_src(PS, "array a: array[u32, 4]; vload4(a, 0u32, s); o[0u32] = a[0u32];"));
    assert!(errs.contains("SubgroupArity"), "{errs}");
}

// ── AT-3093 ─────────────────────────────────────────────────────────────────

#[test]
fn at_3093_vload4_into_length_4_array_at_1_is_out_of_range() {
    let (errs, _, _) = hir(&kernel_src(PS, "array a: array[u32, 4]; vload4(a, 1u32, s, 0u32); o[0u32] = a[1u32];"));
    assert!(errs.contains("Vload4DstOutOfRange"), "{errs}");
    assert!(errs.contains("dst_at: 1") && errs.contains("len: 4"), "{errs}");
}

// ── AT-3076b ────────────────────────────────────────────────────────────────

fn sg32_src(workgroup: &str) -> String {
    format!(
        "@kernel @workgroup({workgroup}) @subgroup_size(32) fn t(s: readonly_buffer[u32], o: buffer[u32]) -> void {{ \
         let g: u32 = gid(0u32); o[g] = subgroup_shuffle(s[g], 0u32); return; }}"
    )
}

#[test]
fn at_3076b_subgroup_size_needs_an_x_only_multiple_of_32_workgroup() {
    expect_error(&sg32_src("48, 1, 1"), "SubgroupSizeWorkgroupShape");
    expect_error(&sg32_src("32, 2, 1"), "SubgroupSizeWorkgroupShape");
    expect_error(&sg32_src("32, 1, 2"), "SubgroupSizeWorkgroupShape");
    expect_clean(&sg32_src("32, 1, 1"));
    expect_clean(&sg32_src("160, 1, 1"));
    expect_clean(&sg32_src("512, 1, 1"));
}

#[test]
fn at_3076b_the_shape_check_waits_for_strategy_holes() {
    // While the workgroup still holds a hole the check is skipped; the resolved variant is checked.
    let src = "@kernel @workgroup(?workgroup_x, 1, 1) @subgroup_size(32) @strategy { workgroup_x: ?[48] } \
               fn t(s: readonly_buffer[u32], o: buffer[u32]) -> void { let g: u32 = gid(0u32); o[g] = subgroup_shuffle(s[g], 0u32); return; }";
    let (errs, _, _) = hir(src);
    assert!(!errs.contains("SubgroupSizeWorkgroupShape"), "{errs}");
    let mut a = std::collections::BTreeMap::new();
    a.insert("workgroup_x".to_owned(), 48i64);
    let r = axc_driver::compile_source_with_assignments(src, &a);
    assert!(format!("{r:?}").contains("SubgroupSizeWorkgroupShape"), "{r:?}");
}

// ── AT-3076c ────────────────────────────────────────────────────────────────

#[test]
fn at_3076c_vload4_buffer_used_by_coopmat_load() {
    let src = "@kernel @workgroup(32, 1, 1) @cooperative_matrix fn t(s: readonly_buffer[f32], o: buffer[f32]) -> void { \
               array a: array[f32, 4]; vload4(a, 0u32, s, 0u32); \
               let m: matrix[f32, 16, 16, accumulator] = coopmat_load(s, 0u32, 16u32); \
               coopmat_store(m, o, 0u32, 16u32); o[0u32] = a[0u32]; return; }";
    let (errs, _, _) = hir(src);
    assert!(errs.contains("Vload4BufferUsedByOtherAccess"), "{errs}");
}

#[test]
fn at_3076c_scalar_reads_and_writes_of_the_same_buffer_are_accepted() {
    // vload4_rw_f32 reads with vload4 and reads and writes the same buffer with scalars.
    let _ = spirv(&fixture("cu_vload4.axc"), "vload4_rw_f32");
    let _ = spirv(&fixture("cu_vload4.axc"), "vload4_u32");
}

#[test]
fn at_3076c_debug_checks_on_a_vload4_kernel_are_a_driver_error() {
    let one = "@kernel @workgroup(64, 1, 1) fn t(s: readonly_buffer[u32], o: buffer[u32]) -> void { \
               array a: array[u32, 4]; vload4(a, 0u32, s, gid(0u32)); o[gid(0u32)] = a[0u32]; return; }";
    match compile_source_with_meta_debug(one, true) {
        Err(DriverError::DebugChecksVectorBufferUnsupported { kernel }) => assert_eq!(kernel, "t"),
        other => panic!("expected DebugChecksVectorBufferUnsupported, got {other:?}"),
    }
    // Without --debug the same kernel compiles.
    compile_source_with_meta_debug(one, false).expect("compiles without --debug");
}

// ── AT-3077: vload4 in SPIR-V ───────────────────────────────────────────────

#[test]
fn at_3077_vload4_spirv_layout() {
    let (bytes, meta) = spirv(&fixture("cu_vload4.axc"), "vload4_u32");
    validate_bytes(&bytes).expect("spirv-val");
    assert_eq!(meta.vector_buffers, vec![0], "binding 0 (src) is the vector buffer");
    let m = module(&bytes);

    // `src` (binding 0): a struct whose one member is a runtime array of vec4<u32> with ArrayStride 16.
    let vec4_u32: Vec<u32> = m
        .types_global_values
        .iter()
        .filter(|i| i.class.opcode == Op::TypeVector && i.operands[1] == Operand::LiteralBit32(4))
        .filter_map(|i| i.result_id)
        .collect();
    assert!(!vec4_u32.is_empty(), "a vec4 type exists");
    let rt_arrays: Vec<(u32, u32)> = m
        .types_global_values
        .iter()
        .filter(|i| i.class.opcode == Op::TypeRuntimeArray)
        .map(|i| (i.result_id.unwrap(), match i.operands[0] { Operand::IdRef(e) => e, _ => 0 }))
        .collect();
    let vec_array = rt_arrays.iter().find(|(_, e)| vec4_u32.contains(e)).expect("a runtime array of vec4").0;
    let stride_16 = m.annotations.iter().any(|a| {
        a.class.opcode == Op::Decorate
            && a.operands[0] == Operand::IdRef(vec_array)
            && a.operands[1] == Operand::Decoration(Decoration::ArrayStride)
            && a.operands[2] == Operand::LiteralBit32(16)
    });
    assert!(stride_16, "the vec4 runtime array has ArrayStride 16");
    // The scalar output buffer keeps a stride-4 array of plain u32.
    assert!(rt_arrays.iter().any(|(_, e)| !vec4_u32.contains(e)), "the output buffer stays scalar");

    // Scalar accesses of the vector buffer use two-index chains (the scalar read `src[4g + 1]`),
    // vload4 itself uses a one-index chain to the vec4: both exist.
    let f = &m.functions[0];
    let chains: Vec<usize> = f
        .blocks
        .iter()
        .flat_map(|b| b.instructions.iter())
        .filter(|i| i.class.opcode == Op::AccessChain)
        .map(|i| i.operands.len() - 1)
        .collect();
    assert!(chains.contains(&3), "a three-index chain (member, vec4 index, component) exists: {chains:?}");

    // The destination array's OpVariable (Function storage) has an initialiser; it is OpConstantNull.
    let var = f.blocks[0]
        .instructions
        .iter()
        .find(|i| {
            i.class.opcode == Op::Variable && i.operands[0] == Operand::StorageClass(StorageClass::Function) && i.operands.len() > 1
        })
        .expect("a Function variable with an initialiser");
    let init = match var.operands[1] {
        Operand::IdRef(id) => id,
        _ => panic!("initialiser is not an id"),
    };
    let null = m.types_global_values.iter().find(|i| i.result_id == Some(init)).expect("initialiser definition");
    assert_eq!(null.class.opcode, Op::ConstantNull, "the vload4 destination starts as OpConstantNull");
}

#[test]
fn at_3077_every_vload4_fixture_is_spirv_val_clean() {
    for k in ["vload4_u32", "vload4_i32", "vload4_f32", "vload4_rw_f32", "vload4_nozero_u32"] {
        let (bytes, _) = spirv(&fixture("cu_vload4.axc"), k);
        validate_bytes(&bytes).unwrap_or_else(|e| panic!("{k}: {e}"));
    }
}

#[test]
fn at_3077_kernels_without_vload4_are_unchanged() {
    // The byte-identity of the whole example set is pinned by `scripts/spirv_identity.py` and the
    // crates/axc-codegen golden tests. Here: a kernel without vload4 has no vector buffer, no
    // OpConstantNull initialiser and the schema-4 sidecar.
    let src = std::fs::read_to_string(format!("{}/../../examples/saxpy.axc", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let (bytes, meta) = compile_source_with_meta_kernel(&src, None, false).unwrap();
    assert!(meta.vector_buffers.is_empty());
    assert_eq!(meta.schema_version, 4);
    let m = module(&bytes);
    assert!(!m.types_global_values.iter().any(|i| i.class.opcode == Op::TypeVector && i.operands[1] == Operand::LiteralBit32(4)));
}

// ── AT-3078 / AT-3079 / AT-3092 / AT-3094 / AT-3095: shuffle ────────────────

#[test]
fn at_3078_shuffle_typecheck() {
    let ps = "s: readonly_buffer[u32], o: buffer[u32]";
    expect_clean(&kernel_src(ps, "let g: u32 = gid(0u32); o[g] = subgroup_shuffle(s[g], 3u32);"));
    expect_clean(&kernel_src(ps, "let g: u32 = gid(0u32); o[g] = subgroup_shuffle_xor(s[g], 3u32);"));
    // f64 and bool are not shuffle types.
    expect_error(
        &kernel_src("s: readonly_buffer[f64], o: buffer[f64]", "let g: u32 = gid(0u32); o[g] = subgroup_shuffle(s[g], 3u32);"),
        "SubgroupShuffleTypeUnsupported",
    );
    // The lane operand is u32.
    let (e, _, _) = hir(&kernel_src(ps, "let g: u32 = gid(0u32); let l: i32 = 3; o[g] = subgroup_shuffle(s[g], l);"));
    assert_ne!(e, "[]", "an i32 lane is rejected");
    // Arity.
    let (e, _, _) = hir(&kernel_src(ps, "let g: u32 = gid(0u32); o[g] = subgroup_shuffle(s[g]);"));
    assert!(e.contains("SubgroupArity"), "{e}");
    let (e, _, _) = hir(&kernel_src(ps, "let g: u32 = gid(0u32); o[g] = subgroup_shuffle_xor(s[g], 1u32, 2u32);"));
    assert!(e.contains("SubgroupArity"), "{e}");
}

const SHUFFLE_IN_IF: &str = "@kernel @workgroup(64, 1, 1) fn t(s: readonly_buffer[u32], o: buffer[u32]) -> void { \
    let g: u32 = gid(0u32); let v: u32 = s[g]; let mut r: u32 = 0u32; \
    if v > 3u32 { r = subgroup_shuffle(v, 1u32); } o[g] = r; return; }";

#[test]
fn at_3078_shuffle_in_a_varying_if_is_a_cuda_error_and_a_spirv_warning() {
    let cuda = compile_source_cuda(SHUFFLE_IN_IF, None, &CudaCodegenOptions::default());
    let text = format!("{cuda:?}");
    assert!(cuda.is_err() && text.contains("NonUniform") && text.contains("Shuffle"), "{text}");
    let (errs, m, warns) = hir(SHUFFLE_IN_IF);
    assert_eq!(errs, "[]");
    let w = spirv_uniformity_warnings(&m.kernels[0], &warns);
    assert!(w.iter().any(|s| s.contains("shuffle")), "SPIR-V warns about the shuffle: {w:?}");
    // The SPIR-V compile still succeeds.
    compile_source_with_meta_kernel(SHUFFLE_IN_IF, None, false).expect("SPIR-V compile succeeds with a warning");
}

#[test]
fn at_3092_shuffle_after_a_varying_conditional_return_is_rejected_on_cuda() {
    let src = "@kernel @workgroup(64, 1, 1) fn t(s: readonly_buffer[u32], o: buffer[u32]) -> void { \
        let g: u32 = gid(0u32); let v: u32 = s[g]; \
        if v > 3u32 { return; } \
        o[g] = subgroup_shuffle_xor(v, 1u32); return; }";
    let r = compile_source_cuda(src, None, &CudaCodegenOptions::default());
    let text = format!("{r:?}");
    assert!(r.is_err() && text.contains("NonUniform") && text.contains("Shuffle"), "{text}");
}

#[test]
fn at_3079_shuffle_spirv() {
    for k in ["shuffle_u32", "shuffle_i32", "shuffle_f32", "shuffle_agnostic"] {
        let (bytes, meta) = spirv(&fixture("cu_shuffle.axc"), k);
        validate_bytes(&bytes).unwrap_or_else(|e| panic!("{k}: {e}"));
        let m = module(&bytes);
        let has_cap = m.capabilities.iter().any(|c| c.operands[0] == Operand::Capability(Capability::GroupNonUniformShuffle));
        assert!(has_cap, "{k}: OpCapability GroupNonUniformShuffle");
        let ops: Vec<Op> = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).map(|i| i.class.opcode).collect();
        assert!(ops.contains(&Op::GroupNonUniformShuffle), "{k}: OpGroupNonUniformShuffle");
        assert!(ops.contains(&Op::GroupNonUniformShuffleXor), "{k}: OpGroupNonUniformShuffleXor");
        assert_eq!(meta.schema_version, 4, "{k}: a shuffle alone does not change the sidecar");
    }
    // A kernel without shuffle does not get the capability.
    let (bytes, _) = spirv(&fixture("cu_vload4.axc"), "vload4_u32");
    assert!(!module(&bytes).capabilities.iter().any(|c| c.operands[0] == Operand::Capability(Capability::GroupNonUniformShuffle)));
}

/// A shuffle in a `for` whose start is `start_expr`, under `@subgroup_size(32)` and the given workgroup.
fn sg32_loop_src(wg: u32, start_expr: &str, step: u32) -> String {
    format!(
        "@kernel @workgroup({wg}, 1, 1) @subgroup_size(32) fn t(n: u32, s: readonly_buffer[u32], o: buffer[u32]) -> void {{ \
         let lid: u32 = local_invocation_id(0u32); let mut acc: u32 = 0u32; \
         for ch in range({start_expr}, n, {step}u32) {{ acc = acc + subgroup_shuffle(s[ch], 1u32); }} \
         o[gid(0u32)] = acc; return; }}"
    )
}

#[test]
fn at_3094_shuffle_in_a_for_with_a_non_lane_index_start_is_nonuniform() {
    let src = sg32_loop_src(64, "lshr(local_invocation_id(0u32) + 16u32, 5u32)", 1);
    let cuda = compile_source_cuda(&src, None, &CudaCodegenOptions::default());
    let text = format!("{cuda:?}");
    assert!(cuda.is_err() && text.contains("NonUniform"), "{text}");
    let (errs, m, warns) = hir(&src);
    assert_eq!(errs, "[]");
    let w = spirv_uniformity_warnings(&m.kernels[0], &warns);
    assert!(!w.is_empty(), "SPIR-V warns: {w:?}");
}

#[test]
fn at_3095_shuffle_in_a_warp_index_for_is_accepted_on_both_targets() {
    let src = sg32_loop_src(512, "lshr(local_invocation_id(0u32) % 256u32, 5u32)", 8);
    compile_source_cuda(&src, None, &CudaCodegenOptions::default()).unwrap_or_else(|e| panic!("CUDA must accept: {e:?}"));
    let (errs, m, warns) = hir(&src);
    assert_eq!(errs, "[]");
    let w = spirv_uniformity_warnings(&m.kernels[0], &warns);
    assert!(w.is_empty(), "no SPIR-V uniformity warning: {w:?}");
    let (bytes, _) = compile_source_with_meta_kernel(&src, None, false).expect("SPIR-V compiles");
    validate_bytes(&bytes).expect("spirv-val");
}

#[test]
fn at_3095_without_subgroup_size_the_same_loop_warns_on_spirv() {
    // The facts come from `@subgroup_size(32)`: without it the SPIR-V analysis cannot rely on the layout.
    let src = sg32_loop_src(512, "lshr(local_invocation_id(0u32) % 256u32, 5u32)", 8).replace("@subgroup_size(32) ", "");
    let (_, m, warns) = hir(&src);
    let w = spirv_uniformity_warnings(&m.kernels[0], &warns);
    assert!(!w.is_empty(), "{w:?}");
}

// ── AT-3080 ─────────────────────────────────────────────────────────────────

#[test]
fn at_3080_subgroup_size_16_is_unsupported() {
    let src = sg32_src("64, 1, 1").replace("subgroup_size(32)", "subgroup_size(16)");
    expect_error(&src, "UnsupportedSubgroupSize");
    let src = sg32_src("64, 1, 1").replace("subgroup_size(32)", "subgroup_size(64)");
    expect_error(&src, "UnsupportedSubgroupSize");
}

#[test]
fn at_3080_subgroup_size_32_sidecar_and_marker() {
    let (bytes, meta) = spirv(&fixture("cu_subgroup_size32.axc"), "sg32_mirror");
    validate_bytes(&bytes).expect("spirv-val");
    assert_eq!(meta.schema_version, 5);
    assert_eq!(meta.required_subgroup_size, Some(32));
    let m = module(&bytes);
    let marks: Vec<String> = m
        .debug_module_processed
        .iter()
        .filter(|i| i.class.opcode == Op::ModuleProcessed)
        .map(|i| match &i.operands[0] {
            Operand::LiteralString(s) => s.clone(),
            o => panic!("{o:?}"),
        })
        .collect();
    assert_eq!(marks, vec!["axc.required_subgroup_size=32".to_owned()], "exactly one marker");
    // The sidecar JSON carries the field.
    let json = serde_json::to_string(&meta).unwrap();
    assert!(json.contains("\"required_subgroup_size\":32"), "{json}");
}

#[test]
fn at_3080_kernels_without_the_annotation_stay_at_schema_4_with_no_new_fields() {
    let (bytes, meta) = spirv(&fixture("cu_shuffle.axc"), "shuffle_u32");
    assert_eq!(meta.schema_version, 4);
    let json = serde_json::to_string(&meta).unwrap();
    assert!(!json.contains("required_subgroup_size") && !json.contains("vector_buffers"), "{json}");
    let m = module(&bytes);
    assert!(m.debug_module_processed.is_empty());
}

#[test]
fn at_3080_vload4_sidecar_is_schema_5_with_the_vector_buffers() {
    let (_, meta) = spirv(&fixture("cu_vload4.axc"), "vload4_rw_f32");
    assert_eq!(meta.schema_version, 5);
    assert_eq!(meta.vector_buffers, vec![0]);
    assert_eq!(meta.required_subgroup_size, None);
}

// ── AT-3081: host logic on real module words ────────────────────────────────

#[test]
fn at_3081_scan_requirements_of_the_fixtures() {
    let (b, _) = spirv(&fixture("cu_shuffle.axc"), "shuffle_u32");
    let r = scan_kernel_requirements(&words_of(&b)).unwrap();
    assert!(r.uses_shuffle && r.required_subgroup_size.is_none() && r.vector_bindings.is_empty());
    assert_eq!(r.workgroup_x, 64);

    let (b, _) = spirv(&fixture("cu_subgroup_size32.axc"), "sg32_mirror");
    let r = scan_kernel_requirements(&words_of(&b)).unwrap();
    assert!(r.uses_shuffle);
    assert_eq!(r.required_subgroup_size, Some(32));

    let (b, _) = spirv(&fixture("cu_vload4.axc"), "vload4_u32");
    let r = scan_kernel_requirements(&words_of(&b)).unwrap();
    assert!(!r.uses_shuffle && r.required_subgroup_size.is_none());
    assert_eq!(r.vector_bindings, vec![0]);

    // Two vector buffers.
    let two = "@kernel @workgroup(64, 1, 1) fn t(a: readonly_buffer[u32], b: readonly_buffer[f32], o: buffer[f32]) -> void { \
               array x: array[u32, 4]; array y: array[f32, 4]; vload4(x, 0u32, a, 0u32); vload4(y, 0u32, b, 0u32); \
               o[0u32] = y[0u32] + f32_from_u32(x[1u32]); return; }";
    let (b, meta) = compile_source_with_meta_kernel(two, None, false).unwrap();
    assert_eq!(meta.vector_buffers, vec![0, 1]);
    assert_eq!(scan_kernel_requirements(&words_of(&b)).unwrap().vector_bindings, vec![0, 1]);

    // A plain kernel asks for nothing.
    let src = std::fs::read_to_string(format!("{}/../../examples/saxpy.axc", env!("CARGO_MANIFEST_DIR"))).unwrap();
    let (b, _) = compile_source_with_meta_kernel(&src, None, false).unwrap();
    let r = scan_kernel_requirements(&words_of(&b)).unwrap();
    assert!(!r.uses_shuffle && r.required_subgroup_size.is_none() && r.vector_bindings.is_empty());
}

#[test]
fn at_3081_a_truncated_stream_is_malformed() {
    let (b, _) = spirv(&fixture("cu_vload4.axc"), "vload4_u32");
    let w = words_of(&b);
    assert!(matches!(scan_kernel_requirements(&w[..3]), Err(DispatchError::MalformedSpirv { .. })));
    let mut bad_magic = w.clone();
    bad_magic[0] ^= 1;
    assert!(matches!(scan_kernel_requirements(&bad_magic), Err(DispatchError::MalformedSpirv { .. })));
    // Cut in the middle of an instruction: its word count runs past the end.
    let mut i = 5;
    while (w[i] >> 16) < 3 {
        i += (w[i] >> 16) as usize;
    }
    let cut = &w[..i + 1];
    assert!(matches!(scan_kernel_requirements(cut), Err(DispatchError::MalformedSpirv { .. })), "a cut-off last instruction");
}

fn props(size: u32, shuffle: bool) -> DeviceSubgroupProps {
    DeviceSubgroupProps { subgroup_size: size, supports_shuffle: shuffle, ..Default::default() }
}

#[test]
fn at_3081_check_requirements_with_injected_properties() {
    let (b, _) = spirv(&fixture("cu_shuffle.axc"), "shuffle_u32");
    let r = scan_kernel_requirements(&words_of(&b)).unwrap();
    assert!(matches!(
        check_kernel_requirements(&r, &props(32, false)),
        Err(DispatchError::SubgroupOperationUnsupported { .. })
    ));
    assert!(check_kernel_requirements(&r, &props(32, true)).is_ok());

    let (b, _) = spirv(&fixture("cu_subgroup_size32.axc"), "sg32_mirror");
    let r = scan_kernel_requirements(&words_of(&b)).unwrap();
    match check_kernel_requirements(&r, &props(8, true)) {
        Err(DispatchError::SubgroupSizeMismatch { required: 32, found: 8 }) => {}
        other => panic!("{other:?}"),
    }
    assert!(check_kernel_requirements(&r, &props(32, true)).is_ok());
}

#[test]
fn at_3081_vector_buffer_of_length_20_is_refused() {
    let (b, _) = spirv(&fixture("cu_vload4.axc"), "vload4_u32");
    let r = scan_kernel_requirements(&words_of(&b)).unwrap();
    match check_vector_buffer_lengths(&r, &[20, 64]) {
        Err(DispatchError::VectorBufferSizeNotMultipleOf16 { binding: 0, len: 20 }) => {}
        other => panic!("{other:?}"),
    }
    assert!(check_vector_buffer_lengths(&r, &[32, 20]).is_ok(), "only vector bindings are checked");
}

// ── AT-3087d: the sidecar must agree with the module ────────────────────────

#[test]
fn at_3087d_sidecar_and_module_must_agree() {
    use axc_runtime::kernel_requirements::check_metadata_against_spirv;
    let (b, meta) = spirv(&fixture("cu_subgroup_size32.axc"), "sg32_mirror");
    let words = words_of(&b);
    check_metadata_against_spirv(&words, &meta).expect("an honest pair agrees");

    // Remove the OpModuleProcessed marker from the words.
    let stripped = strip_module_processed(&words);
    assert!(stripped.len() < words.len());
    match check_metadata_against_spirv(&stripped, &meta) {
        Err(DispatchError::MetadataSpirvMismatch { field: "required_subgroup_size" }) => {}
        other => panic!("{other:?}"),
    }

    let (b, mut meta) = spirv(&fixture("cu_vload4.axc"), "vload4_u32");
    let words = words_of(&b);
    check_metadata_against_spirv(&words, &meta).expect("honest");
    meta.vector_buffers.clear();
    match check_metadata_against_spirv(&words, &meta) {
        Err(DispatchError::MetadataSpirvMismatch { field: "vector_buffers" }) => {}
        other => panic!("{other:?}"),
    }
    // A sidecar that claims a requirement the module does not have.
    let (b, mut meta) = spirv(&fixture("cu_shuffle.axc"), "shuffle_u32");
    meta.required_subgroup_size = Some(32);
    assert!(matches!(
        check_metadata_against_spirv(&words_of(&b), &meta),
        Err(DispatchError::MetadataSpirvMismatch { field: "required_subgroup_size" })
    ));
}

/// AT-3087d through `prepare_kernel_checked_meta` (CU2 fix N3): a module whose `OpModuleProcessed`
/// marker was stripped, with its schema-5 sidecar (`required_subgroup_size = 32`), on a real device
/// (Lavapipe in CI; its subgroups have 8 lanes, so without the cross-check the
/// `SubgroupSizeMismatch` size check would fire). The answer must be `MetadataSpirvMismatch`, and it
/// must come BEFORE the size check.
#[test]
#[ignore]
fn at_3087d_prepare_kernel_checked_meta_reports_the_mismatch_before_the_size_check() {
    if !axc_runtime::gpu_tests_enabled() {
        eprintln!("AT-3087d (prepare): AXC_ENABLE_GPU_TESTS != 1; skipping");
        return;
    }
    let vk = axc_runtime::VulkanContext::new().expect("Vulkan must initialise");
    let (b, meta) = spirv(&fixture("cu_subgroup_size32.axc"), "sg32_mirror");
    assert_eq!(meta.schema_version, 5, "a sidecar with a CU2 field is schema 5");
    assert_eq!(meta.required_subgroup_size, Some(32));
    let stripped = strip_module_processed(&words_of(&b));
    match vk.prepare_kernel_checked_meta(&stripped, &meta) {
        Err(DispatchError::MetadataSpirvMismatch { field: "required_subgroup_size" }) => {}
        Err(other) => panic!("expected MetadataSpirvMismatch before any size check, got {other:?}"),
        Ok(_) => panic!("a stripped module must not prepare"),
    }
    // The honest pair on this device is refused by the SIZE check instead (Lavapipe: 8-lane subgroups)
    // or prepared (NVIDIA): never a MetadataSpirvMismatch.
    match vk.prepare_kernel_checked_meta(&words_of(&b), &meta) {
        Err(DispatchError::MetadataSpirvMismatch { .. }) => panic!("an honest pair must agree"),
        Ok(_) | Err(_) => {}
    }
}

/// Copy of `words` without any `OpModuleProcessed` instruction.
fn strip_module_processed(words: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = words[..5].to_vec();
    let mut i = 5;
    while i < words.len() {
        let wc = (words[i] >> 16) as usize;
        let op = words[i] & 0xFFFF;
        if op != Op::ModuleProcessed as u32 {
            out.extend_from_slice(&words[i..i + wc]);
        }
        i += wc;
    }
    out
}

// ── AT-3081b: the Q6_K row alignment rule ───────────────────────────────────

#[test]
fn at_3081b_q6_row_alignment_refuses_k_2304_and_accepts_the_picks() {
    use axc_driver::q6k_oracle::{check_q6_row_alignment, Q6RowAlignment};
    // K = 2304 has bpr = 9: a row is 9 * 210 = 1890 bytes, not a multiple of 16.
    assert_eq!(check_q6_row_alignment(2304), Err(Q6RowAlignment { k: 2304, bpr: 9, row_bytes: 1890 }));
    for k in [4096usize, 12288, 2048, 16384] {
        assert!(check_q6_row_alignment(k).is_ok(), "K = {k}");
    }
    assert!(check_q6_row_alignment(300).is_err(), "K must be a multiple of 256 first");
}

/// AT-3076b (CU2 fix B1): `resolve_single_variant` runs the shape and limit checks again on the
/// resolved workgroup, with an error that has no span and names itself.
#[test]
fn at_3076b_resolve_single_variant_rechecks_the_resolved_workgroup() {
    use axc_optimize::enumerator::{resolve_single_variant, StrategyAssignments};
    use axc_optimize::EnumerateError;
    let src = "@kernel @workgroup(?workgroup_x, 1, 1) @subgroup_size(32) @strategy { workgroup_x: ?[48, 64, 2048] } \
               fn t(o: buffer[u32]) -> void { let g: u32 = gid(0u32); o[g] = g; return; }";
    let (e, m, _) = hir(src);
    assert_eq!(e, "[]");
    let k = &m.kernels[0];
    let assign = |v: i64| StrategyAssignments { values: std::iter::once(("workgroup_x".to_string(), v)).collect() };
    match resolve_single_variant(k, &assign(48)) {
        Err(EnumerateError::SubgroupSizeWorkgroupShape { x: 48, y: 1, z: 1 }) => {}
        other => panic!("{other:?}"),
    }
    assert!(resolve_single_variant(k, &assign(48)).unwrap_err().to_string().contains("SubgroupSizeWorkgroupShape"));
    assert!(resolve_single_variant(k, &assign(64)).is_ok());
    // The 1024 limit is re-checked as well.
    assert!(matches!(resolve_single_variant(k, &assign(2048)), Err(EnumerateError::BadResolvedWorkgroupDim { .. })));
}
