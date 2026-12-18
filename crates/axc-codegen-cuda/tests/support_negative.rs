//! CU1a: what the CUDA backend rejects, and what it must keep accepting.
//!
//! AT-3043 (coopmat), AT-3044a-m (uniformity), AT-3046 (positive uniformity), AT-3047
//! (return in a loop), AT-3048 (partial warp), AT-3049 (shared arena), AT-3050 (names),
//! AT-3052 (f16) and AT-3053 (several problems at once). Every test parses real source and
//! runs the real analyses; nothing is mocked.

mod common;

use axc_codegen_cuda::{check_cuda_support, emit_cuda, CudaCodegenError, CudaCodegenOptions, CudaUnsupported};
use axc_hir::{
    analyze_uniformity, LimitKind, NonUniformReason, SubgroupFacts, UniformitySite,
};
use common::{example, fixture, kernel, module_of};

fn support(src: &str, name: &str) -> Vec<CudaUnsupported> {
    check_cuda_support(&kernel(src, name))
}

/// The (site, reason) of every `NonUniform` diagnostic.
fn nonuniform(v: &[CudaUnsupported]) -> Vec<(UniformitySite, NonUniformReason)> {
    v.iter()
        .filter_map(|u| match u {
            CudaUnsupported::NonUniform { site, reason, .. } => Some((*site, *reason)),
            _ => None,
        })
        .collect()
}

fn reasons(v: &[CudaUnsupported]) -> Vec<NonUniformReason> {
    nonuniform(v).into_iter().map(|(_, r)| r).collect()
}

fn only_reason(name: &str, want: NonUniformReason) {
    let src = fixture("cu_uniformity_negative.axc");
    let got = support(&src, name);
    assert_eq!(reasons(&got), vec![want], "{name}: {got:?}");
}

// ── AT-3043 ─────────────────────────────────────────────────────────────────

fn coopmat_builtins(src: &str, name: &str) -> Vec<&'static str> {
    support(src, name)
        .into_iter()
        .filter_map(|u| match u {
            CudaUnsupported::CooperativeMatrix { builtin, .. } => Some(builtin),
            _ => None,
        })
        .collect()
}

#[test]
fn at_3043_coopmat_khr_ops_are_rejected() {
    let got = coopmat_builtins(&example("matmul_tile.axc"), "matmul_tile");
    assert!(got.contains(&"@cooperative_matrix"), "{got:?}");
    assert!(got.contains(&"coopmat_mul_add"), "{got:?}");
    assert!(got.contains(&"coopmat_store"), "{got:?}");
}

#[test]
fn at_3043_coopmat_flash_attention_is_rejected() {
    let got = coopmat_builtins(&example("flash_attention_coopmat.axc"), "flash_attention_coopmat");
    assert!(!got.is_empty(), "{got:?}");
}

#[test]
fn at_3043_coopmat_accumulator_loop_is_rejected() {
    let got = coopmat_builtins(&example("opphi_coopmat_accumulate.axc"), "opphi_coopmat_accumulate");
    assert!(got.contains(&"coopmat_mul_add"), "{got:?}");
}

#[test]
fn at_3043_coopmat_dequant_is_rejected() {
    let got = coopmat_builtins(&example("q4km_dequant_matmul_coopmat.axc"), "q4km_dequant_matmul_coopmat");
    assert!(got.contains(&"coopmat_mul_add"), "{got:?}");
}

#[test]
fn at_3043_coopmat2_decode_and_tensor_loads_are_rejected() {
    let got = coopmat_builtins(&example("q4km_matmul_cm2.axc"), "q4km_matmul_cm2");
    assert!(got.contains(&"@decode function"), "{got:?}");
    assert!(got.contains(&"coopmat_load_decode"), "{got:?}");
}

#[test]
fn at_3043_bare_cooperative_matrix_flag_is_rejected() {
    let got = coopmat_builtins(&fixture("cu_coopmat_flag.axc"), "coopmat_flag_only");
    assert_eq!(got, vec!["@cooperative_matrix"]);
}

#[test]
fn at_3043_emit_cuda_fails_with_the_diagnostics_and_no_text() {
    let m = module_of(&example("matmul_tile.axc"), "matmul_tile");
    match emit_cuda(&m, &CudaCodegenOptions::default()) {
        Err(CudaCodegenError::Unsupported(v)) => {
            assert!(v.iter().any(|u| matches!(u, CudaUnsupported::CooperativeMatrix { .. })));
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

// ── AT-3044a-h ──────────────────────────────────────────────────────────────

#[test]
fn at_3044a_collective_in_if() {
    only_reason("at3044a", NonUniformReason::InsideIf);
}

#[test]
fn at_3044b_collective_in_while() {
    only_reason("at3044b", NonUniformReason::InsideWhile);
}

#[test]
fn at_3044c_collective_in_short_circuit_rhs() {
    only_reason("at3044c", NonUniformReason::InShortCircuitRhs);
    // The same source through its own fixture file (the reviewer's sc.axc).
    let got = support(&fixture("cu_short_circuit.axc"), "short_circuit_overshoot");
    assert_eq!(reasons(&got), vec![NonUniformReason::InShortCircuitRhs], "{got:?}");
}

#[test]
fn at_3044d_collective_after_conditional_return() {
    only_reason("at3044d", NonUniformReason::AfterConditionalReturn);
}

#[test]
fn at_3044e_collective_in_for_with_varying_bound() {
    only_reason("at3044e", NonUniformReason::InLoopWithNonUniformBound);
}

#[test]
fn at_3044f_collective_in_loop_with_conditional_break() {
    only_reason("at3044f", NonUniformReason::InLoopWithConditionalBreakOrContinue);
}

#[test]
fn at_3044g_barrier_in_while_with_varying_condition() {
    let src = fixture("cu_uniformity_negative.axc");
    let got = support(&src, "at3044g");
    assert_eq!(nonuniform(&got), vec![(UniformitySite::Barrier, NonUniformReason::InsideWhile)], "{got:?}");
}

#[test]
fn at_3044h_barrier_in_for_bounded_by_a_warp_value() {
    let src = fixture("cu_uniformity_negative.axc");
    let got = support(&src, "at3044h");
    assert_eq!(
        nonuniform(&got),
        vec![(UniformitySite::Barrier, NonUniformReason::InLoopWithNonUniformBound)],
        "{got:?}"
    );
}

// ── AT-3044i-m ──────────────────────────────────────────────────────────────

#[test]
fn at_3044i_loop_condition_after_conditional_break() {
    only_reason("at3044i", NonUniformReason::InLoopConditionAfterConditionalBreakOrContinue);
}

#[test]
fn at_3044j_loop_condition_after_divergent_exit() {
    only_reason("at3044j", NonUniformReason::InLoopConditionAfterDivergentExit);
}

#[test]
fn at_3044k_loop_condition_after_conditional_continue() {
    only_reason("at3044k", NonUniformReason::InLoopConditionAfterConditionalBreakOrContinue);
}

#[test]
fn at_3044l_loop_condition_after_conditional_return_and_the_limit() {
    let src = fixture("cu_uniformity_negative.axc");
    let got = support(&src, "at3044l");
    assert_eq!(reasons(&got), vec![NonUniformReason::InLoopConditionAfterConditionalReturn], "{got:?}");
    // The return inside the loop is a codegen limit as well, and both are reported.
    let limits: Vec<LimitKind> = got
        .iter()
        .filter_map(|u| match u {
            CudaUnsupported::Limit(l) => Some(l.kind()),
            _ => None,
        })
        .collect();
    assert_eq!(limits, vec![LimitKind::ReturnInsideLoop], "{got:?}");
}

#[test]
fn at_3044m_lane_index_arithmetic_is_not_a_warp_form() {
    // CU1a form: a collective stands in for the design's shuffle, and the CUDA facts stand in
    // for `@subgroup_size(32)` (neither exists before CU2). See the fixture's comment.
    only_reason("at3044m", NonUniformReason::InLoopWithNonUniformBound);
    only_reason("at3044m_mod48", NonUniformReason::InLoopWithNonUniformBound);
}

#[test]
fn at_3044m_warp_forms_need_the_32_lane_facts() {
    // The accepted forms of AT-3046 are Varying when the target promises nothing.
    let src = fixture("cu_uniformity_positive.axc");
    let k = kernel(&src, "pos_form_a_let");
    assert!(analyze_uniformity(&k, SubgroupFacts::CUDA).is_empty());
    assert!(
        !analyze_uniformity(&k, SubgroupFacts::SPIRV_UNKNOWN).is_empty(),
        "without facts the warp-index rule must not apply"
    );
}

#[test]
fn at_3044n_workgroup_index_rule_needs_a_power_of_two_workgroup() {
    only_reason("at3044n", NonUniformReason::AfterConditionalReturn);
    let src = fixture("cu_uniformity_negative.axc");
    let got = support(&src, "at3044n");
    assert_eq!(nonuniform(&got), vec![(UniformitySite::Barrier, NonUniformReason::AfterConditionalReturn)], "{got:?}");
    // The same shape with X = 64 is accepted.
    let pos = fixture("cu_uniformity_positive.axc");
    assert!(support(&pos, "pos_block_index_pow2").is_empty());
}

#[test]
fn at_3044o_each_subgroup_fact_is_needed_on_its_own() {
    // `pos_form_a_let` is accepted only through the warp-index rule, which needs both a
    // 32-lane subgroup and a linear lane order.
    let src = fixture("cu_uniformity_positive.axc");
    let k = kernel(&src, "pos_form_a_let");
    let facts = |size, linear| SubgroupFacts { size, linear };
    assert!(analyze_uniformity(&k, facts(Some(32), true)).is_empty(), "32 + linear accepts");
    assert!(!analyze_uniformity(&k, facts(Some(16), true)).is_empty(), "16 lanes must reject");
    assert!(!analyze_uniformity(&k, facts(Some(32), false)).is_empty(), "non-linear must reject");
    assert!(!analyze_uniformity(&k, facts(None, true)).is_empty(), "unknown size must reject");
}

// ── AT-3044c / 3044i: the message is prose, not the variant name ────────────

#[test]
fn at_3044c_message_is_prose() {
    let got = support(&fixture("cu_short_circuit.axc"), "short_circuit_overshoot");
    let msg = got[0].to_string();
    assert!(msg.contains("inside the right-hand side of `and`/`or`, which only some lanes evaluate"), "{msg}");
    assert!(!msg.contains("InShortCircuitRhs"), "{msg}");
}

#[test]
fn at_3044i_message_is_prose() {
    let src = fixture("cu_uniformity_negative.axc");
    let got = support(&src, "at3044i");
    let msg = got[0].to_string();
    assert!(msg.contains("some lanes `break` or `continue` early") || msg.contains("after some lanes left the loop"), "{msg}");
    assert!(!msg.contains("InLoopCondition"), "{msg}");
}

// ── AT-3046 (positive) ──────────────────────────────────────────────────────

#[test]
fn at_3046_positive_fixtures_are_accepted_on_cuda() {
    let src = fixture("cu_uniformity_positive.axc");
    for name in [
        "pos_for_param_bound",
        "pos_after_uniform_return",
        "pos_while_uniform_counter",
        "pos_collective_in_while_cond",
        "pos_while_cond_warp_break",
        "pos_form_c",
        "pos_form_a_let",
        "pos_form_d",
    ] {
        let got = support(&src, name);
        assert!(got.is_empty(), "{name} must be accepted: {got:?}");
    }
}

#[test]
fn at_3046_facts_free_positives_are_accepted_on_both_targets() {
    // The cases that do not rely on the warp-index rule need no `@subgroup_size` facts.
    let src = fixture("cu_uniformity_positive.axc");
    for name in [
        "pos_for_param_bound",
        "pos_after_uniform_return",
        "pos_while_uniform_counter",
        "pos_collective_in_while_cond",
    ] {
        let k = kernel(&src, name);
        assert!(analyze_uniformity(&k, SubgroupFacts::SPIRV_UNKNOWN).is_empty(), "{name} on SPIR-V");
        assert!(analyze_uniformity(&k, SubgroupFacts::CUDA).is_empty(), "{name} on CUDA");
    }
}

#[test]
fn at_3046_e0_matvec_is_accepted_on_both_targets() {
    let src = example("q4k_matvec_warp.axc");
    let k = kernel(&src, "q4k_matvec_warp");
    assert!(check_cuda_support(&k).is_empty());
    assert!(analyze_uniformity(&k, SubgroupFacts::SPIRV_UNKNOWN).is_empty());
}

#[test]
fn at_3046_two_pass_reduce_is_accepted_on_both_targets() {
    let mut a = std::collections::BTreeMap::new();
    a.insert("WG".to_owned(), 64_i64);
    let src = axc_driver::substitute_strategy_holes(&example("two_pass_reduce.axc"), &a);
    for name in ["partial_reduce", "final_reduce"] {
        let k = kernel(&src, name);
        assert!(check_cuda_support(&k).is_empty(), "{name}");
        assert!(analyze_uniformity(&k, SubgroupFacts::SPIRV_UNKNOWN).is_empty(), "{name}");
    }
}

#[test]
fn at_3046_every_existing_non_coopmat_example_is_accepted() {
    // The hole-free, non-coopmat examples that compiled before CU1a still compile for CUDA.
    for file in [
        "empty_kernel", "saxpy", "vector_add", "vector_axpy", "reduction", "subgroup_reduce",
        "shared_reduce", "local_histogram", "gid_demo", "scalar_demo", "workgroup_barrier_demo",
        "q4_0_dequant_matvec", "q4km_dequant_matvec", "flash_attention", "flash_attention_exp",
        "tiled_attention", "local_id_probe", "matmul_f32_tiled",
    ] {
        let src = example(&format!("{file}.axc"));
        for k in common::lower(&src).kernels {
            let got = check_cuda_support(&k);
            assert!(got.is_empty(), "{file}/{}: {got:?}", k.name);
        }
    }
}

// ── AT-3047 ─────────────────────────────────────────────────────────────────

const RETURN_IN_LOOP: &str = "@kernel @workgroup(32,1,1) fn ril(n: u32, x: buffer[f32]) -> void { let mut i: u32 = 0u32; while i < n { if i == 3u32 { return; } i = i + 1u32; } return; }";

#[test]
fn at_3047_return_inside_loop_is_a_limit_on_cuda() {
    let got = support(RETURN_IN_LOOP, "ril");
    assert_eq!(got.len(), 1, "{got:?}");
    match &got[0] {
        CudaUnsupported::Limit(l) => assert_eq!(l.kind(), LimitKind::ReturnInsideLoop),
        other => panic!("expected Limit, got {other:?}"),
    }
}

// ── AT-3048 ─────────────────────────────────────────────────────────────────

#[test]
fn at_3048_partial_warp_with_collective_is_rejected() {
    let src = fixture("cu_partial_warp.axc");
    let got = support(&src, "partial_with_collective");
    assert_eq!(reasons(&got), vec![NonUniformReason::PartialWarp], "{got:?}");
}

#[test]
fn at_3048_partial_warp_without_collective_compiles() {
    let src = fixture("cu_partial_warp.axc");
    assert!(support(&src, "partial_without_collective").is_empty());
    assert!(emit_cuda(&module_of(&src, "partial_without_collective"), &CudaCodegenOptions::default()).is_ok());
}

// ── AT-3049 ─────────────────────────────────────────────────────────────────

fn arena_bytes(got: &[CudaUnsupported]) -> Vec<u32> {
    got.iter()
        .filter_map(|u| match u {
            CudaUnsupported::SharedMemoryExceedsStaticLimit { bytes, limit } => {
                assert_eq!(*limit, 49_152);
                Some(*bytes)
            }
            _ => None,
        })
        .collect()
}

#[test]
fn at_3049_arena_of_four_u8_arrays_is_49200() {
    let src = fixture("cu_shared_arena.axc");
    assert_eq!(arena_bytes(&support(&src, "arena_four")), vec![49_200]);
}

#[test]
fn at_3049_one_array_of_exactly_48_kib_compiles_with_that_meta() {
    let src = fixture("cu_shared_arena.axc");
    assert!(support(&src, "arena_exact").is_empty());
    let art = emit_cuda(&module_of(&src, "arena_exact"), &CudaCodegenOptions::default()).expect("emits");
    assert_eq!(art.meta.shared_memory_bytes, 49_152);
    assert!(art.source.contains("axc_smem[49152]"), "{}", art.source);
}

#[test]
fn at_3049_one_plus_49151_is_49168_and_rejected() {
    let src = fixture("cu_shared_arena.axc");
    assert_eq!(arena_bytes(&support(&src, "arena_split")), vec![49_168]);
}

// ── AT-3050 ─────────────────────────────────────────────────────────────────

#[test]
fn at_3050_colliding_kernel_and_local_names_compile() {
    let src = fixture("cu_names.axc");
    let module = common::lower(&src);
    assert_eq!(module.kernels.len(), 4);
    for k in &module.kernels {
        let one = axc_hir::HirModule { kernels: vec![k.clone()] };
        let art = emit_cuda(&one, &CudaCodegenOptions::default()).unwrap_or_else(|e| panic!("{}: {e}", k.name));
        assert_eq!(art.meta.entry_point, format!("axk_{}", k.name));
        assert!(art.source.contains(&format!("axk_{}(", k.name)), "{}", art.source);
    }
    let expf = emit_cuda(&module_of(&src, "expf"), &CudaCodegenOptions::default()).expect("emits");
    assert!(expf.source.contains("b0_int") || expf.source.contains("_int"), "{}", expf.source);
}

// ── AT-3052 ─────────────────────────────────────────────────────────────────

#[test]
fn at_3052_f16_multiplication_is_rejected() {
    let src = fixture("cu_f16.axc");
    let got = support(&src, "f16_mul");
    assert_eq!(got.len(), 1, "{got:?}");
    assert!(matches!(got[0], CudaUnsupported::F16ArithmeticNotYetSupported { .. }), "{got:?}");
}

#[test]
fn at_3052_f16_storage_params_lets_copies_and_conversions_compile() {
    let src = fixture("cu_f16.axc");
    assert!(support(&src, "f16_storage_ok").is_empty());
    let art = emit_cuda(&module_of(&src, "f16_storage_ok"), &CudaCodegenOptions::default()).expect("emits");
    assert!(art.source.contains("struct axc_f16"));
    assert!(art.source.contains("cvt.f32.f16") && art.source.contains("cvt.rn.f16.f32"));
    // `let a: f16 = 0.5;` is the bit pattern 0x3800.
    assert!(art.source.contains("axc_f16{0x3800u}"), "{}", art.source);
}

// ── fix item 5: `uses_warp_collectives` means a `__*_sync` intrinsic is emitted ──

#[test]
fn at_3040_uses_warp_collectives_is_false_for_elect_only_kernels() {
    let elect = "@kernel @workgroup(32,1,1) fn el(x: buffer[u32]) -> void { let g: u32 = gid(0u32); if subgroup_elect() { x[g] = 1u32; } return; }";
    let art = emit_cuda(&module_of(elect, "el"), &CudaCodegenOptions::default()).expect("emits");
    assert!(!art.meta.uses_warp_collectives);
    assert!(!art.source.contains("__reduce") && !art.source.contains("_sync(0xffffffffu"), "{}", art.source);
    let red = "@kernel @workgroup(32,1,1) fn rd(x: buffer[u32]) -> void { let g: u32 = gid(0u32); x[g] = subgroup_reduce_add(x[g]); return; }";
    let art = emit_cuda(&module_of(red, "rd"), &CudaCodegenOptions::default()).expect("emits");
    assert!(art.meta.uses_warp_collectives);
}

// ── AT-3053 ─────────────────────────────────────────────────────────────────

#[test]
fn at_3053_three_unsupported_constructs_give_three_diagnostics() {
    let src = fixture("cu_three_unsupported.axc");
    let got = support(&src, "three_problems");
    assert_eq!(got.len(), 3, "{got:?}");
    assert!(got.iter().any(|u| matches!(u, CudaUnsupported::F16ArithmeticNotYetSupported { .. })));
    assert!(got.iter().any(|u| matches!(u, CudaUnsupported::NonUniform { reason: NonUniformReason::InsideIf, .. })));
    assert!(got.iter().any(|u| matches!(u, CudaUnsupported::Limit(_))));
    // `emit_cuda` carries all three in one error.
    match emit_cuda(&module_of(&src, "three_problems"), &CudaCodegenOptions::default()) {
        Err(CudaCodegenError::Unsupported(v)) => assert_eq!(v.len(), 3),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}
