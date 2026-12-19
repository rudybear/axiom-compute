//! CU1a goldens (AT-3041) and the emission-rule greps (AT-3054).
//!
//! A golden is the exact `.cu` text for one kernel. Run with `AXC_UPDATE_GOLDENS=1` to rewrite
//! them after an intended change, and review the diff: the goldens are the specification of
//! the emitted code.

mod common;

use axc_codegen_cuda::{emit_cuda, CudaCodegenOptions, CudaKernelArtifact};
use common::{example, fixture, lower};

fn golden_dir() -> String {
    format!("{}/tests/golden", env!("CARGO_MANIFEST_DIR"))
}

/// Emit every kernel of `src` (each as its own one-kernel module), in source order.
fn emit_all(src: &str) -> Vec<(String, CudaKernelArtifact)> {
    lower(src)
        .kernels
        .into_iter()
        .map(|k| {
            let name = k.name.clone();
            let m = axc_hir::HirModule { kernels: vec![k] };
            let art = emit_cuda(&m, &CudaCodegenOptions::default()).unwrap_or_else(|e| panic!("{name}: {e}"));
            (name, art)
        })
        .collect()
}

fn check_golden(file: &str, text: &str) {
    let path = format!("{}/{file}.cu", golden_dir());
    if std::env::var("AXC_UPDATE_GOLDENS").as_deref() == Ok("1") {
        std::fs::write(&path, text).unwrap_or_else(|e| panic!("cannot write {path}: {e}"));
        return;
    }
    let want = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("missing golden {path} ({e}); run with AXC_UPDATE_GOLDENS=1"));
    assert_eq!(text, want, "golden {file}.cu differs; rerun with AXC_UPDATE_GOLDENS=1 if the change is intended");
}

fn golden_of_example(example_file: &str, stem: &str, src: &str) {
    let all = emit_all(src);
    assert!(!all.is_empty(), "{example_file} has no kernels");
    for (name, art) in &all {
        let file = if all.len() == 1 { stem.to_owned() } else { format!("{stem}.{name}") };
        check_golden(&file, &art.source);
        // Emission is deterministic: the same input twice gives the same bytes.
        let again = emit_all(src);
        let twin = again.iter().find(|(n, _)| n == name).map(|(_, a)| a);
        assert_eq!(twin, Some(art), "{name}: emission is not deterministic");
    }
}

#[test]
fn at_3041_golden_saxpy() {
    golden_of_example("saxpy.axc", "saxpy", &example("saxpy.axc"));
}

#[test]
fn at_3041_golden_vector_add() {
    golden_of_example("vector_add.axc", "vector_add", &example("vector_add.axc"));
}

#[test]
fn at_3041_golden_subgroup_reduce() {
    golden_of_example("subgroup_reduce.axc", "subgroup_reduce", &example("subgroup_reduce.axc"));
}

#[test]
fn at_3041_golden_shared_reduce() {
    golden_of_example("shared_reduce.axc", "shared_reduce", &example("shared_reduce.axc"));
}

#[test]
fn at_3041_golden_local_histogram() {
    golden_of_example("local_histogram.axc", "local_histogram", &example("local_histogram.axc"));
}

#[test]
fn at_3041_golden_two_pass_reduce_with_holes_substituted() {
    let mut a = std::collections::BTreeMap::new();
    a.insert("WG".to_owned(), 64_i64);
    let src = axc_driver::substitute_strategy_holes(&example("two_pass_reduce.axc"), &a);
    golden_of_example("two_pass_reduce.axc", "two_pass_reduce", &src);
}

#[test]
fn at_3041_golden_q4k_matvec_warp() {
    golden_of_example("q4k_matvec_warp.axc", "q4k_matvec_warp", &example("q4k_matvec_warp.axc"));
}

// ── AT-3082: vload4 (uint4 / int4 / float4) and shuffle ─────────────────────

#[test]
fn at_3082_golden_vload4_fixture() {
    golden_of_example("cu_vload4.axc", "cu_vload4", &fixture("cu_vload4.axc"));
}

#[test]
fn at_3082_golden_shuffle_fixture() {
    golden_of_example("cu_shuffle.axc", "cu_shuffle", &fixture("cu_shuffle.axc"));
}

#[test]
fn at_3082_golden_subgroup_size_32_fixture() {
    golden_of_example("cu_subgroup_size32.axc", "cu_subgroup_size32", &fixture("cu_subgroup_size32.axc"));
}

#[test]
fn at_3110_golden_sqrt_fixture() {
    golden_of_example("cu_sqrt.axc", "cu_sqrt", &fixture("cu_sqrt.axc"));
}

#[test]
fn at_3110_sqrt_and_inverse_sqrt_emit_sqrtf_and_rsqrtf() {
    let all = emit_all(&fixture("cu_sqrt.axc"));
    let text = |n: &str| all.iter().find(|(k, _)| k == n).unwrap().1.source.clone();
    assert!(text("sqrt_probe").contains("sqrtf(") && !text("sqrt_probe").contains("rsqrtf("), "sqrt -> sqrtf only");
    assert!(text("inverse_sqrt_probe").contains("rsqrtf("), "inverse_sqrt -> rsqrtf");
    let rms = text("rms_scale");
    assert!(rms.contains("= rsqrtf(") && rms.contains("= sqrtf("), "rms_scale uses both: {rms}");
}

#[test]
fn at_3082_vload4_and_shuffle_emission_rules() {
    let all = emit_all(&fixture("cu_vload4.axc"));
    let text = |n: &str| all.iter().find(|(k, _)| k == n).unwrap().1.source.clone();
    assert!(text("vload4_u32").contains("const uint4 axc_v = reinterpret_cast<const uint4*>("), "uint4");
    assert!(text("vload4_i32").contains("const int4 axc_v = reinterpret_cast<const int4*>("), "int4");
    assert!(text("vload4_f32").contains("const float4 axc_v = reinterpret_cast<const float4*>("), "float4");
    let shuf = emit_all(&fixture("cu_shuffle.axc"));
    let s = &shuf.iter().find(|(k, _)| k == "shuffle_u32").unwrap().1.source;
    assert!(s.contains("__shfl_sync(0xffffffffu,") && s.contains("__shfl_xor_sync(0xffffffffu,"), "full-mask shuffles");
    assert!(shuf.iter().all(|(_, a)| a.meta.uses_warp_collectives), "a shuffle counts as a warp collective");
}

#[test]
fn at_3041_goldens_are_self_contained() {
    // No `#include`, and the entry symbol is the mangled one: both are what NVRTC needs.
    for file in std::fs::read_dir(golden_dir()).expect("golden dir") {
        let p = file.expect("entry").path();
        if p.extension().and_then(|e| e.to_str()) != Some("cu") {
            continue;
        }
        let t = std::fs::read_to_string(&p).expect("read golden");
        assert!(!t.lines().any(|l| l.trim_start().starts_with("#include")), "{p:?}");
        assert!(t.contains("extern \"C\" __global__ void __launch_bounds__("), "{p:?}");
        assert!(t.contains(" axk_"), "{p:?}");
    }
}

#[test]
fn at_3041_meta_describes_the_emitted_kernel() {
    let (_, art) = emit_all(&example("saxpy.axc")).remove(0);
    let m = &art.meta;
    assert_eq!(m.schema_version, 1001);
    assert_eq!(m.entry_point, "axk_saxpy");
    assert_eq!(m.kernel_name, "saxpy");
    assert_eq!(m.workgroup_size, [64, 1, 1]);
    assert_eq!(m.min_compute_capability, (8, 0));
    assert!(!m.uses_warp_collectives);
    assert_eq!(m.shared_memory_bytes, 0);
    assert_eq!(m.binding_plan.push_constant_total_bytes, 8);
    assert_eq!(m.param_order.len(), 4);
    assert_eq!(m.source_hash, xxhash_of(&art.source));
    // The sidecar round-trips through JSON.
    let json = m.to_json_pretty().expect("json");
    let back: axc_codegen_cuda::CudaKernelMeta = serde_json::from_str(&json).expect("parse");
    // Spans are not serialised, so compare the JSON itself.
    assert_eq!(back.to_json_pretty().expect("json"), json);
    assert_eq!(back.entry_point, m.entry_point);
}

fn xxhash_of(s: &str) -> u64 {
    xxhash_rust::xxh3::xxh3_64(s.as_bytes())
}

// ── AT-3054: the emission rules are visible in the output ───────────────────

fn emission_rules_source() -> String {
    let (_, art) = emit_all(&fixture("cu_emission_rules.axc")).remove(0);
    art.source
}

#[test]
fn at_3054_signed_add_goes_through_unsigned() {
    let s = emission_rules_source();
    assert!(s.contains("((int)((unsigned)p0_a + (unsigned)p1_b))"), "{s}");
}

#[test]
fn at_3054_non_literal_shift_is_guarded_on_the_amount() {
    let s = emission_rules_source();
    assert!(s.contains("axc_shl<int>(p0_a, p2_n)"), "{s}");
    // The guard the helper applies is the one design section 5.1 specifies.
    assert!(s.contains("((U)n < (U)(sizeof(T) * 8)) ? (T)((U)x << (unsigned)n) : (T)0"), "{s}");
}

#[test]
fn at_3054_signed_remainder_by_literal_minus_one_is_zero() {
    let s = emission_rules_source();
    assert!(s.contains("const int b3_rm = ((int)0);"), "{s}");
}

#[test]
fn at_3054_non_literal_division_is_guarded() {
    let s = emission_rules_source();
    assert!(s.contains("axc_div<int>(p0_a, p1_b)"), "{s}");
    assert!(s.contains("if (b == (T)0) return (T)0;"), "{s}");
}

#[test]
fn at_3054_float_not_equal_is_ordered() {
    let s = emission_rules_source();
    assert!(s.contains("axc_fne(p3_fa, p4_fb)"), "{s}");
    assert!(s.contains("bool axc_fne(float a, float b) { return (a < b || a > b); }"), "{s}");
}

#[test]
fn at_3054_f64_reduce_uses_fmin_and_fmax() {
    let s = emission_rules_source();
    assert!(s.contains("axc_reduce_min_f64(p5_da)") && s.contains("axc_reduce_max_f64(p5_da)"), "{s}");
    assert!(s.contains("v = fmin(v, __shfl_xor_sync(0xffffffffu, v, m));"), "{s}");
    assert!(s.contains("v = fmax(v, __shfl_xor_sync(0xffffffffu, v, m));"), "{s}");
    assert!(!s.contains("fminf(v, __shfl_xor_sync(0xffffffffu, v, m));") || s.contains("axc_reduce_min_f32"), "{s}");
}

#[test]
fn at_3054_literal_and_cast_rules() {
    // f32 literals are bit patterns; float->int saturates; integer literals keep their width.
    let src = "@kernel @workgroup(32,1,1) fn lits(x: buffer[f32], y: buffer[i32], z: buffer[u8]) -> void { let g: u32 = gid(0u32); let f: f32 = 1.0f32; let i: i32 = i32_from_f32(x[g]); let u: u32 = u32_from_f32(x[g]); let big: i32 = -2147483648i32; y[g] = i + big + i32_from_u32(u); z[g] = u8_from_u32(u); x[g] = f; return; }";
    let (_, art) = emit_all(src).remove(0);
    let s = art.source;
    assert!(s.contains("__int_as_float(0x3f800000u)"), "{s}");
    assert!(s.contains("__float2int_rz(") && s.contains("__float2uint_rz("), "{s}");
    assert!(s.contains("(-2147483647 - 1)"), "{s}");
    assert!(s.contains("((unsigned char)"), "{s}");
}
