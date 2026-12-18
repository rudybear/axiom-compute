//! AT-3091: both CU2 ports, with every (workgroup, LR) of the E0 experiment's `picks_x32.txt`
//! (including LR = 256 with workgroup 512), compile for `--target spirv` and `--target cuda`
//! (which runs `check_cuda_support`), and the SPIR-V compile prints no uniformity warning and no
//! `HirWarning` other than the portability one described below. CLI subprocesses, no GPU.
//!
//! The only `warning:` line the ports print is `WorkgroupExceedsPortableFloor`, for a workgroup of
//! more than 128 invocations (`lower.rs` warns above the Vulkan 1.1 portability floor of 128). All
//! picks of the experiment are above it. Design AT-3091 says "zero `warning:` lines of any kind";
//! that cannot hold while that existing warning stays, so this test pins both halves: no other
//! warning, and exactly the portability warning for a workgroup above 128 (none at or below it).

use std::path::PathBuf;
use std::process::Command;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().to_path_buf()
}

fn axc() -> PathBuf {
    let bin = root().join("target").join("debug").join("axc");
    if !bin.exists() {
        let st = Command::new("cargo").args(["build", "-p", "axc-driver"]).current_dir(root()).status().expect("cargo build");
        assert!(st.success());
    }
    bin
}

/// (workgroup_x, lr) of picks_x32.txt for the two designs, plus the LR = 256 / workgroup 512 pick.
const Q4_PICKS: [(u32, u32); 3] = [(160, 160), (256, 256), (512, 256)];
const Q6_PICKS: [(u32, u32); 3] = [(256, 256), (512, 256), (384, 384)];

fn compile(example: &str, target: &str, wg: u32, lr: u32) -> (bool, String) {
    let dir = tempfile::tempdir().unwrap();
    let out = dir.path().join(format!("out.{target}"));
    let o = Command::new(axc())
        .args(["compile", root().join("examples").join(example).to_str().unwrap(), "--target", target, "-o", out.to_str().unwrap()])
        .args(["--strategy-value", &format!("lr={lr}")])
        .args(["--strategy-value", &format!("tpb={}", wg / lr)])
        .output()
        .expect("spawn axc compile");
    (o.status.success(), String::from_utf8_lossy(&o.stderr).into_owned())
}

fn check(example: &str, picks: &[(u32, u32)]) {
    for &(wg, lr) in picks {
        for target in ["spirv", "cuda"] {
            let (ok, stderr) = compile(example, target, wg, lr);
            assert!(ok, "{example} {target} wg={wg} lr={lr} failed:\n{stderr}");
            let warnings: Vec<&str> = stderr.lines().filter(|l| l.starts_with("warning:")).collect();
            let floor: Vec<&&str> = warnings.iter().filter(|w| w.contains("WorkgroupExceedsPortableFloor")).collect();
            let others: Vec<&&str> = warnings.iter().filter(|w| !w.contains("WorkgroupExceedsPortableFloor")).collect();
            assert!(others.is_empty(), "{example} {target} wg={wg} lr={lr}: unexpected warnings: {others:?}");
            assert_eq!(floor.len(), usize::from(wg > 128), "{example} {target} wg={wg}: the portability warning appears exactly above 128: {warnings:?}");
        }
    }
}

#[test]
fn at_3091_q4k_matvec_v32_compiles_on_both_targets_without_uniformity_warnings() {
    check("q4k_matvec_v32.axc", &Q4_PICKS);
    check("q4k_matvec_v32.axc", &[(128, 32), (64, 32)]); // at or below the floor: no warning at all
}

#[test]
fn at_3091_q6k_matvec_v14_compiles_on_both_targets_without_uniformity_warnings() {
    check("q6k_matvec_v14.axc", &Q6_PICKS);
    check("q6k_matvec_v14.axc", &[(128, 32), (64, 32)]);
}

#[test]
fn at_3091_the_ports_carry_the_subgroup_size_annotation_and_lr_bd_holes() {
    for f in ["q4k_matvec_v32.axc", "q6k_matvec_v14.axc"] {
        let src = std::fs::read_to_string(root().join("examples").join(f)).unwrap();
        assert!(src.contains("@subgroup_size(32)"), "{f}");
        assert!(src.contains("@strategy { lr:") && src.contains("tpb:"), "{f}: LR and rows-per-workgroup are @strategy holes");
        assert!(src.contains("@workgroup(?lr * ?tpb, 1, 1)") && src.contains("?lr / 32)"), "{f}: the workgroup and the loop step are constant expressions");
        assert!(!src.contains("?wv") && !src.contains("?workgroup_x"), "{f}: no redundant holes");
    }
}

/// §8.4: `?lr / 32` is a checked exact division. An LR that is not a multiple of 32 is a compile
/// error (it used to be a silent wrong loop step through the redundant `wv` hole).
#[test]
fn at_3091_an_lr_that_is_not_a_multiple_of_32_is_a_compile_error() {
    for example in ["q4k_matvec_v32.axc", "q6k_matvec_v14.axc"] {
        let src = std::fs::read_to_string(root().join("examples").join(example)).unwrap();
        let a: std::collections::BTreeMap<String, i64> = [("lr".to_string(), 48), ("tpb".to_string(), 1)].into_iter().collect();
        let e = axc_driver::compile_source_with_assignments_kernel(&src, &a, None).unwrap_err();
        let text = format!("{e:?}");
        assert!(text.contains("ForStepConstExpr") && text.contains("NonExactDivision"), "{example}: {text}");
        // The CLI refuses it too (exit code != 0).
        let (ok, _stderr) = compile(example, "spirv", 48, 48);
        assert!(!ok, "{example} lr=48 must not compile");
    }
}

/// AT-3090b, Lavapipe leg: the guarded ports (which need a 32-lane device to RUN) compile and
/// pass `spirv-val`, unconditionally and without a device; the guard code is in the module.
#[test]
fn at_3090b_guarded_ports_compile_and_validate_without_a_device() {
    for (example, k_guard) in [("q4k_matvec_v32.axc", "256"), ("q6k_matvec_v14.axc", "2048")] {
        let src = std::fs::read_to_string(root().join("examples").join(example)).unwrap();
        assert!(src.contains("if m == 0u32 { return; }"), "{example}: the entry guard");
        assert!(src.contains(&format!("if k % {k_guard}u32 != 0u32 {{")), "{example}: the K guard");
        assert!(src.contains("0x7E00u32"), "{example}: the NaN writer");
        for (lr, tpb) in [(32_i64, 2_i64), (256, 1), (256, 2), (384, 1)] {
            let a: std::collections::BTreeMap<String, i64> = [("lr".to_string(), lr), ("tpb".to_string(), tpb)].into_iter().collect();
            let (bytes, _meta) = axc_driver::compile_source_with_assignments_kernel(&src, &a, None).unwrap();
            axc_driver::spirv_val::validate_bytes(&bytes).unwrap_or_else(|e| panic!("{example} lr={lr} tpb={tpb}: spirv-val: {e:?}"));
        }
    }
}
