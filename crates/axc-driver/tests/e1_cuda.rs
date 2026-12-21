//! E1 (`@hoist_index_base`) host-only tests that run the real `axc` binary: AT-3150, AT-3151 (a), AT-3153 (CLI
//! parts) and AT-3158 (a), (b: CLI case).

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};

const AXC: &str = env!("CARGO_BIN_EXE_axc");

/// The last E1 design commit, the one both reviewers approved.
const E1_BASE: &str = "177f29c";

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn scratch(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("axc_e1_{}_{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("create scratch dir");
    d
}

fn run(args: &[&str]) -> Output {
    Command::new(AXC).args(args).output().expect("spawn axc")
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn sha256(bytes: &[u8]) -> String {
    let mut c = Command::new("sha256sum").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().expect("sha256sum");
    c.stdin.take().unwrap().write_all(bytes).unwrap();
    let out = c.wait_with_output().unwrap();
    String::from_utf8_lossy(&out.stdout).split_whitespace().next().unwrap().to_owned()
}

fn q4(out: &Path, lr: u32, extra: &[&str]) -> Output {
    let ex = root().join("examples/q4k_matvec_v32.axc");
    let lr = format!("lr={lr}");
    let mut a: Vec<&str> = vec!["compile", ex.to_str().unwrap(), "--target", "cuda", "-o", out.to_str().unwrap(), "--strategy-value", &lr, "--strategy-value", "tpb=1"];
    a.extend_from_slice(extra);
    run(&a)
}

fn sidecar(cu: &Path) -> serde_json::Value {
    let p = format!("{}.axc.meta.json", cu.display());
    serde_json::from_str(&std::fs::read_to_string(p).expect("sidecar")).expect("json")
}

// ── AT-3150 ─────────────────────────────────────────────────────────────────

const TIMED: [(u32, &str, &str); 2] = [
    (256, "port_rowptr_q4_lr256", "9120bece597ea3dd59a87dd1bab0158d3b410b7e3eb5da5244921a39cbbf161a"),
    (160, "port_rowptr_q4_lr160", "53c5910e32b159c9598b54a1a32210da0bc80db528218975c2612582a274b44b"),
];

#[test]
fn at_3150_e1_byte_identity_with_the_timed_cu() {
    let d = scratch("3150");
    for (lr, name, hash) in TIMED {
        let out = d.join(format!("q4_{lr}.cu"));
        let o = q4(&out, lr, &[]);
        assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
        let cu = std::fs::read(&out).unwrap();
        assert_eq!(sha256(&cu), hash, "lr{lr}");
        let committed = std::fs::read(root().join(format!(".pipeline/benchmarks/cuda/r5/variants/{name}.cu"))).unwrap();
        assert_eq!(cu, committed, "lr{lr}: the emitted text must equal the committed timed file byte for byte");
        let j = sidecar(&out);
        assert_eq!(j["schema_version"], 1002);
        assert!(j["codegen_options"].get("check_index_wrap").is_none(), "no check_index_wrap key without the flag");
        let want = serde_json::json!([{
            "buffer_position": 0, "param": "w", "view": "vec4", "sites": 2,
            "bound": {"mul": [{"scalar": {"member_index": 0, "name": "m"}},
                              {"mul": [{"lit": 9}, {"div": [{"scalar": {"member_index": 1, "name": "k"}}, {"lit": 256}]}]}]},
            "bound_text": "mul(m, mul(9, div(k, 256)))", "bound_status": "trusted"
        }]);
        assert_eq!(j["index_base_hoists"], want);
    }
}

// ── AT-3151 (a) ─────────────────────────────────────────────────────────────

/// `AXC_ENABLE_HISTORY_TESTS`: unset skips, `1` runs, any other value fails.
fn history_gate() -> bool {
    match std::env::var("AXC_ENABLE_HISTORY_TESTS") {
        Err(_) => false,
        Ok(v) if v == "1" => true,
        Ok(v) => panic!("AXC_ENABLE_HISTORY_TESTS is set to `{v}`; set to 1 or unset"),
    }
}

/// Needs the design base commit in the checkout, so it is `#[ignore]` behind `AXC_ENABLE_HISTORY_TESTS=1` (CI's depth-1
/// checkout cannot run it). With the gate on, a missing base commit FAILS: fetch full history. `--diff-filter=MD`: a
/// modified or deleted golden fails; new golden files are allowed. The goldens themselves run in
/// `cargo test -p axc-codegen-cuda`.
#[test]
#[ignore]
fn at_3151_no_existing_codegen_golden_changed_since_the_design_base() {
    if !history_gate() {
        eprintln!("AT-3151 (a): AXC_ENABLE_HISTORY_TESTS is not set; skipping");
        return;
    }
    let have = Command::new("git").args(["cat-file", "-e", &format!("{E1_BASE}^{{commit}}")]).current_dir(root()).status();
    assert!(
        matches!(have, Ok(s) if s.success()),
        "AXC_ENABLE_HISTORY_TESTS=1 but {E1_BASE} is not in this checkout; fetch the full history (`git fetch --unshallow`)"
    );
    let o = Command::new("git")
        .args(["diff", "--diff-filter=MD", "--exit-code", E1_BASE, "--", "crates/axc-codegen-cuda/tests/golden"])
        .current_dir(root())
        .output()
        .unwrap();
    assert!(o.status.success(), "an existing golden changed or was deleted:\n{}", String::from_utf8_lossy(&o.stdout));
}

// ── AT-3153 (CLI) ───────────────────────────────────────────────────────────

const HOLE_SRC: &str = "@kernel @workgroup(32, 1, 1) @strategy { lr: ?[256] } @hoist_index_base(w, add(n, ?lr))
fn k(n: u32, w: readonly_buffer[u32], y: buffer[u32]) -> void { let base: u32 = n; for i in range(0u32, n) { y[i] = w[base + i]; } return; }";

const NOSITE_SRC: &str = "@kernel @workgroup(32, 1, 1) @hoist_index_base(w, n)
fn k(n: u32, w: readonly_buffer[u32], y: buffer[u32]) -> void { y[0u32] = w[n]; return; }";

// The AT-3153 CLI tests below can only assert the error COUNT ("N hir errors"): `axc compile` prints no HIR error text
// (true for every HIR error since M0, not only these). The variants are asserted through the library in
// `axc-hir`'s AT-3153 tests. If the CLI ever prints the messages, strengthen these.
#[test]
fn at_3153_strategy_value_substitutes_the_hole_before_hir_and_the_unsubstituted_source_is_refused() {
    let d = scratch("3153a");
    let src = d.join("hole.axc");
    std::fs::write(&src, HOLE_SRC).unwrap();
    let out = d.join("hole.cu");
    let o = run(&["compile", src.to_str().unwrap(), "--target", "cuda", "-o", out.to_str().unwrap(), "--strategy-value", "lr=256"]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let j = sidecar(&out);
    assert_eq!(j["index_base_hoists"][0]["bound"], serde_json::json!({"add": [{"scalar": {"member_index": 0, "name": "n"}}, {"lit": 256}]}));
    // Unsubstituted: HIR rejects the hole reference.
    let spv = d.join("hole.spv");
    let o = run(&["compile", src.to_str().unwrap(), "-o", spv.to_str().unwrap()]);
    assert_ne!(o.status.code(), Some(0));
    // The CLI reports the count of HIR errors only (existing behaviour); the error itself is checked on the library.
    assert!(stderr(&o).contains("1 hir errors"), "{}", stderr(&o));
    match axc_driver::compile_source_cuda(HOLE_SRC, None, &axc_driver::CudaCodegenOptions::default()) {
        Err(axc_driver::DriverError::Compile { hir, .. }) => {
            assert!(hir.iter().any(|e| matches!(e, axc_hir::HirError::HoistIndexBaseBadBound { reason, .. } if reason.contains("hole"))), "{hir:?}");
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn at_3153_no_site_is_reported_for_cuda_and_for_the_default_spirv_compile() {
    let d = scratch("3153b");
    let src = d.join("nosite.axc");
    std::fs::write(&src, NOSITE_SRC).unwrap();
    for args in [vec!["--target", "cuda"], vec![]] {
        let out = d.join(if args.is_empty() { "n.spv" } else { "n.cu" });
        let mut a = vec!["compile", src.to_str().unwrap(), "-o", out.to_str().unwrap()];
        a.extend(args.iter().copied());
        let o = run(&a);
        assert_ne!(o.status.code(), Some(0), "{args:?}");
        assert!(stderr(&o).contains("1 hir errors"), "{args:?}: {}", stderr(&o));
        assert!(!out.exists(), "no output for a rejected source");
    }
}

#[test]
fn at_3153_no_site_is_the_hir_error_on_the_library_path() {
    match axc_driver::compile_source_cuda(NOSITE_SRC, None, &axc_driver::CudaCodegenOptions::default()) {
        Err(axc_driver::DriverError::Compile { hir, .. }) => {
            assert!(matches!(hir.as_slice(), [axc_hir::HirError::HoistIndexBaseNoSite { name, .. }] if name == "w"), "{hir:?}");
        }
        other => panic!("{other:?}"),
    }
}

// ── AT-3158 (a) ─────────────────────────────────────────────────────────────

#[test]
fn at_3158_the_check_flag_sets_the_sidecar_key_only_when_given() {
    let d = scratch("3158a");
    let (plain, flagged) = (d.join("p.cu"), d.join("f.cu"));
    assert_eq!(q4(&plain, 256, &[]).status.code(), Some(0));
    let o = q4(&flagged, 256, &["--cuda-check-index-wrap"]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_eq!(sidecar(&flagged)["codegen_options"]["check_index_wrap"], true);
    assert!(sidecar(&plain)["codegen_options"].get("check_index_wrap").is_none());
    let cu = std::fs::read_to_string(&flagged).unwrap();
    assert_eq!(cu.matches("[axc_ib_chk(").count(), 2);
    assert!(cu.contains("const unsigned long long axc_ib_bound0 ="));
    assert_eq!(std::fs::read_to_string(&plain).unwrap().matches("axc_ib_chk").count(), 0);
}

#[test]
fn at_3158_the_flag_on_an_unannotated_kernel_changes_nothing() {
    let d = scratch("3158b");
    let saxpy = root().join("examples/saxpy.axc");
    let (a, b) = (d.join("a.cu"), d.join("b.cu"));
    assert_eq!(run(&["compile", saxpy.to_str().unwrap(), "--target", "cuda", "-o", a.to_str().unwrap()]).status.code(), Some(0));
    assert_eq!(run(&["compile", saxpy.to_str().unwrap(), "--target", "cuda", "--cuda-check-index-wrap", "-o", b.to_str().unwrap()]).status.code(), Some(0));
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    assert_eq!(std::fs::read(format!("{}.axc.meta.json", a.display())).unwrap(), std::fs::read(format!("{}.axc.meta.json", b.display())).unwrap());
}

#[test]
fn at_3158_the_flag_is_refused_with_target_spirv() {
    let d = scratch("3158c");
    let saxpy = root().join("examples/saxpy.axc");
    let out = d.join("s.spv");
    let o = run(&["compile", saxpy.to_str().unwrap(), "--target", "spirv", "--cuda-check-index-wrap", "-o", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(2), "{}", stderr(&o));
    assert!(stderr(&o).contains("--cuda-check-index-wrap needs --target cuda"), "{}", stderr(&o));
    // The default target is spirv: the flag alone is refused too.
    let o = run(&["compile", saxpy.to_str().unwrap(), "--cuda-check-index-wrap", "-o", out.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(2));
    assert!(!out.exists());
}

#[test]
fn at_3158_an_annotated_kernel_compiled_for_spirv_prints_no_warning_and_is_byte_identical() {
    let d = scratch("3158d");
    let src = d.join("a.axc");
    let plain_src = "@kernel @workgroup(32, 1, 1)
fn k(n: u32, w: readonly_buffer[u32], y: buffer[u32]) -> void { let base: u32 = n; for i in range(0u32, n) { y[i] = w[base + i]; } return; }";
    let annotated = plain_src.replace("@workgroup(32, 1, 1)", "@workgroup(32, 1, 1) @hoist_index_base(w, n)");
    let (p, q) = (d.join("p.spv"), d.join("q.spv"));
    std::fs::write(&src, plain_src).unwrap();
    let o = run(&["compile", src.to_str().unwrap(), "-o", p.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    std::fs::write(&src, annotated).unwrap();
    let o = run(&["compile", src.to_str().unwrap(), "-o", q.to_str().unwrap()]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert!(!stderr(&o).contains("warning:"), "{}", stderr(&o));
    assert_eq!(std::fs::read(&p).unwrap(), std::fs::read(&q).unwrap(), "SPIR-V is byte-identical with the annotation");
    assert_eq!(
        std::fs::read(format!("{}.axc.meta.json", p.display())).unwrap(),
        std::fs::read(format!("{}.axc.meta.json", q.display())).unwrap()
    );
}

// ── AT-3158 (b): the verifier's CLI exit contract ───────────────────────────

#[test]
fn at_3158_rewrite_verify_cli_rejects_a_new_site_under_the_same_claim_with_exit_1_and_the_sub_kind() {
    // The code review B1 reproduction: the claim text is kept, `x[base + (i - 1u32)]` is a site and
    // `x[(base + i) - 1u32]` is not.
    let d = scratch("3158e");
    let src = |read: &str| {
        format!("@kernel\n@workgroup(64, 1, 1)\n@hoist_index_base(x, add(n, n))\nfn k(n: u32, x: readonly_buffer[f32], y: buffer[f32]) -> void {{\n    let base: u32 = n;\n    for i in range(0u32, n) {{ y[i] = x[base + i] + {read}; }}\n    return;\n}}\n")
    };
    let (a, b) = (d.join("orig.axc"), d.join("rewritten.axc"));
    std::fs::write(&a, src("x[(base + i) - 1u32]")).unwrap();
    std::fs::write(&b, src("x[base + (i - 1u32)]")).unwrap();
    let o = run(&["rewrite-verify", a.to_str().unwrap(), b.to_str().unwrap(), "--buffer-sizes", "256,256"]);
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    let report: serde_json::Value = serde_json::from_slice(&o.stdout).expect("the verdict JSON is on stdout");
    assert_eq!(report["verdict"], "REJECT");
    assert_eq!(report["stage"], "interface");
    assert_eq!(report["reason"]["kind"], "interface_mismatch");
    assert_eq!(report["reason"]["detail"]["sub"], "trusted_claim_changed");
    assert_eq!(report["reason"]["detail"]["body_changed"], serde_json::json!(["k"]));
    assert_eq!(report["reason"]["detail"]["added"], serde_json::json!([]));
}

/// The B1-r2 reproduction through the CLI: identical at the declared candidate `t = 5`, different at the request's
/// `t = 99`. The request's assignment is part of the certificate (design r7).
fn b1r2_files(d: &std::path::Path) -> (std::path::PathBuf, std::path::PathBuf) {
    let src = |init: &str, read: &str| {
        format!("@kernel\n@workgroup(64, 1, 1)\n@strategy {{ t: ?[5] }}\n@hoist_index_base(x, add(n, n))\nfn k(n: u32, x: readonly_buffer[f32], y: buffer[f32]) -> void {{\n    let base: u32 = {init};\n    for i in range(0u32, n) {{ y[i] = x[{read}]; }}\n    return;\n}}\n")
    };
    let (a, b) = (d.join("orig.axc"), d.join("rewritten.axc"));
    std::fs::write(&a, src("(n + ?t) - ?t", "base + ((i + ?t) - ?t)")).unwrap();
    std::fs::write(&b, src("(n + ?t) - 5u32", "base + ((i + 5u32) - ?t)")).unwrap();
    (a, b)
}

#[test]
fn at_3158_rewrite_verify_cli_compares_the_requests_off_candidate_assignment() {
    let d = scratch("3158f");
    let (a, b) = b1r2_files(&d);
    let o = run(&["rewrite-verify", a.to_str().unwrap(), b.to_str().unwrap(), "--buffer-sizes", "256,256", "--strategy-value", "t=99"]);
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    let report: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(report["verdict"], "REJECT");
    assert_eq!(report["reason"]["detail"]["sub"], "trusted_claim_changed");
    assert_eq!(report["reason"]["detail"]["body_changed"], serde_json::json!(["k"]));
    // At the declared candidate the gate does not fire (the verdict is then not the gate's REJECT).
    let o = run(&["rewrite-verify", a.to_str().unwrap(), b.to_str().unwrap(), "--buffer-sizes", "256,256", "--strategy-value", "t=5"]);
    let report: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_ne!(report["reason"]["detail"]["sub"], "trusted_claim_changed", "{report}");
}

/// A rewrite that carries the annotation but whose file the gate cannot read is an ERROR (exit 2), not a pass.
#[test]
fn at_3158_rewrite_verify_cli_unreadable_rewrite_with_the_annotation_exits_2() {
    let d = scratch("3158g");
    let src = |ann: &str| {
        format!("@kernel\n@workgroup(?lr, 1, 1)\n@strategy {{ lr: ?[64, 0] }}\n{ann}\nfn k(n: u32, x: readonly_buffer[f32], y: buffer[f32]) -> void {{\n    let base: u32 = n;\n    for i in range(0u32, n) {{ y[i] = x[base + i]; }}\n    return;\n}}\n")
    };
    let (a, b) = (d.join("orig.axc"), d.join("rewritten.axc"));
    std::fs::write(&a, src("")).unwrap();
    std::fs::write(&b, src("@hoist_index_base(x, n)")).unwrap();
    let o = run(&["rewrite-verify", a.to_str().unwrap(), b.to_str().unwrap(), "--buffer-sizes", "256,256", "--strategy-value", "lr=64"]);
    assert_eq!(o.status.code(), Some(2), "{}", stderr(&o));
    let report: serde_json::Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(report["verdict"], "ERROR");
    assert_eq!(report["stage"], "interface");
}
