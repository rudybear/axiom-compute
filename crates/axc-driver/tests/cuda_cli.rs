//! CU1a CLI tests: every one runs the real `axc` binary as a subprocess and checks its exit
//! code, stderr and output files. AT-3040, 3042, 3043, 3045, 3047, 3051.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const AXC: &str = env!("CARGO_BIN_EXE_axc");

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn example(name: &str) -> PathBuf {
    root().join("examples").join(name)
}

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cuda").join(name)
}

/// A fresh, empty scratch directory for one test.
fn scratch(test: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("axc_cuda_cli_{}_{test}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("create scratch dir");
    d
}

fn run(args: &[&std::ffi::OsStr]) -> Output {
    Command::new(AXC).args(args).output().expect("spawn axc")
}

fn compile(src: &Path, out: &Path, extra: &[&str]) -> Output {
    let mut a: Vec<&std::ffi::OsStr> = vec!["compile".as_ref(), src.as_os_str(), "-o".as_ref(), out.as_os_str()];
    for e in extra {
        a.push(e.as_ref());
    }
    run(&a)
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

// ── AT-3040 ─────────────────────────────────────────────────────────────────

#[test]
fn at_3040_saxpy_compiles_for_cuda_with_a_sidecar() {
    let d = scratch("3040a");
    let out = d.join("saxpy.cu");
    let o = compile(&example("saxpy.axc"), &out, &["--target", "cuda"]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let cu = std::fs::read_to_string(&out).expect(".cu written");
    assert!(cu.contains("axk_saxpy("), "{cu}");
    let side = d.join("saxpy.cu.axc.meta.json");
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&side).expect("sidecar written")).expect("json");
    assert_eq!(json["schema_version"], 1001);
    assert_eq!(json["entry_point"], "axk_saxpy");
}

#[test]
fn at_3040_two_runs_are_byte_identical() {
    let d = scratch("3040b");
    let (a, b) = (d.join("a.cu"), d.join("b.cu"));
    for out in [&a, &b] {
        let o = compile(&example("saxpy.axc"), out, &["--target", "cuda"]);
        assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    }
    assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    // The sidecars differ only in nothing: same hash, same everything.
    assert_eq!(
        std::fs::read(d.join("a.cu.axc.meta.json")).unwrap(),
        std::fs::read(d.join("b.cu.axc.meta.json")).unwrap()
    );
}

#[test]
fn at_3040_the_vulkan_loader_refuses_a_cuda_sidecar_version() {
    // schema_version 1001 is outside the Vulkan loader's accepted 1..=5, by design.
    let d = scratch("3040c");
    let out = d.join("saxpy.cu");
    let o = compile(&example("saxpy.axc"), &out, &["--target", "cuda"]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let v: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(d.join("saxpy.cu.axc.meta.json")).unwrap()).unwrap();
    let ver = v["schema_version"].as_u64().expect("number");
    assert!(!(1..=5).contains(&ver));
}

#[test]
fn at_3040_all_writes_one_cu_per_kernel() {
    let d = scratch("3040d");
    let mut a = std::collections::BTreeMap::new();
    a.insert("WG".to_owned(), 64_i64);
    let src = axc_driver::substitute_strategy_holes(&std::fs::read_to_string(example("two_pass_reduce.axc")).unwrap(), &a);
    let file = d.join("tpr.axc");
    std::fs::write(&file, src).unwrap();
    let out = d.join("tpr.cu");
    let o = compile(&file, &out, &["--target", "cuda", "--all"]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert!(d.join("tpr.partial_reduce.cu").exists());
    assert!(d.join("tpr.final_reduce.cu").exists());
}

// ── AT-3042 ─────────────────────────────────────────────────────────────────

#[test]
fn at_3042_target_spirv_equals_no_flag_for_every_example() {
    let d = scratch("3042");
    let mut n = 0;
    for entry in std::fs::read_dir(root().join("examples")).expect("examples dir") {
        let p = entry.expect("entry").path();
        if p.extension().and_then(|e| e.to_str()) != Some("axc") {
            continue;
        }
        let stem = p.file_stem().unwrap().to_string_lossy().into_owned();
        let (a, b) = (d.join(format!("{stem}.a.spv")), d.join(format!("{stem}.b.spv")));
        let oa = compile(&p, &a, &[]);
        let ob = compile(&p, &b, &["--target", "spirv"]);
        assert_eq!(oa.status.code(), ob.status.code(), "{stem}: exit codes differ");
        if oa.status.success() {
            assert_eq!(std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap(), "{stem}: bytes differ");
            n += 1;
        }
    }
    assert!(n >= 10, "only {n} examples compiled");
}

// ── AT-3043 ─────────────────────────────────────────────────────────────────

#[test]
fn at_3043_coopmat_examples_fail_for_cuda_and_pass_for_spirv() {
    let d = scratch("3043");
    for (file, kernel) in [
        ("matmul_tile.axc", None),
        ("flash_attention_coopmat.axc", None),
        ("opphi_coopmat_accumulate.axc", None),
        ("q4km_dequant_matmul_coopmat.axc", None),
        ("q4km_matmul_cm2.axc", None),
        ("cu_coopmat_flag.axc", Some(())),
    ] {
        let src = if kernel.is_some() { fixture(file) } else { example(file) };
        let cu = d.join(format!("{file}.cu"));
        let o = compile(&src, &cu, &["--target", "cuda"]);
        assert_eq!(o.status.code(), Some(1), "{file}: {}", stderr(&o));
        assert!(stderr(&o).contains("cooperative-matrix") || stderr(&o).contains("Vulkan-only"), "{file}: {}", stderr(&o));
        assert!(!cu.exists(), "{file}: no .cu file may be left behind");
        assert!(!d.join(format!("{file}.cu.axc.meta.json")).exists(), "{file}: no sidecar either");
        let spv = d.join(format!("{file}.spv"));
        let s = compile(&src, &spv, &[]);
        assert_eq!(s.status.code(), Some(0), "{file} must still compile for SPIR-V: {}", stderr(&s));
    }
}

// ── AT-3045 ─────────────────────────────────────────────────────────────────

fn warning_lines(o: &Output) -> Vec<String> {
    stderr(o).lines().filter(|l| l.starts_with("warning:")).map(str::to_owned).collect()
}

/// One kernel of a multi-kernel fixture as its own file. HIR warnings are module-wide, so a
/// one-kernel file keeps the other cases' warnings out of the line count.
fn single_kernel_file(dir: &Path, fixture_name: &str, kernel: &str) -> PathBuf {
    let text = std::fs::read_to_string(fixture(fixture_name)).expect("fixture");
    let needle = format!("fn {kernel}(");
    let chunk = text
        .split("@kernel")
        .skip(1)
        .find(|c| c.contains(&needle))
        .unwrap_or_else(|| panic!("no kernel {kernel} in {fixture_name}"));
    let path = dir.join(format!("{kernel}.axc"));
    std::fs::write(&path, format!("@kernel{chunk}")).expect("write");
    path
}

/// (kernel, reason substring the new SPIR-V `warning:` line must carry)
const CASES_3045: [(&str, &str); 14] = [
    ("at3044n", "after a `return` that only some lanes take"),
    ("at3044a", "inside an `if`"),
    ("at3044b", "inside a `while`"),
    ("at3044c", "right-hand side of `and`/`or`"),
    ("at3044d", "after a `return` that only some lanes take"),
    ("at3044e", "`for` loop whose bounds differ"),
    ("at3044f", "some lanes `break` or `continue` early"),
    ("at3044g", "inside a `while`"),
    ("at3044h", "`for` loop whose bounds differ"),
    ("at3044i", "after some lanes left the loop with `break` or `continue`"),
    ("at3044j", "whose value differs between lanes, so only some lanes are still in the loop"),
    ("at3044k", "after some lanes left the loop with `break` or `continue`"),
    ("at3044m", "`for` loop whose bounds differ"),
    ("at3044m_mod48", "`for` loop whose bounds differ"),
];

#[test]
fn at_3045_rejected_sources_still_compile_for_spirv_with_a_uniformity_warning() {
    let d = scratch("3045");
    for (kernel, reason) in CASES_3045 {
        let one = single_kernel_file(&d, "cu_uniformity_negative.axc", kernel);
        let out = d.join(format!("{kernel}.spv"));
        let o = compile(&one, &out, &[]);
        assert_eq!(o.status.code(), Some(0), "{kernel}: {}", stderr(&o));
        let w = warning_lines(&o);
        assert!(!w.is_empty(), "{kernel}: no warning at all");
        // `if` and `while` sites were already covered by SubgroupOpInDivergentContext.
        let covered_before = matches!(kernel, "at3044a" | "at3044b");
        if covered_before {
            assert!(w.iter().any(|l| l.contains("SubgroupOpInDivergentContext")), "{kernel}: {w:?}");
        } else {
            assert!(w.iter().any(|l| l.contains("uniformity:") && l.contains(reason)), "{kernel}: no warning names {reason}; got {w:?}");
        }
    }
}

#[test]
fn at_3045_an_existing_divergent_context_warning_is_not_doubled() {
    // `if g < n { subgroup_reduce_add(..) }` already warned (SubgroupOpInDivergentContext)
    // before CU1a; the uniformity pass must not print a second line for the same site.
    let d = scratch("3045b");
    for kernel in ["at3044a", "at3044b"] {
        let src = single_kernel_file(&d, "cu_uniformity_negative.axc", kernel);
        let o = compile(&src, &d.join(format!("{kernel}.spv")), &[]);
        assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
        let w = warning_lines(&o);
        assert_eq!(w.len(), 1, "{kernel}: expected exactly one warning, got {w:?}");
        assert!(w[0].contains("SubgroupOpInDivergentContext"), "{kernel}: {w:?}");
    }
}

#[test]
fn at_3045_short_circuit_collective_warns_once() {
    let d = scratch("3045c");
    let o = compile(&fixture("cu_short_circuit.axc"), &d.join("sc.spv"), &[]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    let w = warning_lines(&o);
    assert_eq!(w.len(), 1, "{w:?}");
    assert!(w[0].contains("right-hand side of `and`/`or`"), "{w:?}");
}

#[test]
fn at_3045_a_collective_in_an_if_prints_exactly_one_warning() {
    // The reviewer's ci.axc.
    let d = scratch("3045d");
    let src = d.join("ci.axc");
    std::fs::write(
        &src,
        "@kernel @workgroup(64,1,1) fn ci(n: u32, x: buffer[f32]) -> void { let g: u32 = gid(0u32); if g < n { let s: f32 = subgroup_reduce_add(x[g]); x[g] = s; } return; }",
    )
    .unwrap();
    let o = compile(&src, &d.join("ci.spv"), &[]);
    assert_eq!(o.status.code(), Some(0), "{}", stderr(&o));
    assert_eq!(warning_lines(&o).len(), 1, "{:?}", warning_lines(&o));
}

#[test]
fn at_3045_clean_kernels_print_no_uniformity_warning() {
    let d = scratch("3045e");
    for f in ["saxpy.axc", "subgroup_reduce.axc", "shared_reduce.axc", "q4k_matvec_warp.axc"] {
        let o = compile(&example(f), &d.join(format!("{f}.spv")), &[]);
        assert_eq!(o.status.code(), Some(0), "{f}: {}", stderr(&o));
        assert!(!stderr(&o).contains("uniformity:"), "{f}: {}", stderr(&o));
    }
}

// ── AT-3047 ─────────────────────────────────────────────────────────────────

const RETURN_IN_LOOP: &str = "@kernel @workgroup(32,1,1) fn ril(n: u32, x: buffer[f32]) -> void { let mut i: u32 = 0u32; while i < n { if i == 3u32 { return; } i = i + 1u32; } return; }";

#[test]
fn at_3047_return_in_a_loop_is_the_same_limit_on_both_targets() {
    let d = scratch("3047");
    let src = d.join("ril.axc");
    std::fs::write(&src, RETURN_IN_LOOP).unwrap();
    let cu = compile(&src, &d.join("ril.cu"), &["--target", "cuda"]);
    let sp = compile(&src, &d.join("ril.spv"), &["--target", "spirv"]);
    assert_eq!(cu.status.code(), Some(1));
    assert_eq!(sp.status.code(), Some(1));
    let msg = "return inside a loop is not yet supported";
    assert!(stderr(&cu).contains(msg), "{}", stderr(&cu));
    assert!(stderr(&sp).contains(msg), "{}", stderr(&sp));
    assert!(!d.join("ril.cu").exists() && !d.join("ril.spv").exists());
}

// ── AT-3051 ─────────────────────────────────────────────────────────────────

#[test]
fn at_3051_debug_with_cuda_is_an_error() {
    let d = scratch("3051");
    let out = d.join("saxpy.cu");
    let o = compile(&example("saxpy.axc"), &out, &["--target", "cuda", "--debug"]);
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    assert!(stderr(&o).contains("--debug"), "{}", stderr(&o));
    assert!(stderr(&o).contains("cuda"), "{}", stderr(&o));
    assert!(!out.exists());
}

// ── AT-3045 for 3044l: a warning, then the codegen limit ────────────────────

#[test]
fn at_3045_3044l_prints_the_uniformity_warning_before_the_return_in_loop_error() {
    let d = scratch("3045l");
    let src = single_kernel_file(&d, "cu_uniformity_negative.axc", "at3044l");
    let o = compile(&src, &d.join("l.spv"), &[]);
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    let e = stderr(&o);
    let warn = e.find("warning: uniformity:").unwrap_or_else(|| panic!("no uniformity warning: {e}"));
    let err = e.find("return inside a loop").unwrap_or_else(|| panic!("no limit error: {e}"));
    assert!(warn < err, "warning must come before the error: {e}");
    assert!(e.contains("after some lanes left the kernel with `return`"), "{e}");
    assert!(!d.join("l.spv").exists());
}

// ── fix item 8: all-or-nothing output ───────────────────────────────────────

fn leftovers(d: &Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(d)
        .expect("read dir")
        .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

#[test]
fn at_3040_a_failing_sidecar_write_leaves_no_cu_file_behind() {
    let d = scratch("3040e");
    // The sidecar's final name is an existing directory, so renaming a file onto it fails
    // after the `.cu` was already renamed into place.
    std::fs::create_dir(d.join("out.cu.axc.meta.json")).unwrap();
    let o = compile(&example("saxpy.axc"), &d.join("out.cu"), &["--target", "cuda"]);
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    assert_eq!(leftovers(&d), vec!["out.cu.axc.meta.json".to_owned()], "only the pre-existing directory remains");
}

#[test]
fn at_3040_all_is_all_or_nothing_when_a_later_kernel_cannot_be_written() {
    let d = scratch("3040f");
    let mut a = std::collections::BTreeMap::new();
    a.insert("WG".to_owned(), 64_i64);
    let src = axc_driver::substitute_strategy_holes(&std::fs::read_to_string(example("two_pass_reduce.axc")).unwrap(), &a);
    let file = d.join("tpr.axc");
    std::fs::write(&file, src).unwrap();
    // The second kernel's sidecar cannot be created.
    std::fs::create_dir(d.join("tpr.final_reduce.cu.axc.meta.json")).unwrap();
    let o = compile(&file, &d.join("tpr.cu"), &["--target", "cuda", "--all"]);
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    assert_eq!(
        leftovers(&d),
        vec!["tpr.axc".to_owned(), "tpr.final_reduce.cu.axc.meta.json".to_owned()],
        "no .cu, no sidecar, no temp file"
    );
}

#[test]
fn at_3040_an_unwritable_directory_leaves_nothing() {
    use std::os::unix::fs::PermissionsExt;
    let d = scratch("3040g");
    let out_dir = d.join("ro");
    std::fs::create_dir(&out_dir).unwrap();
    std::fs::set_permissions(&out_dir, std::fs::Permissions::from_mode(0o555)).unwrap();
    let writable_anyway = std::fs::write(out_dir.join("probe"), b"x").is_ok();
    let o = compile(&example("saxpy.axc"), &out_dir.join("s.cu"), &["--target", "cuda"]);
    std::fs::set_permissions(&out_dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    if writable_anyway {
        return; // running as root: the permission cannot be enforced here
    }
    assert_eq!(o.status.code(), Some(1), "{}", stderr(&o));
    assert!(leftovers(&out_dir).is_empty(), "{:?}", leftovers(&out_dir));
}
