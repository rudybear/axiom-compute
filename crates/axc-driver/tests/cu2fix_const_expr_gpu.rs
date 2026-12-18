//! CU2 fix round, design §8.4 on a real device (Lavapipe in CI, NVIDIA on the workstation):
//! the workgroup of a variant of `axc optimize` / MCP `grid_search` is the folded `@workgroup`
//! expression. Gated by `AXC_ENABLE_GPU_TESTS=1`; they run on any device.

use std::path::PathBuf;
use std::process::Command;

fn axc_binary_path() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).expect("workspace root").to_path_buf();
    let bin = root.join("target").join("debug").join("axc");
    if !bin.exists() {
        let st = Command::new("cargo").args(["build", "-p", "axc-driver"]).current_dir(&root).status().expect("cargo build");
        assert!(st.success());
    }
    bin
}

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).unwrap().to_path_buf()
}

fn enabled(test: &str) -> bool {
    if !axc_runtime::gpu_tests_enabled() {
        eprintln!("{test}: AXC_ENABLE_GPU_TESTS != 1; skipping");
        return false;
    }
    true
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn local_size_x(w: &[u32]) -> u32 {
    let mut i = 5;
    while i < w.len() {
        let wc = (w[i] >> 16) as usize;
        if (w[i] & 0xFFFF) == 16 && wc >= 6 && w[i + 2] == 17 {
            return w[i + 3];
        }
        i += wc;
    }
    panic!("no LocalSize")
}

/// `workgroup_x=` values of the pipelines the benchmarked kernel built (`AXC_TRACE_PIPELINE`).
fn traced_sizes(all: &str, entry: &str) -> Vec<u32> {
    let mut v: Vec<u32> = all
        .lines()
        .filter(|l| l.starts_with("axc-trace: pipeline") && l.contains(&format!("entry={entry} ")))
        .filter_map(|l| l.rsplit("workgroup_x=").next()?.trim().parse().ok())
        .collect();
    v.sort_unstable();
    v.dedup();
    v
}

fn run_optimize(src: &str, extra: &[&str]) -> (std::process::Output, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("tune.axc");
    std::fs::write(&input, src).unwrap();
    let out = Command::new(axc_binary_path())
        .args(["optimize", input.to_str().unwrap(), "-o", dir.path().join("w.spv").to_str().unwrap()])
        .args(extra)
        .env("AXC_TRACE_PIPELINE", "1")
        .output()
        .expect("spawn axc optimize");
    (out, dir)
}

fn mcp_call(request: &serde_json::Value) -> serde_json::Value {
    use std::io::Write;
    use std::process::Stdio;
    let mut child = Command::new(axc_binary_path())
        .args(["mcp", "--log", "null"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn axc mcp");
    {
        let mut stdin = child.stdin.take().unwrap();
        writeln!(stdin, "{request}").unwrap();
    }
    let out = child.wait_with_output().unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    let line = stdout.lines().find(|l| !l.is_empty()).unwrap_or_else(|| panic!("no response; stderr: {}", String::from_utf8_lossy(&out.stderr)));
    serde_json::from_str(line).expect("a JSON-RPC response")
}

const EXPR_KERNEL: &str = "@kernel\n@workgroup(?wgx * 2, 1, 1)\n@strategy { wgx: ?[16, 32] }\n\
    @intent(\"expression workgroup\")\n@complexity(O(n))\n\
    fn t(x: buffer[u32]) -> void { let i: u32 = gid(0u32); x[i] = i; return; }\n";

/// A `?WG` hole (not named `workgroup_x`) is benchmarked at ITS value. Before this fix
/// `axc optimize` looked the dimension up under the convention key `workgroup_x` and ran every
/// variant of `two_pass_reduce.axc` at workgroup size 1.
#[test]
#[ignore]
fn at_3100_a_hole_named_wg_is_benchmarked_at_its_own_value() {
    if !enabled("AT-3100") {
        return;
    }
    let src = std::fs::read_to_string(root().join("examples/two_pass_reduce.axc")).unwrap();
    assert_eq!(src.matches("WG: ?[64]").count(), 2);
    let src = src.replace("WG: ?[64]", "WG: ?[32, 64]");
    let (out, dir) = run_optimize(&src, &["--kernel", "partial_reduce"]);
    let all = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "axc optimize failed:\n{all}");
    assert_eq!(traced_sizes(&all, "partial_reduce"), vec![32, 64], "the variants ran at 32 and 64, not 1:\n{all}");
    let sidecar: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.path().join("w.spv.axc.strategy.json")).unwrap()).unwrap();
    let won = sidecar["winner_assignments"]["values"]["WG"].as_i64().unwrap();
    let w = words(&std::fs::read(dir.path().join("w.spv")).unwrap());
    assert_eq!(i64::from(local_size_x(&w)), won, "the written artifact has the winner's workgroup");
    for r in sidecar["results"].as_array().unwrap() {
        let v = r["assignments"]["values"]["WG"].as_i64().unwrap();
        assert_eq!(r["workgroup"], serde_json::json!([v, 1, 1]), "{r}");
    }
}

/// Measured == checked == written for `@workgroup(?wgx * 2, 1, 1)`, `?wgx: [16, 32]`, on both the
/// `axc optimize` and the MCP `grid_search` paths.
#[test]
#[ignore]
fn at_3100_measured_checked_and_written_workgroup_agree_for_an_expression() {
    if !enabled("AT-3100b") {
        return;
    }
    let (out, dir) = run_optimize(EXPR_KERNEL, &[]);
    let all = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "axc optimize failed:\n{all}");
    assert_eq!(traced_sizes(&all, "t"), vec![32, 64], "measured sizes:\n{all}");
    let sidecar: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.path().join("w.spv.axc.strategy.json")).unwrap()).unwrap();
    let results = sidecar["results"].as_array().unwrap();
    assert_eq!(results.len(), 2);
    for r in results {
        let wgx = r["assignments"]["values"]["wgx"].as_i64().unwrap();
        assert_eq!(r["workgroup"], serde_json::json!([wgx * 2, 1, 1]), "reported (checked) workgroup: {r}");
        assert!(r["outcome"]["Ok"].is_object(), "{r}");
    }
    let won = sidecar["winner_assignments"]["values"]["wgx"].as_i64().unwrap();
    let w = words(&std::fs::read(dir.path().join("w.spv")).unwrap());
    assert_eq!(i64::from(local_size_x(&w)), won * 2, "written LocalSize");

    let req = serde_json::json!({
        "jsonrpc": "2.0", "id": 1, "method": "grid_search",
        "params": { "source": EXPR_KERNEL, "input_sizes": [4096], "sample_count": 3 }
    });
    let resp = mcp_call(&req);
    assert!(resp["error"].is_null(), "{resp}");
    let ranked = resp["result"]["ranked"].as_array().unwrap();
    assert_eq!(ranked.len(), 2);
    for r in ranked {
        let wgx = r["assignments"]["wgx"].as_i64().unwrap();
        assert_eq!(r["workgroup_size"], serde_json::json!([wgx * 2, 1, 1]), "{r}");
    }
}

/// `?workgroup_x: [4294967360]` on the HIR-level path is `EnumerateError::WorkgroupConstExpr`
/// (Overflow), recorded as the variant's `Resolve` status; it must not wrap to 64.
#[test]
#[ignore]
fn at_3100_an_overflowing_hole_value_is_an_invalid_variant_not_a_wrapped_one() {
    if !enabled("AT-3100c") {
        return;
    }
    let src = "@kernel\n@workgroup(?workgroup_x, 1, 1)\n@strategy { workgroup_x: ?[4294967360] }\n\
        @intent(\"overflow\")\n@complexity(O(n))\n\
        fn t(x: buffer[u32]) -> void { let i: u32 = gid(0u32); x[i] = i; return; }\n";
    let (out, _dir) = run_optimize(src, &[]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("variant 0: Resolve: ") && stderr.contains("WorkgroupConstExpr") && stderr.contains("Overflow"), "{stderr}");
}
