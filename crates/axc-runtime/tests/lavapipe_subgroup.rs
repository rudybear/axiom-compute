//! CU2 Lavapipe-leg tests: AT-3086, AT-3087, AT-3087b, AT-3087c, AT-3087g and AT-3088.
//!
//! Gating (design AT-3087): every test returns early unless `AXC_LAVAPIPE_LEG=1`, which only the CI
//! Lavapipe job sets (a workstation QA run sets it together with
//! `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`). When the variable is set and the device
//! is not llvmpipe, or reports a subgroup size of 32, the tests FAIL: a misconfigured leg must not
//! look green. They are `#[ignore]` like every GPU test, so the NVIDIA `--ignored` run reaches them
//! and they return at once.

use axc_driver::compile_source_with_meta_kernel;
use axc_runtime::{DispatchError, DispatchRequest, KernelMetadata, VulkanContext};
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn leg_enabled() -> bool {
    match std::env::var("AXC_LAVAPIPE_LEG") {
        Err(_) => false,
        Ok(v) if v == "1" => true,
        Ok(v) => panic!("AXC_LAVAPIPE_LEG is set to `{v}`; set to 1 or unset"),
    }
}

/// The Lavapipe device, or `None` when the leg is not enabled. Panics when the leg is enabled and
/// the device is not the intended one.
fn leg(test: &str) -> Option<VulkanContext> {
    if !leg_enabled() {
        eprintln!("{test}: AXC_LAVAPIPE_LEG != 1; skipping");
        return None;
    }
    assert!(axc_runtime::gpu_tests_enabled(), "{test}: AXC_LAVAPIPE_LEG=1 needs AXC_ENABLE_GPU_TESTS=1");
    let vk = VulkanContext::new().unwrap_or_else(|e| panic!("{test}: AXC_LAVAPIPE_LEG=1 but Vulkan cannot be initialised: {e:?}"));
    assert!(
        vk.physical_device_name().to_lowercase().contains("llvmpipe"),
        "{test}: the Lavapipe leg must run on llvmpipe (set VK_DRIVER_FILES to lvp_icd.json); got `{}`",
        vk.physical_device_name()
    );
    assert_ne!(vk.subgroup_size(), 32, "{test}: llvmpipe reports a subgroup size of 32; this leg needs a device that does not");
    Some(vk)
}

fn fixture(name: &str) -> String {
    let p = format!("{}/../axc-driver/tests/fixtures/cuda/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {p}: {e}"))
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn compile(src: &str, kernel: Option<&str>) -> (Vec<u32>, KernelMetadata) {
    let (b, m) = compile_source_with_meta_kernel(src, kernel, false).unwrap_or_else(|e| panic!("compile {kernel:?}: {e}"));
    (words(&b), m)
}

fn u32s(b: &[u8]) -> Vec<u32> {
    words(b)
}

fn bytes_u32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn axc_binary_path() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).expect("workspace root").to_path_buf();
    let bin = root.join("target").join("debug").join("axc");
    if !bin.exists() {
        let st = Command::new("cargo").args(["build", "-p", "axc-driver"]).current_dir(&root).status().expect("cargo build");
        assert!(st.success(), "cargo build -p axc-driver failed");
    }
    bin
}

fn expect_mismatch(what: &str, r: Result<impl std::fmt::Debug, DispatchError>, found: u32) {
    match r {
        Err(DispatchError::SubgroupSizeMismatch { required: 32, found: f }) => assert_eq!(f, found, "{what}"),
        other => panic!("{what}: expected SubgroupSizeMismatch {{ required: 32, found: {found} }}, got {other:?}"),
    }
}

// ── AT-3086 ─────────────────────────────────────────────────────────────────

#[test]
#[ignore]
fn at_3086_size_agnostic_shuffle_matches_the_cpu_model() {
    let Some(vk) = leg("AT-3086") else { return };
    let (spv, meta) = compile(&fixture("cu_shuffle.axc"), Some("shuffle_agnostic"));
    let n = 64usize;
    let out_len = n * 4 * 4;
    let out = vk
        .dispatch(DispatchRequest {
            spirv: &spv,
            binding_plan: &meta.binding_plan,
            workgroups: [1, 1, 1],
            inputs: &[&[]],
            output_sizes: &[out_len],
            push_constants: &[],
            entry_point: &meta.entry_point,
        })
        .expect("the shuffle kernel runs on Lavapipe (it reports the SHUFFLE bit)");
    let o = u32s(&out[0]);
    let size = vk.subgroup_size();
    for g in 0..n {
        let (shuf, xor1, sz, sid) = (o[g * 4], o[g * 4 + 1], o[g * 4 + 2], o[g * 4 + 3]);
        assert_eq!(sz, size, "thread {g}: the size read back from the shader equals the device's");
        assert!(sid < size, "thread {g}: lane id {sid} < size {size}");
        assert_eq!(shuf, ((sid + 1) % size) * 7 + 3, "thread {g}: shuffle to the next lane");
        assert_eq!(xor1, (sid ^ 1) * 7 + 3, "thread {g}: shuffle_xor 1");
    }
}

// ── AT-3087 ─────────────────────────────────────────────────────────────────

#[test]
#[ignore]
fn at_3087_required_size_32_is_refused_on_every_entry_path() {
    let Some(vk) = leg("AT-3087") else { return };
    let found = vk.subgroup_size();
    let (spv, meta) = compile(&fixture("cu_subgroup_size32.axc"), Some("sg32_mirror"));

    // (1) raw prepare_kernel.
    expect_mismatch(
        "prepare_kernel",
        vk.prepare_kernel(&spv, &meta.binding_plan, meta.push_constant_total_bytes, &meta.entry_point).map(|_| ()),
        found,
    );
    // (2) dispatch with a plain DispatchRequest and no sidecar.
    let src = vec![0u8; 256];
    expect_mismatch(
        "dispatch",
        vk.dispatch(DispatchRequest {
            spirv: &spv,
            binding_plan: &meta.binding_plan,
            workgroups: [1, 1, 1],
            inputs: &[&src, &[]],
            output_sizes: &[0, 256],
            push_constants: &[],
            entry_point: &meta.entry_point,
        }),
        found,
    );
    // (3) prepare_kernel_checked.
    expect_mismatch(
        "prepare_kernel_checked",
        vk.prepare_kernel_checked(
            &spv,
            &meta.binding_plan,
            meta.push_constant_total_bytes,
            &meta.entry_point,
            meta.coopmat.as_ref(),
            &meta.kernel_name,
            meta.shared_memory_bytes,
        )
        .map(|_| ()),
        found,
    );
    // ... and prepare_kernel_checked_meta (the sidecar-aware variant).
    expect_mismatch("prepare_kernel_checked_meta", vk.prepare_kernel_checked_meta(&spv, &meta).map(|_| ()), found);

    // (4) an `axc optimize` CLI subprocess: non-zero exit, the error named on stderr.
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("sg32_tune.axc");
    std::fs::write(&input, fixture("cu_sg32_tune.axc")).unwrap();
    let out = Command::new(axc_binary_path())
        .args(["optimize", input.to_str().unwrap(), "-o", dir.path().join("w.spv").to_str().unwrap()])
        .output()
        .expect("spawn axc optimize");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success(), "axc optimize must fail; stdout:\n{}\nstderr:\n{stderr}", String::from_utf8_lossy(&out.stdout));
    assert_eq!(out.status.code(), Some(1), "exit code 1; stderr:\n{stderr}");
    assert!(stderr.contains("SubgroupSizeMismatch"), "stderr must name SubgroupSizeMismatch:\n{stderr}");
    // CU2 fix round (§0.5 item 3): every variant is `Requirements(SubgroupSizeMismatch)`, printed
    // one per line, and no artifact is written (no .spv, no strategy sidecar).
    for ord in [0, 1] {
        assert!(
            stderr.contains(&format!("variant {ord}: Requirements: SubgroupSizeMismatch")),
            "variant {ord} must be listed as Requirements(SubgroupSizeMismatch):\n{stderr}"
        );
    }
    let left: Vec<String> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n != "sg32_tune.axc")
        .collect();
    assert!(left.is_empty(), "no artifact may be written; found {left:?}");

    // (4b) the MCP grid_search tool: a JSON-RPC error whose data.statuses lists every variant, no winner.
    let req = serde_json::json!({
        "jsonrpc": "2.0", "id": 1, "method": "grid_search",
        "params": { "source": fixture("cu_sg32_tune.axc"), "input_sizes": [4096, 4096], "sample_count": 3 }
    });
    let resp = mcp_call(&req);
    assert!(!resp["error"].is_null(), "grid_search must return a JSON-RPC error: {resp}");
    assert!(resp["result"].is_null(), "no winner may be returned: {resp}");
    let statuses = resp["error"]["data"]["statuses"].as_array().unwrap_or_else(|| panic!("data.statuses missing: {resp}"));
    assert_eq!(statuses.len(), 2, "one status per variant: {resp}");
    for st in statuses {
        let text = st["text"].as_str().unwrap_or_default();
        assert!(text.starts_with("Requirements: ") && text.contains("SubgroupSizeMismatch"), "{st}");
    }

    // (5) the MCP bench_variant tool over an `axc mcp` stdio subprocess.
    let req = serde_json::json!({
        "jsonrpc": "2.0", "id": 1, "method": "bench_variant",
        "params": { "source": fixture("cu_sg32_tune.axc"), "assignments": { "workgroup_x": 64 },
                    "input_sizes": [4096, 4096], "sample_count": 3 }
    });
    let resp = mcp_call(&req);
    let text = resp["error"].to_string();
    assert!(!resp["error"].is_null(), "bench_variant must return a JSON-RPC error: {resp}");
    assert!(text.contains("SubgroupSizeMismatch"), "the JSON-RPC error must name SubgroupSizeMismatch: {text}");
}

fn mcp_call(request: &serde_json::Value) -> serde_json::Value {
    use std::io::Write;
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

// ── AT-3087b ────────────────────────────────────────────────────────────────

const VLOAD4_SMALL: &str = "@kernel @workgroup(2, 1, 1) fn vl_small(src: readonly_buffer[u32], out: buffer[u32]) -> void { \
    array a: array[u32, 4]; let g: u32 = gid(0u32); \
    for z in range(0u32, 4u32) { a[z] = 0u32; } \
    vload4(a, 0u32, src, g); \
    for z in range(0u32, 4u32) { out[g * 4u32 + z] = a[z]; } \
    return; }";

fn expect_len20(what: &str, r: Result<impl std::fmt::Debug, DispatchError>) {
    match r {
        Err(DispatchError::VectorBufferSizeNotMultipleOf16 { binding: 0, len: 20 }) => {}
        other => panic!("{what}: expected VectorBufferSizeNotMultipleOf16 {{ binding: 0, len: 20 }}, got {other:?}"),
    }
}

#[test]
#[ignore]
fn at_3087b_vector_buffer_length_is_checked_on_every_entry_path() {
    let Some(vk) = leg("AT-3087b") else { return };
    let (spv, meta) = compile(VLOAD4_SMALL, None);
    let bad = vec![7u8; 20];
    let good: Vec<u8> = bytes_u32(&[10, 11, 12, 13, 20, 21, 22, 23]); // 32 bytes: two vectors
    let want: Vec<u32> = vec![10, 11, 12, 13, 20, 21, 22, 23];

    // dispatch
    let run_dispatch = |input: &[u8]| {
        vk.dispatch(DispatchRequest {
            spirv: &spv,
            binding_plan: &meta.binding_plan,
            workgroups: [1, 1, 1],
            inputs: &[input, &[]],
            output_sizes: &[0, 32],
            push_constants: &[],
            entry_point: &meta.entry_point,
        })
    };
    expect_len20("dispatch", run_dispatch(&bad));
    assert_eq!(u32s(&run_dispatch(&good).expect("32-byte binding dispatches")[1]), want, "dispatch result");

    // dispatch_handle
    let handle = vk.prepare_kernel(&spv, &meta.binding_plan, meta.push_constant_total_bytes, &meta.entry_point).expect("prepare");
    expect_len20("dispatch_handle", vk.dispatch_handle(&handle, (1, 1, 1), &[&bad, &[]], &[0, 32], &[]));
    let out = vk.dispatch_handle(&handle, (1, 1, 1), &[&good, &[]], &[0, 32], &[]).expect("32-byte binding dispatches");
    assert_eq!(u32s(&out[1]), want, "dispatch_handle result");

    // upload_resident
    expect_len20("upload_resident", vk.upload_resident(&handle, &[&bad, &[]], &[0, 32]).map(|_| ()));
    let res = vk.upload_resident(&handle, &[&good, &[]], &[0, 32]).expect("32-byte binding uploads");
    drop(res);

    // The MCP bench_variant tool.
    let tune = fixture("cu_vload4_tune.axc");
    let bad_req = serde_json::json!({
        "jsonrpc": "2.0", "id": 1, "method": "bench_variant",
        "params": { "source": tune, "assignments": { "workgroup_x": 64 }, "input_sizes": [20, 4096], "sample_count": 3 }
    });
    let resp = mcp_call(&bad_req);
    assert!(!resp["error"].is_null(), "bench_variant with a 20-byte binding must fail: {resp}");
    assert!(resp["error"].to_string().contains("VectorBufferSizeNotMultipleOf16"), "{}", resp["error"]);
    let ok_req = serde_json::json!({
        "jsonrpc": "2.0", "id": 2, "method": "bench_variant",
        "params": { "source": tune, "assignments": { "workgroup_x": 64 }, "input_sizes": [4096, 4096], "sample_count": 3 }
    });
    let resp = mcp_call(&ok_req);
    assert!(resp["error"].is_null(), "the same kernel with a 4096-byte binding runs: {resp}");

    // `axc optimize` fixes every buffer at 4096 bytes, so a 20-byte binding cannot be produced
    // through it; its valid path (the same kernel, 4096 bytes) must still run to completion.
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("vload4_tune.axc");
    std::fs::write(&input, &tune).unwrap();
    let out = Command::new(axc_binary_path())
        .args(["optimize", input.to_str().unwrap(), "-o", dir.path().join("w.spv").to_str().unwrap()])
        .output()
        .expect("spawn axc optimize");
    assert!(out.status.success(), "axc optimize on a vload4 kernel with 4096-byte bindings: {}", String::from_utf8_lossy(&out.stderr));
}

// ── AT-3087c ────────────────────────────────────────────────────────────────

#[test]
#[ignore]
fn at_3087c_shuffle_kernel_prepares_through_the_raw_path_and_records_the_requirement() {
    let Some(vk) = leg("AT-3087c") else { return };
    let (spv, meta) = compile(&fixture("cu_shuffle.axc"), Some("shuffle_u32"));
    let handle = vk
        .prepare_kernel(&spv, &meta.binding_plan, meta.push_constant_total_bytes, &meta.entry_point)
        .expect("Lavapipe reports the SHUFFLE bit, so the raw path accepts the kernel");
    assert!(handle.requirements().uses_shuffle, "the handle records `uses_shuffle`");
    assert!(handle.requirements().required_subgroup_size.is_none());
}

// ── AT-3088 ─────────────────────────────────────────────────────────────────

#[test]
#[ignore]
fn at_3088_vload4_fixture_is_bit_exact_against_the_cpu() {
    let Some(vk) = leg("AT-3088") else { return };
    let n = 256usize;
    let data: Vec<u32> = (0..n * 4).map(|i| (i as u32).wrapping_mul(2654435761).rotate_left(7)).collect();
    for (kernel, stride_out) in [("vload4_u32", 5usize), ("vload4_i32", 5), ("vload4_f32", 5)] {
        let (spv, meta) = compile(&fixture("cu_vload4.axc"), Some(kernel));
        // f32 inputs: keep every bit pattern finite so the comparison is exact either way.
        let input: Vec<u32> = if kernel == "vload4_f32" { data.iter().map(|b| f32::from_bits(b & 0x3FFF_FFFF).to_bits()).collect() } else { data.clone() };
        let out = vk
            .dispatch(DispatchRequest {
                spirv: &spv,
                binding_plan: &meta.binding_plan,
                workgroups: [(n / 64) as u32, 1, 1],
                inputs: &[&bytes_u32(&input), &[]],
                output_sizes: &[0, n * stride_out * 4],
                push_constants: &[],
                entry_point: &meta.entry_point,
            })
            .unwrap_or_else(|e| panic!("{kernel}: {e:?}"));
        let got = u32s(&out[1]);
        for g in 0..n {
            let want = [input[4 * g], input[4 * g + 1], input[4 * g + 2], input[4 * g + 3], input[4 * g + 1]];
            assert_eq!(&got[g * 5..g * 5 + 5], &want, "{kernel} thread {g}");
        }
    }
    // Read-write buffer with scalar stores.
    let (spv, meta) = compile(&fixture("cu_vload4.axc"), Some("vload4_rw_f32"));
    let input: Vec<f32> = (0..n * 4).map(|i| i as f32 * 0.5 - 100.0).collect();
    let ib: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
    let out = vk
        .dispatch(DispatchRequest {
            spirv: &spv,
            binding_plan: &meta.binding_plan,
            workgroups: [(n / 64) as u32, 1, 1],
            inputs: &[&ib, &[]],
            output_sizes: &[n * 16, n * 4],
            push_constants: &[],
            entry_point: &meta.entry_point,
        })
        .expect("vload4_rw_f32");
    let buf: Vec<f32> = u32s(&out[0]).into_iter().map(f32::from_bits).collect();
    for g in 0..n {
        for j in 0..4 {
            assert_eq!(buf[4 * g + j].to_bits(), (input[4 * g + 3 - j] * 2.0).to_bits(), "rw buf thread {g} element {j}");
        }
    }
}

// ── AT-3087g: the required-size pipeline under the validation layer ─────────

/// The child half: runs only when `AXC_CU2_CHILD=3087g`, in a process the parent started with the
/// validation layer loaded.
#[test]
#[ignore]
fn at_3087g_child() {
    if std::env::var("AXC_CU2_CHILD").as_deref() != Ok("3087g") {
        return;
    }
    let vk = VulkanContext::new().expect("Vulkan");
    let p = vk.subgroup_props();
    assert!(p.size_control_enabled && p.compute_full_subgroups_enabled, "the device must report and enable subgroup size control: {p:?}");
    let min = p.min_subgroup_size;
    let src = probe_source(min);
    let (spv, meta) = compile(&src, None);
    let h = vk
        .prepare_kernel_with_required_subgroup_size_for_test(&spv, &meta.binding_plan, meta.push_constant_total_bytes, &meta.entry_point, min)
        .unwrap_or_else(|e| panic!("required-size pipeline of size {min}: {e:?}"));
    drop(h);
    println!("AT-3087g-child: built a pipeline with requiredSubgroupSize={min}");
}

/// The AT-3087g kernel: one shuffle and one reduce, so the module needs GroupNonUniformShuffle and
/// GroupNonUniformArithmetic (B2: and declares no OpExtension).
fn probe_source(min: u32) -> String {
    format!(
        "@kernel @workgroup({min}, 1, 1) fn probe_kernel(out: buffer[u32]) -> void {{ \
         let g: u32 = gid(0u32); let s: u32 = subgroup_shuffle(g, 0u32); \
         let r: u32 = subgroup_reduce_add(s); out[g] = r; return; }}"
    )
}

/// Opcodes of every instruction after the 5-word header.
fn opcodes(w: &[u32]) -> Vec<u16> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < w.len() {
        let wc = (w[i] >> 16) as usize;
        assert!(wc > 0 && i + wc <= w.len(), "malformed instruction stream at word {i}");
        out.push((w[i] & 0xFFFF) as u16);
        i += wc;
    }
    out
}

fn run_child(extra_env: &[(&str, &str)]) -> (bool, String) {
    let exe = std::env::current_exe().unwrap();
    let mut cmd = Command::new(exe);
    cmd.args(["at_3087g_child", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env("AXC_CU2_CHILD", "3087g")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LOADER_DEBUG", "layer");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn the child test");
    let all = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    (out.status.success(), all)
}

#[test]
#[ignore]
fn at_3087g_required_size_pipeline_has_no_validation_errors_and_the_control_has_one() {
    let Some(_vk) = leg("AT-3087g") else { return };
    // Fails (does not skip) when the layer is not installed.
    assert!(
        std::path::Path::new("/usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json").exists(),
        "AT-3087g: the Khronos validation layer is not installed (package vulkan-validationlayers); this test fails instead of skipping"
    );
    // B2: a word scan of the module under test finds zero OpExtension, and the shuffle and the reduce are there.
    {
        let (spv, _meta) = compile(&probe_source(8), None);
        let ops = opcodes(&spv);
        assert!(ops.contains(&345), "OpGroupNonUniformShuffle expected");
        assert!(ops.contains(&349), "OpGroupNonUniformIAdd expected");
        assert_eq!(ops.iter().filter(|o| **o == 10).count(), 0, "zero OpExtension expected");
    }
    let (ok, all) = run_child(&[]);
    assert!(
        all.contains("Insert instance layer \"VK_LAYER_KHRONOS_validation\""),
        "the validation layer did not load:\n{all}"
    );
    assert!(ok, "the child run failed:\n{all}");
    assert!(all.contains("built a pipeline with requiredSubgroupSize="), "{all}");
    let errors: Vec<&str> = all.lines().filter(|l| l.contains("Validation Error")).collect();
    assert!(errors.is_empty(), "validation errors under the required-size pipeline:\n{}", errors.join("\n"));

    // Positive control: with the feature left disabled on the device, the same pNext must be reported.
    let (_ok, control) = run_child(&[("AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL", "1")]);
    assert!(
        control.contains("VUID-VkPipelineShaderStageCreateInfo-pNext-02755"),
        "the control run must print VUID-VkPipelineShaderStageCreateInfo-pNext-02755, so that zero errors above means something:\n{control}"
    );
}
