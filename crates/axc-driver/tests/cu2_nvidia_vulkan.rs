//! CU2 NVIDIA-Vulkan tests: AT-3087e (the linear-layout probe and the required-size pipeline) and
//! AT-3087f (the same under the Khronos validation layer, with a positive control).
//!
//! Gated by `AXC_ENABLE_GPU_TESTS=1`. The device must be an NVIDIA one (vendorID 0x10DE); on any
//! other device (the Lavapipe CI leg runs every `--ignored` test) they return at once, because
//! design AT-3087e/f belong to the NVIDIA workstation only. AT-3087g is the Lavapipe counterpart.

use axc_driver::compile_source_with_meta_kernel;
use axc_runtime::layout_probe::layout_probe_run_count;
use axc_runtime::{VulkanContext, DispatchRequest};
use std::path::PathBuf;
use std::process::Command;

fn nvidia(test: &str) -> Option<VulkanContext> {
    if !axc_runtime::gpu_tests_enabled() {
        eprintln!("{test}: AXC_ENABLE_GPU_TESTS != 1; skipping");
        return None;
    }
    let vk = VulkanContext::new().unwrap_or_else(|e| panic!("{test}: AXC_ENABLE_GPU_TESTS=1 but Vulkan cannot be initialised: {e:?}"));
    if vk.vendor_id() != 0x10DE {
        eprintln!("{test}: `{}` is not an NVIDIA device; skipping (NVIDIA workstation test)", vk.physical_device_name());
        return None;
    }
    assert_eq!(vk.subgroup_size(), 32, "{test}: NVIDIA reports 32-lane subgroups");
    Some(vk)
}

fn fixture(name: &str) -> String {
    let p = format!("{}/tests/fixtures/cuda/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {p}: {e}"))
}

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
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

fn sg32_with(workgroup: u32, body_tweak: &str) -> String {
    fixture("cu_subgroup_size32.axc")
        .replace("@workgroup(64, 1, 1)", &format!("@workgroup({workgroup}, 1, 1)"))
        .replace("31u32 - lane", body_tweak)
}

#[test]
#[ignore]
fn at_3087e_layout_probe_passes_and_is_cached() {
    let Some(vk) = nvidia("AT-3087e") else { return };
    let p = vk.subgroup_props();
    let covers = p.size_control_enabled
        && p.compute_full_subgroups_enabled
        && p.min_subgroup_size <= 32
        && 32 <= p.max_subgroup_size
        && p.compute_in_required_size_stages;
    eprintln!(
        "AT-3087e: required-size pipeline path {} (subgroupSizeControl enabled: {}, computeFullSubgroups enabled: {}, min {} max {}, compute in required-size stages: {})",
        if covers { "TAKEN" } else { "NOT taken (plain pipeline, subgroupSize == 32 checked)" },
        p.size_control_enabled, p.compute_full_subgroups_enabled, p.min_subgroup_size, p.max_subgroup_size, p.compute_in_required_size_stages
    );
    for wg in [32u32, 160, 256, 384, 512] {
        let before = layout_probe_run_count();
        let src = sg32_with(wg, "31u32 - lane");
        let (b, meta) = compile_source_with_meta_kernel(&src, Some("sg32_mirror"), false).unwrap_or_else(|e| panic!("wg {wg}: {e}"));
        let spv = words(&b);
        let h = vk
            .prepare_kernel(&spv, &meta.binding_plan, meta.push_constant_total_bytes, &meta.entry_point)
            .unwrap_or_else(|e| panic!("workgroup {wg}: the layout probe must pass: {e:?}"));
        assert_eq!(layout_probe_run_count(), before + 1, "workgroup {wg}: the first prepare runs one probe");
        assert_eq!(h.requirements().required_subgroup_size, Some(32));
        // The kernel cache: a second prepare of the same module runs no probe.
        let _h2 = vk.prepare_kernel(&spv, &meta.binding_plan, meta.push_constant_total_bytes, &meta.entry_point).unwrap();
        assert_eq!(layout_probe_run_count(), before + 1, "workgroup {wg}: a second prepare runs no probe");
        // The probe's own cache: a different module with the same workgroup shape reuses the result.
        let src2 = sg32_with(wg, "30u32 - lane + 1u32");
        let (b2, meta2) = compile_source_with_meta_kernel(&src2, Some("sg32_mirror"), false).unwrap();
        let spv2 = words(&b2);
        assert_ne!(spv, spv2);
        let _h3 = vk.prepare_kernel(&spv2, &meta2.binding_plan, meta2.push_constant_total_bytes, &meta2.entry_point).unwrap();
        assert_eq!(layout_probe_run_count(), before + 1, "workgroup {wg}: the probe result is cached per shape");

        // And the kernel still runs correctly.
        let n = wg as usize * 4;
        let input: Vec<u32> = (0..n as u32).map(|i| i.wrapping_mul(2654435761)).collect();
        let ib: Vec<u8> = input.iter().flat_map(|x| x.to_le_bytes()).collect();
        let out = vk
            .dispatch_handle(&h, (4, 1, 1), &[&ib, &[]], &[0, n * 4], &[])
            .unwrap_or_else(|e| panic!("workgroup {wg}: dispatch {e:?}"));
        let got = words(&out[1]);
        for g in 0..n {
            let w = g / 32 * 32;
            assert_eq!(got[g], input[w + 31 - g % 32], "workgroup {wg} thread {g}");
        }
    }
}

// ── AT-3087f ────────────────────────────────────────────────────────────────

fn axc_binary_path() -> PathBuf {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).ancestors().nth(2).expect("workspace root").to_path_buf();
    let bin = root.join("target").join("debug").join("axc");
    if !bin.exists() {
        let st = Command::new("cargo").args(["build", "-p", "axc-driver"]).current_dir(&root).status().expect("cargo build");
        assert!(st.success(), "cargo build -p axc-driver failed");
    }
    bin
}

/// The child half of the positive control: runs only when `AXC_CU2_CHILD=3087f`.
#[test]
#[ignore]
fn at_3087f_child() {
    if std::env::var("AXC_CU2_CHILD").as_deref() != Ok("3087f") {
        return;
    }
    let vk = VulkanContext::new().expect("Vulkan");
    let src = fixture("cu_subgroup_size32.axc");
    let (b, meta) = compile_source_with_meta_kernel(&src, Some("sg32_mirror"), false).unwrap();
    let spv = words(&b);
    let h = vk
        .prepare_kernel_with_required_subgroup_size_for_test(&spv, &meta.binding_plan, meta.push_constant_total_bytes, &meta.entry_point, 32)
        .unwrap_or_else(|e| panic!("required-size pipeline: {e:?}"));
    drop(h);
    let _ = DispatchRequest { spirv: &spv, binding_plan: &meta.binding_plan, workgroups: [1, 1, 1], inputs: &[], output_sizes: &[], push_constants: &[], entry_point: "main" };
    println!("AT-3087f-child: built a pipeline with requiredSubgroupSize=32");
}

/// The layer installed on the workstation (Vulkan header 275) predates VK_NV_cooperative_matrix2 and
/// reports its structure types (1000593000 in the device create chain, 1000593002 in the properties
/// chain) as unknown, at every device creation, whatever the kernel. That is the layer's age, not a
/// finding about CU2 (the Lavapipe leg, AT-3087g, runs with no such filter); the same filter is
/// documented in `rewrite_verify_cli.rs`. Every other `Validation Error` line counts.
fn layer_too_old_for_nv_coopmat2(line: &str) -> bool {
    (line.contains("VUID-VkPhysicalDeviceProperties2-pNext-pNext") || line.contains("VUID-VkDeviceCreateInfo-pNext-pNext"))
        && (line.contains("unknown VkStructureType (1000593000)") || line.contains("unknown VkStructureType (1000593002)"))
}

#[test]
#[ignore]
fn at_3087f_required_size_path_has_zero_validation_errors_and_the_control_has_one() {
    let Some(_vk) = nvidia("AT-3087f") else { return };
    assert!(
        std::path::Path::new("/usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json").exists(),
        "AT-3087f: the Khronos validation layer is not installed (package vulkan-validationlayers); this test fails instead of skipping"
    );
    // B2: the module of the kernel under test has a shuffle and a reduce, and a word scan finds no
    // OpExtension (opcode 10) in it: `SPV_KHR_shader_subgroup_*` are GLSL names, not SPIR-V extensions.
    {
        let mut a = std::collections::BTreeMap::new();
        a.insert("workgroup_x".to_string(), 64_i64);
        let src = axc_driver::substitute_strategy_holes(&fixture("cu_sg32_tune.axc"), &a);
        let (b, _meta) = compile_source_with_meta_kernel(&src, None, false).unwrap();
        let ops = opcodes(&words(&b));
        assert!(ops.contains(&345), "OpGroupNonUniformShuffle expected in the module");
        assert!(ops.contains(&349), "OpGroupNonUniformIAdd (the reduce) expected in the module");
        assert_eq!(ops.iter().filter(|o| **o == 10).count(), 0, "a word scan must find zero OpExtension");
    }
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("sg32_tune.axc");
    std::fs::write(&input, fixture("cu_sg32_tune.axc")).unwrap();
    let out = Command::new(axc_binary_path())
        .args(["optimize", input.to_str().unwrap(), "-o", dir.path().join("w.spv").to_str().unwrap()])
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LOADER_DEBUG", "layer")
        .env("AXC_TRACE_PIPELINE", "1")
        .output()
        .expect("spawn axc optimize");
    let all = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(all.contains("Insert instance layer \"VK_LAYER_KHRONOS_validation\""), "the validation layer did not load:\n{all}");
    assert!(out.status.success(), "axc optimize failed:\n{all}");
    let errors: Vec<&str> = all.lines().filter(|l| l.contains("Validation Error")).filter(|l| !layer_too_old_for_nv_coopmat2(l)).collect();
    assert!(errors.is_empty(), "validation errors:\n{}", errors.join("\n"));
    assert!(
        all.contains("required_subgroup_size=32 full_subgroups=true"),
        "the required-size pipeline path was not taken (AXC_TRACE_PIPELINE line missing):\n{all}"
    );

    // Positive control: the required-size pNext on a context whose subgroup size control was left
    // disabled must produce the VUID, otherwise zero errors above could be a swallowed message.
    let exe = std::env::current_exe().unwrap();
    let ctl = Command::new(exe)
        .args(["at_3087f_child", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env("AXC_CU2_CHILD", "3087f")
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LOADER_DEBUG", "layer")
        .env("AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL", "1")
        .output()
        .expect("spawn the child test");
    let ctl_all = format!("{}\n{}", String::from_utf8_lossy(&ctl.stdout), String::from_utf8_lossy(&ctl.stderr));
    assert!(
        ctl_all.contains("VUID-VkPipelineShaderStageCreateInfo-pNext-02755"),
        "the control run must print VUID-VkPipelineShaderStageCreateInfo-pNext-02755:\n{ctl_all}"
    );
}
