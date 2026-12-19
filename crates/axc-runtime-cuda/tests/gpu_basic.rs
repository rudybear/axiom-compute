//! CU1b GPU tests: context, NVRTC compile check, and a first launch. AT-3056, AT-3057.

mod common;

use axc_runtime_cuda::{CompiledImage, CudaCompileOptions};
use common::*;

// AT-3056
#[test]
#[ignore]
fn at_3056_context_reports_the_device_and_toolchain() {
    let Some(_g) = gate("AT-3056") else { return };
    let ctx = context();
    let info = ctx.device_info();
    eprintln!("AT-3056: device={} cc={:?} nvrtc={:?} at {:?} driver={}", info.name, info.compute_capability, info.nvrtc_version, info.nvrtc_path, info.driver_version);
    // The reported capability must be what the device itself answers, on any machine: compare with
    // the toolkit's own device query (`__nvcc_device_query` prints major * 10 + minor).
    assert!(info.compute_capability >= (8, 0), "the backend needs compute capability 8.0 or newer");
    let queried: u32 = toolkit_device_query();
    assert_eq!(
        info.compute_capability.0 * 10 + info.compute_capability.1,
        queried,
        "CudaDeviceInfo::compute_capability must equal the toolkit's device query"
    );
    assert_eq!(info.warp_size, 32);
    assert!(info.sm_count > 0 && info.max_threads_per_block >= 1024);
    assert!(info.nvrtc_version.0 >= 12);
    assert!(!info.nvrtc_path.as_os_str().is_empty());
    assert!(!info.pci_bus_id.is_empty());
    assert!(info.total_mem_bytes > 1 << 30);
    // Every symbol resolved: CudaContext::new fails with SymbolMissing otherwise, and a launch works.
    let art = emit(&example_source("vector_add.axc"), "vector_add");
    let k = ctx.load_kernel(&art, &CudaCompileOptions::default()).expect("loads");
    // The image follows the device: a cubin for exactly its architecture when the NVRTC in use lists
    // it (asked of the library directly), else PTX for a virtual architecture not above the device.
    let nvrtc = axc_runtime_cuda::Nvrtc::open(&info.nvrtc_path.to_string_lossy()).expect("the NVRTC the context reports opens");
    let listed: Vec<u32> = nvrtc.supported_archs().expect("NVRTC lists its architectures");
    match k.image() {
        CompiledImage::Cubin { arch } => {
            assert_eq!(arch, info.compute_capability, "a cubin must be for the device's own architecture");
            assert!(listed.contains(&queried), "a cubin for sm_{queried} needs NVRTC to list it: {listed:?}");
        }
        CompiledImage::Ptx { virtual_arch } => {
            assert!(!listed.contains(&queried), "NVRTC lists sm_{queried}, so the image must be a cubin, not PTX");
            assert!(virtual_arch <= info.compute_capability && listed.contains(&(virtual_arch.0 * 10 + virtual_arch.1)));
        }
    }
}

/// Compute capability of the device under test as the CUDA toolkit reports it (`__nvcc_device_query`,
/// next to `nvcc`): an answer that does not pass through this crate. The tool reports the first
/// visible device, so it is run with `CUDA_VISIBLE_DEVICES` narrowed to the device that
/// `AXC_CUDA_DEVICE_INDEX` selects (CUDA ordinals index the visible list). A missing tool, an index
/// outside the visible list, or output that is not one number fails the test; nothing is skipped.
fn toolkit_device_query() -> u32 {
    let index: usize = match std::env::var("AXC_CUDA_DEVICE_INDEX") {
        Ok(v) => v.trim().parse().unwrap_or_else(|_| panic!("AXC_CUDA_DEVICE_INDEX=`{v}` is not a device ordinal")),
        Err(_) => 0,
    };
    let visible: String = match std::env::var("CUDA_VISIBLE_DEVICES") {
        Ok(list) => list
            .split(',')
            .nth(index)
            .unwrap_or_else(|| panic!("AT-3056: device {index} is outside CUDA_VISIBLE_DEVICES=`{list}`"))
            .trim()
            .to_owned(),
        Err(_) => index.to_string(),
    };
    let mut dirs: Vec<std::path::PathBuf> = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()).collect();
    dirs.push("/usr/local/cuda/bin".into());
    let tool = dirs
        .iter()
        .map(|d| d.join("__nvcc_device_query"))
        .find(|p| p.is_file())
        .expect("AT-3056 needs the CUDA toolkit's __nvcc_device_query (on PATH or in /usr/local/cuda/bin)");
    let out = std::process::Command::new(&tool).env("CUDA_VISIBLE_DEVICES", &visible).output().unwrap_or_else(|e| panic!("cannot run {tool:?}: {e}"));
    assert!(out.status.success(), "{tool:?} failed: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    text.trim().parse().unwrap_or_else(|_| panic!("{tool:?} printed `{text}`, expected a number such as 120"))
}

// AT-3057: with the CUDA gate on, a missing NVRTC is an error, never a skip.
#[test]
#[ignore]
fn at_3057_missing_nvrtc_is_an_error_not_a_skip() {
    let Some(_g) = gate("AT-3057") else { return };
    let opts = axc_runtime_cuda::CudaContextOptions {
        nvrtc_lib: Some("/nonexistent/libnvrtc.so.12".into()),
        ..Default::default()
    };
    match axc_runtime_cuda::CudaContext::new(opts) {
        Err(axc_runtime_cuda::CudaError::LibraryNotFound { lib, .. }) => assert_eq!(lib, "libnvrtc"),
        Err(other) => panic!("expected LibraryNotFound, got {other}"),
        Ok(_) => panic!("a bogus NVRTC path must not produce a context"),
    }
    // And `context()`, which every other CUDA test uses, panics (fails the test) on any such error.
    let r = std::panic::catch_unwind(|| {
        std::env::set_var("AXC_NVRTC_LIB", "/nonexistent/libnvrtc.so.12");
        let _ = context();
    });
    std::env::remove_var("AXC_NVRTC_LIB");
    assert!(r.is_err(), "context() must fail the test when NVRTC is missing");
}
