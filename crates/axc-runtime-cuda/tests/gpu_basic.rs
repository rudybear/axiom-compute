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
    // the toolkit's own device query (`__nvcc_device_query` prints major * 10 + minor of device 0).
    assert!(info.compute_capability >= (8, 0), "the backend needs compute capability 8.0 or newer");
    if std::env::var("AXC_CUDA_DEVICE_INDEX").map(|v| v.trim() != "0").unwrap_or(false) {
        eprintln!("AT-3056: AXC_CUDA_DEVICE_INDEX selects another device; the toolkit query covers device 0 only");
    } else {
        let queried: u32 = toolkit_device_query();
        assert_eq!(
            info.compute_capability.0 * 10 + info.compute_capability.1,
            queried,
            "CudaDeviceInfo::compute_capability must equal the toolkit's device query"
        );
    }
    assert_eq!(info.warp_size, 32);
    assert!(info.sm_count > 0 && info.max_threads_per_block >= 1024);
    assert!(info.nvrtc_version.0 >= 12);
    assert!(!info.nvrtc_path.as_os_str().is_empty());
    assert!(!info.pci_bus_id.is_empty());
    assert!(info.total_mem_bytes > 1 << 30);
    // Every symbol resolved: CudaContext::new fails with SymbolMissing otherwise, and a launch works.
    let art = emit(&example_source("vector_add.axc"), "vector_add");
    let k = ctx.load_kernel(&art, &CudaCompileOptions::default()).expect("loads");
    // The image is a cubin for exactly the device's architecture (the installed NVRTC lists it).
    assert_eq!(k.image(), CompiledImage::Cubin { arch: info.compute_capability });
}

/// Compute capability of device 0 as the CUDA toolkit reports it (`__nvcc_device_query`, next to
/// `nvcc`): an answer that does not pass through this crate. A missing tool fails the test.
fn toolkit_device_query() -> u32 {
    let mut dirs: Vec<std::path::PathBuf> = std::env::split_paths(&std::env::var_os("PATH").unwrap_or_default()).collect();
    dirs.push("/usr/local/cuda/bin".into());
    let tool = dirs
        .iter()
        .map(|d| d.join("__nvcc_device_query"))
        .find(|p| p.is_file())
        .expect("AT-3056 needs the CUDA toolkit's __nvcc_device_query (on PATH or in /usr/local/cuda/bin)");
    let out = std::process::Command::new(&tool).output().unwrap_or_else(|e| panic!("cannot run {tool:?}: {e}"));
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
