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
    assert_eq!(info.compute_capability, (12, 0), "this workstation's GPU is sm_120");
    assert_eq!(info.warp_size, 32);
    assert!(info.sm_count > 0 && info.max_threads_per_block >= 1024);
    assert!(info.nvrtc_version.0 >= 12);
    assert!(!info.nvrtc_path.as_os_str().is_empty());
    assert!(!info.pci_bus_id.is_empty());
    assert!(info.total_mem_bytes > 1 << 30);
    // Every symbol resolved: CudaContext::new fails with SymbolMissing otherwise, and a launch works.
    let art = emit(&example_source("vector_add.axc"), "vector_add");
    let k = ctx.load_kernel(&art, &CudaCompileOptions::default()).expect("loads");
    assert_eq!(k.image(), CompiledImage::Cubin { arch: (12, 0) });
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
