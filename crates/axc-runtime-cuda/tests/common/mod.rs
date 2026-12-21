//! Shared helpers for the GPU tests of `axc-runtime-cuda`.
//!
//! Gating (design section 10): a CUDA test is `#[ignore]` and returns early only when
//! `AXC_ENABLE_CUDA_TESTS` is unset (any value but 1 fails). When it is 1, any failure to initialise CUDA fails the test.
#![allow(dead_code)]

use axc_codegen_cuda::{CudaCodegenOptions, CudaKernelArtifact};
use axc_runtime_cuda::{set_process_alloc_cap, CudaContext, CudaContextOptions};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};

/// One GPU test at a time per test binary: several tests read the process-wide byte counter.
static GPU_LOCK: Mutex<()> = Mutex::new(());

/// True when `AXC_ENABLE_CUDA_TESTS=1`, false when unset. Any other value FAILS the test: a typo such
/// as `true` or `0` must not look like a green skip (W13).
pub fn enabled() -> bool {
    match std::env::var("AXC_ENABLE_CUDA_TESTS") {
        Err(_) => false,
        Ok(v) if v == "1" => true,
        Ok(v) => panic!("AXC_ENABLE_CUDA_TESTS is set to `{v}`; set to 1 or unset"),
    }
}

/// `None` (test returns early) when the gate is unset, else the lock held for the whole test.
pub fn gate(test: &str) -> Option<MutexGuard<'static, ()>> {
    if !enabled() {
        eprintln!("{test}: AXC_ENABLE_CUDA_TESTS not set; skipping");
        return None;
    }
    Some(GPU_LOCK.lock().unwrap_or_else(|p| p.into_inner()))
}

/// The 1 GiB cap every test runs under (design section 10).
pub const TEST_CAP: u64 = 1 << 30;

/// A context for tests; failure to create one is a test failure.
pub fn context() -> CudaContext {
    set_process_alloc_cap(TEST_CAP);
    CudaContext::new(CudaContextOptions::default())
        .unwrap_or_else(|e| panic!("AXC_ENABLE_CUDA_TESTS=1 but CUDA cannot be initialised: {e}"))
}

pub fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

pub fn fixture_source(file: &str) -> String {
    let p = repo_root().join("crates/axc-driver/tests/fixtures/cuda").join(file);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {p:?}: {e}"))
}

pub fn example_source(file: &str) -> String {
    let p = repo_root().join("examples").join(file);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {p:?}: {e}"))
}

/// Emit CUDA for one kernel of `src`.
pub fn emit(src: &str, kernel: &str) -> CudaKernelArtifact {
    axc_driver::compile_source_cuda(src, Some(kernel), &CudaCodegenOptions::default())
        .unwrap_or_else(|e| panic!("kernel `{kernel}` must compile for CUDA: {e}"))
}

/// Emit CUDA for one kernel of `src` with explicit codegen options.
pub fn emit_with(src: &str, kernel: &str, opts: &CudaCodegenOptions) -> CudaKernelArtifact {
    axc_driver::compile_source_cuda(src, Some(kernel), opts)
        .unwrap_or_else(|e| panic!("kernel `{kernel}` must compile for CUDA: {e}"))
}

/// Little-endian byte helpers.
pub fn bytes_u32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
pub fn bytes_i32(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
pub fn bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
pub fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
pub fn i32s(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
pub fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// A push-constant blob builder: scalars written by parameter name at their std430 offsets.
pub struct Push<'a> {
    meta: &'a axc_codegen_cuda::CudaKernelMeta,
    blob: Vec<u8>,
}

impl<'a> Push<'a> {
    pub fn new(meta: &'a axc_codegen_cuda::CudaKernelMeta) -> Self {
        Push { meta, blob: vec![0; meta.binding_plan.push_constant_total_bytes as usize] }
    }
    pub fn set(mut self, name: &str, bytes: &[u8]) -> Self {
        let s = self
            .meta
            .binding_plan
            .scalars
            .iter()
            .find(|s| s.name == name)
            .unwrap_or_else(|| panic!("no scalar parameter `{name}`"));
        let o = s.offset as usize;
        self.blob[o..o + bytes.len()].copy_from_slice(bytes);
        self
    }
    pub fn u32(self, name: &str, v: u32) -> Self {
        self.set(name, &v.to_le_bytes())
    }
    pub fn build(self) -> Vec<u8> {
        self.blob
    }
}
