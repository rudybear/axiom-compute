//! AXIOM-Compute CUDA C codegen (CU1a).
//!
//! Emits self-contained CUDA C text from the same typed HIR the SPIR-V backend consumes. The
//! text has no `#include`; a runtime (CU1b) compiles it with NVRTC. This crate is pure Rust
//! and needs no CUDA installation.
//!
//! * [`check_cuda_support`] lists everything a kernel uses that CUDA cannot emit.
//! * [`emit_cuda`] produces a [`CudaKernelArtifact`]: the `.cu` source plus its sidecar.

pub mod emit;
pub mod meta;
pub mod names;
pub mod prelude;
pub mod support;

pub use emit::{emit_cuda, CudaCodegenError, CudaCodegenOptions, CudaKernelArtifact};
pub use meta::{
    BoundStatusMeta, BoundTermMeta, CudaCodegenOptionsMeta, CudaKernelMeta, CudaParamKind, IndexBaseHoistMeta, IndexBaseViewMeta,
    CUDA_META_SCHEMA_INDEX_BASE, CUDA_META_SCHEMA_VERSION, MIN_COMPUTE_CAPABILITY,
};
pub use support::{arena_layout, check_cuda_support, ArenaLayout, CudaUnsupported, STATIC_SHARED_LIMIT_BYTES};
