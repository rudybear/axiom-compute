//! AXIOM-Compute CUDA runtime (stage CU1b).
//!
//! Loads libcuda, libnvrtc and (optionally) NVML at run time with `dlopen`; there is no build
//! script and no link-time CUDA dependency. A kernel emitted by `axc-codegen-cuda` is compiled
//! with NVRTC (through an on-disk cache), loaded, bound to device buffers, and launched on a
//! [`CommandStream`]. Every host transfer of a [`DeviceBuffer`] goes through a stream, so it is
//! ordered after the launches already enqueued there.
//!
//! Process-wide state: the allocation cap ([`set_process_alloc_cap`]) and the per-device
//! poisoned flag (a sticky CUDA error makes every context on that device return
//! [`CudaError::ContextPoisoned`]).

pub mod args;
pub mod bench;
pub mod buffer;
pub mod cache;
pub mod context;
pub mod error;
mod ffi;
pub mod index_base;
pub mod module;
pub mod nvml;
pub mod nvrtc;
pub mod stream;

pub use bench::{bench, bench_sync_each_pass, bench_sync_each_pass_spin, CudaBenchConfig, CudaBenchResult, IdlePolicy};
pub use buffer::{BufferRange, DeviceBuffer};
pub use context::{
    process_alloc_cap, process_live_alloc_bytes, set_process_alloc_cap, CudaContext, CudaContextOptions,
    CudaDeviceInfo, DEFAULT_ALLOC_CAP_BYTES,
};
pub use error::{CudaError, IndexBaseRefusal};
pub use module::{BoundKernel, CudaKernel};
pub use nvml::{evaluate_idle, IdleReport, IdleSamples, IdleVerdict};
pub use nvrtc::{select_image, CompiledImage, CudaCompileOptions, Nvrtc};
pub use stream::{elapsed_ns, CommandStream, CudaEvent, HostWait};
