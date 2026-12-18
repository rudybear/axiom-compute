//! The CUDA metadata sidecar (design §3.3).
//!
//! `schema_version` is 1001. The Vulkan sidecar loader accepts schema versions 1..=5 only, so
//! a CUDA sidecar can never be mistaken for a Vulkan one.

use axc_hir::ParamBindingPlan;

/// `CudaKernelMeta::schema_version` for every sidecar this crate writes.
pub const CUDA_META_SCHEMA_VERSION: u32 = 1001;

/// The compute capability every emitted kernel needs (`__reduce_*_sync` is 8.0).
pub const MIN_COMPUTE_CAPABILITY: (u32, u32) = (8, 0);

/// Codegen options echoed into the sidecar so a runtime cache key can include them.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaCodegenOptionsMeta {
    /// `__builtin_assume_aligned(p, 16)` was emitted for every buffer.
    pub assume_buffer_align_16: bool,
}

/// One entry of the CUDA signature, in declaration order.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaParamKind {
    /// A buffer; `buffer_position` indexes `binding_plan.buffers`.
    Buffer { buffer_position: u32 },
    /// A by-value scalar; `member_index` indexes `binding_plan.scalars`.
    Scalar { member_index: u32 },
}

/// Everything a host needs to launch an emitted kernel.
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct CudaKernelMeta {
    /// [`CUDA_META_SCHEMA_VERSION`].
    pub schema_version: u32,
    /// Kernel name as written in the source.
    pub kernel_name: String,
    /// The `extern "C"` symbol: `axk_` + the kernel name.
    pub entry_point: String,
    /// `@workgroup` (the CUDA block size).
    pub workgroup_size: [u32; 3],
    /// The same binding plan the Vulkan path uses (std430 push-constant offsets).
    pub binding_plan: ParamBindingPlan,
    /// Order of the CUDA kernel parameters.
    pub param_order: Vec<CudaParamKind>,
    /// Buffer positions read with 16-byte vector loads (`vload4` sources; empty when there are none).
    pub vector_buffers: Vec<u32>,
    /// Size of the single shared arena actually emitted (not a raw sum of arrays).
    pub shared_memory_bytes: u32,
    /// The emitted source contains a `__*_sync` warp intrinsic. `subgroup_elect` alone is false.
    pub uses_warp_collectives: bool,
    /// Lowest compute capability that can run the kernel.
    pub min_compute_capability: (u32, u32),
    /// xxh3-64 of the emitted CUDA source text.
    pub source_hash: u64,
    /// The options the source was generated with.
    pub codegen_options: CudaCodegenOptionsMeta,
}

impl CudaKernelMeta {
    /// Pretty JSON, the sidecar's on-disk form. Deterministic.
    pub fn to_json_pretty(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schema_version_is_outside_the_vulkan_range() {
        assert!(!(1..=5).contains(&CUDA_META_SCHEMA_VERSION));
        assert_eq!(CUDA_META_SCHEMA_VERSION, 1001);
    }

    #[test]
    fn param_kind_roundtrips() {
        let k = CudaParamKind::Buffer { buffer_position: 2 };
        let s = serde_json::to_string(&k).unwrap();
        assert_eq!(serde_json::from_str::<CudaParamKind>(&s).unwrap(), k);
    }
}
