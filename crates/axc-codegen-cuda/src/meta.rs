//! The CUDA metadata sidecar (design §3.3).
//!
//! `schema_version` is 1001, or 1002 for a kernel with `@hoist_index_base` rewritten reads (E1, design 4).
//! The Vulkan sidecar loader accepts schema versions 1..=5 only, so a CUDA sidecar can never be mistaken for a Vulkan one.

use axc_hir::ParamBindingPlan;

/// `CudaKernelMeta::schema_version` for every sidecar this crate writes.
pub const CUDA_META_SCHEMA_VERSION: u32 = 1001;

/// `CudaKernelMeta::schema_version` of a kernel with at least one `@hoist_index_base` site (E1). A runtime that
/// predates E1 compares against 1001 strictly and refuses it: fail closed.
pub const CUDA_META_SCHEMA_INDEX_BASE: u32 = 1002;

fn is_false(b: &bool) -> bool {
    !*b
}

/// The compute capability every emitted kernel needs (`__reduce_*_sync` is 8.0).
pub const MIN_COMPUTE_CAPABILITY: (u32, u32) = (8, 0);

/// Codegen options echoed into the sidecar so a runtime cache key can include them.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaCodegenOptionsMeta {
    /// `__builtin_assume_aligned(p, 16)` was emitted for every buffer.
    pub assume_buffer_align_16: bool,
    /// E1: the checked build (`--cuda-check-index-wrap`) was emitted. Absent from the JSON when false.
    #[serde(default, skip_serializing_if = "is_false")]
    pub check_index_wrap: bool,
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
    /// E1: one entry per `@hoist_index_base` annotation with rewritten reads. Absent from the JSON when empty,
    /// so every 1001 sidecar is byte-identical to its pre-E1 form. It must stay the LAST field (serde writes
    /// struct order).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub index_base_hoists: Vec<IndexBaseHoistMeta>,
}

/// Which units a hoisted buffer's index counts in.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum IndexBaseViewMeta {
    Vec4,
    Scalar,
}

/// The status of the bound: always trusted (design 3.2).
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum BoundStatusMeta {
    Trusted,
}

/// A bound term. `Scalar.member_index` indexes `binding_plan.scalars` (the push-constant slot).
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum BoundTermMeta {
    Lit(u64),
    Scalar { member_index: u32, name: String },
    Add(Box<BoundTermMeta>, Box<BoundTermMeta>),
    Mul(Box<BoundTermMeta>, Box<BoundTermMeta>),
    Div(Box<BoundTermMeta>, Box<BoundTermMeta>),
}

/// One `@hoist_index_base` claim, as a host must check it at every launch (design 3.3 and 3.7).
#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct IndexBaseHoistMeta {
    pub buffer_position: u32,
    pub param: String,
    pub view: IndexBaseViewMeta,
    pub sites: u32,
    pub bound: BoundTermMeta,
    pub bound_text: String,
    pub bound_status: BoundStatusMeta,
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
        assert!(!(1..=5).contains(&CUDA_META_SCHEMA_INDEX_BASE));
        assert_eq!(CUDA_META_SCHEMA_INDEX_BASE, 1002);
    }

    #[test]
    fn param_kind_roundtrips() {
        let k = CudaParamKind::Buffer { buffer_position: 2 };
        let s = serde_json::to_string(&k).unwrap();
        assert_eq!(serde_json::from_str::<CudaParamKind>(&s).unwrap(), k);
    }
}
