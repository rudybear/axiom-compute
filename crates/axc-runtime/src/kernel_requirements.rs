//! What a compiled kernel needs from the device, read from the SPIR-V itself (CU2, §7.4).
//!
//! The carrier is the module: a runtime that holds only the words (the raw
//! `prepare_kernel` path, a hand-written harness, an MCP request) sees the same
//! requirements as one that also holds the sidecar. Three things are recorded:
//!
//! - `OpCapability GroupNonUniformShuffle`: the kernel uses `subgroup_shuffle*`, so the
//!   device must report `VK_SUBGROUP_FEATURE_SHUFFLE_BIT`;
//! - `OpModuleProcessed "axc.required_subgroup_size=32"`: `@subgroup_size(32)`;
//! - a storage buffer whose block member is a runtime array of `vec4` with
//!   `ArrayStride 16`: a `vload4` source ("vector buffer"). Its binding length must be a
//!   multiple of 16 bytes.
//!
//! Everything here is a pure function of its arguments (no Vulkan calls), so the decisions
//! are unit-testable with injected device properties (AT-3081).

use std::collections::BTreeMap;

use crate::error::DispatchError;

const SPIRV_MAGIC: u32 = 0x0723_0203;
const OP_CAPABILITY: u16 = 17;
const OP_EXECUTION_MODE: u16 = 16;
const OP_MODULE_PROCESSED: u16 = 330;
const OP_TYPE_VECTOR: u16 = 23;
const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
const OP_TYPE_STRUCT: u16 = 30;
const OP_TYPE_POINTER: u16 = 32;
const OP_VARIABLE: u16 = 59;
const OP_DECORATE: u16 = 71;
const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
const MODE_LOCAL_SIZE: u32 = 17;
const DECORATION_ARRAY_STRIDE: u32 = 6;
const DECORATION_BINDING: u32 = 33;
const STORAGE_CLASS_STORAGE_BUFFER: u32 = 12;
const MARKER_PREFIX: &str = "axc.required_subgroup_size=";

/// What the module asks of the device.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KernelRequirements {
    /// The module declares `GroupNonUniformShuffle`.
    pub uses_shuffle: bool,
    /// `@subgroup_size(N)`, from the `OpModuleProcessed` marker.
    pub required_subgroup_size: Option<u32>,
    /// Binding numbers of the vector buffers (`vload4` sources), sorted ascending.
    pub vector_bindings: Vec<u32>,
    /// `LocalSize.x` of the entry point (0 when the module has no `OpExecutionMode LocalSize`).
    pub workgroup_x: u32,
    /// `LocalSize.y` of the entry point (0 when the module has none).
    pub workgroup_y: u32,
    /// `LocalSize.z` of the entry point (0 when the module has none).
    pub workgroup_z: u32,
}

/// Subgroup-related device facts the requirement checks decide on. The two `*_enabled`
/// flags are what the context enabled at device creation, not what the device offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DeviceSubgroupProps {
    /// `VkPhysicalDeviceVulkan11Properties::subgroupSize`.
    pub subgroup_size: u32,
    /// `subgroupSupportedOperations` contains `VK_SUBGROUP_FEATURE_SHUFFLE_BIT` and the
    /// compute stage is in `subgroupSupportedStages`.
    pub supports_shuffle: bool,
    /// `subgroupSizeControl` was enabled at device creation.
    pub size_control_enabled: bool,
    /// `computeFullSubgroups` was enabled at device creation.
    pub compute_full_subgroups_enabled: bool,
    /// `minSubgroupSize`.
    pub min_subgroup_size: u32,
    /// `maxSubgroupSize`.
    pub max_subgroup_size: u32,
    /// `maxComputeWorkgroupSubgroups`.
    pub max_compute_workgroup_subgroups: u32,
    /// `requiredSubgroupSizeStages` contains the compute stage.
    pub compute_in_required_size_stages: bool,
}

/// How the compute stage of a pipeline is created with respect to the subgroup size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StageCreateConfig {
    /// Chain `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` with this size.
    pub required_subgroup_size: Option<u32>,
    /// Set `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT`.
    pub require_full_subgroups: bool,
}

fn malformed(detail: &str) -> DispatchError {
    DispatchError::MalformedSpirv { detail: detail.to_owned() }
}

/// Read the requirements out of a SPIR-V module.
///
/// A stream that is too short, has the wrong magic number, or whose last instruction runs
/// past the end of the stream is `MalformedSpirv`.
pub fn scan_kernel_requirements(spirv: &[u32]) -> Result<KernelRequirements, DispatchError> {
    if spirv.len() < 5 {
        return Err(malformed("fewer than 5 header words"));
    }
    if spirv[0] != SPIRV_MAGIC {
        return Err(malformed("bad magic number"));
    }
    let mut req = KernelRequirements::default();
    // id → (component type id, component count)
    let mut vectors: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    // runtime array id → element type id
    let mut runtime_arrays: BTreeMap<u32, u32> = BTreeMap::new();
    let mut strides: BTreeMap<u32, u32> = BTreeMap::new();
    // struct id → first member type id
    let mut struct_first_member: BTreeMap<u32, u32> = BTreeMap::new();
    // pointer id → (storage class, pointee)
    let mut pointers: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    // variable id → pointer type id
    let mut variables: BTreeMap<u32, u32> = BTreeMap::new();
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();

    let mut i: usize = 5;
    while i < spirv.len() {
        let header: u32 = spirv[i];
        let opcode: u16 = (header & 0xFFFF) as u16;
        let wc: usize = (header >> 16) as usize;
        if wc == 0 {
            return Err(malformed("instruction with word count 0"));
        }
        if i + wc > spirv.len() {
            return Err(malformed("instruction runs past the end of the stream"));
        }
        let w: &[u32] = &spirv[i..i + wc];
        match opcode {
            OP_CAPABILITY if wc >= 2 => {
                if w[1] == CAP_GROUP_NON_UNIFORM_SHUFFLE {
                    req.uses_shuffle = true;
                }
            }
            OP_MODULE_PROCESSED => {
                let s: String = decode_literal_string(&w[1..]);
                if let Some(rest) = s.strip_prefix(MARKER_PREFIX) {
                    if let Ok(n) = rest.parse::<u32>() {
                        req.required_subgroup_size = Some(n);
                    }
                }
            }
            OP_EXECUTION_MODE if wc >= 6 && w[2] == MODE_LOCAL_SIZE => {
                req.workgroup_x = w[3];
                req.workgroup_y = w[4];
                req.workgroup_z = w[5];
            }
            OP_TYPE_VECTOR if wc >= 4 => {
                vectors.insert(w[1], (w[2], w[3]));
            }
            OP_TYPE_RUNTIME_ARRAY if wc >= 3 => {
                runtime_arrays.insert(w[1], w[2]);
            }
            OP_TYPE_STRUCT if wc >= 3 => {
                struct_first_member.insert(w[1], w[2]);
            }
            OP_TYPE_POINTER if wc >= 4 => {
                pointers.insert(w[1], (w[2], w[3]));
            }
            OP_VARIABLE if wc >= 4 => {
                variables.insert(w[2], w[1]);
            }
            OP_DECORATE if wc >= 3 => match w[2] {
                DECORATION_ARRAY_STRIDE if wc >= 4 => {
                    strides.insert(w[1], w[3]);
                }
                DECORATION_BINDING if wc >= 4 => {
                    bindings.insert(w[1], w[3]);
                }
                _ => {}
            },
            _ => {}
        }
        i += wc;
    }

    for (var, ptr_ty) in &variables {
        let Some(&(class, pointee)) = pointers.get(ptr_ty) else { continue };
        if class != STORAGE_CLASS_STORAGE_BUFFER {
            continue;
        }
        let Some(&first) = struct_first_member.get(&pointee) else { continue };
        let Some(&elem) = runtime_arrays.get(&first) else { continue };
        let is_vec4: bool = vectors.get(&elem).is_some_and(|&(_, n)| n == 4);
        let stride_16: bool = strides.get(&first).copied() == Some(16);
        if is_vec4 && stride_16 {
            if let Some(&b) = bindings.get(var) {
                req.vector_bindings.push(b);
            }
        }
    }
    req.vector_bindings.sort_unstable();
    req.vector_bindings.dedup();
    Ok(req)
}

/// Decode a SPIR-V literal string (UTF-8, NUL-terminated, packed little-endian).
fn decode_literal_string(words: &[u32]) -> String {
    let mut bytes: Vec<u8> = Vec::with_capacity(words.len() * 4);
    'outer: for w in words {
        for b in w.to_le_bytes() {
            if b == 0 {
                break 'outer;
            }
            bytes.push(b);
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Decide whether the device can run a module with these requirements, and how its compute
/// stage must be created.
///
/// - shuffle without the device's `SHUFFLE` bit → `SubgroupOperationUnsupported`;
/// - `@subgroup_size(N)` with a `LocalSize` that is not `(X, 1, 1)`, `X % N == 0` →
///   `WorkgroupShapeIncompatibleWithRequiredSubgroupSize`;
/// - `@subgroup_size(32)`:
///   - when `subgroupSizeControl` and `computeFullSubgroups` are both ENABLED, 32 lies in
///     `[min, max]` and compute is in `requiredSubgroupSizeStages`: the stage is created
///     with `requiredSubgroupSize = 32` and `REQUIRE_FULL_SUBGROUPS`, provided
///     `workgroup_x <= 32 * maxComputeWorkgroupSubgroups`; a larger workgroup is
///     `WorkgroupExceedsRequiredSubgroupLimit` (no fallback);
///   - otherwise the device must report `subgroupSize == 32` (plain stage), else
///     `SubgroupSizeMismatch`.
pub fn check_kernel_requirements(
    req: &KernelRequirements,
    props: &DeviceSubgroupProps,
) -> Result<StageCreateConfig, DispatchError> {
    if req.uses_shuffle && !props.supports_shuffle {
        return Err(DispatchError::SubgroupOperationUnsupported { op: "shuffle".to_owned() });
    }
    let Some(required) = req.required_subgroup_size else {
        return Ok(StageCreateConfig::default());
    };
    // CU2 fix B1: the shape is a property of the module, so it is checked before the device. Three
    // comparisons, never a product (which could wrap): `(64, 3, 2863311531)` must be refused.
    if !(req.workgroup_y == 1 && req.workgroup_z == 1 && required != 0 && req.workgroup_x.is_multiple_of(required)) {
        return Err(DispatchError::WorkgroupShapeIncompatibleWithRequiredSubgroupSize {
            x: req.workgroup_x,
            y: req.workgroup_y,
            z: req.workgroup_z,
            required,
        });
    }
    let control_covers: bool = props.size_control_enabled
        && props.compute_full_subgroups_enabled
        && props.min_subgroup_size <= required
        && required <= props.max_subgroup_size
        && props.compute_in_required_size_stages;
    if control_covers {
        let limit: u64 = u64::from(required) * u64::from(props.max_compute_workgroup_subgroups);
        if u64::from(req.workgroup_x) > limit {
            return Err(DispatchError::WorkgroupExceedsRequiredSubgroupLimit {
                workgroup_x: req.workgroup_x,
                required,
                max_compute_workgroup_subgroups: props.max_compute_workgroup_subgroups,
            });
        }
        return Ok(StageCreateConfig { required_subgroup_size: Some(required), require_full_subgroups: true });
    }
    if props.subgroup_size == required {
        return Ok(StageCreateConfig::default());
    }
    Err(DispatchError::SubgroupSizeMismatch { required, found: props.subgroup_size })
}

/// Refuse a binding whose byte length is not a multiple of 16 when the binding is a
/// vector buffer. `lens[i]` is the length of binding `i`. Runs before any allocation.
pub fn check_vector_buffer_lengths(
    req: &KernelRequirements,
    lens: &[u64],
) -> Result<(), DispatchError> {
    for &b in &req.vector_bindings {
        if let Some(&len) = lens.get(b as usize) {
            if len % 16 != 0 {
                return Err(DispatchError::VectorBufferSizeNotMultipleOf16 { binding: b, len });
            }
        }
    }
    Ok(())
}

/// Compare a sidecar with the module it was written for (design §7.4 point 5).
///
/// A disagreement in `required_subgroup_size` or in the vector-buffer set is
/// `MetadataSpirvMismatch`. The module is the authority at run time; the sidecar is a
/// copy, and a stale or hand-edited one must not silently weaken a requirement.
pub fn check_metadata_against_spirv(
    spirv: &[u32],
    meta: &crate::metadata::KernelMetadata,
) -> Result<(), DispatchError> {
    check_sidecar_fields_against_spirv(spirv, meta.required_subgroup_size, &meta.vector_buffers)
}

/// [`check_metadata_against_spirv`] on the two CU2 fields themselves, for callers that
/// hold them without a `KernelMetadata` (for example straight from the typed HIR).
pub fn check_sidecar_fields_against_spirv(
    spirv: &[u32],
    required_subgroup_size: Option<u32>,
    vector_buffers: &[u32],
) -> Result<(), DispatchError> {
    let req: KernelRequirements = scan_kernel_requirements(spirv)?;
    if required_subgroup_size != req.required_subgroup_size {
        return Err(DispatchError::MetadataSpirvMismatch { field: "required_subgroup_size" });
    }
    let mut meta_vec: Vec<u32> = vector_buffers.to_vec();
    meta_vec.sort_unstable();
    if meta_vec != req.vector_bindings {
        return Err(DispatchError::MetadataSpirvMismatch { field: "vector_buffers" });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn props32() -> DeviceSubgroupProps {
        DeviceSubgroupProps {
            subgroup_size: 32,
            supports_shuffle: true,
            size_control_enabled: false,
            compute_full_subgroups_enabled: false,
            min_subgroup_size: 32,
            max_subgroup_size: 32,
            max_compute_workgroup_subgroups: 32,
            compute_in_required_size_stages: true,
        }
    }

    #[test]
    fn truncated_stream_is_malformed() {
        assert!(matches!(scan_kernel_requirements(&[]), Err(DispatchError::MalformedSpirv { .. })));
        let mut w: Vec<u32> = vec![SPIRV_MAGIC, 0x0001_0300, 0, 8, 0];
        w.push((3u32 << 16) | u32::from(OP_CAPABILITY)); // claims 3 words, has 1
        assert!(matches!(scan_kernel_requirements(&w), Err(DispatchError::MalformedSpirv { .. })));
    }

    #[test]
    fn size_8_against_32_is_a_mismatch_and_32_is_fine() {
        let req = KernelRequirements { required_subgroup_size: Some(32), workgroup_x: 64, workgroup_y: 1, workgroup_z: 1, ..Default::default() };
        let mut p = props32();
        p.subgroup_size = 8;
        p.min_subgroup_size = 8;
        p.max_subgroup_size = 8;
        assert!(matches!(
            check_kernel_requirements(&req, &p),
            Err(DispatchError::SubgroupSizeMismatch { required: 32, found: 8 })
        ));
        assert_eq!(check_kernel_requirements(&req, &props32()).unwrap(), StageCreateConfig::default());
    }

    #[test]
    fn control_path_and_workgroup_limit() {
        let req = KernelRequirements { required_subgroup_size: Some(32), workgroup_x: 512, workgroup_y: 1, workgroup_z: 1, ..Default::default() };
        let mut p = props32();
        p.subgroup_size = 64;
        p.min_subgroup_size = 16;
        p.max_subgroup_size = 64;
        p.size_control_enabled = true;
        p.compute_full_subgroups_enabled = true;
        p.max_compute_workgroup_subgroups = 16; // 512 lanes: exactly at the limit
        let cfg = check_kernel_requirements(&req, &p).unwrap();
        assert_eq!(cfg, StageCreateConfig { required_subgroup_size: Some(32), require_full_subgroups: true });
        p.max_compute_workgroup_subgroups = 8; // 256 lanes < 512
        assert!(matches!(
            check_kernel_requirements(&req, &p),
            Err(DispatchError::WorkgroupExceedsRequiredSubgroupLimit { workgroup_x: 512, required: 32, max_compute_workgroup_subgroups: 8 })
        ));
        // Only ONE of the two enabled flags: the control path is not taken.
        p.max_compute_workgroup_subgroups = 16;
        p.compute_full_subgroups_enabled = false;
        assert!(matches!(
            check_kernel_requirements(&req, &p),
            Err(DispatchError::SubgroupSizeMismatch { required: 32, found: 64 })
        ));
    }

    #[test]
    fn shuffle_needs_the_device_bit() {
        let req = KernelRequirements { uses_shuffle: true, ..Default::default() };
        let mut p = props32();
        p.supports_shuffle = false;
        assert!(matches!(
            check_kernel_requirements(&req, &p),
            Err(DispatchError::SubgroupOperationUnsupported { .. })
        ));
        assert!(check_kernel_requirements(&req, &props32()).is_ok());
    }

    #[test]
    fn vector_lengths_must_be_multiples_of_16() {
        let req = KernelRequirements { vector_bindings: vec![1], ..Default::default() };
        assert!(check_vector_buffer_lengths(&req, &[20, 32]).is_ok(), "binding 0 is not a vector buffer");
        assert!(matches!(
            check_vector_buffer_lengths(&req, &[32, 20]),
            Err(DispatchError::VectorBufferSizeNotMultipleOf16 { binding: 1, len: 20 })
        ));
    }

    fn shape(x: u32, y: u32, z: u32) -> Result<StageCreateConfig, DispatchError> {
        let req = KernelRequirements {
            required_subgroup_size: Some(32),
            workgroup_x: x,
            workgroup_y: y,
            workgroup_z: z,
            ..Default::default()
        };
        check_kernel_requirements(&req, &props32())
    }

    /// CU2 fix B1: the shape rule is `y == 1 && z == 1 && x % required == 0`, checked before the
    /// device. `(64, 3, 2863311531)` has a u32 product of 64 (it wraps), and is refused.
    #[test]
    fn at_3076b_runtime_refuses_a_workgroup_shape_the_size_requirement_cannot_hold() {
        for (x, y, z) in [(48, 1, 1), (64, 2, 1), (64, 1, 2), (64, 3, 2_863_311_531), (0, 0, 0)] {
            match shape(x, y, z) {
                Err(DispatchError::WorkgroupShapeIncompatibleWithRequiredSubgroupSize { x: ex, y: ey, z: ez, required: 32 }) => {
                    assert_eq!((ex, ey, ez), (x, y, z));
                }
                other => panic!("({x}, {y}, {z}) must be refused, got {other:?}"),
            }
        }
        assert_eq!(64u32.wrapping_mul(3).wrapping_mul(2_863_311_531), 64, "the wrapped product the check must not use");
        assert!(shape(64, 1, 1).is_ok());
        assert!(shape(32, 1, 1).is_ok());
        assert!(shape(128, 1, 1).is_ok());
    }
}
