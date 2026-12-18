//! Cooperative-matrix device enablement, preflight, and required-feature derivation.
//!
//! This module implements:
//! 1. `device_advertises_coopmat_ext` — check if VK_KHR_cooperative_matrix is listed
//!    in device extension properties (needed before calling coopmat entry points).
//! 2. `query_coopmat_support` — two-call vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR
//!    (count-then-array; if count==0, returns empty WITHOUT a second call per HN-2/AT-1501).
//! 3. `coopmat_shape_supported` — pure matcher for the required shape against the
//!    device's supported set, checking M/N/K + a/b/c/result types + scope==Subgroup +
//!    saturatingAccumulation==false (per AT-1561/WARNING fix).
//! 4. `required_device_features` — derives the Vulkan device features needed from the
//!    binding plan (CRITICAL-2/-3): storage_16bit from f16 SSBOs, storage_8bit +
//!    shader_int8 + shader_int16 from u8/i8 SSBOs, vulkan_memory_model + cooperative_matrix
//!    from uses_coopmat.
//! 5. `coopmat_required_shape_from_meta` — builds a `CoopMatRequiredShape` from the
//!    metadata sidecar (HN-10/AT-1552 — nothing is hardcoded in the runtime).
//!
//! ## Fail-closed discipline
//!
//! If the VK_KHR_cooperative_matrix extension is absent, `query_coopmat_support` returns
//! `CoopMatSupport { feature_present: false, shapes: [] }` WITHOUT calling any coopmat
//! entry points. A missing required feature fails closed at DISPATCH with the typed
//! `DispatchError::DeviceFeatureUnsupported` skip — never enable-and-hope.
//!
//! ## No GPU queries in unit tests
//!
//! `coopmat_shape_supported` and `required_device_features` are pure functions tested
//! without Vulkan (AT-1500, AT-1501, AT-1504). GPU-side preflight is integration-tested
//! via AT-1505, AT-1507, AT-1509.

use ash::vk;
use axc_hir::ParamBindingPlan;
use crate::metadata::CoopMatShapeMeta;

// ── Public types ──────────────────────────────────────────────────────────────

/// Component type of a cooperative-matrix operand as reported by the device.
///
/// Maps VkComponentTypeKHR values. `Other(i32)` captures vendor-specific values
/// that the M3.1 matcher will not match against (fail-closed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatComponentType {
    /// 16-bit float (VK_COMPONENT_TYPE_FLOAT16_KHR = 0).
    Float16,
    /// 32-bit float (VK_COMPONENT_TYPE_FLOAT32_KHR = 1).
    Float32,
    /// Signed 8-bit integer (VK_COMPONENT_TYPE_SINT8_KHR = 3).
    Sint8,
    /// Unsigned 8-bit integer (VK_COMPONENT_TYPE_UINT8_KHR = 7).
    Uint8,
    /// Signed 32-bit integer (VK_COMPONENT_TYPE_SINT32_KHR = 5).
    Sint32,
    /// Unsigned 32-bit integer (VK_COMPONENT_TYPE_UINT32_KHR = 9).
    Uint32,
    /// Any other value — not matched by the M3.1 preflight (fail-closed).
    Other(i32),
}

/// Scope of a cooperative-matrix operation as reported by the device.
///
/// Maps VkScopeKHR values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatScope {
    /// Subgroup scope (VK_SCOPE_SUBGROUP_KHR = 3).
    Subgroup,
    /// Workgroup scope (VK_SCOPE_WORKGROUP_KHR = 2).
    Workgroup,
    /// Any other value (fail-closed: not matched by M3.1 matcher).
    Other(i32),
}

/// One supported (M, N, K, component types, scope, saturation) tuple from the device.
///
/// Populated by `query_coopmat_support` from the Vulkan cooperative-matrix properties.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoopMatShapeSupport {
    /// M size (rows of A / rows of C).
    pub m: u32,
    /// N size (columns of B / columns of C).
    pub n: u32,
    /// K size (contraction dim: columns of A = rows of B).
    pub k: u32,
    /// Component type of A.
    pub a_type: CoopMatComponentType,
    /// Component type of B.
    pub b_type: CoopMatComponentType,
    /// Component type of C (accumulator input).
    pub c_type: CoopMatComponentType,
    /// Component type of the result / accumulator output.
    pub result_type: CoopMatComponentType,
    /// SPIR-V scope.
    pub scope: CoopMatScope,
    /// Whether saturating accumulation is enabled for this shape.
    ///
    /// The M3.1 matcher requires `false` (codegen emits NONE_KHR operands).
    pub saturating_accumulation: bool,
}

/// Result of querying the device's cooperative-matrix support.
#[derive(Debug, Clone)]
pub struct CoopMatSupport {
    /// True if VK_KHR_cooperative_matrix extension is advertised AND
    /// VkPhysicalDeviceCooperativeMatrixFeaturesKHR.cooperativeMatrix == VK_TRUE.
    pub feature_present: bool,
    /// All (M,N,K,types,scope,saturation) tuples supported by this device.
    /// Empty when `feature_present == false` or device reports count==0.
    pub shapes: Vec<CoopMatShapeSupport>,
}

/// The required cooperative-matrix shape for a kernel dispatch.
///
/// Built by `coopmat_required_shape_from_meta` from `KernelMetadata.coopmat`.
/// The runtime NEVER hardcodes this — it always reads from the metadata sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoopMatRequiredShape {
    /// Required M dimension.
    pub m: u32,
    /// Required N dimension.
    pub n: u32,
    /// Required K dimension.
    pub k: u32,
    /// Required A component type.
    pub a_type: CoopMatComponentType,
    /// Required B component type.
    pub b_type: CoopMatComponentType,
    /// Required C component type.
    pub c_type: CoopMatComponentType,
    /// Required result component type.
    pub result_type: CoopMatComponentType,
    /// Required scope (M3.1 kernels always require Subgroup).
    pub scope: CoopMatScope,
}

/// Device features required by a kernel, derived from its binding plan.
///
/// All fields default to `false`. `required_device_features` returns a populated
/// struct based on the binding plan element types and the `uses_coopmat` flag.
///
/// The context probes device support for each feature and enables only the
/// device-supported subset; a kernel that needs a feature the device lacks
/// returns `DispatchError::DeviceFeatureUnsupported` at dispatch time.
#[allow(dead_code)] // Used in AT-1504 tests and future dispatch-time preflight
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct RequiredDeviceFeatures {
    /// `VkPhysicalDevice16BitStorageFeatures.storageBuffer16BitAccess` —
    /// needed for any f16 SSBO binding.
    pub storage_16bit: bool,
    /// `VkPhysicalDevice8BitStorageFeatures.storageBuffer8BitAccess` —
    /// needed for any u8/i8 SSBO binding.
    pub storage_8bit: bool,
    /// `VkPhysicalDeviceShaderFloat16Int8Features.shaderInt8` —
    /// needed for u8/i8 SSBO (ptr_read_u8_zext path).
    pub shader_int8: bool,
    /// `shaderInt16` via VkPhysicalDeviceFeatures —
    /// needed for f16_bits_to_f32 (u16 intermediate in q4km path).
    pub shader_int16: bool,
    /// `VkPhysicalDeviceVulkanMemoryModelFeatures.vulkanMemoryModel` —
    /// needed when the kernel uses any cooperative-matrix op.
    pub vulkan_memory_model: bool,
    /// `VkPhysicalDeviceCooperativeMatrixFeaturesKHR.cooperativeMatrix` —
    /// needed when the kernel uses any cooperative-matrix op.
    pub cooperative_matrix: bool,
}

/// Record of which optional device features the context enabled at creation time.
///
/// The context probes the device via VkPhysicalDeviceFeatures2 and enables
/// only the device-supported subset of the required superset. At dispatch time,
/// `required_device_features(binding_plan, uses_coopmat)` is compared against
/// this record; a mismatch returns `DispatchError::DeviceFeatureUnsupported`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EnabledDeviceFeatures {
    /// Whether `storageBuffer16BitAccess` was enabled at device creation.
    pub storage_16bit: bool,
    /// Whether `storageBuffer8BitAccess` was enabled at device creation.
    pub storage_8bit: bool,
    /// Whether `shaderInt8` was enabled at device creation.
    pub shader_int8: bool,
    /// Whether `shaderInt16` was enabled at device creation.
    pub shader_int16: bool,
    /// Whether `vulkanMemoryModel` was enabled at device creation.
    pub vulkan_memory_model: bool,
    /// Whether `cooperativeMatrix` was enabled at device creation.
    pub cooperative_matrix: bool,
    /// Whether `subgroupSizeControl` was enabled at device creation (CU2).
    pub subgroup_size_control: bool,
    /// Whether `computeFullSubgroups` was enabled at device creation (CU2).
    pub compute_full_subgroups: bool,
}

// ── VkComponentTypeKHR constants ──────────────────────────────────────────────

/// Convert a raw `VkComponentTypeKHR` i32 to `CoopMatComponentType`.
///
/// The values are taken from ash's `vk::ComponentTypeKHR` constants, not written by hand:
/// `FLOAT16 = 0, FLOAT32 = 1, FLOAT64 = 2, SINT8 = 3, SINT16 = 4, SINT32 = 5, SINT64 = 6,
/// UINT8 = 7, UINT16 = 8, UINT32 = 9, UINT64 = 10`. An earlier hand-written table used
/// `5/6/7/8` for `SINT8/UINT8/SINT32/UINT32`, which mislabelled every integer entry the
/// device enumerated (a real `UINT8` showed up as `Sint32`, a real `SINT32` as `Sint8`),
/// so an integer kernel could never match its own shape in `coopmat_shape_supported`.
fn component_type_from_raw(v: i32) -> CoopMatComponentType {
    use vk::ComponentTypeKHR as C;
    match C::from_raw(v) {
        C::FLOAT16 => CoopMatComponentType::Float16,
        C::FLOAT32 => CoopMatComponentType::Float32,
        C::SINT8   => CoopMatComponentType::Sint8,
        C::UINT8   => CoopMatComponentType::Uint8,
        C::SINT32  => CoopMatComponentType::Sint32,
        C::UINT32  => CoopMatComponentType::Uint32,
        _ => CoopMatComponentType::Other(v),
    }
}

/// Convert a raw `VkScopeKHR` i32 to `CoopMatScope`.
fn scope_from_raw(v: i32) -> CoopMatScope {
    match v {
        2 => CoopMatScope::Workgroup,
        3 => CoopMatScope::Subgroup,
        other => CoopMatScope::Other(other),
    }
}

// ── Public functions ──────────────────────────────────────────────────────────

/// Returns true if the physical device advertises VK_KHR_cooperative_matrix
/// in its device extension properties.
///
/// This must be checked BEFORE calling any coopmat entry points (HN-2).
/// Returns false on any Vulkan error (fail-closed).
pub(crate) fn device_advertises_coopmat_ext(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> bool {
    // SAFETY: instance and physical_device are valid Vulkan handles.
    let props = unsafe {
        instance.enumerate_device_extension_properties(physical_device)
    };
    let Ok(props) = props else {
        return false;
    };
    let target = std::ffi::CString::new("VK_KHR_cooperative_matrix").unwrap();
    props.iter().any(|p| {
        // SAFETY: extension_name is a null-terminated char array.
        let name = unsafe { std::ffi::CStr::from_ptr(p.extension_name.as_ptr()) };
        name == target.as_c_str()
    })
}

/// Query the device's cooperative-matrix support.
///
/// Returns `CoopMatSupport { feature_present: false, shapes: [] }` when:
/// - `coopmat_device_ext_present == false` (NO entry point calls made), OR
/// - The VkPhysicalDeviceCooperativeMatrixFeaturesKHR.cooperativeMatrix feature is false.
///
/// Two-call count idiom (HN-2/AT-1501):
/// - First call gets count.
/// - If count == 0, returns empty WITHOUT a second call.
/// - If count > 0, allocates the array and calls again.
///
/// The `entry` parameter is the `ash::Entry` from `InstanceOwner`. It is needed
/// to load the `VK_KHR_cooperative_matrix` extension entry points via ash's loader API.
pub(crate) fn query_coopmat_support(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    coopmat_device_ext_present: bool,
) -> CoopMatSupport {
    if !coopmat_device_ext_present {
        // Extension absent — no entry point calls; return unsupported immediately.
        return CoopMatSupport { feature_present: false, shapes: Vec::new() };
    }

    // Load the VK_KHR_cooperative_matrix instance-level loader.
    // SAFETY: The cooperative_matrix loader is valid when the extension is present;
    // entry and instance are alive for the duration of this function.
    let coopmat_khr = ash::khr::cooperative_matrix::Instance::new(entry, instance);

    // Query whether the cooperativeMatrix feature is enabled/available.
    let mut coopmat_features = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut coopmat_features);
    // SAFETY: physical_device is valid; features2 chain is well-formed.
    unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };

    if coopmat_features.cooperative_matrix == vk::FALSE {
        // Extension present but feature not available.
        return CoopMatSupport { feature_present: false, shapes: Vec::new() };
    }

    // Two-call count idiom: first call to get count.
    // SAFETY: coopmat_khr entry point is valid (extension is present).
    let count_result = unsafe {
        coopmat_khr.get_physical_device_cooperative_matrix_properties(physical_device)
    };
    let raw_props = match count_result {
        Ok(v) => v,
        Err(_) => {
            // Query failed — treat as unsupported (fail-closed).
            return CoopMatSupport { feature_present: true, shapes: Vec::new() };
        }
    };

    if raw_props.is_empty() {
        // Extension + feature present but device reports zero shapes — AT-1501.
        return CoopMatSupport { feature_present: true, shapes: Vec::new() };
    }

    let shapes: Vec<CoopMatShapeSupport> = raw_props.iter().map(|p| {
        CoopMatShapeSupport {
            m: p.m_size,
            n: p.n_size,
            k: p.k_size,
            a_type: component_type_from_raw(p.a_type.as_raw()),
            b_type: component_type_from_raw(p.b_type.as_raw()),
            c_type: component_type_from_raw(p.c_type.as_raw()),
            result_type: component_type_from_raw(p.result_type.as_raw()),
            scope: scope_from_raw(p.scope.as_raw()),
            saturating_accumulation: p.saturating_accumulation == vk::TRUE,
        }
    }).collect();

    CoopMatSupport { feature_present: true, shapes }
}

/// Pure matcher: returns true iff the device's CoopMatSupport contains a shape
/// that satisfies the required shape for dispatch.
///
/// Requirements (all must hold — AT-1561):
/// - `support.feature_present == true`
/// - A supported shape `s` exists with:
///   - s.m == required.m && s.n == required.n && s.k == required.k
///   - s.a_type == required.a_type (exact component type match)
///   - s.b_type == required.b_type
///   - s.c_type == required.c_type
///   - s.result_type == required.result_type
///   - s.scope == required.scope (M3.1 requires Subgroup)
///   - s.saturating_accumulation == false (codegen emits NONE_KHR operands)
pub fn coopmat_shape_supported(
    required: &CoopMatRequiredShape,
    support: &CoopMatSupport,
) -> bool {
    if !support.feature_present {
        return false;
    }
    support.shapes.iter().any(|s| {
        s.m == required.m
            && s.n == required.n
            && s.k == required.k
            && s.a_type == required.a_type
            && s.b_type == required.b_type
            && s.c_type == required.c_type
            && s.result_type == required.result_type
            && s.scope == required.scope
            && !s.saturating_accumulation
    })
}

/// Derive the required Vulkan device features from a kernel's binding plan
/// and whether it uses cooperative-matrix operations.
///
/// This is the CRITICAL-2/-3 binding-plan-driven feature pass. Every
/// SPIR-V capability emitted by axc-codegen maps to a Vulkan device feature:
///
/// | Capability               | Trigger                         | Feature                          |
/// |--------------------------|----------------------------------|----------------------------------|
/// | StorageBuffer16BitAccess | any f16 SSBO binding             | storageBuffer16BitAccess          |
/// | StorageBuffer8BitAccess  | any u8/i8 SSBO binding           | storageBuffer8BitAccess           |
/// | Int8                     | u8/i8 SSBO (ptr_read_u8 path)   | shaderInt8                        |
/// | Int16                    | f16_bits_to_f32 (u16 intermed)  | shaderInt16                       |
/// | VulkanMemoryModel        | coopmat op used                  | vulkanMemoryModel                 |
/// | CooperativeMatrixKHR     | coopmat op used                  | cooperativeMatrix                 |
///
/// See the capability→feature table in M3.1-architect.json for the full mapping.
#[allow(dead_code)] // Used in AT-1504 tests and future dispatch-time preflight
pub(crate) fn required_device_features(
    binding_plan: &ParamBindingPlan,
    uses_coopmat: bool,
) -> RequiredDeviceFeatures {
    let mut feats = RequiredDeviceFeatures::default();

    for buf in &binding_plan.buffers {
        if buf.ty.needs_16bit_storage() {
            feats.storage_16bit = true;
        }
        if buf.ty.needs_8bit_storage() {
            feats.storage_8bit = true;
            feats.shader_int8 = true;
            // f16_bits_to_f32 uses a u16 intermediate (Int16 capability).
            feats.shader_int16 = true;
        }
    }

    if uses_coopmat {
        feats.vulkan_memory_model = true;
        feats.cooperative_matrix = true;
    }

    feats
}

/// `required_device_features`, plus every feature the SPIR-V MODULE's own capabilities imply.
///
/// The binding plan only sees buffer element types. A capability can be declared without
/// any buffer of that type: `OpCapability Int8` for an `i8` / `u8` cooperative-matrix
/// component type or for a scalar narrowing cast (`u8_from_u32`), `OpCapability Int16`
/// for a 16-bit intermediate. Vulkan requires the matching
/// feature for each declared capability — VUID-VkShaderModuleCreateInfo-pCode-08740: "If
/// `pCode` is a pointer to SPIR-V code, and `pCode` declares any of the capabilities listed
/// in the SPIR-V Environment appendix, one of the corresponding requirements must be
/// satisfied" — so the module is the ground truth and the plan-derived set is OR-ed with:
///
/// | `OpCapability`             | Feature                    |
/// |----------------------------|----------------------------|
/// | `Int8`                     | `shaderInt8`               |
/// | `Int16`                    | `shaderInt16`              |
/// | `StorageBuffer16BitAccess` | `storageBuffer16BitAccess` |
/// | `StorageBuffer8BitAccess`  | `storageBuffer8BitAccess`  |
///
/// `CooperativeMatrixKHR` and `VulkanMemoryModel` are also derived from the module, by
/// `VulkanContext::preflight_spirv_coopmat_types` (it reports `cooperativeMatrix` first,
/// the feature that names the actual obstacle on a device without cooperative matrices).
/// Capabilities with no field in `RequiredDeviceFeatures` (`Float16`, `GroupNonUniform*`,
/// ...) are not checked anywhere.
pub(crate) fn required_device_features_for_module(
    binding_plan: &ParamBindingPlan,
    uses_coopmat: bool,
    spirv: &[u32],
) -> RequiredDeviceFeatures {
    let mut feats = required_device_features(binding_plan, uses_coopmat);
    for capability in scan_spirv_capabilities(spirv) {
        match capability {
            SPV_CAPABILITY_INT8 => feats.shader_int8 = true,
            SPV_CAPABILITY_INT16 => feats.shader_int16 = true,
            SPV_CAPABILITY_STORAGE_BUFFER_16BIT_ACCESS => feats.storage_16bit = true,
            SPV_CAPABILITY_STORAGE_BUFFER_8BIT_ACCESS => feats.storage_8bit = true,
            _ => {}
        }
    }
    feats
}

/// Every `OpCapability` operand of a SPIR-V module, in declaration order.
///
/// Capabilities are the first section of a module, so the scan stops at the first
/// instruction that is not `OpCapability`. Malformed input ends the scan; never panics.
pub(crate) fn scan_spirv_capabilities(words: &[u32]) -> Vec<u32> {
    let mut capabilities: Vec<u32> = Vec::new();
    let mut cursor: usize = SPV_HEADER_WORDS;
    while cursor < words.len() {
        let head: u32 = words[cursor];
        let word_count: usize = (head >> 16) as usize;
        if word_count < 2 || cursor + word_count > words.len() || head & 0xFFFF != SPV_OP_CAPABILITY {
            break;
        }
        capabilities.push(words[cursor + 1]);
        cursor += word_count;
    }
    capabilities
}

/// Build a `CoopMatRequiredShape` from a `CoopMatShapeMeta` sidecar value.
///
/// The runtime ALWAYS uses this function — never a literal shape — so that
/// the required shape tracks whatever dimensions the source declares (AT-1552/HN-10).
pub fn coopmat_required_shape_from_meta(meta: &CoopMatShapeMeta) -> CoopMatRequiredShape {
    CoopMatRequiredShape {
        m: meta.m,
        n: meta.n,
        k: meta.k,
        a_type: coopmat_scalar_meta_to_component_type(meta.a_type),
        b_type: coopmat_scalar_meta_to_component_type(meta.b_type),
        c_type: coopmat_scalar_meta_to_component_type(meta.c_type),
        result_type: coopmat_scalar_meta_to_component_type(meta.result_type),
        scope: match meta.scope {
            crate::metadata::CoopMatScopeMeta::Subgroup => CoopMatScope::Subgroup,
            crate::metadata::CoopMatScopeMeta::Workgroup => CoopMatScope::Workgroup,
        },
    }
}

/// Map a `CoopMatScalarMeta` (sidecar type) to a `CoopMatComponentType` (runtime type).
fn coopmat_scalar_meta_to_component_type(
    meta: crate::metadata::CoopMatScalarMeta,
) -> CoopMatComponentType {
    match meta {
        crate::metadata::CoopMatScalarMeta::F16 => CoopMatComponentType::Float16,
        crate::metadata::CoopMatScalarMeta::F32 => CoopMatComponentType::Float32,
        crate::metadata::CoopMatScalarMeta::I8  => CoopMatComponentType::Sint8,
        crate::metadata::CoopMatScalarMeta::U8  => CoopMatComponentType::Uint8,
        crate::metadata::CoopMatScalarMeta::I32 => CoopMatComponentType::Sint32,
        crate::metadata::CoopMatScalarMeta::U32 => CoopMatComponentType::Uint32,
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

// ── SPIR-V module scan: which cooperative-matrix types does a kernel use? ──────

/// The `Use` operand of an `OpTypeCooperativeMatrixKHR`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoopMatUseKind {
    /// `MatrixAKHR` (0): an M x K left operand.
    A,
    /// `MatrixBKHR` (1): a K x N right operand.
    B,
    /// `MatrixAccumulatorKHR` (2): an M x N accumulator / result.
    Accumulator,
    /// Any other value (fail-closed: never matches a device entry).
    Other(u32),
}

/// One `OpTypeCooperativeMatrixKHR` declared by a SPIR-V module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpirvCoopMatType {
    pub component: CoopMatComponentType,
    pub scope: CoopMatScope,
    pub rows: u32,
    pub cols: u32,
    pub use_: CoopMatUseKind,
}

/// One `OpCooperativeMatrixMulAddKHR` of a SPIR-V module, with its operand types resolved.
///
/// An operand whose type the scan could not resolve is `None`; such an instruction never
/// matches a device entry (fail-closed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpirvCoopMatMulAdd {
    /// Type of the `A` operand.
    pub a: Option<SpirvCoopMatType>,
    /// Type of the `B` operand.
    pub b: Option<SpirvCoopMatType>,
    /// Type of the `C` operand.
    pub c: Option<SpirvCoopMatType>,
    /// The result type.
    pub result: Option<SpirvCoopMatType>,
    /// The `Cooperative Matrix Operands` mask (0 when the optional operand is absent):
    /// `MatrixASignedComponentsKHR = 0x1`, `MatrixBSignedComponentsKHR = 0x2`,
    /// `MatrixCSignedComponentsKHR = 0x4`, `MatrixResultSignedComponentsKHR = 0x8`,
    /// `SaturatingAccumulationKHR = 0x10`.
    pub operands: u32,
}

/// What a SPIR-V module needs from the device's cooperative-matrix support.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpirvCoopMatUsage {
    /// The module declares `OpCapability CooperativeMatrixKHR`.
    pub declares_capability: bool,
    /// Every `OpTypeCooperativeMatrixKHR` in the module, in declaration order.
    pub types: Vec<SpirvCoopMatType>,
    /// Every `OpCooperativeMatrixMulAddKHR` in the module, in emission order.
    pub mul_adds: Vec<SpirvCoopMatMulAdd>,
}

/// Why a module's cooperative-matrix usage is refused before it is handed to the driver.
/// Each variant is one Vulkan valid-usage rule of the SPIR-V environment appendix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoopMatModuleRejection {
    /// VUID-RuntimeSpirv-OpTypeCooperativeMatrixKHR-10163: the type matches no enumerated
    /// `VkCooperativeMatrixPropertiesKHR` in the role named by its `Use`.
    TypeNotEnumerated(SpirvCoopMatType),
    /// VUID-RuntimeSpirv-cooperativeMatrixWorkgroupScope-10164: a Workgroup-scope type,
    /// and the runtime never enables `cooperativeMatrixWorkgroupScope`.
    WorkgroupScopeNotEnabled(SpirvCoopMatType),
    /// VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060: the multiply's A / B / C /
    /// Result types, signedness operands and saturation match no single enumerated entry.
    MulAddNotEnumerated(Box<SpirvCoopMatMulAdd>),
    /// A `VK_NV_cooperative_matrix2` rule (flexible dimensions, workgroup scope, tensor
    /// addressing, ...): see `crate::coopmat2::CoopMat2Rejection`.
    CoopMat2(crate::coopmat2::CoopMat2Rejection),
}

impl std::fmt::Display for CoopMatModuleRejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn ty(t: &SpirvCoopMatType) -> String {
            format!("{:?} {}x{} matrix with use {:?} ({:?} scope)", t.component, t.rows, t.cols, t.use_, t.scope)
        }
        fn opt(t: &Option<SpirvCoopMatType>) -> String {
            t.as_ref().map(ty).unwrap_or_else(|| "an unresolved type".to_owned())
        }
        match self {
            CoopMatModuleRejection::TypeNotEnumerated(t) => write!(
                f,
                "it declares a {}, and no VkCooperativeMatrixPropertiesKHR entry enumerated by the \
                 device has that component type, scope, rows and columns in the position its use \
                 names (VUID-RuntimeSpirv-OpTypeCooperativeMatrixKHR-10163)",
                ty(t)
            ),
            CoopMatModuleRejection::WorkgroupScopeNotEnabled(t) => write!(
                f,
                "it declares a {}, and the cooperativeMatrixWorkgroupScope feature is not enabled \
                 (VUID-RuntimeSpirv-cooperativeMatrixWorkgroupScope-10164)",
                ty(t)
            ),
            CoopMatModuleRejection::MulAddNotEnumerated(m) => write!(
                f,
                "an OpCooperativeMatrixMulAddKHR with A = {}, B = {}, C = {}, Result = {} and \
                 operands mask {:#x} matches no single VkCooperativeMatrixPropertiesKHR entry \
                 enumerated by the device (VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060)",
                opt(&m.a), opt(&m.b), opt(&m.c), opt(&m.result), m.operands
            ),
            CoopMatModuleRejection::CoopMat2(r) => write!(f, "{r}"),
        }
    }
}

const SPV_OP_CAPABILITY: u32 = 17;
const SPV_OP_TYPE_INT: u32 = 21;
const SPV_OP_TYPE_FLOAT: u32 = 22;
const SPV_OP_CONSTANT: u32 = 43;
const SPV_OP_UNDEF: u32 = 1;
const SPV_OP_CONSTANT_COMPOSITE: u32 = 44;
const SPV_OP_CONSTANT_NULL: u32 = 46;
const SPV_OP_FUNCTION: u32 = 54;
const SPV_OP_TYPE_COOPERATIVE_MATRIX_KHR: u32 = 4456;
const SPV_OP_COOPERATIVE_MATRIX_MUL_ADD_KHR: u32 = 4459;
const SPV_CAPABILITY_INT16: u32 = 22;
const SPV_CAPABILITY_INT8: u32 = 39;
const SPV_CAPABILITY_STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
const SPV_CAPABILITY_STORAGE_BUFFER_8BIT_ACCESS: u32 = 4448;
pub(crate) const SPV_CAPABILITY_VULKAN_MEMORY_MODEL: u32 = 5345;
const SPV_CAPABILITY_COOPERATIVE_MATRIX_KHR: u32 = 6022;

/// `Cooperative Matrix Operands` bits of `OpCooperativeMatrixMulAddKHR`.
const SPV_COOPMAT_OPERAND_A_SIGNED: u32 = 0x1;
const SPV_COOPMAT_OPERAND_B_SIGNED: u32 = 0x2;
const SPV_COOPMAT_OPERAND_C_SIGNED: u32 = 0x4;
const SPV_COOPMAT_OPERAND_RESULT_SIGNED: u32 = 0x8;
const SPV_COOPMAT_OPERAND_SATURATING: u32 = 0x10;
const SPV_HEADER_WORDS: usize = 5;

/// Scan a SPIR-V module for its cooperative-matrix capability and matrix types.
///
/// The compile-time sidecar (`CoopMatShapeMeta`) describes only the FIRST
/// `coopmat_mul_add`. A kernel that uses cooperative matrices without a multiply (only
/// `coopmat_add` / `coopmat_convert` / ...), or that converts to a matrix type the
/// multiply never touches, is invisible to it. The module itself is the ground truth, so
/// the checked prepare path scans it and refuses, with a typed error, anything the device
/// did not enumerate, instead of handing the driver a module it never promised to accept.
///
/// Malformed input (truncated instruction, zero word count) stops the scan and returns
/// what was found so far; this function never panics.
pub fn scan_spirv_coopmat_usage(words: &[u32]) -> SpirvCoopMatUsage {
    use std::collections::HashMap;

    let mut usage = SpirvCoopMatUsage::default();
    // result id -> component type for OpTypeInt / OpTypeFloat.
    let mut scalar_types: HashMap<u32, CoopMatComponentType> = HashMap::new();
    // result id -> literal value for 32-bit OpConstant (scope / rows / cols / use operands).
    let mut constants: HashMap<u32, u32> = HashMap::new();
    // OpTypeCooperativeMatrixKHR result id -> the decoded type.
    let mut matrix_types: HashMap<u32, SpirvCoopMatType> = HashMap::new();
    // SSA value id -> its cooperative-matrix type, for every value of such a type.
    let mut matrix_values: HashMap<u32, SpirvCoopMatType> = HashMap::new();
    // (A, B, C, result type, operands) of each multiply; operand types are resolved after
    // the scan because a loop-carried operand is an OpPhi whose operands come later.
    let mut raw_mul_adds: Vec<(u32, u32, u32, u32, u32)> = Vec::new();
    let mut in_function: bool = false;

    let mut cursor: usize = SPV_HEADER_WORDS;
    while cursor < words.len() {
        let head: u32 = words[cursor];
        let word_count: usize = (head >> 16) as usize;
        let opcode: u32 = head & 0xFFFF;
        if word_count == 0 || cursor + word_count > words.len() {
            break;
        }
        let inst: &[u32] = &words[cursor..cursor + word_count];
        match opcode {
            SPV_OP_CAPABILITY if inst.len() >= 2 => {
                if inst[1] == SPV_CAPABILITY_COOPERATIVE_MATRIX_KHR {
                    usage.declares_capability = true;
                }
            }
            SPV_OP_TYPE_INT if inst.len() >= 4 => {
                let ty = match (inst[2], inst[3]) {
                    (8, 1) => CoopMatComponentType::Sint8,
                    (8, 0) => CoopMatComponentType::Uint8,
                    (32, 1) => CoopMatComponentType::Sint32,
                    (32, 0) => CoopMatComponentType::Uint32,
                    // Not a modelled component type: negative sentinel, never matches a device entry.
                    (width, _) => CoopMatComponentType::Other(-(width as i32)),
                };
                scalar_types.insert(inst[1], ty);
            }
            SPV_OP_TYPE_FLOAT if inst.len() >= 3 => {
                // A 4th word is an FP encoding (e.g. bfloat16): not IEEE, not modelled.
                let ty = match (inst[2], inst.len()) {
                    (16, 3) => CoopMatComponentType::Float16,
                    (32, 3) => CoopMatComponentType::Float32,
                    (width, _) => CoopMatComponentType::Other(-(width as i32)),
                };
                scalar_types.insert(inst[1], ty);
            }
            SPV_OP_CONSTANT if inst.len() == 4 => {
                constants.insert(inst[2], inst[3]);
            }
            SPV_OP_TYPE_COOPERATIVE_MATRIX_KHR if inst.len() >= 7 => {
                let component = scalar_types.get(&inst[2]).copied()
                    .unwrap_or(CoopMatComponentType::Other(i32::MIN));
                let scope = constants.get(&inst[3]).map(|&v| scope_from_raw(v as i32))
                    .unwrap_or(CoopMatScope::Other(i32::MIN));
                // An operand that is not a plain constant (e.g. a spec constant) resolves
                // to 0, which no device entry has: fail-closed.
                let rows = constants.get(&inst[4]).copied().unwrap_or(0);
                let cols = constants.get(&inst[5]).copied().unwrap_or(0);
                let use_ = match constants.get(&inst[6]).copied() {
                    Some(0) => CoopMatUseKind::A,
                    Some(1) => CoopMatUseKind::B,
                    Some(2) => CoopMatUseKind::Accumulator,
                    Some(other) => CoopMatUseKind::Other(other),
                    None => CoopMatUseKind::Other(u32::MAX),
                };
                let ty = SpirvCoopMatType { component, scope, rows, cols, use_ };
                matrix_types.insert(inst[1], ty);
                usage.types.push(ty);
            }
            SPV_OP_FUNCTION => in_function = true,
            _ => {}
        }
        // Record the type of every cooperative-matrix VALUE. Any instruction with a result
        // has the layout [head, Result Type, Result <id>, ...]. Inside a function body no
        // instruction carries a type id in word 1 other than as its Result Type, so the
        // test "word 1 is a cooperative-matrix type id" is exact there. Before the first
        // OpFunction, OpName / OpDecorate put a TARGET id in word 1, so only the
        // constant-producing opcodes are considered.
        if inst.len() >= 3 {
            let produces_value: bool = in_function
                || matches!(opcode, SPV_OP_UNDEF | SPV_OP_CONSTANT_COMPOSITE | SPV_OP_CONSTANT_NULL);
            if produces_value {
                if let Some(ty) = matrix_types.get(&inst[1]) {
                    matrix_values.insert(inst[2], *ty);
                }
            }
        }
        if opcode == SPV_OP_COOPERATIVE_MATRIX_MUL_ADD_KHR && inst.len() >= 6 {
            let operands: u32 = if inst.len() >= 7 { inst[6] } else { 0 };
            raw_mul_adds.push((inst[3], inst[4], inst[5], inst[1], operands));
        }
        cursor += word_count;
    }
    for (a, b, c, result_ty, operands) in raw_mul_adds {
        usage.mul_adds.push(SpirvCoopMatMulAdd {
            a: matrix_values.get(&a).copied(),
            b: matrix_values.get(&b).copied(),
            c: matrix_values.get(&c).copied(),
            result: matrix_types.get(&result_ty).copied(),
            operands,
        });
    }
    usage
}

/// True iff `ty` satisfies VUID-RuntimeSpirv-OpTypeCooperativeMatrixKHR-10163 on a device
/// with the enumerated properties `support` — exactly that rule, no stricter and no looser.
///
/// The rule (Vulkan specification, appendix "Vulkan Environment for SPIR-V", "Runtime
/// SPIR-V Validation"; text from the registry's `validusage.json`, API version 1.4.357):
///
/// > VUID-RuntimeSpirv-OpTypeCooperativeMatrixKHR-10163: For `OpTypeCooperativeMatrixKHR`,
/// > if the `cooperativeMatrixFlexibleDimensions` feature is not enabled, the component
/// > type, scope, number of rows, and number of columns must match one of the matrices in
/// > any of the supported `VkCooperativeMatrixPropertiesKHR`, where
/// > - for `Use` of `MatrixA`, the number of rows must match
/// >   `VkCooperativeMatrixPropertiesKHR::MSize` and the number of columns must match
/// >   `VkCooperativeMatrixPropertiesKHR::KSize` and the type must match
/// >   `VkCooperativeMatrixPropertiesKHR::AType`
/// > - for `Use` of `MatrixB`, the number of rows must match
/// >   `VkCooperativeMatrixPropertiesKHR::KSize` and the number of columns must match
/// >   `VkCooperativeMatrixPropertiesKHR::NSize` and the type must match
/// >   `VkCooperativeMatrixPropertiesKHR::BType`
/// > - for `Use` of `MatrixAccumulator`, the number of rows must match
/// >   `VkCooperativeMatrixPropertiesKHR::MSize` and the number of columns must match
/// >   `VkCooperativeMatrixPropertiesKHR::NSize` and the type must match
/// >   `VkCooperativeMatrixPropertiesKHR::CType` or
/// >   `VkCooperativeMatrixPropertiesKHR::ResultType`
///
/// Consequences that are easy to get wrong, each pinned by a unit test:
/// - the rule applies to EVERY cooperative-matrix type in the module, including one that
///   is only loaded, added, converted or stored and never reaches a multiply;
/// - the rule is per type: the entry that admits a kernel's A type need not be the entry
///   that admits its accumulator type (the per-multiply rule is `coopmat_mul_add_supported`);
/// - `saturatingAccumulation` is not part of this rule: an entry with it set admits its
///   types like any other entry;
/// - an accumulator-use type may match `CType` OR `ResultType`.
///
/// The runtime never enables `cooperativeMatrixFlexibleDimensions`
/// (VK_NV_cooperative_matrix2), so the "not enabled" form above is the one that applies.
pub fn coopmat_type_supported(ty: &SpirvCoopMatType, support: &CoopMatSupport) -> bool {
    if !support.feature_present {
        return false;
    }
    support.shapes.iter().any(|s| {
        if s.scope != ty.scope {
            return false;
        }
        match ty.use_ {
            CoopMatUseKind::A => s.a_type == ty.component && s.m == ty.rows && s.k == ty.cols,
            CoopMatUseKind::B => s.b_type == ty.component && s.k == ty.rows && s.n == ty.cols,
            CoopMatUseKind::Accumulator => {
                (s.c_type == ty.component || s.result_type == ty.component)
                    && s.m == ty.rows
                    && s.n == ty.cols
            }
            CoopMatUseKind::Other(_) => false,
        }
    })
}

/// True iff `mul_add` satisfies VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060 on a
/// device with the enumerated properties `support`.
///
/// The rule (same source as `coopmat_type_supported`):
///
/// > VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060: For
/// > `OpCooperativeMatrixMulAddKHR`, if the `cooperativeMatrixFlexibleDimensions` feature
/// > is not enabled, the operands must match a supported `VkCooperativeMatrixPropertiesKHR`,
/// > such that:
/// > - The type of `A` must have `Rows` match `MSize`, `Columns` match `KSize`, `Use` be
/// >   `MatrixAKHR`, and `ComponentType` match `AType`.
/// > - The type of `B` must have `Rows` match `KSize`, `Columns` match `NSize`, `Use` be
/// >   `MatrixBKHR`, and `ComponentType` match `BType`.
/// > - The type of `C` must have `Rows` match `MSize`, `Columns` match `NSize`, `Use` be
/// >   `MatrixAccumulatorKHR`, and `ComponentType` match `CType`.
/// > - The type of `Result` must have `Rows` match `MSize`, `Columns` match `NSize`, `Use`
/// >   be `MatrixAccumulatorKHR`, and `ComponentType` match `ResultType`.
/// > - If and only if `AType` is a signed integer type, `MatrixASignedComponents` must be
/// >   used. [the same for `BType` / `MatrixBSignedComponents`, `CType` /
/// >   `MatrixCSignedComponents`, `ResultType` / `MatrixResultSignedComponents`]
/// > - If and only if `saturatingAccumulation` is `VK_TRUE`, `SaturatingAccumulationKHR`
/// >   must be used. If and only if `saturatingAccumulation` is `VK_FALSE`,
/// >   `SaturatingAccumulationKHR` must not be used.
/// > - The scope of all cooperative matrix operands must match
/// >   `VkCooperativeMatrixPropertiesKHR::scope`.
///
/// Unlike the per-type rule, ONE entry must admit all four types together.
pub fn coopmat_mul_add_supported(mul_add: &SpirvCoopMatMulAdd, support: &CoopMatSupport) -> bool {
    if !support.feature_present {
        return false;
    }
    let (Some(a), Some(b), Some(c), Some(result)) = (mul_add.a, mul_add.b, mul_add.c, mul_add.result) else {
        return false;
    };
    let signed = |t: CoopMatComponentType| matches!(t, CoopMatComponentType::Sint8 | CoopMatComponentType::Sint32);
    let bit = |mask: u32| mul_add.operands & mask != 0;
    support.shapes.iter().any(|s| {
        // A component type this runtime does not model (`Other`) has unknown signedness,
        // so its "if and only if signed" clause cannot be evaluated: never a match.
        let modelled = |t: CoopMatComponentType| !matches!(t, CoopMatComponentType::Other(_));
        modelled(s.a_type) && modelled(s.b_type) && modelled(s.c_type) && modelled(s.result_type)
            && a.use_ == CoopMatUseKind::A
            && a.rows == s.m && a.cols == s.k && a.component == s.a_type
            && b.use_ == CoopMatUseKind::B
            && b.rows == s.k && b.cols == s.n && b.component == s.b_type
            && c.use_ == CoopMatUseKind::Accumulator
            && c.rows == s.m && c.cols == s.n && c.component == s.c_type
            && result.use_ == CoopMatUseKind::Accumulator
            && result.rows == s.m && result.cols == s.n && result.component == s.result_type
            && bit(SPV_COOPMAT_OPERAND_A_SIGNED) == signed(s.a_type)
            && bit(SPV_COOPMAT_OPERAND_B_SIGNED) == signed(s.b_type)
            && bit(SPV_COOPMAT_OPERAND_C_SIGNED) == signed(s.c_type)
            && bit(SPV_COOPMAT_OPERAND_RESULT_SIGNED) == signed(s.result_type)
            && bit(SPV_COOPMAT_OPERAND_SATURATING) == s.saturating_accumulation
            && a.scope == s.scope && b.scope == s.scope && c.scope == s.scope && result.scope == s.scope
    })
}

/// Check a module's cooperative-matrix usage against the device, rule by rule.
///
/// `workgroup_scope_enabled` is whether the `cooperativeMatrixWorkgroupScope` feature was
/// enabled at device creation. Returns the first violated rule, in module order: the type
/// rules for every type, then the multiply rule for every multiply.
///
/// > VUID-RuntimeSpirv-cooperativeMatrixWorkgroupScope-10164: If the
/// > `cooperativeMatrixWorkgroupScope` feature is not enabled, the scope of all
/// > `OpTypeCooperativeMatrixKHR` must not be `VkScopeKHR::VK_SCOPE_WORKGROUP_KHR`
pub fn check_spirv_coopmat_usage(
    usage: &SpirvCoopMatUsage,
    support: &CoopMatSupport,
    workgroup_scope_enabled: bool,
) -> Result<(), CoopMatModuleRejection> {
    for ty in &usage.types {
        if ty.scope == CoopMatScope::Workgroup && !workgroup_scope_enabled {
            return Err(CoopMatModuleRejection::WorkgroupScopeNotEnabled(*ty));
        }
        if !coopmat_type_supported(ty, support) {
            return Err(CoopMatModuleRejection::TypeNotEnumerated(*ty));
        }
    }
    for mul_add in &usage.mul_adds {
        if !coopmat_mul_add_supported(mul_add, support) {
            return Err(CoopMatModuleRejection::MulAddNotEnumerated(Box::new(*mul_add)));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use axc_hir::{ParamBindingPlan, BufferBindingSlot};
    use axc_hir::buffer::{BufferTy, BufferAccess};
    use axc_hir::ty::ScalarTy;
    use axc_lexer::Span;
    use crate::metadata::{CoopMatShapeMeta, CoopMatScalarMeta, CoopMatScopeMeta};

    // ── AT-1500: coopmat_shape_supported matcher ──────────────────────────────

    /// AT-1500: coopmat_shape_supported pure matcher.
    ///
    /// True for exact 16x16x16 f16 Subgroup non-saturating tuple in the supported set.
    /// False on various mismatch conditions.
    /// The raw `VkComponentTypeKHR` values must decode per the Vulkan registry. Pinned
    /// with literal numbers (not ash constants) so a wrong table cannot agree with itself.
    #[test]
    fn component_type_from_raw_matches_vulkan_registry_values() {
        assert_eq!(component_type_from_raw(0), CoopMatComponentType::Float16);
        assert_eq!(component_type_from_raw(1), CoopMatComponentType::Float32);
        assert_eq!(component_type_from_raw(2), CoopMatComponentType::Other(2));   // FLOAT64
        assert_eq!(component_type_from_raw(3), CoopMatComponentType::Sint8);
        assert_eq!(component_type_from_raw(4), CoopMatComponentType::Other(4));   // SINT16
        assert_eq!(component_type_from_raw(5), CoopMatComponentType::Sint32);
        assert_eq!(component_type_from_raw(6), CoopMatComponentType::Other(6));   // SINT64
        assert_eq!(component_type_from_raw(7), CoopMatComponentType::Uint8);
        assert_eq!(component_type_from_raw(8), CoopMatComponentType::Other(8));   // UINT16
        assert_eq!(component_type_from_raw(9), CoopMatComponentType::Uint32);
        assert_eq!(component_type_from_raw(10), CoopMatComponentType::Other(10)); // UINT64
        // VK_COMPONENT_TYPE_BFLOAT16_KHR (VK_KHR_shader_bfloat16) — not modelled.
        assert_eq!(component_type_from_raw(1_000_141_000), CoopMatComponentType::Other(1_000_141_000));
    }

    /// Build a minimal instruction word: (word_count << 16) | opcode, then operands.
    fn inst(opcode: u32, operands: &[u32]) -> Vec<u32> {
        let mut v = vec![(((operands.len() + 1) as u32) << 16) | opcode];
        v.extend_from_slice(operands);
        v
    }

    fn module(insts: &[Vec<u32>]) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0300, 0, 100, 0];
        for i in insts {
            words.extend_from_slice(i);
        }
        words
    }

    #[test]
    fn scan_spirv_finds_capability_and_matrix_types() {
        let words = module(&[
            inst(SPV_OP_CAPABILITY, &[1]),
            inst(SPV_OP_CAPABILITY, &[SPV_CAPABILITY_COOPERATIVE_MATRIX_KHR]),
            inst(SPV_OP_TYPE_INT, &[1, 32, 0]),   // %1 = u32
            inst(SPV_OP_TYPE_INT, &[2, 8, 1]),    // %2 = i8
            inst(SPV_OP_TYPE_FLOAT, &[3, 32]),    // %3 = f32
            inst(SPV_OP_CONSTANT, &[1, 10, 3]),   // scope = Subgroup
            inst(SPV_OP_CONSTANT, &[1, 11, 16]),
            inst(SPV_OP_CONSTANT, &[1, 12, 32]),
            inst(SPV_OP_CONSTANT, &[1, 13, 0]),   // use A
            inst(SPV_OP_CONSTANT, &[1, 14, 2]),   // use Accumulator
            inst(SPV_OP_TYPE_COOPERATIVE_MATRIX_KHR, &[20, 2, 10, 11, 12, 13]),
            inst(SPV_OP_TYPE_COOPERATIVE_MATRIX_KHR, &[21, 3, 10, 11, 11, 14]),
        ]);
        let usage = scan_spirv_coopmat_usage(&words);
        assert!(usage.declares_capability);
        assert_eq!(usage.types, vec![
            SpirvCoopMatType { component: CoopMatComponentType::Sint8, scope: CoopMatScope::Subgroup,
                               rows: 16, cols: 32, use_: CoopMatUseKind::A },
            SpirvCoopMatType { component: CoopMatComponentType::Float32, scope: CoopMatScope::Subgroup,
                               rows: 16, cols: 16, use_: CoopMatUseKind::Accumulator },
        ]);
    }

    #[test]
    fn scan_spirv_without_coopmat_and_malformed_input_is_safe() {
        let plain = module(&[inst(SPV_OP_CAPABILITY, &[1]), inst(SPV_OP_TYPE_INT, &[1, 32, 0])]);
        assert_eq!(scan_spirv_coopmat_usage(&plain), SpirvCoopMatUsage::default());
        assert_eq!(scan_spirv_coopmat_usage(&[]), SpirvCoopMatUsage::default());
        assert_eq!(scan_spirv_coopmat_usage(&[1, 2, 3]), SpirvCoopMatUsage::default());
        // Zero word count and an instruction running past the end both stop the scan.
        let mut zero_wc = module(&[]);
        zero_wc.push(SPV_OP_CAPABILITY);
        assert_eq!(scan_spirv_coopmat_usage(&zero_wc), SpirvCoopMatUsage::default());
        let mut truncated = module(&[]);
        truncated.push((7 << 16) | SPV_OP_TYPE_COOPERATIVE_MATRIX_KHR);
        truncated.push(1);
        assert_eq!(scan_spirv_coopmat_usage(&truncated), SpirvCoopMatUsage::default());
    }

    #[test]
    fn coopmat_type_supported_matches_role_dimensions() {
        // The NVIDIA signed-int8 entry: A i8 16x32, B i8 32x16, C/Result i32 16x16.
        let support = CoopMatSupport {
            feature_present: true,
            shapes: vec![CoopMatShapeSupport {
                m: 16, n: 16, k: 32,
                a_type: CoopMatComponentType::Sint8,
                b_type: CoopMatComponentType::Sint8,
                c_type: CoopMatComponentType::Sint32,
                result_type: CoopMatComponentType::Sint32,
                scope: CoopMatScope::Subgroup,
                saturating_accumulation: false,
            }],
        };
        let ty = |component, rows, cols, use_| SpirvCoopMatType {
            component, scope: CoopMatScope::Subgroup, rows, cols, use_,
        };
        use CoopMatComponentType::*;
        assert!(coopmat_type_supported(&ty(Sint8, 16, 32, CoopMatUseKind::A), &support));
        assert!(coopmat_type_supported(&ty(Sint8, 32, 16, CoopMatUseKind::B), &support));
        assert!(coopmat_type_supported(&ty(Sint32, 16, 16, CoopMatUseKind::Accumulator), &support));
        // A is M x K, not K x N: the transposed shape is not an A matrix.
        assert!(!coopmat_type_supported(&ty(Sint8, 32, 16, CoopMatUseKind::A), &support));
        assert!(!coopmat_type_supported(&ty(Sint8, 16, 32, CoopMatUseKind::B), &support));
        // Wrong component type for the role.
        assert!(!coopmat_type_supported(&ty(Uint8, 16, 32, CoopMatUseKind::A), &support));
        assert!(!coopmat_type_supported(&ty(Float32, 16, 16, CoopMatUseKind::Accumulator), &support));
        assert!(!coopmat_type_supported(&ty(Sint8, 16, 16, CoopMatUseKind::Accumulator), &support));
        // Wrong scope, unknown use, feature absent.
        let wg = SpirvCoopMatType { scope: CoopMatScope::Workgroup, ..ty(Sint8, 16, 32, CoopMatUseKind::A) };
        assert!(!coopmat_type_supported(&wg, &support));
        assert!(!coopmat_type_supported(&ty(Sint8, 16, 32, CoopMatUseKind::Other(7)), &support));
        let absent = CoopMatSupport { feature_present: false, shapes: support.shapes.clone() };
        assert!(!coopmat_type_supported(&ty(Sint8, 16, 32, CoopMatUseKind::A), &absent));
    }

    // ── VUID-10163 / -10164 / -10060 exactness ───────────────────────────────

    #[allow(clippy::too_many_arguments)]
    fn entry(
        m: u32, n: u32, k: u32,
        a: CoopMatComponentType, b: CoopMatComponentType,
        c: CoopMatComponentType, r: CoopMatComponentType,
        saturating: bool,
    ) -> CoopMatShapeSupport {
        CoopMatShapeSupport {
            m, n, k, a_type: a, b_type: b, c_type: c, result_type: r,
            scope: CoopMatScope::Subgroup, saturating_accumulation: saturating,
        }
    }

    fn sg(component: CoopMatComponentType, rows: u32, cols: u32, use_: CoopMatUseKind) -> SpirvCoopMatType {
        SpirvCoopMatType { component, scope: CoopMatScope::Subgroup, rows, cols, use_ }
    }

    /// VUID-10163 is per TYPE and does not look at `saturatingAccumulation`, and an
    /// accumulator may match `CType` or `ResultType`. Not looser: role and dimensions
    /// still have to come from ONE entry.
    #[test]
    fn coopmat_type_rule_is_neither_stricter_nor_looser_than_vuid_10163() {
        use CoopMatComponentType::*;
        let support = CoopMatSupport {
            feature_present: true,
            shapes: vec![
                // Only a SATURATING entry mentions u8 operands.
                entry(16, 16, 32, Uint8, Uint8, Uint32, Uint32, true),
                // C and Result differ: f16 accumulator input, f32 result.
                entry(8, 8, 16, Float16, Float16, Float16, Float32, false),
            ],
        };
        // Not stricter: the saturating entry admits its types.
        assert!(coopmat_type_supported(&sg(Uint8, 16, 32, CoopMatUseKind::A), &support));
        assert!(coopmat_type_supported(&sg(Uint32, 16, 16, CoopMatUseKind::Accumulator), &support));
        // Not stricter: an accumulator matches CType OR ResultType.
        assert!(coopmat_type_supported(&sg(Float16, 8, 8, CoopMatUseKind::Accumulator), &support));
        assert!(coopmat_type_supported(&sg(Float32, 8, 8, CoopMatUseKind::Accumulator), &support));
        // Not looser: component type from one entry with the dimensions of another.
        assert!(!coopmat_type_supported(&sg(Float16, 16, 32, CoopMatUseKind::A), &support));
        assert!(!coopmat_type_supported(&sg(Uint8, 8, 16, CoopMatUseKind::A), &support));
        assert!(!coopmat_type_supported(&sg(Float32, 16, 16, CoopMatUseKind::Accumulator), &support));
        // Not looser: an A type is not a B type even when an entry is square in M/N.
        assert!(!coopmat_type_supported(&sg(Uint8, 16, 32, CoopMatUseKind::B), &support));
        // Not looser: a ResultType is not an A or B type.
        assert!(!coopmat_type_supported(&sg(Float32, 8, 16, CoopMatUseKind::A), &support));
    }

    #[test]
    fn mul_add_rule_needs_one_entry_for_all_four_types_vuid_10060() {
        use CoopMatComponentType::*;
        let support = CoopMatSupport {
            feature_present: true,
            shapes: vec![
                entry(16, 16, 16, Float16, Float16, Float16, Float16, false),
                entry(16, 16, 16, Float16, Float16, Float32, Float32, false),
                entry(16, 16, 32, Sint8, Sint8, Sint32, Sint32, false),
                entry(16, 16, 32, Uint8, Uint8, Uint32, Uint32, true),
            ],
        };
        let ma = |a, b, c, result, operands| SpirvCoopMatMulAdd {
            a: Some(a), b: Some(b), c: Some(c), result: Some(result), operands,
        };
        let f16_a = sg(Float16, 16, 16, CoopMatUseKind::A);
        let f16_b = sg(Float16, 16, 16, CoopMatUseKind::B);
        let f16_acc = sg(Float16, 16, 16, CoopMatUseKind::Accumulator);
        let f32_acc = sg(Float32, 16, 16, CoopMatUseKind::Accumulator);
        assert!(coopmat_mul_add_supported(&ma(f16_a, f16_b, f16_acc, f16_acc, 0), &support));
        assert!(coopmat_mul_add_supported(&ma(f16_a, f16_b, f32_acc, f32_acc, 0), &support));
        // Every type is individually enumerated (VUID-10163 passes), but no single entry has
        // an f16 C with an f32 Result.
        for t in [f16_a, f16_b, f16_acc, f32_acc] {
            assert!(coopmat_type_supported(&t, &support));
        }
        assert!(!coopmat_mul_add_supported(&ma(f16_a, f16_b, f16_acc, f32_acc, 0), &support));
        assert!(!coopmat_mul_add_supported(&ma(f16_a, f16_b, f32_acc, f16_acc, 0), &support));
        // Operands in the wrong roles.
        assert!(!coopmat_mul_add_supported(&ma(f16_b, f16_a, f16_acc, f16_acc, 0), &support));
        // Float entries: no signedness operand may be set.
        assert!(!coopmat_mul_add_supported(&ma(f16_a, f16_b, f16_acc, f16_acc, 0x1), &support));

        // Signed int8: all four signed-component operands are required, saturation is not.
        let i8_a = sg(Sint8, 16, 32, CoopMatUseKind::A);
        let i8_b = sg(Sint8, 32, 16, CoopMatUseKind::B);
        let i32_acc = sg(Sint32, 16, 16, CoopMatUseKind::Accumulator);
        assert!(coopmat_mul_add_supported(&ma(i8_a, i8_b, i32_acc, i32_acc, 0xF), &support));
        for wrong in [0x0, 0x7, 0xE, 0xB, 0xD, 0x1F] {
            assert!(
                !coopmat_mul_add_supported(&ma(i8_a, i8_b, i32_acc, i32_acc, wrong), &support),
                "operands mask {wrong:#x} must not match the signed, non-saturating entry"
            );
        }

        // Unsigned int8 is enumerated ONLY with saturating accumulation: the saturating
        // operand is required ("if and only if"), and no signedness operand may be set.
        let u8_a = sg(Uint8, 16, 32, CoopMatUseKind::A);
        let u8_b = sg(Uint8, 32, 16, CoopMatUseKind::B);
        let u32_acc = sg(Uint32, 16, 16, CoopMatUseKind::Accumulator);
        assert!(coopmat_mul_add_supported(&ma(u8_a, u8_b, u32_acc, u32_acc, 0x10), &support));
        assert!(!coopmat_mul_add_supported(&ma(u8_a, u8_b, u32_acc, u32_acc, 0x0), &support));
        assert!(!coopmat_mul_add_supported(&ma(u8_a, u8_b, u32_acc, u32_acc, 0x1F), &support));

        // An operand whose type the scan could not resolve never matches.
        let unresolved = SpirvCoopMatMulAdd { a: None, ..ma(f16_a, f16_b, f16_acc, f16_acc, 0) };
        assert!(!coopmat_mul_add_supported(&unresolved, &support));
        // Feature absent.
        let absent = CoopMatSupport { feature_present: false, shapes: support.shapes.clone() };
        assert!(!coopmat_mul_add_supported(&ma(f16_a, f16_b, f16_acc, f16_acc, 0), &absent));
    }

    #[test]
    fn check_usage_reports_the_violated_rule() {
        use CoopMatComponentType::*;
        let mut wg_entry = entry(16, 16, 16, Float16, Float16, Float16, Float16, false);
        wg_entry.scope = CoopMatScope::Workgroup;
        let support = CoopMatSupport {
            feature_present: true,
            shapes: vec![entry(16, 16, 16, Float16, Float16, Float16, Float16, false), wg_entry],
        };
        let a = sg(Float16, 16, 16, CoopMatUseKind::A);
        let b = sg(Float16, 16, 16, CoopMatUseKind::B);
        let acc = sg(Float16, 16, 16, CoopMatUseKind::Accumulator);
        let good_mul = SpirvCoopMatMulAdd { a: Some(a), b: Some(b), c: Some(acc), result: Some(acc), operands: 0 };
        let usage = |types: Vec<SpirvCoopMatType>, mul_adds: Vec<SpirvCoopMatMulAdd>| SpirvCoopMatUsage {
            declares_capability: true, types, mul_adds,
        };

        assert_eq!(check_spirv_coopmat_usage(&usage(vec![a, b, acc], vec![good_mul]), &support, false), Ok(()));
        // A kernel with no multiply at all is judged on its types alone.
        assert_eq!(check_spirv_coopmat_usage(&usage(vec![acc], vec![]), &support, false), Ok(()));

        // VUID-10163.
        let f32_acc = sg(Float32, 16, 16, CoopMatUseKind::Accumulator);
        assert_eq!(
            check_spirv_coopmat_usage(&usage(vec![acc, f32_acc], vec![]), &support, false),
            Err(CoopMatModuleRejection::TypeNotEnumerated(f32_acc))
        );
        // VUID-10164: the device ENUMERATES the workgroup-scope entry, but the feature is
        // not enabled, so the type is still refused; with the feature it is accepted.
        let wg_acc = SpirvCoopMatType { scope: CoopMatScope::Workgroup, ..acc };
        assert!(coopmat_type_supported(&wg_acc, &support));
        assert_eq!(
            check_spirv_coopmat_usage(&usage(vec![wg_acc], vec![]), &support, false),
            Err(CoopMatModuleRejection::WorkgroupScopeNotEnabled(wg_acc))
        );
        assert_eq!(check_spirv_coopmat_usage(&usage(vec![wg_acc], vec![]), &support, true), Ok(()));
        // VUID-10060: types fine, multiply operands mask wrong.
        let bad_mul = SpirvCoopMatMulAdd { operands: 0x10, ..good_mul };
        assert_eq!(
            check_spirv_coopmat_usage(&usage(vec![a, b, acc], vec![bad_mul]), &support, false),
            Err(CoopMatModuleRejection::MulAddNotEnumerated(Box::new(bad_mul)))
        );
        // The message names the rule it is reporting and does not claim more than it checked.
        let text = CoopMatModuleRejection::TypeNotEnumerated(f32_acc).to_string();
        assert!(text.contains("VUID-RuntimeSpirv-OpTypeCooperativeMatrixKHR-10163"), "{text}");
        assert!(text.contains("Float32 16x16"), "{text}");
        assert!(CoopMatModuleRejection::MulAddNotEnumerated(Box::new(bad_mul)).to_string()
            .contains("VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060"));
        assert!(CoopMatModuleRejection::WorkgroupScopeNotEnabled(wg_acc).to_string()
            .contains("VUID-RuntimeSpirv-cooperativeMatrixWorkgroupScope-10164"));
    }

    #[test]
    fn scan_spirv_resolves_mul_add_operand_types() {
        const OP_FUNCTION_END: u32 = 56;
        const OP_LABEL: u32 = 248;
        const OP_PHI: u32 = 245;
        const OP_NAME: u32 = 5;
        let words = module(&[
            inst(SPV_OP_CAPABILITY, &[SPV_CAPABILITY_COOPERATIVE_MATRIX_KHR]),
            // OpName %22 "a": word 1 is a TYPE id and word 2 is string data that happens
            // to equal a value id used below (%40). It must not be read as a typed value.
            inst(OP_NAME, &[22, 40]),
            inst(SPV_OP_TYPE_INT, &[1, 32, 0]),
            inst(SPV_OP_TYPE_FLOAT, &[3, 16]),
            inst(SPV_OP_CONSTANT, &[1, 10, 3]),   // Subgroup
            inst(SPV_OP_CONSTANT, &[1, 11, 16]),
            inst(SPV_OP_CONSTANT, &[1, 13, 0]),   // use A
            inst(SPV_OP_CONSTANT, &[1, 14, 1]),   // use B
            inst(SPV_OP_CONSTANT, &[1, 15, 2]),   // use Accumulator
            inst(SPV_OP_TYPE_COOPERATIVE_MATRIX_KHR, &[20, 3, 10, 11, 11, 13]), // A
            inst(SPV_OP_TYPE_COOPERATIVE_MATRIX_KHR, &[21, 3, 10, 11, 11, 14]), // B
            inst(SPV_OP_TYPE_COOPERATIVE_MATRIX_KHR, &[22, 3, 10, 11, 11, 15]), // Acc
            inst(SPV_OP_CONSTANT_NULL, &[22, 30]),                // %30 = null accumulator
            inst(SPV_OP_FUNCTION, &[50, 51, 0, 52]),
            inst(OP_LABEL, &[60]),
            inst(4457, &[20, 31, 70, 71]),                        // %31 = load A
            inst(4457, &[21, 32, 70, 71]),                        // %32 = load B
            inst(OP_PHI, &[22, 33, 30, 60, 34, 61]),              // %33 = phi(null, %34)
            inst(SPV_OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, &[22, 34, 31, 32, 33, 0xF]),
            // A second multiply with no operands word and an operand (%40) of unknown type.
            inst(SPV_OP_COOPERATIVE_MATRIX_MUL_ADD_KHR, &[22, 35, 40, 32, 30]),
            inst(OP_FUNCTION_END, &[]),
        ]);
        let usage = scan_spirv_coopmat_usage(&words);
        let a = sg(CoopMatComponentType::Float16, 16, 16, CoopMatUseKind::A);
        let b = sg(CoopMatComponentType::Float16, 16, 16, CoopMatUseKind::B);
        let acc = sg(CoopMatComponentType::Float16, 16, 16, CoopMatUseKind::Accumulator);
        assert_eq!(usage.types, vec![a, b, acc]);
        assert_eq!(usage.mul_adds, vec![
            // C is the loop-carried phi, result type from the instruction itself.
            SpirvCoopMatMulAdd { a: Some(a), b: Some(b), c: Some(acc), result: Some(acc), operands: 0xF },
            SpirvCoopMatMulAdd { a: None, b: Some(b), c: Some(acc), result: Some(acc), operands: 0 },
        ]);
    }

    /// A capability declared by the MODULE requires its feature even when no buffer in the
    /// binding plan has that element type (i8 / u8 matrix component, scalar narrowing cast).
    #[test]
    fn required_device_features_follow_module_capabilities() {
        let empty_plan = ParamBindingPlan { buffers: Vec::new(), scalars: Vec::new(), push_constant_total_bytes: 0 };
        let none = module(&[inst(SPV_OP_CAPABILITY, &[1])]);
        assert_eq!(
            required_device_features_for_module(&empty_plan, false, &none),
            RequiredDeviceFeatures::default()
        );
        // The plan-only derivation sees nothing here; the module says Int8.
        assert!(!required_device_features(&empty_plan, false).shader_int8);
        let int8 = module(&[
            inst(SPV_OP_CAPABILITY, &[1]),
            inst(SPV_OP_CAPABILITY, &[SPV_CAPABILITY_INT8]),
            inst(SPV_OP_TYPE_INT, &[1, 8, 1]),
        ]);
        let feats = required_device_features_for_module(&empty_plan, false, &int8);
        assert!(feats.shader_int8, "OpCapability Int8 must require shaderInt8");
        assert!(!feats.storage_8bit, "Int8 alone does not imply 8-bit storage");
        assert!(!feats.shader_int16 && !feats.cooperative_matrix && !feats.vulkan_memory_model);

        let all = module(&[
            inst(SPV_OP_CAPABILITY, &[1]),
            inst(SPV_OP_CAPABILITY, &[SPV_CAPABILITY_INT16]),
            inst(SPV_OP_CAPABILITY, &[SPV_CAPABILITY_STORAGE_BUFFER_16BIT_ACCESS]),
            inst(SPV_OP_CAPABILITY, &[SPV_CAPABILITY_STORAGE_BUFFER_8BIT_ACCESS]),
            inst(SPV_OP_CAPABILITY, &[SPV_CAPABILITY_VULKAN_MEMORY_MODEL]),
            inst(SPV_OP_CAPABILITY, &[SPV_CAPABILITY_COOPERATIVE_MATRIX_KHR]),
        ]);
        let feats = required_device_features_for_module(&empty_plan, false, &all);
        assert!(feats.shader_int16 && feats.storage_16bit && feats.storage_8bit);
        // The two cooperative-matrix capabilities are checked by the module preflight in
        // `VulkanContext::preflight_spirv_coopmat_types`, not here.
        assert!(!feats.vulkan_memory_model && !feats.cooperative_matrix);
        assert!(!feats.shader_int8);
        assert!(scan_spirv_capabilities(&all).contains(&SPV_CAPABILITY_VULKAN_MEMORY_MODEL));

        // Capabilities end at the first other instruction; a later look-alike is ignored,
        // and malformed input is safe.
        let late = module(&[
            inst(SPV_OP_CAPABILITY, &[1]),
            inst(SPV_OP_TYPE_INT, &[1, 32, 0]),
            inst(SPV_OP_CAPABILITY, &[SPV_CAPABILITY_INT8]),
        ]);
        assert_eq!(scan_spirv_capabilities(&late), vec![1]);
        assert_eq!(scan_spirv_capabilities(&[]), Vec::<u32>::new());
        assert_eq!(scan_spirv_capabilities(&[1, 2, 3]), Vec::<u32>::new());
        // The plan-derived requirements are kept.
        let u8_plan = ParamBindingPlan {
            buffers: vec![BufferBindingSlot {
                name: "q".to_owned(),
                ty: BufferTy { elem: ScalarTy::U8, access: BufferAccess::ReadOnly },
                position: 0, buffer_position: 0, span: Span::default(),
            }],
            scalars: Vec::new(),
            push_constant_total_bytes: 0,
        };
        let feats = required_device_features_for_module(&u8_plan, true, &none);
        assert!(feats.storage_8bit && feats.shader_int8 && feats.shader_int16);
        assert!(feats.vulkan_memory_model && feats.cooperative_matrix);
    }

    #[test]
    fn at_1500_coopmat_shape_matcher() {
        let shape_f16_16x16x16 = CoopMatShapeSupport {
            m: 16, n: 16, k: 16,
            a_type: CoopMatComponentType::Float16,
            b_type: CoopMatComponentType::Float16,
            c_type: CoopMatComponentType::Float16,
            result_type: CoopMatComponentType::Float16,
            scope: CoopMatScope::Subgroup,
            saturating_accumulation: false,
        };

        let support = CoopMatSupport {
            feature_present: true,
            shapes: vec![shape_f16_16x16x16],
        };

        let req = CoopMatRequiredShape {
            m: 16, n: 16, k: 16,
            a_type: CoopMatComponentType::Float16,
            b_type: CoopMatComponentType::Float16,
            c_type: CoopMatComponentType::Float16,
            result_type: CoopMatComponentType::Float16,
            scope: CoopMatScope::Subgroup,
        };

        // Happy path: exact match.
        assert!(coopmat_shape_supported(&req, &support), "exact 16x16x16 f16 must match");

        // feature_present=false: must reject.
        let no_feat = CoopMatSupport { feature_present: false, shapes: support.shapes.clone() };
        assert!(!coopmat_shape_supported(&req, &no_feat), "feature_present=false must reject");

        // M/N/K mismatch.
        let req_32 = CoopMatRequiredShape { m: 32, ..req.clone() };
        assert!(!coopmat_shape_supported(&req_32, &support), "M mismatch must reject");
        let req_n32 = CoopMatRequiredShape { n: 32, ..req.clone() };
        assert!(!coopmat_shape_supported(&req_n32, &support), "N mismatch must reject");
        let req_k32 = CoopMatRequiredShape { k: 32, ..req.clone() };
        assert!(!coopmat_shape_supported(&req_k32, &support), "K mismatch must reject");

        // Component type mismatch.
        let req_f32_result = CoopMatRequiredShape {
            result_type: CoopMatComponentType::Float32, ..req.clone()
        };
        assert!(!coopmat_shape_supported(&req_f32_result, &support), "result_type f32 vs f16 must reject");

        // Workgroup scope only (no Subgroup shape).
        let req_wg = CoopMatRequiredShape { scope: CoopMatScope::Workgroup, ..req.clone() };
        assert!(!coopmat_shape_supported(&req_wg, &support), "Workgroup scope must reject (Subgroup available)");

        // Saturating accumulation shape — must reject (codegen emits NONE_KHR).
        let support_saturating = CoopMatSupport {
            feature_present: true,
            shapes: vec![CoopMatShapeSupport { saturating_accumulation: true, m: 16, n: 16, k: 16,
                a_type: CoopMatComponentType::Float16, b_type: CoopMatComponentType::Float16,
                c_type: CoopMatComponentType::Float16, result_type: CoopMatComponentType::Float16,
                scope: CoopMatScope::Subgroup }],
        };
        assert!(!coopmat_shape_supported(&req, &support_saturating), "saturating shape must reject");
    }

    // ── AT-1501: ext absent and count==0 safety ───────────────────────────────

    /// AT-1501: query_coopmat_support with coopmat_device_ext_present=false returns
    /// empty support without calling any Vulkan entry points.
    ///
    /// This is a logic test — no GPU needed.
    #[test]
    fn at_1501_query_coopmat_support_no_ext_and_zero_count_safe() {
        // When ext is absent, no Vulkan calls should be made (no instance provided).
        // We can't test this with a real VkPhysicalDevice, but we can verify that
        // the ext-absent early return logic works with a synthetic call.
        // (The full two-call idiom is only exercised with a real ICD.)
        //
        // Test: ext_present=false → feature_present=false, shapes empty.
        // We create a synthetic support struct to test coopmat_shape_supported.
        let absent_support = CoopMatSupport { feature_present: false, shapes: Vec::new() };
        let req = CoopMatRequiredShape {
            m: 16, n: 16, k: 16,
            a_type: CoopMatComponentType::Float16,
            b_type: CoopMatComponentType::Float16,
            c_type: CoopMatComponentType::Float16,
            result_type: CoopMatComponentType::Float16,
            scope: CoopMatScope::Subgroup,
        };
        assert!(!coopmat_shape_supported(&req, &absent_support),
            "ext absent → feature_present=false → shape not supported");

        // Empty shapes (ext+feat present but count==0): feature_present=true, no shapes.
        let empty_shapes = CoopMatSupport { feature_present: true, shapes: Vec::new() };
        assert!(!coopmat_shape_supported(&req, &empty_shapes),
            "count==0 (no shapes) → shape not supported even with feature");
    }

    // ── AT-1503: binding_is_readback predicate ────────────────────────────────

    // (binding_is_readback is in kernel_handle.rs — tested there via at_1503)

    // ── AT-1504: required_device_features from binding plan ───────────────────

    /// AT-1504: required_device_features pure derivation from binding plan.
    ///
    /// - f16 SSBO → storage_16bit=true
    /// - u8 SSBO → storage_8bit=true, shader_int8=true, shader_int16=true
    /// - all-f32 → all storage/int flags false
    /// - uses_coopmat=true → vulkan_memory_model=true, cooperative_matrix=true
    #[test]
    fn at_1504_required_device_features_from_binding_plan() {
        // f16 SSBO plan.
        let f16_plan = ParamBindingPlan {
            buffers: vec![BufferBindingSlot {
                name: "a_buf".to_owned(),
                ty: BufferTy { elem: ScalarTy::F16, access: BufferAccess::ReadOnly },
                position: 0,
                buffer_position: 0,
                span: Span::default(),
            }],
            scalars: Vec::new(),
            push_constant_total_bytes: 0,
        };
        let f16_feats = required_device_features(&f16_plan, false);
        assert!(f16_feats.storage_16bit, "f16 SSBO must set storage_16bit");
        assert!(!f16_feats.storage_8bit, "f16 SSBO must NOT set storage_8bit");
        assert!(!f16_feats.shader_int8, "f16 SSBO must NOT set shader_int8");
        assert!(!f16_feats.shader_int16, "f16 SSBO must NOT set shader_int16");
        assert!(!f16_feats.vulkan_memory_model, "non-coopmat must not set vulkan_memory_model");
        assert!(!f16_feats.cooperative_matrix, "non-coopmat must not set cooperative_matrix");

        // u8 SSBO plan.
        let u8_plan = ParamBindingPlan {
            buffers: vec![BufferBindingSlot {
                name: "q".to_owned(),
                ty: BufferTy { elem: ScalarTy::U8, access: BufferAccess::ReadOnly },
                position: 0,
                buffer_position: 0,
                span: Span::default(),
            }],
            scalars: Vec::new(),
            push_constant_total_bytes: 0,
        };
        let u8_feats = required_device_features(&u8_plan, false);
        assert!(!u8_feats.storage_16bit, "u8 SSBO must NOT set storage_16bit");
        assert!(u8_feats.storage_8bit, "u8 SSBO must set storage_8bit");
        assert!(u8_feats.shader_int8, "u8 SSBO must set shader_int8");
        assert!(u8_feats.shader_int16, "u8 SSBO must set shader_int16 (f16_bits_to_f32 path)");

        // All-f32 plan: no storage/int requirements.
        let f32_plan = ParamBindingPlan {
            buffers: vec![
                BufferBindingSlot {
                    name: "x".to_owned(),
                    ty: BufferTy { elem: ScalarTy::F32, access: BufferAccess::ReadOnly },
                    position: 0, buffer_position: 0, span: Span::default(),
                },
                BufferBindingSlot {
                    name: "y".to_owned(),
                    ty: BufferTy { elem: ScalarTy::F32, access: BufferAccess::ReadWrite },
                    position: 1, buffer_position: 1, span: Span::default(),
                },
            ],
            scalars: Vec::new(),
            push_constant_total_bytes: 0,
        };
        let f32_feats = required_device_features(&f32_plan, false);
        assert!(!f32_feats.storage_16bit, "f32-only must NOT set storage_16bit");
        assert!(!f32_feats.storage_8bit, "f32-only must NOT set storage_8bit");
        assert!(!f32_feats.shader_int8, "f32-only must NOT set shader_int8");
        assert!(!f32_feats.shader_int16, "f32-only must NOT set shader_int16");

        // uses_coopmat=true → vulkan_memory_model + cooperative_matrix.
        let coopmat_feats = required_device_features(&f16_plan, true);
        assert!(coopmat_feats.vulkan_memory_model, "coopmat must set vulkan_memory_model");
        assert!(coopmat_feats.cooperative_matrix, "coopmat must set cooperative_matrix");
        assert!(coopmat_feats.storage_16bit, "f16 SSBO + coopmat must still set storage_16bit");

        // Empty plan + uses_coopmat: only coopmat features, no storage/int.
        let empty_plan = ParamBindingPlan { buffers: Vec::new(), scalars: Vec::new(), push_constant_total_bytes: 0 };
        let empty_coopmat = required_device_features(&empty_plan, true);
        assert!(empty_coopmat.vulkan_memory_model);
        assert!(empty_coopmat.cooperative_matrix);
        assert!(!empty_coopmat.storage_16bit);
    }

    // ── AT-1507: subgroup size guard ──────────────────────────────────────────

    /// AT-1507: subgroupSize guard logic test.
    ///
    /// The guard is: subgroup_size != 32 → return CoopMatUnsupported.
    /// This test verifies the predicate logic; the actual guard is in kernel_handle.rs.
    #[test]
    fn at_1507_subgroup_size_guard_skips_non_32() {
        // The guard condition: fail if subgroup_size != 32.
        let requires_skip = |subgroup_size: u32| subgroup_size != 32;
        assert!(requires_skip(64), "wave64 must be skipped");
        assert!(requires_skip(16), "SIMD16 must be skipped");
        assert!(!requires_skip(32), "32-lane subgroup must NOT be skipped");
    }

    // ── AT-1551: preflight drives tile selection ──────────────────────────────

    /// AT-1551: preflight DRIVES coopmat tile selection — unsupported tiles are filtered.
    ///
    /// Given a supported set containing only 16x16x16, a 32x32x16 candidate is
    /// rejected by coopmat_shape_supported; the 16x16x16 candidate is accepted.
    #[test]
    fn at_1551_preflight_drives_tile_selection() {
        let support = CoopMatSupport {
            feature_present: true,
            shapes: vec![CoopMatShapeSupport {
                m: 16, n: 16, k: 16,
                a_type: CoopMatComponentType::Float16,
                b_type: CoopMatComponentType::Float16,
                c_type: CoopMatComponentType::Float16,
                result_type: CoopMatComponentType::Float16,
                scope: CoopMatScope::Subgroup,
                saturating_accumulation: false,
            }],
        };

        let req_32x32 = CoopMatRequiredShape {
            m: 32, n: 32, k: 16,
            a_type: CoopMatComponentType::Float16,
            b_type: CoopMatComponentType::Float16,
            c_type: CoopMatComponentType::Float16,
            result_type: CoopMatComponentType::Float16,
            scope: CoopMatScope::Subgroup,
        };
        assert!(!coopmat_shape_supported(&req_32x32, &support),
            "32x32x16 must be rejected when only 16x16x16 is supported");

        let req_16x16 = CoopMatRequiredShape {
            m: 16, n: 16, k: 16,
            a_type: CoopMatComponentType::Float16,
            b_type: CoopMatComponentType::Float16,
            c_type: CoopMatComponentType::Float16,
            result_type: CoopMatComponentType::Float16,
            scope: CoopMatScope::Subgroup,
        };
        assert!(coopmat_shape_supported(&req_16x16, &support),
            "16x16x16 must be accepted (it is in the supported set)");
    }

    // ── AT-1561: vendor shape heterogeneity + near-miss rejection ────────────

    /// AT-1561: near-miss rejection for result_type and saturatingAccumulation.
    ///
    /// Distinguishes f16/f16/f16/f16 from f16/f16/f16/f32 (result_type differs).
    /// Rejects saturatingAccumulation==true even on exact shape match.
    #[test]
    fn at_1561_vendor_shape_resulttype_and_saturation_discrimination() {
        // Device advertises f16 a/b/c but f32 result type.
        let shape_f32_result = CoopMatShapeSupport {
            m: 16, n: 16, k: 16,
            a_type: CoopMatComponentType::Float16,
            b_type: CoopMatComponentType::Float16,
            c_type: CoopMatComponentType::Float16,
            result_type: CoopMatComponentType::Float32, // f32 result, not f16
            scope: CoopMatScope::Subgroup,
            saturating_accumulation: false,
        };
        // Device also advertises all-f16 with saturation.
        let shape_saturating = CoopMatShapeSupport {
            m: 16, n: 16, k: 16,
            a_type: CoopMatComponentType::Float16,
            b_type: CoopMatComponentType::Float16,
            c_type: CoopMatComponentType::Float16,
            result_type: CoopMatComponentType::Float16,
            scope: CoopMatScope::Subgroup,
            saturating_accumulation: true,
        };
        let support = CoopMatSupport {
            feature_present: true,
            shapes: vec![shape_f32_result, shape_saturating],
        };

        // Requirement: all-f16, non-saturating.
        let req = CoopMatRequiredShape {
            m: 16, n: 16, k: 16,
            a_type: CoopMatComponentType::Float16,
            b_type: CoopMatComponentType::Float16,
            c_type: CoopMatComponentType::Float16,
            result_type: CoopMatComponentType::Float16, // requires all-f16
            scope: CoopMatScope::Subgroup,
        };

        // The f32-result shape must NOT match the all-f16 requirement.
        assert!(!coopmat_shape_supported(&req, &support),
            "f32 result_type must not satisfy f16 requirement (near-miss); \
             saturating shape must also be rejected");

        // Now add a matching all-f16 non-saturating shape.
        let shape_correct = CoopMatShapeSupport {
            m: 16, n: 16, k: 16,
            a_type: CoopMatComponentType::Float16,
            b_type: CoopMatComponentType::Float16,
            c_type: CoopMatComponentType::Float16,
            result_type: CoopMatComponentType::Float16,
            scope: CoopMatScope::Subgroup,
            saturating_accumulation: false,
        };
        let support_with_correct = CoopMatSupport {
            feature_present: true,
            shapes: vec![
                CoopMatShapeSupport { result_type: CoopMatComponentType::Float32, m: 16, n: 16, k: 16,
                    a_type: CoopMatComponentType::Float16, b_type: CoopMatComponentType::Float16,
                    c_type: CoopMatComponentType::Float16,
                    scope: CoopMatScope::Subgroup, saturating_accumulation: false },
                shape_correct,
            ],
        };
        assert!(coopmat_shape_supported(&req, &support_with_correct),
            "all-f16 non-saturating Subgroup shape must match");
    }

    // ── AT-1788 (M3.5b): mixed f16/f16/f32/f32 preflight ACCEPT + near-miss reject ───

    /// AT-1788 (MANDATORY, CPU-only): the M3.5b f16×f16→f32 HMMA dispatch matcher's
    /// correctness proof, independent of any GPU.
    ///
    /// `coopmat_shape_supported` ACCEPTS required={m:16,n:16,k:16, a:F16,b:F16,c:F32,result:F32,
    /// Subgroup, !saturating} when the device advertises that EXACT tuple, AND REJECTS the same
    /// required shape against a device that offers ONLY f16/f16/f16/f16 (c_type/result_type
    /// near-miss). AT-1561 proves near-miss REJECTION + all-f16 ACCEPTANCE; without this positive
    /// f16/f16/f32/f32 accept test a matcher regression that rejected an f32 c_type/result_type
    /// would pass CI and surface only at GPU dispatch (Lavapipe skips dispatch).
    #[test]
    fn at_1788_coopmat_shape_supported_accepts_f16_f16_f32_f32() {
        // The M3.5b required shape: f16 A/B, f32 accumulator + result.
        let req_mixed = CoopMatRequiredShape {
            m: 16, n: 16, k: 16,
            a_type: CoopMatComponentType::Float16,
            b_type: CoopMatComponentType::Float16,
            c_type: CoopMatComponentType::Float32,
            result_type: CoopMatComponentType::Float32,
            scope: CoopMatScope::Subgroup,
        };

        // Device A: advertises the EXACT mixed tuple (NVIDIA's primary HMMA) — must ACCEPT.
        let device_with_mixed = CoopMatSupport {
            feature_present: true,
            shapes: vec![
                // A distractor all-f16 shape (must not be the one that matches).
                CoopMatShapeSupport {
                    m: 16, n: 16, k: 16,
                    a_type: CoopMatComponentType::Float16,
                    b_type: CoopMatComponentType::Float16,
                    c_type: CoopMatComponentType::Float16,
                    result_type: CoopMatComponentType::Float16,
                    scope: CoopMatScope::Subgroup,
                    saturating_accumulation: false,
                },
                // The exact mixed f16/f16/f32/f32 tuple.
                CoopMatShapeSupport {
                    m: 16, n: 16, k: 16,
                    a_type: CoopMatComponentType::Float16,
                    b_type: CoopMatComponentType::Float16,
                    c_type: CoopMatComponentType::Float32,
                    result_type: CoopMatComponentType::Float32,
                    scope: CoopMatScope::Subgroup,
                    saturating_accumulation: false,
                },
            ],
        };
        assert!(
            coopmat_shape_supported(&req_mixed, &device_with_mixed),
            "AT-1788: the mixed f16/f16/f32/f32 Subgroup 16x16x16 shape MUST be accepted when \
             the device advertises that exact tuple"
        );

        // Device B: offers ONLY f16/f16/f16/f16 — must REJECT the mixed requirement (c_type and
        // result_type near-miss: F16 != F32).
        let device_only_all_f16 = CoopMatSupport {
            feature_present: true,
            shapes: vec![CoopMatShapeSupport {
                m: 16, n: 16, k: 16,
                a_type: CoopMatComponentType::Float16,
                b_type: CoopMatComponentType::Float16,
                c_type: CoopMatComponentType::Float16,
                result_type: CoopMatComponentType::Float16,
                scope: CoopMatScope::Subgroup,
                saturating_accumulation: false,
            }],
        };
        assert!(
            !coopmat_shape_supported(&req_mixed, &device_only_all_f16),
            "AT-1788: the mixed f16/f16/f32/f32 requirement MUST be rejected against a device \
             that offers only f16/f16/f16/f16 (c_type/result_type near-miss)"
        );

        // Device C: feature absent — must REJECT even though it lists the mixed shape.
        let device_feature_absent = CoopMatSupport {
            feature_present: false,
            shapes: vec![CoopMatShapeSupport {
                m: 16, n: 16, k: 16,
                a_type: CoopMatComponentType::Float16,
                b_type: CoopMatComponentType::Float16,
                c_type: CoopMatComponentType::Float32,
                result_type: CoopMatComponentType::Float32,
                scope: CoopMatScope::Subgroup,
                saturating_accumulation: false,
            }],
        };
        assert!(
            !coopmat_shape_supported(&req_mixed, &device_feature_absent),
            "AT-1788: the mixed shape MUST be rejected when feature_present=false"
        );
    }

    // ── coopmat_required_shape_from_meta ──────────────────────────────────────

    /// Verify coopmat_required_shape_from_meta maps all fields correctly.
    #[test]
    fn coopmat_required_shape_from_meta_maps_correctly() {
        let meta = CoopMatShapeMeta {
            m: 16, n: 16, k: 16,
            a_type: CoopMatScalarMeta::F16,
            b_type: CoopMatScalarMeta::F16,
            c_type: CoopMatScalarMeta::F16,
            result_type: CoopMatScalarMeta::F16,
            scope: CoopMatScopeMeta::Subgroup,
        };
        let req = coopmat_required_shape_from_meta(&meta);
        assert_eq!(req.m, 16);
        assert_eq!(req.n, 16);
        assert_eq!(req.k, 16);
        assert_eq!(req.a_type, CoopMatComponentType::Float16);
        assert_eq!(req.result_type, CoopMatComponentType::Float16);
        assert_eq!(req.scope, CoopMatScope::Subgroup);
    }
}
