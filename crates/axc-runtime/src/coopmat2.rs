//! `VK_NV_cooperative_matrix2` device enablement and module preflight.
//!
//! `VK_NV_cooperative_matrix2` builds on `VK_KHR_cooperative_matrix`: workgroup-scope
//! matrices, flexible dimensions (multiples of a granularity instead of an enumerated
//! size), tensor-addressed loads / stores, loads through a per-element decode function,
//! per-element operations, reductions and use conversions.
//!
//! ash 0.38 (Vulkan headers 1.3.281) predates the extension (registered in 1.3.300), so
//! this module declares the three structures and the one command by hand, exactly as
//! `vulkan_core.h` (SDK 1.4.370) lays them out, and chains them through ash's `Extends*`
//! marker traits.
//!
//! What lives here:
//! 1. [`probe_coopmat2`]: is the extension advertised, which feature bits the device
//!    supports, and the three limits of `VkPhysicalDeviceCooperativeMatrix2PropertiesNV`.
//! 2. [`query_flexible_dimensions`]: the two-call enumeration of
//!    `vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV`.
//! 3. [`scan_spirv_coopmat2_usage`] + [`check_spirv_coopmat2_usage`]: the module preflight.
//!    Like `crate::coopmat`, every check is one Vulkan valid-usage statement, quoted where
//!    it is implemented.
//!
//! Fail-closed: a feature the device does not report is never enabled, and a module that
//! needs it is refused with a typed [`CoopMat2Rejection`] before it reaches the driver.

use ash::vk;
use std::ffi::c_void;

use crate::coopmat::{
    CoopMatComponentType, CoopMatScope, CoopMatSupport, CoopMatUseKind, SpirvCoopMatMulAdd,
    SpirvCoopMatType, SpirvCoopMatUsage,
};

/// Extension name, as in `VK_NV_COOPERATIVE_MATRIX_2_EXTENSION_NAME`.
pub const COOPMAT2_EXTENSION_NAME: &str = "VK_NV_cooperative_matrix2";

// ── Raw Vulkan declarations (absent from ash 0.38) ────────────────────────────

/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV`.
const STYPE_COOPMAT2_FEATURES: i32 = 1_000_593_000;
/// `VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_FLEXIBLE_DIMENSIONS_PROPERTIES_NV`.
const STYPE_COOPMAT_FLEXIBLE_DIMENSIONS_PROPERTIES: i32 = 1_000_593_001;
/// `VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_PROPERTIES_NV`.
const STYPE_COOPMAT2_PROPERTIES: i32 = 1_000_593_002;

/// `VkPhysicalDeviceCooperativeMatrix2FeaturesNV`, field for field.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct RawCoopMat2Features {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    cooperative_matrix_workgroup_scope: vk::Bool32,
    cooperative_matrix_flexible_dimensions: vk::Bool32,
    cooperative_matrix_reductions: vk::Bool32,
    cooperative_matrix_conversions: vk::Bool32,
    cooperative_matrix_per_element_operations: vk::Bool32,
    cooperative_matrix_tensor_addressing: vk::Bool32,
    cooperative_matrix_block_loads: vk::Bool32,
}

impl RawCoopMat2Features {
    /// A zeroed structure with its `sType` set: every feature `VK_FALSE`.
    pub(crate) fn empty() -> Self {
        Self {
            s_type: vk::StructureType::from_raw(STYPE_COOPMAT2_FEATURES),
            p_next: std::ptr::null_mut(),
            cooperative_matrix_workgroup_scope: vk::FALSE,
            cooperative_matrix_flexible_dimensions: vk::FALSE,
            cooperative_matrix_reductions: vk::FALSE,
            cooperative_matrix_conversions: vk::FALSE,
            cooperative_matrix_per_element_operations: vk::FALSE,
            cooperative_matrix_tensor_addressing: vk::FALSE,
            cooperative_matrix_block_loads: vk::FALSE,
        }
    }

    /// The structure that requests exactly the features in `f`.
    pub(crate) fn requesting(f: &CoopMat2Features) -> Self {
        let b = |v: bool| if v { vk::TRUE } else { vk::FALSE };
        Self {
            cooperative_matrix_workgroup_scope: b(f.workgroup_scope),
            cooperative_matrix_flexible_dimensions: b(f.flexible_dimensions),
            cooperative_matrix_reductions: b(f.reductions),
            cooperative_matrix_conversions: b(f.conversions),
            cooperative_matrix_per_element_operations: b(f.per_element_operations),
            cooperative_matrix_tensor_addressing: b(f.tensor_addressing),
            cooperative_matrix_block_loads: b(f.block_loads),
            ..Self::empty()
        }
    }

    fn to_features(self) -> CoopMat2Features {
        CoopMat2Features {
            workgroup_scope: self.cooperative_matrix_workgroup_scope == vk::TRUE,
            flexible_dimensions: self.cooperative_matrix_flexible_dimensions == vk::TRUE,
            reductions: self.cooperative_matrix_reductions == vk::TRUE,
            conversions: self.cooperative_matrix_conversions == vk::TRUE,
            per_element_operations: self.cooperative_matrix_per_element_operations == vk::TRUE,
            tensor_addressing: self.cooperative_matrix_tensor_addressing == vk::TRUE,
            block_loads: self.cooperative_matrix_block_loads == vk::TRUE,
        }
    }
}

// SAFETY: `RawCoopMat2Features` is `#[repr(C)]` and starts with `sType` / `pNext`, the
// layout ash's pNext-chain walker (`ptr_chain_iter`) reads through `VkBaseOutStructure`.
// The Vulkan registry lists VkPhysicalDeviceCooperativeMatrix2FeaturesNV with
// `structextends="VkPhysicalDeviceFeatures2,VkDeviceCreateInfo"`, which is what these two
// marker traits assert.
unsafe impl vk::ExtendsPhysicalDeviceFeatures2 for RawCoopMat2Features {}
// SAFETY: see the impl above.
unsafe impl vk::ExtendsDeviceCreateInfo for RawCoopMat2Features {}

/// `VkPhysicalDeviceCooperativeMatrix2PropertiesNV`, field for field.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct RawCoopMat2Properties {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    cooperative_matrix_workgroup_scope_max_workgroup_size: u32,
    cooperative_matrix_flexible_dimensions_max_dimension: u32,
    cooperative_matrix_workgroup_scope_reserved_shared_memory: u32,
}

// SAFETY: `#[repr(C)]`, starts with `sType` / `pNext`; the registry lists
// VkPhysicalDeviceCooperativeMatrix2PropertiesNV with
// `structextends="VkPhysicalDeviceProperties2"`.
unsafe impl vk::ExtendsPhysicalDeviceProperties2 for RawCoopMat2Properties {}

/// `VkCooperativeMatrixFlexibleDimensionsPropertiesNV`, field for field.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct RawFlexibleDimensionsProperties {
    s_type: vk::StructureType,
    p_next: *mut c_void,
    m_granularity: u32,
    n_granularity: u32,
    k_granularity: u32,
    a_type: i32,
    b_type: i32,
    c_type: i32,
    result_type: i32,
    saturating_accumulation: vk::Bool32,
    scope: i32,
    workgroup_invocations: u32,
}

/// `PFN_vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV`.
type PfnGetFlexibleDimensions = unsafe extern "system" fn(
    physical_device: vk::PhysicalDevice,
    p_property_count: *mut u32,
    p_properties: *mut RawFlexibleDimensionsProperties,
) -> vk::Result;

// ── Public model ──────────────────────────────────────────────────────────────

/// The seven feature bits of `VkPhysicalDeviceCooperativeMatrix2FeaturesNV`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoopMat2Features {
    /// `cooperativeMatrixWorkgroupScope`: matrices with `Scope` = `Workgroup`.
    pub workgroup_scope: bool,
    /// `cooperativeMatrixFlexibleDimensions`: dimensions that are multiples of a
    /// granularity (`VkCooperativeMatrixFlexibleDimensionsPropertiesNV`).
    pub flexible_dimensions: bool,
    /// `cooperativeMatrixReductions`: `OpCooperativeMatrixReduceNV`.
    pub reductions: bool,
    /// `cooperativeMatrixConversions`: `OpCooperativeMatrixConvertNV` / `TransposeNV`.
    pub conversions: bool,
    /// `cooperativeMatrixPerElementOperations`: `OpCooperativeMatrixPerElementOpNV`.
    pub per_element_operations: bool,
    /// `cooperativeMatrixTensorAddressing`: tensor layouts / views and
    /// `OpCooperativeMatrixLoadTensorNV` / `StoreTensorNV`.
    pub tensor_addressing: bool,
    /// `cooperativeMatrixBlockLoads`: the `DecodeFunc` operand of the tensor load.
    pub block_loads: bool,
}

impl CoopMat2Features {
    /// Bitwise AND: the features present in both sets.
    pub fn intersect(&self, other: &CoopMat2Features) -> CoopMat2Features {
        CoopMat2Features {
            workgroup_scope: self.workgroup_scope && other.workgroup_scope,
            flexible_dimensions: self.flexible_dimensions && other.flexible_dimensions,
            reductions: self.reductions && other.reductions,
            conversions: self.conversions && other.conversions,
            per_element_operations: self.per_element_operations && other.per_element_operations,
            tensor_addressing: self.tensor_addressing && other.tensor_addressing,
            block_loads: self.block_loads && other.block_loads,
        }
    }

    /// True if any feature bit is set.
    pub fn any(&self) -> bool {
        self.workgroup_scope || self.flexible_dimensions || self.reductions || self.conversions
            || self.per_element_operations || self.tensor_addressing || self.block_loads
    }
}

/// The three limits of `VkPhysicalDeviceCooperativeMatrix2PropertiesNV`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CoopMat2Limits {
    /// `cooperativeMatrixWorkgroupScopeMaxWorkgroupSize`: "the maximum number of
    /// invocations in a workgroup when the module uses `OpTypeCooperativeMatrixKHR` with
    /// `Scope` equal to `Workgroup`".
    pub workgroup_scope_max_workgroup_size: u32,
    /// `cooperativeMatrixFlexibleDimensionsMaxDimension`: "the maximum supported dimension
    /// for cooperative matrix types when the `cooperativeMatrixFlexibleDimensions` feature
    /// is enabled".
    pub flexible_dimensions_max_dimension: u32,
    /// `cooperativeMatrixWorkgroupScopeReservedSharedMemory`: "the number of bytes of
    /// shared memory reserved for the implementation when the module uses
    /// `OpTypeCooperativeMatrixKHR` with `Scope` equal to `Workgroup`".
    pub workgroup_scope_reserved_shared_memory: u32,
}

/// One `VkCooperativeMatrixFlexibleDimensionsPropertiesNV` entry.
///
/// Sizes are GRANULARITIES: a matrix dimension must be a multiple of the granularity of
/// the role it plays (M and K for `MatrixA`, K and N for `MatrixB`, M and N for
/// `MatrixAccumulator`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoopMatFlexibleDimensions {
    pub m_granularity: u32,
    pub n_granularity: u32,
    pub k_granularity: u32,
    pub a_type: CoopMatComponentType,
    pub b_type: CoopMatComponentType,
    pub c_type: CoopMatComponentType,
    pub result_type: CoopMatComponentType,
    pub saturating_accumulation: bool,
    pub scope: CoopMatScope,
    /// "the number of invocations in the local workgroup when this combination of values
    /// is supported". Only meaningful for `Workgroup` scope.
    pub workgroup_invocations: u32,
}

/// Everything the context knows about the device's `VK_NV_cooperative_matrix2` support.
#[derive(Debug, Clone, Default)]
pub struct CoopMat2Support {
    /// The device advertises `VK_NV_cooperative_matrix2`.
    pub extension_present: bool,
    /// The extension was enabled at device creation (with the `enabled` features).
    pub extension_enabled: bool,
    /// Feature bits the device reports as supported.
    pub available: CoopMat2Features,
    /// Feature bits enabled at device creation: a subset of `available`.
    pub enabled: CoopMat2Features,
    /// Limits (all zero when the extension is absent).
    pub limits: CoopMat2Limits,
    /// Flexible-dimension entries (empty unless `enabled.flexible_dimensions`).
    pub flexible: Vec<CoopMatFlexibleDimensions>,
    /// `bufferDeviceAddress` was enabled at device creation. A module with a decode
    /// function declares `PhysicalStorageBufferAddresses` (the function's first parameter
    /// is a `PhysicalStorageBuffer` pointer), which requires this feature.
    pub buffer_device_address_enabled: bool,
    /// The Vulkan API version the device is used at: `min(instance, device)`.
    /// `SPV_NV_cooperative_matrix2` requires SPIR-V 1.6, which requires Vulkan 1.3.
    pub api_version: u32,
}

/// What `probe_coopmat2` learned before the device is created.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct CoopMat2Probe {
    pub extension_present: bool,
    pub available: CoopMat2Features,
    pub limits: CoopMat2Limits,
}

fn device_advertises_extension(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    name: &str,
) -> bool {
    // SAFETY: instance and physical_device are valid Vulkan handles.
    let Ok(props) = (unsafe { instance.enumerate_device_extension_properties(physical_device) }) else {
        return false;
    };
    props.iter().any(|p| {
        // SAFETY: extensionName is a NUL-terminated char array (Vulkan spec).
        let ext = unsafe { std::ffi::CStr::from_ptr(p.extension_name.as_ptr()) };
        ext.to_bytes() == name.as_bytes()
    })
}

/// Probe the extension, its supported features and its limits. No device is needed.
///
/// Returns the all-false default when the device does not advertise the extension: the
/// feature / property structures are then not chained at all (a structure of an extension
/// the device does not support must not be passed to `vkGetPhysicalDeviceFeatures2`).
pub(crate) fn probe_coopmat2(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> CoopMat2Probe {
    if !device_advertises_extension(instance, physical_device, COOPMAT2_EXTENSION_NAME) {
        return CoopMat2Probe::default();
    }
    let mut raw_features = RawCoopMat2Features::empty();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut raw_features);
    // SAFETY: physical_device is valid; the chain holds one structure of an extension the
    // device advertises, `#[repr(C)]` with the registry's layout.
    unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };

    let mut raw_props = RawCoopMat2Properties {
        s_type: vk::StructureType::from_raw(STYPE_COOPMAT2_PROPERTIES),
        p_next: std::ptr::null_mut(),
        cooperative_matrix_workgroup_scope_max_workgroup_size: 0,
        cooperative_matrix_flexible_dimensions_max_dimension: 0,
        cooperative_matrix_workgroup_scope_reserved_shared_memory: 0,
    };
    let mut props2 = vk::PhysicalDeviceProperties2::default().push_next(&mut raw_props);
    // SAFETY: as above, for vkGetPhysicalDeviceProperties2.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };

    CoopMat2Probe {
        extension_present: true,
        available: raw_features.to_features(),
        limits: CoopMat2Limits {
            workgroup_scope_max_workgroup_size:
                raw_props.cooperative_matrix_workgroup_scope_max_workgroup_size,
            flexible_dimensions_max_dimension:
                raw_props.cooperative_matrix_flexible_dimensions_max_dimension,
            workgroup_scope_reserved_shared_memory:
                raw_props.cooperative_matrix_workgroup_scope_reserved_shared_memory,
        },
    }
}

fn component_type_from_raw(v: i32) -> CoopMatComponentType {
    use vk::ComponentTypeKHR as C;
    match C::from_raw(v) {
        C::FLOAT16 => CoopMatComponentType::Float16,
        C::FLOAT32 => CoopMatComponentType::Float32,
        C::SINT8 => CoopMatComponentType::Sint8,
        C::UINT8 => CoopMatComponentType::Uint8,
        C::SINT32 => CoopMatComponentType::Sint32,
        C::UINT32 => CoopMatComponentType::Uint32,
        _ => CoopMatComponentType::Other(v),
    }
}

fn scope_from_raw(v: i32) -> CoopMatScope {
    match v {
        2 => CoopMatScope::Workgroup,
        3 => CoopMatScope::Subgroup,
        other => CoopMatScope::Other(other),
    }
}

/// Enumerate `VkCooperativeMatrixFlexibleDimensionsPropertiesNV` (two-call idiom).
///
/// Call only when the device advertises `VK_NV_cooperative_matrix2`. Returns an empty
/// list on any failure (fail-closed: no entry means no flexible type is accepted).
pub(crate) fn query_flexible_dimensions(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Vec<CoopMatFlexibleDimensions> {
    let name = c"vkGetPhysicalDeviceCooperativeMatrixFlexibleDimensionsPropertiesNV";
    // SAFETY: `instance` is a live VkInstance created from `entry`; `name` is a
    // NUL-terminated command name.
    let raw_fn = unsafe { entry.get_instance_proc_addr(instance.handle(), name.as_ptr()) };
    let Some(raw_fn) = raw_fn else {
        return Vec::new();
    };
    // SAFETY: vkGetInstanceProcAddr returned a non-null pointer for this exact command
    // name, so it points at a function with that command's signature, which
    // `PfnGetFlexibleDimensions` spells out (VkPhysicalDevice, uint32_t*, struct*) -> VkResult.
    let get: PfnGetFlexibleDimensions = unsafe { std::mem::transmute(raw_fn) };

    let mut count: u32 = 0;
    // SAFETY: a null pProperties asks for the count only; `count` is a valid out pointer.
    let r = unsafe { get(physical_device, &mut count, std::ptr::null_mut()) };
    if r != vk::Result::SUCCESS || count == 0 {
        return Vec::new();
    }
    let blank = RawFlexibleDimensionsProperties {
        s_type: vk::StructureType::from_raw(STYPE_COOPMAT_FLEXIBLE_DIMENSIONS_PROPERTIES),
        p_next: std::ptr::null_mut(),
        m_granularity: 0,
        n_granularity: 0,
        k_granularity: 0,
        a_type: 0,
        b_type: 0,
        c_type: 0,
        result_type: 0,
        saturating_accumulation: vk::FALSE,
        scope: 0,
        workgroup_invocations: 0,
    };
    let mut raw: Vec<RawFlexibleDimensionsProperties> = vec![blank; count as usize];
    // SAFETY: `raw` holds `count` initialised structures with sType set and pNext null;
    // the driver writes at most `count` of them and updates `count`.
    let r = unsafe { get(physical_device, &mut count, raw.as_mut_ptr()) };
    if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
        return Vec::new();
    }
    raw.truncate(count as usize);
    raw.iter()
        .map(|p| CoopMatFlexibleDimensions {
            m_granularity: p.m_granularity,
            n_granularity: p.n_granularity,
            k_granularity: p.k_granularity,
            a_type: component_type_from_raw(p.a_type),
            b_type: component_type_from_raw(p.b_type),
            c_type: component_type_from_raw(p.c_type),
            result_type: component_type_from_raw(p.result_type),
            saturating_accumulation: p.saturating_accumulation == vk::TRUE,
            scope: scope_from_raw(p.scope),
            workgroup_invocations: p.workgroup_invocations,
        })
        .collect()
}

// ── Module scan ───────────────────────────────────────────────────────────────

const SPV_HEADER_WORDS: usize = 5;
const SPV_OP_EXECUTION_MODE: u32 = 16;
const SPV_OP_CAPABILITY: u32 = 17;
const SPV_EXECUTION_MODE_LOCAL_SIZE: u32 = 17;

/// `OpCapability` values of `SPV_NV_cooperative_matrix2` / `SPV_NV_tensor_addressing`.
pub const SPV_CAPABILITY_COOPMAT_REDUCTIONS_NV: u32 = 5430;
pub const SPV_CAPABILITY_COOPMAT_CONVERSIONS_NV: u32 = 5431;
pub const SPV_CAPABILITY_COOPMAT_PER_ELEMENT_OPERATIONS_NV: u32 = 5432;
pub const SPV_CAPABILITY_COOPMAT_TENSOR_ADDRESSING_NV: u32 = 5433;
pub const SPV_CAPABILITY_COOPMAT_BLOCK_LOADS_NV: u32 = 5434;
pub const SPV_CAPABILITY_TENSOR_ADDRESSING_NV: u32 = 5439;
/// `OpCapability PhysicalStorageBufferAddresses`.
pub const SPV_CAPABILITY_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5347;

/// SPIR-V version word of 1.6 (`0x00010600`).
pub const SPV_VERSION_1_6: u32 = 0x0001_0600;

/// What a SPIR-V module needs beyond `crate::coopmat::SpirvCoopMatUsage`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SpirvCoopMat2Usage {
    /// The version word of the module header (`0x00010300` for 1.3, `0x00010600` for 1.6).
    pub spirv_version: u32,
    /// Product of the `LocalSize` execution mode: invocations per workgroup. `None` when
    /// the module has no literal `LocalSize` (e.g. `LocalSizeId`); a workgroup-scope
    /// matrix then matches nothing (fail-closed).
    pub workgroup_invocations: Option<u32>,
    /// Feature bits implied by the module's `OpCapability` set.
    pub required: CoopMat2Features,
    /// The module declares `PhysicalStorageBufferAddresses`.
    pub physical_storage_buffer: bool,
}

/// Scan the header, capability section and execution modes of a module.
///
/// Malformed input stops the scan and returns what was found so far; never panics.
pub fn scan_spirv_coopmat2_usage(words: &[u32]) -> SpirvCoopMat2Usage {
    let mut usage = SpirvCoopMat2Usage::default();
    if words.len() < SPV_HEADER_WORDS {
        return usage;
    }
    usage.spirv_version = words[1];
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
            SPV_OP_CAPABILITY if inst.len() >= 2 => match inst[1] {
                SPV_CAPABILITY_COOPMAT_REDUCTIONS_NV => usage.required.reductions = true,
                SPV_CAPABILITY_COOPMAT_CONVERSIONS_NV => usage.required.conversions = true,
                SPV_CAPABILITY_COOPMAT_PER_ELEMENT_OPERATIONS_NV => {
                    usage.required.per_element_operations = true
                }
                SPV_CAPABILITY_COOPMAT_TENSOR_ADDRESSING_NV | SPV_CAPABILITY_TENSOR_ADDRESSING_NV => {
                    usage.required.tensor_addressing = true
                }
                SPV_CAPABILITY_COOPMAT_BLOCK_LOADS_NV => usage.required.block_loads = true,
                SPV_CAPABILITY_PHYSICAL_STORAGE_BUFFER_ADDRESSES => usage.physical_storage_buffer = true,
                _ => {}
            },
            SPV_OP_EXECUTION_MODE if inst.len() >= 6 && inst[2] == SPV_EXECUTION_MODE_LOCAL_SIZE => {
                usage.workgroup_invocations =
                    inst[3].checked_mul(inst[4]).and_then(|xy| xy.checked_mul(inst[5]));
            }
            // OpFunction (54): header, capabilities and execution modes all precede it.
            54 => break,
            _ => {}
        }
        cursor += word_count;
    }
    usage
}

// ── Preflight ─────────────────────────────────────────────────────────────────

/// Why a module is refused under the `VK_NV_cooperative_matrix2` rules.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoopMat2Rejection {
    /// The module declares a capability whose feature bit is not enabled
    /// (VUID-VkShaderModuleCreateInfo-pCode-08740). Carries the Vulkan feature name.
    FeatureNotEnabled(&'static str),
    /// The module is SPIR-V 1.6 or later (`SPV_NV_cooperative_matrix2` requires 1.6) and
    /// the device is used below Vulkan 1.3, whose SPIR-V environment stops at 1.5.
    SpirvVersionUnsupported { spirv_version: u32, api_version: u32 },
    /// VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensions-10165: the type matches
    /// neither an enumerated `VkCooperativeMatrixPropertiesKHR` nor a
    /// `VkCooperativeMatrixFlexibleDimensionsPropertiesNV` entry.
    TypeNotSupported { ty: SpirvCoopMatType, workgroup_invocations: Option<u32> },
    /// VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensions-10166: the multiply matches
    /// no single KHR or flexible-dimensions entry.
    MulAddNotSupported { mul_add: Box<SpirvCoopMatMulAdd>, workgroup_invocations: Option<u32> },
    /// VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensionsMaxDimension-10167.
    DimensionExceedsMax { ty: SpirvCoopMatType, max: u32 },
    /// `cooperativeMatrixWorkgroupScopeMaxWorkgroupSize`: the module uses a workgroup-scope
    /// matrix with more invocations per workgroup than the limit.
    WorkgroupTooLarge { invocations: u32, max: u32 },
    /// VUID-RuntimeSpirv-maxComputeSharedMemorySize-10168.
    SharedMemoryExceedsReserved { required: u32, device_max: u32, reserved: u32 },
}

impl std::fmt::Display for CoopMat2Rejection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        fn ty_str(t: &SpirvCoopMatType) -> String {
            format!("{:?} {}x{} matrix with use {:?} ({:?} scope)", t.component, t.rows, t.cols, t.use_, t.scope)
        }
        fn opt(t: &Option<SpirvCoopMatType>) -> String {
            t.as_ref().map(ty_str).unwrap_or_else(|| "an unresolved type".to_owned())
        }
        fn wg(n: &Option<u32>) -> String {
            n.map(|v| v.to_string()).unwrap_or_else(|| "an unknown number of".to_owned())
        }
        match self {
            CoopMat2Rejection::FeatureNotEnabled(name) => write!(
                f,
                "it declares a capability that needs the {name} feature, which is not enabled \
                 (VUID-VkShaderModuleCreateInfo-pCode-08740)"
            ),
            CoopMat2Rejection::SpirvVersionUnsupported { spirv_version, api_version } => write!(
                f,
                "it is SPIR-V {}.{} and the device is used at Vulkan {}.{}, which accepts \
                 SPIR-V up to 1.5",
                (spirv_version >> 16) & 0xFF, (spirv_version >> 8) & 0xFF,
                vk::api_version_major(*api_version), vk::api_version_minor(*api_version)
            ),
            CoopMat2Rejection::TypeNotSupported { ty, workgroup_invocations } => write!(
                f,
                "it declares a {} in a workgroup of {} invocations, which matches neither a \
                 VkCooperativeMatrixPropertiesKHR nor a \
                 VkCooperativeMatrixFlexibleDimensionsPropertiesNV entry of the device \
                 (VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensions-10165)",
                ty_str(ty), wg(workgroup_invocations)
            ),
            CoopMat2Rejection::MulAddNotSupported { mul_add, workgroup_invocations } => write!(
                f,
                "an OpCooperativeMatrixMulAddKHR with A = {}, B = {}, C = {}, Result = {} and \
                 operands mask {:#x} in a workgroup of {} invocations matches no single \
                 VkCooperativeMatrixPropertiesKHR or \
                 VkCooperativeMatrixFlexibleDimensionsPropertiesNV entry of the device \
                 (VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensions-10166)",
                opt(&mul_add.a), opt(&mul_add.b), opt(&mul_add.c), opt(&mul_add.result),
                mul_add.operands, wg(workgroup_invocations)
            ),
            CoopMat2Rejection::DimensionExceedsMax { ty, max } => write!(
                f,
                "it declares a {}, and cooperativeMatrixFlexibleDimensionsMaxDimension is {max} \
                 (VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensionsMaxDimension-10167)",
                ty_str(ty)
            ),
            CoopMat2Rejection::WorkgroupTooLarge { invocations, max } => write!(
                f,
                "it uses a workgroup-scope cooperative matrix with {invocations} invocations per \
                 workgroup, and cooperativeMatrixWorkgroupScopeMaxWorkgroupSize is {max}"
            ),
            CoopMat2Rejection::SharedMemoryExceedsReserved { required, device_max, reserved } => write!(
                f,
                "it uses a workgroup-scope cooperative matrix and {required} bytes of shared \
                 memory; the device allows maxComputeSharedMemorySize ({device_max}) minus \
                 cooperativeMatrixWorkgroupScopeReservedSharedMemory ({reserved}) = {} bytes \
                 (VUID-RuntimeSpirv-maxComputeSharedMemorySize-10168)",
                device_max.saturating_sub(*reserved)
            ),
        }
    }
}

fn is_multiple(value: u32, granularity: u32) -> bool {
    granularity != 0 && value != 0 && value.is_multiple_of(granularity)
}

/// "VkCooperativeMatrixFlexibleDimensionsPropertiesNV Type Matching" (Vulkan specification,
/// chapter "Shaders", section "Cooperative Matrices"):
///
/// > An `OpTypeCooperativeMatrixKHR` type matches a
/// > `VkCooperativeMatrixFlexibleDimensionsPropertiesNV` structure if all of the following
/// > conditions are satisfied:
/// > - Its scope matches `scope`.
/// > - If `Use` is `MatrixA`, its number of rows is a multiple of `MGranularity`, its number
/// >   of columns is a multiple of `KGranularity`, and its component type matches `AType`.
/// > - If `Use` is `MatrixB`, its number of rows is a multiple of `KGranularity`, its number
/// >   of columns is a multiple of `NGranularity`, and its component type matches `BType`.
/// > - If `Use` is `MatrixAccumulator`, its number of rows is a multiple of `MGranularity`,
/// >   its number of columns is a multiple of `NGranularity`, and its component type matches
/// >   either `CType` or `ResultType`.
/// > - If its scope is `VK_SCOPE_WORKGROUP_KHR`, the number of invocations in the local
/// >   workgroup matches `workgroupInvocations`.
pub fn flexible_type_matches(
    ty: &SpirvCoopMatType,
    entry: &CoopMatFlexibleDimensions,
    workgroup_invocations: Option<u32>,
) -> bool {
    if ty.scope != entry.scope {
        return false;
    }
    let role_ok = match ty.use_ {
        CoopMatUseKind::A => {
            is_multiple(ty.rows, entry.m_granularity)
                && is_multiple(ty.cols, entry.k_granularity)
                && ty.component == entry.a_type
        }
        CoopMatUseKind::B => {
            is_multiple(ty.rows, entry.k_granularity)
                && is_multiple(ty.cols, entry.n_granularity)
                && ty.component == entry.b_type
        }
        CoopMatUseKind::Accumulator => {
            is_multiple(ty.rows, entry.m_granularity)
                && is_multiple(ty.cols, entry.n_granularity)
                && (ty.component == entry.c_type || ty.component == entry.result_type)
        }
        CoopMatUseKind::Other(_) => false,
    };
    if !role_ok {
        return false;
    }
    if ty.scope == CoopMatScope::Workgroup {
        return workgroup_invocations == Some(entry.workgroup_invocations);
    }
    true
}

/// "VkCooperativeMatrixFlexibleDimensionsPropertiesNV Multiply-Add Matching" (same
/// section): A is `MGranularity` x `KGranularity` multiples with use `MatrixAKHR` and
/// `AType`; B is K x N with `MatrixBKHR` and `BType`; C is M x N with
/// `MatrixAccumulatorKHR` and `CType`; Result is M x N with `MatrixAccumulatorKHR` and
/// `ResultType`; each `Matrix{A,B,C,Result}SignedComponents` operand "is used if and only
/// if" the matching type "is a signed integer type"; `SaturatingAccumulationKHR` is used
/// if and only if `saturatingAccumulation` is `VK_TRUE`; "the scope of all cooperative
/// matrix operands matches `scope`"; and "if the scope is `VK_SCOPE_WORKGROUP_KHR`, the
/// number of invocations in the local workgroup matches `workgroupInvocations`".
///
/// The section's rules say "multiple of" per operand and do not restate that the operand
/// shapes agree with each other; that is SPIR-V's own rule for the instruction.
pub fn flexible_mul_add_matches(
    mul_add: &SpirvCoopMatMulAdd,
    entry: &CoopMatFlexibleDimensions,
    workgroup_invocations: Option<u32>,
) -> bool {
    let (Some(a), Some(b), Some(c), Some(result)) = (mul_add.a, mul_add.b, mul_add.c, mul_add.result) else {
        return false;
    };
    let modelled = |t: CoopMatComponentType| !matches!(t, CoopMatComponentType::Other(_));
    if !(modelled(entry.a_type) && modelled(entry.b_type) && modelled(entry.c_type) && modelled(entry.result_type)) {
        return false;
    }
    let signed = |t: CoopMatComponentType| matches!(t, CoopMatComponentType::Sint8 | CoopMatComponentType::Sint32);
    let bit = |mask: u32| mul_add.operands & mask != 0;
    let shapes = a.use_ == CoopMatUseKind::A
        && is_multiple(a.rows, entry.m_granularity) && is_multiple(a.cols, entry.k_granularity)
        && a.component == entry.a_type
        && b.use_ == CoopMatUseKind::B
        && is_multiple(b.rows, entry.k_granularity) && is_multiple(b.cols, entry.n_granularity)
        && b.component == entry.b_type
        && c.use_ == CoopMatUseKind::Accumulator
        && is_multiple(c.rows, entry.m_granularity) && is_multiple(c.cols, entry.n_granularity)
        && c.component == entry.c_type
        && result.use_ == CoopMatUseKind::Accumulator
        && is_multiple(result.rows, entry.m_granularity) && is_multiple(result.cols, entry.n_granularity)
        && result.component == entry.result_type;
    let operands = bit(0x1) == signed(entry.a_type)
        && bit(0x2) == signed(entry.b_type)
        && bit(0x4) == signed(entry.c_type)
        && bit(0x8) == signed(entry.result_type)
        && bit(0x10) == entry.saturating_accumulation;
    let scopes = a.scope == entry.scope && b.scope == entry.scope
        && c.scope == entry.scope && result.scope == entry.scope;
    let invocations = entry.scope != CoopMatScope::Workgroup
        || workgroup_invocations == Some(entry.workgroup_invocations);
    shapes && operands && scopes && invocations
}

/// The requirements of a module that follow from its header and `OpCapability` section
/// alone, and therefore apply to EVERY module, whether or not it declares
/// `CooperativeMatrixKHR` and whether or not `cooperativeMatrixFlexibleDimensions` is
/// enabled:
///
/// 1. VUID-VkShaderModuleCreateInfo-pCode-08740 for each of
///    `CooperativeMatrixReductionsNV`, `CooperativeMatrixConversionsNV`,
///    `CooperativeMatrixPerElementOperationsNV`, `CooperativeMatrixTensorAddressingNV`,
///    `TensorAddressingNV`, `CooperativeMatrixBlockLoadsNV` (the feature bit of the same
///    name must be enabled) and `PhysicalStorageBufferAddresses` (`bufferDeviceAddress`);
/// 2. a SPIR-V 1.6 module needs the device to be used at Vulkan 1.3 or later.
///
/// A module that declares an NV capability without `CooperativeMatrixKHR` (which the code
/// generator no longer produces, but a hand-built or older module can) is refused here
/// instead of reaching pipeline creation.
pub fn check_spirv_module_requirements(
    cm2_usage: &SpirvCoopMat2Usage,
    support: &CoopMat2Support,
) -> Result<(), CoopMat2Rejection> {
    let req = &cm2_usage.required;
    let en = &support.enabled;
    let feature_checks: [(bool, bool, &'static str); 6] = [
        (req.reductions, en.reductions, "cooperativeMatrixReductions"),
        (req.conversions, en.conversions, "cooperativeMatrixConversions"),
        (req.per_element_operations, en.per_element_operations, "cooperativeMatrixPerElementOperations"),
        (req.tensor_addressing, en.tensor_addressing, "cooperativeMatrixTensorAddressing"),
        (req.block_loads, en.block_loads, "cooperativeMatrixBlockLoads"),
        (cm2_usage.physical_storage_buffer, support.buffer_device_address_enabled, "bufferDeviceAddress"),
    ];
    for (required, enabled, name) in feature_checks {
        if required && !enabled {
            return Err(CoopMat2Rejection::FeatureNotEnabled(name));
        }
    }
    if cm2_usage.spirv_version >= SPV_VERSION_1_6 && support.api_version < vk::API_VERSION_1_3 {
        return Err(CoopMat2Rejection::SpirvVersionUnsupported {
            spirv_version: cm2_usage.spirv_version,
            api_version: support.api_version,
        });
    }
    Ok(())
}

/// Check a module against the device under the `VK_NV_cooperative_matrix2` rules.
///
/// `khr_usage` / `khr_support` are the `VK_KHR_cooperative_matrix` scan and enumeration
/// (`crate::coopmat`); `shared_memory_bytes` is the kernel's Workgroup-storage total from
/// its metadata sidecar; `max_compute_shared_memory_size` is the device limit.
///
/// Call this only when `support.enabled.flexible_dimensions` is true; otherwise the
/// "feature is not enabled" forms (VUID-...-10163 / -10060) apply and
/// `crate::coopmat::check_spirv_coopmat_usage` implements them. The checks, in order:
///
/// 1. VUID-VkShaderModuleCreateInfo-pCode-08740 for each declared NV capability:
///    `CooperativeMatrixReductionsNV` -> `cooperativeMatrixReductions`,
///    `CooperativeMatrixConversionsNV` -> `cooperativeMatrixConversions`,
///    `CooperativeMatrixPerElementOperationsNV` -> `cooperativeMatrixPerElementOperations`,
///    `CooperativeMatrixTensorAddressingNV` and `TensorAddressingNV` ->
///    `cooperativeMatrixTensorAddressing`, `CooperativeMatrixBlockLoadsNV` ->
///    `cooperativeMatrixBlockLoads`, `PhysicalStorageBufferAddresses` -> `bufferDeviceAddress`.
/// 2. SPIR-V 1.6 needs Vulkan 1.3.
/// 3. > VUID-RuntimeSpirv-cooperativeMatrixWorkgroupScope-10164: If the
///    > `cooperativeMatrixWorkgroupScope` feature is not enabled, the scope of all
///    > `OpTypeCooperativeMatrixKHR` must not be `VK_SCOPE_WORKGROUP_KHR`
/// 4. > VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensionsMaxDimension-10167: If the
///    > `cooperativeMatrixFlexibleDimensions` feature is enabled, all
///    > `OpTypeCooperativeMatrixKHR` dimensions must be less than or equal to
///    > `cooperativeMatrixFlexibleDimensionsMaxDimension`
/// 5. > VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensions-10165: For
///    > `OpTypeCooperativeMatrixKHR`, if the `cooperativeMatrixFlexibleDimensions` feature
///    > is enabled, the type must match one of the following: a supported
///    > `VkCooperativeMatrixPropertiesKHR` structure [...]; a supported
///    > `VkCooperativeMatrixFlexibleDimensionsPropertiesNV` structure [...]
/// 6. > VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensions-10166: For
///    > `OpCooperativeMatrixMulAddKHR`, if the `cooperativeMatrixFlexibleDimensions`
///    > feature is enabled, the operands must match one of the following: [the same two]
/// 7. If the module uses a workgroup-scope matrix: invocations per workgroup at most
///    `cooperativeMatrixWorkgroupScopeMaxWorkgroupSize` (the limit's definition), and
///    > VUID-RuntimeSpirv-maxComputeSharedMemorySize-10168: If the module uses
///    > `OpTypeCooperativeMatrixKHR` with `Scope` equal to `Workgroup`, the sum of size in
///    > bytes for variables and padding in the `Workgroup` Storage Class in the `GLCompute`
///    > Execution Model must be less than or equal to `maxComputeSharedMemorySize` minus
///    > `cooperativeMatrixWorkgroupScopeReservedSharedMemory`
pub fn check_spirv_coopmat2_usage(
    khr_usage: &SpirvCoopMatUsage,
    cm2_usage: &SpirvCoopMat2Usage,
    khr_support: &CoopMatSupport,
    support: &CoopMat2Support,
    shared_memory_bytes: u32,
    max_compute_shared_memory_size: u32,
) -> Result<(), CoopMat2Rejection> {
    // 1. Capabilities -> features, and 2. SPIR-V version.
    check_spirv_module_requirements(cm2_usage, support)?;
    let en = &support.enabled;
    let invocations = cm2_usage.workgroup_invocations;
    let mut uses_workgroup_scope = false;
    for ty in &khr_usage.types {
        if ty.scope == CoopMatScope::Workgroup {
            uses_workgroup_scope = true;
            // 3.
            if !en.workgroup_scope {
                return Err(CoopMat2Rejection::FeatureNotEnabled("cooperativeMatrixWorkgroupScope"));
            }
        }
        // 4.
        let max = support.limits.flexible_dimensions_max_dimension;
        if ty.rows > max || ty.cols > max {
            return Err(CoopMat2Rejection::DimensionExceedsMax { ty: *ty, max });
        }
        // 5.
        let matches = crate::coopmat::coopmat_type_supported(ty, khr_support)
            || support.flexible.iter().any(|e| flexible_type_matches(ty, e, invocations));
        if !matches {
            return Err(CoopMat2Rejection::TypeNotSupported { ty: *ty, workgroup_invocations: invocations });
        }
    }
    // 6.
    for mul_add in &khr_usage.mul_adds {
        let matches = crate::coopmat::coopmat_mul_add_supported(mul_add, khr_support)
            || support.flexible.iter().any(|e| flexible_mul_add_matches(mul_add, e, invocations));
        if !matches {
            return Err(CoopMat2Rejection::MulAddNotSupported {
                mul_add: Box::new(*mul_add),
                workgroup_invocations: invocations,
            });
        }
    }
    // 7.
    if uses_workgroup_scope {
        let max = support.limits.workgroup_scope_max_workgroup_size;
        match invocations {
            Some(n) if n <= max => {}
            Some(n) => return Err(CoopMat2Rejection::WorkgroupTooLarge { invocations: n, max }),
            None => return Err(CoopMat2Rejection::WorkgroupTooLarge { invocations: u32::MAX, max }),
        }
        let reserved = support.limits.workgroup_scope_reserved_shared_memory;
        if shared_memory_bytes > max_compute_shared_memory_size.saturating_sub(reserved) {
            return Err(CoopMat2Rejection::SharedMemoryExceedsReserved {
                required: shared_memory_bytes,
                device_max: max_compute_shared_memory_size,
                reserved,
            });
        }
    }
    Ok(())
}

/// True if a module needs anything `VK_NV_cooperative_matrix2` provides: an NV capability
/// or a workgroup-scope matrix. Such a module is refused outright on a device where the
/// extension is not enabled.
pub fn module_needs_coopmat2(khr_usage: &SpirvCoopMatUsage, cm2_usage: &SpirvCoopMat2Usage) -> bool {
    cm2_usage.required.any()
        || khr_usage.types.iter().any(|t| t.scope == CoopMatScope::Workgroup)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coopmat::CoopMatShapeSupport;
    use CoopMatComponentType::{Float16, Float32};

    fn ty(component: CoopMatComponentType, scope: CoopMatScope, rows: u32, cols: u32, use_: CoopMatUseKind) -> SpirvCoopMatType {
        SpirvCoopMatType { component, scope, rows, cols, use_ }
    }

    /// The f16 x f16 -> f32 workgroup-scope entry an NVIDIA RTX PRO 6000 Blackwell reports
    /// for a 256-invocation workgroup.
    fn wg_entry(invocations: u32) -> CoopMatFlexibleDimensions {
        CoopMatFlexibleDimensions {
            m_granularity: 32, n_granularity: 32, k_granularity: 16,
            a_type: Float16, b_type: Float16, c_type: Float32, result_type: Float32,
            saturating_accumulation: false,
            scope: CoopMatScope::Workgroup,
            workgroup_invocations: invocations,
        }
    }

    fn support(entries: Vec<CoopMatFlexibleDimensions>) -> CoopMat2Support {
        let all = CoopMat2Features {
            workgroup_scope: true, flexible_dimensions: true, reductions: true, conversions: true,
            per_element_operations: true, tensor_addressing: true, block_loads: true,
        };
        CoopMat2Support {
            extension_present: true,
            extension_enabled: true,
            available: all,
            enabled: all,
            limits: CoopMat2Limits {
                workgroup_scope_max_workgroup_size: 1024,
                flexible_dimensions_max_dimension: 512,
                workgroup_scope_reserved_shared_memory: 24576,
            },
            flexible: entries,
            buffer_device_address_enabled: true,
            api_version: vk::API_VERSION_1_3,
        }
    }

    fn khr_support() -> CoopMatSupport {
        CoopMatSupport {
            feature_present: true,
            shapes: vec![CoopMatShapeSupport {
                m: 16, n: 16, k: 16,
                a_type: Float16, b_type: Float16, c_type: Float32, result_type: Float32,
                scope: CoopMatScope::Subgroup,
                saturating_accumulation: false,
            }],
        }
    }

    fn mul_add_usage(m: u32, n: u32, k: u32, scope: CoopMatScope) -> SpirvCoopMatUsage {
        let a = ty(Float16, scope, m, k, CoopMatUseKind::A);
        let b = ty(Float16, scope, k, n, CoopMatUseKind::B);
        let c = ty(Float32, scope, m, n, CoopMatUseKind::Accumulator);
        SpirvCoopMatUsage {
            declares_capability: true,
            types: vec![a, b, c],
            mul_adds: vec![SpirvCoopMatMulAdd { a: Some(a), b: Some(b), c: Some(c), result: Some(c), operands: 0 }],
        }
    }

    fn cm2_usage(invocations: u32) -> SpirvCoopMat2Usage {
        SpirvCoopMat2Usage {
            spirv_version: SPV_VERSION_1_6,
            workgroup_invocations: Some(invocations),
            required: CoopMat2Features::default(),
            physical_storage_buffer: false,
        }
    }

    /// Header + `OpCapability` words of a module, as `scan_spirv_coopmat2_usage` reads them.
    fn module_words(version: u32, capabilities: &[u32]) -> Vec<u32> {
        let mut words = vec![0x0723_0203, version, 0, 100, 0];
        for cap in capabilities {
            words.extend_from_slice(&[(2 << 16) | SPV_OP_CAPABILITY, *cap]);
        }
        // OpMemoryModel Logical GLSL450, then the first OpFunction ends the scan.
        words.extend_from_slice(&[(3 << 16) | 14, 0, 1]);
        words
    }

    /// The reviewer's module: SPIR-V 1.6 with CooperativeMatrixBlockLoadsNV and
    /// PhysicalStorageBufferAddresses but NO CooperativeMatrixKHR. The requirements are
    /// checked from the capability section alone, so it is refused on a device without
    /// the features (Lavapipe), whatever else it declares.
    #[test]
    fn module_requirements_do_not_depend_on_the_cooperative_matrix_capability() {
        const SHADER: u32 = 1;
        let words = module_words(SPV_VERSION_1_6, &[
            SHADER, SPV_CAPABILITY_COOPMAT_BLOCK_LOADS_NV, SPV_CAPABILITY_PHYSICAL_STORAGE_BUFFER_ADDRESSES,
        ]);
        assert!(!crate::coopmat::scan_spirv_coopmat_usage(&words).declares_capability);
        let usage = scan_spirv_coopmat2_usage(&words);
        assert!(usage.required.block_loads && usage.physical_storage_buffer);
        assert_eq!(usage.spirv_version, SPV_VERSION_1_6);

        // A device without the extension (Lavapipe: Vulkan 1.3, bufferDeviceAddress not
        // enabled by the context because block loads are not).
        let lavapipe = CoopMat2Support { api_version: vk::API_VERSION_1_3, ..CoopMat2Support::default() };
        assert_eq!(
            check_spirv_module_requirements(&usage, &lavapipe),
            Err(CoopMat2Rejection::FeatureNotEnabled("cooperativeMatrixBlockLoads"))
        );
        // Block loads enabled, bufferDeviceAddress not.
        let mut no_bda = support(vec![]);
        no_bda.buffer_device_address_enabled = false;
        assert_eq!(
            check_spirv_module_requirements(&usage, &no_bda),
            Err(CoopMat2Rejection::FeatureNotEnabled("bufferDeviceAddress"))
        );
        // Everything enabled, device used at Vulkan 1.2: SPIR-V 1.6 is not accepted.
        let mut vk12 = support(vec![]);
        vk12.api_version = vk::API_VERSION_1_2;
        assert_eq!(
            check_spirv_module_requirements(&usage, &vk12),
            Err(CoopMat2Rejection::SpirvVersionUnsupported { spirv_version: SPV_VERSION_1_6, api_version: vk::API_VERSION_1_2 })
        );
        assert_eq!(check_spirv_module_requirements(&usage, &support(vec![])), Ok(()));
    }

    #[test]
    fn module_requirements_name_each_capability_and_pass_ordinary_modules() {
        let none = CoopMat2Support { api_version: vk::API_VERSION_1_3, ..CoopMat2Support::default() };
        let cases: [(u32, &str); 7] = [
            (SPV_CAPABILITY_COOPMAT_REDUCTIONS_NV, "cooperativeMatrixReductions"),
            (SPV_CAPABILITY_COOPMAT_CONVERSIONS_NV, "cooperativeMatrixConversions"),
            (SPV_CAPABILITY_COOPMAT_PER_ELEMENT_OPERATIONS_NV, "cooperativeMatrixPerElementOperations"),
            (SPV_CAPABILITY_COOPMAT_TENSOR_ADDRESSING_NV, "cooperativeMatrixTensorAddressing"),
            (SPV_CAPABILITY_TENSOR_ADDRESSING_NV, "cooperativeMatrixTensorAddressing"),
            (SPV_CAPABILITY_COOPMAT_BLOCK_LOADS_NV, "cooperativeMatrixBlockLoads"),
            (SPV_CAPABILITY_PHYSICAL_STORAGE_BUFFER_ADDRESSES, "bufferDeviceAddress"),
        ];
        for (cap, feature) in cases {
            let usage = scan_spirv_coopmat2_usage(&module_words(0x0001_0300, &[1, cap]));
            assert_eq!(
                check_spirv_module_requirements(&usage, &none),
                Err(CoopMat2Rejection::FeatureNotEnabled(feature)),
                "capability {cap}"
            );
        }
        // An ordinary SPIR-V 1.3 module needs nothing, on any device.
        let plain = scan_spirv_coopmat2_usage(&module_words(0x0001_0300, &[1]));
        assert_eq!(check_spirv_module_requirements(&plain, &CoopMat2Support::default()), Ok(()));
        // A bare SPIR-V 1.6 module on a Vulkan 1.1 device is refused by version.
        let v16 = scan_spirv_coopmat2_usage(&module_words(SPV_VERSION_1_6, &[1]));
        let vk11 = CoopMat2Support { api_version: vk::API_VERSION_1_1, ..CoopMat2Support::default() };
        assert!(matches!(
            check_spirv_module_requirements(&v16, &vk11),
            Err(CoopMat2Rejection::SpirvVersionUnsupported { .. })
        ));
    }

    #[test]
    fn flexible_type_matching_uses_the_granularity_of_each_role() {
        let e = wg_entry(256);
        let wg = CoopMatScope::Workgroup;
        // A: rows multiple of M (32), cols multiple of K (16).
        assert!(flexible_type_matches(&ty(Float16, wg, 64, 48, CoopMatUseKind::A), &e, Some(256)));
        assert!(!flexible_type_matches(&ty(Float16, wg, 48, 48, CoopMatUseKind::A), &e, Some(256)), "48 is not a multiple of MGranularity 32");
        // B: rows multiple of K (16), cols multiple of N (32).
        assert!(flexible_type_matches(&ty(Float16, wg, 48, 64, CoopMatUseKind::B), &e, Some(256)));
        assert!(!flexible_type_matches(&ty(Float16, wg, 48, 48, CoopMatUseKind::B), &e, Some(256)));
        // Accumulator: CType or ResultType.
        assert!(flexible_type_matches(&ty(Float32, wg, 64, 64, CoopMatUseKind::Accumulator), &e, Some(256)));
        assert!(!flexible_type_matches(&ty(Float16, wg, 64, 64, CoopMatUseKind::Accumulator), &e, Some(256)), "f16 is neither CType nor ResultType");
        // Component type of the role.
        assert!(!flexible_type_matches(&ty(Float32, wg, 64, 48, CoopMatUseKind::A), &e, Some(256)));
        // A zero dimension is a multiple of nothing.
        assert!(!flexible_type_matches(&ty(Float16, wg, 0, 48, CoopMatUseKind::A), &e, Some(256)));
    }

    #[test]
    fn flexible_type_matching_needs_the_scope_and_the_workgroup_invocations() {
        let e = wg_entry(256);
        let a = ty(Float16, CoopMatScope::Workgroup, 64, 32, CoopMatUseKind::A);
        assert!(flexible_type_matches(&a, &e, Some(256)));
        assert!(!flexible_type_matches(&a, &e, Some(128)), "entry is for 256 invocations");
        assert!(!flexible_type_matches(&a, &e, None), "unknown workgroup size never matches");
        let sg = SpirvCoopMatType { scope: CoopMatScope::Subgroup, ..a };
        assert!(!flexible_type_matches(&sg, &e, Some(256)), "scope must match");
        // A subgroup-scope entry does not look at the workgroup size.
        let sg_entry = CoopMatFlexibleDimensions { scope: CoopMatScope::Subgroup, workgroup_invocations: 0, ..e };
        assert!(flexible_type_matches(&sg, &sg_entry, Some(77)));
    }

    #[test]
    fn check_accepts_a_workgroup_matmul_the_device_enumerates() {
        let s = support(vec![wg_entry(256)]);
        let r = check_spirv_coopmat2_usage(
            &mul_add_usage(64, 64, 32, CoopMatScope::Workgroup), &cm2_usage(256), &khr_support(), &s, 0, 49152,
        );
        assert_eq!(r, Ok(()));
    }

    #[test]
    fn check_still_accepts_an_enumerated_khr_subgroup_shape() {
        // 10165 / 10166: a KHR entry is one of the alternatives.
        let s = support(vec![]);
        let r = check_spirv_coopmat2_usage(
            &mul_add_usage(16, 16, 16, CoopMatScope::Subgroup), &cm2_usage(64), &khr_support(), &s, 0, 49152,
        );
        assert_eq!(r, Ok(()));
    }

    #[test]
    fn check_rejects_workgroup_scope_without_the_feature() {
        let mut s = support(vec![wg_entry(256)]);
        s.enabled.workgroup_scope = false;
        let r = check_spirv_coopmat2_usage(
            &mul_add_usage(64, 64, 32, CoopMatScope::Workgroup), &cm2_usage(256), &khr_support(), &s, 0, 49152,
        );
        assert_eq!(r, Err(CoopMat2Rejection::FeatureNotEnabled("cooperativeMatrixWorkgroupScope")));
    }

    #[test]
    fn check_rejects_a_dimension_above_the_maximum() {
        let s = support(vec![wg_entry(256)]);
        let usage = mul_add_usage(1024, 64, 32, CoopMatScope::Workgroup);
        let r = check_spirv_coopmat2_usage(&usage, &cm2_usage(256), &khr_support(), &s, 0, 49152);
        assert_eq!(r, Err(CoopMat2Rejection::DimensionExceedsMax { ty: usage.types[0], max: 512 }));
    }

    #[test]
    fn check_rejects_a_type_off_the_granularity_and_a_wrong_workgroup_size() {
        let s = support(vec![wg_entry(256)]);
        let usage = mul_add_usage(48, 64, 32, CoopMatScope::Workgroup);
        let r = check_spirv_coopmat2_usage(&usage, &cm2_usage(256), &khr_support(), &s, 0, 49152);
        assert_eq!(r, Err(CoopMat2Rejection::TypeNotSupported { ty: usage.types[0], workgroup_invocations: Some(256) }));

        let usage = mul_add_usage(64, 64, 32, CoopMatScope::Workgroup);
        let r = check_spirv_coopmat2_usage(&usage, &cm2_usage(128), &khr_support(), &s, 0, 49152);
        assert_eq!(r, Err(CoopMat2Rejection::TypeNotSupported { ty: usage.types[0], workgroup_invocations: Some(128) }));
    }

    #[test]
    fn check_rejects_a_multiply_no_single_entry_admits() {
        // Each type matches an entry, but A/B come from an f16-accumulating entry and the
        // accumulator from an f32-accumulating one: no single entry admits the multiply.
        let f16_acc = CoopMatFlexibleDimensions { c_type: Float16, result_type: Float16, ..wg_entry(256) };
        let wg = CoopMatScope::Workgroup;
        let a = ty(Float16, wg, 64, 32, CoopMatUseKind::A);
        let b = ty(Float16, wg, 32, 64, CoopMatUseKind::B);
        let c = ty(Float32, wg, 64, 64, CoopMatUseKind::Accumulator);
        let usage = SpirvCoopMatUsage {
            declares_capability: true,
            types: vec![a, b, c],
            mul_adds: vec![SpirvCoopMatMulAdd { a: Some(a), b: Some(b), c: Some(c), result: Some(c), operands: 0 }],
        };
        assert_eq!(
            check_spirv_coopmat2_usage(&usage, &cm2_usage(256), &khr_support(), &support(vec![wg_entry(256)]), 0, 49152),
            Ok(())
        );
        let int_c = CoopMatFlexibleDimensions { a_type: Float32, b_type: Float32, ..wg_entry(256) };
        let r = check_spirv_coopmat2_usage(&usage, &cm2_usage(256), &khr_support(), &support(vec![f16_acc, int_c]), 0, 49152);
        assert!(matches!(r, Err(CoopMat2Rejection::MulAddNotSupported { .. })), "got {r:?}");
        // The saturating bit must agree with the entry.
        let mut sat = usage.clone();
        sat.mul_adds[0].operands = 0x10;
        let r = check_spirv_coopmat2_usage(&sat, &cm2_usage(256), &khr_support(), &support(vec![wg_entry(256)]), 0, 49152);
        assert!(matches!(r, Err(CoopMat2Rejection::MulAddNotSupported { .. })), "got {r:?}");
    }

    #[test]
    fn check_subtracts_the_reserved_shared_memory_for_workgroup_scope_only() {
        let s = support(vec![wg_entry(256)]);
        let wg_usage = mul_add_usage(64, 64, 32, CoopMatScope::Workgroup);
        // 49152 - 24576 = 24576 bytes usable.
        assert_eq!(check_spirv_coopmat2_usage(&wg_usage, &cm2_usage(256), &khr_support(), &s, 24576, 49152), Ok(()));
        assert_eq!(
            check_spirv_coopmat2_usage(&wg_usage, &cm2_usage(256), &khr_support(), &s, 24577, 49152),
            Err(CoopMat2Rejection::SharedMemoryExceedsReserved { required: 24577, device_max: 49152, reserved: 24576 })
        );
        // A subgroup-scope module is not subject to 10168.
        let sg_usage = mul_add_usage(16, 16, 16, CoopMatScope::Subgroup);
        assert_eq!(check_spirv_coopmat2_usage(&sg_usage, &cm2_usage(64), &khr_support(), &s, 40000, 49152), Ok(()));
    }

    #[test]
    fn check_rejects_a_workgroup_larger_than_the_limit() {
        let mut s = support(vec![wg_entry(2048)]);
        s.limits.workgroup_scope_max_workgroup_size = 1024;
        let r = check_spirv_coopmat2_usage(
            &mul_add_usage(64, 64, 32, CoopMatScope::Workgroup), &cm2_usage(2048), &khr_support(), &s, 0, 49152,
        );
        assert_eq!(r, Err(CoopMat2Rejection::WorkgroupTooLarge { invocations: 2048, max: 1024 }));
    }

    #[test]
    fn check_maps_each_capability_to_its_feature() {
        let usage = mul_add_usage(64, 64, 32, CoopMatScope::Workgroup);
        type Need = fn(&mut SpirvCoopMat2Usage);
        type Disable = fn(&mut CoopMat2Support);
        let cases: [(Need, Disable, &str); 6] = [
            (|u| u.required.reductions = true, |s| s.enabled.reductions = false, "cooperativeMatrixReductions"),
            (|u| u.required.conversions = true, |s| s.enabled.conversions = false, "cooperativeMatrixConversions"),
            (|u| u.required.per_element_operations = true, |s| s.enabled.per_element_operations = false, "cooperativeMatrixPerElementOperations"),
            (|u| u.required.tensor_addressing = true, |s| s.enabled.tensor_addressing = false, "cooperativeMatrixTensorAddressing"),
            (|u| u.required.block_loads = true, |s| s.enabled.block_loads = false, "cooperativeMatrixBlockLoads"),
            (|u| u.physical_storage_buffer = true, |s| s.buffer_device_address_enabled = false, "bufferDeviceAddress"),
        ];
        for (need, disable, name) in cases {
            let mut u = cm2_usage(256);
            need(&mut u);
            let mut s = support(vec![wg_entry(256)]);
            assert_eq!(check_spirv_coopmat2_usage(&usage, &u, &khr_support(), &s, 0, 49152), Ok(()), "{name} enabled");
            disable(&mut s);
            assert_eq!(
                check_spirv_coopmat2_usage(&usage, &u, &khr_support(), &s, 0, 49152),
                Err(CoopMat2Rejection::FeatureNotEnabled(name))
            );
        }
    }

    #[test]
    fn check_rejects_spirv_1_6_below_vulkan_1_3() {
        let mut s = support(vec![wg_entry(256)]);
        s.api_version = vk::API_VERSION_1_2;
        let r = check_spirv_coopmat2_usage(
            &mul_add_usage(64, 64, 32, CoopMatScope::Workgroup), &cm2_usage(256), &khr_support(), &s, 0, 49152,
        );
        assert_eq!(r, Err(CoopMat2Rejection::SpirvVersionUnsupported {
            spirv_version: SPV_VERSION_1_6, api_version: vk::API_VERSION_1_2,
        }));
    }

    #[test]
    fn scan_reads_version_capabilities_and_local_size() {
        // Header, OpCapability x3, OpMemoryModel, OpEntryPoint (minimal), OpExecutionMode.
        let mut w: Vec<u32> = vec![0x0723_0203, SPV_VERSION_1_6, 0, 100, 0];
        for cap in [6022u32, SPV_CAPABILITY_COOPMAT_TENSOR_ADDRESSING_NV, SPV_CAPABILITY_COOPMAT_BLOCK_LOADS_NV, SPV_CAPABILITY_PHYSICAL_STORAGE_BUFFER_ADDRESSES] {
            w.extend_from_slice(&[(2 << 16) | SPV_OP_CAPABILITY, cap]);
        }
        w.extend_from_slice(&[(3 << 16) | 14, 5348, 3]); // OpMemoryModel PhysicalStorageBuffer64 Vulkan
        w.extend_from_slice(&[(6 << 16) | SPV_OP_EXECUTION_MODE, 1, SPV_EXECUTION_MODE_LOCAL_SIZE, 16, 8, 2]);
        let u = scan_spirv_coopmat2_usage(&w);
        assert_eq!(u.spirv_version, SPV_VERSION_1_6);
        assert_eq!(u.workgroup_invocations, Some(256));
        assert!(u.required.tensor_addressing && u.required.block_loads);
        assert!(!u.required.reductions && !u.required.conversions && !u.required.per_element_operations);
        assert!(u.physical_storage_buffer);
    }

    #[test]
    fn scan_survives_malformed_input() {
        assert_eq!(scan_spirv_coopmat2_usage(&[]), SpirvCoopMat2Usage::default());
        // Truncated instruction: word count runs past the end.
        let w = [0x0723_0203, 0x0001_0300, 0, 10, 0, (9 << 16) | SPV_OP_CAPABILITY, 5430];
        let u = scan_spirv_coopmat2_usage(&w);
        assert!(!u.required.reductions);
        // Zero word count.
        let w = [0x0723_0203, 0x0001_0300, 0, 10, 0, 0, 0];
        assert_eq!(scan_spirv_coopmat2_usage(&w).workgroup_invocations, None);
        // LocalSize product overflow is not a size.
        let w = [0x0723_0203, 0x0001_0300, 0, 10, 0, (6 << 16) | SPV_OP_EXECUTION_MODE, 1, 17, u32::MAX, 2, 2];
        assert_eq!(scan_spirv_coopmat2_usage(&w).workgroup_invocations, None);
    }

    #[test]
    fn module_needs_coopmat2_only_for_nv_capabilities_or_workgroup_scope() {
        let sg = mul_add_usage(16, 16, 16, CoopMatScope::Subgroup);
        assert!(!module_needs_coopmat2(&sg, &cm2_usage(64)));
        assert!(module_needs_coopmat2(&mul_add_usage(64, 64, 32, CoopMatScope::Workgroup), &cm2_usage(256)));
        let mut u = cm2_usage(64);
        u.required.tensor_addressing = true;
        assert!(module_needs_coopmat2(&sg, &u));
    }

    #[test]
    fn rejections_name_their_rule() {
        let t = ty(Float16, CoopMatScope::Workgroup, 64, 32, CoopMatUseKind::A);
        assert!(CoopMat2Rejection::TypeNotSupported { ty: t, workgroup_invocations: Some(256) }
            .to_string().contains("VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensions-10165"));
        assert!(CoopMat2Rejection::DimensionExceedsMax { ty: t, max: 512 }
            .to_string().contains("VUID-RuntimeSpirv-cooperativeMatrixFlexibleDimensionsMaxDimension-10167"));
        assert!(CoopMat2Rejection::SharedMemoryExceedsReserved { required: 3, device_max: 2, reserved: 1 }
            .to_string().contains("VUID-RuntimeSpirv-maxComputeSharedMemorySize-10168"));
        assert!(CoopMat2Rejection::FeatureNotEnabled("cooperativeMatrixBlockLoads")
            .to_string().contains("cooperativeMatrixBlockLoads"));
        assert!(CoopMat2Rejection::SpirvVersionUnsupported { spirv_version: SPV_VERSION_1_6, api_version: vk::API_VERSION_1_2 }
            .to_string().contains("SPIR-V 1.6"));
    }
}
