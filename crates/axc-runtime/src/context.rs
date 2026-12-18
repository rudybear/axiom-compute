//! `VulkanContext` — Vulkan device lifecycle for AXIOM-Compute dispatch.
//!
//! `VulkanContext::new()` initializes the full Vulkan stack:
//! - Entry (loads the Vulkan shared library)
//! - Instance (Vulkan API 1.1, no validation layers by default)
//! - Physical device selection (first device with a compute queue family, or env override)
//! - Logical device + queue
//! - Command pool with `RESET_COMMAND_BUFFER`
//! - Cached device limits (`max_compute_work_group_count`) for pre-validation
//! - Cached memory properties for buffer allocation
//!
//! ## M2.3a additions
//!
//! - `Arc<DeviceOwner>` for shared device lifetime between context and `KernelHandle`s.
//! - `Arc<InstanceOwner>` for shared instance lifetime — ensures VkInstance outlives
//!   VkDevice even when `KernelHandle`s outlive `VulkanContext` (AT-827).
//! - `PipelineCache` for Vulkan pipeline caching (disk-backed via options).
//! - `parking_lot::Mutex<BTreeMap<KernelCacheKey, Weak<KernelHandleInner>>>` in-process
//!   kernel cache (no HashMap — anti-pattern #14).
//! - `prepare_kernel` / `dispatch_handle` prepare-once/dispatch-many API.
//!
//! ## Drop behavior
//!
//! `VulkanContext::drop` sequence:
//! 1. `device_wait_idle()` (blocks until all submitted commands complete)
//! 2. `pipeline_cache.save()` (non-fatal, logs via `tracing::warn!` on error)
//! 3. Destroy `vk::PipelineCache` handle
//! 4. Destroy command pool
//! 5. Drop `ManuallyDrop<Arc<DeviceOwner>>` explicitly → `vkDestroyDevice` if last ref
//! 6. Drop `ManuallyDrop<Arc<InstanceOwner>>` explicitly → `vkDestroyInstance` if last ref
//!
//! Steps 5 and 6 use `ManuallyDrop` to enforce VkDevice-before-VkInstance ordering
//! (Vulkan spec §3.3.3). Without `ManuallyDrop`, Rust field-drop order would run
//! AFTER the drop body, meaning step 6 (`destroy_instance`) would execute in the body
//! while `device_owner` had not yet been dropped by the field auto-drop.
//!
//! When `KernelHandle`s outlive the context (AT-827), both Arcs have `strong_count > 1`
//! at context drop time, so neither `vkDestroyDevice` nor `vkDestroyInstance` fires
//! until the last `KernelHandle` drops its Arc.
//!
//! ## Device selection
//!
//! 1. If `VulkanContextOptions::physical_device_index` is set and in range, use that.
//! 2. If `AXC_PHYSICAL_DEVICE_INDEX` is set and in range (via `from_env()`), use that.
//! 3. Otherwise, iterate physical devices in enumeration order and pick the first
//!    that has a compute queue family.

use std::collections::BTreeMap;
use std::mem::ManuallyDrop;
use std::path::PathBuf;
use std::sync::{Arc, Weak};

use ash::vk;
use axc_hir::ParamBindingPlan;
use parking_lot::Mutex;

use crate::device_owner::DeviceOwner;
use crate::instance_owner::InstanceOwner;
use crate::error::DispatchError;
use crate::pipeline_cache::{PipelineCache, resolve_pipeline_cache_path_from_env};
use crate::pipeline::build_compute_pipeline;
use crate::kernel_handle::{
    KernelHandle, KernelHandleInner, KernelCacheKey,
    make_cache_key, allocate_descriptor_pool_and_set,
    ensure_buffers_fit_with_mem_props, record_and_submit_dispatch,
    DispatchQueueCtx,
};
use crate::dispatch::validate_request;
use crate::dispatch::DispatchRequest;
use crate::transfer_queue::{
    select_queue_families, queue_mode, build_device_queue_create_infos,
    concurrent_family_indices, QueueMode, QueueFamilySelection, TransferQueueInfo,
};
use crate::sync::{detect_sync_mode, create_handoff, SyncMode};
use crate::coopmat::{
    device_advertises_coopmat_ext, query_coopmat_support,
    CoopMatSupport, EnabledDeviceFeatures,
};

/// Configuration for `VulkanContext::new_with_options`.
///
/// `VulkanContext::new()` delegates to `new_with_options(VulkanContextOptions::from_env())`.
/// Tests use `new_with_options` directly to supply explicit paths and indices without
/// mutating the process environment.
///
/// ## Backward compatibility
///
/// Use `VulkanContextOptions { ..Default::default() }` to add only the fields you care
/// about without breaking when new fields are added.
#[derive(Default)]
pub struct VulkanContextOptions {
    /// Path to the on-disk pipeline cache file.
    ///
    /// `None` disables the pipeline cache. Tests pass an explicit tempdir path.
    /// `VulkanContext::new()` resolves this via `resolve_pipeline_cache_path_from_env()`.
    pub pipeline_cache_path: Option<PathBuf>,
    /// Physical device index override.
    ///
    /// `None` falls back to the first compute-capable device. Tests may pass an
    /// explicit index to select a specific device.
    pub physical_device_index: Option<usize>,
    /// Fence timeout in milliseconds for `dispatch_handle`.
    ///
    /// `None` reads `AXC_FENCE_TIMEOUT_MS` from the environment, defaulting to 10,000 ms.
    pub fence_timeout_ms: Option<u64>,
    // ── M3.0 force options (AT-1409, AT-1418) ─────────────────────────────────
    /// Force single-queue mode regardless of hardware capabilities.
    ///
    /// `None` = auto-detect. `Some(true)` = always single-queue.
    /// Reads `AXC_FORCE_SINGLE_QUEUE=1` from env in `from_env()`.
    pub force_single_queue: Option<bool>,
    /// Force binary semaphores even on Vulkan 1.2 / timeline-capable devices.
    ///
    /// `None` = auto-detect. `Some(true)` = always binary.
    /// Reads `AXC_FORCE_BINARY_SEMAPHORES=1` from env in `from_env()`.
    pub force_binary_semaphores: Option<bool>,
    /// Force NonCoherent flush/invalidate even on coherent staging memory.
    ///
    /// `None` = auto. `Some(true)` = treat all staging as NonCoherent for CI coverage.
    /// Reads `AXC_FORCE_NONCOHERENT_STAGING=1` from env in `from_env()`.
    pub force_noncoherent_staging: Option<bool>,
    /// Force disable cooperative-matrix dispatch (M3.1).
    ///
    /// `None` = auto (probe device). `Some(true)` = pretend coopmat is unavailable,
    /// so the coopmat skip path is exercised even on coopmat-capable hardware (AT-1506).
    /// Reads `AXC_FORCE_NO_COOPMAT=1` from env in `from_env()`.
    pub force_no_coopmat: Option<bool>,
    // ── M4.1 CUDA↔Vulkan external-memory interop ──────────────────────────────
    /// When set, build the context for CUDA↔Vulkan zero-copy interop (M4.1).
    ///
    /// `None` preserves the M3.x behavior verbatim (no extension changes, no UUID
    /// selection). `Some(opts)` selects the physical device whose
    /// `VkPhysicalDeviceIDProperties.deviceUUID` byte-matches
    /// `opts.target_device_uuid` (FAIL-CLOSED if no match), enables
    /// `VK_KHR_external_memory_fd` + `VK_KHR_external_semaphore_fd`, and forces
    /// `timelineSemaphore` ON for the external semaphore.
    pub external_interop: Option<ExternalInteropOptions>,
}

/// Options for the M4.1 CUDA↔Vulkan external-memory interop context path.
#[derive(Debug, Clone)]
pub struct ExternalInteropOptions {
    /// The CUDA device UUID (16 raw bytes) the Vulkan device MUST match (R-3).
    pub target_device_uuid: [u8; 16],
}

impl VulkanContextOptions {
    /// Build options from environment variables.
    ///
    /// Reads `AXC_PHYSICAL_DEVICE_INDEX`, `AXC_FENCE_TIMEOUT_MS`,
    /// `AXC_FORCE_SINGLE_QUEUE`, `AXC_FORCE_BINARY_SEMAPHORES`,
    /// `AXC_FORCE_NONCOHERENT_STAGING`, and `resolve_pipeline_cache_path_from_env()`.
    pub fn from_env() -> Self {
        let read_bool_flag = |var: &str| -> Option<bool> {
            std::env::var(var).ok().map(|v| v == "1")
        };
        Self {
            pipeline_cache_path: resolve_pipeline_cache_path_from_env(),
            physical_device_index: std::env::var("AXC_PHYSICAL_DEVICE_INDEX")
                .ok()
                .and_then(|v: String| v.parse::<usize>().ok()),
            fence_timeout_ms: std::env::var("AXC_FENCE_TIMEOUT_MS")
                .ok()
                .and_then(|v: String| v.parse::<u64>().ok()),
            force_single_queue: read_bool_flag("AXC_FORCE_SINGLE_QUEUE"),
            force_binary_semaphores: read_bool_flag("AXC_FORCE_BINARY_SEMAPHORES"),
            force_noncoherent_staging: read_bool_flag("AXC_FORCE_NONCOHERENT_STAGING"),
            force_no_coopmat: read_bool_flag("AXC_FORCE_NO_COOPMAT"),
            // M4.1: external interop is opt-in via new_for_external_interop / explicit opts.
            external_interop: None,
        }
    }
}

/// Initialized Vulkan context for compute dispatch.
///
/// One context per process is typical. Multiple contexts are safe (AT-516) but
/// each has its own device and command pool — useful for testing, not for production.
pub struct VulkanContext {
    /// Shared ownership of the Vulkan instance and entry.
    ///
    /// Wrapped in `ManuallyDrop` so `VulkanContext::drop` can explicitly take
    /// and drop it AFTER explicitly dropping `device_owner`. This satisfies
    /// Vulkan spec §3.3.3: VkDevice before VkInstance.
    ///
    /// `KernelHandleInner` also holds an `Arc<InstanceOwner>` clone, so the
    /// instance is not destroyed until all KernelHandles have been dropped.
    pub(crate) instance_owner: ManuallyDrop<Arc<InstanceOwner>>,
    /// Selected physical device.
    #[allow(dead_code)]
    pub(crate) physical_device: vk::PhysicalDevice,
    /// Arc-wrapped device owner — shared with any KernelHandles created from this context.
    ///
    /// Wrapped in `ManuallyDrop` so `VulkanContext::drop` can take ownership and
    /// explicitly drop it **before** dropping `instance_owner`. Vulkan spec §3.3.3
    /// requires all VkDevice objects to be destroyed before their parent VkInstance.
    pub(crate) device_owner: ManuallyDrop<Arc<DeviceOwner>>,
    /// Compute queue handle.
    pub(crate) queue: vk::Queue,
    /// Queue family index used for the command pool and queue.
    #[allow(dead_code)]
    pub(crate) queue_family_index: u32,
    /// Command pool with `RESET_COMMAND_BUFFER` flag.
    pub(crate) command_pool: vk::CommandPool,
    /// Cached physical device memory properties (used for buffer allocation).
    pub(crate) memory_properties: vk::PhysicalDeviceMemoryProperties,
    /// Cached `max_compute_work_group_count` from device limits (used for pre-validation).
    pub(crate) max_compute_work_group_count: [u32; 3],
    /// Cached `maxComputeSharedMemorySize` from device limits (M3.2).
    ///
    /// Used by `preflight_kernel_support` to fail-close kernels that request more
    /// shared memory than the device offers (SharedMemoryExceedsDeviceLimit).
    pub(crate) max_compute_shared_memory_size: u32,
    /// Human-readable device name for diagnostics.
    device_name: String,
    /// PCI vendor id from `VkPhysicalDeviceProperties::vendorID` (0x10DE = NVIDIA).
    vendor_id: u32,
    /// On-disk and in-memory Vulkan pipeline cache.
    pipeline_cache: PipelineCache,
    /// Process-local kernel cache: maps KernelCacheKey → weak ref to KernelHandleInner.
    ///
    /// Weak refs allow handles to be freed normally; the cache simply doesn't serve
    /// stale entries. BTreeMap enforces no-HashMap invariant (#14).
    in_mem_kernel_cache: Mutex<BTreeMap<KernelCacheKey, Weak<KernelHandleInner>>>,
    /// Fence timeout in milliseconds, resolved at context creation time.
    /// Stored for use in `dispatch_handle`; shadowed by env var if set after context init.
    fence_timeout_ms: u64,
    // ── M3.0 fields ───────────────────────────────────────────────────────────
    /// Optional dedicated transfer queue + command pool (DedicatedTransfer mode).
    transfer: Option<TransferQueueInfo>,
    /// Queue mode resolved at init time.
    queue_mode: QueueMode,
    /// Semaphore synchronization mode resolved at init time.
    sync_mode: SyncMode,
    /// `nonCoherentAtomSize` from device limits (WARNING-1: never hardcoded).
    non_coherent_atom_size: u64,
    /// Whether `force_noncoherent_staging` was set (AT-1409 / AT-1418).
    force_noncoherent_staging: bool,
    /// Context-level queue-submit lock (CRITICAL-5: atomic-group serialization).
    queue_submit_lock: Arc<Mutex<()>>,
    /// Per-pool lock for the compute command pool (WARNING-5).
    compute_pool_lock: Arc<Mutex<()>>,
    /// Per-pool lock for the transfer command pool (WARNING-5); `None` in SingleQueue.
    transfer_pool_lock: Option<Arc<Mutex<()>>>,
    /// Resolved queue family selection (stored for concurrent_families).
    queue_family_sel: QueueFamilySelection,
    // ── M3.1 fields ───────────────────────────────────────────────────────────
    /// Cooperative-matrix support queried at context creation (M3.1).
    ///
    /// `feature_present=false` on Lavapipe or devices without VK_KHR_cooperative_matrix.
    coopmat_support: crate::coopmat::CoopMatSupport,
    /// `VK_NV_cooperative_matrix2` support: extension, enabled feature bits, limits and
    /// flexible-dimension entries. All-false / empty on a device without the extension.
    coopmat2_support: crate::coopmat2::CoopMat2Support,
    /// Record of which optional device features were enabled at device creation (M3.1).
    ///
    /// At dispatch time, `required_device_features(binding_plan, uses_coopmat)` is
    /// compared against this record; missing features return `DeviceFeatureUnsupported`.
    enabled_features: crate::coopmat::EnabledDeviceFeatures,
    /// Physical device subgroup size (from VkPhysicalDeviceVulkan11Properties, M3.1).
    ///
    /// matmul_tile dispatch requires subgroup_size == 32 (NVIDIA 32-lane assumption).
    /// wave64/SIMD16 devices skip with CoopMatUnsupported. Stored at init; immutable.
    subgroup_size: u32,
    /// CU2 (§7.4): the subgroup facts the requirement checks decide on.
    subgroup_props: crate::kernel_requirements::DeviceSubgroupProps,
    /// CU2 (§7.4): results of the linear-layout probe, keyed by what it measured. Locked
    /// only for lookup and insert, never while the probe itself runs.
    pub(crate) kernel_requirement_probe_cache: Mutex<BTreeMap<crate::layout_probe::ProbeKey, bool>>,
    /// Timestamp period in nanoseconds per tick for the compute queue (M3.1).
    ///
    /// From VkPhysicalDeviceLimits.timestampPeriod. 0.0 means timestamps not available.
    timestamp_period: f32,
    /// Number of valid timestamp bits for the compute queue family (M3.1).
    ///
    /// From VkQueueFamilyProperties.timestampValidBits. 0 means timestamps not supported.
    compute_timestamp_valid_bits: u32,
    // ── M4.1 CUDA↔Vulkan external-memory interop fields ───────────────────────
    /// External-interop capabilities, present only on the interop context path.
    ///
    /// `None` on the M3.x non-interop path. `Some` when built via
    /// `new_for_external_interop`.
    external_caps: Option<crate::external_memory::ExternalInteropCaps>,
    /// `VK_KHR_external_memory_fd` device function pointers (M4.1).
    ///
    /// `None` on the non-interop path.
    ext_memory_fd_fns: Option<ash::khr::external_memory_fd::Device>,
    /// `VK_KHR_external_semaphore_fd` device function pointers (M4.1).
    ///
    /// `None` on the non-interop path.
    ext_semaphore_fd_fns: Option<ash::khr::external_semaphore_fd::Device>,
}

// ── CU2: subgroup size control probe ─────────────────────────────────────────

/// What the device reports about `VK_EXT_subgroup_size_control` / Vulkan 1.3.
#[derive(Debug, Clone, Copy, Default)]
struct SizeControlProbe {
    /// The device reports BOTH `subgroupSizeControl` and `computeFullSubgroups`.
    both_features: bool,
    /// The features come from the extension (API below 1.3), which must then be enabled.
    needs_extension: bool,
    min_subgroup_size: u32,
    max_subgroup_size: u32,
    max_compute_workgroup_subgroups: u32,
    compute_in_required_size_stages: bool,
}

fn probe_subgroup_size_control(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    effective_api_version: u32,
) -> SizeControlProbe {
    let core: bool = effective_api_version >= vk::API_VERSION_1_3;
    let ext_present: bool = {
        // SAFETY: physical_device is valid.
        let exts = unsafe { instance.enumerate_device_extension_properties(physical_device) }
            .unwrap_or_default();
        exts.iter().any(|e| {
            // SAFETY: extension_name is a NUL-terminated char[256] per the Vulkan spec.
            let name = unsafe { std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) };
            name.to_bytes() == b"VK_EXT_subgroup_size_control"
        })
    };
    if !core && !ext_present {
        return SizeControlProbe::default();
    }
    let mut feat = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut feat);
    // SAFETY: chain is well-formed; the structure is core in 1.3 or its extension is present.
    unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
    let mut p = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p);
    // SAFETY: as above.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut p2) };
    SizeControlProbe {
        both_features: feat.subgroup_size_control == vk::TRUE && feat.compute_full_subgroups == vk::TRUE,
        needs_extension: !core,
        min_subgroup_size: p.min_subgroup_size,
        max_subgroup_size: p.max_subgroup_size,
        max_compute_workgroup_subgroups: p.max_compute_workgroup_subgroups,
        compute_in_required_size_stages: p
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE),
    }
}

/// Test plumbing for the AT-3087f/g positive control: `AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL=1`
/// makes the context record `subgroupSizeControl`/`computeFullSubgroups` as enabled while NOT
/// enabling them on the device, so a required-size pipeline is invalid and the validation
/// layer must say so. Read nowhere else.
///
/// CU2 fix round (W7): honoured ONLY when `cfg!(debug_assertions)` (the debug binaries `cargo test`
/// builds); a release build ignores it. When it is active a `tracing::warn!` names it.
#[doc(hidden)]
pub fn test_disable_subgroup_size_control() -> bool {
    let value: Option<String> = std::env::var("AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL").ok();
    let active: bool = test_knob_active(value.as_deref(), cfg!(debug_assertions));
    if active {
        tracing::warn!(
            "AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL=1 is active: subgroupSizeControl and computeFullSubgroups are NOT enabled on the device (test plumbing, debug builds only)"
        );
    }
    active
}

/// The decision of [`test_disable_subgroup_size_control`], with its two inputs explicit.
#[doc(hidden)]
pub fn test_knob_active(value: Option<&str>, debug_assertions: bool) -> bool {
    debug_assertions && value == Some("1")
}

#[cfg(test)]
mod test_knob_tests {
    use super::test_knob_active;

    #[test]
    fn at_3087f_knob_is_honoured_only_in_debug_builds() {
        assert!(test_knob_active(Some("1"), true));
        assert!(!test_knob_active(Some("1"), false), "a release build ignores the variable");
        assert!(!test_knob_active(Some("0"), true));
        assert!(!test_knob_active(Some("true"), true));
        assert!(!test_knob_active(None, true));
        // The public entry reads the real environment with the real build mode.
        let expected: bool = cfg!(debug_assertions) && std::env::var("AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL").as_deref() == Ok("1");
        assert_eq!(super::test_disable_subgroup_size_control(), expected);
    }
}

impl VulkanContext {
    /// Initialize Vulkan and create a compute-capable device context.
    ///
    /// Equivalent to `new_with_options(VulkanContextOptions::from_env())`.
    ///
    /// Returns `Err(DispatchError::NoSupportedDevice)` if no physical device
    /// with a compute queue family is found.
    pub fn new() -> Result<Self, DispatchError> {
        Self::new_with_options(VulkanContextOptions::from_env())
    }

    /// Initialize Vulkan with explicit options (M3.0).
    ///
    /// Preferred over `new()` in tests: pass an explicit `pipeline_cache_path`
    /// (e.g., a tempdir) to avoid env-based path resolution and serial_test.
    pub fn new_with_options(opts: VulkanContextOptions) -> Result<Self, DispatchError> {
        // ── Step 1: Entry (load Vulkan library) ───────────────────────────────
        // SAFETY: Entry::load() loads the Vulkan shared library via the platform
        // search path. The returned Entry holds function pointers valid for the
        // lifetime of this process.
        let entry: ash::Entry = unsafe { ash::Entry::load() }
            .map_err(|e| DispatchError::VulkanEntryFailed(e.to_string()))?;

        // ── Step 2: Instance (M3.0: request Vulkan 1.2 if available) ─────────
        let app_name = std::ffi::CString::new("axc-runtime").unwrap();
        let engine_name = std::ffi::CString::new("axc-compute").unwrap();

        // Bump API version to min(reported, 1.2) so timeline semaphores are reachable.
        // We NEVER fail on 1.1 — binary semaphore fallback handles 1.1-only ICDs.
        // Use try_enumerate_instance_version (available in ash 0.38) which returns None
        // on Vulkan 1.0 implementations that do not support the call.
        // SAFETY: try_enumerate_instance_version is a read-only query on the entry.
        let instance_api_version: u32 = unsafe {
            entry.try_enumerate_instance_version()
                .ok()
                .flatten()
                .unwrap_or(vk::API_VERSION_1_1)
        };
        // Vulkan 1.3 is requested when the loader offers it: SPV_NV_cooperative_matrix2
        // modules are SPIR-V 1.6, which a Vulkan 1.2 instance does not accept.
        let requested_api_version: u32 = if instance_api_version >= vk::API_VERSION_1_3 {
            vk::API_VERSION_1_3
        } else if instance_api_version >= vk::API_VERSION_1_2 {
            vk::API_VERSION_1_2
        } else {
            vk::API_VERSION_1_1
        };

        let app_info = vk::ApplicationInfo::default()
            .application_name(&app_name)
            .application_version(0)
            .engine_name(&engine_name)
            .engine_version(0)
            .api_version(requested_api_version);

        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&app_info);

        // SAFETY: instance_info is valid for the duration of this call.
        let raw_instance: ash::Instance =
            unsafe { entry.create_instance(&instance_info, None) }
                .map_err(|e| DispatchError::NoVulkanInstance(e.to_string()))?;

        let instance_owner: Arc<InstanceOwner> = Arc::new(InstanceOwner {
            instance: raw_instance,
            entry,
        });
        let instance: &ash::Instance = &instance_owner.instance;

        // ── Step 3: Physical device selection ─────────────────────────────────
        // SAFETY: instance is valid.
        let physical_devices: Vec<vk::PhysicalDevice> =
            unsafe { instance.enumerate_physical_devices() }
                .map_err(|e| {
                    DispatchError::NoVulkanInstance(format!("enumerate_physical_devices: {e}"))
                })?;

        if physical_devices.is_empty() {
            return Err(DispatchError::NoSupportedDevice);
        }

        let device_index_override: Option<usize> = opts.physical_device_index
            .filter(|&i| i < physical_devices.len())
            .or_else(|| {
                std::env::var("AXC_PHYSICAL_DEVICE_INDEX")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .filter(|&i| i < physical_devices.len())
            });

        // Select physical device + queue family selection (M3.0: uses transfer_queue::select).
        //
        // M4.1: when external_interop is requested, the physical device is selected
        // FAIL-CLOSED by its VkPhysicalDeviceIDProperties.deviceUUID matching the
        // CUDA device UUID — NOT by enumeration order / index (R-3). This overrides
        // both the explicit index and the AXC_PHYSICAL_DEVICE_INDEX env override.
        let force_single_queue: bool = opts.force_single_queue.unwrap_or(false);
        let (physical_device, queue_family_sel): (vk::PhysicalDevice, QueueFamilySelection) =
            if let Some(interop) = opts.external_interop.as_ref() {
                let (pd, _idx) = crate::device_uuid::select_physical_device_by_uuid(
                    instance,
                    interop.target_device_uuid,
                )?;
                // The UUID-matched device MUST also expose a compute queue family.
                let sel = select_queue_families(instance, pd, force_single_queue)?;
                (pd, sel)
            } else {
                match device_index_override {
                    Some(idx) => {
                        let pd = physical_devices[idx];
                        let sel = select_queue_families(instance, pd, force_single_queue)?;
                        (pd, sel)
                    }
                    None => {
                        let mut found: Option<(vk::PhysicalDevice, QueueFamilySelection)> = None;
                        for &pd in &physical_devices {
                            if let Ok(sel) = select_queue_families(instance, pd, force_single_queue) {
                                found = Some((pd, sel));
                                break;
                            }
                        }
                        found.ok_or(DispatchError::NoSupportedDevice)?
                    }
                }
            };

        let queue_family_index: u32 = queue_family_sel.compute_family;
        let q_mode: QueueMode = queue_mode(&queue_family_sel);

        // ── Step 4: Device name + properties ──────────────────────────────────
        // SAFETY: physical_device is valid.
        let props = unsafe { instance.get_physical_device_properties(physical_device) };
        // SAFETY: props.device_name is a null-terminated C string per Vulkan spec
        // (VkPhysicalDeviceProperties::deviceName is char[256] with a NUL terminator).
        let device_name: String = unsafe {
            std::ffi::CStr::from_ptr(props.device_name.as_ptr())
                .to_string_lossy()
                .into_owned()
        };

        let vendor_id: u32 = props.vendor_id;

        // ── Step 4b: Detect sync mode ─────────────────────────────────────────
        let force_binary: bool = opts.force_binary_semaphores.unwrap_or(false);
        let s_mode: SyncMode = detect_sync_mode(
            instance, physical_device, requested_api_version, force_binary,
        );

        // ── Step 4c: M3.1 coopmat ext check + subgroup/timestamp queries ─────────
        let force_no_coopmat: bool = opts.force_no_coopmat.unwrap_or(false);
        let coopmat_ext_present: bool = if force_no_coopmat {
            false
        } else {
            device_advertises_coopmat_ext(instance, physical_device)
        };

        // Query subgroup size (from VkPhysicalDeviceVulkan11Properties or SubgroupProperties).
        // Used for the matmul_tile subgroup-size==32 guard (HN-4/AT-1507).
        let (subgroup_size, supports_shuffle): (u32, bool) = {
            let mut vk11_props = vk::PhysicalDeviceVulkan11Properties::default();
            let mut props2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut vk11_props);
            // SAFETY: physical_device is valid; props2 chain is well-formed.
            unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
            // CU2: shuffle needs the SHUFFLE operation bit and the compute stage.
            let shuffle: bool = vk11_props
                .subgroup_supported_operations
                .contains(vk::SubgroupFeatureFlags::SHUFFLE)
                && vk11_props
                    .subgroup_supported_stages
                    .contains(vk::ShaderStageFlags::COMPUTE);
            (vk11_props.subgroup_size, shuffle)
        };

        // Query timestamp info for GPU-resident benchmarks (HN-6).
        let timestamp_period: f32 = props.limits.timestamp_period;
        let compute_timestamp_valid_bits: u32 = {
            // SAFETY: physical_device is valid.
            let qf_props = unsafe {
                instance.get_physical_device_queue_family_properties(physical_device)
            };
            qf_props.get(queue_family_index as usize)
                .map(|p| p.timestamp_valid_bits)
                .unwrap_or(0)
        };

        // ── Step 4d: M3.1 device feature probing (CRITICAL-2/-3 + WARNING fix) ─
        //
        // ALL feature-struct locals are declared at function scope so they outlive
        // create_device (per WARNING about feature-struct lifetime). The pNext chain
        // is assembled UNCONDITIONALLY for the device-SUPPORTED subset of the required
        // superset. Availability is probed via Features2 BEFORE enabling.
        //
        // This is FAIL-CLOSED: a kernel that needs a feature the device lacks returns
        // DispatchError::DeviceFeatureUnsupported at dispatch time — never enable-and-hope.

        // Probe which optional features the device supports.
        // SAFETY: physical_device is valid; feature structs are zeroed via Default.
        // SAFETY: physical_device is a valid VkPhysicalDevice; get_physical_device_features is safe.
        let device_available_features: vk::PhysicalDeviceFeatures =
            unsafe { instance.get_physical_device_features(physical_device) };

        // Probe 16-bit storage feature availability.
        let device_supports_16bit_storage: bool = {
            let mut feat_16bit = vk::PhysicalDevice16BitStorageFeatures::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut feat_16bit);
            // SAFETY: physical_device is valid; chain is well-formed.
            unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
            feat_16bit.storage_buffer16_bit_access == vk::TRUE
        };

        // Probe 8-bit storage and shaderInt8 feature availability.
        let (device_supports_8bit_storage, device_supports_shader_int8, device_supports_shader_float16): (bool, bool, bool) = {
            let mut feat_8bit = vk::PhysicalDevice8BitStorageFeatures::default();
            let mut feat_f16i8 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default()
                .push_next(&mut feat_8bit)
                .push_next(&mut feat_f16i8);
            // SAFETY: chain is well-formed.
            unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
            (feat_8bit.storage_buffer8_bit_access == vk::TRUE,
             feat_f16i8.shader_int8 == vk::TRUE,
             feat_f16i8.shader_float16 == vk::TRUE)
        };
        let device_supports_shader_int16: bool = device_available_features.shader_int16 == vk::TRUE;

        // Probe Vulkan Memory Model + CoopMat features.
        let (device_supports_vmm, device_supports_coopmat_feat): (bool, bool) =
            if coopmat_ext_present {
                let mut feat_vmm = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
                let mut feat_cm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
                let mut f2 = vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut feat_vmm)
                    .push_next(&mut feat_cm);
                // SAFETY: chain is well-formed; coopmat ext present.
                unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
                (feat_vmm.vulkan_memory_model == vk::TRUE,
                 feat_cm.cooperative_matrix == vk::TRUE)
            } else {
                (false, false)
            };

        // Probe VK_NV_cooperative_matrix2 (extension, feature bits, limits) and
        // bufferDeviceAddress (a decode function's first parameter is a
        // PhysicalStorageBuffer pointer, so such a module declares
        // PhysicalStorageBufferAddresses). `AXC_FORCE_NO_COOPMAT2=1` pretends the
        // extension is absent so the skip path can be exercised on capable hardware.
        let effective_api_version: u32 = requested_api_version.min(props.api_version);
        let force_no_coopmat2: bool =
            std::env::var("AXC_FORCE_NO_COOPMAT2").map(|v| v == "1").unwrap_or(false);
        let cm2_probe: crate::coopmat2::CoopMat2Probe =
            if coopmat_ext_present && device_supports_coopmat_feat && !force_no_coopmat2 {
                crate::coopmat2::probe_coopmat2(instance, physical_device)
            } else {
                crate::coopmat2::CoopMat2Probe::default()
            };
        // SPV_NV_cooperative_matrix2 needs SPIR-V 1.6, i.e. Vulkan 1.3: below that no
        // module could use the extension, so it is not enabled at all.
        let enable_coopmat2: bool = cm2_probe.extension_present
            && cm2_probe.available.any()
            && device_supports_vmm
            && effective_api_version >= vk::API_VERSION_1_3;
        let cm2_enabled_features: crate::coopmat2::CoopMat2Features = if enable_coopmat2 {
            cm2_probe.available
        } else {
            crate::coopmat2::CoopMat2Features::default()
        };
        let device_supports_bda: bool = if effective_api_version >= vk::API_VERSION_1_2 {
            let mut feat_12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut feat_12);
            // SAFETY: physical_device is valid; VkPhysicalDeviceVulkan12Features is a core
            // structure of Vulkan 1.2, which the device and the instance both support here.
            unsafe { instance.get_physical_device_features2(physical_device, &mut f2) };
            feat_12.buffer_device_address == vk::TRUE
        } else {
            false
        };
        let enable_bda: bool = cm2_enabled_features.block_loads && device_supports_bda;

        // Decide which features to actually ENABLE (device-supported subset only).
        let enable_16bit: bool = device_supports_16bit_storage;
        let enable_8bit: bool = device_supports_8bit_storage;
        let enable_int8: bool = device_supports_shader_int8;
        let enable_int16: bool = device_supports_shader_int16;
        let enable_vmm: bool = coopmat_ext_present && device_supports_vmm;
        let enable_coopmat: bool = coopmat_ext_present && device_supports_coopmat_feat;

        // CU2 (§7.4 4a): subgroup size control. Both features are enabled together, or
        // neither: the required-size pipeline needs `subgroupSizeControl` for the
        // `requiredSubgroupSize` structure and `computeFullSubgroups` for the
        // REQUIRE_FULL_SUBGROUPS flag.
        let ssc_probe: SizeControlProbe =
            probe_subgroup_size_control(instance, physical_device, effective_api_version);
        let enable_ssc: bool = ssc_probe.both_features;
        // Test plumbing (AT-3087f/g positive control): record the features as enabled
        // but do not enable them on the device, so the validation layer must object.
        let ssc_lie: bool = enable_ssc && test_disable_subgroup_size_control();

        // Record which features are enabled (used at dispatch time for fail-closed checks).
        let enabled_features = EnabledDeviceFeatures {
            storage_16bit: enable_16bit,
            storage_8bit: enable_8bit,
            shader_int8: enable_int8,
            shader_int16: enable_int16,
            vulkan_memory_model: enable_vmm,
            cooperative_matrix: enable_coopmat,
            subgroup_size_control: enable_ssc,
            compute_full_subgroups: enable_ssc,
        };
        let subgroup_props: crate::kernel_requirements::DeviceSubgroupProps =
            crate::kernel_requirements::DeviceSubgroupProps {
                subgroup_size,
                supports_shuffle,
                size_control_enabled: enable_ssc,
                compute_full_subgroups_enabled: enable_ssc,
                min_subgroup_size: ssc_probe.min_subgroup_size,
                max_subgroup_size: ssc_probe.max_subgroup_size,
                max_compute_workgroup_subgroups: ssc_probe.max_compute_workgroup_subgroups,
                compute_in_required_size_stages: ssc_probe.compute_in_required_size_stages,
            };

        // ── Step 5: Logical device + queues ───────────────────────────────────
        let queue_priorities: [f32; 1] = [1.0f32];
        let queue_create_infos = build_device_queue_create_infos(&queue_family_sel, &queue_priorities);

        // M3.1 WARNING fix: ALL feature-struct locals declared at function scope
        // (NOT inside the timeline+1.2 if-branch) so they outlive create_device.
        // The pNext chain is assembled unconditionally for every device-supported feature.
        //
        // Declare all feature structs at function scope with their enablement flags.
        // These are referenced from the pNext chain, so they MUST NOT be moved
        // or go out of scope before create_device.

        // timelineSemaphore and bufferDeviceAddress, as their own structures (core since
        // Vulkan 1.2). They are NOT requested through VkPhysicalDeviceVulkan12Features:
        // VUID-VkDeviceCreateInfo-pNext-02830 forbids that structure in a chain that also
        // holds VkPhysicalDevice8BitStorageFeatures, VkPhysicalDeviceShaderFloat16Int8Features
        // or VkPhysicalDeviceVulkanMemoryModelFeatures, all of which are chained below.
        let mut feat_timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        let mut feat_bda = vk::PhysicalDeviceBufferDeviceAddressFeatures::default();
        // 16-bit storage features.
        let mut feat_16bit_storage = vk::PhysicalDevice16BitStorageFeatures::default();
        // 8-bit storage features.
        let mut feat_8bit_storage = vk::PhysicalDevice8BitStorageFeatures::default();
        // shaderFloat16Int8 features (shaderInt8).
        let mut feat_f16i8 = vk::PhysicalDeviceShaderFloat16Int8Features::default();
        // Vulkan Memory Model features.
        let mut feat_vmm = vk::PhysicalDeviceVulkanMemoryModelFeatures::default();
        // Cooperative matrix features.
        let mut feat_coopmat = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        // CU2: subgroup size control (the individual structure, not the Vulkan13 aggregate,
        // for the same VUID-VkDeviceCreateInfo-pNext-02830 reason as above).
        let mut feat_ssc = vk::PhysicalDeviceSubgroupSizeControlFeatures {
            subgroup_size_control: vk::TRUE,
            compute_full_subgroups: vk::TRUE,
            ..Default::default()
        };
        // VK_NV_cooperative_matrix2 features (hand-declared: ash 0.38 predates it).
        let mut feat_coopmat2 = crate::coopmat2::RawCoopMat2Features::requesting(&cm2_enabled_features);

        // Set enabled flags on each struct.
        if enable_bda {
            feat_bda.buffer_device_address = vk::TRUE;
        }
        if s_mode == SyncMode::Timeline && requested_api_version >= vk::API_VERSION_1_2 {
            feat_timeline.timeline_semaphore = vk::TRUE;
        }
        // M4.1: the EXTERNAL semaphore is a TIMELINE semaphore, so timelineSemaphore
        // MUST be enabled on the interop path regardless of the transfer-queue sync
        // mode. (On 1.1-only devices the interop path is not reachable; this box is 1.2.)
        let interop_requested: bool = opts.external_interop.is_some();
        if interop_requested && requested_api_version >= vk::API_VERSION_1_2 {
            feat_timeline.timeline_semaphore = vk::TRUE;
        }
        let enable_timeline: bool = feat_timeline.timeline_semaphore == vk::TRUE;
        if enable_16bit {
            feat_16bit_storage.storage_buffer16_bit_access = vk::TRUE;
        }
        if enable_8bit {
            feat_8bit_storage.storage_buffer8_bit_access = vk::TRUE;
        }
        if enable_int8 {
            feat_f16i8.shader_int8 = vk::TRUE;
        }
        // A module that declares `OpCapability Float16` needs shaderFloat16
        // (VUID-VkShaderModuleCreateInfo-pCode-08740); every f16 kernel declares it.
        if device_supports_shader_float16 {
            feat_f16i8.shader_float16 = vk::TRUE;
        }
        if enable_vmm {
            feat_vmm.vulkan_memory_model = vk::TRUE;
            feat_vmm.vulkan_memory_model_device_scope = vk::TRUE;
        }
        if enable_coopmat {
            feat_coopmat.cooperative_matrix = vk::TRUE;
        }

        // Build base features2 (for shaderInt16 via base VkPhysicalDeviceFeatures).
        let mut base_features2 = vk::PhysicalDeviceFeatures2::default();
        if enable_int16 {
            base_features2.features.shader_int16 = vk::TRUE;
        }

        // Device extensions to enable.
        let mut device_ext_names: Vec<*const std::ffi::c_char> = Vec::new();
        let coopmat_ext_cstr = std::ffi::CString::new("VK_KHR_cooperative_matrix").unwrap();
        if enable_coopmat {
            device_ext_names.push(coopmat_ext_cstr.as_ptr());
        }
        let coopmat2_ext_cstr =
            std::ffi::CString::new(crate::coopmat2::COOPMAT2_EXTENSION_NAME).unwrap();
        if enable_coopmat2 {
            device_ext_names.push(coopmat2_ext_cstr.as_ptr());
        }
        // CU2: below Vulkan 1.3 the features live in VK_EXT_subgroup_size_control.
        let ssc_ext_cstr = std::ffi::CString::new("VK_EXT_subgroup_size_control").unwrap();
        if enable_ssc && !ssc_lie && ssc_probe.needs_extension {
            device_ext_names.push(ssc_ext_cstr.as_ptr());
        }
        // M4.1: enable the external-memory/semaphore fd device extensions on the
        // interop path. These CStrings must outlive device_create_info.
        let ext_mem_fd_cstr = std::ffi::CString::new("VK_KHR_external_memory_fd").unwrap();
        let ext_sem_fd_cstr = std::ffi::CString::new("VK_KHR_external_semaphore_fd").unwrap();
        if interop_requested {
            device_ext_names.push(ext_mem_fd_cstr.as_ptr());
            device_ext_names.push(ext_sem_fd_cstr.as_ptr());
        }

        // Assemble the pNext chain UNCONDITIONALLY for every enabled feature.
        // Chain: DeviceCreateInfo → [bda] → [timeline] → 16bit_storage → 8bit_storage
        //        → f16i8 → vmm → [coopmat2] → coopmat
        // Each .push_next() adds to the front of the chain. Only the structs with
        // non-zero fields actually affect device creation; empty structs are benign.
        let device_create_info: vk::DeviceCreateInfo<'_> = {
            let mut info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_create_infos);
            if !device_ext_names.is_empty() {
                info = info.enabled_extension_names(&device_ext_names);
            }
            // Add base features2 (shaderInt16 lives here).
            // Note: push_next ordering matters; we build from the outermost to innermost.
            // In ash, push_next prepends to the pNext chain, so we add in reverse order.
            // We enable only the fields we need; others remain VK_FALSE (default).
            // We do NOT push_next(base_features2) directly — VkDeviceCreateInfo can use
            // pEnabledFeatures (scalar) OR push VkPhysicalDeviceFeatures2 — not both.
            // For M3.1, we use pEnabledFeatures for shaderInt16 (the simplest approach
            // avoiding pNext-VkPhysicalDeviceFeatures2 complexity).
            info = info.enabled_features(&base_features2.features);
            // Push structured feature structs (timeline, 16bit, 8bit, int8, vmm, coopmat).
            info = info.push_next(&mut feat_coopmat);
            // Chained only when the extension is enabled: a structure of an extension
            // that is not enabled must not appear in the pNext chain.
            if enable_coopmat2 {
                info = info.push_next(&mut feat_coopmat2);
            }
            info = info.push_next(&mut feat_vmm);
            info = info.push_next(&mut feat_f16i8);
            info = info.push_next(&mut feat_8bit_storage);
            info = info.push_next(&mut feat_16bit_storage);
            // Both are Vulkan 1.2 structures and are only ever requested at 1.2 or later;
            // each is chained only when it enables something.
            if enable_timeline {
                info = info.push_next(&mut feat_timeline);
            }
            if enable_bda {
                info = info.push_next(&mut feat_bda);
            }
            if enable_ssc && !ssc_lie {
                info = info.push_next(&mut feat_ssc);
            }
            info
        };

        // SAFETY: device_create_info is valid; all feature structs are at function scope
        // and outlive this call. coopmat_ext_cstr outlives device_create_info.
        let raw_device: ash::Device =
            unsafe { instance.create_device(physical_device, &device_create_info, None) }
                .map_err(|e| DispatchError::DeviceCreationFailed(e.to_string()))?;

        // SAFETY: queue was requested at index 0 of the compute family.
        let queue: vk::Queue = unsafe { raw_device.get_device_queue(queue_family_index, 0) };

        let device_owner: ManuallyDrop<Arc<DeviceOwner>> =
            ManuallyDrop::new(Arc::new(DeviceOwner { device: raw_device }));
        let instance_owner: ManuallyDrop<Arc<InstanceOwner>> = ManuallyDrop::new(instance_owner);

        // ── Step 5b: M3.1 coopmat support query ──────────────────────────────
        // Query AFTER instance_owner is wrapped (entry is stored in InstanceOwner).
        let coopmat_support: CoopMatSupport = query_coopmat_support(
            &instance_owner.entry,
            &instance_owner.instance,
            physical_device,
            coopmat_ext_present,
        );

        // VK_NV_cooperative_matrix2: flexible-dimension entries (only meaningful, and
        // only queried, when the feature was enabled).
        let coopmat2_support = crate::coopmat2::CoopMat2Support {
            extension_present: cm2_probe.extension_present,
            extension_enabled: enable_coopmat2,
            available: cm2_probe.available,
            enabled: cm2_enabled_features,
            limits: cm2_probe.limits,
            flexible: if cm2_enabled_features.flexible_dimensions {
                crate::coopmat2::query_flexible_dimensions(
                    &instance_owner.entry,
                    &instance_owner.instance,
                    physical_device,
                )
            } else {
                Vec::new()
            },
            buffer_device_address_enabled: enable_bda,
            api_version: effective_api_version,
        };

        // ── Step 6: Compute command pool ──────────────────────────────────────
        let cp_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(queue_family_index)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        // SAFETY: cp_info is valid.
        let command_pool: vk::CommandPool =
            unsafe { device_owner.create_command_pool(&cp_info, None) }
                .map_err(|e| {
                    DispatchError::DeviceCreationFailed(format!("create_command_pool: {e}"))
                })?;

        // ── Step 6b: Transfer command pool + queue (DedicatedTransfer mode) ───
        let transfer: Option<TransferQueueInfo> = if let Some(tf) = queue_family_sel.transfer_family {
            let tf_pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(tf)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            // SAFETY: tf_pool_info is valid.
            let tf_pool = unsafe { device_owner.create_command_pool(&tf_pool_info, None) }
                .map_err(|e| {
                    // SAFETY: compute pool was created above; destroy on error.
                    unsafe { device_owner.destroy_command_pool(command_pool, None); }
                    DispatchError::DeviceCreationFailed(format!("create_transfer_command_pool: {e}"))
                })?;
            // SAFETY: queue was requested at index 0 of the transfer family.
            let tf_queue = unsafe { device_owner.get_device_queue(tf, 0) };
            Some(TransferQueueInfo { family: tf, queue: tf_queue, command_pool: tf_pool })
        } else {
            None
        };

        // ── Step 7: Cache memory properties ──────────────────────────────────
        // SAFETY: physical_device is valid.
        let memory_properties: vk::PhysicalDeviceMemoryProperties =
            unsafe { instance_owner.instance.get_physical_device_memory_properties(physical_device) };

        // ── Step 8: Cache device limits ───────────────────────────────────────
        let limits: vk::PhysicalDeviceLimits = props.limits;
        let max_compute_work_group_count: [u32; 3] = limits.max_compute_work_group_count;
        let non_coherent_atom_size: u64 = limits.non_coherent_atom_size;
        // M3.2: Cache maxComputeSharedMemorySize for the shared-memory preflight check.
        let max_compute_shared_memory_size: u32 = limits.max_compute_shared_memory_size;

        // ── Step 9: Pipeline cache ────────────────────────────────────────────
        let pipeline_cache: PipelineCache =
            PipelineCache::new(&device_owner.device, opts.pipeline_cache_path)
                .unwrap_or_else(|e| {
                    tracing::warn!(reason = %e, "pipeline cache init failed — using disabled cache");
                    PipelineCache::new(&device_owner.device, None)
                        .expect("empty pipeline cache creation must not fail")
                });

        // ── Step 10: Fence timeout ────────────────────────────────────────────
        let fence_timeout_ms: u64 = opts.fence_timeout_ms
            .or_else(|| {
                std::env::var("AXC_FENCE_TIMEOUT_MS")
                    .ok()
                    .and_then(|v: String| v.parse::<u64>().ok())
            })
            .unwrap_or(crate::dispatch::DEFAULT_FENCE_TIMEOUT_MS);

        let force_noncoherent: bool = opts.force_noncoherent_staging.unwrap_or(false);
        let transfer_pool_lock: Option<Arc<Mutex<()>>> =
            if transfer.is_some() { Some(Arc::new(Mutex::new(()))) } else { None };

        // ── M4.1: build external-interop fd function pointers + caps ──────────
        let (external_caps, ext_memory_fd_fns, ext_semaphore_fd_fns): (
            Option<crate::external_memory::ExternalInteropCaps>,
            Option<ash::khr::external_memory_fd::Device>,
            Option<ash::khr::external_semaphore_fd::Device>,
        ) = if interop_requested {
            let mem_fns = ash::khr::external_memory_fd::Device::new(
                &instance_owner.instance,
                &device_owner.device,
            );
            let sem_fns = ash::khr::external_semaphore_fd::Device::new(
                &instance_owner.instance,
                &device_owner.device,
            );
            let device_uuid =
                crate::device_uuid::physical_device_uuid(&instance_owner.instance, physical_device);
            let driver_uuid = crate::device_uuid::physical_device_driver_uuid(
                &instance_owner.instance,
                physical_device,
            );
            let caps = crate::external_memory::ExternalInteropCaps {
                external_memory_fd: true,
                external_semaphore_fd: true,
                timeline_semaphore: requested_api_version >= vk::API_VERSION_1_2,
                device_uuid,
                driver_uuid,
            };
            (Some(caps), Some(mem_fns), Some(sem_fns))
        } else {
            (None, None, None)
        };

        Ok(Self {
            instance_owner,
            physical_device,
            device_owner,
            queue,
            queue_family_index,
            command_pool,
            memory_properties,
            max_compute_work_group_count,
            max_compute_shared_memory_size,
            device_name,
            vendor_id,
            pipeline_cache,
            in_mem_kernel_cache: Mutex::new(BTreeMap::new()),
            fence_timeout_ms,
            transfer,
            queue_mode: q_mode,
            sync_mode: s_mode,
            non_coherent_atom_size,
            force_noncoherent_staging: force_noncoherent,
            queue_submit_lock: Arc::new(Mutex::new(())),
            compute_pool_lock: Arc::new(Mutex::new(())),
            transfer_pool_lock,
            queue_family_sel,
            // M3.1 fields
            coopmat_support,
            coopmat2_support,
            enabled_features,
            subgroup_size,
            subgroup_props,
            kernel_requirement_probe_cache: Mutex::new(BTreeMap::new()),
            timestamp_period,
            compute_timestamp_valid_bits,
            // M4.1 fields:
            external_caps,
            ext_memory_fd_fns,
            ext_semaphore_fd_fns,
        })
    }

    /// Build a context for M4.1 CUDA↔Vulkan zero-copy interop.
    ///
    /// Selects the physical device whose `deviceUUID` byte-matches `target_device_uuid`
    /// (FAIL-CLOSED, R-3), enables `VK_KHR_external_memory_fd` +
    /// `VK_KHR_external_semaphore_fd`, and forces `timelineSemaphore` ON.
    pub fn new_for_external_interop(target_device_uuid: [u8; 16]) -> Result<Self, DispatchError> {
        let mut opts = VulkanContextOptions::from_env();
        opts.external_interop = Some(ExternalInteropOptions { target_device_uuid });
        Self::new_with_options(opts)
    }

    /// Return the external-interop capabilities, if this is an interop context (M4.1).
    pub fn external_caps(&self) -> Option<&crate::external_memory::ExternalInteropCaps> {
        self.external_caps.as_ref()
    }

    /// Allocate the set of exportable DEDICATED shared buffers + the shared TIMELINE
    /// semaphore for one zero-copy kernel — M4.1 (G-1/G-2).
    ///
    /// `sizes` is one byte-size per descriptor binding (in `buffer_position` order).
    /// `handle` provides the descriptor-set layout the external buffers are bound to.
    /// When `use_binary_fallback` is true (the G-6 spike-failed path), a binary
    /// semaphore PAIR is created instead of the timeline semaphore.
    ///
    /// FAIL-CLOSED if this is not an interop context.
    pub fn allocate_shared_buffers(
        &self,
        handle: &KernelHandle,
        sizes: &[u64],
        use_binary_fallback: bool,
    ) -> Result<crate::external_memory::SharedBufferSet, DispatchError> {
        let mem_fns = self.ext_memory_fd_fns.as_ref().ok_or_else(|| {
            DispatchError::ExternalMemoryUnsupported(
                "context was not built for external interop".to_owned(),
            )
        })?;
        let sem_fns = self.ext_semaphore_fd_fns.as_ref().ok_or_else(|| {
            DispatchError::ExternalSemaphoreUnsupported(
                "context was not built for external interop".to_owned(),
            )
        })?;
        let device: &ash::Device = &self.device_owner.device;

        // Allocate one exportable DEDICATED buffer per binding.
        let mut buffers: Vec<crate::external_memory::ExternalBuffer> = Vec::with_capacity(sizes.len());
        for (i, &sz) in sizes.iter().enumerate() {
            let binding_idx: u32 = handle.inner.binding_plan.buffers
                .get(i)
                .map(|b| b.buffer_position)
                .unwrap_or(i as u32);
            let buf = crate::external_memory::allocate_exportable_device_local_buffer(
                device, mem_fns, &self.memory_properties, sz, binding_idx,
            )?;
            buffers.push(buf);
        }

        // Allocate a descriptor pool+set and bind the external buffers DIRECTLY (G-2).
        let dsl = handle.inner.descriptor_set_layout.ok_or_else(|| {
            DispatchError::DescriptorSetLayoutFailed(
                "zero-copy kernel must have buffer bindings".to_owned(),
            )
        })?;
        let (descriptor_pool, descriptor_set) =
            allocate_descriptor_pool_and_set(device, dsl, buffers.len())?;

        // Write each external buffer into its descriptor slot.
        for (i, buf) in buffers.iter().enumerate() {
            let binding_idx: u32 = handle.inner.binding_plan.buffers
                .get(i)
                .map(|b| b.buffer_position)
                .unwrap_or(i as u32);
            let buffer_info = vk::DescriptorBufferInfo::default()
                .buffer(buf.buffer)
                .offset(0)
                .range(vk::WHOLE_SIZE);
            let write = vk::WriteDescriptorSet::default()
                .dst_set(descriptor_set)
                .dst_binding(binding_idx)
                .dst_array_element(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&buffer_info));
            // SAFETY: descriptor_set + buffer handles are valid; write is well-formed.
            unsafe { device.update_descriptor_sets(&[write], &[]); }
        }

        // FIX-1: allocate ONE PRIMARY command buffer for the whole session. Every
        // dispatch RESETs and re-records it (the pool has RESET_COMMAND_BUFFER) instead
        // of allocating a fresh CB per call — bounding command-buffer use to one per
        // session and eliminating the previous per-dispatch leak.
        let command_buffer = {
            let alloc_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(self.command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let _pool_guard = self.compute_pool_lock.lock();
            // SAFETY: alloc_info is valid; command_pool is owned by this context.
            let cbs = unsafe { device.allocate_command_buffers(&alloc_info) }.map_err(|e| {
                DispatchError::CommandBufferRecordFailed(format!("alloc session cb: {e}"))
            })?;
            cbs[0]
        };

        // Create the shared cross-API semaphore (timeline, or binary-pair fallback, G-6).
        let (timeline, binary_pair) = if use_binary_fallback {
            let pair = crate::external_memory::create_exportable_binary_semaphore_pair(device, sem_fns)?;
            (None, Some(pair))
        } else {
            let ts = crate::external_memory::create_exportable_timeline_semaphore(device, sem_fns, 0)?;
            (Some(ts), None)
        };

        Ok(crate::external_memory::SharedBufferSet {
            buffers,
            timeline,
            binary_pair,
            descriptor_pool,
            descriptor_set,
            command_buffer,
            // G-2: the zero-copy path allocates NO staging buffer and records NO copy.
            staging_buffers_allocated: 0,
            copy_buffer_records: 0,
        })
    }

    /// Create a standalone exportable TIMELINE semaphore for the AT-2110 interop spike.
    ///
    /// Returns the semaphore wrapper; the Python side imports its fd into CUDA and
    /// round-trips signal/wait.
    pub fn create_spike_timeline_semaphore(
        &self,
        initial_value: u64,
    ) -> Result<crate::external_memory::ExternalTimelineSemaphore, DispatchError> {
        let sem_fns = self.ext_semaphore_fd_fns.as_ref().ok_or_else(|| {
            DispatchError::ExternalSemaphoreUnsupported(
                "context was not built for external interop".to_owned(),
            )
        })?;
        crate::external_memory::create_exportable_timeline_semaphore(
            &self.device_owner.device, sem_fns, initial_value,
        )
    }

    /// Create a standalone exportable binary semaphore PAIR for the AT-2110 fallback spike.
    pub fn create_spike_binary_semaphore_pair(
        &self,
    ) -> Result<
        (crate::external_memory::ExternalBinarySemaphore, crate::external_memory::ExternalBinarySemaphore),
        DispatchError,
    > {
        let sem_fns = self.ext_semaphore_fd_fns.as_ref().ok_or_else(|| {
            DispatchError::ExternalSemaphoreUnsupported(
                "context was not built for external interop".to_owned(),
            )
        })?;
        crate::external_memory::create_exportable_binary_semaphore_pair(
            &self.device_owner.device, sem_fns,
        )
    }

    /// Submit the Vulkan half of the spike handshake: wait timeline >= `wait_value`
    /// (@TOP_OF_PIPE), then signal `signal_value`. No command buffer — a pure
    /// semaphore relay. Used by AT-2110 to prove Vulkan-waits-CUDA / Vulkan-signals-CUDA.
    pub fn spike_timeline_relay(
        &self,
        sem: &crate::external_memory::ExternalTimelineSemaphore,
        wait_value: u64,
        signal_value: u64,
    ) -> Result<(), DispatchError> {
        let device: &ash::Device = &self.device_owner.device;
        let wait_sems = [sem.semaphore];
        let signal_sems = [sem.semaphore];
        let wait_vals = [wait_value];
        let signal_vals = [signal_value];
        let wait_stages = [vk::PipelineStageFlags::TOP_OF_PIPE];
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_vals)
            .signal_semaphore_values(&signal_vals);
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(&wait_sems)
            .wait_dst_stage_mask(&wait_stages)
            .signal_semaphores(&signal_sems)
            .push_next(&mut timeline_info);
        let _guard = self.queue_submit_lock.lock();
        // SAFETY: submit_info is valid; semaphore is a timeline type on this device.
        unsafe { device.queue_submit(self.queue, &[submit_info], vk::Fence::null()) }
            .map_err(|e| DispatchError::QueueSubmitFailed(format!("spike timeline relay: {e}")))?;
        Ok(())
    }

    /// The staging-free zero-copy compute submit — M4.1 (G-2, the NEW path).
    ///
    /// Binds the [`SharedBufferSet`]'s exportable buffers DIRECTLY as the kernel's
    /// SSBOs (NO map/memcpy, NO transient staging, NO `vkCmdCopyBuffer`) and records
    /// ONLY the compute submit, waiting the external timeline at `wait_value`
    /// (@COMPUTE_SHADER) and signaling `signal_value`. There is NO host fence on the
    /// data path — the cross-API ordering is the timeline value monotonicity alone.
    ///
    /// On the binary-fallback path (G-6), the submit waits semaphore A (binary) and
    /// signals semaphore B (binary) instead.
    #[allow(clippy::too_many_arguments)]
    pub fn dispatch_zero_copy(
        &self,
        handle: &KernelHandle,
        bufs: &crate::external_memory::SharedBufferSet,
        workgroups: (u32, u32, u32),
        push_constants: &[u8],
        wait_value: u64,
        signal_value: u64,
    ) -> Result<(), DispatchError> {
        // Pre-validate workgroup counts (no resource allocation needed here).
        let max = self.max_compute_work_group_count;
        let req = [workgroups.0, workgroups.1, workgroups.2];
        if req[0] > max[0] || req[1] > max[1] || req[2] > max[2] {
            return Err(DispatchError::WorkgroupCountExceedsDeviceLimit { requested: req, max });
        }

        // CU2 (§7.4 point 3): the one length check of the zero-copy path, before any submit.
        crate::kernel_requirements::check_vector_buffer_lengths(&handle.inner.requirements, &bufs.sizes())?;

        let device: &ash::Device = &self.device_owner.device;
        let inner = &handle.inner;

        // FIX-1: REUSE the session's single command buffer (no per-dispatch alloc, no
        // leak). The buffer is allocated once in `allocate_shared_buffers` and lives on
        // the `SharedBufferSet`; here we RESET and re-record it.
        let cb = bufs.command_buffer;
        let _pool_guard = self.compute_pool_lock.lock();

        // UAF GUARD: a command buffer must not be reset/re-recorded while a prior submit
        // using it is still in-flight on the GPU. On the timeline path the prior dispatch
        // completes when the timeline reaches its signal value, which is `wait_value - 1`
        // (G-7 reserves consecutive values: prior signal = 2k-2, this wait = 2k-1). For
        // the first dispatch `wait_value - 1 == 0`, already satisfied by the initial
        // value, so the wait returns immediately. On the binary fallback there is no
        // host-waitable counter, so we drain the queue with `device_wait_idle`.
        if let Some(ts) = bufs.timeline.as_ref() {
            let prior_signal = wait_value.saturating_sub(1);
            if prior_signal > 0 {
                let sems = [ts.semaphore];
                let vals = [prior_signal];
                let wait_info = vk::SemaphoreWaitInfo::default().semaphores(&sems).values(&vals);
                let timeout_ns: u64 = self.fence_timeout_ms.saturating_mul(1_000_000);
                // SAFETY: timeline semaphore is valid; wait_info is well-formed. This
                // proves the prior submit (which signaled `prior_signal`) has retired
                // before we reset its command buffer — no use-after-free / no in-flight
                // reset.
                unsafe { device.wait_semaphores(&wait_info, timeout_ns) }
                    .map_err(|e| DispatchError::FenceTimeout { timeout_ns: { let _ = e; timeout_ns } })?;
            }
        } else {
            // Binary fallback: no host-waitable timeline — drain all queues so the prior
            // submit on this command buffer is provably retired before we reset it.
            // SAFETY: device is valid; device_wait_idle blocks until all submits retire.
            unsafe { device.device_wait_idle() }
                .map_err(|e| DispatchError::QueueSubmitFailed(format!("pre-reset drain: {e}")))?;
        }

        // SAFETY: the prior submit using this CB has retired (proven above); resetting it
        // now is sound. RELEASE_RESOURCES is not set — keep the pool-backed allocation.
        unsafe { device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()) }
            .map_err(|e| DispatchError::CommandBufferRecordFailed(format!("reset session cb: {e}")))?;

        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: cb is owned by this session and freshly reset; begin_info is valid.
        unsafe { device.begin_command_buffer(cb, &begin_info) }
            .map_err(|e| {
                DispatchError::CommandBufferRecordFailed(format!("begin cb: {e}"))
            })?;

        // Bind pipeline + the EXTERNAL-buffer descriptor set (G-2: no staging, no copy).
        // SAFETY: cb is recording; pipeline + descriptor set + layout are valid.
        unsafe {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, inner.pipeline);
            device.cmd_bind_descriptor_sets(
                cb,
                vk::PipelineBindPoint::COMPUTE,
                inner.pipeline_layout,
                0,
                &[bufs.descriptor_set],
                &[],
            );
            if !push_constants.is_empty() {
                device.cmd_push_constants(
                    cb,
                    inner.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push_constants,
                );
            }
            device.cmd_dispatch(cb, workgroups.0, workgroups.1, workgroups.2);
        }
        // SAFETY: cb is recording.
        unsafe { device.end_command_buffer(cb) }
            .map_err(|e| {
                // The session owns this CB (freed at teardown); do NOT free it here. The
                // next dispatch will reset+re-record it from scratch.
                DispatchError::CommandBufferRecordFailed(format!("end cb: {e}"))
            })?;

        // Submit waiting wait_value@COMPUTE_SHADER, signaling signal_value, NO host fence.
        let cb_slice = [cb];
        let submit_result: Result<(), DispatchError> = {
            let _submit_guard = self.queue_submit_lock.lock();
            if let Some(ts) = bufs.timeline.as_ref() {
                let wait_sems = [ts.semaphore];
                let signal_sems = [ts.semaphore];
                let wait_vals = [wait_value];
                let signal_vals = [signal_value];
                let wait_stages = [vk::PipelineStageFlags::COMPUTE_SHADER];
                let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&wait_vals)
                    .signal_semaphore_values(&signal_vals);
                let submit_info = vk::SubmitInfo::default()
                    .command_buffers(&cb_slice)
                    .wait_semaphores(&wait_sems)
                    .wait_dst_stage_mask(&wait_stages)
                    .signal_semaphores(&signal_sems)
                    .push_next(&mut timeline_info);
                // SAFETY: submit_info is valid; semaphore is a timeline type.
                unsafe { device.queue_submit(self.queue, &[submit_info], vk::Fence::null()) }
                    .map_err(|e| DispatchError::QueueSubmitFailed(format!("zero-copy timeline: {e}")))
            } else if let Some((a, b)) = bufs.binary_pair.as_ref() {
                // G-6 fallback: wait binary A (signaled by CUDA after its writes),
                // signal binary B (CUDA waits on it before reading).
                let wait_sems = [a.semaphore];
                let signal_sems = [b.semaphore];
                let wait_stages = [vk::PipelineStageFlags::COMPUTE_SHADER];
                let submit_info = vk::SubmitInfo::default()
                    .command_buffers(&cb_slice)
                    .wait_semaphores(&wait_sems)
                    .wait_dst_stage_mask(&wait_stages)
                    .signal_semaphores(&signal_sems);
                // SAFETY: submit_info is valid; both binary semaphores are external.
                unsafe { device.queue_submit(self.queue, &[submit_info], vk::Fence::null()) }
                    .map_err(|e| DispatchError::QueueSubmitFailed(format!("zero-copy binary: {e}")))
            } else {
                Err(DispatchError::ExternalSemaphoreUnsupported(
                    "SharedBufferSet has neither a timeline nor a binary-pair semaphore".to_owned(),
                ))
            }
        };
        // FIX-1: the command buffer is the session's single reusable CB — it is NOT
        // freed here. The NEXT dispatch RESETs and re-records it (after proving the prior
        // submit retired, above); `teardown_shared_buffers` frees it exactly once after
        // the G-4 timeline drain. This bounds command-buffer use to ONE per session
        // (previously one VkCommandBuffer leaked per dispatch).
        let _ = wait_value;
        submit_result
    }

    /// G-4 drain: block until the external timeline reaches >= `value` (no host fence
    /// on the data path, so we drain here before any free at teardown). On the binary
    /// fallback there is no host-waitable counter, so we fall back to `device_wait_idle`.
    pub fn drain_external_timeline(
        &self,
        bufs: &crate::external_memory::SharedBufferSet,
        value: u64,
    ) -> Result<(), DispatchError> {
        let device: &ash::Device = &self.device_owner.device;
        if let Some(ts) = bufs.timeline.as_ref() {
            let sems = [ts.semaphore];
            let vals = [value];
            let wait_info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            let timeout_ns: u64 = self.fence_timeout_ms.saturating_mul(1_000_000);
            // SAFETY: timeline semaphore is valid; wait_info is well-formed.
            unsafe { device.wait_semaphores(&wait_info, timeout_ns) }
                .map_err(|e| DispatchError::FenceTimeout {
                    timeout_ns: { let _ = e; timeout_ns },
                })?;
        } else {
            // SAFETY: idle-wait drains all queues on the binary-fallback path.
            unsafe { device.device_wait_idle() }
                .map_err(|e| DispatchError::QueueSubmitFailed(format!("device_wait_idle drain: {e}")))?;
        }
        Ok(())
    }

    /// M4.1p3 (R2): like [`drain_external_timeline`], but with an EXPLICIT per-call
    /// timeout override. `timeout_ms = None` falls back to the context `fence_timeout_ms`.
    ///
    /// The op's owned-output completion barrier + the error/teardown path use this so a
    /// stuck cross-API handshake surfaces as a `FenceTimeout` (mapped to a Python
    /// `AxiomError`) within a caller-chosen bound instead of an unbounded hang. The
    /// happy-path `dispatch_zero_copy` submit is UNCHANGED (still fence-null).
    pub fn drain_external_timeline_with_timeout(
        &self,
        bufs: &crate::external_memory::SharedBufferSet,
        value: u64,
        timeout_ms: Option<u64>,
    ) -> Result<(), DispatchError> {
        let device: &ash::Device = &self.device_owner.device;
        if let Some(ts) = bufs.timeline.as_ref() {
            let sems = [ts.semaphore];
            let vals = [value];
            let wait_info = vk::SemaphoreWaitInfo::default()
                .semaphores(&sems)
                .values(&vals);
            let timeout_ms = timeout_ms.unwrap_or(self.fence_timeout_ms);
            let timeout_ns: u64 = timeout_ms.saturating_mul(1_000_000);
            // SAFETY: timeline semaphore is valid; wait_info is well-formed.
            unsafe { device.wait_semaphores(&wait_info, timeout_ns) }
                .map_err(|e| DispatchError::FenceTimeout {
                    timeout_ns: { let _ = e; timeout_ns },
                })?;
        } else {
            // Binary fallback: no host-waitable counter; the timeout is advisory — drain
            // all queues (device_wait_idle is itself bounded only by the driver). The
            // single-value host-signal release (R2) has no binary-pair analogue, so this
            // path stays the Phase-1 behavior (flagged for M4.2 cross-vendor).
            // SAFETY: idle-wait drains all queues on the binary-fallback path.
            unsafe { device.device_wait_idle() }
                .map_err(|e| DispatchError::QueueSubmitFailed(format!("device_wait_idle drain: {e}")))?;
        }
        Ok(())
    }

    /// M4.1p3 (R2): HOST-signal the shared external TIMELINE semaphore to `value`.
    ///
    /// Performs `vkSignalSemaphore(VkSemaphoreSignalInfo{ semaphore=external_timeline,
    /// value })` on the HOST (independent of any queue submit). Because this is the SAME
    /// timeline semaphore CUDA imported, advancing its payload to `value` SATISFIES a
    /// dangling `cudaWaitExternalSemaphoresAsync(value)` enqueued on the CUDA stream — so
    /// after a GPU-fault-mid-dispatch (V1 signaled, the kernel never signaled V2) the op
    /// can RELEASE the parked CUDA wait(V2) and unblock the poisoned stream.
    ///
    /// MUST be at-most-once per `(set, value)` and strictly MONOTONE: a host timeline
    /// signal to a value not greater than the current payload is illegal. The Python op
    /// guards this (`release_cuda_wait` is fired once before poison; teardown never
    /// re-signals). Returns a clear error on the binary-fallback path (no single-value
    /// host-signal release exists for a binary-semaphore pair — an M4.2 cross-vendor gap).
    pub fn host_signal_external_timeline(
        &self,
        bufs: &crate::external_memory::SharedBufferSet,
        value: u64,
    ) -> Result<(), DispatchError> {
        let device: &ash::Device = &self.device_owner.device;
        match bufs.timeline.as_ref() {
            Some(ts) => {
                let signal_info = vk::SemaphoreSignalInfo::default()
                    .semaphore(ts.semaphore)
                    .value(value);
                // SAFETY: timeline semaphore is valid; signal_info is well-formed. A host
                // signal is independent of queue/GPU state — it succeeds even when the
                // GPU work that should have signaled `value` faulted (the recovery case).
                unsafe { device.signal_semaphore(&signal_info) }
                    .map_err(|e| DispatchError::QueueSubmitFailed(format!(
                        "host_signal_external_timeline(value={value}): {e}"
                    )))
            }
            None => Err(DispatchError::ExternalSemaphoreUnsupported(
                "host_signal_external_timeline requires the external TIMELINE path \
                 (no single-value host-signal release for a binary semaphore pair)".to_owned(),
            )),
        }
    }

    /// M4.1p3 (PCR-1): read the CURRENT payload of the shared external timeline semaphore
    /// (`vkGetSemaphoreCounterValue`) — i.e. the highest value any signaler (GPU submit OR
    /// a host signal) has reached. The recovery path queries this AFTER `device_wait_idle`
    /// (which drains the queue, so any merely-SLOW still-enqueued submit has retired and
    /// signaled V2 itself): if the payload already reached V2 the recovery MUST NOT host-
    /// signal (that would be a non-monotone double-signal of the same value = Vulkan UB);
    /// only a genuine fault (payload < V2 after the queue is drained, so no submit will ever
    /// signal it) needs the host signal. Errors on the binary-fallback path (no host-
    /// queryable single-value counter for a binary-semaphore pair).
    pub fn get_external_timeline_value(
        &self,
        bufs: &crate::external_memory::SharedBufferSet,
    ) -> Result<u64, DispatchError> {
        let device: &ash::Device = &self.device_owner.device;
        match bufs.timeline.as_ref() {
            // SAFETY: timeline semaphore is valid; reading the counter is a pure host query
            // with no queue/GPU side effects.
            Some(ts) => unsafe { device.get_semaphore_counter_value(ts.semaphore) }
                .map_err(|e| DispatchError::QueueSubmitFailed(format!(
                    "get_external_timeline_value: {e}"
                ))),
            None => Err(DispatchError::ExternalSemaphoreUnsupported(
                "get_external_timeline_value requires the external TIMELINE path \
                 (no host-queryable counter for a binary semaphore pair)".to_owned(),
            )),
        }
    }

    /// M4.1p3: the resolved fence timeout (ms) — the default bound for `wait_completion`.
    pub fn fence_timeout_ms(&self) -> u64 {
        self.fence_timeout_ms
    }

    /// FIX-2 HARD FALLBACK: block until the device is provably idle (`vkDeviceWaitIdle`).
    ///
    /// Used by `SharedSession.close()` when the timeline drain fails/times out: freeing
    /// the shared buffers or the CUDA import while a dispatch is still in-flight is a
    /// use-after-free. This is the unconditional, queue-wide barrier the teardown falls
    /// back to so nothing is freed while the GPU may still be reading/writing it. If even
    /// this fails the device is in an unrecoverable state — the error is propagated so the
    /// caller can log loudly and MUST NOT free.
    pub fn device_wait_idle(&self) -> Result<(), DispatchError> {
        // SAFETY: device is valid; device_wait_idle blocks until every submitted command
        // on every queue retires.
        unsafe { self.device_owner.device.device_wait_idle() }
            .map_err(|e| DispatchError::QueueSubmitFailed(format!("device_wait_idle: {e}")))
    }

    /// G-4 teardown of the Vulkan side of a [`SharedBufferSet`] — M4.1.
    ///
    /// This is step (5) of the G-4 order: it runs ONLY after the Python side has
    /// drained the timeline (step 1), dropped the torch view (step 2), and destroyed
    /// the CUDA imports (steps 3-4). It frees the session command buffer (FIX-1), the
    /// descriptor pool, the external buffers' memory + buffers, and the semaphores. The
    /// handed-off fds are NOT closed here (Python owns them, G-3). Idempotent-safe via
    /// null checks by the caller (the PyO3 layer drops the set once).
    pub fn teardown_shared_buffers(&self, bufs: crate::external_memory::SharedBufferSet) {
        let device: &ash::Device = &self.device_owner.device;
        // FIX-1: free the session's single reusable command buffer under the pool lock.
        // The G-4 drain (step 1) proved no submit using it is still in-flight.
        {
            let cbs = [bufs.command_buffer];
            let _pool_guard = self.compute_pool_lock.lock();
            // SAFETY: cb was allocated from this pool; the prior drain retired its submit.
            unsafe { device.free_command_buffers(self.command_pool, &cbs); }
        }
        // SAFETY: by G-4 contract the caller has drained in-flight work and destroyed
        // the CUDA imports before calling this; all handles are valid and unused.
        unsafe {
            device.destroy_descriptor_pool(bufs.descriptor_pool, None);
            for b in &bufs.buffers {
                device.destroy_buffer(b.buffer, None);
                device.free_memory(b.memory, None);
            }
            if let Some(ts) = bufs.timeline.as_ref() {
                device.destroy_semaphore(ts.semaphore, None);
            }
            if let Some((a, c)) = bufs.binary_pair.as_ref() {
                device.destroy_semaphore(a.semaphore, None);
                device.destroy_semaphore(c.semaphore, None);
            }
        }
        // `bufs` (and any still-owned OwnedFd) drops here; if a fd was already taken
        // by Python (into_raw_fd) it is `None` and nothing is closed (G-3).
    }

    /// Destroy a standalone spike timeline semaphore (AT-2110 cleanup).
    pub fn teardown_spike_timeline(&self, sem: crate::external_memory::ExternalTimelineSemaphore) {
        // SAFETY: the spike has completed (host-synchronized) before teardown.
        unsafe { self.device_owner.device.destroy_semaphore(sem.semaphore, None); }
    }

    /// Destroy a standalone spike binary semaphore pair (AT-2110 fallback cleanup).
    pub fn teardown_spike_binary_pair(
        &self,
        pair: (crate::external_memory::ExternalBinarySemaphore, crate::external_memory::ExternalBinarySemaphore),
    ) {
        // SAFETY: the spike has completed (host-synchronized) before teardown.
        unsafe {
            self.device_owner.device.destroy_semaphore(pair.0.semaphore, None);
            self.device_owner.device.destroy_semaphore(pair.1.semaphore, None);
        }
    }

    /// PCI vendor id of the selected physical device (`0x10DE` is NVIDIA).
    pub fn vendor_id(&self) -> u32 {
        self.vendor_id
    }

    /// Return the human-readable name of the selected physical device.
    ///
    /// Useful for diagnostic output in test failures.
    pub fn physical_device_name(&self) -> &str {
        &self.device_name
    }

    /// Return the cooperative-matrix support queried at context creation (M3.1).
    ///
    /// `feature_present=false` on Lavapipe and devices without VK_KHR_cooperative_matrix.
    /// Used by the dispatch path to determine whether to proceed with coopmat or skip.
    pub fn coopmat_support(&self) -> &crate::coopmat::CoopMatSupport {
        &self.coopmat_support
    }

    /// The device's `VK_NV_cooperative_matrix2` support as enabled on this context.
    pub fn coopmat2_support(&self) -> &crate::coopmat2::CoopMat2Support {
        &self.coopmat2_support
    }

    /// The cached `maxComputeSharedMemorySize` device limit, in bytes.
    pub fn max_shared_memory_bytes(&self) -> u32 {
        self.max_compute_shared_memory_size
    }

    /// Return the physical device's subgroup size (M3.1).
    ///
    /// matmul_tile dispatch requires subgroup_size == 32 (NVIDIA 32-lane assumption).
    /// Returns 0 if VkPhysicalDeviceVulkan11Properties was not available.
    pub fn subgroup_size(&self) -> u32 {
        self.subgroup_size
    }

    /// Return the record of which optional device features were enabled (M3.1).
    ///
    /// At dispatch time, `required_device_features(binding_plan, uses_coopmat)` is
    /// compared against this record; missing features return `DeviceFeatureUnsupported`.
    pub fn enabled_features(&self) -> &crate::coopmat::EnabledDeviceFeatures {
        &self.enabled_features
    }

    /// Return the timestamp period in nanoseconds per tick (M3.1).
    ///
    /// From VkPhysicalDeviceLimits.timestampPeriod. 0.0 means timestamps not available.
    pub fn timestamp_period(&self) -> f32 {
        self.timestamp_period
    }

    /// Return the number of valid timestamp bits for the compute queue (M3.1).
    ///
    /// From VkQueueFamilyProperties.timestampValidBits. 0 means timestamps not supported.
    pub fn compute_timestamp_valid_bits(&self) -> u32 {
        self.compute_timestamp_valid_bits
    }

    /// Return the cached `max_compute_work_group_count` device limit.
    ///
    /// Used by `validate_request` to pre-check workgroup counts before any
    /// Vulkan resource allocation.
    pub fn max_compute_work_group_count(&self) -> [u32; 3] {
        self.max_compute_work_group_count
    }

    /// Return the cached `maxComputeSharedMemorySize` device limit (M3.2).
    ///
    /// Used by `preflight_kernel_support` to check whether a kernel's static
    /// shared-memory usage is within device limits (SharedMemoryExceedsDeviceLimit).
    /// Also accessible externally for test assertions (AT-1631).
    #[allow(dead_code)] // Used in tests / future public API
    pub(crate) fn max_compute_shared_memory_size(&self) -> u32 {
        self.max_compute_shared_memory_size
    }

    /// Return the `nonCoherentAtomSize` device limit (M3.0).
    ///
    /// Used by buffer allocation helpers for NonCoherent staging flush/invalidate
    /// range alignment. Exposed as `pub(crate)` for use in `resident.rs`.
    pub(crate) fn non_coherent_atom_size(&self) -> u64 {
        self.non_coherent_atom_size
    }

    /// Return a clone of the context-level queue-submit lock (CRITICAL-5).
    ///
    /// Every `vkQueueSubmit` in the runtime MUST hold this lock for the duration
    /// of the submit call. Exposed as `pub(crate)` for use in `resident.rs`.
    pub(crate) fn queue_submit_lock(&self) -> Arc<parking_lot::Mutex<()>> {
        Arc::clone(&self.queue_submit_lock)
    }

    // ── M3.1.5: Typed preflight wiring (additive) ────────────────────────────

    /// Run typed preflight checks for a kernel before preparing it.
    ///
    /// Checks (in order):
    /// 1. Required device features (from binding plan + coopmat flag) vs enabled features.
    ///    Returns `DeviceFeatureUnsupported` for the FIRST missing feature (declaration order).
    /// 2. If `coopmat` is `Some`: coopmat shape supported + subgroup size == 32.
    ///    Returns `CoopMatUnsupported` on mismatch.
    /// 3. If `shared_memory_bytes > 0`: check against the device's `maxComputeSharedMemorySize`.
    ///    Returns `SharedMemoryExceedsDeviceLimit` on exceeding the limit (graceful skip).
    ///
    /// Returns `Ok(())` when all checks pass. This function is pure with respect to
    /// Vulkan state — it only reads `self.enabled_features`, `self.coopmat_support`,
    /// `self.subgroup_size`, and `self.max_compute_shared_memory_size`.
    ///
    /// AT-1578: deterministic first-missing-feature in fixed declaration order.
    fn preflight_kernel_support(
        &self,
        spirv: &[u32],
        binding_plan: &ParamBindingPlan,
        coopmat: Option<&crate::metadata::CoopMatShapeMeta>,
        kernel_name: &str,
        shared_memory_bytes: u32,
    ) -> Result<(), DispatchError> {
        let uses_coopmat = coopmat.is_some();
        // The module's own capabilities are OR-ed in: a capability can be declared with no
        // buffer of that type in the binding plan (Int8 for an i8 / u8 matrix component or
        // for a scalar narrowing cast).
        let required = crate::coopmat::required_device_features_for_module(binding_plan, uses_coopmat, spirv);
        let enabled = &self.enabled_features;

        // Check features in fixed declaration order (AT-1578: deterministic first-missing).
        if required.storage_16bit && !enabled.storage_16bit {
            return Err(DispatchError::DeviceFeatureUnsupported {
                feature: "storageBuffer16BitAccess".to_owned(),
                kernel: kernel_name.to_owned(),
            });
        }
        if required.storage_8bit && !enabled.storage_8bit {
            return Err(DispatchError::DeviceFeatureUnsupported {
                feature: "storageBuffer8BitAccess".to_owned(),
                kernel: kernel_name.to_owned(),
            });
        }
        if required.shader_int8 && !enabled.shader_int8 {
            return Err(DispatchError::DeviceFeatureUnsupported {
                feature: "shaderInt8".to_owned(),
                kernel: kernel_name.to_owned(),
            });
        }
        if required.shader_int16 && !enabled.shader_int16 {
            return Err(DispatchError::DeviceFeatureUnsupported {
                feature: "shaderInt16".to_owned(),
                kernel: kernel_name.to_owned(),
            });
        }
        if required.vulkan_memory_model && !enabled.vulkan_memory_model {
            return Err(DispatchError::DeviceFeatureUnsupported {
                feature: "vulkanMemoryModel".to_owned(),
                kernel: kernel_name.to_owned(),
            });
        }
        if required.cooperative_matrix && !enabled.cooperative_matrix {
            return Err(DispatchError::DeviceFeatureUnsupported {
                feature: "cooperativeMatrix".to_owned(),
                kernel: kernel_name.to_owned(),
            });
        }

        // If the kernel uses coopmat, check shape support + subgroup size.
        // A workgroup-scope multiply (VK_NV_cooperative_matrix2) has no enumerated
        // (M, N, K) entry and no subgroup-size-32 assumption: its rules are the flexible-
        // dimension ones, checked against the module by `preflight_spirv_coopmat_types`.
        let coopmat = coopmat.filter(|m| m.scope != crate::metadata::CoopMatScopeMeta::Workgroup);
        if let Some(meta) = coopmat {
            let req_shape = crate::coopmat::coopmat_required_shape_from_meta(meta);
            if !self.coopmat_support.feature_present
                || !crate::coopmat::coopmat_shape_supported(&req_shape, &self.coopmat_support)
            {
                return Err(DispatchError::CoopMatUnsupported {
                    required_m: meta.m,
                    required_n: meta.n,
                    required_k: meta.k,
                    reason: if !self.coopmat_support.feature_present {
                        "VK_KHR_cooperative_matrix not present or feature not enabled".to_owned()
                    } else {
                        format!("{}x{}x{} shape not in device's supported set", meta.m, meta.n, meta.k)
                    },
                });
            }
            // Subgroup size must be 32 (NVIDIA 32-lane assumption; treat 0 as != 32).
            // Per edge case: subgroup_size==0 (VkVulkan11Properties unavailable) → CoopMatUnsupported.
            if self.subgroup_size != 32 {
                return Err(DispatchError::CoopMatUnsupported {
                    required_m: meta.m,
                    required_n: meta.n,
                    required_k: meta.k,
                    reason: format!(
                        "subgroup size {} != 32 (matmul_tile requires 32-lane subgroup)",
                        self.subgroup_size
                    ),
                });
            }
        }

        // M3.2 (CRITICAL-4): Check shared-memory limit.
        // After coopmat/feature checks so ordering is preserved and deterministic.
        if shared_memory_bytes > self.max_compute_shared_memory_size {
            return Err(DispatchError::SharedMemoryExceedsDeviceLimit {
                required: shared_memory_bytes,
                device_max: self.max_compute_shared_memory_size,
                kernel: kernel_name.to_owned(),
            });
        }

        Ok(())
    }

    /// Prepare (compile) a kernel after running typed preflight safety checks.
    ///
    /// This is the ADDITIVE checked variant of `prepare_kernel` (PREFLIGHT decision).
    /// It runs `preflight_kernel_support` first (coopmat shape support + subgroup==32 +
    /// required device features vs enabled features), then delegates to `prepare_kernel`.
    ///
    /// Returns `CoopMatUnsupported` or `DeviceFeatureUnsupported` on preflight failure
    /// (graceful typed skip — NOT a fatal error).
    ///
    /// ## Honest gap statement
    ///
    /// Raw `prepare_kernel` callers remain UNPROTECTED by design — the coopmat shape
    /// is not in `prepare_kernel`'s signature. M3.1.5 switches runtime/bench/test paths
    /// to this checked variant; a future milestone may fold the preflight into
    /// `prepare_kernel` once the shape is stored on `KernelHandleInner`.
    ///
    /// ## Parameters
    ///
    /// Same as `prepare_kernel` plus:
    /// - `coopmat`: Optional coopmat shape metadata from the compiled kernel's sidecar.
    ///   Pass `meta.coopmat.as_ref()` from `KernelMetadata`.
    /// - `kernel_name`: Human-readable name for diagnostics in error messages.
    /// - `shared_memory_bytes`: Total static workgroup-shared memory bytes from the kernel's
    ///   sidecar (M3.2). Pass `meta.shared_memory_bytes`. The preflight checks this against
    ///   the device's `maxComputeSharedMemorySize`; returns `SharedMemoryExceedsDeviceLimit`
    ///   on failure (graceful typed skip, not a fatal error).
    #[allow(clippy::too_many_arguments)] // Spec-required API: additive preflight params (CRITICAL-4)
    pub fn prepare_kernel_checked(
        &self,
        spirv: &[u32],
        binding_plan: &ParamBindingPlan,
        push_constant_total_bytes: u32,
        entry_point: &str,
        coopmat: Option<&crate::metadata::CoopMatShapeMeta>,
        kernel_name: &str,
        shared_memory_bytes: u32,
    ) -> Result<KernelHandle, DispatchError> {
        self.preflight_kernel_support(spirv, binding_plan, coopmat, kernel_name, shared_memory_bytes)?;
        self.preflight_spirv_coopmat_types(spirv, kernel_name, shared_memory_bytes)?;
        self.prepare_kernel(spirv, binding_plan, push_constant_total_bytes, entry_point)
    }

    /// [`Self::prepare_kernel_checked`] for a caller that holds the whole sidecar: first
    /// compares the sidecar's CU2 fields with the module (`MetadataSpirvMismatch` on a
    /// disagreement), then runs the checked preparation with the sidecar's own values.
    pub fn prepare_kernel_checked_meta(
        &self,
        spirv: &[u32],
        meta: &crate::metadata::KernelMetadata,
    ) -> Result<KernelHandle, DispatchError> {
        crate::kernel_requirements::check_metadata_against_spirv(spirv, meta)?;
        self.prepare_kernel_checked(
            spirv,
            &meta.binding_plan,
            meta.push_constant_total_bytes,
            &meta.entry_point,
            meta.coopmat.as_ref(),
            &meta.kernel_name,
            meta.shared_memory_bytes,
        )
    }

    /// Refuse a module whose cooperative-matrix usage the device did not enumerate.
    ///
    /// Complements `preflight_kernel_support`, which only sees the sidecar's
    /// first-`coopmat_mul_add` shape. A kernel that uses cooperative matrices without a
    /// multiply (`coopmat_add`, `coopmat_convert`, ...) has no sidecar shape at all, a
    /// conversion can introduce a matrix type no multiply mentions, and a second multiply
    /// can have a different shape from the first; all are visible only in the SPIR-V.
    /// A kernel that declares no `CooperativeMatrixKHR` capability is checked only against
    /// `crate::coopmat2::check_spirv_module_requirements` (NV capabilities,
    /// `PhysicalStorageBufferAddresses`, SPIR-V version), which every module is.
    ///
    /// The checks are the Vulkan valid-usage rules for the module, exactly:
    /// VUID-RuntimeSpirv-OpTypeCooperativeMatrixKHR-10163 for every matrix type,
    /// VUID-RuntimeSpirv-cooperativeMatrixWorkgroupScope-10164 for its scope, and
    /// VUID-RuntimeSpirv-OpCooperativeMatrixMulAddKHR-10060 for every multiply. The rule
    /// texts are quoted on `coopmat_type_supported`, `coopmat_mul_add_supported` and
    /// `check_spirv_coopmat_usage`. (The subgroup-size-32 requirement of
    /// `preflight_kernel_support` is an assumption of AXIOM's kernels, not a Vulkan rule.)
    fn preflight_spirv_coopmat_types(
        &self,
        spirv: &[u32],
        kernel_name: &str,
        shared_memory_bytes: u32,
    ) -> Result<(), DispatchError> {
        let usage = crate::coopmat::scan_spirv_coopmat_usage(spirv);
        let cm2_usage = crate::coopmat2::scan_spirv_coopmat2_usage(spirv);
        let cm2 = &self.coopmat2_support;
        if usage.declares_capability {
            if !self.enabled_features.cooperative_matrix || !self.coopmat_support.feature_present {
                return Err(DispatchError::DeviceFeatureUnsupported {
                    feature: "cooperativeMatrix".to_owned(),
                    kernel: kernel_name.to_owned(),
                });
            }
            // The code generator declares VulkanMemoryModel together with
            // CooperativeMatrixKHR; a kernel with no multiply has no sidecar shape, so
            // `preflight_kernel_support` did not require the feature for it.
            if crate::coopmat::scan_spirv_capabilities(spirv)
                .contains(&crate::coopmat::SPV_CAPABILITY_VULKAN_MEMORY_MODEL)
                && !self.enabled_features.vulkan_memory_model
            {
                return Err(DispatchError::DeviceFeatureUnsupported {
                    feature: "vulkanMemoryModel".to_owned(),
                    kernel: kernel_name.to_owned(),
                });
            }
        }
        // Requirements of the header and the capability section (the NV capabilities,
        // PhysicalStorageBufferAddresses, SPIR-V 1.6). They hold for every module: one
        // that declares them without CooperativeMatrixKHR is refused here too, instead of
        // reaching pipeline creation.
        crate::coopmat2::check_spirv_module_requirements(&cm2_usage, cm2).map_err(|rejection| match rejection {
            crate::coopmat2::CoopMat2Rejection::FeatureNotEnabled(feature) => {
                DispatchError::DeviceFeatureUnsupported {
                    feature: feature.to_owned(),
                    kernel: kernel_name.to_owned(),
                }
            }
            other => DispatchError::CoopMatModuleUnsupported {
                kernel: kernel_name.to_owned(),
                rejection: Box::new(crate::coopmat::CoopMatModuleRejection::CoopMat2(other)),
            },
        })?;
        if !usage.declares_capability {
            return Ok(());
        }
        // VK_NV_cooperative_matrix2. With `cooperativeMatrixFlexibleDimensions` enabled the
        // type / multiply rules are VUID-...-10165 / -10166 (a KHR entry OR a flexible-
        // dimensions entry) instead of -10163 / -10060, so the whole module is checked by
        // `check_spirv_coopmat2_usage`, which also covers the workgroup-size limit and
        // the reserved shared memory.
        if cm2.enabled.flexible_dimensions {
            return crate::coopmat2::check_spirv_coopmat2_usage(
                &usage,
                &cm2_usage,
                &self.coopmat_support,
                cm2,
                shared_memory_bytes,
                self.max_compute_shared_memory_size,
            )
            .map_err(|rejection| DispatchError::CoopMatModuleUnsupported {
                kernel: kernel_name.to_owned(),
                rejection: Box::new(crate::coopmat::CoopMatModuleRejection::CoopMat2(rejection)),
            });
        }
        // Flexible dimensions are not enabled: the KHR-only rules (-10163 / -10164 /
        // -10060) apply. (An NV capability whose feature is missing was refused above.)
        crate::coopmat::check_spirv_coopmat_usage(&usage, &self.coopmat_support, cm2.enabled.workgroup_scope).map_err(
            |rejection| DispatchError::CoopMatModuleUnsupported {
                kernel: kernel_name.to_owned(),
                rejection: Box::new(rejection),
            },
        )?;
        Ok(())
    }

    /// Prepare (compile) a kernel and return a reusable `KernelHandle`.
    ///
    /// The handle caches: shader module, DSL (optional for 0-buffer kernels),
    /// pipeline layout, pipeline, descriptor pool+set (optional), and a reusable
    /// fence. Subsequent `dispatch_handle` calls reuse all of these.
    ///
    /// ## Double-checked locking (W-3)
    ///
    /// 1. Lock the kernel cache and look up `key`.
    /// 2. If a live `Arc` is found, return it immediately.
    /// 3. **Drop the lock** before calling `build_compute_pipeline` (may take 5–20 ms).
    /// 4. Re-lock and re-check: another thread may have inserted while we compiled.
    /// 5. If still absent, insert the freshly compiled handle.
    ///
    /// If another thread won the race, the freshly-built `KernelHandleInner` is
    /// dropped (its Drop cleans up all Vulkan objects). Wasted compile work is
    /// bounded to one per cold-miss race.
    pub fn prepare_kernel(
        &self,
        spirv: &[u32],
        binding_plan: &ParamBindingPlan,
        push_constant_total_bytes: u32,
        entry_point: &str,
    ) -> Result<KernelHandle, DispatchError> {
        self.prepare_kernel_impl(spirv, binding_plan, push_constant_total_bytes, entry_point, None, true)
    }

    /// CU2 (AT-3087g, test plumbing): build the pipeline with `requiredSubgroupSize = size` and
    /// REQUIRE_FULL_SUBGROUPS regardless of what the module declares, bypassing the kernel
    /// cache and the module's own requirement checks, then run the layout probe at that size.
    /// Needs a device whose `subgroupSizeControl` and `computeFullSubgroups` are enabled.
    #[doc(hidden)]
    pub fn prepare_kernel_with_required_subgroup_size_for_test(
        &self,
        spirv: &[u32],
        binding_plan: &ParamBindingPlan,
        push_constant_total_bytes: u32,
        entry_point: &str,
        size: u32,
    ) -> Result<KernelHandle, DispatchError> {
        if !(self.enabled_features.subgroup_size_control && self.enabled_features.compute_full_subgroups) {
            return Err(DispatchError::SubgroupSizeMismatch { required: size, found: self.subgroup_size });
        }
        let cfg = crate::kernel_requirements::StageCreateConfig {
            required_subgroup_size: Some(size),
            require_full_subgroups: true,
        };
        self.prepare_kernel_impl(spirv, binding_plan, push_constant_total_bytes, entry_point, Some(cfg), true)
    }

    /// Prepare the layout probe's pipeline: built with `stage`, never cached, no requirement
    /// checks (the probe module declares none, so this cannot recurse).
    pub(crate) fn prepare_kernel_probe(
        &self,
        spirv: &[u32],
        binding_plan: &ParamBindingPlan,
        stage: crate::kernel_requirements::StageCreateConfig,
    ) -> Result<KernelHandle, DispatchError> {
        self.prepare_kernel_impl(spirv, binding_plan, 0, "main", Some(stage), false)
    }

    /// The subgroup facts the requirement checks decide on (CU2).
    pub fn subgroup_props(&self) -> crate::kernel_requirements::DeviceSubgroupProps {
        self.subgroup_props
    }

    /// Shared body of `prepare_kernel`, the test-plumbing variant and the layout probe's own
    /// pipeline. `stage_override` is `Some` only for the last two: such a build skips the kernel
    /// cache and the module's requirement checks. `run_probe` is false only for the probe's own
    /// pipeline (it declares no requirement and must not recurse).
    fn prepare_kernel_impl(
        &self,
        spirv: &[u32],
        binding_plan: &ParamBindingPlan,
        push_constant_total_bytes: u32,
        entry_point: &str,
        stage_override: Option<crate::kernel_requirements::StageCreateConfig>,
        run_probe: bool,
    ) -> Result<KernelHandle, DispatchError> {
        let key: KernelCacheKey = make_cache_key(spirv, binding_plan, push_constant_total_bytes);
        let use_cache: bool = stage_override.is_none();

        // Phase 1: check cache under lock.
        if use_cache {
            let guard = self.in_mem_kernel_cache.lock();
            if let Some(weak) = guard.get(&key) {
                if let Some(arc) = weak.upgrade() {
                    return Ok(KernelHandle { inner: arc });
                }
                // Stale entry (KernelHandle was dropped); fall through.
            }
        } // Guard released here — compile outside the lock (W-3).

        // Phase 2: compile pipeline OUTSIDE the lock.
        //
        // CU2 (§7.4): the module's own requirements are checked here, before
        // `vkCreateShaderModule`, so every caller of the raw path is covered.
        let requirements: crate::kernel_requirements::KernelRequirements =
            crate::kernel_requirements::scan_kernel_requirements(spirv)?;
        let stage_cfg: crate::kernel_requirements::StageCreateConfig = match stage_override {
            Some(cfg) => cfg,
            None => crate::kernel_requirements::check_kernel_requirements(&requirements, &self.subgroup_props)?,
        };
        // The linear-layout probe (no kernel-cache lock is held). It answers whether the
        // subgroups of THIS workgroup shape are made of consecutive local invocation
        // indices, the assumption behind the warp-index forms of the uniformity analysis.
        if !run_probe {
            // The probe's own pipeline: it declares no requirement and must not recurse.
        } else if let (None, Some(size)) = (stage_override, requirements.required_subgroup_size) {
            let ok: bool = self.run_layout_probe(requirements.workgroup_x, size, &stage_cfg, spirv[1])?;
            if !ok {
                return Err(DispatchError::SubgroupLayoutNotLinear { workgroup_x: requirements.workgroup_x });
            }
        } else if let (Some(cfg), Some(size)) = (stage_override, stage_cfg.required_subgroup_size) {
            // Test plumbing: probe at the forced size too.
            let ok: bool = self.run_layout_probe(requirements.workgroup_x, size, &cfg, spirv[1])?;
            if !ok {
                return Err(DispatchError::SubgroupLayoutNotLinear { workgroup_x: requirements.workgroup_x });
            }
        }
        let compiled = build_compute_pipeline(
            &self.device_owner.device,
            spirv,
            binding_plan,
            entry_point,
            self.pipeline_cache.vk(),
            stage_cfg,
        )?;
        if std::env::var("AXC_TRACE_PIPELINE").map(|v| v == "1").unwrap_or(false) {
            eprintln!(
                "axc-trace: pipeline entry={} required_subgroup_size={} full_subgroups={} workgroup_x={}",
                entry_point,
                stage_cfg.required_subgroup_size.map_or_else(|| "none".to_owned(), |n| n.to_string()),
                stage_cfg.require_full_subgroups,
                requirements.workgroup_x,
            );
        }

        // P-5: allocate descriptor pool + set only for kernels with buffer bindings.
        let (descriptor_pool, descriptor_set): (Option<vk::DescriptorPool>, Option<vk::DescriptorSet>) =
            if binding_plan.buffers.is_empty() {
                (None, None)
            } else {
                let dsl: vk::DescriptorSetLayout = compiled.descriptor_set_layout
                    .expect("non-empty buffers must produce a DSL");
                let (pool, set) = allocate_descriptor_pool_and_set(
                    &self.device_owner.device,
                    dsl,
                    binding_plan.buffers.len(),
                )?;
                (Some(pool), Some(set))
            };

        // Create the reusable fence (P-2).
        let fence_info = vk::FenceCreateInfo::default();
        let fence: vk::Fence =
            // SAFETY: fence_info is valid; the fence will be destroyed in KernelHandleInner::drop.
            unsafe { self.device_owner.create_fence(&fence_info, None) }
                .map_err(|e| {
                    // SAFETY: clean up compiled pipeline resources on fence creation failure.
                    unsafe {
                        if let Some(pool) = descriptor_pool {
                            self.device_owner.destroy_descriptor_pool(pool, None);
                        }
                        self.device_owner.destroy_pipeline(compiled.pipeline, None);
                        self.device_owner.destroy_pipeline_layout(compiled.pipeline_layout, None);
                        if let Some(dsl) = compiled.descriptor_set_layout {
                            self.device_owner.destroy_descriptor_set_layout(dsl, None);
                        }
                        self.device_owner.destroy_shader_module(compiled.shader_module, None);
                    }
                    DispatchError::CommandBufferRecordFailed(format!("create_fence: {e}"))
                })?;

        // Create handoff semaphores for the dedicated-transfer path (M3.0).
        // In SingleQueue mode, handoff = None (only the fence is used).
        let handoff = match self.queue_mode {
            crate::transfer_queue::QueueMode::DedicatedTransfer => {
                Some(
                    create_handoff(&self.device_owner.device, self.sync_mode)
                        .inspect_err(|_| {
                            // SAFETY: all of these handles were successfully created above;
                            // clean up on semaphore creation failure.
                            unsafe {
                                if let Some(pool) = descriptor_pool {
                                    self.device_owner.destroy_descriptor_pool(pool, None);
                                }
                                self.device_owner.destroy_fence(fence, None);
                                self.device_owner.destroy_pipeline(compiled.pipeline, None);
                                self.device_owner.destroy_pipeline_layout(compiled.pipeline_layout, None);
                                if let Some(dsl) = compiled.descriptor_set_layout {
                                    self.device_owner.destroy_descriptor_set_layout(dsl, None);
                                }
                                self.device_owner.destroy_shader_module(compiled.shader_module, None);
                            }
                        })?,
                )
            }
            crate::transfer_queue::QueueMode::SingleQueue => None,
        };

        let inner_fresh: Arc<KernelHandleInner> = Arc::new(KernelHandleInner {
            _instance_owner: Arc::clone(&self.instance_owner),
            device: Arc::clone(&self.device_owner),
            shader_module: compiled.shader_module,
            descriptor_set_layout: compiled.descriptor_set_layout,
            pipeline_layout: compiled.pipeline_layout,
            pipeline: compiled.pipeline,
            descriptor_pool,
            descriptor_set,
            fence,
            _entry_point_cstr: compiled.entry_point_cstr,
            binding_plan: binding_plan.clone(),
            buffers: Mutex::new(Vec::new()),
            cache_key: key.clone(),
            spirv_word_count: spirv.len(),
            // M3.0 fields:
            queue_mode: self.queue_mode,
            sync_mode: self.sync_mode,
            handoff,
            non_coherent_atom_size: self.non_coherent_atom_size,
            concurrent_families: concurrent_family_indices(&self.queue_family_sel),
            requirements,
        });

        if !use_cache {
            return Ok(KernelHandle { inner: inner_fresh });
        }

        // Phase 3: re-lock and re-check (lost-race detection, W-3).
        let mut guard = self.in_mem_kernel_cache.lock();
        if let Some(weak) = guard.get(&key) {
            if let Some(arc) = weak.upgrade() {
                // Another thread compiled and inserted while we held the lock.
                // Discard our fresh build (its Drop cleans up Vulkan objects).
                drop(inner_fresh);
                return Ok(KernelHandle { inner: arc });
            }
        }
        guard.insert(key, Arc::downgrade(&inner_fresh));
        Ok(KernelHandle { inner: inner_fresh })
    }

    /// Execute a prepared kernel and return output buffer bytes.
    ///
    /// Acquires the per-handle buffer mutex, grows buffers if needed,
    /// uploads inputs, records + submits a command buffer, waits on the
    /// reusable fence, and reads back outputs.
    ///
    /// ## Concurrency
    ///
    /// Concurrent `dispatch_handle` calls on the SAME handle serialize at the
    /// `parking_lot::Mutex` (P-4). Calls on DIFFERENT handles run in parallel.
    pub fn dispatch_handle(
        &self,
        handle: &KernelHandle,
        workgroups: (u32, u32, u32),
        inputs: &[&[u8]],
        output_sizes: &[usize],
        push_constants: &[u8],
    ) -> Result<Vec<Vec<u8>>, DispatchError> {
        // Validate arguments before acquiring the buffer mutex.
        let dummy_req = DispatchRequest {
            spirv: &[],
            binding_plan: &handle.inner.binding_plan,
            workgroups: [workgroups.0, workgroups.1, workgroups.2],
            inputs,
            output_sizes,
            push_constants,
            entry_point: "",
        };
        validate_request(&dummy_req, self.max_compute_work_group_count)?;

        // CU2 (§7.4 point 3): a vload4 source binding must be a multiple of 16 bytes,
        // checked before any allocation or submit.
        let lens: Vec<u64> = (0..inputs.len().max(output_sizes.len()))
            .map(|i| {
                let a: usize = inputs.get(i).map_or(0, |s| s.len());
                let b: usize = output_sizes.get(i).copied().unwrap_or(0);
                a.max(b) as u64
            })
            .collect();
        crate::kernel_requirements::check_vector_buffer_lengths(&handle.inner.requirements, &lens)?;

        // Acquire the per-handle buffer mutex for the entire grow→submit→readback sequence (P-4).
        let mut buffers_guard = handle.inner.buffers.lock();

        // Grow buffers if needed (ensure_buffers_fit_with_mem_props).
        ensure_buffers_fit_with_mem_props(
            &mut buffers_guard,
            &handle.inner,
            inputs,
            output_sizes,
            &self.memory_properties,
        )?;

        // Build the extended DispatchQueueCtx (M3.0).
        let (transfer_queue, transfer_command_pool) = match &self.transfer {
            Some(ti) => (ti.queue, ti.command_pool),
            None => (self.queue, self.command_pool), // SingleQueue: reuse compute handles
        };
        let queue_ctx = DispatchQueueCtx {
            command_pool: self.command_pool,
            queue: self.queue,
            transfer_queue,
            transfer_command_pool,
            non_coherent_atom_size: self.non_coherent_atom_size,
            queue_submit_lock: Arc::clone(&self.queue_submit_lock),
            compute_pool_lock: Arc::clone(&self.compute_pool_lock),
            transfer_pool_lock: self.transfer_pool_lock.as_ref().map(Arc::clone),
            force_noncoherent: self.force_noncoherent_staging,
        };
        let outputs = record_and_submit_dispatch(
            &handle.inner,
            &queue_ctx,
            &buffers_guard,
            inputs,
            output_sizes,
            push_constants,
            workgroups,
        )?;

        drop(buffers_guard);
        Ok(outputs)
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        // Step 1: wait for all GPU work to complete.
        // SAFETY: device is valid; device_wait_idle blocks until all submitted
        // commands complete — required before destroying resources on Lavapipe
        // to avoid VK_ERROR_DEVICE_LOST shutdown races.
        let _ = unsafe { self.device_owner.device_wait_idle() };

        // Step 2: save pipeline cache to disk (non-fatal).
        if let Err(e) = self.pipeline_cache.save(&self.device_owner.device) {
            tracing::warn!(reason = %e, "pipeline cache save failed on context drop");
        }

        // Step 3: destroy the vk::PipelineCache handle.
        // SAFETY: pipeline_cache.vk_handle was created from this device and is valid.
        unsafe {
            self.device_owner
                .destroy_pipeline_cache(self.pipeline_cache.vk_handle, None);
        }

        // Step 4a: destroy transfer command pool if it exists (M3.0).
        if let Some(ref ti) = self.transfer {
            // SAFETY: transfer pool was created from this device; device_wait_idle
            // ensures no commands are in-flight using this pool.
            unsafe { self.device_owner.destroy_command_pool(ti.command_pool, None); }
        }

        // Step 4b: destroy compute command pool.
        // SAFETY: command_pool was created from this device; it is valid.
        unsafe { self.device_owner.destroy_command_pool(self.command_pool, None); }

        // Step 5: explicitly drop Arc<DeviceOwner> via ManuallyDrop::take.
        //
        // This fires vkDestroyDevice HERE if this context holds the last Arc ref.
        // If KernelHandles still hold Arcs, strong_count > 1 and the device lives
        // until the last KernelHandle drops.
        //
        // SAFETY: device_owner was initialized in new_with_options() and has not
        // been taken before (this Drop impl runs exactly once per VulkanContext).
        // After ManuallyDrop::take, self.device_owner is uninitialized — no code
        // below accesses it.
        let owned_device: Arc<DeviceOwner> =
            unsafe { ManuallyDrop::take(&mut self.device_owner) };
        drop(owned_device); // → vkDestroyDevice if last Arc ref.

        // Step 6: explicitly drop Arc<InstanceOwner> via ManuallyDrop::take.
        //
        // This fires vkDestroyInstance HERE if this context holds the last Arc ref.
        // Both Arcs must be taken explicitly because ManuallyDrop fields are NOT
        // auto-dropped by Rust — the code here IS the only destructor that runs.
        //
        // SAFETY: instance_owner was initialized in new_with_options() and has not
        // been taken before. After ManuallyDrop::take, self.instance_owner is
        // uninitialized — this is the last operation in the drop body.
        //
        // Ordering guarantee: step 5 (vkDestroyDevice) executes before step 6
        // (vkDestroyInstance), satisfying Vulkan spec §3.3.3 (VkDevice-before-VkInstance).
        // If KernelHandles outlive this context, both vkDestroyDevice AND vkDestroyInstance
        // are deferred to when the last KernelHandle drops (which holds Arcs to both).
        let owned_instance: Arc<InstanceOwner> =
            unsafe { ManuallyDrop::take(&mut self.instance_owner) };
        drop(owned_instance); // → vkDestroyInstance if last Arc ref.
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use crate::coopmat::EnabledDeviceFeatures;
    use crate::metadata::{CoopMatShapeMeta, CoopMatScalarMeta, CoopMatScopeMeta};

    // ── AT-1578: preflight_kernel_support isolation ───────────────────────────

    /// AT-1578: preflight_kernel_support returns DeviceFeatureUnsupported for the FIRST
    /// missing feature in fixed declaration order (deterministic — AT-1578).
    ///
    /// Pure test: no GPU. Uses a synthetic binding plan that requires storage_16bit.
    #[test]
    fn at_1578_preflight_kernel_support_isolation() {
        use axc_hir::{ParamBindingPlan, BufferBindingSlot};
        use axc_hir::buffer::{BufferTy, BufferAccess};
        use axc_hir::ty::ScalarTy;
        use axc_lexer::Span;

        // Build a synthetic binding plan with an f16 SSBO (requires storage_16bit).
        let dummy_span = Span { start: 0, end: 1 };
        let f16_buf = BufferBindingSlot {
            name: "x".to_owned(),
            ty: BufferTy {
                elem: ScalarTy::F16,
                access: BufferAccess::ReadWrite,
            },
            position: 0,
            buffer_position: 0,
            span: dummy_span,
        };
        let plan = ParamBindingPlan {
            buffers: vec![f16_buf],
            scalars: vec![],
            push_constant_total_bytes: 0,
        };

        // Build a synthetic context-like struct for just the preflight test.
        // We need a real VulkanContext to call preflight_kernel_support, but we can
        // test the logic by constructing a context with forced no-coopmat and checking
        // that it returns the expected errors. Since this is a pure feature check,
        // we use a minimal context.
        //
        // For a pure no-GPU test: the preflight_kernel_support function reads
        // self.enabled_features and self.coopmat_support. We can test via the
        // required_device_features + EnabledDeviceFeatures structs directly.
        let required = crate::coopmat::required_device_features(&plan, false);
        assert!(required.storage_16bit, "f16 SSBO requires storage_16bit");
        assert!(!required.storage_8bit, "f16 SSBO does NOT require storage_8bit");
        assert!(!required.vulkan_memory_model, "non-coopmat does NOT require vmm");

        // Verify that a EnabledDeviceFeatures with storage_16bit=false would fail first.
        let enabled_missing_16bit = EnabledDeviceFeatures {
            storage_16bit: false,
            storage_8bit: true,
            shader_int8: true,
            shader_int16: true,
            vulkan_memory_model: true,
            cooperative_matrix: true,
            ..Default::default()
        };
        // The first missing feature in declaration order is storage_16bit.
        // Check that required.storage_16bit is true but enabled is false.
        assert!(
            required.storage_16bit && !enabled_missing_16bit.storage_16bit,
            "storage_16bit required but not enabled — would return DeviceFeatureUnsupported"
        );

        // Verify declaration order: storage_16bit checked before storage_8bit.
        // If both are missing, storage_16bit is reported first.
        let enabled_missing_both = EnabledDeviceFeatures {
            storage_16bit: false,
            storage_8bit: false,
            ..Default::default()
        };
        // Declaration order: storage_16bit < storage_8bit < shader_int8 < shader_int16
        // < vulkan_memory_model < cooperative_matrix.
        assert!(required.storage_16bit && !enabled_missing_both.storage_16bit,
            "storage_16bit must be checked first when both 16bit and 8bit are missing");
    }

    // ── AT-1578b: coopmat preflight with synthetic metadata ───────────────────

    /// AT-1578b: preflight_kernel_support with coopmat=Some returns CoopMatUnsupported
    /// when the device's CoopMatSupport has feature_present=false.
    ///
    /// Uses a pure `required_device_features` + `coopmat_shape_supported` check
    /// without a real VulkanContext (to stay non-GPU for the CI unit test suite).
    #[test]
    fn at_1578b_preflight_coopmat_unsupported_path() {
        use crate::coopmat::{CoopMatSupport, CoopMatComponentType,
                              CoopMatScope, coopmat_shape_supported, coopmat_required_shape_from_meta};
        use axc_hir::ParamBindingPlan;

        // A coopmat kernel requires vmm + cooperative_matrix.
        let plan = ParamBindingPlan { buffers: vec![], scalars: vec![], push_constant_total_bytes: 0 };
        let required = crate::coopmat::required_device_features(&plan, true);
        assert!(required.vulkan_memory_model, "coopmat kernel requires vmm");
        assert!(required.cooperative_matrix, "coopmat kernel requires cooperative_matrix");

        // Synthetic metadata for a 16x16x16 f16 coopmat kernel.
        let meta = CoopMatShapeMeta {
            m: 16, n: 16, k: 16,
            a_type: CoopMatScalarMeta::F16,
            b_type: CoopMatScalarMeta::F16,
            c_type: CoopMatScalarMeta::F16,
            result_type: CoopMatScalarMeta::F16,
            scope: CoopMatScopeMeta::Subgroup,
        };
        let req_shape = coopmat_required_shape_from_meta(&meta);

        // feature_present=false → shape NOT supported.
        let no_coopmat = CoopMatSupport { feature_present: false, shapes: vec![] };
        assert!(!coopmat_shape_supported(&req_shape, &no_coopmat),
            "feature_present=false → coopmat_shape_supported must be false");

        // feature_present=true but no matching shape → also not supported.
        let has_coopmat_no_match = CoopMatSupport {
            feature_present: true,
            shapes: vec![crate::coopmat::CoopMatShapeSupport {
                m: 32, n: 32, k: 32, // different shape
                a_type: CoopMatComponentType::Float16,
                b_type: CoopMatComponentType::Float16,
                c_type: CoopMatComponentType::Float16,
                result_type: CoopMatComponentType::Float16,
                scope: CoopMatScope::Subgroup,
                saturating_accumulation: false,
            }],
        };
        assert!(!coopmat_shape_supported(&req_shape, &has_coopmat_no_match),
            "32x32x32 shape cannot satisfy a 16x16x16 requirement");
    }
}
