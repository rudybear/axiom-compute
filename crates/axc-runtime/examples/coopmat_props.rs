//! Print every cooperative-matrix property the selected Vulkan device enumerates.
//!
//! Usage:
//!
//! ```text
//! VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json \
//!     cargo run -p axc-runtime --example coopmat_props
//! ```
//!
//! Device selection follows the usual runtime rules (`AXC_PHYSICAL_DEVICE_INDEX`,
//! otherwise the first compute-capable device). The table is exactly what
//! `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR` returns, one line per entry:
//! rows (M), columns (N), K, the A / B / C / Result component types, whether the entry
//! supports saturating accumulation, and the scope.
//!
//! Exit code is 0 whether or not the device has cooperative matrices: "none" is a
//! valid answer (Lavapipe, for instance).

use axc_runtime::{
    CoopMatComponentType, CoopMatScope, VulkanContext, VulkanContextOptions,
};

fn component_name(t: CoopMatComponentType) -> String {
    match t {
        CoopMatComponentType::Float16 => "f16".to_owned(),
        CoopMatComponentType::Float32 => "f32".to_owned(),
        CoopMatComponentType::Sint8 => "i8".to_owned(),
        CoopMatComponentType::Uint8 => "u8".to_owned(),
        CoopMatComponentType::Sint32 => "i32".to_owned(),
        CoopMatComponentType::Uint32 => "u32".to_owned(),
        // Component types the runtime does not model, named from the Vulkan registry.
        CoopMatComponentType::Other(2) => "f64".to_owned(),
        CoopMatComponentType::Other(4) => "i16".to_owned(),
        CoopMatComponentType::Other(6) => "i64".to_owned(),
        CoopMatComponentType::Other(8) => "u16".to_owned(),
        CoopMatComponentType::Other(10) => "u64".to_owned(),
        CoopMatComponentType::Other(1_000_141_000) => "bf16".to_owned(),
        CoopMatComponentType::Other(raw) => format!("raw({raw})"),
    }
}

fn scope_name(s: CoopMatScope) -> String {
    match s {
        CoopMatScope::Subgroup => "subgroup".to_owned(),
        CoopMatScope::Workgroup => "workgroup".to_owned(),
        CoopMatScope::Other(raw) => format!("VkScopeKHR({raw})"),
    }
}

fn main() {
    let ctx = match VulkanContext::new_with_options(VulkanContextOptions::from_env()) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("could not create a Vulkan context: {e}");
            std::process::exit(1);
        }
    };

    println!("device: {}", ctx.physical_device_name());
    let feats = ctx.enabled_features();
    println!(
        "enabled features: cooperative_matrix={} vulkan_memory_model={} storage_16bit={} \
         storage_8bit={} shader_int8={} shader_int16={}",
        feats.cooperative_matrix,
        feats.vulkan_memory_model,
        feats.storage_16bit,
        feats.storage_8bit,
        feats.shader_int8,
        feats.shader_int16,
    );

    let support = ctx.coopmat_support();
    println!("cooperativeMatrix feature present: {}", support.feature_present);
    println!("enumerated property entries: {}", support.shapes.len());
    if support.shapes.is_empty() {
        return;
    }

    println!(
        "{:>3}  {:>4} {:>4} {:>4}  {:>5} {:>5} {:>5} {:>6}  {:>10}  scope",
        "#", "M", "N", "K", "A", "B", "C", "Result", "saturating"
    );
    for (i, s) in support.shapes.iter().enumerate() {
        println!(
            "{:>3}  {:>4} {:>4} {:>4}  {:>5} {:>5} {:>5} {:>6}  {:>10}  {}",
            i,
            s.m,
            s.n,
            s.k,
            component_name(s.a_type),
            component_name(s.b_type),
            component_name(s.c_type),
            component_name(s.result_type),
            s.saturating_accumulation,
            scope_name(s.scope),
        );
    }
}
