//! In-process `spirv-val`, with the target environment chosen from the module.
//!
//! Every validation step of the product (`axc rewrite-verify`, the MCP `compile_variant`
//! and `bench_variant` tools) and the tests of this crate go through
//! [`validate_words`] / [`validate_bytes`], so a module is validated the same way
//! everywhere.

use spirv_tools::val::{self, Validator as _};
use spirv_tools::TargetEnv;

/// The validator target environment for a module.
///
/// - SPIR-V 1.6 or later (the `VK_NV_cooperative_matrix2` kernels): Vulkan 1.3, the
///   environment such a module is written for. The validator's default environment stops
///   at SPIR-V 1.5 and rejects it by version.
/// - Anything else: `None`, the validator's default environment, as before.
///
/// The version test itself is `axc_codegen::coopmat2::spirv_val_needs_vulkan_1_3`.
pub fn target_env(words: &[u32]) -> Option<TargetEnv> {
    axc_codegen::coopmat2::spirv_val_needs_vulkan_1_3(words).then_some(TargetEnv::Vulkan_1_3)
}

/// Validate a module given as words. The error is the validator's message.
pub fn validate_words(words: &[u32]) -> Result<(), String> {
    val::create(target_env(words)).validate(words, None).map(|_| ()).map_err(|e| e.to_string())
}

/// Validate a module given as little-endian bytes.
pub fn validate_bytes(bytes: &[u8]) -> Result<(), String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("SPIR-V byte length {} is not a multiple of 4", bytes.len()));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    validate_words(&words)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spirv_1_6_modules_are_validated_against_vulkan_1_3() {
        assert_eq!(target_env(&[0x0723_0203, 0x0001_0300, 0, 1, 0]), None);
        assert_eq!(target_env(&[0x0723_0203, 0x0001_0500, 0, 1, 0]), None);
        assert_eq!(target_env(&[0x0723_0203, 0x0001_0600, 0, 1, 0]), Some(TargetEnv::Vulkan_1_3));
        assert_eq!(target_env(&[]), None);
    }

    /// The reviewer's finding: the product's validation step rejected every
    /// cooperative-matrix-2 kernel ("Invalid SPIR-V binary version 1.6 for target
    /// environment SPIR-V 1.5").
    #[test]
    fn the_cm2_example_passes_the_product_validation_step() {
        let src = include_str!("../../../examples/q4km_matmul_cm2.axc");
        let bytes = crate::compile_source_to_spirv(src).expect("the example must compile");
        validate_bytes(&bytes).expect("spirv-val must accept the cooperative-matrix-2 example");
        crate::mcp::tools::compile_variant::validate_spirv(&bytes)
            .expect("the MCP / rewrite-verify validation step must accept it too");
    }

    #[test]
    fn a_truncated_module_is_an_error_not_a_panic() {
        assert!(validate_bytes(&[1, 2, 3]).is_err());
        assert!(validate_bytes(&[0u8; 20]).is_err());
    }
}
