//! AT-3055: a CUDA test run that silently skipped the CUDA tests would look green.
//!
//! When `AXC_ENABLE_CUDA_TESTS=1` is set but `axc-driver` was built without `--features cuda`,
//! this test fails loudly (any other value fails too: set to 1 or unset). Without the variable it passes, and with the feature it is compiled
//! out (the CUDA tests exist instead).

#[cfg(not(feature = "cuda"))]
#[test]
fn at_3055_cuda_tests_enabled_without_the_cuda_feature_fails_loudly() {
    match std::env::var("AXC_ENABLE_CUDA_TESTS") {
        Err(_) => {}
        Ok(v) if v == "1" => panic!("AXC_ENABLE_CUDA_TESTS=1 but axc-driver was built without --features cuda"),
        Ok(v) => panic!("AXC_ENABLE_CUDA_TESTS is set to `{v}`; set to 1 or unset"),
    }
}
