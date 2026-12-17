//! The genome-generated matmul example must compile to valid SPIR-V.

#[test]
fn genome_best_matmul_compiles_and_validates() {
    let src: &str = include_str!("../../../examples/q4km_matmul_genome_best.axc");
    let (spirv, meta) = axc_driver::compile_source_with_meta(src).expect("example must compile");
    assert_eq!(meta.workgroup_size, [256, 1, 1]);
    assert_eq!(meta.binding_plan.buffers.len(), 3);
    let words: Vec<u32> = spirv.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    use spirv_tools::val::Validator;
    spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_3))
        .validate(&words, None)
        .expect("SPIR-V must validate");
}
