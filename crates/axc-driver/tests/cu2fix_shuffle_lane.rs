//! CU2 fix round, §0.5 item 9 (W9): a literal `subgroup_shuffle` lane or `subgroup_shuffle_xor`
//! mask of at least 32. CUDA: `CudaUnsupported::ShuffleLaneOutOfRange`. SPIR-V: a `HirError` under
//! `@subgroup_size(32)`, a warning otherwise (the device may have 64 lanes). Boundary: 31 passes.

use axc_driver::{compile_source_cuda, compile_source_with_meta_kernel, CudaCodegenOptions};

fn kernel(sg32: bool, call: &str) -> String {
    let ann = if sg32 { "@subgroup_size(32)\n" } else { "" };
    format!(
        "@kernel\n@workgroup(64, 1, 1)\n{ann}fn t(x: buffer[u32]) -> void {{\n    let i: u32 = gid(0u32);\n    \
         let v: u32 = {call};\n    x[i] = v;\n    return;\n}}\n"
    )
}

fn hir(src: &str) -> (Vec<String>, Vec<String>) {
    let (ast, lex, parse) = axc_parser::parse(src);
    assert!(lex.is_empty() && parse.is_empty(), "lex {lex:?} parse {parse:?}\n{src}");
    let (_m, errs, warns) = axc_hir::lower_module(&ast);
    (errs.iter().map(|e| format!("{e:?}")).collect(), warns.iter().map(|w| format!("{w:?}")).collect())
}

fn cuda_err(src: &str) -> Option<String> {
    compile_source_cuda(src, None, &CudaCodegenOptions::default()).err().map(|e| format!("{e:?}"))
}

#[test]
fn lane_and_mask_31_are_accepted_on_both_targets() {
    for call in ["subgroup_shuffle(i, 31u32)", "subgroup_shuffle_xor(i, 31u32)"] {
        for sg32 in [true, false] {
            let src = kernel(sg32, call);
            let (errs, warns) = hir(&src);
            assert!(errs.is_empty(), "{call} sg32={sg32}: {errs:?}");
            assert!(!warns.iter().any(|w| w.contains("ShuffleLane")), "{call} sg32={sg32}: {warns:?}");
            assert!(compile_source_with_meta_kernel(&src, None, false).is_ok(), "{call} sg32={sg32}: SPIR-V");
            assert_eq!(cuda_err(&src), None, "{call} sg32={sg32}: CUDA");
        }
    }
}

#[test]
fn lane_and_mask_32_and_above_on_cuda() {
    for call in ["subgroup_shuffle(i, 32u32)", "subgroup_shuffle_xor(i, 32u32)", "subgroup_shuffle(i, 1000u32)"] {
        for sg32 in [true, false] {
            // Under `@subgroup_size(32)` the HIR error stops the CUDA front end first; without it the
            // CUDA support check reports it. Either way the CUDA compile fails and says why.
            let e = cuda_err(&kernel(sg32, call)).unwrap_or_else(|| panic!("{call} sg32={sg32}: CUDA must reject"));
            assert!(e.contains("ShuffleLaneOutOfRange"), "{call} sg32={sg32}: {e}");
        }
    }
}

#[test]
fn lane_and_mask_32_and_above_on_spirv() {
    for call in ["subgroup_shuffle(i, 32u32)", "subgroup_shuffle_xor(i, 32u32)", "subgroup_shuffle(i, 64u32)"] {
        // `@subgroup_size(32)`: a HirError, no module.
        let src = kernel(true, call);
        let (errs, _w) = hir(&src);
        assert!(errs.iter().any(|e| e.contains("ShuffleLaneOutOfRange")), "{call}: {errs:?}");
        assert!(compile_source_with_meta_kernel(&src, None, false).is_err(), "{call}: SPIR-V must not compile");
        // Without it: compiles, with a warning (a 64-lane device has the lane).
        let src = kernel(false, call);
        let (errs, warns) = hir(&src);
        assert!(errs.is_empty(), "{call}: {errs:?}");
        assert!(warns.iter().any(|w| w.contains("ShuffleLaneMayBeOutOfRange")), "{call}: {warns:?}");
        assert!(compile_source_with_meta_kernel(&src, None, false).is_ok(), "{call}: SPIR-V compiles");
    }
}

#[test]
fn a_computed_lane_is_not_checked() {
    let src = kernel(true, "subgroup_shuffle(i, i + 40u32)");
    let (errs, warns) = hir(&src);
    assert!(errs.is_empty() && !warns.iter().any(|w| w.contains("ShuffleLane")), "{errs:?} {warns:?}");
    assert_eq!(cuda_err(&src), None);
}
