//! CU4 `sqrt` / `inverse_sqrt`: SPIR-V lowering (AT-3110) and typecheck diagnostics (AT-3112).
//! No GPU needed; the dispatch checks are `cu4_sqrt_vulkan.rs` and `cuda_differential.rs` (AT-3111).

use axc_codegen::{emit_module, CodegenOptions};
use axc_hir::lower_module;
use axc_parser::parse;
use rspirv::spirv::{Capability, Op};

fn compile_ok(src: &str) -> Vec<u32> {
    let (ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty() && parse_errs.is_empty(), "lex {lex_errs:?} parse {parse_errs:?}");
    let (hir, hir_errs, _warns) = lower_module(&ast);
    assert!(hir_errs.is_empty(), "hir errors: {hir_errs:?}");
    let words = emit_module(&hir, &CodegenOptions::default()).expect("codegen must succeed");
    use spirv_tools::val::{create as create_validator, Validator};
    use spirv_tools::TargetEnv;
    create_validator(Some(TargetEnv::Vulkan_1_1)).validate(&words, None).expect("spirv-val Vulkan_1_1 must pass");
    words
}

fn rendered_errors(src: &str) -> String {
    let (ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty() && parse_errs.is_empty(), "lex {lex_errs:?} parse {parse_errs:?}");
    let (_hir, errs, _w) = lower_module(&ast);
    assert!(!errs.is_empty(), "expected a typecheck error, but the source lowered cleanly:\n{src}");
    let rendered: Vec<String> = errs
        .iter()
        .map(|e| match e {
            axc_hir::HirError::Typecheck(t) => t.to_string(),
            other => other.to_string(),
        })
        .collect();
    format!("{}\n{errs:?}", rendered.join("\n"))
}

fn insts(words: &[u32]) -> Vec<&[u32]> {
    let mut out = Vec::new();
    let mut cursor = 5;
    while cursor < words.len() {
        let wc = (words[cursor] >> 16) as usize;
        assert!(wc > 0 && cursor + wc <= words.len(), "malformed SPIR-V at word {cursor}");
        out.push(&words[cursor..cursor + wc]);
        cursor += wc;
    }
    out
}

fn with_op(words: &[u32], op: Op) -> Vec<&[u32]> {
    insts(words).into_iter().filter(|i| (i[0] & 0xFFFF) == op as u32).collect()
}

fn body_kernel(params: &str, body: &str) -> String {
    format!(
        "@kernel @workgroup(32,1,1) @intent(\"diag\") @complexity(O(1))\nfn k({params}) -> void {{\n{body}\n    return;\n}}\n"
    )
}

/// `sqrt` is GLSL.std.450 31 and `inverse_sqrt` is 32, both on f32, one import, no new capability.
#[test]
fn at_3110_sqrt_and_inverse_sqrt_lower_to_glsl450_31_and_32() {
    let words = compile_ok(&body_kernel(
        "inp: readonly_buffer[f32], out: buffer[f32]",
        "    let x: f32 = inp[0u32];\n    out[0u32] = sqrt(x);\n    out[1u32] = inverse_sqrt(x);\n    out[2u32] = exp(x);",
    ));
    let imports = with_op(&words, Op::ExtInstImport);
    assert_eq!(imports.len(), 1, "exactly one OpExtInstImport");
    let ext = with_op(&words, Op::ExtInst);
    let numbers: Vec<u32> = ext.iter().map(|i| i[4]).collect();
    assert_eq!(numbers, vec![31, 32, 27], "Sqrt, InverseSqrt, Exp in source order");
    for i in &ext {
        assert_eq!(i[3], imports[0][1], "uses the single GLSL.std.450 import");
        assert_eq!(i.len(), 6, "one operand");
    }
    assert_ne!(ext[0][1], 0);
    // No capability beyond the baseline ones is declared for these instructions.
    let caps: Vec<u32> = with_op(&words, Op::Capability).iter().map(|i| i[1]).collect();
    assert_eq!(caps, vec![Capability::Shader as u32], "only Shader: {caps:?}");
}

#[test]
fn at_3110_sqrt_operand_is_the_loaded_value_not_the_constant() {
    // Two different calls must reference two different operands.
    let words = compile_ok(&body_kernel(
        "inp: readonly_buffer[f32], out: buffer[f32]",
        "    out[0u32] = sqrt(inp[0u32]);\n    out[1u32] = inverse_sqrt(inp[1u32]);",
    ));
    let ext = with_op(&words, Op::ExtInst);
    assert_eq!(ext.len(), 2);
    assert_ne!(ext[0][5], ext[1][5]);
}

#[test]
fn at_3112_sqrt_rejects_wrong_arity() {
    for (name, args, found) in [("sqrt", "f[0u32], f[1u32]", 2), ("inverse_sqrt", "f[0u32], f[1u32]", 2)] {
        let e = rendered_errors(&body_kernel(
            "f: readonly_buffer[f32], out: buffer[f32]",
            &format!("    out[0u32] = {name}({args});"),
        ));
        assert!(e.contains("ExtInstBuiltinWrongArity"), "{name}: {e}");
        assert!(e.contains(&format!("`{name}` builtin expects 1 argument(s); got {found}")), "{name}: {e}");
    }
    for name in ["sqrt", "inverse_sqrt"] {
        let e = rendered_errors(&body_kernel(
            "f: readonly_buffer[f32], out: buffer[f32]",
            &format!("    out[0u32] = {name}();"),
        ));
        assert!(e.contains(&format!("`{name}` builtin expects 1 argument(s); got 0")), "{name}: {e}");
    }
}

#[test]
fn at_3112_sqrt_rejects_non_f32_arguments() {
    for name in ["sqrt", "inverse_sqrt"] {
        for (ty, out) in [("u32", "f32"), ("i32", "f32"), ("f64", "f32"), ("f16", "f32")] {
            let e = rendered_errors(&body_kernel(
                &format!("u: readonly_buffer[{ty}], out: buffer[{out}]"),
                &format!("    out[0u32] = {name}(u[0u32]);"),
            ));
            assert!(e.contains("ExtInstArgMustBeF32"), "{name}({ty}): {e}");
            assert!(
                e.contains(&format!("`{name}` requires `f32` arguments; argument 1 has type `{ty}`")),
                "{name}({ty}): {e}"
            );
        }
    }
}

#[test]
fn at_3112_sqrt_result_is_f32_and_the_names_are_reserved() {
    let e = rendered_errors(&body_kernel(
        "f: readonly_buffer[f32], out: buffer[u32]",
        "    let r: u32 = sqrt(f[0u32]);\n    out[0u32] = r;",
    ));
    assert!(e.contains("TypeMismatch") && e.contains("expected `u32`, got `f32`"), "{e}");
    for name in ["sqrt", "inverse_sqrt"] {
        let e = rendered_errors(&body_kernel(
            "f: readonly_buffer[f32], out: buffer[f32]",
            &format!("    let {name}: f32 = f[0u32];\n    out[0u32] = {name};"),
        ));
        assert!(e.contains("ReservedExtInstBuiltinName"), "{name}: {e}");
    }
}
