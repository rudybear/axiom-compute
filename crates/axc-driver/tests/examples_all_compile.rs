//! Every `.axc` file under `examples/` must compile and produce SPIR-V that the
//! in-process SPIR-V validator accepts.
//!
//! This is the regression net for typecheck rules that REJECT programs (a matrix binding
//! in a scalar context, a matrix assignment under `if` / `while`, a non-uniform
//! `coopmat_scale` scalar, ...): a stricter rule must not reject a shipped kernel.
//!
//! A source with `@strategy` holes is compiled with every hole at its first candidate.
//! Every kernel of a multi-kernel source is compiled.

use std::collections::BTreeMap;
use std::path::PathBuf;

fn examples_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../examples")
}

fn validate(bytes: &[u8]) -> Result<(), String> {
    use spirv_tools::val::{self, Validator as _};
    if !bytes.len().is_multiple_of(4) {
        return Err(format!("SPIR-V length {} is not a multiple of 4", bytes.len()));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    // A SPIR-V 1.6 module (the VK_NV_cooperative_matrix2 kernels) is outside the validator's
    // default environment, which stops at SPIR-V 1.5. It is validated against Vulkan 1.3,
    // the environment it is written for; every other module keeps the default.
    let env: Option<spirv_tools::TargetEnv> =
        if words.len() > 1 && words[1] >= 0x0001_0600 { Some(spirv_tools::TargetEnv::Vulkan_1_3) } else { None };
    val::create(env).validate(words, None).map(|_| ()).map_err(|e| e.to_string())
}

/// Read the `@strategy { name: ?[v, ...], ... }` blocks of `source` textually.
///
/// A hole may be referenced in the kernel body (`shared[f16, ?a_block_size]`), where the
/// un-substituted source does not parse, so the candidates cannot come from the HIR.
/// Comments are stripped first: several examples quote `@strategy` in prose.
fn strategy_candidates(source: &str) -> BTreeMap<String, Vec<i64>> {
    let code: String = source
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<&str>>()
        .join("\n");
    let mut holes: BTreeMap<String, Vec<i64>> = BTreeMap::new();
    let mut rest: &str = &code;
    while let Some(at) = rest.find("@strategy") {
        rest = &rest[at + "@strategy".len()..];
        let Some(open) = rest.find('{') else { break };
        let Some(close) = rest[open..].find('}') else { break };
        let block: &str = &rest[open + 1..open + close];
        // Entries are `name: ?[a, b, c]`; split on `]` so commas inside the list survive.
        for entry in block.split(']') {
            let Some((name, list)) = entry.split_once(':') else { continue };
            let name: &str = name.trim().trim_start_matches(',').trim();
            let Some((_, values)) = list.split_once('[') else { continue };
            let values: Vec<i64> = values
                .split(',')
                .filter_map(|v| v.trim().parse::<i64>().ok())
                .collect();
            if !name.is_empty() && !values.is_empty() {
                holes.insert(name.to_owned(), values);
            }
        }
        rest = &rest[open + close..];
    }
    holes
}

/// The strategy assignments to compile for `source`: `[{}]` when it declares no holes,
/// otherwise every hole at its first candidate (the documented default).
fn assignments_to_try(source: &str) -> Vec<BTreeMap<String, i64>> {
    let holes = strategy_candidates(source);
    vec![holes.iter().map(|(k, v)| (k.clone(), v[0])).collect()]
}

fn kernel_names(source: &str, assignment: &BTreeMap<String, i64>) -> Result<Vec<String>, String> {
    let substituted: String = axc_driver::substitute_strategy_holes(source, assignment);
    let (tokens, lex_errors) = axc_lexer::tokenize(&substituted);
    let mut parser = axc_parser::Parser::new(&tokens);
    let (ast, parse_errors) = parser.parse_module();
    let (hir, hir_errors, _warns) = axc_hir::lower_module(&ast);
    if !lex_errors.is_empty() || !parse_errors.is_empty() || !hir_errors.is_empty() {
        return Err(format!(
            "front end rejected the source with {assignment:?}: lex {lex_errors:?} \
             parse {parse_errors:?} hir {hir_errors:?}"
        ));
    }
    Ok(hir.kernels.iter().map(|k| k.name.clone()).collect())
}

fn compile_example(source: &str) -> Result<usize, String> {
    let mut compiled: usize = 0;
    for assignment in assignments_to_try(source) {
        let names = kernel_names(source, &assignment)?;
        if names.is_empty() {
            return Err("source declares no kernel".to_owned());
        }
        for name in &names {
            let (bytes, _meta) = axc_driver::compile_source_with_assignments_kernel(
                source, &assignment, Some(name.as_str()),
            )
            .map_err(|e| format!("kernel `{name}` with {assignment:?}: {e:?}"))?;
            validate(&bytes)
                .map_err(|e| format!("kernel `{name}` with {assignment:?}: spirv-val: {e}"))?;
            compiled += 1;
        }
    }
    Ok(compiled)
}

#[test]
fn every_example_compiles_to_valid_spirv() {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(examples_dir())
        .expect("examples/ must exist")
        .map(|e| e.expect("readable dir entry").path())
        .filter(|p| p.extension().is_some_and(|x| x == "axc"))
        .collect();
    paths.sort();
    assert!(paths.len() >= 50, "expected the shipped examples, found {}", paths.len());

    let mut failures: Vec<String> = Vec::new();
    let mut compiled: usize = 0;
    for path in &paths {
        let source = std::fs::read_to_string(path).expect("readable example");
        match compile_example(&source) {
            Ok(n) => compiled += n,
            Err(e) => failures.push(format!("{}: {e}", path.file_name().unwrap().to_string_lossy())),
        }
    }
    eprintln!("examples: {} files, {compiled} kernel variants compiled and validated", paths.len());
    assert!(
        failures.is_empty(),
        "{} example(s) failed to compile to valid SPIR-V:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
