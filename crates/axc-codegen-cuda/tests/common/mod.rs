//! Shared helpers for the CU1a integration tests of `axc-codegen-cuda`.
#![allow(dead_code)]

use axc_hir::{HirModule, Kernel};

/// Directory of the CU fixtures (owned by `axc-driver`, whose CLI tests use the same files).
pub fn fixture_dir() -> String {
    format!("{}/../axc-driver/tests/fixtures/cuda", env!("CARGO_MANIFEST_DIR"))
}

pub fn fixture(name: &str) -> String {
    let p = format!("{}/{name}", fixture_dir());
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read fixture {p}: {e}"))
}

pub fn example(name: &str) -> String {
    let p = format!("{}/../../examples/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read example {p}: {e}"))
}

/// Parse and lower `src`; every error fails the test.
pub fn lower(src: &str) -> HirModule {
    let (ast, lex, parse) = axc_parser::parse(src);
    assert!(lex.is_empty() && parse.is_empty(), "lex {lex:?} parse {parse:?}");
    let (hir, errs, _warns) = axc_hir::lower_module(&ast);
    assert!(errs.is_empty(), "hir errors: {errs:?}");
    hir
}

/// The kernel called `name` of `src`.
pub fn kernel(src: &str, name: &str) -> Kernel {
    lower(src)
        .kernels
        .into_iter()
        .find(|k| k.name == name)
        .unwrap_or_else(|| panic!("no kernel `{name}` in the source"))
}

/// The one-kernel module for `name`.
pub fn module_of(src: &str, name: &str) -> HirModule {
    HirModule { kernels: vec![kernel(src, name)] }
}
