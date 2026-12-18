//! CU2 fix round, §0.5 item 15 (N8): `vload4` lives in its own reserved list
//! (`axc_lexer::is_reserved_vload_builtin`), not in the subgroup list.

fn hir_errors(body: &str) -> Vec<String> {
    let src = format!("@kernel\n@workgroup(1, 1, 1)\nfn t(w: readonly_buffer[u32], o: buffer[u32]) -> void {{\n{body}\n    return;\n}}\n");
    let (ast, lex, parse) = axc_parser::parse(&src);
    assert!(lex.is_empty() && parse.is_empty(), "lex {lex:?} parse {parse:?}\n{src}");
    let (_m, errs, _w) = axc_hir::lower_module(&ast);
    errs.iter().map(|e| format!("{e:?}")).collect()
}

#[test]
fn the_vload_list_is_separate_from_the_subgroup_list() {
    assert!(axc_lexer::is_reserved_vload_builtin("vload4"));
    assert!(!axc_lexer::is_reserved_vload_builtin("vload3"));
    assert!(!axc_lexer::is_reserved_vload_builtin("subgroup_shuffle"));
    assert!(!axc_lexer::is_reserved_subgroup_builtin("vload4"), "vload4 is NOT appended to the subgroup list");
    assert!(!axc_lexer::RESERVED_SUBGROUP_BUILTIN_NAMES.contains(&"vload4"));
}

#[test]
fn binding_vload4_as_an_identifier_is_an_error() {
    let e = hir_errors("    let vload4: u32 = 0u32;");
    assert!(e.iter().any(|m| m.contains("ReservedBuiltinName") && m.contains("vload4")), "{e:?}");
    let e = hir_errors("    for vload4 in range(0u32, 4u32) { o[0u32] = 1u32; }");
    assert!(e.iter().any(|m| m.contains("ReservedBuiltinName") && m.contains("vload4")), "{e:?}");
    let e = hir_errors("    if true { let vload4: u32 = 1u32; o[0u32] = vload4; }");
    assert!(e.iter().any(|m| m.contains("ReservedBuiltinName") && m.contains("vload4")), "{e:?}");
    // The control: another name is fine.
    assert!(hir_errors("    let vload5: u32 = 0u32;").is_empty());
}

#[test]
fn vload4_in_expression_position_is_still_an_error() {
    let e = hir_errors("    array a: array[u32, 4];\n    let x: u32 = vload4(a, 0u32, w, 0u32);");
    assert!(!e.is_empty(), "`let x: u32 = vload4(...)` must stay an error (vload4 is a statement)");
    // The statement form is accepted.
    let ok = hir_errors("    array a: array[u32, 4];\n    vload4(a, 0u32, w, 0u32);");
    assert!(ok.is_empty(), "{ok:?}");
}
