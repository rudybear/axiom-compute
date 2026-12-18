//! CU2 fix round, design §8.4: constant expressions in `@workgroup` arguments and `for` steps.
//! No GPU needed. Every test parses real source and runs the real front end and code generators.

use axc_driver::{compile_source_cuda, compile_source_with_assignments_kernel, compile_source_with_meta_kernel, CudaCodegenOptions};
use axc_parser::ast::{AnnotationArg, ConstOp, ConstTerm};
use std::collections::BTreeMap;

fn wg_kernel(wg: &str) -> String {
    format!(
        "@kernel @workgroup({wg}) fn t(o: buffer[u32]) -> void {{ let g: u32 = gid(0u32); o[g] = g; return; }}"
    )
}

fn hir_errors(src: &str) -> String {
    let (ast, lex, parse) = axc_parser::parse(src);
    assert!(lex.is_empty() && parse.is_empty(), "lex {lex:?} parse {parse:?}\n{src}");
    let (_m, errs, _w) = axc_hir::lower_module(&ast);
    format!("{errs:?}")
}

fn workgroup_of(src: &str) -> [u32; 3] {
    let (ast, lex, parse) = axc_parser::parse(src);
    assert!(lex.is_empty() && parse.is_empty(), "lex {lex:?} parse {parse:?}");
    let (m, errs, _w) = axc_hir::lower_module(&ast);
    assert!(errs.is_empty(), "{errs:?}");
    let w = &m.kernels[0].annotations.workgroup;
    [w.x, w.y, w.z]
}

fn workgroup_args(src: &str) -> Vec<AnnotationArg> {
    let (ast, lex, parse) = axc_parser::parse(src);
    assert!(lex.is_empty() && parse.is_empty(), "lex {lex:?} parse {parse:?}");
    let axc_parser::ast::Item::Kernel(k) = &ast.items[0].node;
    let ann = k.annotations.iter().find(|a| a.node.name.node == "workgroup").unwrap();
    ann.node.args.iter().map(|a| a.node.clone()).collect()
}

#[test]
fn parse_shapes_of_the_workgroup_arguments() {
    // An expression is one ConstExpr; commas stay optional: `8 * 2 1 1` is three arguments.
    for src in [wg_kernel("8 * 2, 1, 1"), wg_kernel("8 * 2 1 1")] {
        let args = workgroup_args(&src);
        assert_eq!(args.len(), 3, "{src}");
        match &args[0] {
            AnnotationArg::ConstExpr(ce) => {
                assert_eq!(ce.node.first, ConstTerm::Int { value: 8, suffix: None });
                assert_eq!(ce.node.rest, vec![(ConstOp::Mul, ConstTerm::Int { value: 2, suffix: None })]);
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(args[1], AnnotationArg::Int(1));
    }
    // A lone literal and a lone hole keep today's nodes: sources without an operator parse identically.
    let args = workgroup_args("@kernel @workgroup(64, ?w, 0x10) @strategy { w: ?[1] } fn t() -> void { return; }");
    assert_eq!(args[0], AnnotationArg::Int(64));
    assert_eq!(args[1], AnnotationArg::HoleRef("w".to_string()));
    assert_eq!(args[2], AnnotationArg::Int(16));
    // Holes and chains: ?lr * ?tpb, ?lr / 32 * 2.
    let args = workgroup_args("@kernel @workgroup(?lr * ?tpb, 1, 1) @strategy { lr: ?[64], tpb: ?[2] } fn t() -> void { return; }");
    match &args[0] {
        AnnotationArg::ConstExpr(ce) => {
            assert_eq!(ce.node.first, ConstTerm::Hole { name: "lr".into() });
            assert_eq!(ce.node.rest, vec![(ConstOp::Mul, ConstTerm::Hole { name: "tpb".into() })]);
        }
        other => panic!("{other:?}"),
    }
}

#[test]
fn other_annotations_never_contain_the_new_node() {
    // `@complexity(O(n * m))` is not a workgroup argument: it parses (and fails) exactly as before.
    let (ast, _lex, parse) = axc_parser::parse("@kernel @workgroup(1,1,1) @complexity(O(n * m)) fn t() -> void { return; }");
    assert!(!parse.is_empty(), "`n * m` is still a parse error in @complexity");
    let dbg = format!("{ast:?}");
    assert!(!dbg.contains("ConstExpr"), "no ConstExpr outside @workgroup: {dbg}");
    // The same expression in @intent's neighbour @precondition stays an error too.
    let (_a, _l, p2) = axc_parser::parse("@kernel @workgroup(1,1,1) @precondition(2 * 3) fn t() -> void { return; }");
    assert!(!p2.is_empty());
}

#[test]
fn folding_is_byte_identical_to_the_literal_form() {
    let a = compile_source_with_meta_kernel(&wg_kernel("8 * 2, 1, 1"), None, false).unwrap();
    let b = compile_source_with_meta_kernel(&wg_kernel("16, 1, 1"), None, false).unwrap();
    assert_eq!(a.0, b.0, "SPIR-V of @workgroup(8 * 2, 1, 1) must equal that of @workgroup(16, 1, 1)");
    // The sidecar agrees, apart from the source spans (the two sources have different lengths).
    assert_eq!((a.1.workgroup_size, a.1.schema_version, &a.1.entry_point), (b.1.workgroup_size, b.1.schema_version, &b.1.entry_point));
    assert_eq!(a.1.workgroup_size, [16, 1, 1]);
    let o = CudaCodegenOptions::default();
    let ca = compile_source_cuda(&wg_kernel("8 * 2, 1, 1"), None, &o).unwrap();
    let cb = compile_source_cuda(&wg_kernel("16, 1, 1"), None, &o).unwrap();
    assert_eq!(ca.source, cb.source, "CUDA text (launch bounds, comment) must be identical");
    assert_eq!(ca.meta.workgroup_size, [16, 1, 1]);
}

#[test]
fn left_to_right_associativity_at_the_workgroup_site() {
    assert_eq!(workgroup_of(&wg_kernel("8 / 4 * 2, 1, 1")), [4, 1, 1]);
    let e = hir_errors(&wg_kernel("16 / 3 * 3, 1, 1"));
    assert!(e.contains("WorkgroupConstExpr") && e.contains("NonExactDivision"), "{e}");
}

#[test]
fn each_const_expr_error_case_at_the_workgroup_site() {
    let cases: [(&str, &str); 7] = [
        ("100 / 32, 1, 1", "NonExactDivision"),
        ("-64 * 2, 1, 1", "Negative"),
        ("0 * 4, 1, 1", "Zero"),
        ("4 / 0, 1, 1", "DivByZero"),
        ("4294967295 * 4294967295 * 2, 1, 1", "Overflow"),
        ("8u32 * 2i32, 1, 1", "BadSuffix"),
        ("4294967296 * 1, 1, 1", "Overflow"),
    ];
    for (wg, want) in cases {
        let e = hir_errors(&wg_kernel(wg));
        assert!(e.contains("WorkgroupConstExpr") && e.contains(want), "@workgroup({wg}): expected {want} in {e}");
    }
    // The dimension is named: Y is 1.
    let e = hir_errors(&wg_kernel("1, 4 / 0, 1"));
    assert!(e.contains("dim: 1"), "{e}");
    // Hex terms and a u32 suffix are accepted.
    assert_eq!(workgroup_of(&wg_kernel("0x10 * 4u32, 1, 1")), [64, 1, 1]);
    // `@complexity(O(n * m))` aside, the original errors are unchanged for sources without operators.
    assert!(hir_errors(&wg_kernel("0, 1, 1")).contains("BadWorkgroupDim"));
}

fn step_kernel(step: &str) -> String {
    format!(
        "@kernel @workgroup(32, 1, 1) fn t(o: buffer[u32]) -> void {{ let g: u32 = gid(0u32); \
         for i in range(0u32, 64u32, {step}) {{ o[g] = i; }} return; }}"
    )
}

fn step_result(step: &str) -> Result<u32, String> {
    let (ast, lex, parse) = axc_parser::parse(&step_kernel(step));
    assert!(lex.is_empty() && parse.is_empty(), "lex {lex:?} parse {parse:?}");
    let (m, errs, _w) = axc_hir::lower_module(&ast);
    if !errs.is_empty() {
        return Err(format!("{errs:?}"));
    }
    let axc_hir::KernelBody::Typed(tb) = &m.kernels[0].body else { panic!("typed body") };
    fn find(stmts: &[axc_hir::HirStmt]) -> Option<u32> {
        for s in stmts {
            if let axc_hir::HirStmt::ForRange(f) = s {
                return Some(f.step.value);
            }
        }
        None
    }
    Ok(find(&tb.stmts).expect("a for loop"))
}

#[test]
fn for_step_chains_fold_with_the_same_function() {
    assert_eq!(step_result("4u32"), Ok(4), "a single literal is unchanged");
    assert_eq!(step_result("8 / 2"), Ok(4));
    assert_eq!(step_result("8 / 4 * 2"), Ok(4), "left to right: (8 / 4) * 2");
    assert_eq!(step_result("(2 * 8)"), Ok(16), "one outer pair of parentheses is accepted");
    assert_eq!(step_result("2u32 * 4u32 * 2u32"), Ok(16));
    let e = step_result("16 / 3 * 3").unwrap_err();
    assert!(e.contains("ForStepConstExpr") && e.contains("NonExactDivision"), "{e}");
    let e = step_result("4294967295 * 4294967295 * 2").unwrap_err();
    assert!(e.contains("ForStepConstExpr") && e.contains("Overflow"), "{e}");
    let e = step_result("8 / 0").unwrap_err();
    assert!(e.contains("DivByZero"), "{e}");
    let e = step_result("0 * 4").unwrap_err();
    assert!(e.contains("Zero"), "{e}");
    // A mixed suffix is the existing ForStepNotU32, as for a single literal.
    let e = step_result("8u32 * 2i32").unwrap_err();
    assert!(e.contains("ForStepNotU32"), "{e}");
    // Not a literal chain: unchanged.
    for bad in ["-4", "2 + 2", "(2 * (4))", "(2 * 4) * 2"] {
        let e = step_result(bad).unwrap_err();
        assert!(e.contains("ForStepNotConstant"), "{bad}: {e}");
    }
}

#[test]
fn textual_path_folds_a_hole_expression_after_substitution() {
    // `@workgroup(?wgx * 2, 1, 1)` with wgx = 16 and 32: the SPIR-V LocalSize and the sidecar say 32 and 64.
    let src = "@kernel @workgroup(?wgx * 2, 1, 1) @strategy { wgx: ?[16, 32] } \
               fn t(o: buffer[u32]) -> void { let g: u32 = gid(0u32); o[g] = g; return; }";
    for (v, want) in [(16_i64, 32_u32), (32, 64)] {
        let a: BTreeMap<String, i64> = std::iter::once(("wgx".to_string(), v)).collect();
        let (bytes, meta) = compile_source_with_assignments_kernel(src, &a, None).unwrap();
        assert_eq!(meta.workgroup_size, [want, 1, 1]);
        let w: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        assert_eq!(local_size_x(&w), want);
    }
    // A negative value substituted textually is the folder's Negative, not a wrap.
    let a: BTreeMap<String, i64> = std::iter::once(("wgx".to_string(), -4)).collect();
    let e = compile_source_with_assignments_kernel(src, &a, None).unwrap_err();
    assert!(format!("{e:?}").contains("Negative"), "{e:?}");
}

fn local_size_x(w: &[u32]) -> u32 {
    let mut i = 5;
    while i < w.len() {
        let wc = (w[i] >> 16) as usize;
        if (w[i] & 0xFFFF) == 16 && wc >= 6 && w[i + 2] == 17 {
            return w[i + 3];
        }
        i += wc;
    }
    panic!("no LocalSize")
}

#[test]
fn the_hir_level_path_keeps_the_expression_and_registers_its_holes() {
    let src = "@kernel @workgroup(?lr * ?tpb, 1, 1) @strategy { lr: ?[64], tpb: ?[2] } \
               fn t(o: buffer[u32]) -> void { let g: u32 = gid(0u32); o[g] = g; return; }";
    let (ast, lex, parse) = axc_parser::parse(src);
    assert!(lex.is_empty() && parse.is_empty());
    let (m, errs, warns) = axc_hir::lower_module(&ast);
    assert!(errs.is_empty(), "{errs:?}");
    assert!(
        !warns.iter().any(|w| format!("{w:?}").contains("UnusedStrategyHole")),
        "both holes are referenced by the expression: {warns:?}"
    );
    let a = &m.kernels[0].annotations;
    assert_eq!(a.workgroup.x, 1, "placeholder while the expression holds holes");
    assert!(a.workgroup_exprs[0].is_some() && a.workgroup_exprs[1].is_none());
    // An undefined hole inside an expression is reported like any other.
    let bad = src.replace("tpb: ?[2]", "other: ?[2]");
    let (ast, _, _) = axc_parser::parse(&bad);
    let (_m, errs, _w) = axc_hir::lower_module(&ast);
    assert!(format!("{errs:?}").contains("UndefinedStrategyHole"), "{errs:?}");
}
