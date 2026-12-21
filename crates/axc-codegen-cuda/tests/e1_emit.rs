//! E1 (AT-3152): the exact emitted text of `@hoist_index_base`, the reserved-name rule, and the emitter's
//! site-hit check. The HIR-level rule cases are in `axc-hir/src/index_base.rs`.

mod common;

use axc_codegen_cuda::{emit_cuda, CudaCodegenError, CudaCodegenOptions, CudaKernelArtifact};
use axc_hir::{HirModule, KernelBody};
use common::{example, module_of};

fn emit_with(src: &str, name: &str, opts: &CudaCodegenOptions) -> CudaKernelArtifact {
    emit_cuda(&module_of(src, name), opts).unwrap_or_else(|e| panic!("{e}"))
}

fn emit(src: &str, name: &str) -> CudaKernelArtifact {
    emit_with(src, name, &CudaCodegenOptions::default())
}

fn checked() -> CudaCodegenOptions {
    CudaCodegenOptions { check_index_wrap: true, ..CudaCodegenOptions::default() }
}

/// The annotated Q4 example at lr256 / tpb1, with its holes substituted the way `--strategy-value` does.
fn q4_source() -> String {
    let a: std::collections::BTreeMap<String, i64> = [("lr".to_owned(), 256), ("tpb".to_owned(), 1)].into_iter().collect();
    axc_driver::substitute_strategy_holes(&example("q4k_matvec_v32.axc"), &a)
}

/// The kernel body lines of the emitted text (after the signature line).
fn body(a: &CudaKernelArtifact) -> Vec<String> {
    let t = &a.source;
    let at = t.find("__global__").unwrap();
    let from = t[at..].find('\n').unwrap() + at + 1;
    t[from..].lines().map(str::to_owned).collect()
}

const F1: &str = "@kernel
@workgroup(32, 1, 1)
@hoist_index_base(x, n)
@hoist_index_base(w, add(n, 4))
fn f1(n: u32, w: readonly_buffer[u32], x: readonly_buffer[f32], y: buffer[f32]) -> void {
    let a: u32 = n;
    let mut t: u32 = n;
    t = t + 1u32;
    let b: u32 = t;
    for i in range(0u32, n) {
        let c: u32 = i;
        y[i] = x[a + i] + x[i + b] + x[b + (b + 1u32)] + x[c + 1u32];
        let q: u32 = w[b + i];
    }
    return;
}";

#[test]
fn at_3152_the_exact_text_of_two_pairs_two_buffers_and_the_non_sites() {
    let a = emit(F1, "f1");
    let b = body(&a);
    let want = [
        "  const unsigned b0_a = p0_n;",
        "  const float* axc_ib0 = p2_x + (unsigned long long)b0_a;",
        "  unsigned b1_t = p0_n;",
        "  b1_t = (b1_t + 1u);",
        "  const unsigned b2_b = b1_t;",
        "  const float* axc_ib1 = p2_x + (unsigned long long)b2_b;",
        "  const unsigned* axc_ib2 = p1_w + (unsigned long long)b2_b;",
    ];
    let at = b.iter().position(|l| l == want[0]).expect("first line");
    assert_eq!(&b[at..at + want.len()], &want);
    // The base on the right is the same text; the other operand is parenthesised as before; `c` is declared inside the
    // loop, so its read keeps the language's form.
    assert!(b.contains(&"      p3_y[b3_i] = (((axc_ib0[b3_i] + axc_ib1[b3_i]) + axc_ib1[(b2_b + 1u)]) + p2_x[(b4_c + 1u)]);".to_owned()), "{b:#?}");
    assert!(b.contains(&"      const unsigned b5_q = axc_ib2[b3_i];".to_owned()));
    assert_eq!(a.meta.schema_version, 1002);
    assert_eq!(a.meta.index_base_hoists.len(), 2);
    assert!(!a.meta.codegen_options.check_index_wrap);
}

#[test]
fn at_3152_the_checked_build_text_and_sidecar() {
    let a = emit_with(F1, "f1", &checked());
    let b = body(&a);
    assert!(b.contains(&"  const unsigned long long axc_ib_bound1 = (unsigned long long)p0_n;".to_owned()), "{b:#?}");
    assert!(b.contains(&"  const unsigned long long axc_ib_bound0 = ((unsigned long long)p0_n + 4ull);".to_owned()));
    assert_eq!(b[0], "  const unsigned long long axc_ib_bound1 = (unsigned long long)p0_n;", "the bound lines are the first lines of the body");
    assert!(a.source.contains("axc_ib_chk(b0_a, b3_i, axc_ib_bound1, 0u)"));
    assert!(a.source.contains("axc_ib_chk(b2_b, (b2_b + 1u), axc_ib_bound1, 2u)"));
    assert!(a.source.contains("axc_ib2[axc_ib_chk(b2_b, b3_i, axc_ib_bound0, 3u)]"));
    assert_eq!(a.source.matches("__assertfail").count(), 1);
    assert!(a.meta.codegen_options.check_index_wrap);
    assert!(!emit(F1, "f1").source.contains("__assertfail"));
    // `div` uses the helper, which the checked build declares.
    let q = emit_with(&q4_source(), "q4k_matvec_v32", &checked());
    assert!(q.source.contains("const unsigned long long axc_ib_bound0 = ((unsigned long long)p0_m * (9ull * axc_ib_div((unsigned long long)p1_k, 256ull)));"), "{}", q.source);
}

#[test]
fn at_3152_a_kernel_without_the_annotation_has_no_axc_ib_and_ignores_the_flag() {
    let src = F1.replace("@hoist_index_base(x, n)\n", "").replace("@hoist_index_base(w, add(n, 4))\n", "");
    let plain = emit(&src, "f1");
    assert!(!plain.source.contains("axc_ib"));
    assert_eq!(plain.meta.schema_version, 1001);
    let flagged = emit_with(&src, "f1", &checked());
    assert_eq!(plain.source, flagged.source);
    assert_eq!(plain.meta, flagged.meta);
    let (j1, j2) = (plain.meta.to_json_pretty().unwrap(), flagged.meta.to_json_pretty().unwrap());
    assert_eq!(j1, j2);
    assert!(!j1.contains("index_base_hoists") && !j1.contains("check_index_wrap"));
}

#[test]
fn at_3152_nested_loops_branch_and_shadow_fixtures() {
    // The pointer line sits inside the outer loop body, where the base is declared.
    let nested = "@kernel @workgroup(32, 1, 1) @hoist_index_base(w, n)
fn nest(n: u32, w: readonly_buffer[u32], y: buffer[u32]) -> void {
    for j in range(0u32, n) {
        let base: u32 = j * 2u32;
        for i in range(0u32, n) { y[i] = w[base + i]; }
    }
    return;
}";
    let b = body(&emit(nested, "nest"));
    let decl = b.iter().position(|l| l.contains("const unsigned b1_base = ")).unwrap();
    assert_eq!(b[decl + 1], "      const unsigned* axc_ib0 = p1_w + (unsigned long long)b1_base;", "{b:#?}");
    assert!(b.iter().any(|l| l.contains("p2_y[b2_i] = axc_ib0[b2_i];")));
    // A base declared in a branch, the read in a loop inside the branch.
    let branch = "@kernel @workgroup(32, 1, 1) @hoist_index_base(w, n)
fn br(n: u32, w: readonly_buffer[u32], y: buffer[u32]) -> void {
    if n > 1u32 {
        let base: u32 = n;
        for i in range(0u32, n) { y[i] = w[base + i]; }
    }
    return;
}";
    let b = body(&emit(branch, "br"));
    assert!(b.contains(&"    const unsigned* axc_ib0 = p1_w + (unsigned long long)b0_base;".to_owned()), "{b:#?}");
    // A shadowing `let` inside the loop: the read after it keeps the language's form (no site at all would be NoSite,
    // so the fixture has one real site before the shadow).
    let shadow = "@kernel @workgroup(32, 1, 1) @hoist_index_base(w, n)
fn sh(n: u32, w: readonly_buffer[u32], y: buffer[u32]) -> void {
    let base: u32 = n;
    for i in range(0u32, n) {
        y[i] = w[base + i];
        let base: u32 = i;
        y[i] = w[base + 1u32];
    }
    return;
}";
    let s = emit(shadow, "sh").source;
    assert!(s.contains("p2_y[b1_i] = axc_ib0[b1_i];"), "{s}");
    assert!(s.contains("p2_y[b1_i] = p1_w[(b2_base + 1u)];"), "{s}");
}

#[test]
fn at_3152_a_vec4_view_emits_the_vector_pointer() {
    let src = q4_source();
    let a = emit(&src, "q4k_matvec_v32");
    let b = body(&a);
    assert!(b.contains(&"  const uint4* axc_ib0 = reinterpret_cast<const uint4*>(p2_w) + (unsigned long long)b8_rbase;".to_owned()), "{b:#?}");
    assert!(a.source.contains("const uint4 axc_v = axc_ib0[b13_vi];"));
    assert!(a.source.contains("const uint4 axc_v = axc_ib0[(9u * b17_fb)];"));
    assert!(!a.source.contains("reinterpret_cast<const uint4*>(p2_w)["));
    let h = &a.meta.index_base_hoists[0];
    assert_eq!((h.param.as_str(), h.sites, h.bound_text.as_str()), ("w", 2, "mul(m, mul(9, div(k, 256)))"));
}

/// Every identifier the emitter writes with the reserved prefix is one of E1's own (A2).
fn assert_reserved_names(text: &str) {
    let mut rest = text;
    while let Some(at) = rest.find("axc_ib") {
        let tail = &rest[at..];
        let id: String = tail.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
        let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
        let ok = id == "axc_ib_div"
            || id == "axc_ib_chk"
            || id.strip_prefix("axc_ib_bound").is_some_and(digits)
            || id.strip_prefix("axc_ib").is_some_and(digits);
        assert!(ok, "emitter-generated name `{id}` is not one of E1's");
        rest = &tail[id.len()..];
    }
}

#[test]
fn at_3152_every_axc_ib_name_is_one_of_e1s() {
    for opts in [CudaCodegenOptions::default(), checked()] {
        assert_reserved_names(&emit_with(F1, "f1", &opts).source);
        let q = q4_source();
        assert_reserved_names(&emit_with(&q, "q4k_matvec_v32", &opts).source);
    }
    // A user identifier is always emitted with a numbered prefix, so a user name cannot be an E1 name.
    let src = "@kernel @workgroup(32, 1, 1) fn u(n: u32, y: buffer[u32]) -> void { let axc_ib0: u32 = n; y[0u32] = axc_ib0; return; }";
    let a = emit(src, "u");
    assert!(a.source.contains("b0_axc_ib0"));
    assert!(!a.source.contains(" axc_ib0 "));
}

#[test]
fn at_3152_the_site_hit_check_fails_closed_on_a_hand_built_table() {
    let mut m: HirModule = module_of(F1, "f1");
    let KernelBody::Typed(tb) = &mut m.kernels[0].body else { panic!() };
    let site = tb.index_base.sites.values().next().unwrap().clone();
    // An unreached key.
    tb.index_base.sites.insert((1_000_000, 1_000_001), site);
    let r = emit_cuda(&m, &CudaCodegenOptions::default());
    assert_eq!(r.unwrap_err(), CudaCodegenError::Internal { what: "index-base site mismatch" });
}

/// QA F-3 (host half): the checked helper's comparison is the contract of design 3.4. `base + index == bound` must trap
/// (`>=`, not `>`), and the sum is formed in 64 bits.
#[test]
fn at_3152_the_checked_helper_text_pins_its_comparison() {
    let src = include_str!("../../axc-runtime-cuda/tests/fixtures/cu_e1_wrap.axc");
    let art = emit_with(src, "cu_e1_wrap", &checked()).source;
    assert!(art.contains("  if ((unsigned long long)base + (unsigned long long)other >= bound) {\n"), "{art}");
    assert!(!art.contains("> bound"), "no strict comparison");
    assert!(art.contains("__assertfail(\"@hoist_index_base: base + index >= bound\""));
    assert!(art.contains("  return other;\n"));
}

/// QA F-7: the emitted text of the AT-3152 fixtures that `axc-hir`'s tests assert only at the HIR level. The kernel is the
/// HIR tests' `kernel()` wrapper (`@hoist_index_base(w, n)`); each case lists the body lines that matter.
#[test]
fn at_3152_emitted_text_of_the_hir_level_fixtures() {
    let k = |stmts: &str| {
        format!("@kernel @workgroup(32,1,1) @hoist_index_base(w, n) fn k(n: u32, m: u32, f: f32, w: readonly_buffer[u32], x: readonly_buffer[f32], y: buffer[u32]) -> void {{ {stmts} return; }}")
    };
    let lines = |stmts: &str| body(&emit(&k(stmts), "k"));
    let ptr = |n: u32, base: &str| format!("const unsigned* axc_ib{n} = p3_w + (unsigned long long){base};");
    let has = |ls: &[String], want: &str| assert!(ls.iter().any(|l| l.trim() == want), "missing `{want}` in {ls:#?}");

    // A `while` loop: the pointer sits before the loop, the read inside it is rewritten.
    let l = lines("let base: u32 = n; let mut i: u32 = 0u32; while i < n { y[i] = w[base + i]; i = i + 1u32; }");
    has(&l, &ptr(0, "b0_base"));
    has(&l, "p5_y[b1_i] = axc_ib0[b1_i];");
    // A base initialised from a `let mut` qualifies (the base itself is the immutable `let`).
    let l = lines("let mut t: u32 = n; t = t + 1u32; let base: u32 = t; for i in range(0u32, n) { y[i] = w[base + i]; }");
    has(&l, &ptr(0, "b1_base"));
    has(&l, "p5_y[b2_i] = axc_ib0[b2_i];");
    // A read outside every loop keeps the language's form; the loop read is rewritten.
    let l = lines("let base: u32 = n; y[0u32] = w[base + 1u32]; for i in range(0u32, n) { y[i] = w[base + i]; }");
    has(&l, "p5_y[0u] = p3_w[(b0_base + 1u)];");
    has(&l, "p5_y[b1_i] = axc_ib0[b1_i];");
    // An other operand that contains the base.
    let l = lines("let base: u32 = n; for i in range(0u32, n) { y[i] = w[base + (base + 1u32)]; }");
    has(&l, "p5_y[b1_i] = axc_ib0[(b0_base + 1u)];");
    // A `while` condition is inside its loop: rewritten.
    let l = lines("let base: u32 = n; let mut i: u32 = 0u32; while w[base + i] < 5u32 { i = i + 1u32; }");
    has(&l, "while ((axc_ib0[b1_i] < 5u)) {");
    // A `for` range bound is outside its own loop but inside the enclosing one: rewritten there (and its use of `base`
    // stays a site of the same pair).
    let l = lines("let base: u32 = n; for j in range(0u32, 2u32) { for i in range(0u32, w[base + 1u32]) { y[i] = w[base + j]; } }");
    has(&l, "const unsigned e2_ = axc_ib0[1u];");
    has(&l, "p5_y[b2_i] = axc_ib0[b1_j];");
    // Non-sites next to a real site: a product, a read with no qualifying operand, a write, and another buffer.
    let l = lines("let base: u32 = n; for i in range(0u32, n) { y[i] = w[base * i] + w[i + 1u32] + w[base + i]; y[base + i] = 1u32; let t: f32 = x[base + i]; }");
    has(&l, "p5_y[b1_i] = ((p3_w[(b0_base * b1_i)] + p3_w[(b1_i + 1u)]) + axc_ib0[b1_i]);");
    has(&l, "p5_y[(b0_base + b1_i)] = 1u;");
    has(&l, "const float b2_t = p4_x[(b0_base + b1_i)];");
}
