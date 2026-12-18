//! Cooperative-matrix VALUE discipline (no GPU needed):
//!
//! 1. a matrix value is never a scalar — a matrix binding or a coopmat builtin result in
//!    any scalar position is a typecheck error, while every legitimate matrix use still
//!    compiles to SPIR-V that spirv-val accepts;
//! 2. a matrix binding cannot be read in or before its own initialiser;
//! 3. a matrix assignment the code generator cannot merge (under `if` / `while`, or in a
//!    nested `for` whose outer loop does not carry it) is a typecheck error;
//! 4. a `coopmat_scale` scalar that depends on a per-invocation builtin is warned about.
//!
//! Each rejected program below used to reach the code generator: it produced SPIR-V that
//! spirv-val rejects, an internal codegen error, or a silently wrong accumulation.

use axc_codegen::{emit_module, CodegenOptions};
use axc_hir::{lower_module, HirWarning};
use axc_parser::parse;

const U32_ACC: &str = "matrix[u32, 16, 16, accumulator]";
const F32_ACC: &str = "matrix[f32, 16, 16, accumulator]";

// ── Helpers ───────────────────────────────────────────────────────────────────

fn lower(src: &str) -> (axc_hir::HirModule, String, Vec<HirWarning>) {
    let (ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty(), "lex errors: {lex_errs:?}\n{src}");
    assert!(parse_errs.is_empty(), "parse errors: {parse_errs:?}\n{src}");
    let (hir, hir_errs, warns) = lower_module(&ast);
    let errs = if hir_errs.is_empty() { String::new() } else { format!("{hir_errs:?}") };
    (hir, errs, warns)
}

/// Compile and validate; returns the warnings.
fn compile_ok(src: &str) -> Vec<HirWarning> {
    use spirv_tools::val::{create as create_validator, Validator};
    use spirv_tools::TargetEnv;
    let (hir, errs, warns) = lower(src);
    assert!(errs.is_empty(), "unexpected typecheck errors: {errs}\nsource:\n{src}");
    let words = emit_module(&hir, &CodegenOptions::default())
        .unwrap_or_else(|e| panic!("codegen must succeed: {e:?}\nsource:\n{src}"));
    create_validator(Some(TargetEnv::Vulkan_1_1))
        .validate(&words, None)
        .unwrap_or_else(|e| panic!("spirv-val Vulkan_1_1 must pass: {e}\nsource:\n{src}"));
    warns
}

/// The source must be rejected by the typechecker with every fragment in its errors.
fn assert_rejected(src: &str, expected_fragments: &[&str]) {
    let (_hir, errs, _warns) = lower(src);
    assert!(!errs.is_empty(), "expected a typecheck error, but the source lowered cleanly:\n{src}");
    for frag in expected_fragments {
        assert!(errs.contains(frag), "expected `{frag}` in the errors; got: {errs}\nsource:\n{src}");
    }
}

/// A kernel with matrices `x`, `y` of type `ty` loaded from `elem` buffers, running `body`.
/// `s: f32`, `n: u32` are scalar parameters; `o_buf` is a writable `elem` buffer.
fn kernel(elem: &str, ty: &str, body: &str) -> String {
    format!(
        r#"
@kernel
@workgroup(32,1,1)
@intent("cooperative-matrix value discipline test")
fn k(s: f32, n: u32, x_buf: readonly_buffer[{elem}], y_buf: readonly_buffer[{elem}], o_buf: buffer[{elem}]) -> void {{
    let x: {ty} = coopmat_load(x_buf, 0u32, 16u32);
    let y: {ty} = coopmat_load(y_buf, 0u32, 16u32);
{body}
    return;
}}
"#
    )
}

/// A kernel with an f16 A, f16 B and f32 accumulator, for `coopmat_mul_add`.
fn mul_add_kernel(body: &str) -> String {
    format!(
        r#"
@kernel
@workgroup(32,1,1)
@intent("cooperative-matrix value discipline test (mul_add)")
fn k(n: u32, a_buf: readonly_buffer[f16], b_buf: readonly_buffer[f16], c_buf: buffer[f32]) -> void {{
    let a: matrix[f16, 16, 16, a] = coopmat_load(a_buf, 0u32, 16u32);
    let b: matrix[f16, 16, 16, b] = coopmat_load(b_buf, 0u32, 16u32);
{body}
    return;
}}
"#
    )
}

// ── 1. A matrix value is never a scalar ───────────────────────────────────────

/// The reviewer's reproducer: `y + 1u32` typechecked because a matrix binding carried a
/// `U32` sentinel type, and spirv-val rejected the emitted OpIAdd.
#[test]
fn matrix_binding_inside_the_scale_scalar_expression_is_rejected() {
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let r: {U32_ACC} = coopmat_scale(x, y + 1u32);
    coopmat_store(r, o_buf, 0u32, 16u32);"#)), &["CoopMatrixInScalarContext", "`y`"]);
    // Deeper in the expression, and on the left.
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let r: {U32_ACC} = coopmat_scale(x, (n * 2u32) + (3u32 - y));"#)),
        &["CoopMatrixInScalarContext", "`y`"]);
    // Directly the matrix (no arithmetic around it).
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let r: {U32_ACC} = coopmat_scale(x, y);"#)), &["CoopMatrixInScalarContext", "`y`"]);
}

/// `let s: u32 = x;` compiled to an OpStore of a matrix id into a u32 variable.
#[test]
fn matrix_binding_cannot_initialise_or_be_assigned_to_a_scalar() {
    assert_rejected(&kernel("u32", U32_ACC, "    let v: u32 = x;"),
        &["CoopMatrixInScalarContext", "`x`"]);
    assert_rejected(&kernel("u32", U32_ACC, "    let mut v: u32 = 0u32;\n    v = x;"),
        &["CoopMatrixInScalarContext", "`x`"]);
    // Not only u32 targets: the sentinel must not leak a second diagnostic either.
    assert_rejected(&kernel("f32", F32_ACC, "    let v: f32 = x;"),
        &["CoopMatrixInScalarContext", "`x`"]);
}

#[test]
fn matrix_binding_is_rejected_in_every_scalar_position() {
    let cases: &[(&str, &str)] = &[
        ("arithmetic", "    let v: u32 = n + x;"),
        ("buffer index", "    let v: u32 = x_buf[x];"),
        ("buffer write index", "    o_buf[x] = 1u32;"),
        ("buffer write value", "    o_buf[0u32] = x;"),
        ("comparison in a condition", "    if x == 0u32 { o_buf[0u32] = 1u32; }"),
        ("while condition", "    while x < n { o_buf[0u32] = 1u32; }"),
        ("for bound", "    for i in range(0u32, x) { o_buf[i] = 1u32; }"),
        ("scalar cast argument", "    let v: f32 = f32_from_u32(x);"),
        ("bitwise builtin argument", "    let v: u32 = band(x, 1u32);"),
        ("coopmat_load offset", &format!("    let z: {U32_ACC} = coopmat_load(x_buf, x, 16u32);")),
        ("coopmat_load stride", &format!("    let z: {U32_ACC} = coopmat_load(x_buf, 0u32, y);")),
        ("coopmat_store offset", "    coopmat_store(x, o_buf, y, 16u32);"),
        ("unary minus", "    let v: u32 = n + (0u32 - (x));"),
    ];
    for (what, body) in cases {
        let src = kernel("u32", U32_ACC, body);
        let (_hir, errs, _warns) = lower(&src);
        assert!(
            errs.contains("CoopMatrixInScalarContext"),
            "{what}: expected CoopMatrixInScalarContext; got: {errs}\nsource:\n{src}"
        );
    }
}

/// `coopmat_mul_add` takes its type from its operands, so it typechecked in scalar
/// position and its matrix result was stored into a scalar variable.
#[test]
fn coopmat_builtin_result_is_rejected_in_scalar_position() {
    assert_rejected(&mul_add_kernel(r#"
    let acc: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let v: u32 = coopmat_mul_add(a, b, acc);"#),
        &["CoopMatrixInScalarContext", "coopmat_mul_add"]);
    assert_rejected(&mul_add_kernel(r#"
    let acc: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let v: u32 = n + coopmat_mul_add(a, b, acc);"#),
        &["CoopMatrixInScalarContext", "coopmat_mul_add"]);
    // The element-wise builtins were already rejected in scalar position; keep them so.
    assert_rejected(&kernel("u32", U32_ACC, "    let v: u32 = n + coopmat_add(x, y);"),
        &["CoopMatrixBuiltinRequiresExpectedType", "coopmat_add"]);
}

/// The other direction: a scalar expression is not a matrix. It used to bind a scalar
/// SSA id to a matrix-typed name.
#[test]
fn scalar_expression_cannot_initialise_or_be_assigned_to_a_matrix() {
    for init in ["5u32", "n", "n + 1u32", "x_buf[0u32]", "band(n, 1u32)", "(n)"] {
        assert_rejected(&kernel("u32", U32_ACC, &format!("    let z: {U32_ACC} = {init};")),
            &[if init == "n" || init == "(n)" { "TypeMismatch" } else { "CoopMatInitNotMatrix" }]);
    }
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let mut z: {U32_ACC} = coopmat_zero();
    z = n * 2u32;"#)), &["CoopMatInitNotMatrix"]);
}

/// Every legitimate matrix use keeps compiling to valid SPIR-V.
#[test]
fn legitimate_matrix_uses_still_compile() {
    // Operand of every element-wise builtin, nested calls, parenthesised operands.
    compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let r: {U32_ACC} = coopmat_add((x), coopmat_mul(y, coopmat_sub((x), y)));
    let q: {U32_ACC} = coopmat_scale((r), n + 1u32);
    coopmat_store(q, o_buf, 0u32, 16u32);"#)));
    // Copy to a binding of the identical type (bare and parenthesised), then use the copy.
    compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let c: {U32_ACC} = x;
    let d: {U32_ACC} = (y);
    let r: {U32_ACC} = coopmat_add(c, d);
    coopmat_store(r, o_buf, 0u32, 16u32);"#)));
    // Assignment from a binding and from a builtin, in straight-line code.
    compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let mut r: {U32_ACC} = coopmat_zero();
    r = x;
    r = coopmat_add(r, y);
    r = (coopmat_mul(r, r));
    coopmat_store(r, o_buf, 0u32, 16u32);"#)));
    // Loop-carried update, with a scalar derived from the induction variable.
    compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let mut total: {U32_ACC} = coopmat_zero();
    for g in range(0u32, 4u32) {{
        total = coopmat_add(total, coopmat_scale(x, g + n));
    }}
    coopmat_store(total, o_buf, 0u32, 16u32);"#)));
    // Conversion, whose type comes from the declared target.
    compile_ok(&kernel("u32", U32_ACC, r#"
    let f: matrix[f32, 16, 16, accumulator] = coopmat_convert(x);
    let g: matrix[f32, 16, 16, accumulator] = coopmat_scale(coopmat_neg(f), s);
    let u: matrix[u32, 16, 16, accumulator] = coopmat_convert(g);
    coopmat_store(u, o_buf, 0u32, 16u32);"#));
    // coopmat_mul_add: initialiser, loop-carried assignment and nested operand.
    compile_ok(&mul_add_kernel(r#"
    let mut acc: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    for g in range(0u32, n) {
        acc = coopmat_mul_add((a), b, acc);
    }
    let twice: matrix[f32, 16, 16, accumulator] = coopmat_add(acc, coopmat_mul_add(a, b, acc));
    coopmat_store(twice, c_buf, 0u32, 16u32);"#));
}

// ── 2. Use before initialisation ──────────────────────────────────────────────

/// `let r: matrix[...] = coopmat_add(r, r);` typechecked (top-level lets are
/// pre-registered) and failed in the code generator with an internal error.
#[test]
fn self_reference_in_a_matrix_initialiser_is_a_typecheck_error() {
    for init in ["coopmat_add(r, r)", "coopmat_neg(r)", "coopmat_scale(r, 2u32)", "r", "(r)",
                 "coopmat_add(x, coopmat_mul(r, y))"] {
        assert_rejected(&kernel("u32", U32_ACC, &format!("    let r: {U32_ACC} = {init};")),
            &["CoopMatUsedBeforeInit", "\"r\""]);
    }
    assert_rejected(&kernel("u32", U32_ACC, r#"
    let f: matrix[f32, 16, 16, accumulator] = coopmat_convert(f);"#),
        &["CoopMatUsedBeforeInit", "\"f\""]);
    assert_rejected(&mul_add_kernel(r#"
    let acc: matrix[f32, 16, 16, accumulator] = coopmat_mul_add(a, b, acc);"#),
        &["CoopMatUsedBeforeInit", "\"acc\""]);
}

#[test]
fn forward_reference_to_a_later_matrix_is_a_typecheck_error() {
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let r: {U32_ACC} = coopmat_add(x, later);
    let later: {U32_ACC} = coopmat_zero();"#)), &["CoopMatUsedBeforeInit", "\"later\""]);
    // From a nested block, and through coopmat_store.
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    for g in range(0u32, 2u32) {{
        let t: {U32_ACC} = coopmat_add(x, later);
    }}
    let later: {U32_ACC} = coopmat_zero();"#)), &["CoopMatUsedBeforeInit", "\"later\""]);
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    coopmat_store(later, o_buf, 0u32, 16u32);
    let later: {U32_ACC} = coopmat_zero();"#)), &["CoopMatUsedBeforeInit", "\"later\""]);
    // A self-reference in a nested block has no outer binding to fall back on.
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    for g in range(0u32, 2u32) {{
        let t: {U32_ACC} = coopmat_add(t, x);
    }}"#)), &["UnknownBinding", "\"t\""]);
}

/// Once initialised, the binding is usable (the check is not sticky).
#[test]
fn matrix_is_usable_after_its_initialiser() {
    compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let r: {U32_ACC} = coopmat_add(x, y);
    let q: {U32_ACC} = coopmat_add(r, r);
    coopmat_store(q, o_buf, 0u32, 16u32);"#)));
}

// ── 3. Assignments the code generator cannot merge ────────────────────────────

/// Assigning a matrix under `if` emitted an SSA id that does not dominate the uses after
/// the merge block.
#[test]
fn matrix_assignment_inside_if_or_else_is_rejected() {
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let mut r: {U32_ACC} = coopmat_zero();
    if n > 3u32 {{
        r = coopmat_add(x, y);
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)), &["CoopMatAssignNotMergeable", "InsideIf", "\"r\""]);
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let mut r: {U32_ACC} = coopmat_zero();
    if n > 3u32 {{
        o_buf[0u32] = 1u32;
    }} else {{
        r = x;
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)), &["CoopMatAssignNotMergeable", "InsideIf"]);
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let mut r: {U32_ACC} = coopmat_zero();
    if n > 3u32 {{
        o_buf[0u32] = 1u32;
    }} else if n > 1u32 {{
        r = coopmat_scale(x, 2u32);
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)), &["CoopMatAssignNotMergeable", "InsideIf"]);
    // Pre-existing with coopmat_mul_add as well.
    assert_rejected(&mul_add_kernel(r#"
    let mut acc: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    if n > 3u32 {
        acc = coopmat_mul_add(a, b, acc);
    }
    coopmat_store(acc, c_buf, 0u32, 16u32);"#), &["CoopMatAssignNotMergeable", "InsideIf", "\"acc\""]);
    // An `if` inside a `for`: the conditional update cannot feed the loop phi.
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let mut r: {U32_ACC} = coopmat_zero();
    for g in range(0u32, 4u32) {{
        r = coopmat_add(r, x);
        if g > 1u32 {{
            r = coopmat_add(r, y);
        }}
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)), &["CoopMatAssignNotMergeable", "InsideIf"]);
}

#[test]
fn matrix_assignment_inside_while_is_rejected() {
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let mut r: {U32_ACC} = coopmat_zero();
    let mut i: u32 = 0u32;
    while i < n {{
        r = coopmat_add(r, x);
        i = i + 1u32;
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)), &["CoopMatAssignNotMergeable", "InsideWhile", "\"r\""]);
    // A `for` inside the `while` does not help: the `while` still has no phi.
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let mut r: {U32_ACC} = coopmat_zero();
    let mut i: u32 = 0u32;
    while i < n {{
        for g in range(0u32, 2u32) {{
            r = coopmat_add(r, x);
        }}
        i = i + 1u32;
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)), &["CoopMatAssignNotMergeable", "InsideWhile"]);
}

/// Valid SPIR-V but wrong values: the outer loop has no phi, so the inner loop restarts
/// from the pre-loop value on every outer iteration (DESIGN.md §3.1.19, M3.6 r1).
#[test]
fn nested_for_assignment_needs_the_outer_loop_to_carry_the_matrix() {
    assert_rejected(&kernel("u32", U32_ACC, &format!(r#"
    let mut r: {U32_ACC} = coopmat_zero();
    for outer in range(0u32, 4u32) {{
        for inner in range(0u32, 4u32) {{
            r = coopmat_add(r, x);
        }}
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)),
        &["CoopMatAssignNotMergeable", "OuterForDoesNotAssign", "\"r\""]);
}

#[test]
fn mergeable_matrix_assignments_still_compile() {
    // Top level of a `for` body (the supported loop-carried update).
    compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let mut r: {U32_ACC} = coopmat_zero();
    for g in range(0u32, 4u32) {{
        r = coopmat_add(r, x);
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)));
    // Nested `for` loops where the outer body assigns the matrix at its top level too.
    compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let mut r: {U32_ACC} = coopmat_zero();
    for outer in range(0u32, 4u32) {{
        for inner in range(0u32, 4u32) {{
            r = coopmat_add(r, x);
        }}
        r = coopmat_add(r, y);
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)));
    // Declared INSIDE the construct: nothing to merge.
    compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    if n > 3u32 {{
        let mut t: {U32_ACC} = coopmat_zero();
        t = coopmat_add(t, x);
        coopmat_store(t, o_buf, 0u32, 16u32);
    }}
    let mut i: u32 = 0u32;
    while i < n {{
        let mut w: {U32_ACC} = coopmat_zero();
        w = y;
        for g in range(0u32, 2u32) {{
            w = coopmat_add(w, x);
        }}
        coopmat_store(w, o_buf, 0u32, 16u32);
        i = i + 1u32;
    }}
    for outer in range(0u32, 2u32) {{
        let mut acc: {U32_ACC} = coopmat_zero();
        for inner in range(0u32, 2u32) {{
            acc = coopmat_add(acc, x);
        }}
        coopmat_store(acc, o_buf, 0u32, 16u32);
    }}"#)));
    // Reading (not assigning) an outer matrix inside `if` / `while` is fine.
    compile_ok(&kernel("u32", U32_ACC, r#"
    if n > 3u32 {
        coopmat_store(x, o_buf, 0u32, 16u32);
    }"#));
}

// ── 4. coopmat_scale scalar uniformity (warning) ──────────────────────────────

fn scale_uniformity_warnings(warns: &[HirWarning]) -> usize {
    warns.iter().filter(|w| matches!(w, HirWarning::CoopMatScaleScalarNotProvablyUniform { .. })).count()
}

/// The reviewer's reproducer: a scalar read at the lane's own index.
#[test]
fn scale_scalar_depending_on_a_per_invocation_builtin_is_warned() {
    let cases: &[&str] = &[
        "coopmat_scale(x, x_buf[local_invocation_id(0u32)])",
        "coopmat_scale(x, gid(0u32))",
        "coopmat_scale(x, n + subgroup_invocation_id())",
        "coopmat_add(y, coopmat_scale(x, x_buf[gid(0u32) / 32u32]))",
    ];
    for expr in cases {
        let warns = compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let r: {U32_ACC} = {expr};
    coopmat_store(r, o_buf, 0u32, 16u32);"#)));
        assert_eq!(scale_uniformity_warnings(&warns), 1, "{expr}: warnings: {warns:?}");
    }
    // Through local bindings, including one assigned after its first use in a loop.
    let warns = compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let lane: u32 = local_invocation_id(0u32);
    let mut k: u32 = 1u32;
    let mut r: {U32_ACC} = coopmat_zero();
    for g in range(0u32, 4u32) {{
        r = coopmat_scale(x, k);
        k = k + lane;
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)));
    assert_eq!(scale_uniformity_warnings(&warns), 1, "warnings: {warns:?}");
}

#[test]
fn scale_scalar_from_uniform_sources_is_not_warned() {
    let cases: &[&str] = &[
        "coopmat_scale(x, 3u32)",
        "coopmat_scale(x, n * 2u32)",
        "coopmat_scale(x, x_buf[n])",
        "coopmat_scale(x, subgroup_size())",
        // The escape hatch: uniform by construction, whatever the argument.
        "coopmat_scale(x, subgroup_broadcast_first(x_buf[gid(0u32) / 32u32]))",
    ];
    for expr in cases {
        let warns = compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let r: {U32_ACC} = {expr};
    coopmat_store(r, o_buf, 0u32, 16u32);"#)));
        assert_eq!(scale_uniformity_warnings(&warns), 0, "{expr}: warnings: {warns:?}");
    }
    // A per-invocation value used elsewhere does not taint an unrelated scalar.
    let warns = compile_ok(&kernel("u32", U32_ACC, &format!(r#"
    let lane: u32 = local_invocation_id(0u32);
    o_buf[lane] = 1u32;
    let mut r: {U32_ACC} = coopmat_zero();
    for g in range(0u32, 4u32) {{
        r = coopmat_scale(x, g + n);
    }}
    coopmat_store(r, o_buf, 0u32, 16u32);"#)));
    assert_eq!(scale_uniformity_warnings(&warns), 0, "warnings: {warns:?}");
}
