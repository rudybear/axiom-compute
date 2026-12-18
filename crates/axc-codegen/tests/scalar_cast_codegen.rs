//! Explicit scalar conversion builtins and the GLSL.std.450 f32 helpers: typecheck
//! diagnostics, SPIR-V lowering and spirv-val validation (no GPU needed).
//!
//! Builtins covered: `f32_from_f16`, `f32_from_i32`, `i32_from_f32`, `u32_from_f32`,
//! `i32_from_u32`, `u32_from_i32`, `u8_from_u32`, `i8_from_i32`, `u32_from_u8`,
//! `i32_from_i8`, and `floor`, `round`, `abs`, `fmin`, `fmax`.
//!
//! GPU execution of the same builtins is in
//! `crates/axc-driver/tests/dispatch_scalar_casts.rs`.

use axc_codegen::{emit_module, CodegenOptions};
use axc_hir::cast::ScalarCastBuiltin;
use axc_hir::lower_module;
use axc_parser::parse;
use rspirv::spirv::{Capability, Op};

// ── Helpers ───────────────────────────────────────────────────────────────────

fn compile_ok(src: &str) -> Vec<u32> {
    let (ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty(), "lex errors: {lex_errs:?}\nsource:\n{src}");
    assert!(parse_errs.is_empty(), "parse errors: {parse_errs:?}\nsource:\n{src}");
    let (hir, hir_errs, _warns) = lower_module(&ast);
    assert!(hir_errs.is_empty(), "hir errors: {hir_errs:?}\nsource:\n{src}");
    let words = emit_module(&hir, &CodegenOptions::default()).expect("codegen must succeed");
    spirv_val_check(&words);
    words
}

fn spirv_val_check(words: &[u32]) {
    use spirv_tools::val::{create as create_validator, Validator};
    use spirv_tools::TargetEnv;
    let validator = create_validator(Some(TargetEnv::Vulkan_1_1));
    validator.validate(words, None).expect("spirv-val Vulkan_1_1 must pass");
}

/// Lower a source that must parse but fail typechecking; returns the rendered
/// (`Display`) messages and the `Debug` text of the errors.
fn hir_errors(src: &str) -> (Vec<String>, String) {
    let (ast, lex_errs, parse_errs) = parse(src);
    assert!(lex_errs.is_empty(), "lex errors: {lex_errs:?}");
    assert!(parse_errs.is_empty(), "parse errors: {parse_errs:?}\nsource:\n{src}");
    let (_hir, hir_errs, _warns) = lower_module(&ast);
    assert!(!hir_errs.is_empty(), "expected a typecheck error, but the source lowered cleanly:\n{src}");
    let rendered: Vec<String> = hir_errs
        .iter()
        .map(|e| match e {
            axc_hir::HirError::Typecheck(t) => t.to_string(),
            other => other.to_string(),
        })
        .collect();
    (rendered, format!("{hir_errs:?}"))
}

/// Assert the source is rejected, with every fragment present in the rendered messages
/// or the Debug text of the errors.
fn assert_rejected(src: &str, expected_fragments: &[&str]) {
    let (rendered, debug) = hir_errors(src);
    let all: String = format!("{}\n{debug}", rendered.join("\n"));
    for frag in expected_fragments {
        assert!(all.contains(frag), "expected `{frag}` in the errors; got:\n{all}\nsource:\n{src}");
    }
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

fn opcode(inst: &[u32]) -> u32 {
    inst[0] & 0xFFFF
}

fn with_op(words: &[u32], op: Op) -> Vec<&[u32]> {
    insts(words).into_iter().filter(|i| opcode(i) == op as u32).collect()
}

fn has_capability(words: &[u32], cap: Capability) -> bool {
    with_op(words, Op::Capability).iter().any(|i| i[1] == cap as u32)
}

/// The names of all declared `OpExtension`s.
fn extensions(words: &[u32]) -> Vec<String> {
    with_op(words, Op::Extension)
        .iter()
        .map(|i| {
            let bytes: Vec<u8> = i[1..].iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
            String::from_utf8(bytes).expect("extension name is UTF-8")
        })
        .collect()
}

/// The type id of the scalar type named `ty` ("i8", "u32", "f16", ...), if declared.
fn scalar_type_id(words: &[u32], ty: &str) -> Option<u32> {
    let width: u32 = ty[1..].parse().expect("type name like i8 / u32 / f16");
    insts(words).into_iter().find_map(|i| {
        let matches = match ty.as_bytes()[0] {
            b'f' => opcode(i) == Op::TypeFloat as u32 && i[2] == width,
            b'i' => opcode(i) == Op::TypeInt as u32 && i[2] == width && i[3] == 1,
            b'u' => opcode(i) == Op::TypeInt as u32 && i[2] == width && i[3] == 0,
            _ => false,
        };
        matches.then_some(i[1])
    })
}

/// The result type id of the instruction that defines `id`.
fn type_of_value(words: &[u32], id: u32) -> u32 {
    insts(words)
        .into_iter()
        .find(|i| {
            // Every value-producing instruction used as a cast operand here
            // (OpLoad, conversions, OpExtInst, arithmetic) has the result id at word 2.
            i.len() >= 3
                && i[2] == id
                && ![Op::Decorate as u32, Op::MemberDecorate as u32, Op::Name as u32, Op::Store as u32]
                    .contains(&opcode(i))
        })
        .unwrap_or_else(|| panic!("no instruction defines %{id}"))[1]
}

/// A kernel applying `name` to one element read from a `from` buffer and storing the
/// result into a `to` buffer: the smallest program exercising the conversion.
fn cast_kernel(name: &str, from: &str, to: &str) -> String {
    format!(
        r#"
@kernel
@workgroup(1,1,1)
@intent("{name} codegen anchor")
@complexity(O(1))
fn k(inp: readonly_buffer[{from}], out: buffer[{to}]) -> void {{
    out[0u32] = {name}(inp[0u32]);
    return;
}}
"#
    )
}

fn expected_op(cast: ScalarCastBuiltin) -> Op {
    // Spelled out independently of `ScalarCastBuiltin::kind` so a wrong table entry fails.
    match cast.source_name() {
        "f32_from_f16" => Op::FConvert,
        "f32_from_i32" => Op::ConvertSToF,
        "i32_from_f32" => Op::ConvertFToS,
        "u32_from_f32" => Op::ConvertFToU,
        "i32_from_u32" | "u32_from_i32" => Op::Bitcast,
        "u8_from_u32" | "u32_from_u8" => Op::UConvert,
        "i8_from_i32" | "i32_from_i8" => Op::SConvert,
        other => panic!("no expected op for {other}"),
    }
}

// ── Lowering ──────────────────────────────────────────────────────────────────

/// Every conversion lowers to exactly one instruction of the right opcode whose result
/// and operand types are the ones its name spells, and the module passes spirv-val.
#[test]
fn every_scalar_cast_lowers_to_its_single_conversion_instruction() {
    const ALL_CONVERSION_OPS: [Op; 8] = [
        Op::FConvert, Op::ConvertSToF, Op::ConvertFToS, Op::ConvertFToU,
        Op::ConvertUToF, Op::Bitcast, Op::UConvert, Op::SConvert,
    ];
    for cast in ScalarCastBuiltin::ALL {
        let name = cast.source_name();
        let (to, from) = name.split_once("_from_").expect("<to>_from_<from>");
        let words = compile_ok(&cast_kernel(name, from, to));

        let op = expected_op(cast);
        for other in ALL_CONVERSION_OPS {
            let found = with_op(&words, other);
            let want: usize = usize::from(other == op);
            assert_eq!(found.len(), want, "{name}: expected {want} {other:?}, found {}", found.len());
        }
        let inst = with_op(&words, op)[0];
        let to_id = scalar_type_id(&words, to).unwrap_or_else(|| panic!("{name}: no {to} type"));
        let from_id = scalar_type_id(&words, from).unwrap_or_else(|| panic!("{name}: no {from} type"));
        assert_eq!(inst.len(), 4, "{name}: {op:?} must have exactly one operand");
        assert_eq!(inst[1], to_id, "{name}: result type must be {to}");
        assert_eq!(type_of_value(&words, inst[3]), from_id, "{name}: operand type must be {from}");

        let eight_bit = from.ends_with('8') || to.ends_with('8');
        assert_eq!(has_capability(&words, Capability::Int8), eight_bit, "{name}: Int8 capability");
        assert_eq!(
            has_capability(&words, Capability::Float16),
            from == "f16",
            "{name}: Float16 capability"
        );
    }
}

/// An 8-bit value that never touches an 8-bit buffer still declares `Int8`, and does
/// NOT pull in the 8-bit storage capability or extension.
#[test]
fn register_only_8bit_cast_declares_int8_without_8bit_storage() {
    let words = compile_ok(r#"
@kernel
@workgroup(1,1,1)
@intent("8-bit round trip in registers")
@complexity(O(1))
fn k(inp: readonly_buffer[u32], si: readonly_buffer[i32], out: buffer[u32], so: buffer[i32]) -> void {
    out[0u32] = u32_from_u8(u8_from_u32(inp[0u32]));
    so[0u32] = i32_from_i8(i8_from_i32(si[0u32]));
    return;
}
"#);
    assert!(has_capability(&words, Capability::Int8), "Int8 must be declared");
    assert!(!has_capability(&words, Capability::StorageBuffer8BitAccess), "no 8-bit buffer is used");
    assert!(
        !extensions(&words).iter().any(|e| e == "SPV_KHR_8bit_storage"),
        "SPV_KHR_8bit_storage must not be declared: {:?}", extensions(&words)
    );
    assert_eq!(with_op(&words, Op::UConvert).len(), 2, "narrow + widen");
    assert_eq!(with_op(&words, Op::SConvert).len(), 2, "narrow + widen");
}

/// An f16 value that never touches an f16 buffer declares `Float16` without the 16-bit
/// storage capability.
#[test]
fn register_only_f16_widening_declares_float16_without_16bit_storage() {
    let words = compile_ok(r#"
@kernel
@workgroup(1,1,1)
@intent("f32 -> f16 -> f32 in registers")
@complexity(O(1))
fn k(inp: readonly_buffer[f32], out: buffer[f32]) -> void {
    out[0u32] = f32_from_f16(f32_to_f16(inp[0u32]));
    return;
}
"#);
    assert!(has_capability(&words, Capability::Float16));
    assert!(!has_capability(&words, Capability::StorageBuffer16BitAccess));
    assert_eq!(with_op(&words, Op::FConvert).len(), 2);
}

/// Narrowed values can be stored to every kind of 8-bit element: a buffer, a
/// `shared[u8, N]` / `shared[i8, N]` array and a local `array[u8, N]`.
#[test]
fn narrowed_values_store_into_buffer_shared_and_local_8bit_elements() {
    let words = compile_ok(r#"
@kernel
@workgroup(32,1,1)
@intent("store narrowed values into 8-bit elements")
@complexity(O(1))
fn k(w: readonly_buffer[u32], ob: buffer[u8], os: buffer[i8]) -> void {
    shared codes: shared[u8, 32];
    shared signed_codes: shared[i8, 32];
    array scratch: array[u8, 4];
    let t: u32 = local_invocation_id(0u32);
    let x: u32 = w[t];
    codes[t] = u8_from_u32(band(x, 15u32));
    signed_codes[t] = i8_from_i32(i32_from_u32(band(x, 15u32)) - 8i32);
    scratch[0u32] = u8_from_u32(lshr(x, 4u32));
    workgroup_barrier();
    ob[t] = codes[31u32 - t];
    os[t] = signed_codes[31u32 - t];
    ob[32u32 + t] = scratch[0u32];
    return;
}
"#);
    assert!(has_capability(&words, Capability::Int8));
    assert!(has_capability(&words, Capability::StorageBuffer8BitAccess));
    assert!(extensions(&words).iter().any(|e| e == "SPV_KHR_8bit_storage"));
    assert_eq!(with_op(&words, Op::UConvert).len(), 2);
    assert_eq!(with_op(&words, Op::SConvert).len(), 1);
    assert_eq!(with_op(&words, Op::Bitcast).len(), 1);
}

/// The quantization chain from the GPU test validates and uses the expected instructions.
#[test]
fn quantize_chain_lowers_and_validates() {
    let words = compile_ok(r#"
@kernel
@workgroup(64,1,1)
@intent("quantize f16 activations to int8")
@complexity(O(n))
fn quantize(n: u32, scale: f32, x: readonly_buffer[f16], q: buffer[i8]) -> void {
    let i: u32 = gid(0);
    if i < n {
        let v: f32 = f32_from_f16(x[i]);
        let c: f32 = fmax(fmin(round(v * scale), 127.0f32), -128.0f32);
        q[i] = i8_from_i32(i32_from_f32(c));
    }
    return;
}
"#);
    assert_eq!(with_op(&words, Op::FConvert).len(), 1);
    assert_eq!(with_op(&words, Op::ConvertFToS).len(), 1);
    assert_eq!(with_op(&words, Op::SConvert).len(), 1);
    assert_eq!(with_op(&words, Op::ExtInst).len(), 3);
}

/// `floor` / `round` / `abs` / `fmin` / `fmax` lower to OpExtInst with the GLSL.std.450
/// instruction numbers Floor=8, RoundEven=2, FAbs=4, FMin=37, FMax=40, all on f32, and
/// share ONE OpExtInstImport (with `exp`).
#[test]
fn f32_helpers_lower_to_the_right_glsl450_instructions() {
    let words = compile_ok(r#"
@kernel
@workgroup(1,1,1)
@intent("GLSL.std.450 f32 helpers")
@complexity(O(1))
fn k(inp: readonly_buffer[f32], out: buffer[f32]) -> void {
    let x: f32 = inp[0u32];
    let y: f32 = inp[1u32];
    out[0u32] = floor(x);
    out[1u32] = round(x);
    out[2u32] = abs(x);
    out[3u32] = fmin(x, y);
    out[4u32] = fmax(x, y);
    out[5u32] = exp(x);
    return;
}
"#);
    let imports = with_op(&words, Op::ExtInstImport);
    assert_eq!(imports.len(), 1, "exactly one OpExtInstImport");
    let set_id = imports[0][1];
    let f32_id = scalar_type_id(&words, "f32").expect("f32 type");

    let ext: Vec<&[u32]> = with_op(&words, Op::ExtInst);
    // (GLSL.std.450 instruction number, operand count), in source order.
    let want: [(u32, usize); 6] = [(8, 1), (2, 1), (4, 1), (37, 2), (40, 2), (27, 1)];
    assert_eq!(ext.len(), want.len());
    for (inst, (number, operands)) in ext.iter().zip(want) {
        assert_eq!(inst[1], f32_id, "result type must be f32");
        assert_eq!(inst[3], set_id, "must reference the single GLSL.std.450 import");
        assert_eq!(inst[4], number, "GLSL.std.450 instruction number");
        assert_eq!(inst.len(), 5 + operands, "operand count for instruction {number}");
    }
    // The two operands of fmin / fmax are distinct values (x and y), not x twice.
    assert_ne!(ext[3][5], ext[3][6]);
    assert_ne!(ext[4][5], ext[4][6]);
}

// ── Diagnostics ───────────────────────────────────────────────────────────────

fn body_kernel(params: &str, body: &str) -> String {
    format!(
        "@kernel @workgroup(32,1,1) @intent(\"diag\") @complexity(O(1))\nfn k({params}) -> void {{\n{body}\n    return;\n}}\n"
    )
}

/// Every conversion rejects an argument of the wrong type, naming the builtin, the
/// required type and the type it got.
#[test]
fn every_scalar_cast_rejects_a_wrong_argument_type() {
    for cast in ScalarCastBuiltin::ALL {
        let name = cast.source_name();
        let (to, from) = name.split_once("_from_").expect("<to>_from_<from>");
        // A buffer whose element type differs from the required argument type.
        let wrong = if from == "f32" { "u32" } else { "f32" };
        let src = body_kernel(
            &format!("inp: readonly_buffer[{wrong}], out: buffer[{to}]"),
            &format!("    out[0u32] = {name}(inp[0u32]);"),
        );
        let (rendered, debug) = hir_errors(&src);
        assert!(debug.contains("ScalarCastArgTypeMismatch"), "{name}: {debug}");
        let msg = rendered
            .iter()
            .find(|m| m.contains("requires a"))
            .unwrap_or_else(|| panic!("{name}: no cast diagnostic in {rendered:?}"));
        assert!(msg.contains(&format!("`{name}`")), "{name}: {msg}");
        assert!(msg.contains(&format!("requires a `{from}` argument")), "{name}: {msg}");
        assert!(msg.contains(&format!("got `{wrong}`")), "{name}: {msg}");
    }
}

/// The float-to-integer diagnostics state the undefined out-of-range behaviour.
#[test]
fn float_to_int_diagnostics_document_the_undefined_range() {
    for (name, fragments) in [
        ("i32_from_f32", ["truncates toward zero", "undefined", "[-2^31, 2^31)"]),
        ("u32_from_f32", ["truncates toward zero", "undefined", "negative"]),
    ] {
        let src = body_kernel(
            "inp: readonly_buffer[f16], out: buffer[u32]",
            &format!("    out[0u32] = {name}(inp[0u32]);"),
        );
        let (rendered, _) = hir_errors(&src);
        let msg = rendered.iter().find(|m| m.contains("requires a")).expect("cast diagnostic");
        for frag in fragments {
            assert!(msg.contains(frag), "{name}: expected `{frag}` in: {msg}");
        }
    }
}

#[test]
fn narrowing_diagnostic_says_low_8_bits_and_mixed_sign_pairs_do_not_exist() {
    // i8_from_i32 on a u32: the message says what the builtin does.
    assert_rejected(
        &body_kernel("inp: readonly_buffer[u32], out: buffer[i8]", "    out[0u32] = i8_from_i32(inp[0u32]);"),
        &["ScalarCastArgTypeMismatch", "keeps the low 8 bits", "requires a `i32` argument; got `u32`"],
    );
    // There is no sign-changing width conversion: the name is simply not a builtin.
    for name in ["i8_from_u32", "u8_from_i32", "i32_from_u8", "u32_from_i8"] {
        assert!(ScalarCastBuiltin::from_source_name(name).is_none(), "{name}");
    }
}

#[test]
fn scalar_cast_arity_is_checked() {
    assert_rejected(
        &body_kernel("out: buffer[i32]", "    out[0u32] = i32_from_f32();"),
        &["ScalarCastWrongArity", "`i32_from_f32` builtin expects 1 argument; got 0"],
    );
    assert_rejected(
        &body_kernel("out: buffer[u8]", "    out[0u32] = u8_from_u32(1u32, 2u32);"),
        &["ScalarCastWrongArity", "got 2"],
    );
}

#[test]
fn scalar_cast_and_helper_names_are_reserved() {
    assert_rejected(
        &body_kernel("out: buffer[f32]", "    let i32_from_f32: f32 = 1.0f32;\n    out[0u32] = 1.0f32;"),
        &["ReservedScalarCastBuiltinName"],
    );
    for name in ["floor", "round", "abs", "fmin", "fmax"] {
        assert_rejected(
            &body_kernel("out: buffer[f32]", &format!("    let {name}: f32 = 1.0f32;\n    out[0u32] = 1.0f32;")),
            &["ReservedExtInstBuiltinName"],
        );
    }
    // `min` / `max` stay ordinary identifiers (shipped kernels use `min` as a variable).
    compile_ok(&body_kernel(
        "out: buffer[f32]",
        "    let min: f32 = 1.0f32;\n    let max: f32 = 2.0f32;\n    out[0u32] = fmin(min, max);",
    ));
}

/// A conversion's result type is fixed by its name: using it where another type is
/// required is an error, never a silent re-typing.
#[test]
fn cast_result_cannot_be_used_as_another_type() {
    // 8-bit result bound to a 32-bit `let`.
    assert_rejected(
        &body_kernel("w: readonly_buffer[u32], out: buffer[u32]", "    let c: u32 = u8_from_u32(w[0u32]);\n    out[0u32] = c;"),
        &["TypeMismatch", "expected `u32`, got `u8`"],
    );
    // i32 result bound to a u32 `let` (the bitcast must be written).
    assert_rejected(
        &body_kernel("f: readonly_buffer[f32], out: buffer[u32]", "    let c: u32 = i32_from_f32(f[0u32]);\n    out[0u32] = c;"),
        &["TypeMismatch", "expected `u32`, got `i32`"],
    );
    // u32 stored into an 8-bit shared element without narrowing.
    assert_rejected(
        &body_kernel("w: readonly_buffer[u32], out: buffer[u8]", "    shared t: shared[u8, 32];\n    t[0u32] = band(w[0u32], 15u32);\n    out[0u32] = t[0u32];"),
        &["SharedWriteTypeMismatch"],
    );
    // u8 stored into an i8 shared element (wrong signedness).
    assert_rejected(
        &body_kernel("w: readonly_buffer[u32], out: buffer[i8]", "    shared t: shared[i8, 32];\n    t[0u32] = u8_from_u32(w[0u32]);\n    out[0u32] = t[0u32];"),
        &["u8"],
    );
    // f32 helper result bound to an integer.
    assert_rejected(
        &body_kernel("f: readonly_buffer[f32], out: buffer[i32]", "    let r: i32 = round(f[0u32]);\n    out[0u32] = r;"),
        &["TypeMismatch", "expected `i32`, got `f32`"],
    );
}

#[test]
fn f32_helpers_reject_non_f32_arguments_and_wrong_arity() {
    assert_rejected(
        &body_kernel("u: readonly_buffer[u32], out: buffer[f32]", "    out[0u32] = floor(u[0u32]);"),
        &["ExtInstArgMustBeF32", "`floor` requires `f32` arguments; argument 1 has type `u32`"],
    );
    // Both operands wrong: both are reported.
    let (rendered, _) = hir_errors(&body_kernel(
        "u: readonly_buffer[u32], h: readonly_buffer[f16], out: buffer[f32]",
        "    out[0u32] = fmin(u[0u32], h[0u32]);",
    ));
    assert!(rendered.iter().any(|m| m.contains("`fmin`") && m.contains("argument 1 has type `u32`")), "{rendered:?}");
    assert!(rendered.iter().any(|m| m.contains("`fmin`") && m.contains("argument 2 has type `f16`")), "{rendered:?}");
    assert_rejected(
        &body_kernel("f: readonly_buffer[f32], out: buffer[f32]", "    out[0u32] = fmax(f[0u32]);"),
        &["ExtInstBuiltinWrongArity", "`fmax` builtin expects 2 argument(s); got 1"],
    );
    assert_rejected(
        &body_kernel("f: readonly_buffer[f32], out: buffer[f32]", "    out[0u32] = abs(f[0u32], f[1u32]);"),
        &["ExtInstBuiltinWrongArity", "`abs` builtin expects 1 argument(s); got 2"],
    );
}

/// The older fixed-result builtins get the same rule (this used to typecheck and store
/// an f16 into an f32 variable).
#[test]
fn older_conversion_builtins_also_reject_a_mismatched_let_type() {
    assert_rejected(
        &body_kernel("f: readonly_buffer[f32], out: buffer[f32]", "    let h: f32 = f32_to_f16(f[0u32]);\n    out[0u32] = h;"),
        &["TypeMismatch", "expected `f32`, got `f16`"],
    );
    assert_rejected(
        &body_kernel("f: readonly_buffer[f32], out: buffer[u32]", "    let e: u32 = exp(f[0u32]);\n    out[0u32] = e;"),
        &["TypeMismatch", "expected `u32`, got `f32`"],
    );
}
