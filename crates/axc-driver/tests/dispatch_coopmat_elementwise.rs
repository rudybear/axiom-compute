//! GPU execution tests for the element-wise cooperative-matrix builtins and for integer
//! cooperative matrices:
//!
//! - `coopmat_add` / `coopmat_sub` / `coopmat_mul` / `coopmat_neg` / `coopmat_scale` on f32
//!   accumulator matrices and on f16 `a`-use matrices,
//! - `coopmat_convert` (f32 <-> f16, f32 <-> i32, f32 <-> u32, i32 -> u32),
//! - `coopmat_mul_add` with i8 x i8 -> i32 and u8 x u8 -> u32 (the signed-component
//!   operands), plus load / store / zero of the integer matrices and int8 staging through a
//!   `shared[i8, N]` array,
//! - the per-group scaled accumulation `total = total + partial * scale_tile` in a loop.
//!
//! Every kernel's output is compared against a CPU reference. The fixtures are chosen so
//! the reference is EXACT (dyadic rationals well inside the mantissa, integers), so the
//! comparison is bit-exact and does not depend on whether the driver contracts a
//! multiply-add into an FMA.
//!
//! `#[ignore]`-gated (AXC_ENABLE_GPU_TESTS=1).
//!
//! ## When a test skips, and when it fails
//!
//! A test skips (with a message naming the reason) in exactly three cases, each decided
//! from what the DEVICE reports, before the kernel is prepared:
//!
//! 1. the device has no cooperative-matrix feature (Lavapipe in CI);
//! 2. the device's subgroup size is not 32 — every kernel here is `@workgroup(32,1,1)`,
//!    and Vulkan requires the local size in X to be a multiple of the subgroup size for
//!    a subgroup-scope cooperative matrix, so the kernel is not valid on such a device;
//! 3. a matrix type or multiply shape THIS test declares in its `Needs` is absent from the
//!    property entries the device enumerates (`missing_needs`, a matcher local to this
//!    file, deliberately independent of the runtime's preflight).
//!
//! Anything else is a failure: once the device reports everything a test needs,
//! `prepare_kernel_checked` and the dispatch must succeed. In particular a
//! `CoopMatUnsupported` / `CoopMatModuleUnsupported` / `DeviceFeatureUnsupported` from the
//! preflight is NOT a skip — a preflight that wrongly refuses an enumerated type used to
//! turn every test here green without running anything.

use axc_driver::compile_source_with_meta;
use axc_runtime::{
    CoopMatComponentType as Comp, CoopMatScope, CoopMatUseKind as Use, DispatchError, SpirvCoopMatType,
    VulkanContext,
};

fn gpu_tests_enabled() -> bool {
    std::env::var("AXC_ENABLE_GPU_TESTS").as_deref() == Ok("1")
}

/// Create a context, or `None` (with a message) for skip cases 1 and 2 of the module
/// documentation: no cooperative-matrix feature, or a subgroup size other than 32.
fn coopmat_context(at: &str) -> Option<VulkanContext> {
    if !gpu_tests_enabled() {
        eprintln!("{at}: AXC_ENABLE_GPU_TESTS not set; skipping");
        return None;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    eprintln!("{at}: device={}", ctx.physical_device_name());
    if !ctx.coopmat_support().feature_present {
        eprintln!("{at}: SKIP: {} has no cooperative-matrix feature", ctx.physical_device_name());
        return None;
    }
    if ctx.subgroup_size() != 32 {
        eprintln!(
            "{at}: SKIP: subgroup_size()={} != 32; the @workgroup(32,1,1) kernels of this file are \
             not valid on this device",
            ctx.subgroup_size()
        );
        return None;
    }
    Some(ctx)
}

/// A cooperative-matrix multiply shape a test needs: `Result(MxN) = A(MxK) * B(KxN) + C(MxN)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct MulNeed {
    m: u32,
    n: u32,
    k: u32,
    a: Comp,
    b: Comp,
    c: Comp,
    result: Comp,
}

/// What one kernel needs from the device's enumerated cooperative-matrix properties.
/// Written out by hand per test; `run_kernel` checks it against the compiled module so it
/// cannot drift from the kernel source.
struct Needs {
    /// Every matrix type the kernel declares: (component, rows, columns, use).
    types: &'static [(Comp, u32, u32, Use)],
    /// Every distinct multiply shape the kernel executes.
    muls: &'static [MulNeed],
}

const F32_ACC: (Comp, u32, u32, Use) = (Comp::Float32, 16, 16, Use::Accumulator);
const F16_ACC: (Comp, u32, u32, Use) = (Comp::Float16, 16, 16, Use::Accumulator);
const I32_ACC: (Comp, u32, u32, Use) = (Comp::Sint32, 16, 16, Use::Accumulator);
const U32_ACC: (Comp, u32, u32, Use) = (Comp::Uint32, 16, 16, Use::Accumulator);
const F16_A: (Comp, u32, u32, Use) = (Comp::Float16, 16, 16, Use::A);
const F16_B: (Comp, u32, u32, Use) = (Comp::Float16, 16, 16, Use::B);

/// The needs of `needs` that the device does NOT enumerate, as readable strings.
///
/// Reads `ctx.coopmat_support().shapes` directly. A type is enumerated when some
/// subgroup-scope entry has it in the position its use names (A: M x K of `a_type`;
/// B: K x N of `b_type`; accumulator: M x N of `c_type` or `result_type`). A multiply is
/// enumerated when one NON-saturating subgroup-scope entry has exactly its seven fields
/// (the code generator never emits the saturating-accumulation operand).
fn missing_needs(ctx: &VulkanContext, needs: &Needs) -> Vec<String> {
    let shapes = &ctx.coopmat_support().shapes;
    let mut missing: Vec<String> = Vec::new();
    for &(component, rows, cols, use_) in needs.types {
        let enumerated = shapes.iter().any(|s| {
            s.scope == CoopMatScope::Subgroup
                && match use_ {
                    Use::A => s.a_type == component && s.m == rows && s.k == cols,
                    Use::B => s.b_type == component && s.k == rows && s.n == cols,
                    Use::Accumulator => {
                        (s.c_type == component || s.result_type == component) && s.m == rows && s.n == cols
                    }
                    Use::Other(_) => false,
                }
        });
        if !enumerated {
            missing.push(format!("{component:?} {rows}x{cols} matrix with use {use_:?}"));
        }
    }
    for mul in needs.muls {
        let enumerated = shapes.iter().any(|s| {
            s.scope == CoopMatScope::Subgroup
                && !s.saturating_accumulation
                && (s.m, s.n, s.k) == (mul.m, mul.n, mul.k)
                && (s.a_type, s.b_type, s.c_type, s.result_type) == (mul.a, mul.b, mul.c, mul.result)
        });
        if !enumerated {
            missing.push(format!("non-saturating multiply {mul:?}"));
        }
    }
    missing
}

/// One buffer argument, in kernel parameter order.
enum Buf<'a> {
    /// Read-only input with these bytes.
    In(&'a [u8]),
    /// Output of this many bytes (zero-initialised).
    Out(usize),
}

/// Compile and dispatch `src` once with a single workgroup. Returns the buffers after the
/// dispatch (inputs included, in parameter order), or `None` when the device does not
/// enumerate something in `needs` (skip case 3 of the module documentation). Every other
/// obstacle panics.
fn run_kernel(
    at: &str,
    ctx: &VulkanContext,
    src: &str,
    kernel_name: &str,
    needs: &Needs,
    bufs: &[Buf<'_>],
    scalars: &[(&str, [u8; 4])],
) -> Option<Vec<Vec<u8>>> {
    let (bytes, meta) = compile_source_with_meta(src)
        .unwrap_or_else(|e| panic!("{at}: {kernel_name} must compile: {e:?}"));
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    // The hand-written `needs` must be exactly the matrix types of the compiled module.
    let usage = axc_runtime::scan_spirv_coopmat_usage(&words);
    assert_needs_match_module(at, kernel_name, needs, &usage);

    let prepared = ctx.prepare_kernel_checked(
        &words,
        &meta.binding_plan,
        meta.push_constant_total_bytes,
        &meta.entry_point,
        meta.coopmat.as_ref(),
        kernel_name,
        meta.shared_memory_bytes,
    );

    let missing = missing_needs(ctx, needs);
    if !missing.is_empty() {
        // The device lacks something this kernel needs. The preflight must refuse it with
        // a typed cooperative-matrix error (never prepare it, never fail some other way).
        match prepared {
            Err(DispatchError::CoopMatModuleUnsupported { .. })
            | Err(DispatchError::CoopMatUnsupported { .. }) => {}
            Err(other) => panic!("{at}: {kernel_name}: expected a typed cooperative-matrix refusal, got {other:?}"),
            Ok(_) => panic!(
                "{at}: {kernel_name} was prepared although the device does not enumerate: {missing:?}"
            ),
        }
        eprintln!(
            "{at}: SKIP {kernel_name}: {} does not enumerate: {}",
            ctx.physical_device_name(),
            missing.join("; ")
        );
        return None;
    }

    // The device enumerates everything the kernel needs: from here on, nothing is a skip.
    let handle = prepared.unwrap_or_else(|e| {
        panic!(
            "{at}: {kernel_name}: the device enumerates every matrix type and multiply this kernel \
             needs, but prepare_kernel_checked refused it: {e:?}"
        )
    });

    let mut pc: Vec<u8> = vec![0u8; meta.push_constant_total_bytes as usize];
    for (name, value) in scalars {
        let slot = meta
            .binding_plan
            .scalars
            .iter()
            .find(|s| s.name == *name)
            .unwrap_or_else(|| panic!("{at}: {kernel_name} has no scalar param `{name}`"));
        let start = slot.offset as usize;
        pc[start..start + 4].copy_from_slice(value);
    }

    let zeroed: Vec<Vec<u8>> = bufs
        .iter()
        .map(|b| match b {
            Buf::In(_) => Vec::new(),
            Buf::Out(n) => vec![0u8; *n],
        })
        .collect();
    let inputs: Vec<&[u8]> = bufs
        .iter()
        .zip(&zeroed)
        .map(|(b, z)| match b {
            Buf::In(bytes) => *bytes,
            Buf::Out(_) => z.as_slice(),
        })
        .collect();
    let out_sizes: Vec<usize> = bufs
        .iter()
        .map(|b| match b {
            Buf::In(_) => 0,
            Buf::Out(n) => *n,
        })
        .collect();

    match ctx.dispatch_handle(&handle, (1, 1, 1), &inputs, &out_sizes, &pc) {
        Ok(v) => Some(v),
        Err(e) => panic!("{at}: {kernel_name} dispatch failed: {e:?}"),
    }
}

/// `needs` must describe the compiled module exactly: the same set of matrix types, and
/// every multiply in the module must be one of the declared shapes (and vice versa).
fn assert_needs_match_module(
    at: &str,
    kernel_name: &str,
    needs: &Needs,
    usage: &axc_runtime::SpirvCoopMatUsage,
) {
    let as_key = |t: &SpirvCoopMatType| (format!("{:?}", t.component), t.rows, t.cols, format!("{:?}", t.use_));
    let mut module_types: Vec<_> = usage.types.iter().map(as_key).collect();
    let mut declared_types: Vec<_> = needs
        .types
        .iter()
        .map(|&(component, rows, cols, use_)| (format!("{component:?}"), rows, cols, format!("{use_:?}")))
        .collect();
    module_types.sort();
    module_types.dedup();
    declared_types.sort();
    declared_types.dedup();
    assert_eq!(
        module_types, declared_types,
        "{at}: {kernel_name}: the test's declared matrix types differ from the compiled module's"
    );
    for t in &usage.types {
        assert_eq!(t.scope, CoopMatScope::Subgroup, "{at}: {kernel_name}: kernels here are subgroup-scope");
    }

    let mut module_muls: Vec<String> = usage
        .mul_adds
        .iter()
        .map(|m| {
            let (Some(a), Some(b), Some(c), Some(r)) = (m.a, m.b, m.c, m.result) else {
                panic!("{at}: {kernel_name}: a multiply operand type could not be resolved: {m:?}");
            };
            assert_eq!((a.use_, b.use_, c.use_, r.use_), (Use::A, Use::B, Use::Accumulator, Use::Accumulator));
            assert_eq!((a.cols, c.rows, c.cols), (b.rows, a.rows, b.cols), "{at}: {kernel_name}: {m:?}");
            format!("{:?}", MulNeed {
                m: a.rows, n: b.cols, k: a.cols,
                a: a.component, b: b.component, c: c.component, result: r.component,
            })
        })
        .collect();
    let mut declared_muls: Vec<String> = needs.muls.iter().map(|m| format!("{m:?}")).collect();
    module_muls.sort();
    module_muls.dedup();
    declared_muls.sort();
    declared_muls.dedup();
    assert_eq!(
        module_muls, declared_muls,
        "{at}: {kernel_name}: the test's declared multiply shapes differ from the compiled module's"
    );
}

// ── Fixture + byte helpers ────────────────────────────────────────────────────

struct XorShift(u64);

impl XorShift {
    fn new(seed: u64) -> Self {
        XorShift(seed | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    /// A multiple of 1/4 in [-8, 8]: sums, differences and products of two of these are
    /// exact in both f16 and f32.
    fn quarter(&mut self) -> f32 {
        ((self.next() % 65) as f32 - 32.0) * 0.25
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn f16_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| half::f16::from_f32(*x).to_bits().to_le_bytes()).collect()
}
fn read_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn read_f16(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()
}
fn read_i32(b: &[u8]) -> Vec<i32> {
    b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn read_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Bit-exact float comparison (so -0.0 vs 0.0 and NaN payloads cannot hide).
fn assert_f32_bits_eq(at: &str, what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{at}: {what}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{at}: {what}: element {i} (row {}, col {}): GPU {g} != CPU {w}",
            i / 16,
            i % 16
        );
    }
}

// ── 1. f32 accumulator element-wise ───────────────────────────────────────────

const F32_ELEMENTWISE_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@intent("element-wise cooperative-matrix arithmetic on f32 accumulator matrices")
fn coopmat_ew_f32(
    s: f32,
    x_buf: readonly_buffer[f32],
    y_buf: readonly_buffer[f32],
    o_buf: buffer[f32]
) -> void {
    let stride: u32 = 16u32;
    let x: matrix[f32, 16, 16, accumulator] = coopmat_load(x_buf, 0u32, stride);
    let y: matrix[f32, 16, 16, accumulator] = coopmat_load(y_buf, 0u32, stride);
    let r_add: matrix[f32, 16, 16, accumulator] = coopmat_add(x, y);
    let r_sub: matrix[f32, 16, 16, accumulator] = coopmat_sub(x, y);
    let r_mul: matrix[f32, 16, 16, accumulator] = coopmat_mul(x, y);
    let r_neg: matrix[f32, 16, 16, accumulator] = coopmat_neg(x);
    let r_scale: matrix[f32, 16, 16, accumulator] = coopmat_scale(x, s);
    let r_nested: matrix[f32, 16, 16, accumulator] =
        coopmat_sub(coopmat_add(x, y), coopmat_scale(coopmat_neg(y), s));
    coopmat_store(r_add, o_buf, 0u32, stride);
    coopmat_store(r_sub, o_buf, 256u32, stride);
    coopmat_store(r_mul, o_buf, 512u32, stride);
    coopmat_store(r_neg, o_buf, 768u32, stride);
    coopmat_store(r_scale, o_buf, 1024u32, stride);
    coopmat_store(r_nested, o_buf, 1280u32, stride);
    return;
}
"#;

#[test]
#[ignore]
fn coopmat_elementwise_f32_accumulator_matches_cpu() {
    let at = "coopmat_elementwise_f32";
    let Some(ctx) = coopmat_context(at) else { return };

    let mut rng = XorShift::new(0x5EED_F32A);
    let x: Vec<f32> = (0..256).map(|_| rng.quarter()).collect();
    let y: Vec<f32> = (0..256).map(|_| rng.quarter()).collect();
    let s: f32 = 1.5;

    let Some(out) = run_kernel(
        at, &ctx, F32_ELEMENTWISE_SRC, "coopmat_ew_f32",
        &Needs { types: &[F32_ACC], muls: &[] },
        &[Buf::In(&f32_bytes(&x)), Buf::In(&f32_bytes(&y)), Buf::Out(6 * 256 * 4)],
        &[("s", s.to_le_bytes())],
    ) else { return };
    let o = read_f32(&out[2]);

    let want = |f: &dyn Fn(f32, f32) -> f32| -> Vec<f32> {
        x.iter().zip(&y).map(|(a, b)| f(*a, *b)).collect()
    };
    assert_f32_bits_eq(at, "coopmat_add", &o[0..256], &want(&|a, b| a + b));
    assert_f32_bits_eq(at, "coopmat_sub", &o[256..512], &want(&|a, b| a - b));
    assert_f32_bits_eq(at, "coopmat_mul", &o[512..768], &want(&|a, b| a * b));
    assert_f32_bits_eq(at, "coopmat_neg", &o[768..1024], &want(&|a, _| -a));
    assert_f32_bits_eq(at, "coopmat_scale", &o[1024..1280], &want(&|a, _| a * s));
    assert_f32_bits_eq(at, "nested", &o[1280..1536], &want(&|a, b| (a + b) - ((-b) * s)));
}

// ── 2. f16 `a`-use element-wise ───────────────────────────────────────────────

const F16_ELEMENTWISE_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@intent("element-wise cooperative-matrix arithmetic on f16 matrix-A operands")
fn coopmat_ew_f16(
    s: f32,
    x_buf: readonly_buffer[f16],
    y_buf: readonly_buffer[f16],
    o_buf: buffer[f16]
) -> void {
    let stride: u32 = 16u32;
    let sh: f16 = f32_to_f16(s);
    let x: matrix[f16, 16, 16, a] = coopmat_load(x_buf, 0u32, stride);
    let y: matrix[f16, 16, 16, a] = coopmat_load(y_buf, 0u32, stride);
    let r_add: matrix[f16, 16, 16, a] = coopmat_add(x, y);
    let r_sub: matrix[f16, 16, 16, a] = coopmat_sub(x, y);
    let r_mul: matrix[f16, 16, 16, a] = coopmat_mul(x, y);
    let r_neg: matrix[f16, 16, 16, a] = coopmat_neg(x);
    let r_scale: matrix[f16, 16, 16, a] = coopmat_scale(x, sh);
    coopmat_store(r_add, o_buf, 0u32, stride);
    coopmat_store(r_sub, o_buf, 256u32, stride);
    coopmat_store(r_mul, o_buf, 512u32, stride);
    coopmat_store(r_neg, o_buf, 768u32, stride);
    coopmat_store(r_scale, o_buf, 1024u32, stride);
    return;
}
"#;

#[test]
#[ignore]
fn coopmat_elementwise_f16_matrix_a_matches_cpu() {
    let at = "coopmat_elementwise_f16";
    let Some(ctx) = coopmat_context(at) else { return };

    let mut rng = XorShift::new(0x5EED_F16A);
    let x: Vec<f32> = (0..256).map(|_| rng.quarter()).collect();
    let y: Vec<f32> = (0..256).map(|_| rng.quarter()).collect();
    let s: f32 = -2.5;

    let Some(out) = run_kernel(
        at, &ctx, F16_ELEMENTWISE_SRC, "coopmat_ew_f16",
        &Needs { types: &[F16_A], muls: &[] },
        &[Buf::In(&f16_bytes(&x)), Buf::In(&f16_bytes(&y)), Buf::Out(5 * 256 * 2)],
        &[("s", s.to_le_bytes())],
    ) else { return };
    let o = read_f16(&out[2]);

    // |x|,|y| <= 8 in steps of 1/4: every result below is a multiple of 1/16 with
    // magnitude <= 64, i.e. at most 11 significant bits — exact in f16.
    let want = |f: &dyn Fn(f32, f32) -> f32| -> Vec<f32> {
        x.iter().zip(&y).map(|(a, b)| f(*a, *b)).collect()
    };
    assert_f32_bits_eq(at, "coopmat_add", &o[0..256], &want(&|a, b| a + b));
    assert_f32_bits_eq(at, "coopmat_sub", &o[256..512], &want(&|a, b| a - b));
    assert_f32_bits_eq(at, "coopmat_mul", &o[512..768], &want(&|a, b| a * b));
    assert_f32_bits_eq(at, "coopmat_neg", &o[768..1024], &want(&|a, _| -a));
    assert_f32_bits_eq(at, "coopmat_scale", &o[1024..1280], &want(&|a, _| a * s));
}

// ── 3. coopmat_convert ────────────────────────────────────────────────────────

const CONVERT_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@intent("cooperative-matrix component-type conversions")
fn coopmat_conv(
    x_buf: readonly_buffer[f32],
    p_buf: readonly_buffer[f32],
    h_buf: buffer[f16],
    f_buf: buffer[f32],
    i_buf: buffer[i32],
    u_buf: buffer[u32]
) -> void {
    let stride: u32 = 16u32;
    let x: matrix[f32, 16, 16, accumulator] = coopmat_load(x_buf, 0u32, stride);
    let p: matrix[f32, 16, 16, accumulator] = coopmat_load(p_buf, 0u32, stride);

    // f32 -> f16 -> f32
    let xh: matrix[f16, 16, 16, accumulator] = coopmat_convert(x);
    let xhf: matrix[f32, 16, 16, accumulator] = coopmat_convert(xh);
    // f32 -> i32 (truncates toward zero) -> f32
    let xi: matrix[i32, 16, 16, accumulator] = coopmat_convert(x);
    let xif: matrix[f32, 16, 16, accumulator] = coopmat_convert(xi);
    // f32 (non-negative) -> u32 -> f32
    let pu: matrix[u32, 16, 16, accumulator] = coopmat_convert(p);
    let puf: matrix[f32, 16, 16, accumulator] = coopmat_convert(pu);
    // i32 -> u32 (same width: bit pattern preserved)
    let xiu: matrix[u32, 16, 16, accumulator] = coopmat_convert(xi);

    coopmat_store(xh, h_buf, 0u32, stride);
    coopmat_store(xhf, f_buf, 0u32, stride);
    coopmat_store(xif, f_buf, 256u32, stride);
    coopmat_store(puf, f_buf, 512u32, stride);
    coopmat_store(xi, i_buf, 0u32, stride);
    coopmat_store(pu, u_buf, 0u32, stride);
    coopmat_store(xiu, u_buf, 256u32, stride);
    return;
}
"#;

#[test]
#[ignore]
fn coopmat_convert_matches_cpu() {
    let at = "coopmat_convert";
    let Some(ctx) = coopmat_context(at) else { return };

    // Multiples of 1/4 in [-8, 8] (exact in f16, with fractional parts so float -> int
    // truncation toward zero is distinguishable from rounding or flooring), and their
    // absolute values scaled up for the unsigned path.
    let mut rng = XorShift::new(0xC0_17E5);
    let x: Vec<f32> = (0..256).map(|_| rng.quarter()).collect();
    let mut p: Vec<f32> = x.iter().map(|v| v.abs() * 1000.0 + 0.75).collect();
    // Values at and above 2^31, all exactly representable in f32 and below 2^32. They are
    // what tells the unsigned conversions from the signed ones: OpConvertFToS of 3e9 cannot
    // produce 3_000_000_000 (it is out of i32 range), and OpConvertSToF of the u32 bit
    // pattern 0x8000_0000 is -2147483648.0, not +2147483648.0. With every value below 2^31
    // an FToU/FToS or UToF/SToF swap would pass.
    const AT_OR_ABOVE_2_31: [f32; 6] = [
        2_147_483_648.0, // 2^31 exactly
        2_147_483_904.0, // 2^31 + 256 (the next f32)
        3_000_000_000.0,
        3_221_225_472.0, // 0xC000_0000
        4_294_966_784.0, // 2^32 - 512
        4_294_967_040.0, // 2^32 - 256, the largest f32 below 2^32
    ];
    for (k, v) in AT_OR_ABOVE_2_31.iter().enumerate() {
        // Spread over rows and columns: the element-to-lane mapping is the driver's.
        p[k * 37 + 5] = *v;
    }
    assert!(x.iter().any(|v| *v < 0.0 && v.fract() != 0.0), "fixture must exercise negative truncation");
    assert_eq!(
        p.iter().filter(|v| **v >= 2_147_483_648.0 && **v < 4_294_967_296.0).count(),
        AT_OR_ABOVE_2_31.len(),
        "fixture must exercise unsigned values at or above 2^31"
    );
    for v in &AT_OR_ABOVE_2_31 {
        assert_eq!((*v as u32) as f32, *v, "fixture value {v} must be exact in both u32 and f32");
        assert!(*v as u32 >= 0x8000_0000, "fixture value {v} must have the top bit set as a u32");
    }

    let Some(out) = run_kernel(
        at, &ctx, CONVERT_SRC, "coopmat_conv",
        &Needs { types: &[F32_ACC, F16_ACC, I32_ACC, U32_ACC], muls: &[] },
        &[
            Buf::In(&f32_bytes(&x)), Buf::In(&f32_bytes(&p)),
            Buf::Out(256 * 2), Buf::Out(3 * 256 * 4), Buf::Out(256 * 4), Buf::Out(2 * 256 * 4),
        ],
        &[],
    ) else { return };

    let h = read_f16(&out[2]);
    let f = read_f32(&out[3]);
    let i = read_i32(&out[4]);
    let u = read_u32(&out[5]);

    assert_f32_bits_eq(at, "f32->f16", &h, &x);
    assert_f32_bits_eq(at, "f32->f16->f32", &f[0..256], &x);
    let x_trunc: Vec<f32> = x.iter().map(|v| v.trunc()).collect();
    // `as i32 as f32` of a negative fraction in (-1, 0) is +0.0, matching int -> float.
    let x_int_back: Vec<f32> = x.iter().map(|v| (*v as i32) as f32).collect();
    assert_f32_bits_eq(at, "f32->i32->f32", &f[256..512], &x_int_back);
    assert_f32_bits_eq(at, "f32->u32->f32", &f[512..768], &p.iter().map(|v| (*v as u32) as f32).collect::<Vec<_>>());
    for k in 0..256 {
        assert_eq!(i[k], x_trunc[k] as i32, "{at}: f32->i32 element {k}: x={}", x[k]);
        assert_eq!(u[k], p[k] as u32, "{at}: f32->u32 element {k}: p={}", p[k]);
        assert_eq!(u[256 + k], (x[k] as i32) as u32, "{at}: i32->u32 bitcast element {k}: x={}", x[k]);
    }
    // The values at or above 2^31 came through both unsigned conversions unchanged.
    for (k, v) in AT_OR_ABOVE_2_31.iter().enumerate() {
        let idx = k * 37 + 5;
        assert_eq!(u[idx], *v as u32, "{at}: f32->u32 of {v} (element {idx})");
        assert!(u[idx] >= 0x8000_0000, "{at}: f32->u32 of {v} must have the top bit set");
        assert_eq!(f[512 + idx].to_bits(), v.to_bits(), "{at}: u32->f32 of {} (element {idx})", *v as u32);
    }
}

// ── 4. Integer cooperative matrices ───────────────────────────────────────────

/// `{S8}` / `{S32}` are replaced by i8/i32 or u8/u32.
const INT_MATMUL_TEMPLATE: &str = r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("integer cooperative-matrix multiply-add: {S8} x {S8} -> {S32}, K = 32")
fn coopmat_int_mm(
    k_scale: {S32},
    a_buf: readonly_buffer[{S8}],
    b_buf: readonly_buffer[{S8}],
    c_buf: buffer[{S32}],
    a_echo: buffer[{S8}]
) -> void {
    // Stage the 16x32 A tile into shared memory with all 32 lanes, then load it from there.
    shared a_tile: shared[{S8}, 512];
    let t: u32 = local_invocation_id(0u32);
    for it in range(0u32, 16u32) {
        let ei: u32 = it * 32u32 + t;
        a_tile[ei] = a_buf[ei];
    }
    workgroup_barrier();

    let a: matrix[{S8}, 16, 32, a] = coopmat_load(a_tile, 0u32, 32u32);
    let b: matrix[{S8}, 32, 16, b] = coopmat_load(b_buf, 0u32, 16u32);
    let za: matrix[{S8}, 16, 32, a] = coopmat_zero();
    let zero: matrix[{S32}, 16, 16, accumulator] = coopmat_zero();

    // r1 = A*B ; r2 = A*B + r1 = 2*A*B ; r3 = 0*B + r1 = r1.
    let r1: matrix[{S32}, 16, 16, accumulator] = coopmat_mul_add(a, b, zero);
    let r2: matrix[{S32}, 16, 16, accumulator] = coopmat_mul_add(a, b, r1);
    let r3: matrix[{S32}, 16, 16, accumulator] = coopmat_mul_add(za, b, r1);

    // Integer element-wise ops on the accumulators.
    let e_add: matrix[{S32}, 16, 16, accumulator] = coopmat_add(r1, r2);
    let e_sub: matrix[{S32}, 16, 16, accumulator] = coopmat_sub(r1, r2);
    let e_mul: matrix[{S32}, 16, 16, accumulator] = coopmat_mul(r1, r1);
    let e_scale: matrix[{S32}, 16, 16, accumulator] = coopmat_scale(r1, k_scale);

    coopmat_store(r1, c_buf, 0u32, 16u32);
    coopmat_store(r2, c_buf, 256u32, 16u32);
    coopmat_store(r3, c_buf, 512u32, 16u32);
    coopmat_store(e_add, c_buf, 768u32, 16u32);
    coopmat_store(e_sub, c_buf, 1024u32, 16u32);
    coopmat_store(e_mul, c_buf, 1280u32, 16u32);
    coopmat_store(e_scale, c_buf, 1536u32, 16u32);
    coopmat_store(a, a_echo, 0u32, 32u32);
    return;
}
"#;

/// Signed-only extra: `coopmat_neg` (rejected by the typechecker for unsigned components).
const INT_NEG_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@intent("coopmat_neg on an i32 accumulator matrix")
fn coopmat_int_neg(x_buf: readonly_buffer[i32], o_buf: buffer[i32]) -> void {
    let x: matrix[i32, 16, 16, accumulator] = coopmat_load(x_buf, 0u32, 16u32);
    let n: matrix[i32, 16, 16, accumulator] = coopmat_neg(x);
    coopmat_store(n, o_buf, 0u32, 16u32);
    return;
}
"#;

/// CPU reference: C[r][c] = sum_k A[r][k] * B[k][c], A 16x32 row-major, B 32x16 row-major.
fn int_matmul_ref(a: &[i64], b: &[i64]) -> Vec<i64> {
    let mut c = vec![0i64; 256];
    for r in 0..16 {
        for col in 0..16 {
            let mut acc = 0i64;
            for k in 0..32 {
                acc += a[r * 32 + k] * b[k * 16 + col];
            }
            c[r * 16 + col] = acc;
        }
    }
    c
}

#[test]
#[ignore]
fn coopmat_int8_signed_mul_add_and_elementwise_match_cpu() {
    let at = "coopmat_int8_signed";
    let Some(ctx) = coopmat_context(at) else { return };

    // Full signed range, with the extremes pinned so a signed/unsigned mix-up in the
    // multiply (the MatrixASignedComponents... operands) cannot go unnoticed.
    let mut rng = XorShift::new(0x1_5167_ED08);
    let mut a: Vec<i8> = (0..512).map(|_| (rng.next() % 256) as u8 as i8).collect();
    let mut b: Vec<i8> = (0..512).map(|_| (rng.next() % 256) as u8 as i8).collect();
    a[0] = -128; a[1] = 127; a[2] = -1;
    b[0] = -128; b[16] = -128; b[32] = 127;
    let k_scale: i32 = -7;

    let src = INT_MATMUL_TEMPLATE.replace("{S8}", "i8").replace("{S32}", "i32");
    let a_bytes: Vec<u8> = a.iter().map(|v| *v as u8).collect();
    let b_bytes: Vec<u8> = b.iter().map(|v| *v as u8).collect();
    let Some(out) = run_kernel(
        at, &ctx, &src, "coopmat_int_mm",
        &Needs {
            types: &[(Comp::Sint8, 16, 32, Use::A), (Comp::Sint8, 32, 16, Use::B), I32_ACC],
            muls: &[MulNeed { m: 16, n: 16, k: 32, a: Comp::Sint8, b: Comp::Sint8, c: Comp::Sint32, result: Comp::Sint32 }],
        },
        &[Buf::In(&a_bytes), Buf::In(&b_bytes), Buf::Out(7 * 256 * 4), Buf::Out(512)],
        &[("k_scale", k_scale.to_le_bytes())],
    ) else { return };

    let c = read_i32(&out[2]);
    let r1 = int_matmul_ref(
        &a.iter().map(|v| *v as i64).collect::<Vec<_>>(),
        &b.iter().map(|v| *v as i64).collect::<Vec<_>>(),
    );
    assert!(r1.iter().any(|v| *v < 0), "fixture must produce negative sums");
    for i in 0..256 {
        let r = r1[i];
        assert_eq!(c[i] as i64, r, "{at}: A*B element {i}");
        assert_eq!(c[256 + i] as i64, 2 * r, "{at}: A*B + (A*B) element {i}");
        assert_eq!(c[512 + i] as i64, r, "{at}: 0*B + (A*B) element {i}");
        assert_eq!(c[768 + i] as i64, 3 * r, "{at}: coopmat_add element {i}");
        assert_eq!(c[1024 + i] as i64, -r, "{at}: coopmat_sub element {i}");
        assert_eq!(c[1280 + i], (r as i32).wrapping_mul(r as i32), "{at}: coopmat_mul element {i}");
        assert_eq!(c[1536 + i] as i64, r * k_scale as i64, "{at}: coopmat_scale element {i}");
    }
    assert_eq!(out[3], a_bytes, "{at}: coopmat_store of the i8 A matrix must echo the staged input");

    // coopmat_neg on i32.
    let x: Vec<i32> = r1.iter().map(|v| *v as i32).collect();
    let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let Some(out) = run_kernel(
        at, &ctx, INT_NEG_SRC, "coopmat_int_neg",
        &Needs { types: &[I32_ACC], muls: &[] },
        &[Buf::In(&x_bytes), Buf::Out(256 * 4)],
        &[],
    ) else { return };
    let n = read_i32(&out[1]);
    for i in 0..256 {
        assert_eq!(n[i], x[i].wrapping_neg(), "{at}: coopmat_neg element {i}");
    }
}

#[test]
#[ignore]
fn coopmat_uint8_unsigned_mul_add_and_elementwise_match_cpu() {
    let at = "coopmat_uint8_unsigned";
    let Some(ctx) = coopmat_context(at) else { return };

    // Full unsigned range: values >= 128 give a different product if either operand is
    // (wrongly) treated as signed.
    let mut rng = XorShift::new(0x0_0816_ED08);
    let mut a: Vec<u8> = (0..512).map(|_| (rng.next() % 256) as u8).collect();
    let mut b: Vec<u8> = (0..512).map(|_| (rng.next() % 256) as u8).collect();
    a[0] = 255; a[1] = 128; a[2] = 127;
    b[0] = 255; b[16] = 128; b[32] = 200;
    let k_scale: u32 = 5;

    let src = INT_MATMUL_TEMPLATE.replace("{S8}", "u8").replace("{S32}", "u32");
    let Some(out) = run_kernel(
        at, &ctx, &src, "coopmat_int_mm",
        &Needs {
            types: &[(Comp::Uint8, 16, 32, Use::A), (Comp::Uint8, 32, 16, Use::B), U32_ACC],
            muls: &[MulNeed { m: 16, n: 16, k: 32, a: Comp::Uint8, b: Comp::Uint8, c: Comp::Uint32, result: Comp::Uint32 }],
        },
        &[Buf::In(&a), Buf::In(&b), Buf::Out(7 * 256 * 4), Buf::Out(512)],
        &[("k_scale", k_scale.to_le_bytes())],
    ) else { return };

    let c = read_u32(&out[2]);
    let r1 = int_matmul_ref(
        &a.iter().map(|v| *v as i64).collect::<Vec<_>>(),
        &b.iter().map(|v| *v as i64).collect::<Vec<_>>(),
    );
    for i in 0..256 {
        let r = r1[i] as u32;
        assert_eq!(c[i], r, "{at}: A*B element {i}");
        assert_eq!(c[256 + i], 2 * r, "{at}: A*B + (A*B) element {i}");
        assert_eq!(c[512 + i], r, "{at}: 0*B + (A*B) element {i}");
        assert_eq!(c[768 + i], 3 * r, "{at}: coopmat_add element {i}");
        assert_eq!(c[1024 + i], r.wrapping_sub(2 * r), "{at}: coopmat_sub element {i}");
        assert_eq!(c[1280 + i], r.wrapping_mul(r), "{at}: coopmat_mul element {i}");
        assert_eq!(c[1536 + i], r * k_scale, "{at}: coopmat_scale element {i}");
    }
    assert_eq!(out[3], a, "{at}: coopmat_store of the u8 A matrix must echo the staged input");
}

// ── 5. Per-group scaled accumulation (the motivating pattern) ─────────────────

const SCALED_ACCUMULATE_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("total = total + (A_g * B_g) * scale_tile_g over 4 K-groups; scales applied per group, not per weight")
fn coopmat_scaled_acc(
    a_buf: readonly_buffer[f16],
    b_buf: readonly_buffer[f16],
    s_buf: readonly_buffer[f32],
    c_buf: buffer[f32]
) -> void {
    shared s_tile: shared[f32, 256];
    let t: u32 = local_invocation_id(0u32);
    let mut total: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    for g in range(0u32, 4u32) {
        // Stage this group's 16x16 f32 scale tile into shared memory (8 x 32 lanes = 256).
        for it in range(0u32, 8u32) {
            let ei: u32 = it * 32u32 + t;
            s_tile[ei] = s_buf[g * 256u32 + ei];
        }
        workgroup_barrier();
        // A is 16 x 64 (stride 64), B is 64 x 16 (stride 16); group g covers K = g*16 .. g*16+16.
        let a: matrix[f16, 16, 16, a] = coopmat_load(a_buf, g * 16u32, 64u32);
        let b: matrix[f16, 16, 16, b] = coopmat_load(b_buf, g * 256u32, 16u32);
        let fresh: matrix[f32, 16, 16, accumulator] = coopmat_zero();
        let partial: matrix[f32, 16, 16, accumulator] = coopmat_mul_add(a, b, fresh);
        let scale: matrix[f32, 16, 16, accumulator] = coopmat_load(s_tile, 0u32, 16u32);
        total = coopmat_add(total, coopmat_mul(partial, scale));
        workgroup_barrier();
    }
    coopmat_store(total, c_buf, 0u32, 16u32);
    return;
}
"#;

#[test]
#[ignore]
fn coopmat_scaled_group_accumulation_matches_cpu() {
    let at = "coopmat_scaled_accumulate";
    let Some(ctx) = coopmat_context(at) else { return };

    // A holds raw 4-bit codes (0..15, exact in f16); B small integers; scales are multiples
    // of 1/8 in (0, 4]. Every partial sum is an integer <= 16*15*8 and every scaled term a
    // multiple of 1/8 far below 2^24, so the f32 reference is exact in any evaluation order.
    let mut rng = XorShift::new(0x5CA1_ED00);
    let a: Vec<f32> = (0..16 * 64).map(|_| (rng.next() % 16) as f32).collect();
    let b: Vec<f32> = (0..64 * 16).map(|_| (rng.next() % 17) as f32 - 8.0).collect();
    let s: Vec<f32> = (0..4 * 256).map(|_| ((rng.next() % 32) + 1) as f32 * 0.125).collect();

    let Some(out) = run_kernel(
        at, &ctx, SCALED_ACCUMULATE_SRC, "coopmat_scaled_acc",
        &Needs {
            types: &[F16_A, F16_B, F32_ACC],
            muls: &[MulNeed { m: 16, n: 16, k: 16, a: Comp::Float16, b: Comp::Float16, c: Comp::Float32, result: Comp::Float32 }],
        },
        &[Buf::In(&f16_bytes(&a)), Buf::In(&f16_bytes(&b)), Buf::In(&f32_bytes(&s)), Buf::Out(256 * 4)],
        &[],
    ) else { return };
    let got = read_f32(&out[3]);

    let mut want = vec![0f32; 256];
    for g in 0..4 {
        for r in 0..16 {
            for c in 0..16 {
                let mut partial = 0f32;
                for k in 0..16 {
                    partial += a[r * 64 + g * 16 + k] * b[(g * 16 + k) * 16 + c];
                }
                want[r * 16 + c] += partial * s[g * 256 + r * 16 + c];
            }
        }
    }
    assert!(want.iter().any(|v| *v != 0.0), "fixture must not be degenerate");
    assert_f32_bits_eq(at, "total", &got, &want);
}

// ── 6. A matrix carried around two nested loops ──────────────────────────────

const NESTED_CARRY_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@intent("a cooperative matrix carried around two nested for loops")
fn coopmat_nested_carry(
    x_buf: readonly_buffer[f32],
    y_buf: readonly_buffer[f32],
    o_buf: buffer[f32]
) -> void {
    let stride: u32 = 16u32;
    let x: matrix[f32, 16, 16, accumulator] = coopmat_load(x_buf, 0u32, stride);
    let y: matrix[f32, 16, 16, accumulator] = coopmat_load(y_buf, 0u32, stride);

    // Inner loop first, then the outer body's own assignment: r = 3 * (4x - y).
    let mut r: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    for outer in range(0u32, 3u32) {
        for inner in range(0u32, 4u32) {
            r = coopmat_add(r, x);
        }
        r = coopmat_sub(r, y);
    }

    // Outer assignment first, inner loop last: q = 3 * (y + 2x). The value the outer loop
    // carries back is the inner loop's merged value.
    let mut q: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    for outer in range(0u32, 3u32) {
        q = coopmat_add(q, y);
        for inner in range(0u32, 2u32) {
            q = coopmat_add(q, x);
        }
    }

    coopmat_store(r, o_buf, 0u32, stride);
    coopmat_store(q, o_buf, 256u32, stride);
    return;
}
"#;

/// The typechecker accepts a matrix assignment inside two nested `for` loops only when
/// the outer loop body assigns the matrix at its top level too, and the code generator
/// then emits one phi per loop. If the outer loop did not carry the value, the inner loop
/// would restart from zero on every outer iteration and the results would be
/// `4x - y` and `y + 2x` instead of three times those.
#[test]
#[ignore]
fn coopmat_matrix_carried_around_nested_loops_matches_cpu() {
    let at = "coopmat_nested_carry";
    let Some(ctx) = coopmat_context(at) else { return };

    let mut rng = XorShift::new(0x0E57_ED00);
    let x: Vec<f32> = (0..256).map(|_| rng.quarter()).collect();
    let y: Vec<f32> = (0..256).map(|_| rng.quarter()).collect();

    let Some(out) = run_kernel(
        at, &ctx, NESTED_CARRY_SRC, "coopmat_nested_carry",
        &Needs { types: &[F32_ACC], muls: &[] },
        &[Buf::In(&f32_bytes(&x)), Buf::In(&f32_bytes(&y)), Buf::Out(2 * 256 * 4)],
        &[],
    ) else { return };
    let o = read_f32(&out[2]);

    // Replay the loops (multiples of 1/4, magnitudes far below 2^24: exact in any order).
    let mut want_r = vec![0f32; 256];
    let mut want_q = vec![0f32; 256];
    for _outer in 0..3 {
        for _inner in 0..4 {
            for k in 0..256 { want_r[k] += x[k]; }
        }
        for k in 0..256 { want_r[k] -= y[k]; }
    }
    for _outer in 0..3 {
        for k in 0..256 { want_q[k] += y[k]; }
        for _inner in 0..2 {
            for k in 0..256 { want_q[k] += x[k]; }
        }
    }
    let reset_r: Vec<f32> = (0..256).map(|k| 4.0 * x[k] - y[k]).collect();
    assert!(
        want_r.iter().zip(&reset_r).any(|(a, b)| a.to_bits() != b.to_bits()),
        "fixture must distinguish a carried value from one reset on every outer iteration"
    );
    assert_f32_bits_eq(at, "inner-then-outer", &o[0..256], &want_r);
    assert_f32_bits_eq(at, "outer-then-inner", &o[256..512], &want_q);
}

// ── 7. The module scan on real kernels (no GPU) ───────────────────────────────

const LOOP_MUL_ADD_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("loop-carried coopmat_mul_add: the C operand is the loop phi")
fn coopmat_loop_mm(
    a_buf: readonly_buffer[f16],
    b_buf: readonly_buffer[f16],
    c_buf: buffer[f32]
) -> void {
    let mut acc: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    for g in range(0u32, 4u32) {
        let a: matrix[f16, 16, 16, a] = coopmat_load(a_buf, g * 16u32, 64u32);
        let b: matrix[f16, 16, 16, b] = coopmat_load(b_buf, g * 256u32, 16u32);
        acc = coopmat_mul_add(a, b, acc);
    }
    coopmat_store(acc, c_buf, 0u32, 16u32);
    return;
}
"#;

fn compile_words(src: &str) -> Vec<u32> {
    let (bytes, _meta) = compile_source_with_meta(src).expect("kernel must compile");
    bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The preflight's module scan must resolve the operand types of EVERY multiply in real
/// compiler output (loads, the null constant, chained results and loop phis), and the
/// rule check must accept the modules on a device that enumerates their shapes and refuse
/// them, naming the rule, on one that does not. Runs everywhere: no device involved.
#[test]
fn module_scan_and_rule_check_on_compiled_kernels() {
    use axc_runtime::{
        check_spirv_coopmat_usage, scan_spirv_coopmat_usage, CoopMatModuleRejection, CoopMatShapeSupport,
        CoopMatSupport,
    };
    let entry = |m, n, k, a, b, c, r| CoopMatShapeSupport {
        m, n, k, a_type: a, b_type: b, c_type: c, result_type: r,
        scope: CoopMatScope::Subgroup, saturating_accumulation: false,
    };
    // The subgroup-scope entries an NVIDIA RTX PRO 6000 enumerates for these shapes.
    let device = CoopMatSupport {
        feature_present: true,
        shapes: vec![
            entry(16, 16, 16, Comp::Float16, Comp::Float16, Comp::Float16, Comp::Float16),
            entry(16, 16, 16, Comp::Float16, Comp::Float16, Comp::Float32, Comp::Float32),
            entry(16, 16, 32, Comp::Uint8, Comp::Uint8, Comp::Uint32, Comp::Uint32),
            entry(16, 16, 32, Comp::Sint8, Comp::Sint8, Comp::Sint32, Comp::Sint32),
        ],
    };
    let float_only = CoopMatSupport { feature_present: true, shapes: device.shapes[..2].to_vec() };

    let int_signed = INT_MATMUL_TEMPLATE.replace("{S8}", "i8").replace("{S32}", "i32");
    let int_unsigned = INT_MATMUL_TEMPLATE.replace("{S8}", "u8").replace("{S32}", "u32");
    let cases: [(&str, &str, usize); 8] = [
        ("f32 element-wise", F32_ELEMENTWISE_SRC, 0),
        ("f16 element-wise", F16_ELEMENTWISE_SRC, 0),
        ("convert", CONVERT_SRC, 0),
        ("i8 multiply", &int_signed, 3),
        ("u8 multiply", &int_unsigned, 3),
        ("scaled accumulate", SCALED_ACCUMULATE_SRC, 1),
        ("loop-carried multiply", LOOP_MUL_ADD_SRC, 1),
        ("nested carry", NESTED_CARRY_SRC, 0),
    ];
    for (what, src, multiplies) in cases {
        let usage = scan_spirv_coopmat_usage(&compile_words(src));
        assert!(usage.declares_capability, "{what}: CooperativeMatrixKHR must be declared");
        assert_eq!(usage.mul_adds.len(), multiplies, "{what}: number of OpCooperativeMatrixMulAddKHR");
        for m in &usage.mul_adds {
            assert!(
                m.a.is_some() && m.b.is_some() && m.c.is_some() && m.result.is_some(),
                "{what}: every multiply operand type must be resolved: {m:?}"
            );
        }
        assert_eq!(
            check_spirv_coopmat_usage(&usage, &device, false),
            Ok(()),
            "{what}: must be accepted by a device that enumerates its shapes"
        );
    }

    // The integer kernels are refused, by the type rule, on a device with float entries only.
    for src in [&int_signed, &int_unsigned] {
        let usage = scan_spirv_coopmat_usage(&compile_words(src));
        assert!(matches!(
            check_spirv_coopmat_usage(&usage, &float_only, false),
            Err(CoopMatModuleRejection::TypeNotEnumerated(_))
        ));
    }
    // The f32-accumulator multiply is refused, by the MULTIPLY rule, on a device that has
    // f32 accumulators only together with an f16 result: every type is enumerated, but no
    // single entry is A f16, B f16, C f32, Result f32.
    let split = CoopMatSupport {
        feature_present: true,
        shapes: vec![
            entry(16, 16, 16, Comp::Float16, Comp::Float16, Comp::Float16, Comp::Float16),
            entry(16, 16, 16, Comp::Float16, Comp::Float16, Comp::Float32, Comp::Float16),
        ],
    };
    let usage = scan_spirv_coopmat_usage(&compile_words(LOOP_MUL_ADD_SRC));
    assert!(matches!(
        check_spirv_coopmat_usage(&usage, &split, false),
        Err(CoopMatModuleRejection::MulAddNotEnumerated(_))
    ));
}

/// A kernel whose only 8-bit use is an `i8` matrix component type (no 8-bit buffer in its
/// binding plan) still declares `OpCapability Int8`.
const INT8_MATRIX_ONLY_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@intent("an i8 matrix type with no 8-bit buffer")
fn coopmat_i8_no_buffer(o_buf: buffer[i32]) -> void {
    let z: matrix[i8, 16, 32, a] = coopmat_zero();
    let w: matrix[i32, 16, 32, a] = coopmat_convert(z);
    coopmat_store(w, o_buf, 0u32, 32u32);
    return;
}
"#;

/// Premise of the `shaderInt8` derivation: the capability is in the module while the
/// binding plan has no 8-bit buffer, so only a module-derived check can see it. (The
/// feature mapping itself is unit-tested in axc-runtime:
/// `required_device_features_follow_module_capabilities`.)
#[test]
fn int8_matrix_kernel_declares_int8_without_an_8bit_buffer() {
    let (bytes, meta) = compile_source_with_meta(INT8_MATRIX_ONLY_SRC).expect("kernel must compile");
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    const OP_CAPABILITY: u32 = 17;
    const CAPABILITY_INT8: u32 = 39;
    let mut declares_int8 = false;
    let mut cursor = 5;
    while cursor < words.len() && words[cursor] & 0xFFFF == OP_CAPABILITY {
        declares_int8 |= words[cursor + 1] == CAPABILITY_INT8;
        cursor += (words[cursor] >> 16) as usize;
    }
    assert!(declares_int8, "the module must declare OpCapability Int8");
    assert!(
        meta.binding_plan.buffers.iter().all(|b| !b.ty.needs_8bit_storage()),
        "premise: no 8-bit buffer in the binding plan"
    );
}

/// On a real device: the i8-matrix-only kernel is prepared only if `shaderInt8` is enabled.
#[test]
#[ignore]
fn int8_matrix_kernel_requires_shader_int8_from_the_module() {
    let at = "coopmat_int8_capability";
    if !gpu_tests_enabled() {
        eprintln!("{at}: AXC_ENABLE_GPU_TESTS not set; skipping");
        return;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    eprintln!("{at}: device={} shader_int8={}", ctx.physical_device_name(), ctx.enabled_features().shader_int8);
    let (bytes, meta) = compile_source_with_meta(INT8_MATRIX_ONLY_SRC).expect("kernel must compile");
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let result = ctx.prepare_kernel_checked(
        &words,
        &meta.binding_plan,
        meta.push_constant_total_bytes,
        &meta.entry_point,
        meta.coopmat.as_ref(),
        "coopmat_i8_no_buffer",
        meta.shared_memory_bytes,
    );
    if !ctx.enabled_features().shader_int8 {
        // shaderInt8 is checked before the cooperative-matrix capabilities.
        match result {
            Err(DispatchError::DeviceFeatureUnsupported { feature, .. }) => assert_eq!(feature, "shaderInt8"),
            other => panic!("{at}: expected DeviceFeatureUnsupported(shaderInt8), got {:?}", other.map(|_| ())),
        }
        return;
    }
    if !ctx.coopmat_support().feature_present {
        match result {
            Err(DispatchError::DeviceFeatureUnsupported { feature, .. }) => {
                assert_eq!(feature, "cooperativeMatrix", "{at}: unexpected missing feature");
            }
            other => panic!("{at}: expected DeviceFeatureUnsupported, got {:?}", other.map(|_| ())),
        }
        return;
    }
    let missing = missing_needs(&ctx, &Needs {
        types: &[(Comp::Sint8, 16, 32, Use::A), (Comp::Sint32, 16, 32, Use::A)],
        muls: &[],
    });
    match result {
        Ok(_) => assert!(missing.is_empty(), "{at}: prepared without {missing:?}"),
        Err(DispatchError::CoopMatModuleUnsupported { rejection, .. }) => {
            assert!(!missing.is_empty(), "{at}: refused although everything is enumerated: {rejection}");
            eprintln!("{at}: types not enumerated ({missing:?}); the shaderInt8 requirement was satisfied first");
        }
        Err(other) => panic!("{at}: unexpected error: {other:?}"),
    }
}

// ── 8. Preflight for a kernel with no multiply ────────────────────────────────

/// A kernel that uses cooperative matrices WITHOUT a `coopmat_mul_add` has no shape in its
/// metadata sidecar, so the sidecar-based preflight cannot see it. `prepare_kernel_checked`
/// must still refuse it with a typed error on a device without cooperative matrices
/// (Lavapipe in CI) instead of handing the driver a module it cannot run, and must accept
/// it on a device that enumerates the type. This is the one test in this file that does
/// its real work on Lavapipe.
#[test]
#[ignore]
fn elementwise_only_kernel_is_preflighted_from_its_spirv() {
    let at = "coopmat_elementwise_preflight";
    if !gpu_tests_enabled() {
        eprintln!("{at}: AXC_ENABLE_GPU_TESTS not set; skipping");
        return;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    eprintln!("{at}: device={}", ctx.physical_device_name());

    let (bytes, meta) = compile_source_with_meta(F32_ELEMENTWISE_SRC).expect("kernel must compile");
    assert!(
        meta.coopmat.is_none(),
        "{at}: premise — a kernel with no coopmat_mul_add carries no sidecar shape"
    );
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let usage = axc_runtime::scan_spirv_coopmat_usage(&words);
    assert!(usage.declares_capability, "{at}: the module must declare CooperativeMatrixKHR");
    assert_eq!(usage.types.len(), 1, "{at}: one f32 16x16 accumulator type; got {:?}", usage.types);

    let result = ctx.prepare_kernel_checked(
        &words,
        &meta.binding_plan,
        meta.push_constant_total_bytes,
        &meta.entry_point,
        meta.coopmat.as_ref(),
        "coopmat_ew_f32",
        meta.shared_memory_bytes,
    );
    if !ctx.coopmat_support().feature_present {
        match result {
            Err(DispatchError::DeviceFeatureUnsupported { feature, kernel }) => {
                assert_eq!(feature, "cooperativeMatrix");
                assert_eq!(kernel, "coopmat_ew_f32");
            }
            Err(other) => panic!("{at}: expected DeviceFeatureUnsupported, got {other:?}"),
            Ok(_) => panic!("{at}: a cooperative-matrix kernel must not be prepared on a device without the feature"),
        }
        return;
    }
    // Decided from the device's property list, not from the preflight under test.
    let missing = missing_needs(&ctx, &Needs { types: &[F32_ACC], muls: &[] });
    match result {
        Ok(_) => assert!(
            missing.is_empty(),
            "{at}: prepared a kernel whose matrix type the device did not enumerate: {missing:?}"
        ),
        Err(DispatchError::CoopMatModuleUnsupported { kernel, rejection }) => {
            assert!(!missing.is_empty(), "{at}: refused an enumerated type: {rejection}");
            assert_eq!(kernel, "coopmat_ew_f32");
            assert!(
                matches!(*rejection, axc_runtime::CoopMatModuleRejection::TypeNotEnumerated(_)),
                "{at}: expected TypeNotEnumerated, got {rejection:?}"
            );
        }
        Err(other) => panic!("{at}: unexpected error: {other:?}"),
    }
}
