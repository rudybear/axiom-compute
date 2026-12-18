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
//! `#[ignore]`-gated (AXC_ENABLE_GPU_TESTS=1). Each test skips cleanly, with a message,
//! on a device without cooperative matrices (Lavapipe in CI), with a subgroup size other
//! than 32, or that does not enumerate the matrix types the kernel uses.

use axc_driver::compile_source_with_meta;
use axc_runtime::{DispatchError, VulkanContext};

fn gpu_tests_enabled() -> bool {
    std::env::var("AXC_ENABLE_GPU_TESTS").as_deref() == Ok("1")
}

/// Create a context, or `None` (with a message) when the test must skip on this device.
fn coopmat_context(at: &str) -> Option<VulkanContext> {
    if !gpu_tests_enabled() {
        eprintln!("{at}: AXC_ENABLE_GPU_TESTS not set; skipping");
        return None;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    eprintln!("{at}: device={}", ctx.physical_device_name());
    if !ctx.coopmat_support().feature_present {
        eprintln!("{at}: cooperative matrices not supported on {}; skip", ctx.physical_device_name());
        return None;
    }
    if ctx.subgroup_size() != 32 {
        eprintln!("{at}: subgroup_size()={} != 32; skip", ctx.subgroup_size());
        return None;
    }
    Some(ctx)
}

/// One buffer argument, in kernel parameter order.
enum Buf<'a> {
    /// Read-only input with these bytes.
    In(&'a [u8]),
    /// Output of this many bytes (zero-initialised).
    Out(usize),
}

/// Compile and dispatch `src` once with a single workgroup. Returns the buffers after the
/// dispatch (inputs included, in parameter order), or `None` on a typed skip.
fn run_kernel(
    at: &str,
    ctx: &VulkanContext,
    src: &str,
    kernel_name: &str,
    bufs: &[Buf<'_>],
    scalars: &[(&str, [u8; 4])],
) -> Option<Vec<Vec<u8>>> {
    let (bytes, meta) = compile_source_with_meta(src)
        .unwrap_or_else(|e| panic!("{at}: {kernel_name} must compile: {e:?}"));
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let handle = match ctx.prepare_kernel_checked(
        &words,
        &meta.binding_plan,
        meta.push_constant_total_bytes,
        &meta.entry_point,
        meta.coopmat.as_ref(),
        kernel_name,
        meta.shared_memory_bytes,
    ) {
        Ok(h) => h,
        Err(DispatchError::CoopMatUnsupported { reason, .. }) => {
            eprintln!("{at}: {kernel_name} CoopMatUnsupported (typed skip): {reason}");
            return None;
        }
        Err(DispatchError::DeviceFeatureUnsupported { feature, kernel }) => {
            eprintln!("{at}: {kernel_name} DeviceFeatureUnsupported {feature}/{kernel} (typed skip)");
            return None;
        }
        Err(e) => panic!("{at}: {kernel_name} prepare_kernel_checked failed: {e:?}"),
    };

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
        Err(DispatchError::CoopMatUnsupported { reason, .. }) => {
            eprintln!("{at}: {kernel_name} CoopMatUnsupported at dispatch (typed skip): {reason}");
            None
        }
        Err(e) => panic!("{at}: {kernel_name} dispatch failed: {e:?}"),
    }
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
    let p: Vec<f32> = x.iter().map(|v| v.abs() * 1000.0 + 0.75).collect();
    assert!(x.iter().any(|v| *v < 0.0 && v.fract() != 0.0), "fixture must exercise negative truncation");

    let Some(out) = run_kernel(
        at, &ctx, CONVERT_SRC, "coopmat_conv",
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

// ── 6. Preflight for a kernel with no multiply ────────────────────────────────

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
    let all_types_enumerated = usage
        .types
        .iter()
        .all(|t| axc_runtime::coopmat_type_supported(t, ctx.coopmat_support()));
    match result {
        Ok(_) => assert!(all_types_enumerated, "{at}: prepared a kernel whose matrix type the device did not enumerate"),
        Err(DispatchError::CoopMatUnsupported { reason, .. }) => {
            assert!(!all_types_enumerated, "{at}: refused an enumerated type: {reason}");
        }
        Err(other) => panic!("{at}: unexpected error: {other:?}"),
    }
}
