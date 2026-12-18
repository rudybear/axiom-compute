//! GPU execution tests for the explicit scalar conversion builtins
//! (`f32_from_f16`, `f32_from_i32`, `i32_from_f32`, `u32_from_f32`, `i32_from_u32`,
//! `u32_from_i32`, `u8_from_u32`, `i8_from_i32`, `u32_from_u8`, `i32_from_i8`) and the
//! GLSL.std.450 f32 helpers that go with them (`floor`, `round`, `abs`, `fmin`, `fmax`).
//!
//! 1. `quantize_f16_i8`: `buffer[f16]` -> f32 -> scale -> round -> clamp -> i32 -> i8 ->
//!    `buffer[i8]` (activation quantization).
//! 2. `unpack_nibbles_*`: 4-bit codes extracted from u32 words, narrowed to u8 / i8,
//!    staged in `shared[u8, N]` / `shared[i8, N]`, read back by a DIFFERENT lane after a
//!    barrier and copied to an 8-bit output buffer (and widened to a 32-bit one).
//! 3. `cast_matrix`: every conversion and helper once per element.
//!
//! Every output is compared BIT-EXACTLY against a CPU reference. The fixtures keep each
//! floating-point step exact (products with at most 16 significant bits, integers below
//! 2^24, float-to-int inputs inside the result range), so the comparison does not depend
//! on the device's rounding mode, and no input reaches the undefined cases of
//! `OpConvertFToS` / `OpConvertFToU` / `FMin` / `FMax`.
//!
//! `#[ignore]`-gated (AXC_ENABLE_GPU_TESTS=1). None of the kernels uses cooperative
//! matrices or subgroup ops, so they run on Lavapipe; a device without 8-bit / 16-bit
//! storage or Int8 / Float16 is a typed skip with a message.

use axc_driver::compile_source_with_meta;
use axc_runtime::{DispatchError, VulkanContext};
use half::f16;

fn gpu_context(at: &str) -> Option<VulkanContext> {
    if std::env::var("AXC_ENABLE_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("{at}: AXC_ENABLE_GPU_TESTS not set; skipping");
        return None;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    eprintln!("{at}: device={}", ctx.physical_device_name());
    Some(ctx)
}

/// One buffer argument, in kernel parameter order.
enum Buf<'a> {
    /// Read-only input with these bytes.
    In(&'a [u8]),
    /// Output of this many bytes (zero-initialised).
    Out(usize),
}

/// Compile and dispatch `src` once with `groups` workgroups along x. Returns the buffers
/// after the dispatch (inputs included, in parameter order), or `None` on a typed skip.
fn run_kernel(
    at: &str,
    ctx: &VulkanContext,
    src: &str,
    kernel_name: &str,
    groups: u32,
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

    match ctx.dispatch_handle(&handle, (groups, 1, 1), &inputs, &out_sizes, &pc) {
        Ok(v) => Some(v),
        Err(e) => panic!("{at}: {kernel_name} dispatch failed: {e:?}"),
    }
}

// ── Fixture + byte helpers ────────────────────────────────────────────────────

struct XorShift(u64);

impl XorShift {
    fn next_u32(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
}

fn le_bytes_u32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn le_bytes_i32(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn le_bytes_f32(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn read_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn read_i32(b: &[u8]) -> Vec<i32> {
    read_u32(b).into_iter().map(|x| x as i32).collect()
}

fn assert_all_eq<T: PartialEq + std::fmt::Debug>(at: &str, what: &str, got: &[T], want: &[T]) {
    assert_eq!(got.len(), want.len(), "{at}: {what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g, w, "{at}: {what}[{i}]: gpu={g:?} cpu={w:?}");
    }
}

// ── 1. f16 -> i8 quantization ─────────────────────────────────────────────────

const QUANTIZE_SRC: &str = r#"
@kernel
@workgroup(64,1,1)
@intent("quantize f16 activations to int8: q = clamp(round_even(x * scale), -128, 127)")
@complexity(O(n))
fn quantize_f16_i8(n: u32, scale: f32, x: readonly_buffer[f16], q: buffer[i8]) -> void {
    let i: u32 = gid(0);
    if i < n {
        let h: f16 = x[i];
        let v: f32 = f32_from_f16(h);
        let r: f32 = round(v * scale);
        let c: f32 = fmax(fmin(r, 127.0f32), -128.0f32);
        let qi: i32 = i32_from_f32(c);
        q[i] = i8_from_i32(qi);
    }
    return;
}
"#;

/// CPU reference for `quantize_f16_i8`, one element.
fn quantize_ref(h: f16, scale: f32) -> i8 {
    let v: f32 = h.to_f32();
    let r: f32 = (v * scale).round_ties_even();
    let c: f32 = r.clamp(-128.0, 127.0);
    // `c` is an integer in [-128, 127]: both conversions are exact.
    (c as i32) as i8
}

/// 256 finite f16 inputs: hand-picked edge cases, then pseudo-random finite bit patterns.
fn quantize_inputs() -> Vec<f16> {
    let mut v: Vec<f16> = [
        0.0f32, -0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5, 4.5, -4.5,
        0.25, -0.25, 0.75, -0.75, 126.5, 127.0, 127.5, 128.0, 128.5, -127.5, -128.0,
        -128.5, -129.0, 253.0, 254.0, 255.0, 256.0, -255.0, -256.0, -257.0, 1000.0,
        -1000.0, 65504.0, -65504.0, 10.16, -10.16, 5.08, 0.04, -0.04, 0.12, 10.2, -10.2,
    ]
    .iter()
    .map(|&x| f16::from_f32(x))
    .collect();
    // Smallest subnormal and smallest normal, both signs.
    v.extend([0x0001u16, 0x8001, 0x0400, 0x8400].map(f16::from_bits));
    let mut rng = XorShift(0x5CA1_AB1E_0F16_0001);
    while v.len() < 256 {
        let h = f16::from_bits(rng.next_u32() as u16);
        if h.is_finite() {
            v.push(h);
        }
    }
    v
}

#[test]
#[ignore]
fn quantize_f16_to_i8_matches_cpu() {
    let at = "scalar_casts/quantize";
    let Some(ctx) = gpu_context(at) else { return };

    let x: Vec<f16> = quantize_inputs();
    let x_bytes: Vec<u8> = x.iter().flat_map(|h| h.to_bits().to_le_bytes()).collect();

    // Each scale has at most 5 significant bits, so `x * scale` (11-bit f16 mantissa) is
    // exact in f32. 0.5 puts odd integers on ties; 12.5 saturates most inputs.
    // `n` below the element count checks the guard leaves the tail untouched.
    for (scale, n) in [(0.5f32, 256u32), (1.0, 256), (12.5, 256), (100.0, 200), (0.03125, 256)] {
        let Some(out) = run_kernel(
            at, &ctx, QUANTIZE_SRC, "quantize_f16_i8", 4,
            &[Buf::In(&x_bytes), Buf::Out(256)],
            &[("n", n.to_le_bytes()), ("scale", scale.to_le_bytes())],
        ) else { return };

        let got: Vec<i8> = out[1].iter().map(|&b| b as i8).collect();
        let want: Vec<i8> = x
            .iter()
            .enumerate()
            .map(|(i, &h)| if (i as u32) < n { quantize_ref(h, scale) } else { 0 })
            .collect();
        assert_all_eq(at, &format!("q (scale={scale}, n={n})"), &got, &want);

        // The fixture must exercise both saturation ends and the interior, or the clamp
        // and the narrowing are not really tested.
        if scale >= 1.0 {
            assert!(want.contains(&127) && want.contains(&-128), "{at}: scale={scale}: no saturation");
        }
        assert!(want.iter().any(|&q| q != 0 && q != 127 && q != -128), "{at}: scale={scale}: no interior value");
    }
    // Ties round to even, not away from zero: 2.5 * 1.0 -> 2, 3.5 -> 4, -2.5 -> -2.
    assert_eq!(quantize_ref(f16::from_f32(2.5), 1.0), 2);
    assert_eq!(quantize_ref(f16::from_f32(3.5), 1.0), 4);
    assert_eq!(quantize_ref(f16::from_f32(-2.5), 1.0), -2);
}

// ── 2. 4-bit codes -> shared[u8 / i8] ─────────────────────────────────────────

/// Unsigned codes: `codes[...] = u8_from_u32(code)`.
const UNPACK_U8_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@intent("unpack 4-bit codes from u32 words into shared[u8], then copy out")
@complexity(O(n))
fn unpack_nibbles_u8(words: readonly_buffer[u32], out8: buffer[u8], out32: buffer[u32]) -> void {
    shared codes: shared[u8, 256];
    let t: u32 = local_invocation_id(0u32);
    let w: u32 = words[t];
    for k in range(0u32, 8u32) {
        let code: u32 = band(lshr(w, k * 4u32), 15u32);
        codes[t * 8u32 + k] = u8_from_u32(code);
    }
    workgroup_barrier();
    // Copy out the codes another lane staged, so the values must come from shared memory.
    for k in range(0u32, 8u32) {
        let src: u32 = (31u32 - t) * 8u32 + k;
        out8[src] = codes[src];
        out32[src] = u32_from_u8(codes[src]);
    }
    return;
}
"#;

/// Signed codes centred on zero (`code - 8`, as in a signed 4-bit quantizer):
/// `codes[...] = i8_from_i32(...)`.
const UNPACK_I8_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@intent("unpack signed 4-bit codes from u32 words into shared[i8], then copy out")
@complexity(O(n))
fn unpack_nibbles_i8(words: readonly_buffer[u32], out8: buffer[i8], out32: buffer[i32]) -> void {
    shared codes: shared[i8, 256];
    let t: u32 = local_invocation_id(0u32);
    let w: u32 = words[t];
    for k in range(0u32, 8u32) {
        let code: u32 = band(lshr(w, k * 4u32), 15u32);
        let centred: i32 = i32_from_u32(code) - 8i32;
        codes[t * 8u32 + k] = i8_from_i32(centred);
    }
    workgroup_barrier();
    for k in range(0u32, 8u32) {
        let src: u32 = (31u32 - t) * 8u32 + k;
        out8[src] = codes[src];
        out32[src] = i32_from_i8(codes[src]);
    }
    return;
}
"#;

/// 32 words: every nibble value appears in every nibble position, then random words.
fn nibble_words() -> Vec<u32> {
    let mut v: Vec<u32> = (0u32..16).map(|c| c * 0x1111_1111).collect();
    v.extend([0x0123_4567, 0x89AB_CDEF, 0xFEDC_BA98, 0x7654_3210, 0xF0F0_0F0F, 0x8000_0001]);
    let mut rng = XorShift(0x0B1B_B1E5_C0DE_0004);
    while v.len() < 32 {
        v.push(rng.next_u32());
    }
    v
}

#[test]
#[ignore]
fn unpack_nibbles_into_shared_u8_matches_cpu() {
    let at = "scalar_casts/unpack_u8";
    let Some(ctx) = gpu_context(at) else { return };
    let words: Vec<u32> = nibble_words();
    let Some(out) = run_kernel(
        at, &ctx, UNPACK_U8_SRC, "unpack_nibbles_u8", 1,
        &[Buf::In(&le_bytes_u32(&words)), Buf::Out(256), Buf::Out(1024)],
        &[],
    ) else { return };

    let want8: Vec<u8> = words
        .iter()
        .flat_map(|&w| (0..8).map(move |k| ((w >> (k * 4)) & 15) as u8))
        .collect();
    let want32: Vec<u32> = want8.iter().map(|&c| c as u32).collect();
    assert_all_eq(at, "out8", &out[1], &want8);
    assert_all_eq(at, "out32", &read_u32(&out[2]), &want32);
    for code in 0u8..16 {
        assert!(want8.contains(&code), "{at}: fixture never produces code {code}");
    }
}

#[test]
#[ignore]
fn unpack_nibbles_into_shared_i8_matches_cpu() {
    let at = "scalar_casts/unpack_i8";
    let Some(ctx) = gpu_context(at) else { return };
    let words: Vec<u32> = nibble_words();
    let Some(out) = run_kernel(
        at, &ctx, UNPACK_I8_SRC, "unpack_nibbles_i8", 1,
        &[Buf::In(&le_bytes_u32(&words)), Buf::Out(256), Buf::Out(1024)],
        &[],
    ) else { return };

    let want8: Vec<i8> = words
        .iter()
        .flat_map(|&w| (0..8).map(move |k| (((w >> (k * 4)) & 15) as i32 - 8) as i8))
        .collect();
    let want32: Vec<i32> = want8.iter().map(|&c| c as i32).collect();
    let got8: Vec<i8> = out[1].iter().map(|&b| b as i8).collect();
    assert_all_eq(at, "out8", &got8, &want8);
    assert_all_eq(at, "out32", &read_i32(&out[2]), &want32);
    assert!(want8.contains(&-8) && want8.contains(&7), "{at}: fixture misses an end of the range");
}

// ── 3. Every conversion once ──────────────────────────────────────────────────

const CAST_MATRIX_SRC: &str = r#"
@kernel
@workgroup(64,1,1)
@intent("apply every scalar conversion builtin and f32 helper to each element")
@complexity(O(n))
fn cast_matrix(
    a: readonly_buffer[i32],
    m: readonly_buffer[i32],
    f: readonly_buffer[f32],
    u: readonly_buffer[u32],
    s8: readonly_buffer[i8],
    b8: readonly_buffer[u8],
    o_f: buffer[f32],
    o_i: buffer[i32],
    o_u: buffer[u32],
    o_s8: buffer[i8],
    o_b8: buffer[u8]
) -> void {
    let i: u32 = gid(0);
    let ai: i32 = a[i];
    let fi: f32 = f[i];
    let ui: u32 = u[i];

    o_f[i * 4u32] = f32_from_i32(m[i]);
    o_f[i * 4u32 + 1u32] = floor(fi);
    o_f[i * 4u32 + 2u32] = abs(fi);
    o_f[i * 4u32 + 3u32] = round(fi);

    o_i[i * 4u32] = i32_from_f32(fi);
    o_i[i * 4u32 + 1u32] = i32_from_u32(ui);
    o_i[i * 4u32 + 2u32] = i32_from_i8(s8[i]);
    o_i[i * 4u32 + 3u32] = i32_from_i8(i8_from_i32(ai));

    o_u[i * 4u32] = u32_from_f32(abs(fi) * 2.0f32);
    o_u[i * 4u32 + 1u32] = u32_from_i32(ai);
    o_u[i * 4u32 + 2u32] = u32_from_u8(b8[i]);
    o_u[i * 4u32 + 3u32] = u32_from_u8(u8_from_u32(ui));

    o_s8[i] = i8_from_i32(ai);
    o_b8[i] = u8_from_u32(ui);
    return;
}
"#;

#[test]
#[ignore]
fn every_scalar_cast_matches_cpu() {
    let at = "scalar_casts/cast_matrix";
    let Some(ctx) = gpu_context(at) else { return };
    const N: usize = 128;
    let mut rng = XorShift(0xCA57_0000_0000_0003);

    // a: arbitrary 32-bit patterns (bitcast, narrowing keeps the low 8 bits).
    let mut a: Vec<i32> = vec![0, 1, -1, 127, 128, -128, -129, 255, 256, i32::MAX, i32::MIN, 0x1234_5680];
    // u: arbitrary 32-bit patterns.
    let mut u: Vec<u32> = vec![0, 1, 127, 128, 255, 256, 0x7FFF_FFFF, 0x8000_0000, u32::MAX, 0xDEAD_BE80];
    // m: |m| <= 2^24, so f32_from_i32 is exact.
    let mut m: Vec<i32> = vec![0, 1, -1, 16_777_216, -16_777_216, 16_777_215, 12_345_678, -7];
    // f: finite, |f| < 2^31 so i32_from_f32 is defined and u32_from_f32(|f| * 2) < 2^32.
    let mut f: Vec<f32> = vec![
        0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.999_999_94, -0.999_999_94, 2.7, -2.7,
        1.0e9, -1.0e9, 2_147_483_520.0, -2_147_483_520.0, 16_777_217.0, 8_388_607.5,
        -8_388_607.5, 1.0e-30, -1.0e-30, 123_456.79,
    ];
    while a.len() < N { a.push(rng.next_u32() as i32); }
    while u.len() < N { u.push(rng.next_u32()); }
    while m.len() < N { m.push((rng.next_u32() >> 8) as i32 - (1 << 23)); }
    while f.len() < N {
        // Mixed magnitudes: integer part up to 2^20 with 1/16 fractional steps, both signs.
        let sixteenths = (rng.next_u32() >> 7) as i32 - (1 << 24);
        f.push(sixteenths as f32 / 16.0);
    }
    let s8: Vec<i8> = (0..N).map(|i| (i as i32 * 2 - 128) as i8).collect();
    let b8: Vec<u8> = (0..N).map(|i| (i * 2 + 1) as u8).collect();
    let s8_bytes: Vec<u8> = s8.iter().map(|&x| x as u8).collect();

    let Some(out) = run_kernel(
        at, &ctx, CAST_MATRIX_SRC, "cast_matrix", 2,
        &[
            Buf::In(&le_bytes_i32(&a)), Buf::In(&le_bytes_i32(&m)), Buf::In(&le_bytes_f32(&f)),
            Buf::In(&le_bytes_u32(&u)), Buf::In(&s8_bytes), Buf::In(&b8),
            Buf::Out(N * 16), Buf::Out(N * 16), Buf::Out(N * 16), Buf::Out(N), Buf::Out(N),
        ],
        &[],
    ) else { return };

    let mut want_f: Vec<u32> = Vec::new();
    let mut want_i: Vec<i32> = Vec::new();
    let mut want_u: Vec<u32> = Vec::new();
    for i in 0..N {
        assert!(m[i].unsigned_abs() <= 1 << 24);
        assert!(f[i].is_finite() && f[i].abs() < 2_147_483_648.0);
        want_f.extend([
            (m[i] as f32).to_bits(),
            f[i].floor().to_bits(),
            f[i].abs().to_bits(),
            f[i].round_ties_even().to_bits(),
        ]);
        want_i.extend([f[i] as i32, u[i] as i32, s8[i] as i32, (a[i] as i8) as i32]);
        want_u.extend([(f[i].abs() * 2.0) as u32, a[i] as u32, b8[i] as u32, (u[i] as u8) as u32]);
    }
    let want_s8: Vec<i8> = a.iter().map(|&x| x as i8).collect();
    let want_b8: Vec<u8> = u.iter().map(|&x| x as u8).collect();

    // f32 results are compared as bit patterns (so -0.0 vs +0.0 would be caught).
    assert_all_eq(at, "o_f [f32_from_i32, floor, abs, round] bits", &read_u32(&out[6]), &want_f);
    assert_all_eq(at, "o_i [i32_from_f32, i32_from_u32, i32_from_i8, narrow+widen]", &read_i32(&out[7]), &want_i);
    assert_all_eq(at, "o_u [u32_from_f32, u32_from_i32, u32_from_u8, narrow+widen]", &read_u32(&out[8]), &want_u);
    let got_s8: Vec<i8> = out[9].iter().map(|&b| b as i8).collect();
    assert_all_eq(at, "o_s8 [i8_from_i32]", &got_s8, &want_s8);
    assert_all_eq(at, "o_b8 [u8_from_u32]", &out[10], &want_b8);
}
