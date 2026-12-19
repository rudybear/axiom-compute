//! CU4 AT-3111 on Vulkan (Lavapipe in CI, NVIDIA on the workstation): `sqrt` and `inverse_sqrt`
//! against an f64 CPU reference within 3 ULP, and the RMSNorm-shaped `rms_scale` kernel.
//! The CUDA leg and the cross-backend comparison are in `cuda_differential.rs`.
//!
//! `#[ignore]`-gated (`AXC_ENABLE_GPU_TESTS=1`). The worst observed error is printed
//! (`--nocapture`) so a run records the margin under the bound.

use axc_driver::compile_source_with_meta_kernel;
use axc_runtime::VulkanContext;

fn fixture() -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cuda/cu_sqrt.axc");
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {p:?}: {e}"))
}

/// Distance in representable f32 values (inputs finite, same sign).
fn ulp_diff(a: f32, b: f32) -> u32 {
    let key = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        i64::from(if bits < 0 { i32::MIN.wrapping_sub(bits) } else { bits })
    };
    (key(a) - key(b)).unsigned_abs() as u32
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Positive finite normal inputs, chosen to reach the known worst cases: the whole of [1, 1.03125)
/// (the CUDA `rsqrtf` worst inputs, 2 integer ULP, are the 8 values near 1.0156 there), [1, 4) at a
/// coprime stride (one full period of `rsqrt`), every power of two +-8 ULP (normal values only), a stride through the range
/// below FLT_MAX including FLT_MAX itself, and a log-uniform sample over [1e-20, 1e20].
fn sqrt_inputs() -> Vec<f32> {
    let mut v: Vec<f32> = vec![1.0, 4.0, 0.25, 2.0, 9.0, 0.5, 3.0, 1.0e-3, 65504.0, 16777216.0, f32::MAX];
    v.extend((0x3f80_0000u32..0x3f84_0000).map(f32::from_bits));
    v.extend((0x3f80_0000u32..0x4080_0000).step_by(509).map(f32::from_bits));
    for e in 1u32..255 {
        for k in -8i64..=8 {
            let b = i64::from(e << 23) + k;
            if (0x0080_0000..0x7f80_0000).contains(&b) {
                v.push(f32::from_bits(b as u32));
            }
        }
    }
    v.extend((0x7f00_0000u32..0x7f80_0000).step_by(4099).map(f32::from_bits));
    v.push(f32::MAX);
    v
}

fn log_uniform(n: usize) -> Vec<f32> {
    let mut r = Rng(0x1234_5678_9ABC_DEF1);
    (0..n).map(|_| 10f64.powf(-20.0 + 40.0 * r.unit()) as f32).collect()
}

fn bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn floats(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn run(ctx: &VulkanContext, kernel: &str, groups: u32, inputs: &[Vec<u8>], outs: &[usize], scalars: &[(&str, [u8; 4])]) -> Vec<Vec<u8>> {
    let (spv, meta) = compile_source_with_meta_kernel(&fixture(), Some(kernel), false)
        .unwrap_or_else(|e| panic!("{kernel}: must compile: {e}"));
    let words: Vec<u32> = spv.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    let handle = ctx
        .prepare_kernel(&words, &meta.binding_plan, meta.push_constant_total_bytes, &meta.entry_point)
        .unwrap_or_else(|e| panic!("{kernel}: pipeline failed: {e:?}"));
    let mut pc = vec![0u8; meta.push_constant_total_bytes as usize];
    for (name, b) in scalars {
        let s = meta.binding_plan.scalars.iter().find(|s| s.name == *name).unwrap_or_else(|| panic!("no scalar `{name}`"));
        pc[s.offset as usize..s.offset as usize + 4].copy_from_slice(b);
    }
    let ins: Vec<&[u8]> = inputs.iter().map(|v| v.as_slice()).collect();
    ctx.dispatch_handle(&handle, (groups, 1, 1), &ins, outs, &pc)
        .unwrap_or_else(|e| panic!("{kernel}: dispatch failed: {e:?}"))
}

fn ctx(at: &str) -> Option<VulkanContext> {
    if !axc_runtime::gpu_tests_enabled() {
        eprintln!("{at}: AXC_ENABLE_GPU_TESTS not set; skipping");
        return None;
    }
    let c = VulkanContext::new().expect("VulkanContext must init");
    eprintln!("{at}: device={}", c.physical_device_name());
    Some(c)
}

fn probe(at: &str, kernel: &str, reference: fn(f64) -> f64) {
    let Some(c) = ctx(at) else { return };
    let mut a = sqrt_inputs();
    a.extend(log_uniform(4096));
    let n = a.len();
    let out = run(&c, kernel, n.div_ceil(64) as u32, &[bytes(&a), vec![]], &[0, n * 4], &[("n", (n as u32).to_le_bytes())]);
    let got = floats(&out[1]);
    let mut worst = 0u32;
    for i in 0..n {
        let want = reference(f64::from(a[i])) as f32;
        let d = ulp_diff(got[i], want);
        worst = worst.max(d);
        assert!(d <= 3, "{kernel}({}) = {} vs {want}: {d} ulp", a[i], got[i]);
    }
    eprintln!("{at}: {kernel} worst error vs f64 reference over {n} inputs: {worst} ulp");
}

#[test]
#[ignore]
fn at_3111_sqrt_matches_f64_reference_within_3_ulp_vulkan() {
    probe("AT-3111 sqrt (Vulkan)", "sqrt_probe", f64::sqrt);
}

#[test]
#[ignore]
fn at_3111_inverse_sqrt_matches_f64_reference_within_3_ulp_vulkan() {
    probe("AT-3111 inverse_sqrt (Vulkan)", "inverse_sqrt_probe", |x| 1.0 / x.sqrt());
}

/// Tolerance of the RMSNorm outputs, from design section 9's reduction bound. The sum of squares has
/// n non-negative terms, so |ms - ref| <= 4 n 2^-24 ms (section 9) and one more rounding for the `+ eps`
/// (the division by `d` = 256 is exact). `scale = ms^-1/2` and `rms = ms^1/2` halve a relative error
/// (to first order), and the builtin itself adds at most 3 ULP (<= 3 * 2^-23 relative).
fn rms_tolerance(n: usize) -> f64 {
    let u = 2f64.powi(-24);
    0.5 * (4.0 * n as f64 + 1.0) * u * 1.001 + 3.0 * 2.0 * u
}

/// The RMSNorm shape: both builtins fed by a loop-carried sum, checked against an f64 reference.
/// Row 0 is all zeros (the padding-row case): `ms == eps` exactly, so the result is `1/sqrt(eps)`.
#[test]
#[ignore]
fn at_3111_rms_scale_matches_f64_reference_vulkan() {
    let Some(c) = ctx("AT-3111 rms_scale (Vulkan)") else { return };
    let (rows, d) = (128usize, 256usize);
    let mut r = Rng(77);
    let mut x: Vec<f32> = (0..rows * d).map(|_| (r.unit() * 4.0 - 2.0) as f32).collect();
    x[..d].fill(0.0);
    let eps = 1e-5f32;
    let out = run(
        &c,
        "rms_scale",
        (rows / 64) as u32,
        &[bytes(&x), vec![], vec![]],
        &[0, rows * 4, rows * 4],
        &[("rows", (rows as u32).to_le_bytes()), ("d", (d as u32).to_le_bytes()), ("eps", eps.to_le_bytes())],
    );
    let (scale, rms) = (floats(&out[1]), floats(&out[2]));
    let tol = rms_tolerance(d);
    let mut worst = 0f64;
    for i in 0..rows {
        let ms = x[i * d..(i + 1) * d].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64 + f64::from(eps);
        for (got, want) in [(scale[i], 1.0 / ms.sqrt()), (rms[i], ms.sqrt())] {
            let rel = (f64::from(got) - want).abs() / want;
            worst = worst.max(rel);
            assert!(rel <= tol, "row {i}: {got} vs {want} (rel {rel} > {tol})");
        }
    }
    let zero_want = 1.0 / f64::from(eps).sqrt();
    assert!((f64::from(scale[0]) - zero_want).abs() / zero_want <= tol, "all-zero row: {} vs {zero_want}", scale[0]);
    eprintln!("AT-3111 rms_scale (Vulkan): worst relative error {worst:e} (bound {tol:e}); zero row scale {}", scale[0]);
}

/// Special values for NORMAL inputs agree on every backend and are asserted on this one.
const SPECIAL_IN: [f32; 9] = [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -1.0, -4.0, -1e-20, f32::MIN_POSITIVE];

fn check_specials(at: &str, sq: &[f32], rs: &[f32]) {
    // sqrt: +-0 -> +-0, inf -> inf, negative / -inf / NaN -> NaN.
    assert_eq!(sq[0].to_bits(), 0.0f32.to_bits(), "{at}: sqrt(+0)");
    assert_eq!(sq[1].to_bits(), (-0.0f32).to_bits(), "{at}: sqrt(-0)");
    assert_eq!(sq[2], f32::INFINITY, "{at}: sqrt(inf)");
    for i in [3, 4, 5, 6, 7] {
        assert!(sq[i].is_nan(), "{at}: sqrt({}) = {} must be NaN", SPECIAL_IN[i], sq[i]);
    }
    assert!(ulp_diff(sq[8], f32::MIN_POSITIVE.sqrt()) <= 3, "{at}: sqrt(FLT_MIN) = {}", sq[8]);
    // inverse_sqrt: +-0 -> +-inf, inf -> 0, negative / -inf / NaN -> NaN.
    assert_eq!(rs[0], f32::INFINITY, "{at}: inverse_sqrt(+0)");
    assert_eq!(rs[1], f32::NEG_INFINITY, "{at}: inverse_sqrt(-0)");
    assert_eq!(rs[2].to_bits(), 0.0f32.to_bits(), "{at}: inverse_sqrt(inf)");
    for i in [3, 4, 5, 6, 7] {
        assert!(rs[i].is_nan(), "{at}: inverse_sqrt({}) = {} must be NaN", SPECIAL_IN[i], rs[i]);
    }
    let want = 1.0 / f64::from(f32::MIN_POSITIVE).sqrt();
    assert!(ulp_diff(rs[8], want as f32) <= 3, "{at}: inverse_sqrt(FLT_MIN) = {}", rs[8]);
}

#[test]
#[ignore]
fn at_3111_special_values_vulkan() {
    let at = "AT-3111 special values (Vulkan)";
    let Some(c) = ctx(at) else { return };
    let n = SPECIAL_IN.len();
    let mut got = Vec::new();
    for k in ["sqrt_probe", "inverse_sqrt_probe"] {
        let out = run(&c, k, 1, &[bytes(&SPECIAL_IN), vec![]], &[0, n * 4], &[("n", (n as u32).to_le_bytes())]);
        got.push(floats(&out[1]));
    }
    check_specials(at, &got[0], &got[1]);
}

/// Denormal operands: the SPIR-V does not declare DenormPreserve, so a device may flush them (NVIDIA
/// does: sqrt -> 0, inverse_sqrt -> +inf; a negative denormal gives -0 / -inf). The behaviour is
/// recorded, and asserted only to be either the flushed result or the finite reference.
#[test]
#[ignore]
fn at_3111_denormal_inputs_are_flushed_or_finite_vulkan() {
    let at = "AT-3111 denormals (Vulkan)";
    let Some(c) = ctx(at) else { return };
    let pos: [u32; 6] = [1, 2, 0x0000_1234, 0x0040_0000, 0x007f_fffe, 0x007f_ffff];
    let mut inp: Vec<f32> = pos.iter().map(|&b| f32::from_bits(b)).collect();
    inp.extend(pos.iter().map(|&b| f32::from_bits(b | 0x8000_0000)));
    let n = inp.len();
    let mut got = Vec::new();
    for k in ["sqrt_probe", "inverse_sqrt_probe"] {
        let out = run(&c, k, 1, &[bytes(&inp), vec![]], &[0, n * 4], &[("n", (n as u32).to_le_bytes())]);
        got.push(floats(&out[1]));
    }
    let (mut flushed, mut finite) = (0, 0);
    for i in 0..n {
        let x = f64::from(inp[i]);
        let (s, r) = (got[0][i], got[1][i]);
        if x > 0.0 {
            let (ws, wr) = (x.sqrt() as f32, (1.0 / x.sqrt()) as f32);
            let s_ok = s == 0.0 || ulp_diff(s, ws) <= 3;
            let r_ok = r == f32::INFINITY || ulp_diff(r, wr) <= 3;
            assert!(s_ok && r_ok, "{at}: x={:e}: sqrt {s} (want {ws} or 0), inverse_sqrt {r} (want {wr} or +inf)", inp[i]);
            if s == 0.0 { flushed += 1 } else { finite += 1 }
        } else {
            let s_ok = s.is_nan() || s == 0.0;
            let r_ok = r.is_nan() || r == f32::NEG_INFINITY;
            assert!(s_ok && r_ok, "{at}: x={:e}: sqrt {s}, inverse_sqrt {r}", inp[i]);
        }
    }
    eprintln!("{at}: positive denormals: {flushed} flushed to the zero/inf result, {finite} finite");
}
