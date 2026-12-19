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

/// Positive finite normal inputs: log-uniform over [1e-20, 1e20], plus exact and awkward points.
fn sqrt_inputs(n: usize) -> Vec<f32> {
    let mut r = Rng(0x1234_5678_9ABC_DEF1);
    let mut v: Vec<f32> = vec![1.0, 4.0, 0.25, 2.0, 9.0, 1e-20, 1e20, 0.5, 3.0, 1.0e-3, 65504.0, 16777216.0];
    while v.len() < n {
        let e = -20.0 + 40.0 * r.unit();
        v.push(10f64.powf(e) as f32);
    }
    v.truncate(n);
    v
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
    let n = 4096usize;
    let a = sqrt_inputs(n);
    let out = run(&c, kernel, (n / 64) as u32, &[bytes(&a), vec![]], &[0, n * 4], &[("n", (n as u32).to_le_bytes())]);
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

/// The RMSNorm shape: both builtins fed by a loop-carried sum, checked against an f64 reference.
#[test]
#[ignore]
fn at_3111_rms_scale_matches_f64_reference_vulkan() {
    let Some(c) = ctx("AT-3111 rms_scale (Vulkan)") else { return };
    let (rows, d) = (128usize, 256usize);
    let mut r = Rng(77);
    let x: Vec<f32> = (0..rows * d).map(|_| (r.unit() * 4.0 - 2.0) as f32).collect();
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
    let mut worst = 0f64;
    for i in 0..rows {
        let ms = x[i * d..(i + 1) * d].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64 + f64::from(eps);
        for (got, want) in [(scale[i], 1.0 / ms.sqrt()), (rms[i], ms.sqrt())] {
            let rel = (f64::from(got) - want).abs() / want;
            worst = worst.max(rel);
            assert!(rel <= 1e-5, "row {i}: {got} vs {want} (rel {rel})");
        }
    }
    eprintln!("AT-3111 rms_scale (Vulkan): worst relative error vs f64 reference: {worst:e}");
}
