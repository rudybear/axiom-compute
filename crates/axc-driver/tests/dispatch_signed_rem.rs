//! AT-3063b (CU1b fix round, B1): signed `%` on SPIR-V.
//!
//! The SPIR-V path used to emit `OpSRem`, which the Vulkan environment makes poison when an operand
//! is negative. It is now lowered with `OpSDiv` (`x - (x / y) * y`, with a guard for a non-literal
//! divisor). `x % 0` and `MIN % -1` are 0, as on CUDA. This test dispatches signed-`%` kernels over
//! 64 (x, y) pairs and compares against a CPU model of truncated remainder with those zero cases.
//!
//! GPU-gated: `#[ignore]` plus `AXC_ENABLE_GPU_TESTS=1`; runs on Lavapipe in CI.

use axc_driver::compile_source_with_meta_kernel;
use axc_runtime::VulkanContext;

fn gpu_tests_enabled() -> bool {
    axc_runtime::gpu_tests_enabled()
}

const SRC: &str = r#"
@kernel
@workgroup(64, 1, 1)
fn srem32(n: u32, a: readonly_buffer[i32], b: readonly_buffer[i32], out: buffer[i32]) -> void {
    let g: u32 = gid(0u32);
    if g < n {
        out[g] = a[g] % b[g];
    }
    return;
}

@kernel
@workgroup(64, 1, 1)
fn srem64(n: u32, a: readonly_buffer[i64], b: readonly_buffer[i64], out: buffer[i64]) -> void {
    let g: u32 = gid(0u32);
    if g < n {
        out[g] = a[g] % b[g];
    }
    return;
}

// Literal divisors: 7 (plain), -1 and 0 (both fold to 0).
@kernel
@workgroup(64, 1, 1)
fn srem_lit(n: u32, a: readonly_buffer[i32], o7: buffer[i32], om1: buffer[i32], o0: buffer[i32]) -> void {
    let g: u32 = gid(0u32);
    if g < n {
        o7[g] = a[g] % 7i32;
        om1[g] = a[g] % -1i32;
        o0[g] = a[g] % 0i32;
    }
    return;
}

// Narrow signed type (R2-B1): the -1 and MIN constants must be sign-extended literals. There is no i16
// in source (no i16 buffers, literals or casts), so i8 is the narrow case that can be dispatched.
@kernel
@workgroup(64, 1, 1)
fn srem8(n: u32, a: readonly_buffer[i8], b: readonly_buffer[i8], out: buffer[i8]) -> void {
    let g: u32 = gid(0u32);
    if g < n {
        out[g] = a[g] % b[g];
    }
    return;
}

@kernel
@workgroup(64, 1, 1)
fn srem8_cast(n: u32, a: readonly_buffer[i8], o5: buffer[i8], om1: buffer[i8], o0: buffer[i8]) -> void {
    let g: u32 = gid(0u32);
    if g < n {
        o5[g] = a[g] % i8_from_i32(5i32);
        om1[g] = a[g] % i8_from_i32(-1i32);
        o0[g] = a[g] % i8_from_i32(0i32);
    }
    return;
}
"#;

/// Truncated remainder with the design's zero cases.
fn model32(x: i32, y: i32) -> i32 {
    if y == 0 { 0 } else { x.wrapping_rem(y) }
}
fn model64(x: i64, y: i64) -> i64 {
    if y == 0 { 0 } else { x.wrapping_rem(y) }
}

fn pairs32() -> Vec<(i32, i32)> {
    let mut v: Vec<(i32, i32)> = vec![
        (-7, 3), (7, -3), (-7, -3), (7, 3), (i32::MIN, -1), (i32::MIN, 0), (5, 0), (-5, 0), (0, 0), (-1, -1),
        (i32::MIN, 1), (i32::MIN, 2), (i32::MIN, -3), (i32::MAX, -1), (i32::MAX, 2), (-2147483647, 2),
    ];
    let mut s: u64 = 0x1234_5678_9abc_def1;
    while v.len() < 64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let x = (s >> 32) as i32;
        let y = ((s as i32) >> (s % 20)).max(i32::MIN + 1);
        v.push((x, if y == 0 { -3 } else { y }));
    }
    v
}

fn bytes32(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn bytes64(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn run(ctx: &VulkanContext, kernel: &str, inputs: &[&[u8]], outputs: &[usize]) -> Vec<Vec<u8>> {
    let (spv, meta) = compile_source_with_meta_kernel(SRC, Some(kernel), false).expect("compiles");
    let words: Vec<u32> = spv.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    let handle = ctx
        .prepare_kernel(&words, &meta.binding_plan, meta.push_constant_total_bytes, &meta.entry_point)
        .unwrap_or_else(|e| panic!("{kernel}: pipeline: {e:?}"));
    let mut push = vec![0u8; meta.push_constant_total_bytes as usize];
    let n = meta.binding_plan.scalars.iter().find(|s| s.name == "n").expect("scalar n");
    push[n.offset as usize..n.offset as usize + 4].copy_from_slice(&64u32.to_le_bytes());
    ctx.dispatch_handle(&handle, (1, 1, 1), inputs, outputs, &push).unwrap_or_else(|e| panic!("{kernel}: dispatch: {e:?}"))
}

#[test]
#[ignore]
fn at_3063b_signed_rem_i32_matches_the_cpu_model() {
    if !gpu_tests_enabled() {
        eprintln!("AT-3063b: AXC_ENABLE_GPU_TESTS not set; skipping");
        return;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    let p = pairs32();
    assert_eq!(p.len(), 64);
    let (a, b): (Vec<i32>, Vec<i32>) = p.iter().copied().unzip();
    let out = run(&ctx, "srem32", &[&bytes32(&a), &bytes32(&b), &[]], &[0, 0, 64 * 4]);
    let got: Vec<i32> = out[2].chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    for (i, &(x, y)) in p.iter().enumerate() {
        assert_eq!(got[i], model32(x, y), "pair {i}: {x} % {y}");
    }
    assert!(p.iter().filter(|&&(x, y)| (x < 0 || y < 0) && y != 0).count() >= 20, "negative-operand pairs");
    eprintln!("AT-3063b i32: 64 pairs match on {}", ctx.physical_device_name());
}

#[test]
#[ignore]
fn at_3063b_signed_rem_i64_matches_the_cpu_model() {
    if !gpu_tests_enabled() {
        eprintln!("AT-3063b: AXC_ENABLE_GPU_TESTS not set; skipping");
        return;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    let mut p: Vec<(i64, i64)> = pairs32().into_iter().map(|(x, y)| (i64::from(x) << 20 | 5, i64::from(y) << 3 | 1)).collect();
    // Fix up the 64-bit specials.
    p[4] = (i64::MIN, -1);
    p[5] = (i64::MIN, 0);
    p[6] = (5, 0);
    p[8] = (0, 0);
    p[9] = (-1, -1);
    let (a, b): (Vec<i64>, Vec<i64>) = p.iter().copied().unzip();
    let out = run(&ctx, "srem64", &[&bytes64(&a), &bytes64(&b), &[]], &[0, 0, 64 * 8]);
    let got: Vec<i64> = out[2].chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect();
    for (i, &(x, y)) in p.iter().enumerate() {
        assert_eq!(got[i], model64(x, y), "pair {i}: {x} % {y}");
    }
}

#[test]
#[ignore]
fn at_3063b_signed_rem_by_literals() {
    if !gpu_tests_enabled() {
        eprintln!("AT-3063b: AXC_ENABLE_GPU_TESTS not set; skipping");
        return;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    let a: Vec<i32> = pairs32().iter().map(|&(x, _)| x).collect();
    let out = run(&ctx, "srem_lit", &[&bytes32(&a), &[], &[], &[]], &[0, 64 * 4, 64 * 4, 64 * 4]);
    let rd = |b: &[u8]| -> Vec<i32> { b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    let (o7, om1, o0) = (rd(&out[1]), rd(&out[2]), rd(&out[3]));
    for (i, &x) in a.iter().enumerate() {
        assert_eq!(o7[i], x.wrapping_rem(7), "{x} % 7");
        assert_eq!(om1[i], 0, "{x} % -1");
        assert_eq!(o0[i], 0, "{x} % 0");
    }
}

fn pairs8() -> Vec<(i8, i8)> {
    let mut v: Vec<(i8, i8)> = vec![
        (-7, 3), (7, -3), (-7, -3), (7, 3), (i8::MIN, -1), (i8::MIN, 0), (5, 0), (-5, 0), (0, 0), (-1, -1),
        (i8::MIN, 1), (i8::MIN, 2), (i8::MIN, -3), (i8::MAX, -1), (i8::MAX, 2), (-127, 2), (i8::MIN, i8::MIN),
    ];
    let mut s: u64 = 0x0bad_cafe_1234_5679;
    while v.len() < 64 {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        v.push(((s >> 40) as i8, ((s >> 8) as i8) >> (s % 5)));
    }
    v
}

#[test]
#[ignore]
fn at_3063b_signed_rem_i8_matches_the_cpu_model() {
    if !gpu_tests_enabled() {
        eprintln!("AT-3063b: AXC_ENABLE_GPU_TESTS not set; skipping");
        return;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    let p = pairs8();
    let (a, b): (Vec<i8>, Vec<i8>) = p.iter().copied().unzip();
    let ab: Vec<u8> = a.iter().map(|&x| x as u8).collect();
    let bb: Vec<u8> = b.iter().map(|&x| x as u8).collect();
    let out = run(&ctx, "srem8", &[&ab, &bb, &[]], &[0, 0, 64]);
    for (i, &(x, y)) in p.iter().enumerate() {
        let want: i8 = if y == 0 { 0 } else { x.wrapping_rem(y) };
        assert_eq!(out[2][i] as i8, want, "pair {i}: {x} % {y}");
    }
    let out = run(&ctx, "srem8_cast", &[&ab, &[], &[], &[]], &[0, 64, 64, 64]);
    for (i, &x) in a.iter().enumerate() {
        assert_eq!(out[1][i] as i8, x.wrapping_rem(5), "{x} % 5");
        assert_eq!(out[2][i] as i8, 0, "{x} % -1");
        assert_eq!(out[3][i] as i8, 0, "{x} % 0");
    }
}
