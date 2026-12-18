//! GPU execution tests for `coopmat_load_bits` / `coopmat_store_bits` (cooperative-matrix
//! load / store that reinterprets `u32` storage as packed f16 components) and for
//! `f16_bits_from_f32`.
//!
//! What is established on the device, not just in the SPIR-V:
//!
//! - one `u32` word holds two f16 components, LOW 16 bits first;
//! - the offset and the stride of the punned builtins count u32 WORDS (a B tile is staged
//!   at word offset 128 with a padded row pitch of 12 words and must load correctly);
//! - a 16x16 f16 A and B loaded from `shared[u32, N]` and multiplied into an f32
//!   accumulator give bit-for-bit the CPU reference and bit-for-bit the same kernel staged
//!   through `shared[f16, N]`;
//! - the Marlin pattern `(q & 0x000f000f) | 0x64006400` loads as the f16 values 1024 + code;
//! - how the device's cooperative-matrix multiply treats f16 SUBNORMAL operands. This one
//!   is REPORTED on stderr, not asserted: IEEE says they are `code * 2^-24`, but Vulkan
//!   does not require denormals to be preserved unless float-controls modes are requested.
//!
//! Every reference is exact (dyadic rationals and small integers well inside the f32
//! mantissa), so the comparisons are bit-exact and independent of FMA contraction and of
//! summation order.
//!
//! `#[ignore]`-gated (AXC_ENABLE_GPU_TESTS=1). The skip rules are those of
//! `dispatch_coopmat_elementwise.rs`, decided from what the DEVICE reports before anything
//! is asserted about the kernel: no cooperative-matrix feature (Lavapipe in CI), a subgroup
//! size other than 32 (the kernels are `@workgroup(32,1,1)`), or the device not enumerating
//! the f16 x f16 -> f32 16x16x16 multiply. Once the device enumerates it, a refusal by
//! `prepare_kernel_checked` is a FAILURE. `f16_bits_from_f32_matches_cpu` needs no
//! cooperative matrix and runs on every device, Lavapipe included.

use axc_driver::compile_source_with_meta;
use axc_runtime::{
    CoopMatComponentType as Comp, CoopMatScope, CoopMatUseKind as Use, DispatchError, VulkanContext,
};

fn gpu_tests_enabled() -> bool {
    std::env::var("AXC_ENABLE_GPU_TESTS").as_deref() == Ok("1")
}

/// A context on a device with the cooperative-matrix feature and a subgroup size of 32,
/// or `None` with a message.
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

/// What every cooperative-matrix kernel of this file needs and the device does NOT
/// enumerate: f16 16x16 A and B operands, an f32 16x16 accumulator, and the non-saturating
/// f16 x f16 -> f32 multiply. Reads the enumerated properties directly, independently of
/// the runtime's preflight.
fn missing_needs(ctx: &VulkanContext) -> Vec<String> {
    let enumerated = ctx.coopmat_support().shapes.iter().any(|s| {
        s.scope == CoopMatScope::Subgroup
            && !s.saturating_accumulation
            && (s.m, s.n, s.k) == (16, 16, 16)
            && (s.a_type, s.b_type, s.c_type, s.result_type)
                == (Comp::Float16, Comp::Float16, Comp::Float32, Comp::Float32)
    });
    if enumerated {
        Vec::new()
    } else {
        vec!["non-saturating 16x16x16 multiply f16 x f16 + f32 -> f32".to_owned()]
    }
}

/// One buffer argument, in kernel parameter order.
enum Buf<'a> {
    /// Read-only input with these bytes.
    In(&'a [u8]),
    /// Output of this many bytes (zero-initialised).
    Out(usize),
}

/// Compile and dispatch `src` once with a single workgroup; returns the buffers after the
/// dispatch in parameter order. `coopmat`: the kernel uses the f16 x f16 -> f32 multiply,
/// so `None` is returned (a skip) when the device does not enumerate it; in that case the
/// preflight must have refused the kernel with a typed cooperative-matrix error. Every
/// other obstacle panics.
fn run_kernel(
    at: &str,
    ctx: &VulkanContext,
    src: &str,
    kernel_name: &str,
    coopmat: bool,
    bufs: &[Buf<'_>],
) -> Option<Vec<Vec<u8>>> {
    let (bytes, meta) = compile_source_with_meta(src)
        .unwrap_or_else(|e| panic!("{at}: {kernel_name} must compile: {e:?}"));
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    if coopmat {
        // The module must be exactly what `missing_needs` checks the device for.
        let usage = axc_runtime::scan_spirv_coopmat_usage(&words);
        let mut types: Vec<String> =
            usage.types.iter().map(|t| format!("{:?} {}x{} {:?}", t.component, t.rows, t.cols, t.use_)).collect();
        types.sort();
        types.dedup();
        assert_eq!(
            types,
            vec![
                format!("{:?} 16x16 {:?}", Comp::Float16, Use::A),
                format!("{:?} 16x16 {:?}", Comp::Float16, Use::B),
                format!("{:?} 16x16 {:?}", Comp::Float32, Use::Accumulator),
            ],
            "{at}: {kernel_name}: unexpected cooperative-matrix types in the module"
        );
        assert!(!usage.mul_adds.is_empty(), "{at}: {kernel_name}: the kernel must multiply");
    }

    let prepared = ctx.prepare_kernel_checked(
        &words,
        &meta.binding_plan,
        meta.push_constant_total_bytes,
        &meta.entry_point,
        meta.coopmat.as_ref(),
        kernel_name,
        meta.shared_memory_bytes,
    );

    let missing = if coopmat { missing_needs(ctx) } else { Vec::new() };
    if !missing.is_empty() {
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

    // From here on nothing is a skip: the punned module must pass the runtime preflight.
    let handle = prepared.unwrap_or_else(|e| {
        panic!("{at}: {kernel_name}: the device supports this kernel but prepare_kernel_checked refused it: {e:?}")
    });

    let pc: Vec<u8> = vec![0u8; meta.push_constant_total_bytes as usize];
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
    /// A multiple of 1/4 in [-8, 8]: exact in f16, and a sum of 16 products of two of
    /// these is exact in f32.
    fn quarter(&mut self) -> f32 {
        ((self.next() % 65) as f32 - 32.0) * 0.25
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn read_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn read_u32(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn f16_bits(x: f32) -> u32 {
    half::f16::from_f32(x).to_bits() as u32
}

/// Row-major 16x16 f16 values packed two per word, low 16 bits first: 128 words.
fn pack_f16_pairs(v: &[f32]) -> Vec<u32> {
    assert_eq!(v.len(), 256);
    v.chunks_exact(2).map(|p| f16_bits(p[0]) | (f16_bits(p[1]) << 16)).collect()
}

/// The f16 values of 128 packed words, low 16 bits first, widened to f32 (exact).
fn unpack_f16_pairs(words: &[u32]) -> Vec<f32> {
    words
        .iter()
        .flat_map(|w| [(*w & 0xFFFF) as u16, (*w >> 16) as u16])
        .map(|bits| half::f16::from_bits(bits).to_f32())
        .collect()
}

/// `s * I` as a row-major 16x16 matrix.
fn scaled_identity(s: f32) -> Vec<f32> {
    (0..256).map(|i| if i / 16 == i % 16 { s } else { 0.0 }).collect()
}

/// C = A * B for row-major 16x16 matrices, accumulated in f64 and narrowed once. For the
/// fixtures of this file every partial sum is exact in f32, so this is THE result.
fn matmul_ref(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut c = vec![0.0f32; 256];
    for i in 0..16 {
        for j in 0..16 {
            let mut acc: f64 = 0.0;
            for k in 0..16 {
                acc += a[i * 16 + k] as f64 * b[k * 16 + j] as f64;
            }
            let narrowed = acc as f32;
            assert_eq!(narrowed as f64, acc, "the fixture must keep the reference exact in f32");
            c[i * 16 + j] = narrowed;
        }
    }
    c
}

/// Bit-exact float comparison (so -0.0 vs 0.0 cannot hide).
fn assert_f32_bits_eq(at: &str, what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{at}: {what}: length mismatch");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g.to_bits() == w.to_bits(),
            "{at}: {what}: element {i} (row {}, col {}): GPU {g:e} != reference {w:e}",
            i / 16,
            i % 16
        );
    }
}

// ── 1. f16_bits_from_f32 (any device) ─────────────────────────────────────────

const F16_BITS_SRC: &str = r#"
@kernel
@workgroup(64,1,1)
@intent("f16 bit pattern of an f32, and the round trip through f16_bits_to_f32")
fn f16_bits(x_buf: readonly_buffer[f32], bits_buf: buffer[u32], pair_buf: buffer[u32], back_buf: buffer[f32]) -> void {
    let i: u32 = gid(0u32);
    let bits: u32 = f16_bits_from_f32(x_buf[i]);
    bits_buf[i] = bits;
    // Two values per word, low half first: the layout coopmat_load_bits reads.
    let j: u32 = i / 2u32;
    pair_buf[j] = bor(f16_bits_from_f32(x_buf[2u32 * j]), shl(f16_bits_from_f32(x_buf[2u32 * j + 1u32]), 16u32));
    back_buf[i] = f16_bits_to_f32(bits);
    return;
}
"#;

#[test]
#[ignore]
fn f16_bits_from_f32_matches_cpu() {
    let at = "f16_bits_from_f32";
    if !gpu_tests_enabled() {
        eprintln!("{at}: AXC_ENABLE_GPU_TESTS not set; skipping");
        return;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    eprintln!("{at}: device={}", ctx.physical_device_name());

    // Every value is exactly representable as a NORMAL f16 (or is a zero / an infinity),
    // so the result does not depend on the device's rounding direction or on its
    // treatment of denormals: both signs of zero, powers of two across the normal range
    // (2^-14 .. 2^15), the largest finite f16, all 11 significand bits set, the infinities,
    // and multiples of 1/4.
    let mut x: Vec<f32> = vec![
        0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 1024.0, 1039.0, 65504.0, -65504.0,
        f32::INFINITY, f32::NEG_INFINITY, 2047.0, -2047.0, 1.5, -1.5,
    ];
    for e in -14..=15 {
        x.push(2.0f32.powi(e));
    }
    let mut rng = XorShift::new(0x0F16_B175);
    while x.len() < 64 {
        x.push(rng.quarter());
    }
    assert_eq!(x.len(), 64);
    for v in &x {
        let h = half::f16::from_f32(*v);
        assert!(h.to_f32().to_bits() == v.to_bits(), "{at}: fixture value {v:e} must be exact in f16");
        assert!(
            *v == 0.0 || v.is_infinite() || v.abs() >= half::f16::MIN_POSITIVE.to_f32(),
            "{at}: fixture value {v:e} must not be an f16 subnormal"
        );
    }

    let Some(out) = run_kernel(
        at, &ctx, F16_BITS_SRC, "f16_bits", false,
        &[Buf::In(&f32_bytes(&x)), Buf::Out(64 * 4), Buf::Out(32 * 4), Buf::Out(64 * 4)],
    ) else { return };
    let bits = read_u32(&out[1]);
    let pairs = read_u32(&out[2]);
    let back = read_f32(&out[3]);
    for i in 0..64 {
        assert_eq!(
            bits[i], f16_bits(x[i]),
            "{at}: f16_bits_from_f32({:e}) = {:#010x}, want {:#010x} (high 16 bits must be zero)",
            x[i], bits[i], f16_bits(x[i])
        );
        assert!(back[i].to_bits() == x[i].to_bits(), "{at}: round trip of {:e} gave {:e}", x[i], back[i]);
    }
    for j in 0..32 {
        assert_eq!(pairs[j], f16_bits(x[2 * j]) | (f16_bits(x[2 * j + 1]) << 16), "{at}: packed pair {j}");
    }
    eprintln!("{at}: 64 bit patterns, 32 packed pairs and 64 round trips match the CPU");
}

// ── 2. Punned matmul vs CPU vs the f16-staged kernel ──────────────────────────

/// Each of the 32 invocations packs f16 pairs into `shared[u32, 320]`:
/// A at words [0, 128), row pitch 8 words (tight);
/// B at word offset 128, row pitch 12 words (8 used + 4 never-written padding words), so a
/// stride or offset counted in anything but u32 words reads the wrong memory.
const MATMUL_BITS_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("16x16 f16 matmul with A and B staged as packed f16 pairs in u32 shared memory")
fn mm_bits(
    a_buf: readonly_buffer[f32],
    b_buf: readonly_buffer[f32],
    c_buf: buffer[f32],
    a_echo: buffer[u32],
    b_echo: buffer[u32]
) -> void {
    shared tile: shared[u32, 320];
    let t: u32 = local_invocation_id(0u32);
    for it in range(0u32, 4u32) {
        let w: u32 = it * 32u32 + t;
        let a_lo: u32 = f16_bits_from_f32(a_buf[2u32 * w]);
        let a_hi: u32 = f16_bits_from_f32(a_buf[2u32 * w + 1u32]);
        tile[w] = bor(a_lo, shl(a_hi, 16u32));
        let b_lo: u32 = f16_bits_from_f32(b_buf[2u32 * w]);
        let b_hi: u32 = f16_bits_from_f32(b_buf[2u32 * w + 1u32]);
        tile[128u32 + (w / 8u32) * 12u32 + band(w, 7u32)] = bor(b_lo, shl(b_hi, 16u32));
    }
    workgroup_barrier();

    let a: matrix[f16, 16, 16, a] = coopmat_load_bits(tile, 0u32, 8u32);
    let b: matrix[f16, 16, 16, b] = coopmat_load_bits(tile, 128u32, 12u32);
    let zero: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let c: matrix[f32, 16, 16, accumulator] = coopmat_mul_add(a, b, zero);
    coopmat_store(c, c_buf, 0u32, 16u32);
    // Punned stores: the matrices as packed words, tight for A, row pitch 12 for B.
    coopmat_store_bits(a, a_echo, 0u32, 8u32);
    coopmat_store_bits(b, b_echo, 4u32, 12u32);
    return;
}
"#;

/// The same computation staged the existing way, one f16 per `shared[f16, N]` element.
const MATMUL_F16_SRC: &str = r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("16x16 f16 matmul with A and B staged in f16 shared memory (reference for mm_bits)")
fn mm_f16(a_buf: readonly_buffer[f32], b_buf: readonly_buffer[f32], c_buf: buffer[f32]) -> void {
    shared tile: shared[f16, 512];
    let t: u32 = local_invocation_id(0u32);
    for it in range(0u32, 8u32) {
        let e: u32 = it * 32u32 + t;
        tile[e] = f32_to_f16(a_buf[e]);
        tile[256u32 + e] = f32_to_f16(b_buf[e]);
    }
    workgroup_barrier();

    let a: matrix[f16, 16, 16, a] = coopmat_load(tile, 0u32, 16u32);
    let b: matrix[f16, 16, 16, b] = coopmat_load(tile, 256u32, 16u32);
    let zero: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let c: matrix[f32, 16, 16, accumulator] = coopmat_mul_add(a, b, zero);
    coopmat_store(c, c_buf, 0u32, 16u32);
    return;
}
"#;

#[test]
#[ignore]
fn punned_matmul_matches_cpu_and_the_f16_staged_kernel() {
    let at = "coopmat_bits_matmul";
    let Some(ctx) = coopmat_context(at) else { return };

    let mut rng = XorShift::new(0xB175_0001);
    let a: Vec<f32> = (0..256).map(|_| rng.quarter()).collect();
    let b: Vec<f32> = (0..256).map(|_| rng.quarter()).collect();
    let (a_bytes, b_bytes) = (f32_bytes(&a), f32_bytes(&b));

    // b_echo: 4 leading words + 16 rows at pitch 12 (the last row is 8 words) = 192 words.
    const B_ECHO_WORDS: usize = 4 + 15 * 12 + 8;
    let Some(bits_out) = run_kernel(
        at, &ctx, MATMUL_BITS_SRC, "mm_bits", true,
        &[Buf::In(&a_bytes), Buf::In(&b_bytes), Buf::Out(256 * 4), Buf::Out(128 * 4), Buf::Out(B_ECHO_WORDS * 4)],
    ) else { return };
    let Some(f16_out) = run_kernel(
        at, &ctx, MATMUL_F16_SRC, "mm_f16", true,
        &[Buf::In(&a_bytes), Buf::In(&b_bytes), Buf::Out(256 * 4)],
    ) else { return };

    let c_bits = read_f32(&bits_out[2]);
    let c_f16 = read_f32(&f16_out[2]);
    let c_ref = matmul_ref(&a, &b);
    assert!(c_ref.iter().any(|v| *v != 0.0), "{at}: the reference must not be trivially zero");
    assert_f32_bits_eq(at, "punned (shared[u32]) vs CPU", &c_bits, &c_ref);
    assert_f32_bits_eq(at, "f16-staged (shared[f16]) vs CPU", &c_f16, &c_ref);
    assert_f32_bits_eq(at, "punned vs f16-staged", &c_bits, &c_f16);

    // coopmat_store_bits writes the same packing coopmat_load_bits reads.
    assert_eq!(read_u32(&bits_out[3]), pack_f16_pairs(&a), "{at}: coopmat_store_bits of A (tight rows)");
    let b_echo = read_u32(&bits_out[4]);
    let b_packed = pack_f16_pairs(&b);
    for (w, got) in b_echo.iter().enumerate() {
        // Word offset 4, row pitch 12: row r occupies words 4 + 12r .. 4 + 12r + 8. Every
        // other word must still be the zero the buffer was created with.
        let want = match w.checked_sub(4).map(|rel| (rel / 12, rel % 12)) {
            Some((row, col)) if col < 8 => b_packed[row * 8 + col],
            _ => 0,
        };
        assert_eq!(*got, want, "{at}: coopmat_store_bits of B: word {w}");
    }
    eprintln!(
        "{at}: 16x16 f16 matmul from shared[u32, 320] (A: offset 0, stride 8; B: offset 128, stride 12) \
         is bit-identical to the CPU reference and to the shared[f16, 512] kernel"
    );
}

// ── 3 + 4. Raw words as f16 matrices: the Marlin pattern, and subnormals ──────

/// `{A_WORD}` is the expression each lane stores into the A tile for the raw input word
/// `q`. A comes from `shared[u32, 128]`, B straight from a `readonly_buffer[u32]`.
const RAW_WORDS_TEMPLATE: &str = r#"
@kernel
@workgroup(32,1,1)
@cooperative_matrix
@intent("C = A * B with A built from raw u32 words in shared memory and B from a u32 buffer")
fn raw_words(
    q_buf: readonly_buffer[u32],
    b_buf: readonly_buffer[u32],
    c_buf: buffer[f32],
    a_echo: buffer[u32]
) -> void {
    shared a_tile: shared[u32, 128];
    let t: u32 = local_invocation_id(0u32);
    for it in range(0u32, 4u32) {
        let w: u32 = it * 32u32 + t;
        let q: u32 = q_buf[w];
        a_tile[w] = {A_WORD};
    }
    workgroup_barrier();

    let a: matrix[f16, 16, 16, a] = coopmat_load_bits(a_tile, 0u32, 8u32);
    let b: matrix[f16, 16, 16, b] = coopmat_load_bits(b_buf, 0u32, 8u32);
    let zero: matrix[f32, 16, 16, accumulator] = coopmat_zero();
    let c: matrix[f32, 16, 16, accumulator] = coopmat_mul_add(a, b, zero);
    coopmat_store(c, c_buf, 0u32, 16u32);
    coopmat_store_bits(a, a_echo, 0u32, 8u32);
    return;
}
"#;

/// Run `raw_words` with A tile word expression `a_word`; returns (C, the A matrix as words).
fn run_raw_words(
    at: &str,
    ctx: &VulkanContext,
    a_word: &str,
    q: &[u32],
    b_words: &[u32],
) -> Option<(Vec<f32>, Vec<u32>)> {
    assert_eq!((q.len(), b_words.len()), (128, 128));
    let src = RAW_WORDS_TEMPLATE.replace("{A_WORD}", a_word);
    let out = run_kernel(
        at, ctx, &src, "raw_words", true,
        &[Buf::In(&u32_bytes(q)), Buf::In(&u32_bytes(b_words)), Buf::Out(256 * 4), Buf::Out(128 * 4)],
    )?;
    Some((read_f32(&out[2]), read_u32(&out[3])))
}

#[test]
#[ignore]
fn marlin_pattern_loads_as_1024_plus_code() {
    let at = "coopmat_bits_marlin";
    let Some(ctx) = coopmat_context(at) else { return };

    // Two 4-bit codes per word at bits 0..3 and 16..19; every other bit is noise that the
    // 0x000f000f mask must remove.
    let mut rng = XorShift::new(0x3A21_1234);
    let q: Vec<u32> = (0..128).map(|_| rng.next() as u32).collect();
    let codes: Vec<u32> = q.iter().flat_map(|w| [w & 0xF, (w >> 16) & 0xF]).collect();
    for code in 0..16 {
        assert!(codes.contains(&code), "{at}: the fixture must exercise code {code}");
    }
    assert!(q.iter().any(|w| w & !0x000F_000F != 0), "{at}: the fixture must have noise bits");

    // 983055 = 0x000f000f, 1677747200 = 0x64006400: 0x6400 is f16 1024.0 with a zero
    // significand, whose unit in the last place is 1, so OR-ing a 4-bit code in gives 1024 + code.
    let identity = pack_f16_pairs(&scaled_identity(1.0));
    let Some((c, a_words)) =
        run_raw_words(at, &ctx, "bor(band(q, 983055u32), 1677747200u32)", &q, &identity)
    else { return };

    let want_values: Vec<f32> = codes.iter().map(|code| 1024.0 + *code as f32).collect();
    let want_words: Vec<u32> = q.iter().map(|w| (w & 0x000F_000F) | 0x6400_6400).collect();
    assert_eq!(a_words, want_words, "{at}: the loaded A matrix, stored back as words");
    assert_eq!(unpack_f16_pairs(&want_words), want_values, "{at}: 0x6400 | code must decode to 1024 + code");
    // A * I = A: the values the tensor cores multiplied are 1024 + code, low half first.
    assert_f32_bits_eq(at, "A * I", &c, &want_values);
    eprintln!("{at}: (q & 0x000f000f) | 0x64006400 loaded from shared[u32, 128] as f16 1024 + code (all 16 codes)");
}

/// How the elements of a product compare with the IEEE value and with zero.
struct Tally {
    exact: usize,
    zero: usize,
    other: Vec<(usize, f32, f32)>,
}

fn tally(got: &[f32], want: &[f32]) -> Tally {
    let mut t = Tally { exact: 0, zero: 0, other: Vec::new() };
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if *w == 0.0 {
            continue; // off-diagonal structure: says nothing about subnormals
        }
        if g.to_bits() == w.to_bits() {
            t.exact += 1;
        } else if *g == 0.0 {
            t.zero += 1;
        } else {
            t.other.push((i, *g, *w));
        }
    }
    t
}

#[test]
#[ignore]
fn subnormal_f16_operands_report() {
    let at = "coopmat_bits_subnormal";
    let Some(ctx) = coopmat_context(at) else { return };
    let device = ctx.physical_device_name().to_owned();

    // f16 bit patterns 1..=15 are subnormals: value = code * 2^-24. Every element of the
    // subnormal matrix is one (codes cycle 1..15), so every product below involves one.
    let codes: Vec<u32> = (0..256).map(|i| 1 + (i as u32 * 7 + 3) % 15).collect();
    let sub_words: Vec<u32> = codes.chunks_exact(2).map(|p| p[0] | (p[1] << 16)).collect();
    let sub_values: Vec<f32> = unpack_f16_pairs(&sub_words);
    for (code, v) in codes.iter().zip(&sub_values) {
        assert_eq!(*v, *code as f32 * 2.0f32.powi(-24), "{at}: fixture");
    }

    eprintln!("{at}: REPORT (nothing below is asserted) device={device}");
    eprintln!(
        "{at}: each case multiplies a 16x16 f16 matrix of subnormals (bit patterns 1..15 = code * 2^-24) \
         by s * I into an f32 accumulator; IEEE result = code * 2^-24 * s, exact in f32"
    );
    let mut all_exact = true;
    let mut all_zero = true;
    for (label, scale, subnormal_is_a) in [
        ("A subnormal, B = I       ", 1.0f32, true),
        ("A subnormal, B = 1024 * I", 1024.0, true),
        ("A = I,        B subnormal", 1.0, false),
        ("A = 1024 * I, B subnormal", 1024.0, false),
    ] {
        let other_values = scaled_identity(scale);
        let other_words = pack_f16_pairs(&other_values);
        let (a_values, b_values, a_in, b_in) = if subnormal_is_a {
            (&sub_values, &other_values, &sub_words, &other_words)
        } else {
            (&other_values, &sub_values, &other_words, &sub_words)
        };
        let Some((c, a_echo)) = run_raw_words(at, &ctx, "q", a_in, b_in) else { return };
        let t = tally(&c, &matmul_ref(a_values, b_values));
        // Whether load_bits -> store_bits kept the A bit patterns (separates "the load /
        // store flushes" from "the multiply flushes").
        let echo = if a_echo == *a_in { "bit-identical" } else { "CHANGED" };
        eprintln!(
            "{at}:   {label}: {} of 256 products are the IEEE value, {} are zero, {} are something else; \
             A stored back with coopmat_store_bits: {echo}",
            t.exact, t.zero, t.other.len()
        );
        for (i, got, want) in t.other.iter().take(4) {
            eprintln!("{at}:     element {i}: device {got:e} ({:#010x}), IEEE {want:e}", got.to_bits());
        }
        all_exact &= t.exact == 256;
        all_zero &= t.zero == 256;
    }
    let verdict = if all_exact {
        "subnormal f16 operands are multiplied as their TRUE values (code * 2^-24)"
    } else if all_zero {
        "subnormal f16 operands are treated as ZERO"
    } else {
        "MIXED: see the per-case lines above"
    };
    eprintln!("{at}: VERDICT on {device}: {verdict}");
}
