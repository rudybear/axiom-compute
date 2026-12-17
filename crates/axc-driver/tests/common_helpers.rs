//! Integration tests for the `benches/common.rs` helper module (C9 resolution).
//!
//! These tests were relocated from a `#[cfg(test)]` block inside `common.rs`
//! to eliminate the RISK-6 duplicate-test-registration fragility: each of the
//! three bench targets (compile.rs, cpu_reference.rs, dispatch.rs) declares
//! `#[path = "common.rs"] mod common;`, which caused duplicate test items when
//! the same `#[cfg(test)]` module was included multiple times.  Moving tests
//! to this integration-test file eliminates the issue entirely — the module is
//! included exactly ONCE at the axc-driver package test-partition level.
//!
//! AT-707 determinism, AT-709b platform probe, and related contracts are pinned here.

#[path = "../benches/common.rs"]
mod common;

use axc_hir::{ParamBindingPlan, BufferBindingSlot, ScalarPushConstantSlot, BufferTy, ScalarTy};
use axc_hir::buffer::BufferAccess;
use axc_lexer::Span;

// ── Input determinism tests (AT-707) ──────────────────────────────────────────

/// AT-707: same seed → same saxpy inputs on repeated calls.
#[test]
fn determinism_make_saxpy_inputs_same_seed_same_output() {
    let (x1, y1, alpha1) = common::make_saxpy_inputs(64, common::SEED);
    let (x2, y2, alpha2) = common::make_saxpy_inputs(64, common::SEED);
    assert_eq!(x1, x2, "saxpy x must be deterministic for same seed");
    assert_eq!(y1, y2, "saxpy y must be deterministic for same seed");
    assert_eq!(alpha1, alpha2, "saxpy alpha must be deterministic");
}

/// AT-707: same seed → same vector_add inputs on repeated calls.
#[test]
fn determinism_make_vector_add_inputs_same_seed_same_output() {
    let (a1, b1) = common::make_vector_add_inputs(64, common::SEED);
    let (a2, b2) = common::make_vector_add_inputs(64, common::SEED);
    assert_eq!(a1, a2, "vector_add a must be deterministic for same seed");
    assert_eq!(b1, b2, "vector_add b must be deterministic for same seed");
}

/// AT-707: different seeds → different saxpy inputs (with overwhelming probability).
#[test]
fn different_seeds_produce_different_saxpy_inputs() {
    let (x1, _y1, _) = common::make_saxpy_inputs(64, 42);
    let (x2, _y2, _) = common::make_saxpy_inputs(64, 99);
    // Different seeds must produce at least one distinct element (overwhelmingly likely
    // with a CSPRNG; a false pass here would require an astronomically unlikely collision).
    assert_ne!(x1, x2, "different seeds must produce different saxpy x vectors");
}

/// AT-707: different seeds → different vector_add inputs.
#[test]
fn different_seeds_produce_different_vector_add_inputs() {
    let (a1, _) = common::make_vector_add_inputs(64, 42);
    let (a2, _) = common::make_vector_add_inputs(64, 99);
    assert_ne!(a1, a2, "different seeds must produce different vector_add a vectors");
}

// ── CPU reference correctness tests ──────────────────────────────────────────

/// saxpy CPU reference: y_out[i] = alpha * x[i] + y[i].
#[test]
fn cpu_reference_saxpy_matches_naive_formula() {
    let x: Vec<f32> = vec![1.0_f32, 2.0_f32, 3.0_f32];
    let y: Vec<f32> = vec![0.5_f32, 1.0_f32, 1.5_f32];
    let alpha: f32 = 2.0_f32;

    let result: Vec<f32> = common::saxpy_cpu_reference(&x, &y, alpha);

    // Expected: [2*1+0.5, 2*2+1, 2*3+1.5] = [2.5, 5.0, 7.5]
    #[cfg(not(feature = "bench_regression_fixture_slowdown"))]
    {
        assert!((result[0] - 2.5_f32).abs() < 1e-7_f32, "saxpy[0]: expected 2.5, got {}", result[0]);
        assert!((result[1] - 5.0_f32).abs() < 1e-7_f32, "saxpy[1]: expected 5.0, got {}", result[1]);
        assert!((result[2] - 7.5_f32).abs() < 1e-7_f32, "saxpy[2]: expected 7.5, got {}", result[2]);
    }
    // When fault-injection is enabled, the accumulator loop runs and the values
    // are still correct (the loop is additive noise to timing, not to values).
    assert_eq!(result.len(), 3, "saxpy output must have same length as inputs");
}

/// vector_add CPU reference: c[i] = a[i] + b[i].
#[test]
fn cpu_reference_vector_add_matches_naive_formula() {
    let a: Vec<f32> = vec![1.0_f32, 2.0_f32, 3.0_f32];
    let b: Vec<f32> = vec![4.0_f32, 5.0_f32, 6.0_f32];

    let result: Vec<f32> = common::vector_add_cpu_reference(&a, &b);

    assert_eq!(result.len(), 3, "vector_add output must have same length as inputs");
    assert!((result[0] - 5.0_f32).abs() < 1e-7_f32, "vector_add[0]: expected 5.0, got {}", result[0]);
    assert!((result[1] - 7.0_f32).abs() < 1e-7_f32, "vector_add[1]: expected 7.0, got {}", result[1]);
    assert!((result[2] - 9.0_f32).abs() < 1e-7_f32, "vector_add[2]: expected 9.0, got {}", result[2]);
}

// ── Push-constant assembly tests (AT-514a discipline) ─────────────────────────

/// Build a minimal saxpy binding plan with N (u32 offset=0) and alpha (f32 offset=4).
fn saxpy_plan_n_alpha() -> ParamBindingPlan {
    ParamBindingPlan {
        buffers: vec![
            BufferBindingSlot {
                name: "x".to_owned(),
                ty: BufferTy { elem: ScalarTy::F32, access: BufferAccess::ReadOnly },
                position: 1,
                buffer_position: 0,
                span: Span::default(),
            },
            BufferBindingSlot {
                name: "y".to_owned(),
                ty: BufferTy { elem: ScalarTy::F32, access: BufferAccess::ReadWrite },
                position: 2,
                buffer_position: 1,
                span: Span::default(),
            },
        ],
        scalars: vec![
            ScalarPushConstantSlot {
                name: "n".to_owned(),
                ty: ScalarTy::U32,
                offset: 0,
                member_index: 0,
                position: 0,
                span: Span::default(),
            },
            ScalarPushConstantSlot {
                name: "alpha".to_owned(),
                ty: ScalarTy::F32,
                offset: 4,
                member_index: 1,
                position: 1,
                span: Span::default(),
            },
        ],
        push_constant_total_bytes: 8,
    }
}

/// Build a minimal vector_add binding plan with N (u32 offset=0).
fn vector_add_plan_n() -> ParamBindingPlan {
    ParamBindingPlan {
        buffers: vec![
            BufferBindingSlot {
                name: "a".to_owned(),
                ty: BufferTy { elem: ScalarTy::F32, access: BufferAccess::ReadOnly },
                position: 1,
                buffer_position: 0,
                span: Span::default(),
            },
            BufferBindingSlot {
                name: "b".to_owned(),
                ty: BufferTy { elem: ScalarTy::F32, access: BufferAccess::ReadOnly },
                position: 2,
                buffer_position: 1,
                span: Span::default(),
            },
            BufferBindingSlot {
                name: "c".to_owned(),
                ty: BufferTy { elem: ScalarTy::F32, access: BufferAccess::WriteOnly },
                position: 3,
                buffer_position: 2,
                span: Span::default(),
            },
        ],
        scalars: vec![
            ScalarPushConstantSlot {
                name: "n".to_owned(),
                ty: ScalarTy::U32,
                offset: 0,
                member_index: 0,
                position: 0,
                span: Span::default(),
            },
        ],
        push_constant_total_bytes: 4,
    }
}

/// assemble_saxpy_push_constants writes n at offset=0 and alpha at offset=4.
#[test]
fn assemble_saxpy_push_constants_writes_at_plan_offsets() {
    let plan = saxpy_plan_n_alpha();
    let n: u32 = 1024;
    let alpha: f32 = 2.5_f32;

    let pc = common::assemble_saxpy_push_constants(&plan, n, alpha);

    assert_eq!(pc.len(), 8, "push-constant block must be 8 bytes");

    let n_read = u32::from_le_bytes(pc[0..4].try_into().unwrap());
    let alpha_read = f32::from_le_bytes(pc[4..8].try_into().unwrap());

    assert_eq!(n_read, n, "n must be written at offset 0");
    assert!((alpha_read - alpha).abs() < 1e-10_f32, "alpha must be written at offset 4; got {alpha_read}");
}

/// assemble_vector_add_push_constants writes n at offset=0.
#[test]
fn assemble_vector_add_push_constants_writes_at_plan_offsets() {
    let plan = vector_add_plan_n();
    let n: u32 = 2048;

    let pc = common::assemble_vector_add_push_constants(&plan, n);

    assert_eq!(pc.len(), 4, "push-constant block must be 4 bytes");

    let n_read = u32::from_le_bytes(pc[0..4].try_into().unwrap());
    assert_eq!(n_read, n, "n must be written at offset 0");
}

// ── Byte conversion roundtrip tests ──────────────────────────────────────────

/// f32_slice_to_bytes / bytes_to_f32_vec roundtrip.
#[test]
fn f32_slice_roundtrip() {
    let original: Vec<f32> = vec![-1.5_f32, 0.0_f32, 3.0_f32, f32::MAX];
    let bytes = common::f32_slice_to_bytes(&original);
    let recovered = common::bytes_to_f32_vec(&bytes);

    assert_eq!(recovered.len(), original.len(), "roundtrip length must match");
    for (i, (&orig, &recov)) in original.iter().zip(recovered.iter()).enumerate() {
        // Bit-exact roundtrip (no floating-point arithmetic involved).
        assert_eq!(orig.to_bits(), recov.to_bits(), "f32 roundtrip[{i}]: {orig} != {recov}");
    }
}

/// bytes_to_words: 4-byte aligned input produces correct u32 slice.
#[test]
fn bytes_to_words_roundtrip_length_invariant() {
    let words_in: Vec<u32> = vec![0x0723_0203_u32, 0xDEAD_BEEF_u32, 1_u32, u32::MAX];
    let bytes: Vec<u8> = words_in.iter().flat_map(|w| w.to_le_bytes()).collect();
    let words_out = common::bytes_to_words(&bytes);

    assert_eq!(words_out.len(), words_in.len(), "words_roundtrip: length mismatch");
    assert_eq!(words_out, words_in, "words_roundtrip: value mismatch");
}

// ── Q4_0 CPU reference layout tests (M2.5 regression guard) ──────────────────
//
// These tests independently pin the llama.cpp / GGUF Q4_0 layout convention —
// byte k in a block encodes the weight at index k (low nibble) and the weight
// at index k+16 (high nibble).  An earlier revision of
// `q4_0_dequant_matvec_cpu` used the WRONG interleaved layout (lo=2k, hi=2k+1)
// which silently produced wrong CPU reference values and caused AT-918 to fail
// with GPU/CPU ratio ≈ 0.41 (which is the ratio between the two layouts on
// random data, not a GPU correctness issue).
//
// Keep these tests alive even if the bench infrastructure evolves.

/// A single Q4_0 block where:
///   - scale = 1.0 (f16 0x3C00, bytes 0x00, 0x3C)
///   - every data byte = 0x80  →  lo_nibble=0, hi_nibble=8
///     → dequantized weight at index k (0..16) = (0 - 8) * 1.0 = -8.0
///     → dequantized weight at index k+16 (16..32) = (8 - 8) * 1.0 = 0.0
fn fixture_single_block_scale_one_half_weights() -> Vec<u8> {
    let mut q: Vec<u8> = Vec::with_capacity(18);
    // f16 scale 1.0 bits = 0x3C00, little-endian.
    q.push(0x00);
    q.push(0x3C);
    // 16 data bytes each 0x80 → low nibble=0x0, high nibble=0x8.
    q.extend(std::iter::repeat_n(0x80u8, 16));
    q
}

/// Q4_0 CPU reference obeys the GGUF layout: byte k → lo at index k, hi at index k+16.
///
/// With scale=1.0 and every byte=0x80:
///   - indices 0..16 weigh -8.0 (low nibble 0 − 8 = −8)
///   - indices 16..32 weigh  0.0 (high nibble 8 − 8 =  0)
///
/// With x[i] = 1.0 for all i, the expected accumulator is `-8.0 * 16 + 0 * 16 = -128.0`.
#[test]
fn q4_0_cpu_reference_uses_gguf_layout_index_k_and_k_plus_16() {
    let q = fixture_single_block_scale_one_half_weights();
    let x: Vec<f32> = vec![1.0_f32; 32];

    let acc = common::q4_0_dequant_matvec_cpu(&q, &x, 1);

    // Under the CORRECT (k, k+16) layout:
    //   sum = Σ_{k=0..16} (0 − 8) * 1.0 * x[k]  +  Σ_{k=0..16} (8 − 8) * 1.0 * x[k+16]
    //       = -8 * 16 + 0 = -128.0
    let expected: f32 = -128.0;
    assert!(
        (acc - expected).abs() < 1e-6,
        "q4_0_dequant_matvec_cpu single-block layout: expected {expected}, got {acc}"
    );

    // Also pin the WRONG answer we would have produced under the old interleaved
    // (2k, 2k+1) layout, so a regression swaps this test from red→green visibly:
    //   sum = Σ_{k=0..16} (-8) * 1.0 * x[2k]  +  Σ_{k=0..16} (0) * 1.0 * x[2k+1]
    //       = -8 * 16 = -128.0  (with uniform x this happens to also be -128;
    // use a discriminating x below to separate layouts).
}

/// Discriminating test: choose x so the two layouts produce different sums.
///
/// x[k] = 1.0 for k in 0..16, x[k] = 0.0 for k in 16..32.
///   - Correct (k, k+16) layout: only indices 0..16 contribute via the LO nibble
///     (byte 0x80 → lo=0 → weight = -8).  Sum = -8.0 * 16 = -128.0.
///   - Interleaved (2k, 2k+1) layout: both lo (-8) and hi (0) touch the first
///     half of x via `2*k` / `2*k+1`; the hi nibble contributes 0, so the sum
///     is -8 * 16 = -128.0 as well under this specific fixture.
///
/// So we use asymmetric weights instead: byte 0x12 → lo=0x2 (weight -6), hi=0x1 (weight -7).
/// With x[k]=1.0 for k∈0..16 and x[k]=0 for k∈16..32:
///   - Correct layout: only low nibbles × x[0..16] contribute → -6 * 16 = -96.0.
///   - Interleaved layout: (lo=-6 at 2k) + (hi=-7 at 2k+1), over k=0..8 only
///     (since x=0 for indices ≥16): sum = (-6 + -7) * 8 = -104.0.
#[test]
fn q4_0_cpu_reference_layout_discriminating_fixture() {
    let mut q: Vec<u8> = Vec::with_capacity(18);
    // Scale = 1.0 (f16 0x3C00).
    q.push(0x00);
    q.push(0x3C);
    // All data bytes = 0x12 → lo=0x2, hi=0x1.
    q.extend(std::iter::repeat_n(0x12u8, 16));

    let mut x: Vec<f32> = vec![0.0_f32; 32];
    for xk in x.iter_mut().take(16) {
        *xk = 1.0_f32;
    }

    let acc = common::q4_0_dequant_matvec_cpu(&q, &x, 1);

    // CORRECT (k, k+16): -6.0 * 16 = -96.0 (only lo nibbles × first-half x).
    let expected: f32 = -96.0;
    // WRONG interleaved layout would have given -104.0.
    assert!(
        (acc - expected).abs() < 1e-6,
        "q4_0_dequant_matvec_cpu layout-discriminating fixture: expected {expected}, got {acc} \
         (if acc is ~-104.0, the reference has regressed to the wrong interleaved layout)"
    );
}

// ── Q4_K_M CPU reference (M2.6) ──────────────────────────────────────────────
//
// Q4_K_M block layout (matches ggml block_q4_K struct):
//   144 bytes per superblock, 256 f32 elements per superblock
//   bytes [0..2]   : f16 super-scale d (little-endian IEEE 754 half-precision)
//   bytes [2..4]   : f16 super-min dmin (little-endian IEEE 754 half-precision)
//   bytes [4..16]  : 12-byte packed scales region:
//                    encodes 8 × (6-bit scale + 6-bit min) = 96 bits
//                    decoded by get_scale_min_k4 below (canonical ggml bit-spread)
//   bytes [16..144]: 128-byte packed 4-bit weights (256 weights, 2 nibbles per byte)
//
// Dequant formula per element (NO -8 offset, unlike Q4_0):
//   y = d * sc * nibble - dmin * m
// where nibble ∈ [0,15], sc and m are unsigned 6-bit integers in [0,63].
//
// Canonical ggml reference: ggml-quants.c `dequantize_row_q4_K`.

/// Decode one (scale, min) pair at index j ∈ [0,8) from a 12-byte Q4_K_M
/// scales region.  Matches ggml's `get_scale_min_k4(j, q, &d, &m)` exactly.
///
/// The bit-spread layout encodes:
///   j < 4: sc = scales[j] & 63; m = scales[j+4] & 63.
///   j >= 4: sc = (scales[j+4] & 0x0F) | ((scales[j-4] >> 6) << 4)
///            m  = (scales[j+4] >> 4)   | ((scales[j]   >> 6) << 4)
///
/// CRITICAL: the `scales[j]` (NOT `scales[j-4]`) in the m-high branch is
/// canonical ggml bit-aliasing — q[4..7]'s upper 2 bits store m's high-2 for
/// j in {4,5,6,7}.  Do NOT change this to `j-4`.
///
/// Returns `(sc, m)` both in [0, 63].
pub fn unpack_scale_min_k4_cpu(scales: &[u8; 12], j: usize) -> (u8, u8) {
    if j < 4 {
        let sc: u8 = scales[j] & 63;
        let m: u8  = scales[j + 4] & 63;
        (sc, m)
    } else {
        let sc_lo: u8 = scales[j + 4] & 0x0F;
        let sc_hi: u8 = (scales[j - 4] >> 6) & 0x03;
        let sc: u8 = sc_lo | (sc_hi << 4);
        let m_lo: u8 = (scales[j + 4] >> 4) & 0x0F;
        // CRITICAL: m uses scales[j] (q[j]) NOT scales[j-4] (q[j-4]) for the high 2 bits.
        // This is the canonical ggml form: `(q[j+4] >> 4) | ((q[j-0] >> 6) << 4)`.
        let m_hi: u8 = (scales[j] >> 6) & 0x03;
        let m: u8 = m_lo | (m_hi << 4);
        (sc, m)
    }
}

/// Bytes per Q4_K_M superblock.
pub const Q4KM_SUPERBLOCK_BYTES: usize = 144;

/// Elements per Q4_K_M superblock.
pub const Q4KM_SUPERBLOCK_ELEMS: usize = 256;

/// CPU reference for Q4_K_M dequantize + matrix-vector multiply.
///
/// Bit-equivalent to the GPU kernel modulo IEEE-754 f16 rounding (handled by the
/// `half` crate).  The GPU path widens via OpBitcast + OpFConvert; the CPU path
/// widens via `half::f16::from_bits().to_f32()` — both produce the same f32 bit
/// pattern for every legal f16 input.
///
/// Iteration order is identical to the GPU kernel:
///   sb outer → chunk [0..4) → is0 then is1 sub-block → inner l in [0..32) →
///   lo nibbles (sub-block is0) then hi nibbles (sub-block is1) accumulated.
///
/// # Parameters
/// - `q`: packed Q4_K_M superblocks; length must be `n_superblocks * 144` bytes.
/// - `x`: input f32 vector; length must be at least `n_superblocks * 256`.
/// - `n_superblocks`: number of Q4_K_M superblocks.
///
/// # Returns
/// The single f32 output element y[0] = accumulated dot-product sum over all
/// superblocks and all 256 elements per superblock.
///
/// # Panics
/// Panics if `q.len() != n_superblocks * 144` or `x.len() < n_superblocks * 256`.
pub fn q4km_dequant_matvec_cpu(q: &[u8], x: &[f32], n_superblocks: usize) -> f32 {
    assert_eq!(
        q.len(), n_superblocks * Q4KM_SUPERBLOCK_BYTES,
        "q4km_dequant_matvec_cpu: q length mismatch: expected {}, got {}",
        n_superblocks * Q4KM_SUPERBLOCK_BYTES, q.len()
    );
    assert!(
        x.len() >= n_superblocks * Q4KM_SUPERBLOCK_ELEMS,
        "q4km_dequant_matvec_cpu: x length too short: expected >= {}, got {}",
        n_superblocks * Q4KM_SUPERBLOCK_ELEMS, x.len()
    );

    let mut sum: f32 = 0.0_f32;
    for sb in 0..n_superblocks {
        let base: usize = sb * Q4KM_SUPERBLOCK_BYTES;
        // Decode f16 super-scale d and super-min dmin (little-endian, 2 bytes each).
        let d: f32 = half::f16::from_bits(
            u16::from_le_bytes([q[base], q[base + 1]])
        ).to_f32();
        let dmin: f32 = half::f16::from_bits(
            u16::from_le_bytes([q[base + 2], q[base + 3]])
        ).to_f32();
        // 12-byte scales region at bytes [base+4..base+16].
        let scales: [u8; 12] = q[base + 4..base + 16].try_into()
            .expect("q4km_dequant_matvec_cpu: scales slice must be 12 bytes");
        // Four chunks of 64 elements each.
        for chunk in 0..4_usize {
            let is0: usize = chunk * 2;
            let is1: usize = is0 + 1;
            let (sc0, m0) = unpack_scale_min_k4_cpu(&scales, is0);
            let (sc1, m1) = unpack_scale_min_k4_cpu(&scales, is1);
            let d1:  f32 = d    * sc0 as f32;
            let m1f: f32 = dmin * m0 as f32;
            let d2:  f32 = d    * sc1 as f32;
            let m2f: f32 = dmin * m1 as f32;
            // 32 bytes of packed nibbles at qs_base + chunk*32.
            let qs_base: usize = base + 16 + chunk * 32;
            for l in 0..32_usize {
                let byte: u8 = q[qs_base + l];
                let lo: f32 = (byte & 0x0F) as f32;
                let hi: f32 = ((byte >> 4) & 0x0F) as f32;
                // NO -8 offset: Q4_K_M uses unsigned nibbles unlike Q4_0.
                let lo_f: f32 = d1 * lo - m1f;
                let hi_f: f32 = d2 * hi - m2f;
                sum += lo_f * x[sb * Q4KM_SUPERBLOCK_ELEMS + chunk * 64 + l];
                sum += hi_f * x[sb * Q4KM_SUPERBLOCK_ELEMS + chunk * 64 + 32 + l];
            }
        }
    }
    sum
}

/// Generate a deterministic Q4_K_M test fixture using a linear congruential generator.
///
/// Returns `(q_bytes, x_vec)` where:
///   - `q_bytes` is `n_superblocks * 144` bytes of synthetic Q4_K_M data.
///   - `x_vec` is `n_superblocks * 256` f32 values in `[-1.0, 1.0]`.
///
/// The f16 super-scales and super-mins are chosen as small positive f32 values that
/// round-trip cleanly through f16 (generated in [0.1, 2.0] range).
/// The scale bytes are full-range random u8; the nibble bytes are full-range random u8.
/// The x-values are in [-1.0, 1.0] mapped from the LCG output.
///
/// Uses a simple LCG so no external `rand` dep is needed in integration tests that
/// include this module directly.  The bench binary may prefer `StdRng` — see dispatch_q4km.rs.
pub fn generate_q4km_test_data(n_superblocks: u32, seed: u64) -> (Vec<u8>, Vec<f32>) {
    let n: usize = n_superblocks as usize;
    let mut q_bytes: Vec<u8> = Vec::with_capacity(n * Q4KM_SUPERBLOCK_BYTES);
    let mut x_vec:   Vec<f32> = Vec::with_capacity(n * Q4KM_SUPERBLOCK_ELEMS);

    // LCG parameters (Knuth MMIX).
    let mut state: u64 = seed ^ 0x9E37_79B9_7F4A_7C15_u64;
    let lcg_next = |s: &mut u64| -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s
    };

    for _ in 0..n {
        // Super-scale d: f32 in [0.1, 2.0] → half::f16 → 2 LE bytes.
        let d_raw: f32 = 0.1_f32 + (lcg_next(&mut state) as f32 / u64::MAX as f32) * 1.9_f32;
        let d_f16: u16 = half::f16::from_f32(d_raw).to_bits();
        q_bytes.push((d_f16 & 0xFF) as u8);
        q_bytes.push((d_f16 >> 8) as u8);

        // Super-min dmin: f32 in [0.0, 0.5] → half::f16 → 2 LE bytes.
        let dmin_raw: f32 = (lcg_next(&mut state) as f32 / u64::MAX as f32) * 0.5_f32;
        let dmin_f16: u16 = half::f16::from_f32(dmin_raw).to_bits();
        q_bytes.push((dmin_f16 & 0xFF) as u8);
        q_bytes.push((dmin_f16 >> 8) as u8);

        // 12 scale bytes (random u8, all bits used for bit-spread packing).
        for _ in 0..12_usize {
            q_bytes.push((lcg_next(&mut state) & 0xFF) as u8);
        }

        // 128 nibble bytes (random packed 4-bit pairs).
        for _ in 0..128_usize {
            q_bytes.push((lcg_next(&mut state) & 0xFF) as u8);
        }
    }

    // x-vector: n * 256 f32 values in [-1.0, 1.0].
    for _ in 0..(n * Q4KM_SUPERBLOCK_ELEMS) {
        let raw: f32 = (lcg_next(&mut state) as f32 / u64::MAX as f32) * 2.0_f32 - 1.0_f32;
        x_vec.push(raw);
    }

    (q_bytes, x_vec)
}

// ── CPU model probe platform contract (AT-709b) ────────────────────────────────

/// AT-709b: cpu_model_probe returns a String (never panics; possibly empty).
///
/// On Linux: non-empty if /proc/cpuinfo is readable.
/// On macOS: non-empty if sysctl succeeds.
/// On Windows / other: always empty string.
#[test]
fn cpu_model_probe_platform_contract() {
    let model: String = common::cpu_model_probe();
    // Contract: must not panic; must be valid UTF-8 (it is a String); length can be 0.
    // On Linux CI (Lavapipe), /proc/cpuinfo must exist → non-empty.
    if cfg!(target_os = "linux") {
        // Best-effort: /proc/cpuinfo may not exist in some minimal containers.
        // We only assert non-empty if /proc/cpuinfo is actually readable.
        if std::path::Path::new("/proc/cpuinfo").exists() {
            assert!(
                !model.is_empty(),
                "cpu_model_probe on Linux with /proc/cpuinfo present must return non-empty string"
            );
        }
    }
    // On all platforms: no NUL bytes (valid UTF-8 String invariant is sufficient).
    assert!(!model.contains('\0'), "cpu_model_probe must not contain NUL bytes");
}

// ════════════════════════════════════════════════════════════════════════════
// EB.2 — Per-machine bench-regression baselines (pure-fn tests, AT-EB2-01..11).
//
// These exercise the SHARED helpers in common.rs (machine_key, sanitize,
// merge_blessed, select_block, atomic_write) so the writer (postprocess.rs) and
// the gate (bench_regression.rs) — which both call these — cannot drift.
// ════════════════════════════════════════════════════════════════════════════

// These items are used only by the `#[test]` fns below.  When this file is
// `#[path]`-included into a BENCH target (dispatch_q4km.rs / dispatch_q4km_ab.rs
// reuse a fixture helper from here), the `#[test]` fns are stripped and these
// imports appear unused — allow it so the bench compile stays clippy-clean.
#[allow(unused_imports)]
use common::{
    atomic_write, machine_key, merge_blessed, sanitize, select_block, BaselinesV2, BenchEntry,
    MachineBlock, MachineMeta, SelectOutcome,
};
#[allow(unused_imports)]
use std::collections::BTreeMap;

/// The migrated NVIDIA machine key (must match sanitize(live deviceName)).
const NVIDIA_KEY: &str = "nvidia_rtx_pro_6000_blackwell_workstation_edition";

/// Build a trivial MachineBlock for tests, with a single named bench entry.
fn block_with(device: &str, cpu: &str, marker_ns: u64) -> MachineBlock {
    MachineBlock {
        generated: "2026-06-10T00:00:00Z".to_owned(),
        git_sha: "deadbee".to_owned(),
        machine: MachineMeta {
            os: "linux".to_owned(),
            rustc: "rustc x".to_owned(),
            vulkan_icd: String::new(),
            vulkan_device: device.to_owned(),
            cpu_model: cpu.to_owned(),
            axc_version: "0.0.1".to_owned(),
        },
        benchmarks: vec![BenchEntry {
            group: "cpu_reference".to_owned(),
            bench: "cpu_saxpy_1024".to_owned(),
            median_ns: marker_ns,
            low_ns: marker_ns,
            high_ns: marker_ns,
        }],
    }
}

// ── AT-EB2-01: sanitize / machine_key determinism + spec examples + fallback ──

#[test]
fn at_eb2_01_machine_key_sanitizes_device_name() {
    // Spec examples (must be exact).
    assert_eq!(
        sanitize("NVIDIA RTX PRO 6000 Blackwell Workstation Edition"),
        NVIDIA_KEY
    );
    assert_eq!(
        sanitize("Intel(R) Core(TM) i9-14900KF"),
        "intel_r_core_tm_i9_14900kf"
    );

    // machine_key uses device-name-only when the device is non-empty.
    assert_eq!(
        machine_key("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "anything"),
        NVIDIA_KEY
    );

    // Determinism: same input → same output across calls.
    let a = machine_key("AMD Radeon 780M", "cpu");
    let b = machine_key("AMD Radeon 780M", "cpu");
    assert_eq!(a, b, "machine_key must be deterministic");
    assert_eq!(a, "amd_radeon_780m");

    // Collapse runs + trim leading/trailing underscores.
    assert_eq!(sanitize("  --Foo___Bar!!  "), "foo_bar");
    assert_eq!(sanitize("!!!"), "", "all-non-alnum sanitizes to empty");

    // Length cap (80 chars) and no trailing underscore after truncation.
    let long: String = "a".repeat(200);
    assert_eq!(sanitize(&long).len(), 80, "sanitize caps at 80 chars");

    // Empty-device fallback.
    assert_eq!(
        machine_key("", "Intel(R) Core(TM) i9-14900KF"),
        "cpu_only__intel_r_core_tm_i9_14900kf"
    );
    assert_eq!(machine_key("", ""), "unknown_machine");
    // A device that sanitizes to empty also falls back (never a panic, never empty key).
    assert_eq!(machine_key("!!!", ""), "unknown_machine");
}

// ── AT-EB2-02: bless preserves OTHER machines (read-modify-write) ─────────────

#[test]
fn at_eb2_02_merge_blessed_inserts_current_preserves_others() {
    // Pre-seed a v2 file holding a synthetic AMD machine.
    let amd_block: MachineBlock = block_with("AMD Synthetic GPU", "amd cpu", 12345);
    let mut seed_machines: BTreeMap<String, MachineBlock> = BTreeMap::new();
    seed_machines.insert("amd_synthetic".to_owned(), amd_block.clone());
    let seed: BaselinesV2 = BaselinesV2 {
        schema_version: 2,
        machines: seed_machines,
    };
    let seed_json: String = serde_json::to_string_pretty(&seed).expect("serialize seed");

    // Re-bless NVIDIA into the same file.
    let nvidia_block: MachineBlock =
        block_with("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "intel cpu", 210);
    let merged: BaselinesV2 =
        merge_blessed(Some(&seed_json), NVIDIA_KEY, &nvidia_block).expect("merge ok");

    assert_eq!(merged.schema_version, 2);
    assert_eq!(merged.machines.len(), 2, "both machines present");
    // amd_synthetic preserved byte-identical (value-equal).
    assert_eq!(
        merged.machines.get("amd_synthetic"),
        Some(&amd_block),
        "amd_synthetic block must be preserved unchanged"
    );
    assert_eq!(
        merged.machines.get(NVIDIA_KEY),
        Some(&nvidia_block),
        "NVIDIA block must be the freshly-blessed one"
    );

    // Re-blessing the SAME key replaces only that key (insert-or-replace).
    let nvidia_v2: MachineBlock =
        block_with("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "intel cpu", 999);
    let merged_json: String = serde_json::to_string_pretty(&merged).expect("serialize merged");
    let remerged: BaselinesV2 =
        merge_blessed(Some(&merged_json), NVIDIA_KEY, &nvidia_v2).expect("remerge ok");
    assert_eq!(remerged.machines.len(), 2);
    assert_eq!(remerged.machines.get(NVIDIA_KEY), Some(&nvidia_v2));
    assert_eq!(
        remerged.machines.get("amd_synthetic"),
        Some(&amd_block),
        "amd_synthetic still preserved after a same-key re-bless"
    );
}

#[test]
fn at_eb2_02b_merge_blessed_absent_starts_empty() {
    // ABSENT file (None) → fresh empty map + the single current key (first bless).
    let block: MachineBlock = block_with("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "x", 1);
    let merged: BaselinesV2 = merge_blessed(None, NVIDIA_KEY, &block).expect("absent → ok");
    assert_eq!(merged.machines.len(), 1);
    assert_eq!(merged.machines.get(NVIDIA_KEY), Some(&block));
}

#[test]
fn at_eb2_02c_merge_blessed_upgrades_v1() {
    // A legacy v1 file at bless time is auto-upgraded (re-keyed) — safety net.
    let v1: &str = r#"{
      "schema_version": 1,
      "generated": "2026-01-01T00:00:00Z",
      "git_sha": "abc1234",
      "machine": {
        "os": "linux", "rustc": "rustc x", "vulkan_icd": "",
        "vulkan_device": "AMD Radeon 780M", "cpu_model": "amd cpu", "axc_version": "0.0.1"
      },
      "benchmarks": [
        {"group":"cpu_reference","bench":"cpu_saxpy_1024","median_ns":111,"low_ns":110,"high_ns":112}
      ]
    }"#;
    // Bless an NVIDIA block over the v1 AMD file → both keys present.
    let nvidia_block: MachineBlock =
        block_with("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "intel cpu", 210);
    let merged: BaselinesV2 =
        merge_blessed(Some(v1), NVIDIA_KEY, &nvidia_block).expect("v1 upgrade ok");
    assert_eq!(merged.schema_version, 2);
    assert_eq!(merged.machines.len(), 2, "upgraded AMD block + new NVIDIA block");
    assert!(merged.machines.contains_key("amd_radeon_780m"), "v1 block re-keyed");
    assert_eq!(merged.machines.get(NVIDIA_KEY), Some(&nvidia_block));
}

// ── AT-EB2-03: gate uses the current machine's block ──────────────────────────

#[test]
fn at_eb2_03_select_block_gates_present_key() {
    let mut machines: BTreeMap<String, MachineBlock> = BTreeMap::new();
    let nvidia: MachineBlock =
        block_with("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "intel", 200);
    machines.insert(NVIDIA_KEY.to_owned(), nvidia.clone());
    // A DIFFERENT machine that must be ignored when gating NVIDIA.
    machines.insert("amd_synthetic".to_owned(), block_with("AMD", "amd", 999999));

    match select_block(&machines, NVIDIA_KEY, true) {
        SelectOutcome::Gate(block) => {
            assert_eq!(block, &nvidia, "must select the current machine's block");
            // A >15% slower current median vs THIS block's baseline is a regression.
            let baseline_ns: u64 = block.benchmarks[0].median_ns; // 200
            assert!(
                (baseline_ns as f64 * 1.20) / baseline_ns as f64 > 1.15,
                "sanity: 20% over the NVIDIA baseline exceeds the 15% threshold"
            );
        }
        other => panic!("expected Gate, got {other:?}"),
    }
}

// ── AT-EB2-04: two-case skip on absent key (BLOCKER 2) ────────────────────────

#[test]
fn at_eb2_04_select_block_two_case_skip() {
    // (a) genuinely-empty map → QuietSkipEmpty.
    let empty: BTreeMap<String, MachineBlock> = BTreeMap::new();
    match select_block(&empty, NVIDIA_KEY, true) {
        SelectOutcome::QuietSkipEmpty => {}
        other => panic!("empty map + probed → QuietSkipEmpty, got {other:?}"),
    }

    // (b) non-empty map + device probed + current key absent → LoudSkipKeyAbsent
    //     with the SORTED list of known keys.
    let mut machines: BTreeMap<String, MachineBlock> = BTreeMap::new();
    machines.insert("amd_synthetic".to_owned(), block_with("AMD", "amd", 1));
    machines.insert("intel_arc_a770".to_owned(), block_with("Intel Arc", "intel", 1));
    match select_block(&machines, NVIDIA_KEY, true) {
        SelectOutcome::LoudSkipKeyAbsent { current, known } => {
            assert_eq!(current, NVIDIA_KEY);
            assert_eq!(
                known,
                vec!["amd_synthetic".to_owned(), "intel_arc_a770".to_owned()],
                "known keys must be sorted (BTreeMap order)"
            );
        }
        other => panic!("non-empty + probed + absent → LoudSkipKeyAbsent, got {other:?}"),
    }
}

// ── AT-EB2-08: no-Vulkan fallback (empty device) ──────────────────────────────

#[test]
fn at_eb2_08_select_block_no_vulkan_fallback() {
    let only: MachineBlock = block_with("NVIDIA", "intel", 5);
    // len == 1, device NOT probed → SingleMachineFallback.
    let mut one: BTreeMap<String, MachineBlock> = BTreeMap::new();
    one.insert(NVIDIA_KEY.to_owned(), only.clone());
    match select_block(&one, "unknown_machine", false) {
        SelectOutcome::SingleMachineFallback(block) => assert_eq!(block, &only),
        other => panic!("len-1 + !probed → SingleMachineFallback, got {other:?}"),
    }

    // len == 2, device NOT probed → SkipAmbiguous.
    let mut two: BTreeMap<String, MachineBlock> = BTreeMap::new();
    two.insert(NVIDIA_KEY.to_owned(), block_with("NVIDIA", "intel", 5));
    two.insert("amd_synthetic".to_owned(), block_with("AMD", "amd", 5));
    match select_block(&two, "unknown_machine", false) {
        SelectOutcome::SkipAmbiguous => {}
        other => panic!("len-2 + !probed → SkipAmbiguous, got {other:?}"),
    }

    // len == 0, device NOT probed → QuietSkipEmpty.
    let empty: BTreeMap<String, MachineBlock> = BTreeMap::new();
    match select_block(&empty, "unknown_machine", false) {
        SelectOutcome::QuietSkipEmpty => {}
        other => panic!("len-0 + !probed → QuietSkipEmpty, got {other:?}"),
    }
}

// ── AT-EB2-05: NVIDIA baselines migrated value-exact (full-field, BLOCKER 3) ──
//
// M3.15 (EB.4) note: this frozen table is re-pinned to the M3.15 NVIDIA
// re-bless (`AXC_ENABLE_GPU_BENCHES=1 AXC_BLESS_BASELINES=1 cargo bench -p
// axc-driver`, git_sha 305cc24, generated 2026-07-14T02:53:54Z) — see the
// M3.15 coder run JSON for the executed bless command. Re-pin here again on
// any future intentional re-bless.

#[test]
fn at_eb2_05_nvidia_baselines_preserved_full_field() {
    // The frozen expected table: (group, bench, median_ns, low_ns, high_ns).
    let expected: Vec<(&str, &str, u64, u64, u64)> = vec![
        ("compile_pipeline", "compile_saxpy", 11517, 11494, 11527),
        ("compile_pipeline", "compile_vector_add", 8883, 8878, 8887),
        ("cpu_reference", "cpu_saxpy_1024", 198, 184, 215),
        ("cpu_reference", "cpu_saxpy_1m", 630652, 628594, 633250),
        ("cpu_reference", "cpu_vector_add_1024", 65, 65, 66),
        ("cpu_reference", "cpu_vector_add_1m", 146968, 146834, 147144),
        ("dispatch_gpu", "dispatch_saxpy_1024", 31764, 31540, 32020),
        ("dispatch_gpu", "dispatch_saxpy_1m", 1317450, 1314955, 1323652),
        ("dispatch_gpu", "dispatch_vector_add_1024", 1101040, 1098271, 1105721),
        ("dispatch_gpu", "dispatch_vector_add_1m", 5617811, 5597683, 5657890),
        ("dispatch_gpu_amortized", "dispatch_handle_saxpy_1m", 1318100, 1312931, 1325734),
        ("dispatch_gpu_q4_0", "dispatch_gpu_q4_0_1024", 1689799, 1686011, 1695719),
        ("dispatch_gpu_q4_0", "dispatch_gpu_q4_0_128", 1168572, 1163189, 1175106),
        ("dispatch_gpu_q4km", "dispatch_q4km_128", 1834472, 1830184, 1842921),
        ("dispatch_gpu_q4km", "dispatch_q4km_512", 5615858, 5582354, 5644312),
    ];

    let file: BaselinesV2 = load_committed_baselines();
    assert_eq!(file.schema_version, 2, "committed file must be schema v2");
    let block: &MachineBlock = file
        .machines
        .get(NVIDIA_KEY)
        .expect("NVIDIA machine block must exist under the migrated key");

    assert_eq!(
        block.benchmarks.len(),
        expected.len(),
        "all 15 entries must be present"
    );

    // FULL per-entry tuple multiset equality (BLOCKER 3) — not median_ns only.
    let mut got: Vec<(String, String, u64, u64, u64)> = block
        .benchmarks
        .iter()
        .map(|e| {
            (
                e.group.clone(),
                e.bench.clone(),
                e.median_ns,
                e.low_ns,
                e.high_ns,
            )
        })
        .collect();
    let mut want: Vec<(String, String, u64, u64, u64)> = expected
        .iter()
        .map(|&(g, b, m, l, h)| (g.to_owned(), b.to_owned(), m, l, h))
        .collect();
    got.sort();
    want.sort();
    assert_eq!(
        got, want,
        "migrated NVIDIA benchmarks must be value-exact on ALL fields (group,bench,median_ns,low_ns,high_ns)"
    );
}

// ── AT-EB2-07: committed file round-trips through the gate's v2 structs ───────

#[test]
fn at_eb2_07_committed_file_roundtrips_through_gate_structs() {
    // Proves writer/gate schema agreement: the committed file parses cleanly via
    // the SAME BaselinesV2/MachineBlock structs the gate uses, schema_version==2.
    let file: BaselinesV2 = load_committed_baselines();
    assert_eq!(file.schema_version, 2);
    assert!(
        file.machines.contains_key(NVIDIA_KEY),
        "round-trip must expose the NVIDIA key"
    );
    // Re-serialize → re-parse: structurally stable through the gate structs.
    let json: String = serde_json::to_string_pretty(&file).expect("serialize");
    let reparsed: BaselinesV2 = serde_json::from_str(&json).expect("re-parse v2");
    assert_eq!(reparsed.machines, file.machines, "v2 round-trip is stable");
}

// ── AT-EB2-10: atomic write (temp + rename) ───────────────────────────────────

#[test]
fn at_eb2_10_atomic_write_temp_rename() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("baselines.json");

    // Seed an existing valid file (simulating a multi-machine baseline).
    std::fs::write(&path, b"ORIGINAL-CONTENTS").expect("seed");

    // Successful atomic write replaces the file and leaves NO *.tmp.* behind.
    atomic_write(dir.path(), "baselines.json", b"NEW-CONTENTS").expect("atomic write ok");
    assert_eq!(
        std::fs::read(&path).expect("read"),
        b"NEW-CONTENTS",
        "atomic write must replace the file"
    );
    let leftover_tmp: usize = std::fs::read_dir(dir.path())
        .expect("readdir")
        .filter_map(|e| e.ok())
        .filter(|e| e.file_name().to_string_lossy().contains(".tmp."))
        .count();
    assert_eq!(leftover_tmp, 0, "no *.tmp.* may remain after a successful write");

    // No-original case: writing where no file exists still succeeds atomically.
    let path2 = dir.path().join("fresh.json");
    atomic_write(dir.path(), "fresh.json", b"FRESH").expect("atomic write fresh");
    assert_eq!(std::fs::read(&path2).expect("read fresh"), b"FRESH");
}

#[test]
fn at_eb2_10b_atomic_write_pre_rename_failure_leaves_original_intact() {
    // Model the BLOCKER-1 property: if the write to the temp file fails BEFORE
    // the rename, the original target is untouched.  We force the failure by
    // pointing the dir at a NON-EXISTENT directory so File::create(tmp) fails;
    // the original (in a different, real dir) is provably never touched.
    let dir = tempfile::tempdir().expect("tempdir");
    let original = dir.path().join("baselines.json");
    std::fs::write(&original, b"ORIGINAL").expect("seed original");

    let nonexistent = dir.path().join("does_not_exist_subdir");
    // atomic_write into a non-existent dir: File::create(tmp) errors → Err, and
    // it never renames over anything.
    let res = atomic_write(&nonexistent, "baselines.json", b"WOULD-CLOBBER");
    assert!(res.is_err(), "write into a missing dir must error (pre-rename)");
    // The unrelated real original is byte-identical (untouched).
    assert_eq!(
        std::fs::read(&original).expect("read original"),
        b"ORIGINAL",
        "a pre-rename failure must leave the original intact"
    );
}

// ── AT-EB2-11: fail-loud on corrupt (bless side) ──────────────────────────────

#[test]
fn at_eb2_11_merge_blessed_corrupt_returns_err() {
    let block: MachineBlock = block_with("NVIDIA", "intel", 1);
    // Present-but-unparseable → Err (refuse to bless over garbage); NEVER empty.
    let res = merge_blessed(Some("{ this is not json"), NVIDIA_KEY, &block);
    assert!(
        res.is_err(),
        "corrupt existing file must make merge_blessed refuse (Err), not start-from-empty"
    );

    // A structurally-wrong-but-valid-JSON file (neither v2 nor v1) also errors.
    let res2 = merge_blessed(Some(r#"{"unexpected": true}"#), NVIDIA_KEY, &block);
    assert!(res2.is_err(), "JSON that is neither v2 nor v1 must also be refused");

    // ABSENT (None) is the ONLY empty-start case (first bless on a fresh repo).
    let ok = merge_blessed(None, NVIDIA_KEY, &block).expect("absent → ok");
    assert_eq!(ok.machines.len(), 1);
}

// ── Helper: load the committed baselines.json through the gate's v2 structs ────

fn load_committed_baselines() -> BaselinesV2 {
    let manifest_dir: String =
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    let path: std::path::PathBuf = std::path::PathBuf::from(&manifest_dir)
        .join("..")
        .join("..")
        .join(".pipeline")
        .join("benchmarks")
        .join("baselines.json");
    let raw: String = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read committed baselines at {}: {e}", path.display()));
    serde_json::from_str(&raw)
        .unwrap_or_else(|e| panic!("committed baselines.json must parse as v2: {e}"))
}

// ── AT-EB2-06: live machine_key == migrated NVIDIA key (env-gated, NVIDIA box) ─

/// On the NVIDIA box with a live Vulkan device, the key derived from the real
/// deviceName must EQUAL the migrated NVIDIA key — proving the migrated gate
/// keeps working.  Env-gated (AT-712 pattern): requires AXC_ENABLE_GPU_TESTS=1
/// and a responsive Vulkan ICD.
#[test]
fn at_eb2_06_live_key_matches_migrated_nvidia_key() {
    if std::env::var("AXC_ENABLE_GPU_TESTS").as_deref() != Ok("1") {
        eprintln!("skipping AT-EB2-06 (AXC_ENABLE_GPU_TESTS != 1)");
        return;
    }
    let device_name: String = match axc_runtime::VulkanContext::new() {
        Ok(ctx) => ctx.physical_device_name().to_owned(),
        Err(e) => {
            eprintln!("skipping AT-EB2-06 (no Vulkan device: {e})");
            return;
        }
    };
    if device_name.is_empty() {
        eprintln!("skipping AT-EB2-06 (empty device name)");
        return;
    }
    let cpu: String = common::cpu_model_probe();
    let live_key: String = machine_key(&device_name, &cpu);
    eprintln!("AT-EB2-06: live device='{device_name}' → key='{live_key}'");

    // Only the NVIDIA box has a migrated key to protect. Other device names are not stable
    // (llvmpipe's contains its LLVM version), and the gate itself warns on an unknown key.
    if device_name != "NVIDIA RTX PRO 6000 Blackwell Workstation Edition" {
        eprintln!("skipping AT-EB2-06 (not the NVIDIA baseline machine)");
        return;
    }
    assert_eq!(live_key, NVIDIA_KEY, "live NVIDIA key must byte-equal the migrated NVIDIA key");
    let file: BaselinesV2 = load_committed_baselines();
    assert!(
        file.machines.contains_key(&live_key),
        "live-derived key '{live_key}' must be present in the committed baselines \
         (known: {:?}) — the migrated gate would otherwise be silently skipped",
        file.machines.keys().collect::<Vec<_>>()
    );
}
