//! CU1b CUDA-versus-Vulkan differential tests (AT-3063 .. AT-3066, AT-3070, AT-3071).
//!
//! Gating (design section 10, CRITICAL-7):
//! - neither `AXC_ENABLE_CUDA_TESTS` nor `AXC_ENABLE_GPU_TESTS` set: every test returns early;
//! - exactly one of them set: the test FAILS (a half-enabled run must not look green);
//! - the Vulkan leg must be the NVIDIA ICD with 32-lane subgroups, else the test fails. Lavapipe
//!   is never a differential leg.
//!
//! Every kernel runs on the real CUDA device and the real Vulkan device with the same inputs and
//! is compared against a CPU reference and against the other backend, with the tolerances of
//! design section 9. Nothing is mocked.
#![cfg(feature = "cuda")]
#![allow(clippy::needless_range_loop)] // index-parallel reference arrays read clearer with indices

use axc_driver::cuda_runtime::{
    bench, set_process_alloc_cap, BufferRange, CudaBenchConfig, CudaCompileOptions, CudaContext, CudaContextOptions,
    IdlePolicy,
};
use axc_driver::{compile_source_cuda, compile_source_with_meta_kernel, CudaCodegenOptions};
use axc_runtime::VulkanContext;
use std::sync::{Mutex, MutexGuard};

const CASE_CAP: u64 = 1 << 30;

static LOCK: Mutex<()> = Mutex::new(());

/// One Vulkan context for the whole process. The NVIDIA Vulkan loader/driver fails with "Unable to
/// find a Vulkan driver" after about 26 instance creations in one process (it also does at the CU1b
/// baseline; a 200-iteration create/drop loop of `VulkanContext::new` shows it), and this file now has
/// more tests than that.
static SHARED_VK: std::sync::OnceLock<VulkanContext> = std::sync::OnceLock::new();

struct Legs {
    cuda: CudaContext,
    vk: &'static VulkanContext,
    _guard: MutexGuard<'static, ()>,
}

/// True for `1`, false when unset. Any other value fails: a typo like `true` must not look like a green skip.
fn env_is_1(name: &str) -> bool {
    match std::env::var(name) {
        Err(_) => false,
        Ok(v) if v == "1" => true,
        Ok(v) => panic!("{name} is set to `{v}`; set to 1 or unset"),
    }
}

/// `None` when neither gate is set. Panics when exactly one is, or when a leg is unusable.
fn legs(test: &str) -> Option<Legs> {
    let (c, g) = (env_is_1("AXC_ENABLE_CUDA_TESTS"), axc_runtime::gpu_tests_enabled());
    if !c && !g {
        eprintln!("{test}: neither AXC_ENABLE_CUDA_TESTS nor AXC_ENABLE_GPU_TESTS set; skipping");
        return None;
    }
    assert!(
        c && g,
        "{test}: a differential test needs BOTH AXC_ENABLE_CUDA_TESTS=1 and AXC_ENABLE_GPU_TESTS=1 \
         (got CUDA={c}, GPU={g}); a half-enabled run must not look green"
    );
    let guard = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    set_process_alloc_cap(CASE_CAP);
    let cuda = CudaContext::new(CudaContextOptions::default())
        .unwrap_or_else(|e| panic!("{test}: AXC_ENABLE_CUDA_TESTS=1 but CUDA cannot be initialised: {e}"));
    let vk: &'static VulkanContext = if let Some(v) = SHARED_VK.get() {
        v
    } else {
        let v = VulkanContext::new().unwrap_or_else(|e| panic!("{test}: AXC_ENABLE_GPU_TESTS=1 but Vulkan cannot be initialised: {e:?}"));
        SHARED_VK.get_or_init(|| v)
    };
    // Lavapipe reports vendor 0x10005 and 8-lane subgroups, and fails both checks.
    assert!(
        vk.vendor_id() == 0x10DE && vk.subgroup_size() == 32,
        "{test}: the Vulkan leg must be an NVIDIA device (vendorID 0x10DE) with 32-lane subgroups (set \
         VK_DRIVER_FILES to nvidia_icd.json); got `{}` with vendorID {:#x} and subgroup size {}",
        vk.physical_device_name(),
        vk.vendor_id(),
        vk.subgroup_size()
    );
    Some(Legs { cuda, vk, _guard: guard })
}

// ── data helpers ────────────────────────────────────────────────────────────

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn u32(&mut self) -> u32 {
        (self.next() >> 32) as u32
    }
    fn i32(&mut self) -> i32 {
        self.u32() as i32
    }
    /// Uniform in [lo, hi).
    fn f32(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * ((self.next() >> 40) as f32 / (1u64 << 24) as f32)
    }
    fn f64(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * ((self.next() >> 11) as f64 / (1u64 << 53) as f64)
    }
}

fn b32<T: Copy>(v: &[T], f: impl Fn(T) -> [u8; 4]) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}
fn bytes_u32(v: &[u32]) -> Vec<u8> {
    b32(v, u32::to_le_bytes)
}
fn bytes_i32(v: &[i32]) -> Vec<u8> {
    b32(v, i32::to_le_bytes)
}
fn bytes_f32(v: &[f32]) -> Vec<u8> {
    b32(v, f32::to_le_bytes)
}
fn bytes_u64(v: &[u64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn bytes_i64(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn bytes_f64(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn u32s(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}
fn i32s(b: &[u8]) -> Vec<i32> {
    u32s(b).into_iter().map(|x| x as i32).collect()
}
fn f32s(b: &[u8]) -> Vec<f32> {
    u32s(b).into_iter().map(f32::from_bits).collect()
}
fn u64s(b: &[u8]) -> Vec<u64> {
    b.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}
fn i64s(b: &[u8]) -> Vec<i64> {
    u64s(b).into_iter().map(|x| x as i64).collect()
}
fn f64s(b: &[u8]) -> Vec<f64> {
    u64s(b).into_iter().map(f64::from_bits).collect()
}

/// Distance in representable f32 values (NaN-free inputs).
fn ulp_diff(a: f32, b: f32) -> u32 {
    let key = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        i64::from(if bits < 0 { i32::MIN.wrapping_sub(bits) } else { bits })
    };
    (key(a) - key(b)).unsigned_abs() as u32
}

// ── running a kernel on both backends ───────────────────────────────────────

struct Case<'a> {
    src: &'a str,
    kernel: &'a str,
    grid: [u32; 3],
    /// One entry per buffer binding, in binding order (empty = an output-only buffer).
    inputs: Vec<Vec<u8>>,
    /// Bytes to read back from each buffer binding.
    outputs: Vec<usize>,
    /// Scalar parameters by name, little-endian bytes.
    scalars: Vec<(&'static str, Vec<u8>)>,
}

struct Both {
    cuda: Vec<Vec<u8>>,
    vk: Vec<Vec<u8>>,
}

fn fixture(name: &str) -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cuda").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {p:?}: {e}"))
}

fn example(name: &str) -> String {
    let p = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples").join(name);
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("cannot read {p:?}: {e}"))
}

fn run_both(l: &Legs, c: &Case<'_>) -> Both {
    // CUDA leg.
    let art = compile_source_cuda(c.src, Some(c.kernel), &CudaCodegenOptions::default())
        .unwrap_or_else(|e| panic!("{}: must compile for CUDA: {e}", c.kernel));
    let mut push = vec![0u8; art.meta.binding_plan.push_constant_total_bytes as usize];
    for (name, bytes) in &c.scalars {
        let s = art
            .meta
            .binding_plan
            .scalars
            .iter()
            .find(|s| s.name == *name)
            .unwrap_or_else(|| panic!("{}: no scalar `{name}`", c.kernel));
        push[s.offset as usize..s.offset as usize + bytes.len()].copy_from_slice(bytes);
    }
    let kernel = l
        .cuda
        .load_kernel(&art, &CudaCompileOptions::default())
        .unwrap_or_else(|e| panic!("{}: CUDA load failed: {e}", c.kernel));
    let inputs: Vec<&[u8]> = c.inputs.iter().map(|v| v.as_slice()).collect();
    let outs: Vec<u64> = c.outputs.iter().map(|&n| n as u64).collect();
    let cuda_all = l
        .cuda
        .dispatch_once(&kernel, c.grid, &inputs, &outs, &push)
        .unwrap_or_else(|e| panic!("{}: CUDA dispatch failed: {e}", c.kernel));

    // Vulkan leg.
    let (spv, meta) = compile_source_with_meta_kernel(c.src, Some(c.kernel), false)
        .unwrap_or_else(|e| panic!("{}: must compile for SPIR-V: {e}", c.kernel));
    let words: Vec<u32> = spv.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    let handle = l
        .vk
        .prepare_kernel(&words, &meta.binding_plan, meta.push_constant_total_bytes, &meta.entry_point)
        .unwrap_or_else(|e| panic!("{}: Vulkan pipeline failed: {e:?}", c.kernel));
    let vk_all = l
        .vk
        .dispatch_handle(&handle, (c.grid[0], c.grid[1], c.grid[2]), &inputs, &c.outputs, &push)
        .unwrap_or_else(|e| panic!("{}: Vulkan dispatch failed: {e:?}", c.kernel));
    Both { cuda: cuda_all, vk: vk_all }
}

macro_rules! legs_or_return {
    ($name:expr) => {
        match legs($name) {
            Some(l) => l,
            None => return,
        }
    };
}

fn assert_all_equal<T: PartialEq + std::fmt::Debug>(what: &str, got: &[T], want: &[T]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g, w, "{what}: element {i}");
    }
}

/// Both backends equal the reference, bit for bit.
fn check_exact_u32(what: &str, b: &Both, buf: usize, want: &[u32]) {
    assert_all_equal(&format!("{what} (CUDA vs reference)"), &u32s(&b.cuda[buf])[..want.len()], want);
    assert_all_equal(&format!("{what} (Vulkan vs reference)"), &u32s(&b.vk[buf])[..want.len()], want);
}

// ── CUDA integer semantics (design section 5.1): `x / 0` = 0, `MIN / -1` = MIN, `x % 0` = 0, `MIN % -1` = 0 ──

fn cuda_sdiv32(x: i32, y: i32) -> i32 {
    if y == 0 { 0 } else { x.wrapping_div(y) }
}
fn cuda_srem32(x: i32, y: i32) -> i32 {
    if y == 0 { 0 } else { x.wrapping_rem(y) }
}
fn cuda_sdiv64(x: i64, y: i64) -> i64 {
    if y == 0 { 0 } else { x.wrapping_div(y) }
}
fn cuda_srem64(x: i64, y: i64) -> i64 {
    if y == 0 { 0 } else { x.wrapping_rem(y) }
}

// ── AT-3063 ─────────────────────────────────────────────────────────────────

#[test]
#[ignore]
fn at_3063_vector_add() {
    let l = legs_or_return!("AT-3063 vector_add");
    let n = 4096usize;
    let mut r = Rng::new(1);
    let a: Vec<f32> = (0..n).map(|_| r.f32(-100.0, 100.0)).collect();
    let b: Vec<f32> = (0..n).map(|_| r.f32(-100.0, 100.0)).collect();
    let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
    let out = run_both(
        &l,
        &Case {
            src: &example("vector_add.axc"),
            kernel: "vector_add",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_f32(&a), bytes_f32(&b), vec![]],
            outputs: vec![0, 0, n * 4],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    );
    let wb: Vec<u32> = want.iter().map(|x| x.to_bits()).collect();
    check_exact_u32("vector_add", &out, 2, &wb);
}

#[test]
#[ignore]
fn at_3063_saxpy() {
    let l = legs_or_return!("AT-3063 saxpy");
    let n = 4096usize;
    let mut r = Rng::new(2);
    let x: Vec<f32> = (0..n).map(|_| r.f32(-10.0, 10.0)).collect();
    let y: Vec<f32> = (0..n).map(|_| r.f32(-10.0, 10.0)).collect();
    let alpha = 1.7f32;
    let out = run_both(
        &l,
        &Case {
            src: &example("saxpy.axc"),
            kernel: "saxpy",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_f32(&x), bytes_f32(&y)],
            outputs: vec![0, n * 4],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec()), ("alpha", alpha.to_le_bytes().to_vec())],
        },
    );
    let (c, v) = (f32s(&out.cuda[1]), f32s(&out.vk[1]));
    for i in 0..n {
        // `alpha * x + y` may or may not be fused; each backend is within one rounding of the
        // exact value, so the bound is 2 ulp of the larger operand magnitude.
        let exact = f64::from(alpha) * f64::from(x[i]) + f64::from(y[i]);
        let tol = 2.0 * 2f64.powi(-24) * (f64::from(alpha * x[i]).abs() + f64::from(y[i]).abs());
        assert!((f64::from(c[i]) - exact).abs() <= tol, "CUDA element {i}: {} vs {exact}", c[i]);
        assert!((f64::from(v[i]) - exact).abs() <= tol, "Vulkan element {i}: {} vs {exact}", v[i]);
        assert!((f64::from(c[i]) - f64::from(v[i])).abs() <= 2.0 * tol, "cross-backend element {i}");
    }
}

#[test]
#[ignore]
fn at_3063_int_ops() {
    let l = legs_or_return!("AT-3063 int_ops");
    let n = 1024usize;
    let mut r = Rng::new(3);
    let a: Vec<i32> = (0..n).map(|_| r.i32()).collect();
    let mut a = a;
    let mut b: Vec<i32> = (0..n).map(|_| loop { let v = r.i32() >> (r.u32() % 28); if v != 0 && v != -1 { break v; } }).collect();
    // The last 16 rows are the special cases: `x % 0`, `MIN % -1`, and negative-operand remainders.
    const SPECIAL32: [(i32, i32); 16] = [
        (i32::MIN, -1), (i32::MIN, 0), (5, 0), (-5, 0), (0, 0), (7, -1), (-7, -1), (i32::MIN, 1),
        (i32::MIN, 2), (-7, 3), (7, -3), (-7, -3), (i32::MIN, -3), (i32::MAX, -1), (-1, -1), (1, -1),
    ];
    for (k, &(x, y)) in SPECIAL32.iter().enumerate() {
        a[n - 16 + k] = x;
        b[n - 16 + k] = y;
    }
    let ua: Vec<u32> = (0..n).map(|_| r.u32()).collect();
    let ub: Vec<u32> = (0..n).map(|_| loop { let v = r.u32() >> (r.u32() % 28); if v != 0 { break v; } }).collect();
    let mut wi = Vec::new();
    let mut wu = Vec::new();
    for i in 0..n {
        let (x, y, u, v) = (a[i], b[i], ua[i], ub[i]);
        wi.extend([
            x.wrapping_add(y), x.wrapping_sub(y), x.wrapping_mul(y), cuda_sdiv32(x, y), cuda_srem32(x, y), x & y, x | y, x ^ y,
            x >> (y & 31), x.wrapping_neg(),
        ]);
        wu.extend([
            u.wrapping_add(v), u.wrapping_sub(v), u.wrapping_mul(v), u / v, u % v, u << (v & 31), u >> (v & 31), !u, u ^ v,
            (u & v) | 1,
        ]);
    }
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_int_ops.axc"),
            kernel: "int_ops",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_i32(&a), bytes_i32(&b), bytes_u32(&ua), bytes_u32(&ub), vec![], vec![]],
            outputs: vec![0, 0, 0, 0, n * 40, n * 40],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    );
    // CUDA is compared on every slot. Vulkan too, except slot 3 (`/`) on the special rows, where
    // `x / 0` and `MIN / -1` are undefined in SPIR-V and defined (0 and MIN) on CUDA. Slot 4 (`%`) is
    // compared on every row, including negative operands, `x % 0` and `MIN % -1` (B1: no OpSRem).
    let wiu: Vec<u32> = wi.iter().map(|&x| x as u32).collect();
    assert_all_equal("int_ops i32 (CUDA vs reference)", &u32s(&out.cuda[4])[..wiu.len()], &wiu);
    let vk = u32s(&out.vk[4]);
    let (mut compared, mut cuda_only_div) = (0usize, 0usize);
    for g in 0..n {
        for slot in 0..10 {
            if slot == 3 && (b[g] == 0 || (a[g] == i32::MIN && b[g] == -1)) { cuda_only_div += 1; continue; }
            assert_eq!(vk[g * 10 + slot], wiu[g * 10 + slot], "int_ops i32 Vulkan, element {g} slot {slot}");
            compared += 1;
        }
    }
    // F3: the only skipped class is signed `/` with y == 0 or (x == MIN and y == -1), both undefined in
    // SPIR-V. Other `/ -1` rows (7 / -1, MAX / -1, -1 / -1) ARE compared on Vulkan.
    let special_rows = a.iter().zip(&b).filter(|&(&x, &y)| y == 0 || (x == i32::MIN && y == -1)).count();
    assert_eq!(cuda_only_div, special_rows, "int_ops: only the undefined signed `/` rows are CUDA-only");
    assert_eq!(compared, n * 10 - special_rows, "int_ops: every other slot is compared on Vulkan");
    assert!(special_rows == 5, "int_ops: the 5 undefined-division rows are present ({special_rows})");
    assert!(compared >= 10_235, "int_ops: at least 10235 Vulkan slots compared, got {compared}");
    assert!(b.iter().zip(&a).any(|(&y, &x)| y == -1 && x != i32::MIN), "int_ops: `/ -1` rows are compared");
    assert!(a.iter().zip(&b).filter(|&(&x, &y)| (x < 0 || y < 0) && y != 0 && y != -1).count() >= 400, "int_ops: negative-operand `%` rows");
    check_exact_u32("int_ops u32", &out, 5, &wu);
}

#[test]
#[ignore]
fn at_3063_int_ops64() {
    let l = legs_or_return!("AT-3063 int_ops64");
    let n = 512usize;
    let mut r = Rng::new(4);
    let a: Vec<i64> = (0..n).map(|_| r.next() as i64).collect();
    let mut a = a;
    let mut b: Vec<i64> = (0..n).map(|_| loop { let v = (r.next() as i64) >> (r.u32() % 60); if v != 0 && v != -1 { break v; } }).collect();
    const SPECIAL64: [(i64, i64); 16] = [
        (i64::MIN, -1), (i64::MIN, 0), (5, 0), (-5, 0), (0, 0), (7, -1), (-7, -1), (i64::MIN, 1),
        (i64::MIN, 2), (-7, 3), (7, -3), (-7, -3), (i64::MIN, -3), (i64::MAX, -1), (-1, -1), (1, -1),
    ];
    for (k, &(x, y)) in SPECIAL64.iter().enumerate() {
        a[n - 16 + k] = x;
        b[n - 16 + k] = y;
    }
    let ua: Vec<u64> = (0..n).map(|_| r.next()).collect();
    let ub: Vec<u64> = (0..n).map(|_| loop { let v = r.next() >> (r.u32() % 60); if v != 0 { break v; } }).collect();
    let mut wi = Vec::new();
    let mut wu = Vec::new();
    for i in 0..n {
        let (x, y, u, v) = (a[i], b[i], ua[i], ub[i]);
        wi.extend([x.wrapping_add(y), x.wrapping_sub(y), x.wrapping_mul(y), cuda_sdiv64(x, y), cuda_srem64(x, y), x >> (y & 63)]);
        wu.extend([u.wrapping_add(v), u.wrapping_sub(v), u.wrapping_mul(v), u / v, u % v, u >> (v & 63)]);
    }
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_int_ops.axc"),
            kernel: "int_ops64",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_i64(&a), bytes_i64(&b), bytes_u64(&ua), bytes_u64(&ub), vec![], vec![]],
            outputs: vec![0, 0, 0, 0, n * 48, n * 48],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    );
    assert_all_equal("int_ops64 i64 CUDA", &i64s(&out.cuda[4]), &wi);
    let vk64 = i64s(&out.vk[4]);
    let (mut compared, mut cuda_only_div) = (0usize, 0usize);
    for g in 0..n {
        for slot in 0..6 {
            if slot == 3 && (b[g] == 0 || (a[g] == i64::MIN && b[g] == -1)) { cuda_only_div += 1; continue; }
            assert_eq!(vk64[g * 6 + slot], wi[g * 6 + slot], "int_ops64 i64 Vulkan, element {g} slot {slot}");
            compared += 1;
        }
    }
    // F3: the only skipped class is signed `/` with y == 0 or (x == MIN and y == -1), undefined in SPIR-V.
    let special_rows = a.iter().zip(&b).filter(|&(&x, &y)| y == 0 || (x == i64::MIN && y == -1)).count();
    assert_eq!(cuda_only_div, special_rows);
    assert_eq!(compared, n * 6 - special_rows);
    assert!(special_rows == 5, "int_ops64: special rows {special_rows}");
    assert!(compared >= 3_067, "int_ops64: at least 3067 Vulkan slots compared, got {compared}");
    assert!(b.iter().zip(&a).any(|(&y, &x)| y == -1 && x != i64::MIN), "int_ops64: `/ -1` rows are compared");
    assert_all_equal("int_ops64 u64 CUDA", &u64s(&out.cuda[5]), &wu);
    assert_all_equal("int_ops64 u64 Vulkan", &u64s(&out.vk[5]), &wu);
}

#[test]
#[ignore]
fn at_3063_casts() {
    let l = legs_or_return!("AT-3063 casts");
    let n = 1024usize;
    let mut r = Rng::new(5);
    let f: Vec<f32> = (0..n).map(|_| r.f32(-1.0e6, 1.0e6)).collect();
    let i: Vec<i32> = (0..n).map(|_| r.i32()).collect();
    let u: Vec<u32> = (0..n).map(|_| r.u32()).collect();
    let b8: Vec<i8> = (0..n).map(|_| r.u32() as i8).collect();
    let ub8: Vec<u8> = (0..n).map(|_| r.u32() as u8).collect();
    let h: Vec<half::f16> = (0..n).map(|_| half::f16::from_f32(r.f32(-100.0, 100.0))).collect();
    let (mut woi, mut wou, mut wof) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..n {
        woi.extend([f[k] as i32 as u32, u[k], i32::from(b8[k]) as u32, i32::from(i[k] as i8) as u32]);
        wou.extend([f[k].abs() as u32, i[k] as u32, u32::from(ub8[k]), u32::from(u[k] as u8)]);
        wof.extend([(i[k] as f32).to_bits(), h[k].to_f32().to_bits()]);
    }
    let w8: Vec<u8> = i.iter().map(|&x| x as i8 as u8).collect();
    let wu8: Vec<u8> = u.iter().map(|&x| x as u8).collect();
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_casts.axc"),
            kernel: "casts",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![
                bytes_f32(&f), bytes_i32(&i), bytes_u32(&u), b8.iter().map(|&x| x as u8).collect(), ub8.clone(),
                h.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect(), vec![], vec![], vec![], vec![], vec![],
            ],
            outputs: vec![0, 0, 0, 0, 0, 0, n * 16, n * 16, n * 8, n, n],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    );
    check_exact_u32("casts oi", &out, 6, &woi);
    check_exact_u32("casts ou", &out, 7, &wou);
    check_exact_u32("casts of", &out, 8, &wof);
    assert_eq!(&out.cuda[9][..n], &w8[..], "i8 narrowing CUDA");
    assert_eq!(&out.vk[9][..n], &w8[..], "i8 narrowing Vulkan");
    assert_eq!(&out.cuda[10][..n], &wu8[..], "u8 narrowing CUDA");
    assert_eq!(&out.vk[10][..n], &wu8[..], "u8 narrowing Vulkan");
}

#[test]
#[ignore]
fn at_3063_params() {
    let l = legs_or_return!("AT-3063 params");
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_params.axc"),
            kernel: "params",
            grid: [1, 1, 1],
            inputs: vec![vec![], vec![], vec![], vec![], vec![]],
            outputs: vec![8, 8, 16, 16, 16],
            scalars: vec![
                ("a", 0xdead_beefu32.to_le_bytes().to_vec()),
                ("b", (-12345i32).to_le_bytes().to_vec()),
                ("c", 1.5f32.to_le_bytes().to_vec()),
                ("d", 0x1122_3344_5566_7788u64.to_le_bytes().to_vec()),
                ("e", (-9_876_543_210i64).to_le_bytes().to_vec()),
                ("f", (-2.25f64).to_le_bytes().to_vec()),
                ("h", 0x4200u16.to_le_bytes().to_vec()), // 3.0
            ],
        },
    );
    for (name, o) in [("CUDA", &out.cuda), ("Vulkan", &out.vk)] {
        assert_eq!(u32s(&o[0]), vec![0xdead_beef, (-12345i32) as u32], "{name} u32/i32 params");
        assert_eq!(f32s(&o[1]), vec![1.5, 3.0], "{name} f32/f16 params");
        assert_eq!(u64s(&o[2]), vec![0x1122_3344_5566_7788, 0x1122_3344_5566_7789], "{name} u64 param");
        assert_eq!(i64s(&o[3]), vec![-9_876_543_210, -9_876_543_211], "{name} i64 param");
        assert_eq!(f64s(&o[4]), vec![-2.25, -4.5], "{name} f64 param");
    }
}

#[test]
#[ignore]
fn at_3063_f16_storage() {
    let l = legs_or_return!("AT-3063 f16_storage");
    let n = 1024usize;
    let mut r = Rng::new(6);
    let src: Vec<half::f16> = (0..n).map(|_| half::f16::from_f32(r.f32(-1000.0, 1000.0))).collect();
    let fin: Vec<f32> = (0..n).map(|_| r.f32(-1000.0, 1000.0)).collect();
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_f16_storage.axc"),
            kernel: "f16_storage",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![src.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect(), bytes_f32(&fin), vec![], vec![], vec![]],
            outputs: vec![0, 0, n * 2, n * 4, n * 2],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    );
    let src_bytes: Vec<u8> = src.iter().flat_map(|x| x.to_bits().to_le_bytes()).collect();
    assert_eq!(out.cuda[2], src_bytes, "f16 copy CUDA");
    assert_eq!(out.vk[2], src_bytes, "f16 copy Vulkan");
    let wide: Vec<u32> = src.iter().map(|x| x.to_f32().to_bits()).collect();
    check_exact_u32("f16 widening", &out, 3, &wide);
    let nar = |o: &[u8]| -> Vec<u16> { o.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
    let (c, v) = (nar(&out.cuda[4]), nar(&out.vk[4]));
    for i in 0..n {
        let want = half::f16::from_f32(fin[i]).to_bits();
        assert_eq!(c[i], want, "CUDA f16 rounding is round-to-nearest-even, element {i}");
        // Vulkan's rounding direction is implementation-defined: at most one f16 ULP away.
        assert!(i32::from(v[i]).abs_diff(i32::from(want)) <= 1, "Vulkan element {i}: {:#06x} vs {want:#06x}", v[i]);
    }
}

// ── AT-3064 ─────────────────────────────────────────────────────────────────

#[test]
#[ignore]
fn at_3064_subgroup_ops_1d() {
    let l = legs_or_return!("AT-3064 subgroup_ops");
    let n = 128usize;
    let mut r = Rng::new(7);
    // Warp 0 all positive, warp 1 mixed, warps 2-3 random; some lanes above 50.
    let xi: Vec<i32> = (0..n).map(|k| if k < 32 { 1 + (r.u32() % 40) as i32 } else { (r.u32() % 120) as i32 - 60 }).collect();
    let xu: Vec<u32> = (0..n).map(|_| r.u32() % 100_000).collect();
    let xf: Vec<f32> = (0..n).map(|_| r.f32(-10.0, 10.0)).collect();
    let xd: Vec<f64> = (0..n).map(|_| r.f64(-10.0, 10.0)).collect();
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_subgroup.axc"),
            kernel: "subgroup_ops",
            grid: [2, 1, 1],
            inputs: vec![bytes_i32(&xi), bytes_u32(&xu), bytes_f32(&xf), bytes_f64(&xd), vec![], vec![], vec![], vec![], vec![]],
            outputs: vec![0, 0, 0, 0, n * 12, n * 12, n * 12, n * 24, n * 24],
            scalars: vec![],
        },
    );
    for (name, o) in [("CUDA", &out.cuda), ("Vulkan", &out.vk)] {
        let (oi, ou, of, od, fl) = (i32s(&o[4]), u32s(&o[5]), f32s(&o[6]), f64s(&o[7]), u32s(&o[8]));
        for w in 0..n / 32 {
            let lanes = w * 32..w * 32 + 32;
            let si: i32 = xi[lanes.clone()].iter().fold(0i32, |a, &b| a.wrapping_add(b));
            let su: u32 = xu[lanes.clone()].iter().fold(0u32, |a, &b| a.wrapping_add(b));
            let (mini, maxi) = (xi[lanes.clone()].iter().min().unwrap(), xi[lanes.clone()].iter().max().unwrap());
            let (minu, maxu) = (xu[lanes.clone()].iter().min().unwrap(), xu[lanes.clone()].iter().max().unwrap());
            let sf_abs: f64 = xf[lanes.clone()].iter().map(|&v| f64::from(v).abs()).sum();
            let sf: f64 = xf[lanes.clone()].iter().map(|&v| f64::from(v)).sum();
            let sd_abs: f64 = xd[lanes.clone()].iter().map(|v| v.abs()).sum();
            let sd: f64 = xd[lanes.clone()].iter().sum();
            let all_pos = xi[lanes.clone()].iter().all(|&v| v > 0);
            let any_big = xi[lanes.clone()].iter().any(|&v| v > 50);
            for lane in 0..32 {
                let g = w * 32 + lane;
                assert_eq!(oi[g * 3], si, "{name} i32 add, warp {w}");
                assert_eq!(oi[g * 3 + 1], *mini, "{name} i32 min");
                assert_eq!(oi[g * 3 + 2], *maxi, "{name} i32 max");
                assert_eq!(ou[g * 3], su, "{name} u32 add");
                assert_eq!(ou[g * 3 + 1], *minu);
                assert_eq!(ou[g * 3 + 2], *maxu);
                // Float sums: |a - ref| <= 4 n 2^-24 sum|v_i| (design section 9), reference in f64.
                let tol32 = 4.0 * 32.0 * 2f64.powi(-24) * sf_abs;
                assert!((f64::from(of[g * 3]) - sf).abs() <= tol32, "{name} f32 add warp {w}");
                assert_eq!(of[g * 3 + 1], xf[lanes.clone()].iter().cloned().fold(f32::INFINITY, f32::min));
                assert_eq!(of[g * 3 + 2], xf[lanes.clone()].iter().cloned().fold(f32::NEG_INFINITY, f32::max));
                assert!((od[g * 3] - sd).abs() <= 4.0 * 32.0 * 2f64.powi(-53) * sd_abs, "{name} f64 add");
                assert_eq!(od[g * 3 + 1], xd[lanes.clone()].iter().cloned().fold(f64::INFINITY, f64::min));
                assert_eq!(od[g * 3 + 2], xd[lanes.clone()].iter().cloned().fold(f64::NEG_INFINITY, f64::max));
                assert_eq!(fl[g * 6], u32::from(all_pos), "{name} subgroup_all, warp {w}");
                assert_eq!(fl[g * 6 + 1], u32::from(any_big), "{name} subgroup_any, warp {w}");
                // `subgroup_broadcast_first` returns the value of the first ACTIVE lane: lane 0.
                assert_eq!(fl[g * 6 + 2] as i32, xi[w * 32], "{name} broadcast_first");
                assert_eq!(fl[g * 6 + 3], u32::from(lane == 0), "{name} elect");
                assert_eq!(fl[g * 6 + 4], 32, "{name} subgroup_size");
                assert_eq!(fl[g * 6 + 5], lane as u32, "{name} subgroup_invocation_id");
            }
        }
    }
    // Integers and min/max are bit-identical across backends.
    assert_eq!(out.cuda[4], out.vk[4]);
    assert_eq!(out.cuda[5], out.vk[5]);
    assert_eq!(out.cuda[8], out.vk[8]);
}

#[test]
#[ignore]
fn at_3064_subgroup_ops_2d_workgroup() {
    let l = legs_or_return!("AT-3064 subgroup_2d");
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_subgroup.axc"),
            kernel: "subgroup_2d",
            grid: [2, 1, 1],
            inputs: vec![vec![], vec![]],
            outputs: vec![128 * 4, 128 * 4],
            scalars: vec![],
        },
    );
    // Block b (0..2), thread (lx, ly) in a 16 x 4 block: lin = ly*16 + lx, a warp is 32 consecutive
    // lin values, and the output slot is ly*32 + b*16 + lx.
    let mut want_id = vec![0u32; 128];
    let mut want_sum = vec![0u32; 128];
    for b in 0..2usize {
        for ly in 0..4usize {
            for lx in 0..16usize {
                let lin = ly * 16 + lx;
                let warp = lin / 32;
                let slot = ly * 32 + b * 16 + lx;
                want_id[slot] = (lin % 32) as u32;
                want_sum[slot] = (0..32).map(|j| (warp * 32 + j) as u32).sum();
            }
        }
    }
    check_exact_u32("2-D subgroup_invocation_id", &out, 0, &want_id);
    check_exact_u32("2-D subgroup_reduce_add", &out, 1, &want_sum);
}

// ── AT-3065 ─────────────────────────────────────────────────────────────────

#[test]
#[ignore]
fn at_3065_cu_barrier() {
    let l = legs_or_return!("AT-3065 barrier");
    let n = 256usize;
    let mut r = Rng::new(8);
    let inp: Vec<u32> = (0..n).map(|_| r.u32() >> 4).collect();
    let mut want = vec![0u32; n];
    for g in 0..n {
        let (base, lane) = (g / 64 * 64, g % 64);
        want[g] = inp[base + 63 - lane] + lane as u32;
    }
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_barrier.axc"),
            kernel: "barrier_mirror",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_u32(&inp), vec![]],
            outputs: vec![0, n * 4],
            scalars: vec![],
        },
    );
    check_exact_u32("barrier_mirror", &out, 1, &want);
}

#[test]
#[ignore]
fn at_3065_shared_reduce() {
    let l = legs_or_return!("AT-3065 shared_reduce");
    // The full in-bounds tree reduction (fixture cu_shared_reduce.axc). The fixed example is run below.
    // Small integers: every partial sum is exact in f32, so the result is order-independent.
    let inp: Vec<f32> = (0..256).map(|k| (k % 17) as f32).collect();
    let want: f32 = inp.iter().sum();
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_shared_reduce.axc"),
            kernel: "shared_reduce",
            grid: [1, 1, 1],
            inputs: vec![bytes_f32(&inp), vec![]],
            outputs: vec![0, 4],
            scalars: vec![],
        },
    );
    assert_eq!(f32s(&out.cuda[1])[0], want, "CUDA");
    assert_eq!(f32s(&out.vk[1])[0], want, "Vulkan");

    // W2: the fixed `examples/shared_reduce.axc` (two in-bounds steps, S = 128 then 64) leaves
    // tile[0] = the sum of input[i] for i = 0 (mod 64), on both backends.
    let want_example: f32 = (0..256).filter(|i| i % 64 == 0).map(|i| inp[i]).sum();
    let out = run_both(
        &l,
        &Case {
            src: &example("shared_reduce.axc"),
            kernel: "shared_reduce",
            grid: [1, 1, 1],
            inputs: vec![bytes_f32(&inp), vec![]],
            outputs: vec![0, 4],
            scalars: vec![],
        },
    );
    assert_eq!(f32s(&out.cuda[1])[0], want_example, "CUDA, examples/shared_reduce.axc");
    assert_eq!(f32s(&out.vk[1])[0], want_example, "Vulkan, examples/shared_reduce.axc");
}

#[test]
#[ignore]
fn at_3065_local_histogram() {
    let l = legs_or_return!("AT-3065 local_histogram");
    let mut r = Rng::new(9);
    let inp: Vec<u32> = (0..64 * 16).map(|_| r.u32()).collect();
    let mut want = vec![0u32; 64 * 8];
    for t in 0..64 {
        for i in 0..16 {
            want[t * 8 + (inp[t * 16 + i] % 8) as usize] += 1;
        }
    }
    let out = run_both(
        &l,
        &Case {
            src: &example("local_histogram.axc"),
            kernel: "local_histogram",
            grid: [1, 1, 1],
            inputs: vec![bytes_u32(&inp), vec![]],
            outputs: vec![0, 64 * 8 * 4],
            scalars: vec![],
        },
    );
    check_exact_u32("local_histogram", &out, 1, &want);
}

#[test]
#[ignore]
fn at_3065_cu_control() {
    let l = legs_or_return!("AT-3065 control");
    let n = 1024usize;
    let mut r = Rng::new(10);
    let x: Vec<i32> = (0..n).map(|k| match k % 8 { 0 => 0, 1 => -((r.u32() % 50) as i32) - 1, _ => (r.u32() % 1000) as i32 }).collect();
    let want: Vec<u32> = x
        .iter()
        .map(|&v| {
            let mut acc: i32 = 0;
            for i in 0..16u32 {
                if i == 3 { continue; }
                if i == 12 { break; }
                acc = acc.wrapping_add(v.wrapping_mul(i as i32));
            }
            for k in 1..=5 { acc = acc.wrapping_add(k); }
            (if v < 0 { acc.wrapping_neg() } else if v == 0 { 100 } else { acc.wrapping_add(1) }) as u32
        })
        .collect();
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_control.axc"),
            kernel: "control",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_i32(&x), vec![]],
            outputs: vec![0, n * 4],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    );
    check_exact_u32("control", &out, 1, &want);
}

// Both backends: a data-dependent `while` (a plain counting loop) that does not trigger the NVIDIA
// Vulkan driver bug below.
#[test]
#[ignore]
fn at_3065_while_data_dependent_both_backends() {
    let l = legs_or_return!("AT-3065 while_data");
    let n = 1024usize;
    let mut r = Rng::new(12);
    let x: Vec<u32> = (0..n).map(|_| r.u32()).collect();
    let want: Vec<u32> = x.iter().map(|&v| v & 7).collect();
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_control.axc"),
            kernel: "while_data",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_u32(&x), vec![]],
            outputs: vec![0, n * 4],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    );
    check_exact_u32("while_data", &out, 1, &want);
}

// CUDA only: an NVIDIA Vulkan driver bug in the induction-sum loop shape (a `while` whose trip count
// is loaded from a buffer and whose body accumulates the induction variable) makes pipeline creation
// SIGILL, although the module is valid and runs on Lavapipe (design section 14, risk 11).
#[test]
#[ignore]
fn at_3065_control_while_data_dependent_cuda_only() {
    let l = legs_or_return!("AT-3065 control_while");
    let n = 256usize;
    let x: Vec<i32> = (0..n as i32).map(|k| k * 7 - 100).collect();
    let want: Vec<i32> = x.iter().map(|&v| { let k = v & 7; k * (k + 1) / 2 }).collect();
    let art = compile_source_cuda(&fixture("cu_control.axc"), Some("control_while"), &CudaCodegenOptions::default()).unwrap();
    let kernel = l.cuda.load_kernel(&art, &CudaCompileOptions::default()).unwrap();
    let s = art.meta.binding_plan.scalars.iter().find(|s| s.name == "n").unwrap();
    let mut push = vec![0u8; art.meta.binding_plan.push_constant_total_bytes as usize];
    push[s.offset as usize..s.offset as usize + 4].copy_from_slice(&(n as u32).to_le_bytes());
    let out = l.cuda.dispatch_once(&kernel, [(n / 64) as u32, 1, 1], &[&bytes_i32(&x), &[]], &[0, (n * 4) as u64], &push).unwrap();
    assert_eq!(i32s(&out[1]), want);
}

#[test]
#[ignore]
fn at_3065_two_pass_reduce() {
    let l = legs_or_return!("AT-3065 two_pass_reduce");
    let mut holes = std::collections::BTreeMap::new();
    holes.insert("WG".to_owned(), 64i64);
    let src = axc_driver::substitute_strategy_holes(&example("two_pass_reduce.axc"), &holes);
    let n = 4096usize;
    let mut r = Rng::new(11);
    let inp: Vec<i32> = (0..n).map(|_| (r.u32() % 2001) as i32 - 1000).collect();
    let partials_want: Vec<i32> = inp.chunks(64).map(|c| c.iter().sum()).collect();
    let total: i32 = inp.iter().sum();
    let p1 = run_both(
        &l,
        &Case {
            src: &src,
            kernel: "partial_reduce",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_i32(&inp), vec![]],
            outputs: vec![0, 64 * 4],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    );
    assert_eq!(i32s(&p1.cuda[1]), partials_want, "CUDA partials");
    assert_eq!(i32s(&p1.vk[1]), partials_want, "Vulkan partials");
    let p2 = run_both(
        &l,
        &Case {
            src: &src,
            kernel: "final_reduce",
            grid: [1, 1, 1],
            inputs: vec![bytes_i32(&partials_want), vec![]],
            outputs: vec![0, 4],
            scalars: vec![("n_parts", 64u32.to_le_bytes().to_vec())],
        },
    );
    assert_eq!(i32s(&p2.cuda[1])[0], total, "CUDA total");
    assert_eq!(i32s(&p2.vk[1])[0], total, "Vulkan total");
}

// ── AT-3066 ─────────────────────────────────────────────────────────────────

/// Synthetic Q4_K weights: `m` rows of `k` columns. Returns (u32 words, dequantised f64 weights
/// row-major). `d`/`dmin` are finite f16 values in [2^-10, 2^-4].
fn synth_q4k(m: usize, k: usize, r: &mut Rng) -> (Vec<u32>, Vec<f64>) {
    let nb = k / 256;
    let mut words = Vec::with_capacity(m * nb * 36);
    let mut deq = vec![0f64; m * k];
    for row in 0..m {
        for b in 0..nb {
            let d = half::f16::from_f32(r.f32(2f32.powi(-10), 2f32.powi(-4)));
            let dmin = half::f16::from_f32(r.f32(2f32.powi(-10), 2f32.powi(-4)));
            let scales: Vec<u8> = (0..12).map(|_| r.u32() as u8).collect();
            let qs: Vec<u8> = (0..128).map(|_| r.u32() as u8).collect();
            words.push(u32::from(d.to_bits()) | (u32::from(dmin.to_bits()) << 16));
            for c in scales.chunks(4).chain(qs.chunks(4)) {
                words.push(u32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            // GGML Q4_K scale/min decode.
            let (mut sc, mut mn) = ([0u8; 8], [0u8; 8]);
            for j in 0..8 {
                if j < 4 {
                    sc[j] = scales[j] & 63;
                    mn[j] = scales[j + 4] & 63;
                } else {
                    sc[j] = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
                    mn[j] = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
                }
            }
            for c in 0..4 {
                for lane in 0..32 {
                    let q = qs[c * 32 + lane];
                    let lo = f64::from(q & 15);
                    let hi = f64::from(q >> 4);
                    let (d, dmin) = (f64::from(d.to_f32()), f64::from(dmin.to_f32()));
                    let base = row * k + b * 256 + c * 64;
                    deq[base + lane] = d * f64::from(sc[2 * c]) * lo - dmin * f64::from(mn[2 * c]);
                    deq[base + 32 + lane] = d * f64::from(sc[2 * c + 1]) * hi - dmin * f64::from(mn[2 * c + 1]);
                }
            }
        }
    }
    (words, deq)
}

fn q4k_case(l: &Legs, m: usize, k: usize) {
    let mut r = Rng::new(100 + m as u64);
    let (words, deq) = synth_q4k(m, k, &mut r);
    let x: Vec<f32> = (0..k).map(|_| r.f32(-1.0, 1.0)).collect();
    let y_ref: Vec<f64> = (0..m).map(|row| (0..k).map(|j| deq[row * k + j] * f64::from(x[j])).sum()).collect();
    let abs_dot: Vec<f64> = (0..m).map(|row| (0..k).map(|j| (deq[row * k + j] * f64::from(x[j])).abs()).sum()).collect();
    let src = example("q4k_matvec_warp.axc");
    let scalars = vec![("m", (m as u32).to_le_bytes().to_vec()), ("k", (k as u32).to_le_bytes().to_vec())];
    let out = run_both(
        l,
        &Case {
            src: &src,
            kernel: "q4k_matvec_warp",
            grid: [m as u32, 1, 1],
            inputs: vec![bytes_u32(&words), bytes_f32(&x), vec![]],
            outputs: vec![0, 0, m * 4],
            scalars: scalars.clone(),
        },
    );
    let (yc, yv) = (f32s(&out.cuda[2]), f32s(&out.vk[2]));
    let norm = |y: &[f32]| -> f64 {
        let num: f64 = y.iter().zip(&y_ref).map(|(a, b)| (f64::from(*a) - b).powi(2)).sum::<f64>().sqrt();
        let den: f64 = y_ref.iter().map(|b| b * b).sum::<f64>().sqrt();
        num / den
    };
    let (nc, nv) = (norm(&yc), norm(&yv));
    eprintln!("AT-3066 {m}x{k}: normwise error CUDA {nc:.3e}, Vulkan {nv:.3e}");
    assert!(nc <= 1e-5, "CUDA normwise error {nc} must be <= 1e-5");
    assert!(nv <= 1e-5, "Vulkan normwise error {nv} must be <= 1e-5");
    for row in 0..m {
        let bound = 1e-5 * abs_dot[row];
        assert!((f64::from(yc[row]) - f64::from(yv[row])).abs() <= bound, "row {row}: CUDA {} vs Vulkan {} (bound {bound})", yc[row], yv[row]);
    }

    // Pass times on CUDA only: median of 11 passes, reported and never asserted on.
    let art = compile_source_cuda(&src, Some("q4k_matvec_warp"), &CudaCodegenOptions::default()).unwrap();
    let kernel = l.cuda.load_kernel(&art, &CudaCompileOptions::default()).unwrap();
    let wb = l.cuda.alloc((words.len() * 4) as u64).unwrap();
    let xb = l.cuda.alloc((k * 4) as u64).unwrap();
    let yb = l.cuda.alloc((m * 4) as u64).unwrap();
    let bound = kernel.bind(&[BufferRange::whole(&wb), BufferRange::whole(&xb), BufferRange::whole(&yb)]).unwrap();
    let mut push = vec![0u8; art.meta.binding_plan.push_constant_total_bytes as usize];
    for (name, bytes) in &scalars {
        let s = art.meta.binding_plan.scalars.iter().find(|s| s.name == *name).unwrap();
        push[s.offset as usize..s.offset as usize + 4].copy_from_slice(bytes);
    }
    let mut s = l.cuda.command_stream().unwrap();
    s.write(&wb, 0, &bytes_u32(&words)).unwrap();
    s.write(&xb, 0, &bytes_f32(&x)).unwrap();
    let plan = [(&bound, [m as u32, 1, 1], push.as_slice())];
    let r = bench(&mut s, &plan, &CudaBenchConfig { warmup_passes: 3, timed_passes: 11, idle: IdlePolicy::Record }).unwrap();
    assert_eq!(r.pass_ns.len(), 11);
    assert!(r.pass_ns.iter().all(|&t| t > 0));
    eprintln!("AT-3066 {m}x{k}: CUDA pass times (ns) {:?}, median {}, device busy: {:?}", r.pass_ns, r.median_ns, r.idle_before.as_ref().map(|i| !i.is_idle()));
}

#[test]
#[ignore]
fn at_3066_q4k_matvec_warp_4096x4096() {
    let l = legs_or_return!("AT-3066 4096x4096");
    q4k_case(&l, 4096, 4096);
}

#[test]
#[ignore]
fn at_3066_q4k_matvec_warp_1024x4096() {
    let l = legs_or_return!("AT-3066 1024x4096");
    q4k_case(&l, 1024, 4096);
}

// ── AT-3070 ─────────────────────────────────────────────────────────────────

fn float_ops_case(l: &Legs, a: &[f32], b: &[f32], da: &[f64], db: &[f64]) -> Both {
    let n = a.len();
    run_both(
        l,
        &Case {
            src: &fixture("cu_float_ops.axc"),
            kernel: "float_ops",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_f32(a), bytes_f32(b), bytes_f64(da), bytes_f64(db), vec![], vec![], vec![]],
            outputs: vec![0, 0, 0, 0, n * 32, n * 64, n * 32],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    )
}

#[test]
#[ignore]
fn at_3070_nan_compares_are_all_false_including_not_equal() {
    let l = legs_or_return!("AT-3070");
    let nan = f32::NAN;
    let mut a = vec![nan, nan, 1.0, 1.0, 2.0, nan, 1.0, 5.0];
    let mut b = vec![nan, 1.0, nan, 2.0, 1.0, 3.0, 1.0, 5.0];
    let mut da = vec![f64::NAN, f64::NAN, 1.0, 1.0, 2.0, f64::NAN, 1.0, 5.0];
    let mut db = vec![f64::NAN, 1.0, f64::NAN, 2.0, 1.0, 3.0, 1.0, 5.0];
    a.resize(64, 1.0);
    b.resize(64, 1.0);
    da.resize(64, 1.0);
    db.resize(64, 1.0);
    let out = float_ops_case(&l, &a, &b, &da, &db);
    for (name, o) in [("CUDA", &out.cuda), ("Vulkan", &out.vk)] {
        let oc = u32s(&o[6]);
        let row = |g: usize| &oc[g * 8..g * 8 + 8];
        // (nan, nan): <, <=, >, >=, ==, != are all false; so are the f64 `<` and `!=`.
        assert_eq!(row(0), [0; 8], "{name}: nan vs nan, so `nan != nan` is false");
        assert_eq!(row(1), [0, 0, 0, 0, 0, 0, 0, 0], "{name}: nan vs 1.0");
        assert_eq!(row(2), [0; 8], "{name}: 1.0 vs nan");
        // (1.0, 2.0): < <= true, > >= == false, != true; f64: p<q true, p!=q true.
        assert_eq!(row(3), [1, 1, 0, 0, 0, 1, 1, 1], "{name}: 1.0 vs 2.0");
        assert_eq!(row(4), [0, 0, 1, 1, 0, 1, 0, 1], "{name}: 2.0 vs 1.0");
        assert_eq!(row(5), [0; 8], "{name}: nan vs 3.0");
        assert_eq!(row(6), [0, 1, 0, 1, 1, 0, 0, 0], "{name}: 1.0 vs 1.0");
    }
    assert_eq!(out.cuda[6], out.vk[6], "the compare outputs agree across backends");
}

#[test]
#[ignore]
fn at_3070_float_ops_are_exact_against_the_cpu_and_across_backends() {
    let l = legs_or_return!("AT-3070 float_ops");
    let n = 1024usize;
    let mut r = Rng::new(12);
    let a: Vec<f32> = (0..n).map(|_| r.f32(-1000.0, 1000.0)).collect();
    let b: Vec<f32> = (0..n).map(|_| { let v = r.f32(-1000.0, 1000.0); if v == 0.0 { 1.0 } else { v } }).collect();
    let da: Vec<f64> = (0..n).map(|_| r.f64(-1000.0, 1000.0)).collect();
    let db: Vec<f64> = (0..n).map(|_| { let v = r.f64(-1000.0, 1000.0); if v == 0.0 { 1.0 } else { v } }).collect();
    let out = float_ops_case(&l, &a, &b, &da, &db);
    let mut wf = Vec::new();
    let mut wd = Vec::new();
    for i in 0..n {
        let (x, y) = (a[i], b[i]);
        wf.extend([x + y, x - y, x * y, x / y, x.min(y), x.max(y), x.abs(), x.floor()].map(f32::to_bits));
        wd.extend([da[i] + db[i], da[i] - db[i], da[i] * db[i], da[i] / db[i], da[i].min(db[i]), da[i].max(db[i]), da[i].abs(), -da[i]].map(f64::to_bits));
    }
    for (name, o) in [("CUDA", &out.cuda), ("Vulkan", &out.vk)] {
        if name == "CUDA" {
            assert_all_equal("CUDA f32 ops (correctly rounded, bit-exact)", &u32s(&o[4]), &wf);
        } else {
            // Vulkan division is not required to be correctly rounded: Ulp{2} (design section 9).
            for (i, (g, w)) in u32s(&o[4]).iter().zip(&wf).enumerate() {
                assert!(ulp_diff(f32::from_bits(*g), f32::from_bits(*w)) <= 2, "Vulkan f32 op element {i}");
            }
        }
        // All 8 f64 slots per element (+ - * / min max abs neg), none stripped.
        assert_all_equal(&format!("{name} f64 ops"), &u64s(&o[5]), &wd);
    }
}

#[test]
#[ignore]
fn at_3070_exp_is_within_the_ulp_bounds() {
    let l = legs_or_return!("AT-3070 exp");
    let n = 1024usize;
    let mut r = Rng::new(13);
    let a: Vec<f32> = (0..n).map(|_| r.f32(-20.0, 20.0)).collect();
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_float_ops.axc"),
            kernel: "exp_probe",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_f32(&a), vec![]],
            outputs: vec![0, n * 4],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    );
    let (c, v) = (f32s(&out.cuda[1]), f32s(&out.vk[1]));
    for i in 0..n {
        let want = f64::from(a[i]).exp() as f32;
        assert!(ulp_diff(c[i], want) <= 2, "CUDA exp({}) = {} vs {want}: {} ulp", a[i], c[i], ulp_diff(c[i], want));
        let cross = 3.0 + 2.0 * f64::from(a[i]).abs();
        assert!(f64::from(ulp_diff(c[i], v[i])) <= cross, "cross-backend exp({}): {} vs {}", a[i], c[i], v[i]);
    }
}

// ── AT-3111 (CU4): sqrt and inverse_sqrt ────────────────────────────────────

/// Positive finite normal inputs, chosen to reach the known worst cases: the whole of [1, 1.03125)
/// (the `rsqrtf` worst inputs, 2 integer ULP, are the 8 values near 1.0156 there), [1, 4) at a coprime
/// stride (one full period of `rsqrt`), every power of two +-8 ULP (normal values only), a stride
/// through the range below FLT_MAX including FLT_MAX itself, and a log-uniform sample.
fn sqrt_inputs() -> Vec<f32> {
    let mut r = Rng::new(31);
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
    v.extend((0..4096).map(|_| 10f64.powf(r.f64(-20.0, 20.0)) as f32));
    v
}

fn probe_case(l: &Legs, kernel: &str, a: &[f32]) -> Both {
    let n = a.len();
    run_both(
        l,
        &Case {
            src: &fixture("cu_sqrt.axc"),
            kernel,
            grid: [n.div_ceil(64) as u32, 1, 1],
            inputs: vec![bytes_f32(a), vec![]],
            outputs: vec![0, n * 4],
            scalars: vec![("n", (n as u32).to_le_bytes().to_vec())],
        },
    )
}

fn sqrt_probe_case(l: &Legs, kernel: &str, reference: fn(f64) -> f64) {
    let a = sqrt_inputs();
    let n = a.len();
    let out = probe_case(l, kernel, &a);
    let (c, v) = (f32s(&out.cuda[1]), f32s(&out.vk[1]));
    let (mut wc, mut wv, mut wx) = (0u32, 0u32, 0u32);
    for i in 0..n {
        let want = reference(f64::from(a[i])) as f32;
        let (dc, dv, dx) = (ulp_diff(c[i], want), ulp_diff(v[i], want), ulp_diff(c[i], v[i]));
        (wc, wv, wx) = (wc.max(dc), wv.max(dv), wx.max(dx));
        assert!(dc <= 3, "CUDA {kernel}({}) = {} vs {want}: {dc} ulp", a[i], c[i]);
        assert!(dv <= 3, "Vulkan {kernel}({}) = {} vs {want}: {dv} ulp", a[i], v[i]);
        // Design section 9, cross-backend bound for single f32 ops: Ulp{2}.
        assert!(dx <= 2, "cross-backend {kernel}({}): CUDA {} vs Vulkan {}: {dx} ulp", a[i], c[i], v[i]);
    }
    eprintln!("AT-3111 {kernel} ({n} inputs): worst ulp vs f64 reference: CUDA {wc}, Vulkan {wv}; CUDA vs Vulkan {wx}");
}

#[test]
#[ignore]
fn at_3111_sqrt_is_within_3_ulp_on_both_backends() {
    let l = legs_or_return!("AT-3111 sqrt");
    sqrt_probe_case(&l, "sqrt_probe", f64::sqrt);
}

#[test]
#[ignore]
fn at_3111_inverse_sqrt_is_within_3_ulp_on_both_backends() {
    let l = legs_or_return!("AT-3111 inverse_sqrt");
    sqrt_probe_case(&l, "inverse_sqrt_probe", |x| 1.0 / x.sqrt());
}

/// `sqrtf` is correctly rounded (`--prec-sqrt=true`, design section 6), so on CUDA the result of
/// `sqrt` is bit-exact against the CPU's correctly rounded f32 square root.
#[test]
#[ignore]
fn at_3111_cuda_sqrt_is_correctly_rounded() {
    let l = legs_or_return!("AT-3111 sqrt exact");
    let a = sqrt_inputs();
    let out = probe_case(&l, "sqrt_probe", &a);
    let want: Vec<u32> = a.iter().map(|x| x.sqrt().to_bits()).collect();
    assert_all_equal("CUDA sqrt (bit-exact)", &u32s(&out.cuda[1])[..want.len()], &want);
}

/// Tolerance of the RMSNorm outputs, from design section 9's reduction bound. The sum of squares has
/// n non-negative terms, so |ms - ref| <= 4 n 2^-24 ms (section 9) and one more rounding for the `+ eps`
/// (the division by `d` = 256 is exact). `scale = ms^-1/2` and `rms = ms^1/2` halve a relative error
/// (to first order), and the builtin itself adds at most 3 ULP (<= 3 * 2^-23 relative).
fn rms_tolerance(n: usize) -> f64 {
    let u = 2f64.powi(-24);
    0.5 * (4.0 * n as f64 + 1.0) * u * 1.001 + 3.0 * 2.0 * u
}

/// Row 0 is all zeros (the padding-row case): `ms == eps` exactly, so the result is `1/sqrt(eps)`.
#[test]
#[ignore]
fn at_3111_rms_scale_matches_the_f64_reference_on_both_backends() {
    let l = legs_or_return!("AT-3111 rms_scale");
    let (rows, d) = (128usize, 256usize);
    let mut r = Rng::new(32);
    let mut x: Vec<f32> = (0..rows * d).map(|_| r.f32(-2.0, 2.0)).collect();
    x[..d].fill(0.0);
    let eps = 1e-5f32;
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_sqrt.axc"),
            kernel: "rms_scale",
            grid: [(rows / 64) as u32, 1, 1],
            inputs: vec![bytes_f32(&x), vec![], vec![]],
            outputs: vec![0, rows * 4, rows * 4],
            scalars: vec![
                ("rows", (rows as u32).to_le_bytes().to_vec()),
                ("d", (d as u32).to_le_bytes().to_vec()),
                ("eps", eps.to_le_bytes().to_vec()),
            ],
        },
    );
    let tol = rms_tolerance(d);
    let zero_want = 1.0 / f64::from(eps).sqrt();
    let mut worst = [0f64; 2];
    for (bi, (name, o)) in [("CUDA", &out.cuda), ("Vulkan", &out.vk)].into_iter().enumerate() {
        let (scale, rms) = (f32s(&o[1]), f32s(&o[2]));
        for i in 0..rows {
            let ms = x[i * d..(i + 1) * d].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / d as f64
                + f64::from(eps);
            for (got, want) in [(scale[i], 1.0 / ms.sqrt()), (rms[i], ms.sqrt())] {
                let rel = (f64::from(got) - want).abs() / want;
                worst[bi] = worst[bi].max(rel);
                assert!(rel <= tol, "{name} row {i}: {got} vs {want} (rel {rel} > {tol})");
            }
        }
        assert!((f64::from(scale[0]) - zero_want).abs() / zero_want <= tol, "{name} all-zero row: {} vs {zero_want}", scale[0]);
    }
    eprintln!("AT-3111 rms_scale: worst relative error vs f64 reference: CUDA {:e}, Vulkan {:e} (bound {tol:e})", worst[0], worst[1]);
}

const SPECIAL_IN: [f32; 9] = [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN, -1.0, -4.0, -1e-20, f32::MIN_POSITIVE];

/// Special values for normal inputs agree on every backend: sqrt(+-0) = +-0, inverse_sqrt(+-0) = +-inf,
/// sqrt(inf) = inf, inverse_sqrt(inf) = 0, and a negative, -inf or NaN operand gives NaN (compared by `is_nan`).
#[test]
#[ignore]
fn at_3111_special_values_on_both_backends() {
    let l = legs_or_return!("AT-3111 special values");
    let n = SPECIAL_IN.len();
    let sq = probe_case(&l, "sqrt_probe", &SPECIAL_IN);
    let rs = probe_case(&l, "inverse_sqrt_probe", &SPECIAL_IN);
    for (name, s, r) in [
        ("CUDA", f32s(&sq.cuda[1]), f32s(&rs.cuda[1])),
        ("Vulkan", f32s(&sq.vk[1]), f32s(&rs.vk[1])),
    ] {
        let (s, r) = (&s[..n], &r[..n]);
        assert_eq!(s[0].to_bits(), 0.0f32.to_bits(), "{name}: sqrt(+0)");
        assert_eq!(s[1].to_bits(), (-0.0f32).to_bits(), "{name}: sqrt(-0)");
        assert_eq!(s[2], f32::INFINITY, "{name}: sqrt(inf)");
        assert_eq!(r[0], f32::INFINITY, "{name}: inverse_sqrt(+0)");
        assert_eq!(r[1], f32::NEG_INFINITY, "{name}: inverse_sqrt(-0)");
        assert_eq!(r[2].to_bits(), 0.0f32.to_bits(), "{name}: inverse_sqrt(inf)");
        for i in [3, 4, 5, 6, 7] {
            assert!(s[i].is_nan(), "{name}: sqrt({}) = {} must be NaN", SPECIAL_IN[i], s[i]);
            assert!(r[i].is_nan(), "{name}: inverse_sqrt({}) = {} must be NaN", SPECIAL_IN[i], r[i]);
        }
        assert!(ulp_diff(s[8], f32::MIN_POSITIVE.sqrt()) <= 3, "{name}: sqrt(FLT_MIN) = {}", s[8]);
        assert!(ulp_diff(r[8], (1.0 / f64::from(f32::MIN_POSITIVE).sqrt()) as f32) <= 3, "{name}: inverse_sqrt(FLT_MIN) = {}", r[8]);
    }
}

/// Denormal operands. CUDA (`--ftz=false`) computes them: `sqrtf` bit-exactly, `rsqrtf` within 3 ULP of the
/// f64 reference, and a negative denormal gives NaN. NVIDIA Vulkan flushes them (sqrt -> 0, inverse_sqrt -> +inf,
/// negative: -0 / -inf); the Vulkan result is asserted only to be the flushed result or the finite reference.
#[test]
#[ignore]
fn at_3111_denormal_inputs_cuda_exact_vulkan_recorded() {
    let l = legs_or_return!("AT-3111 denormals");
    let pos: [u32; 8] = [1, 2, 3, 0x0000_1234, 0x0040_0000, 0x0055_5555, 0x007f_fffe, 0x007f_ffff];
    let mut inp: Vec<f32> = pos.iter().map(|&b| f32::from_bits(b)).collect();
    inp.extend(pos.iter().map(|&b| f32::from_bits(b | 0x8000_0000)));
    let n = inp.len();
    let sq = probe_case(&l, "sqrt_probe", &inp);
    let rs = probe_case(&l, "inverse_sqrt_probe", &inp);
    let (cs, cr) = (f32s(&sq.cuda[1]), f32s(&rs.cuda[1]));
    let (vs, vr) = (f32s(&sq.vk[1]), f32s(&rs.vk[1]));
    let mut flushed = 0;
    for i in 0..n {
        let x = f64::from(inp[i]);
        if x > 0.0 {
            let (ws, wr) = (inp[i].sqrt(), (1.0 / x.sqrt()) as f32);
            assert_eq!(cs[i].to_bits(), ws.to_bits(), "CUDA sqrt({x:e}) must be exact");
            assert!(ulp_diff(cr[i], wr) <= 3, "CUDA inverse_sqrt({x:e}) = {} vs {wr}", cr[i]);
            assert!(vs[i] == 0.0 || ulp_diff(vs[i], ws) <= 3, "Vulkan sqrt({x:e}) = {}", vs[i]);
            assert!(vr[i] == f32::INFINITY || ulp_diff(vr[i], wr) <= 3, "Vulkan inverse_sqrt({x:e}) = {}", vr[i]);
            if vs[i] == 0.0 {
                flushed += 1;
            }
        } else {
            assert!(cs[i].is_nan() && cr[i].is_nan(), "CUDA sqrt/inverse_sqrt({x:e}) = {} / {} must be NaN", cs[i], cr[i]);
            assert!(vs[i].is_nan() || vs[i] == 0.0, "Vulkan sqrt({x:e}) = {}", vs[i]);
            assert!(vr[i].is_nan() || vr[i] == f32::NEG_INFINITY, "Vulkan inverse_sqrt({x:e}) = {}", vr[i]);
        }
    }
    eprintln!("AT-3111 denormals: CUDA exact; Vulkan flushed {flushed} of {} positive denormals", n / 2);
}

// ── AT-3071 ─────────────────────────────────────────────────────────────────

#[test]
#[ignore]
fn at_3071_overflow_probe_with_runtime_inputs() {
    let l = legs_or_return!("AT-3071");
    let mut inp = vec![0i32; 16];
    inp[..8].copy_from_slice(&[i32::MAX, 1 << 30, i32::MIN, 0, -1, 40, -1, 0]);
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_overflow_probe.axc"),
            kernel: "overflow_probe",
            grid: [1, 1, 1],
            inputs: vec![bytes_i32(&inp), vec![]],
            outputs: vec![0, 40],
            scalars: vec![],
        },
    );
    let (c, v) = (i32s(&out.cuda[1]), i32s(&out.vk[1]));
    // Both backends: two's-complement wrap.
    assert_eq!(&c[..3], &[0, 0, 1], "CUDA: MAX + 1 > MAX is false; 2^30 * 2 / 2 == 2^30 is false; -MIN == MIN");
    assert_eq!(&v[..3], &[0, 0, 1], "Vulkan: the same wrap");
    // CUDA only (SPIR-V leaves these undefined): division by zero is 0, MIN / -1 is MIN,
    // MIN % -1 is 0, a left shift by 40 or by -1 is 0, and an out-of-range arithmetic right shift
    // fills with the sign.
    assert_eq!(&c[3..10], &[0, i32::MIN, 0, 0, 0, -1, 0], "CUDA-only rows");
}

// ═══════════════════════════════════════════════════════════════════════════════════════════════
// CU2: vload4 (AT-3083, AT-3084), shuffle (AT-3085) and the q4_v32 / q6_v14 ports (AT-3089,
// AT-3090).
// ═══════════════════════════════════════════════════════════════════════════════════════════════

/// `n` 16-byte vectors of random u32 / i32 / f32 data (bit patterns of f32 are finite).
fn vload_inputs(n: usize, seed: u64) -> (Vec<u32>, Vec<i32>, Vec<f32>) {
    let mut r = Rng::new(seed);
    let u: Vec<u32> = (0..n * 4).map(|_| r.u32()).collect();
    let i: Vec<i32> = (0..n * 4).map(|_| r.i32()).collect();
    let f: Vec<f32> = (0..n * 4).map(|_| r.f32(-1000.0, 1000.0)).collect();
    (u, i, f)
}

// ── AT-3083: the vload4 kernel's cubin contains a 128-bit global load ───────

#[test]
#[ignore]
fn at_3083_vload4_cubin_has_a_128_bit_load() {
    if !env_is_1("AXC_ENABLE_CUDA_TESTS") {
        eprintln!("AT-3083: AXC_ENABLE_CUDA_TESTS not set; skipping");
        return;
    }
    let dir = tempfile::tempdir().expect("tempdir");
    let opts = CudaContextOptions { cubin_cache_dir: Some(dir.path().to_path_buf()), ..CudaContextOptions::default() };
    let cuda = CudaContext::new(opts).unwrap_or_else(|e| panic!("AT-3083: CUDA cannot be initialised: {e}"));
    let art = compile_source_cuda(&fixture("cu_vload4.axc"), Some("vload4_u32"), &CudaCodegenOptions::default()).unwrap();
    let _kernel = cuda.load_kernel(&art, &CudaCompileOptions::default()).expect("NVRTC compile");
    let entry = std::fs::read_dir(dir.path())
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().and_then(|x| x.to_str()) == Some("axcc"))
        .expect("the cubin cache holds the compiled kernel");
    let raw = std::fs::read(&entry).unwrap();
    // Cache entry: 4 magic bytes, u64 payload length, payload (the cubin), 8 checksum bytes.
    let len = u64::from_le_bytes(raw[4..12].try_into().unwrap()) as usize;
    let cubin = dir.path().join("vload4_u32.cubin");
    std::fs::write(&cubin, &raw[12..12 + len]).unwrap();
    let out = std::process::Command::new("cuobjdump")
        .arg("-sass")
        .arg(&cubin)
        .output()
        .expect("cuobjdump must be installed (CUDA toolkit)");
    let sass = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "cuobjdump failed: {}", String::from_utf8_lossy(&out.stderr));
    assert!(sass.contains("LDG.E.128"), "the vload4 kernel must contain LDG.E.128; SASS:\n{sass}");
}

// ── AT-3084: vload4 differential ────────────────────────────────────────────

#[test]
#[ignore]
fn at_3084_vload4_u32_i32_f32_match_cpu_on_both_backends() {
    let l = legs_or_return!("AT-3084");
    let n = 256usize; // vectors = threads
    let (u, i, f) = vload_inputs(n, 3084);
    let src = fixture("cu_vload4.axc");
    let grid = [(n / 64) as u32, 1, 1];

    let run = |kernel: &str, input: Vec<u8>| {
        run_both(&l, &Case { src: &src, kernel, grid, inputs: vec![input, vec![]], outputs: vec![0, n * 5 * 4], scalars: vec![] })
    };
    // u32: out[5g + k] = src[4g + k] (k < 4), out[5g + 4] = src[4g + 1].
    let want_u: Vec<u32> = (0..n).flat_map(|g| [u[4 * g], u[4 * g + 1], u[4 * g + 2], u[4 * g + 3], u[4 * g + 1]]).collect();
    check_exact_u32("vload4_u32", &run("vload4_u32", bytes_u32(&u)), 1, &want_u);
    let want_i: Vec<u32> = (0..n).flat_map(|g| [i[4 * g], i[4 * g + 1], i[4 * g + 2], i[4 * g + 3], i[4 * g + 1]]).map(|x| x as u32).collect();
    check_exact_u32("vload4_i32", &run("vload4_i32", bytes_i32(&i)), 1, &want_i);
    let want_f: Vec<u32> = (0..n).flat_map(|g| [f[4 * g], f[4 * g + 1], f[4 * g + 2], f[4 * g + 3], f[4 * g + 1]]).map(f32::to_bits).collect();
    check_exact_u32("vload4_f32", &run("vload4_f32", bytes_f32(&f)), 1, &want_f);
}

#[test]
#[ignore]
fn at_3084_vload4_read_write_buffer_with_scalar_accesses() {
    let l = legs_or_return!("AT-3084 rw");
    let n = 256usize;
    let (_, _, f) = vload_inputs(n, 30841);
    // Each thread reads its vector, rewrites the four elements doubled and reversed with scalar
    // stores, and reads one back with a scalar load.
    let want_buf: Vec<u32> = (0..n).flat_map(|g| (0..4).map(move |j| (g, j))).map(|(g, j)| (f[4 * g + 3 - j] * 2.0).to_bits()).collect();
    let want_check: Vec<u32> = (0..n).map(|g| (f[4 * g] * 2.0).to_bits()).collect();
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_vload4.axc"),
            kernel: "vload4_rw_f32",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_f32(&f), vec![]],
            outputs: vec![n * 16, n * 4],
            scalars: vec![],
        },
    );
    check_exact_u32("vload4_rw_f32 buf", &out, 0, &want_buf);
    check_exact_u32("vload4_rw_f32 check", &out, 1, &want_check);
}

#[test]
#[ignore]
fn at_3084_vload4_without_the_zero_fill() {
    let l = legs_or_return!("AT-3084 nozero");
    let n = 256usize;
    let (u, _, _) = vload_inputs(n, 30842);
    let want: Vec<u32> = (0..n).map(|g| u[4 * g].wrapping_add(u[4 * g + 3])).collect();
    let out = run_both(
        &l,
        &Case {
            src: &fixture("cu_vload4.axc"),
            kernel: "vload4_nozero_u32",
            grid: [(n / 64) as u32, 1, 1],
            inputs: vec![bytes_u32(&u), vec![]],
            outputs: vec![0, n * 4],
            scalars: vec![],
        },
    );
    check_exact_u32("vload4_nozero_u32", &out, 1, &want);
}

// ── AT-3085: shuffle differential ───────────────────────────────────────────

/// Per thread: [shuffle(v, 5), shuffle(v, lanes[g]), xor 1, 2, 4, 8, 16] over 32-lane warps.
fn shuffle_model<T: Copy>(src: &[T], lanes: &[u32]) -> Vec<T> {
    let mut out = Vec::with_capacity(src.len() * 7);
    for g in 0..src.len() {
        let w = g / 32 * 32;
        let lane = g % 32;
        out.push(src[w + 5]);
        out.push(src[w + (lanes[g] as usize % 32)]);
        for m in [1usize, 2, 4, 8, 16] {
            out.push(src[w + (lane ^ m)]);
        }
    }
    out
}

#[test]
#[ignore]
fn at_3085_shuffle_u32_i32_f32_match_cpu_on_both_backends() {
    let l = legs_or_return!("AT-3085");
    let n = 256usize;
    let mut r = Rng::new(3085);
    let lanes: Vec<u32> = (0..n).map(|_| r.u32() % 32).collect();
    let u: Vec<u32> = (0..n).map(|_| r.u32()).collect();
    let i: Vec<i32> = (0..n).map(|_| r.i32()).collect();
    let f: Vec<f32> = (0..n).map(|_| r.f32(-1.0e6, 1.0e6)).collect();
    let src = fixture("cu_shuffle.axc");
    let grid = [(n / 64) as u32, 1, 1];
    let run = |kernel: &str, input: Vec<u8>| {
        run_both(&l, &Case { src: &src, kernel, grid, inputs: vec![input, bytes_u32(&lanes), vec![]], outputs: vec![0, 0, n * 7 * 4], scalars: vec![] })
    };
    check_exact_u32("shuffle_u32", &run("shuffle_u32", bytes_u32(&u)), 2, &shuffle_model(&u, &lanes));
    let wi: Vec<u32> = shuffle_model(&i, &lanes).into_iter().map(|x| x as u32).collect();
    check_exact_u32("shuffle_i32", &run("shuffle_i32", bytes_i32(&i)), 2, &wi);
    let wf: Vec<u32> = shuffle_model(&f, &lanes).into_iter().map(f32::to_bits).collect();
    check_exact_u32("shuffle_f32", &run("shuffle_f32", bytes_f32(&f)), 2, &wf);
}

// ── AT-3089 / AT-3090: the ports ────────────────────────────────────────────

/// Synthetic Q6_K weights: `m` rows of `k` columns. Returns (bytes, dequantised f64 weights
/// row-major). `d` is a finite f16 in [2^-10, 2^-4]; scales are random int8.
fn synth_q6k(m: usize, k: usize, r: &mut Rng) -> (Vec<u8>, Vec<f64>) {
    let nb = k / 256;
    let mut bytes = Vec::with_capacity(m * nb * 210);
    let mut deq = vec![0f64; m * k];
    for row in 0..m {
        for b in 0..nb {
            let ql: Vec<u8> = (0..128).map(|_| r.u32() as u8).collect();
            let qh: Vec<u8> = (0..64).map(|_| r.u32() as u8).collect();
            let sc: Vec<u8> = (0..16).map(|_| r.u32() as u8).collect();
            let d = half::f16::from_f32(r.f32(2f32.powi(-10), 2f32.powi(-4)));
            bytes.extend_from_slice(&ql);
            bytes.extend_from_slice(&qh);
            bytes.extend_from_slice(&sc);
            bytes.extend_from_slice(&d.to_bits().to_le_bytes());
            let d = f64::from(d.to_f32());
            for h in 0..2usize {
                for l in 0..32usize {
                    let is = l / 16;
                    let (a, bb, qhb) = (ql[64 * h + l], ql[64 * h + l + 32], qh[32 * h + l]);
                    let qv = [
                        i32::from((a & 15) | ((qhb & 3) << 4)) - 32,
                        i32::from((bb & 15) | (((qhb >> 2) & 3) << 4)) - 32,
                        i32::from((a >> 4) | (((qhb >> 4) & 3) << 4)) - 32,
                        i32::from((bb >> 4) | (((qhb >> 6) & 3) << 4)) - 32,
                    ];
                    let base = row * k + b * 256 + 128 * h + l;
                    for (t, q) in qv.iter().enumerate() {
                        deq[base + 32 * t] = d * f64::from(sc[8 * h + is + 2 * t] as i8) * f64::from(*q);
                    }
                }
            }
        }
    }
    (bytes, deq)
}

struct Pick {
    workgroup_x: i64,
    lr: i64,
}

/// Run one port on both backends and check it against the f64 oracle (normwise <= 1e-5) and the
/// two backends against each other per row (|a - b| <= 1e-5 * sum |w_k x_k|).
#[allow(clippy::too_many_arguments)] // one call per (port, shape, pick); a struct would only rename the arguments
fn port_case(l: &Legs, example_file: &str, kernel: &str, weights: Vec<u8>, deq: &[f64], m: usize, k: usize, pick: &Pick, seed: u64) {
    let mut r = Rng::new(seed);
    let x: Vec<f32> = (0..k).map(|_| r.f32(-1.0, 1.0)).collect();
    let y_ref: Vec<f64> = (0..m).map(|row| (0..k).map(|j| deq[row * k + j] * f64::from(x[j])).sum()).collect();
    let abs_dot: Vec<f64> = (0..m).map(|row| (0..k).map(|j| (deq[row * k + j] * f64::from(x[j])).abs()).sum()).collect();
    let mut holes = std::collections::BTreeMap::new();
    holes.insert("lr".to_owned(), pick.lr);
    holes.insert("tpb".to_owned(), pick.workgroup_x / pick.lr);
    let src = axc_driver::substitute_strategy_holes(&example(example_file), &holes);
    assert_eq!(weights.len() % 16, 0, "the weight binding is a multiple of 16 bytes");
    let words: Vec<u32> = weights.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let teams_per_block = (pick.workgroup_x / pick.lr) as usize;
    let groups = m.div_ceil(teams_per_block);
    let out = run_both(
        l,
        &Case {
            src: &src,
            kernel,
            grid: [groups as u32, 1, 1],
            inputs: vec![bytes_u32(&words), bytes_f32(&x), vec![]],
            outputs: vec![0, 0, m * 4],
            scalars: vec![("m", (m as u32).to_le_bytes().to_vec()), ("k", (k as u32).to_le_bytes().to_vec())],
        },
    );
    let (yc, yv) = (f32s(&out.cuda[2]), f32s(&out.vk[2]));
    let norm = |y: &[f32]| -> f64 {
        let num: f64 = y.iter().zip(&y_ref).map(|(a, b)| (f64::from(*a) - b).powi(2)).sum::<f64>().sqrt();
        let den: f64 = y_ref.iter().map(|b| b * b).sum::<f64>().sqrt();
        num / den
    };
    let (nc, nv) = (norm(&yc), norm(&yv));
    eprintln!("{kernel} {m}x{k} wg={} lr={}: normwise error CUDA {nc:.3e}, Vulkan {nv:.3e}", pick.workgroup_x, pick.lr);
    assert!(nc <= 1e-5, "{kernel}: CUDA normwise error {nc} must be <= 1e-5");
    assert!(nv <= 1e-5, "{kernel}: Vulkan normwise error {nv} must be <= 1e-5");
    for row in 0..m {
        let bound = 1e-5 * abs_dot[row];
        assert!(
            (f64::from(yc[row]) - f64::from(yv[row])).abs() <= bound,
            "{kernel} row {row}: CUDA {} vs Vulkan {} (bound {bound})",
            yc[row],
            yv[row]
        );
    }
}

fn q4_port(l: &Legs, m: usize, k: usize, pick: Pick) {
    let mut r = Rng::new(4000 + m as u64);
    let (words, deq) = synth_q4k(m, k, &mut r);
    port_case(l, "q4k_matvec_v32.axc", "q4k_matvec_v32", words.iter().flat_map(|w| w.to_le_bytes()).collect(), &deq, m, k, &pick, 41 + m as u64);
}

fn q6_port(l: &Legs, m: usize, k: usize, pick: Pick) {
    let mut r = Rng::new(6000 + m as u64);
    let (bytes, deq) = synth_q6k(m, k, &mut r);
    port_case(l, "q6k_matvec_v14.axc", "q6k_matvec_v14", bytes, &deq, m, k, &pick, 61 + m as u64);
}

#[test]
#[ignore]
fn at_3089_q4k_matvec_v32_12288x4096() {
    let l = legs_or_return!("AT-3089 12288x4096");
    q4_port(&l, 12288, 4096, Pick { workgroup_x: 256, lr: 256 });
}

#[test]
#[ignore]
fn at_3089_q4k_matvec_v32_4096x4096() {
    let l = legs_or_return!("AT-3089 4096x4096");
    q4_port(&l, 4096, 4096, Pick { workgroup_x: 256, lr: 256 });
}

/// The strategy picks of the E0 experiment (`results/picks_x32.txt`) for q4_v32.
#[test]
#[ignore]
fn at_3089_q4k_matvec_v32_picks() {
    let l = legs_or_return!("AT-3089 picks");
    q4_port(&l, 1024, 4096, Pick { workgroup_x: 160, lr: 160 });
    q4_port(&l, 1024, 4096, Pick { workgroup_x: 256, lr: 256 });
    q4_port(&l, 1000, 4096, Pick { workgroup_x: 128, lr: 32 }); // several rows per block, M not a multiple of the block's rows
    q4_port(&l, 100, 4608, Pick { workgroup_x: 512, lr: 256 }); // two rows per block; K = 4608: 18 blocks, rows straddle warps
}

#[test]
#[ignore]
fn at_3090_q6k_matvec_v14_4096x12288() {
    let l = legs_or_return!("AT-3090 4096x12288");
    q6_port(&l, 4096, 12288, Pick { workgroup_x: 384, lr: 384 });
}

#[test]
#[ignore]
fn at_3090_q6k_matvec_v14_1024x4096() {
    let l = legs_or_return!("AT-3090 1024x4096");
    q6_port(&l, 1024, 4096, Pick { workgroup_x: 256, lr: 256 });
}

/// The strategy picks of the E0 experiment for q6_v14, including `lr256 bd512`.
#[test]
#[ignore]
fn at_3090_q6k_matvec_v14_picks() {
    let l = legs_or_return!("AT-3090 picks");
    q6_port(&l, 1000, 4096, Pick { workgroup_x: 512, lr: 256 });
    q6_port(&l, 256, 6144, Pick { workgroup_x: 160, lr: 160 });
    q6_port(&l, 100, 2048, Pick { workgroup_x: 64, lr: 32 });
}

// ── AT-3131: the R5 H5 candidate (examples/r5/q6k_matvec_v14_fs.axc) ───────────────────────
//
// The static half of AT-3131 (LDG width histogram, LDL/STL at the three Q6 picks) is in
// `crates/axc-runtime-cuda/examples/r5_static.rs` under `AXC_ENABLE_R5_STATIC_TESTS`. This half runs the
// candidate and the current Q6 port on the same inputs: bit-identical on CUDA, within §9 of the port on Vulkan.

const H5_FILE: &str = "r5/q6k_matvec_v14_fs.axc";

fn h5_case(l: &Legs, m: usize, k: usize, pick: Pick) {
    let mut r = Rng::new(6000 + m as u64);
    let (bytes, deq) = synth_q6k(m, k, &mut r);
    let mut rx = Rng::new(61 + m as u64);
    let x: Vec<f32> = (0..k).map(|_| rx.f32(-1.0, 1.0)).collect();
    let abs_dot: Vec<f64> = (0..m).map(|row| (0..k).map(|j| (deq[row * k + j] * f64::from(x[j])).abs()).sum()).collect();
    let y_ref: Vec<f64> = (0..m).map(|row| (0..k).map(|j| deq[row * k + j] * f64::from(x[j])).sum()).collect();
    let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    let tpb: i64 = pick.workgroup_x / pick.lr;
    let run = |file: &str| -> Both {
        let src = port_source(file, pick.lr, tpb);
        run_both(
            l,
            &Case {
                src: &src,
                kernel: "q6k_matvec_v14",
                grid: [m.div_ceil(tpb as usize) as u32, 1, 1],
                inputs: vec![bytes_u32(&words), bytes_f32(&x), vec![]],
                outputs: vec![0, 0, m * 4],
                scalars: vec![("m", (m as u32).to_le_bytes().to_vec()), ("k", (k as u32).to_le_bytes().to_vec())],
            },
        )
    };
    let (port, h5) = (run("q6k_matvec_v14.axc"), run(H5_FILE));
    assert!(port.cuda[2].iter().any(|b| *b != 0), "the port's CUDA output is all zero bytes: the comparison would be vacuous");
    assert!(port.cuda[2] == h5.cuda[2], "H5 {m}x{k} wg={} lr={}: y on CUDA is not bit-identical to the current port's", pick.workgroup_x, pick.lr);
    let (yp, yh) = (f32s(&port.vk[2]), f32s(&h5.vk[2]));
    for row in 0..m {
        assert!((f64::from(yp[row]) - f64::from(yh[row])).abs() <= 1e-5 * abs_dot[row], "H5 Vulkan row {row}: {} vs port {}", yh[row], yp[row]);
    }
    let num: f64 = yh.iter().zip(&y_ref).map(|(a, b)| (f64::from(*a) - b).powi(2)).sum::<f64>().sqrt();
    let den: f64 = y_ref.iter().map(|b| b * b).sum::<f64>().sqrt();
    assert!(num / den <= 1e-5, "H5 Vulkan normwise error {}", num / den);
}

#[test]
#[ignore]
fn at_3131_h5_matches_the_q6_port_on_at_3090_shapes_and_picks() {
    let l = legs_or_return!("AT-3131 shapes");
    h5_case(&l, 4096, 12288, Pick { workgroup_x: 384, lr: 384 });
    h5_case(&l, 1024, 4096, Pick { workgroup_x: 256, lr: 256 });
    h5_case(&l, 1000, 4096, Pick { workgroup_x: 512, lr: 256 });
    h5_case(&l, 256, 6144, Pick { workgroup_x: 160, lr: 160 });
    h5_case(&l, 100, 2048, Pick { workgroup_x: 64, lr: 32 });
    h5_case(&l, 1001, 4096, Pick { workgroup_x: 512, lr: 256 }); // odd M, valid K, two rows per workgroup
    println!("AT-3131 ran: H5 equals the port on CUDA (bit-identical) and on Vulkan (within section 9), 6 shapes/picks");
}

#[test]
#[ignore]
fn at_3131_h5_keeps_the_problem_size_guards() {
    let l = legs_or_return!("AT-3131 guards");
    guard_invalid_k(&l, H5_FILE, "q6k_matvec_v14", 2304, 64, 256, 1, 1024);
    guard_invalid_k(&l, H5_FILE, "q6k_matvec_v14", 2304, 1001, 32, 2, 1024);
    let out = run_both(&l, &m0_case(H5_FILE, "q6k_matvec_v14", 4096, Q6_BLOCK_ROW_BYTES_K4096, 256, 1));
    for (backend, y) in [("CUDA", &out.cuda[2]), ("Vulkan", &out.vk[2])] {
        assert!(y.iter().all(|b| *b == CANARY), "H5 M=0 {backend}: y was written");
    }
    println!("AT-3131 ran: H5 invalid-K (NaN, canary), partial last workgroup and M=0 on both backends");
}

/// Host-only: the candidate keeps the port's ABI and really is a different source (not vacuous).
#[test]
fn at_3131_h5_has_the_ports_abi_and_a_different_cuda_text() {
    let compile = |file: &str| compile_source_cuda(&port_source(file, 256, 1), Some("q6k_matvec_v14"), &CudaCodegenOptions::default()).unwrap_or_else(|e| panic!("{file}: {e}"));
    let (port, h5) = (compile("q6k_matvec_v14.axc"), compile(H5_FILE));
    assert_eq!(port.meta.entry_point, h5.meta.entry_point);
    assert_eq!(port.meta.param_order, h5.meta.param_order);
    // The binding plan without its source spans.
    let plan = |a: &axc_codegen_cuda::CudaKernelArtifact| -> String {
        let b = &a.meta.binding_plan;
        let bufs: Vec<String> = b.buffers.iter().map(|x| format!("{}:{:?}:{}:{}", x.name, x.ty, x.position, x.buffer_position)).collect();
        let sc: Vec<String> = b.scalars.iter().map(|x| format!("{}:{:?}:{}:{}", x.name, x.ty, x.offset, x.position)).collect();
        format!("{bufs:?} {sc:?} {}", b.push_constant_total_bytes)
    };
    assert_eq!(plan(&port), plan(&h5));
    assert_ne!(port.source, h5.source);
    assert!(!h5.source.contains("l0_win") && !h5.source.contains("win["), "the dynamically indexed `win` must be gone");
}

// ── AT-3090b: the §8.5 problem-size guards of the ports ────────────────────────────────────

const CANARY: u8 = 0xA5;
const CANARY_BYTES: usize = 256;

fn port_source(file: &str, lr: i64, tpb: i64) -> String {
    let mut holes = std::collections::BTreeMap::new();
    holes.insert("lr".to_owned(), lr);
    holes.insert("tpb".to_owned(), tpb);
    axc_driver::substitute_strategy_holes(&example(file), &holes)
}

/// Run a port on both backends with an INVALID `k` and `y` of `m` rows plus a 256-byte canary tail.
/// Every live row must be NaN (`is_nan`, not a bit pattern: the payload may be canonicalised) and the
/// canary untouched. `grid` is the real `ceil(m / tpb)` grid.
#[allow(clippy::too_many_arguments)] // one call per (port, K, M, geometry); a struct would only rename the arguments
fn guard_invalid_k(l: &Legs, file: &str, kernel: &str, k: usize, m: usize, lr: i64, tpb: i64, w_len: usize) {
    let src = port_source(file, lr, tpb);
    let x = vec![0.5f32; k];
    let mut y_in = vec![0u8; m * 4];
    y_in.extend(std::iter::repeat_n(CANARY, CANARY_BYTES));
    let grid = [m.div_ceil(tpb as usize) as u32, 1, 1];
    let out = run_both(
        l,
        &Case {
            src: &src,
            kernel,
            grid,
            inputs: vec![vec![0u8; w_len], bytes_f32(&x), y_in.clone()],
            outputs: vec![0, 0, y_in.len()],
            scalars: vec![("m", (m as u32).to_le_bytes().to_vec()), ("k", (k as u32).to_le_bytes().to_vec())],
        },
    );
    for (backend, y) in [("CUDA", &out.cuda[2]), ("Vulkan", &out.vk[2])] {
        let rows = f32s(&y[..m * 4]);
        let bad: Vec<usize> = rows.iter().enumerate().filter(|(_, v)| !v.is_nan()).map(|(i, _)| i).take(5).collect();
        assert!(bad.is_empty(), "{kernel} K={k} M={m} {backend}: rows {bad:?} are not NaN (K is not valid, every live row must be)");
        assert!(y[m * 4..].iter().all(|b| *b == CANARY), "{kernel} K={k} M={m} {backend}: the canary tail was written");
    }
}

/// `m = 0` with exactly ONE workgroup dispatched explicitly (a computed grid would be 0 workgroups,
/// a no-op on Vulkan and refused by CUDA's `dispatch`), a valid `k`, minimal NON-ZERO buffers.
fn m0_case(file: &str, kernel: &str, k: usize, w_len: usize, lr: i64, tpb: i64) -> Case<'static> {
    let src: &'static str = Box::leak(port_source(file, lr, tpb).into_boxed_str());
    Case {
        src,
        kernel: Box::leak(kernel.to_owned().into_boxed_str()),
        grid: [1, 1, 1],
        inputs: vec![vec![0u8; w_len], bytes_f32(&vec![0.5f32; k]), vec![CANARY; CANARY_BYTES]],
        outputs: vec![0, 0, CANARY_BYTES],
        scalars: vec![("m", 0u32.to_le_bytes().to_vec()), ("k", (k as u32).to_le_bytes().to_vec())],
    }
}

const Q4_BLOCK_ROW_BYTES_K4352: usize = 17 * 144; // one row of 17 Q4_K blocks
const Q6_BLOCK_ROW_BYTES_K4096: usize = 16 * 210; // one row of 16 Q6_K blocks

#[test]
#[ignore]
fn at_3090b_wrong_k_is_all_nan_and_valid_k_still_matches_the_oracle() {
    let l = legs_or_return!("AT-3090b K");
    // Invalid K: q4 at 4224 (16.5 blocks), q6 at 2304 (9 blocks, 1890-byte rows).
    guard_invalid_k(&l, "q4k_matvec_v32.axc", "q4k_matvec_v32", 4224, 64, 256, 1, 144);
    guard_invalid_k(&l, "q6k_matvec_v14.axc", "q6k_matvec_v14", 2304, 64, 256, 1, 1024);
    // Partial last workgroup: M = 1001 with TPB = 2 (the last workgroup has one live team).
    guard_invalid_k(&l, "q4k_matvec_v32.axc", "q4k_matvec_v32", 4224, 1001, 32, 2, 144);
    guard_invalid_k(&l, "q6k_matvec_v14.axc", "q6k_matvec_v14", 2304, 1001, 32, 2, 1024);
    // Positive controls: the nearest valid K, checked against the f64 oracle and across backends.
    q4_port(&l, 100, 4352, Pick { workgroup_x: 256, lr: 256 });
    q6_port(&l, 100, 4096, Pick { workgroup_x: 256, lr: 256 });
}

#[test]
#[ignore]
fn at_3090b_m0_dispatches_one_workgroup_without_touching_y_on_both_backends() {
    let l = legs_or_return!("AT-3090b M0");
    for (file, kernel, k, w_len) in [
        ("q4k_matvec_v32.axc", "q4k_matvec_v32", 4352usize, Q4_BLOCK_ROW_BYTES_K4352),
        ("q6k_matvec_v14.axc", "q6k_matvec_v14", 4096usize, Q6_BLOCK_ROW_BYTES_K4096),
    ] {
        let out = run_both(&l, &m0_case(file, kernel, k, w_len, 256, 1));
        for (backend, y) in [("CUDA", &out.cuda[2]), ("Vulkan", &out.vk[2])] {
            assert!(y.iter().all(|b| *b == CANARY), "{kernel} M=0 {backend}: y was written");
        }
    }
}

/// The CUDA-only half of the M = 0 case, the unit that runs under `compute-sanitizer`. Gated by
/// `AXC_CU2_CHILD=3090b` so that a plain `--ignored` run does not execute it outside the sanitizer.
#[test]
#[ignore]
fn at_3090b_m0_child() {
    if std::env::var("AXC_CU2_CHILD").as_deref() != Ok("3090b") {
        return;
    }
    set_process_alloc_cap(CASE_CAP);
    let cuda = CudaContext::new(CudaContextOptions::default()).expect("CUDA must initialise");
    for (file, kernel, k, w_len) in [
        ("q4k_matvec_v32.axc", "q4k_matvec_v32", 4352usize, Q4_BLOCK_ROW_BYTES_K4352),
        ("q6k_matvec_v14.axc", "q6k_matvec_v14", 4096usize, Q6_BLOCK_ROW_BYTES_K4096),
    ] {
        let c = m0_case(file, kernel, k, w_len, 256, 1);
        let art = compile_source_cuda(c.src, Some(c.kernel), &CudaCodegenOptions::default()).unwrap();
        let mut push = vec![0u8; art.meta.binding_plan.push_constant_total_bytes as usize];
        for (name, bytes) in &c.scalars {
            let sc = art.meta.binding_plan.scalars.iter().find(|s| s.name == *name).unwrap();
            push[sc.offset as usize..sc.offset as usize + bytes.len()].copy_from_slice(bytes);
        }
        let ker = cuda.load_kernel(&art, &CudaCompileOptions::default()).unwrap();
        let inputs: Vec<&[u8]> = c.inputs.iter().map(|v| v.as_slice()).collect();
        let outs: Vec<u64> = c.outputs.iter().map(|&n| n as u64).collect();
        let r = cuda.dispatch_once(&ker, c.grid, &inputs, &outs, &push).expect("the M = 0 dispatch completes");
        assert!(r[2].iter().all(|b| *b == CANARY), "{kernel}: y was written");
    }
    println!("AT-3090b M=0 executed");
}

/// Parent of the M = 0 sanitizer run: the same child under `compute-sanitizer --tool memcheck`,
/// which must report 0 errors. Without the guard, `row = m - 1` wraps and the loads go out of bounds.
/// A missing `compute-sanitizer` FAILS this test (it is the point of the test).
#[test]
#[ignore]
fn at_3090b_m0_under_compute_sanitizer() {
    if !env_is_1("AXC_ENABLE_CUDA_TESTS") {
        eprintln!("AT-3090b sanitizer: AXC_ENABLE_CUDA_TESTS != 1; skipping");
        return;
    }
    let path = format!("{}:/usr/local/cuda/bin", std::env::var("PATH").unwrap_or_default());
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new("compute-sanitizer")
        .args(["--tool", "memcheck", "--error-exitcode", "1"])
        .arg(&exe)
        .args(["at_3090b_m0_child", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env("PATH", path)
        .env("AXC_CU2_CHILD", "3090b")
        .output()
        .expect("compute-sanitizer must be installed (it is on PATH or in /usr/local/cuda/bin); this test fails instead of skipping");
    let all = format!("{}\n{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(out.status.success(), "compute-sanitizer reported errors:\n{all}");
    assert!(all.contains("ERROR SUMMARY: 0 errors"), "{all}");
    assert!(all.contains("AT-3090b M=0 executed"), "the child test did not run:\n{all}");
}

/// Host checks in the harness path: the typed errors for the two invalid column counts.
#[test]
fn at_3090b_host_checks_refuse_the_invalid_k() {
    use axc_driver::q6k_oracle::{check_q4_k, check_q6_row_alignment, Q4KColumns};
    assert_eq!(check_q4_k(4224), Err(Q4KColumns { k: 4224 }));
    assert!(check_q4_k(4352).is_ok());
    assert!(check_q6_row_alignment(2304).is_err());
    assert!(check_q6_row_alignment(4096).is_ok());
    // The harness entry takes both checks before it allocates anything.
    assert!(axc_driver::q6k_oracle::check_matvec_problem(axc_driver::q6k_oracle::MatvecPort::Q4K, 4224).is_err());
    assert!(axc_driver::q6k_oracle::check_matvec_problem(axc_driver::q6k_oracle::MatvecPort::Q6K, 2304).is_err());
    assert!(axc_driver::q6k_oracle::check_matvec_problem(axc_driver::q6k_oracle::MatvecPort::Q4K, 4352).is_ok());
    assert!(axc_driver::q6k_oracle::check_matvec_problem(axc_driver::q6k_oracle::MatvecPort::Q6K, 4096).is_ok());
}

/// AT-3087b, CUDA leg (CU2 fix W2): the vector-buffer length rule of the Vulkan runtime holds on
/// CUDA too. A 20-byte `vload4` input is `VectorBindingLengthNotMultipleOf16` on `dispatch_once`
/// BEFORE the allocation is rounded up to 16 bytes; a 32-byte input is the positive control.
#[test]
#[ignore]
fn at_3087b_cuda_refuses_a_20_byte_vector_buffer() {
    let l = legs_or_return!("AT-3087b CUDA");
    let src = "@kernel @workgroup(2, 1, 1) fn vl_small(src: readonly_buffer[u32], out: buffer[u32]) -> void { \
        array a: array[u32, 4]; let g: u32 = gid(0u32); \
        for z in range(0u32, 4u32) { a[z] = 0u32; } \
        vload4(a, 0u32, src, g); \
        for z in range(0u32, 4u32) { out[g * 4u32 + z] = a[z]; } \
        return; }";
    let art = compile_source_cuda(src, Some("vl_small"), &CudaCodegenOptions::default()).expect("compiles for CUDA");
    assert_eq!(art.meta.vector_buffers, vec![0]);
    let kernel = l.cuda.load_kernel(&art, &CudaCompileOptions::default()).expect("loads");
    let twenty = vec![1u8; 20];
    let thirty_two = vec![1u8; 32];
    let r = l.cuda.dispatch_once(&kernel, [1, 1, 1], &[&twenty, &[]], &[0, 32], &[]);
    match r {
        Err(axc_driver::cuda_runtime::CudaError::VectorBindingLengthNotMultipleOf16 { binding: 0, len: 20 }) => {}
        other => panic!("expected VectorBindingLengthNotMultipleOf16 {{ binding: 0, len: 20 }}, got {other:?}"),
    }
    // The output size counts too: max(input, output) = 20 is refused even with an empty input.
    let r = l.cuda.dispatch_once(&kernel, [1, 1, 1], &[&[], &[]], &[20, 32], &[]);
    assert!(
        matches!(r, Err(axc_driver::cuda_runtime::CudaError::VectorBindingLengthNotMultipleOf16 { binding: 0, len: 20 })),
        "{r:?}"
    );
    let ok = l.cuda.dispatch_once(&kernel, [1, 1, 1], &[&thirty_two, &[]], &[0, 32], &[]).expect("a 32-byte input is accepted");
    assert_eq!(ok[1].len(), 32);
}

// ── E1 / AT-3155: `@hoist_index_base` on the Q4 port (annotated vs un-annotated, the checked build, the edge
// cases, the refusal on the device) ──────────────────────────────────────────────────────────────────────

/// The Q4 example without its `@hoist_index_base` line (the twin of `strip_hoist_line` in `r5_static.rs`; the examples are a
/// different crate): R5's un-annotated port (`q4_port_source()` of `r5_static`).
fn q4_plain_source(lr: i64, tpb: i64) -> String {
    let text = example("q4k_matvec_v32.axc");
    let n = text.lines().filter(|l| l.trim_start().starts_with("@hoist_index_base(")).count();
    assert_eq!(n, 1, "the example must carry exactly one annotation line");
    let stripped: String = text.split_inclusive('\n').filter(|l| !l.trim_start().starts_with("@hoist_index_base(")).collect();
    let mut holes = std::collections::BTreeMap::new();
    holes.insert("lr".to_owned(), lr);
    holes.insert("tpb".to_owned(), tpb);
    axc_driver::substitute_strategy_holes(&stripped, &holes)
}

fn checked_opts() -> CudaCodegenOptions {
    CudaCodegenOptions { check_index_wrap: true, ..CudaCodegenOptions::default() }
}

/// One CUDA launch of the Q4 kernel built from `src` with `opts`. Returns the `y` bytes and the `.cu` text.
#[allow(clippy::too_many_arguments)] // one call per (shape, pick, build)
fn q4_cuda_run(l: &Legs, src: &str, opts: &CudaCodegenOptions, w: &[u8], x: &[f32], m: usize, k: usize, tpb: usize, y_init: &[u8], grid: Option<u32>) -> (Vec<u8>, String) {
    let art = compile_source_cuda(src, Some("q4k_matvec_v32"), opts).unwrap_or_else(|e| panic!("must compile for CUDA: {e}"));
    let mut push = vec![0u8; art.meta.binding_plan.push_constant_total_bytes as usize];
    for (name, v) in [("m", m as u32), ("k", k as u32)] {
        let s = art.meta.binding_plan.scalars.iter().find(|s| s.name == name).unwrap();
        push[s.offset as usize..s.offset as usize + 4].copy_from_slice(&v.to_le_bytes());
    }
    let kernel = l.cuda.load_kernel(&art, &CudaCompileOptions::default()).unwrap_or_else(|e| panic!("CUDA load failed: {e}"));
    let xb = bytes_f32(x);
    let inputs: Vec<&[u8]> = vec![w, xb.as_slice(), y_init];
    let outs: Vec<u64> = vec![0, 0, y_init.len() as u64];
    let groups = grid.unwrap_or_else(|| m.div_ceil(tpb) as u32);
    let all = l.cuda.dispatch_once(&kernel, [groups, 1, 1], &inputs, &outs, &push).unwrap_or_else(|e| panic!("CUDA dispatch failed: {e}"));
    (all[2].clone(), art.source)
}

fn count(hay: &str, needle: &str) -> usize {
    hay.matches(needle).count()
}

/// AT-3155 (a) and (b) on one shape and pick: annotated against un-annotated, then the checked annotated build.
fn e1_case(l: &Legs, w: &[u8], x: &[f32], m: usize, k: usize, lr: i64, tpb: i64) {
    let mut holes = std::collections::BTreeMap::new();
    holes.insert("lr".to_owned(), lr);
    holes.insert("tpb".to_owned(), tpb);
    let annotated = axc_driver::substitute_strategy_holes(&example("q4k_matvec_v32.axc"), &holes);
    let plain = q4_plain_source(lr, tpb);
    let y_init = vec![0u8; m * 4];
    let (y_plain, cu_plain) = q4_cuda_run(l, &plain, &CudaCodegenOptions::default(), w, x, m, k, tpb as usize, &y_init, None);
    let (y_ann, cu_ann) = q4_cuda_run(l, &annotated, &CudaCodegenOptions::default(), w, x, m, k, tpb as usize, &y_init, None);
    let what = format!("{m}x{k} lr={lr} tpb={tpb}");
    // (a) bit-identical y; anti-vacuity: y is not all zero and the two `.cu` texts differ.
    assert!(y_ann == y_plain, "{what}: the annotated build's y is not bit-identical to the un-annotated build's");
    assert!(y_plain.iter().any(|b| *b != 0), "{what}: y is all zero (vacuous)");
    assert_ne!(cu_ann, cu_plain, "{what}: the `.cu` texts must differ");
    assert!(cu_ann.contains("axc_ib0[") && !cu_plain.contains("axc_ib"));
    // (b) the checked annotated build: no launch fails, y bit-identical, exactly two call sites.
    let (y_chk, cu_chk) = q4_cuda_run(l, &annotated, &checked_opts(), w, x, m, k, tpb as usize, &y_init, None);
    assert!(y_chk == y_plain, "{what}: the checked build's y is not bit-identical");
    assert_eq!(count(&cu_chk, "[axc_ib_chk("), 2, "{what}: call sites of axc_ib_chk");
    assert_eq!(count(&cu_chk, ", 0u)]"), 1);
    assert_eq!(count(&cu_chk, ", 1u)]"), 1);
    assert_eq!(count(&cu_chk, "const unsigned long long axc_ib_bound0 ="), 1);
}

#[test]
#[ignore]
fn e1_q4_differential() {
    let l = legs_or_return!("AT-3155 (a)(b)");
    // (m, k): the shapes AT-3089 uses plus the engine's four Q4 shapes (1024x4096 appears in both).
    let shapes = [(1024usize, 4096usize), (4096, 4096), (12288, 4096), (4096, 12288), (1000, 4096), (100, 4608)];
    for (m, k) in shapes {
        let mut r = Rng::new(5500 + m as u64 + k as u64);
        let (words, _deq) = synth_q4k(m, k, &mut r);
        let w: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
        drop(words);
        let x: Vec<f32> = (0..k).map(|_| r.f32(-1.0, 1.0)).collect();
        for (lr, tpb) in [(256i64, 1i64), (160, 1), (32, 2)] {
            e1_case(&l, &w, &x, m, k, lr, tpb);
        }
    }
}

/// AT-3155 (e): the annotated example passes `port_case`: the f64 oracle and the CUDA-versus-Vulkan bound (on Vulkan the
/// annotation is inert).
#[test]
#[ignore]
fn e1_q4_port_case_oracle_and_vulkan_bound() {
    let l = legs_or_return!("AT-3155 (e)");
    q4_port(&l, 1024, 4096, Pick { workgroup_x: 256, lr: 256 });
    q4_port(&l, 1000, 4096, Pick { workgroup_x: 128, lr: 32 });
}

/// AT-3155 (c), invalid K: the NaN fill is bit-identical to the un-annotated kernel's, unchecked and checked, and the launch
/// check passes (the bound is `m * 9 * 16`); no rewritten read executes.
#[test]
#[ignore]
fn e1_q4_invalid_k_is_the_same_nan_fill() {
    let l = legs_or_return!("AT-3155 (c) invalid K");
    let (m, k, lr, tpb) = (300usize, 4224usize, 256i64, 1i64);
    let mut holes = std::collections::BTreeMap::new();
    holes.insert("lr".to_owned(), lr);
    holes.insert("tpb".to_owned(), tpb);
    let annotated = axc_driver::substitute_strategy_holes(&example("q4k_matvec_v32.axc"), &holes);
    let plain = q4_plain_source(lr, tpb);
    let w = vec![0u8; 144];
    let x = vec![0.5f32; k];
    let y_init = vec![0u8; m * 4];
    let (y_plain, _) = q4_cuda_run(&l, &plain, &CudaCodegenOptions::default(), &w, &x, m, k, 1, &y_init, None);
    assert!(f32s(&y_plain).iter().all(|v| v.is_nan()), "every live row is NaN");
    println!("AT-3155 (c): invalid-K NaN bit pattern {:#010x}", u32s(&y_plain)[0]);
    for opts in [CudaCodegenOptions::default(), checked_opts()] {
        let (y, _) = q4_cuda_run(&l, &annotated, &opts, &w, &x, m, k, 1, &y_init, None);
        assert!(y == y_plain, "the annotated kernel's invalid-K fill is not bit-identical (check_index_wrap = {})", opts.check_index_wrap);
    }
}

/// AT-3155 (c), M = 0: one block, a sentinel `y`, nothing written, unchecked and checked. It is the last E1 launch test of
/// this file and runs in its own context (`legs` creates one per test), as R5's AT-3143 (b) does.
#[test]
#[ignore]
fn e1_q4_m0_writes_nothing() {
    let l = legs_or_return!("AT-3155 (c) M=0");
    let (k, lr, tpb) = (4352usize, 256i64, 1i64);
    let mut holes = std::collections::BTreeMap::new();
    holes.insert("lr".to_owned(), lr);
    holes.insert("tpb".to_owned(), tpb);
    let annotated = axc_driver::substitute_strategy_holes(&example("q4k_matvec_v32.axc"), &holes);
    let w = vec![0u8; Q4_BLOCK_ROW_BYTES_K4352];
    let x = vec![0.5f32; k];
    let y_init = vec![CANARY; CANARY_BYTES];
    for opts in [CudaCodegenOptions::default(), checked_opts()] {
        let (y, _) = q4_cuda_run(&l, &annotated, &opts, &w, &x, 0, k, 1, &y_init, Some(1));
        assert!(y.iter().all(|b| *b == CANARY), "M = 0 wrote y (check_index_wrap = {})", opts.check_index_wrap);
    }
}

/// AT-3155 (d): a refused launch touches nothing (r3, A1). lr256 / tpb1, one block, `m = floor(2^32 / (9 * 16)) + 1`.
#[test]
#[ignore]
fn e1_q4_refusal_on_the_device_launches_nothing_and_leaves_the_stream_usable() {
    use axc_driver::cuda_runtime::{CudaError, IndexBaseRefusal};
    let l = legs_or_return!("AT-3155 (d)");
    let (k, lr, tpb) = (4096usize, 256i64, 1i64);
    let mut holes = std::collections::BTreeMap::new();
    holes.insert("lr".to_owned(), lr);
    holes.insert("tpb".to_owned(), tpb);
    let annotated = axc_driver::substitute_strategy_holes(&example("q4k_matvec_v32.axc"), &holes);
    let plain = q4_plain_source(lr, tpb);
    // One row of valid Q4_K blocks with non-zero scales: 16 blocks, 144 vectors, 2,304 bytes.
    let mut r = Rng::new(3155);
    let (words, _) = synth_q4k(1, k, &mut r);
    let w: Vec<u8> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    assert_eq!(w.len(), 2304);
    let x = vec![1.0f32; k];

    let art = compile_source_cuda(&annotated, Some("q4k_matvec_v32"), &CudaCodegenOptions::default()).unwrap();
    let kernel = l.cuda.load_kernel(&art, &CudaCompileOptions::default()).unwrap();
    let (wb, xb, yb) = (l.cuda.alloc(w.len() as u64).unwrap(), l.cuda.alloc((k * 4) as u64).unwrap(), l.cuda.alloc(16).unwrap());
    let bound = kernel.bind(&[BufferRange::whole(&wb), BufferRange::whole(&xb), BufferRange::whole(&yb)]).unwrap();
    let push = |m: u32| -> Vec<u8> {
        let mut p = vec![0u8; art.meta.binding_plan.push_constant_total_bytes as usize];
        for (name, v) in [("m", m), ("k", k as u32)] {
            let s = art.meta.binding_plan.scalars.iter().find(|s| s.name == name).unwrap();
            p[s.offset as usize..s.offset as usize + 4].copy_from_slice(&v.to_le_bytes());
        }
        p
    };
    let mut s = l.cuda.command_stream().unwrap();
    s.write(&wb, 0, &w).unwrap();
    s.write(&xb, 0, &bytes_f32(&x)).unwrap();
    s.write(&yb, 0, &[CANARY; 16]).unwrap();
    s.submit_and_wait().unwrap();

    let m_over: u32 = ((1u64 << 32) / (9 * 16)) as u32 + 1;
    assert_eq!(m_over, 29_826_162);
    match s.dispatch(&bound, [1, 1, 1], &push(m_over)) {
        Err(CudaError::IndexBasePrecondition { reason: IndexBaseRefusal::BoundAbove2p32 { value }, .. }) => assert_eq!(value, u64::from(m_over) * 144),
        other => panic!("the launch must be refused, got {other:?}"),
    }
    // No launch happened: synchronise, download y, it equals the sentinel exactly.
    s.submit_and_wait().unwrap();
    let mut y = [0u8; 16];
    s.read(&yb, 0, &mut y).unwrap();
    assert_eq!(y, [CANARY; 16], "a refused launch must not have run");

    // Nothing is left busy or poisoned: a correct launch on the same context and stream, same bound buffers.
    s.dispatch(&bound, [1, 1, 1], &push(1)).expect("a correct launch follows a refused one");
    s.submit_and_wait().unwrap();
    s.read(&yb, 0, &mut y).unwrap();
    let got = u32::from_le_bytes([y[0], y[1], y[2], y[3]]);
    assert_ne!(y[..4], [CANARY; 4], "y[0] must change from the sentinel");
    let (y_plain, _) = q4_cuda_run(&l, &plain, &CudaCodegenOptions::default(), &w, &x, 1, k, 1, &[0u8; 16], None);
    assert_eq!(got, u32::from_le_bytes([y_plain[0], y_plain[1], y_plain[2], y_plain[3]]), "y[0] must equal the un-annotated kernel's, bit for bit");
}
