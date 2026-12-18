//! GPU execution tests for `VK_NV_cooperative_matrix2`:
//!
//! - workgroup-scope cooperative matrices with flexible dimensions
//!   (`matrix[T, M, N, use, workgroup]`), used with the existing builtins.
//!
//! Every kernel's output is compared bit-exactly against a CPU reference. The fixtures are
//! small integers, so every product and every partial sum is exact in f16 and f32 and the
//! result does not depend on summation order or FMA contraction.
//!
//! `#[ignore]`-gated (AXC_ENABLE_GPU_TESTS=1).
//!
//! ## When a test skips, and when it fails
//!
//! Each test declares what it needs from the device as a [`Needs`]: feature bits of
//! `VkPhysicalDeviceCooperativeMatrix2FeaturesNV`, the invocations per workgroup, and the
//! matrix types / multiply it declares. A test skips (with a message naming what is
//! missing) only when the DEVICE does not report one of those, decided by a matcher local
//! to this file that reads the device's reported features, limits and flexible-dimension
//! entries directly (deliberately independent of the runtime's preflight). When the device
//! lacks something, the runtime preflight must refuse the kernel with a typed error; when
//! the device reports everything, `prepare_kernel_checked` and the dispatch must succeed.
//! A preflight refusal on a capable device is a FAILURE, not a skip.
//!
//! Lavapipe (CI) has no cooperative matrices: every test here skips there.

use axc_driver::compile_source_with_meta;
use axc_runtime::{
    CoopMatComponentType as Comp, CoopMatScope, CoopMatUseKind as Use, DispatchError, VulkanContext,
};

fn gpu_tests_enabled() -> bool {
    std::env::var("AXC_ENABLE_GPU_TESTS").as_deref() == Ok("1")
}

/// A multiply `Result(MxN) = A(MxK) * B(KxN) + C(MxN)` at workgroup scope.
#[derive(Debug, Clone, Copy)]
struct MulNeed {
    m: u32,
    n: u32,
    k: u32,
    a: Comp,
    b: Comp,
    c: Comp,
}

/// What one kernel needs from the device.
#[derive(Debug, Clone, Copy, Default)]
struct Needs {
    /// Invocations per workgroup (`@workgroup(x, y, z)` product).
    workgroup_invocations: u32,
    /// Every workgroup-scope matrix type the kernel declares: (component, rows, cols, use).
    types: &'static [(Comp, u32, u32, Use)],
    /// The multiplies the kernel executes.
    muls: &'static [MulNeed],
    /// `cooperativeMatrixTensorAddressing`.
    tensor_addressing: bool,
    /// `cooperativeMatrixBlockLoads` (and `bufferDeviceAddress`).
    block_loads: bool,
    /// Bytes of shared memory the kernel declares.
    shared_memory_bytes: u32,
}

/// What `needs` asks for that the device does not report, as readable strings.
fn missing_needs(ctx: &VulkanContext, needs: &Needs) -> Vec<String> {
    let cm2 = ctx.coopmat2_support();
    let mut missing: Vec<String> = Vec::new();
    if !ctx.coopmat_support().feature_present {
        missing.push("the cooperativeMatrix feature".to_owned());
        return missing;
    }
    if !cm2.extension_enabled {
        missing.push("VK_NV_cooperative_matrix2".to_owned());
        return missing;
    }
    if !cm2.enabled.workgroup_scope {
        missing.push("cooperativeMatrixWorkgroupScope".to_owned());
    }
    if !cm2.enabled.flexible_dimensions {
        missing.push("cooperativeMatrixFlexibleDimensions".to_owned());
    }
    if needs.tensor_addressing && !cm2.enabled.tensor_addressing {
        missing.push("cooperativeMatrixTensorAddressing".to_owned());
    }
    if needs.block_loads && !cm2.enabled.block_loads {
        missing.push("cooperativeMatrixBlockLoads".to_owned());
    }
    if needs.block_loads && !cm2.buffer_device_address_enabled {
        missing.push("bufferDeviceAddress".to_owned());
    }
    if needs.workgroup_invocations > cm2.limits.workgroup_scope_max_workgroup_size {
        missing.push(format!(
            "a workgroup of {} invocations (cooperativeMatrixWorkgroupScopeMaxWorkgroupSize = {})",
            needs.workgroup_invocations, cm2.limits.workgroup_scope_max_workgroup_size
        ));
    }
    let usable_shared = ctx
        .max_shared_memory_bytes()
        .saturating_sub(cm2.limits.workgroup_scope_reserved_shared_memory);
    if needs.shared_memory_bytes > usable_shared {
        missing.push(format!(
            "{} bytes of shared memory next to a workgroup-scope matrix ({} usable)",
            needs.shared_memory_bytes, usable_shared
        ));
    }
    let max_dim = cm2.limits.flexible_dimensions_max_dimension;
    let entries = || {
        cm2.flexible.iter().filter(|e| {
            e.scope == CoopMatScope::Workgroup && e.workgroup_invocations == needs.workgroup_invocations
        })
    };
    let mult = |v: u32, g: u32| g != 0 && v.is_multiple_of(g);
    for &(component, rows, cols, use_) in needs.types {
        let reported = rows <= max_dim
            && cols <= max_dim
            && entries().any(|e| match use_ {
                Use::A => e.a_type == component && mult(rows, e.m_granularity) && mult(cols, e.k_granularity),
                Use::B => e.b_type == component && mult(rows, e.k_granularity) && mult(cols, e.n_granularity),
                Use::Accumulator => {
                    (e.c_type == component || e.result_type == component)
                        && mult(rows, e.m_granularity)
                        && mult(cols, e.n_granularity)
                }
                Use::Other(_) => false,
            });
        if !reported {
            missing.push(format!(
                "workgroup-scope {component:?} {rows}x{cols} matrix with use {use_:?} in a workgroup of {}",
                needs.workgroup_invocations
            ));
        }
    }
    for mul in needs.muls {
        let reported = entries().any(|e| {
            !e.saturating_accumulation
                && (e.a_type, e.b_type, e.c_type, e.result_type) == (mul.a, mul.b, mul.c, mul.c)
                && mult(mul.m, e.m_granularity)
                && mult(mul.n, e.n_granularity)
                && mult(mul.k, e.k_granularity)
        });
        if !reported {
            missing.push(format!("workgroup-scope multiply {mul:?}"));
        }
    }
    missing
}

/// One buffer argument, in kernel parameter order.
enum Buf<'a> {
    In(&'a [u8]),
    Out(usize),
}

/// Compile `src`, validate it, and dispatch it with `groups` workgroups. Returns the
/// buffers after the dispatch, or `None` when the device does not report something in
/// `needs` (the only skip). Every other obstacle panics.
fn run_kernel(
    at: &str,
    src: &str,
    needs: &Needs,
    groups: (u32, u32, u32),
    bufs: &[Buf<'_>],
    scalars: &[(&str, u32)],
) -> Option<Vec<Vec<u8>>> {
    let (bytes, meta) =
        compile_source_with_meta(src).unwrap_or_else(|e| panic!("{at}: kernel must compile: {e:?}"));
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    assert_eq!(
        meta.shared_memory_bytes, needs.shared_memory_bytes,
        "{at}: Needs.shared_memory_bytes must describe the kernel"
    );

    // The module is SPIR-V 1.6 with SPV_NV_cooperative_matrix2: validate it against the
    // Vulkan 1.3 environment (the bundled SPIRV-Tools knows the extension).
    {
        use spirv_tools::val::{create as create_validator, Validator};
        let validator = create_validator(Some(spirv_tools::TargetEnv::Vulkan_1_3));
        validator
            .validate(&words, None)
            .unwrap_or_else(|e| panic!("{at}: spirv-val (Vulkan 1.3) rejected the module: {e}"));
    }

    if !gpu_tests_enabled() {
        eprintln!("{at}: AXC_ENABLE_GPU_TESTS not set; compiled and validated only, not dispatched");
        return None;
    }
    let ctx = VulkanContext::new().expect("VulkanContext must init");
    eprintln!("{at}: device={}", ctx.physical_device_name());

    let prepared = ctx.prepare_kernel_checked(
        &words,
        &meta.binding_plan,
        meta.push_constant_total_bytes,
        &meta.entry_point,
        meta.coopmat.as_ref(),
        &meta.entry_point,
        meta.shared_memory_bytes,
    );

    let missing = missing_needs(&ctx, needs);
    if !missing.is_empty() {
        match prepared {
            Err(DispatchError::CoopMatModuleUnsupported { .. })
            | Err(DispatchError::CoopMatUnsupported { .. })
            | Err(DispatchError::DeviceFeatureUnsupported { .. })
            | Err(DispatchError::SharedMemoryExceedsDeviceLimit { .. }) => {}
            Err(other) => panic!("{at}: expected a typed refusal from the preflight, got {other:?}"),
            Ok(_) => panic!("{at}: the kernel was prepared although the device does not report: {missing:?}"),
        }
        eprintln!("{at}: SKIP: {} does not report: {}", ctx.physical_device_name(), missing.join("; "));
        return None;
    }

    let handle = prepared.unwrap_or_else(|e| {
        panic!("{at}: the device reports everything this kernel needs, but the preflight refused it: {e}")
    });

    let mut pc: Vec<u8> = vec![0u8; meta.push_constant_total_bytes as usize];
    for (name, value) in scalars {
        let slot = meta
            .binding_plan
            .scalars
            .iter()
            .find(|s| s.name == *name)
            .unwrap_or_else(|| panic!("{at}: kernel has no scalar param `{name}`"));
        let start = slot.offset as usize;
        pc[start..start + 4].copy_from_slice(&value.to_le_bytes());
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
    match ctx.dispatch_handle(&handle, groups, &inputs, &out_sizes, &pc) {
        Ok(v) => Some(v),
        Err(e) => panic!("{at}: dispatch failed: {e:?}"),
    }
}

fn f16_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| half::f16::from_f32(*v).to_le_bytes()).collect()
}

fn f32_from_bytes(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Deterministic small integers in `[-range, range]`.
fn small_ints(count: usize, seed: u32, range: i32) -> Vec<f32> {
    let mut state: u32 = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) as i32 % (2 * range + 1) - range) as f32
        })
        .collect()
}

/// `C = A * B` for row-major `A` (M x K), `B` (K x N).
fn matmul_reference(a: &[f32], b: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for kk in 0..k {
                sum += a[i * k + kk] * b[kk * n + j];
            }
            c[i * n + j] = sum;
        }
    }
    c
}

fn assert_bit_exact(at: &str, got: &[f32], want: &[f32], cols: usize) {
    assert_eq!(got.len(), want.len(), "{at}: output length");
    let mismatches: Vec<usize> =
        (0..got.len()).filter(|&i| got[i].to_bits() != want[i].to_bits()).collect();
    if let Some(&i) = mismatches.first() {
        panic!(
            "{at}: {} of {} elements differ; first at (row {}, col {}): got {}, want {}",
            mismatches.len(),
            got.len(),
            i / cols,
            i % cols,
            got[i],
            want[i]
        );
    }
}

// ── Workgroup-scope matmul, loaded from buffers ─────────────────────────────────────────

/// One 64x64 output tile per 256-invocation workgroup; A tiles are 64x32, B tiles 32x64,
/// accumulated in f32 over K / 32 steps.
const WG_MATMUL_SRC: &str = r#"
@kernel
@workgroup(256, 1, 1)
@cooperative_matrix
@intent("workgroup-scope cooperative-matrix matmul, one 64x64 tile per workgroup")
@complexity(O(n))
fn wg_matmul(
    A: readonly_buffer[f16],
    B: readonly_buffer[f16],
    C: buffer[f32],
    N: u32,
    K: u32
) -> void {
    let row0: u32 = gid(1u32) * 64u32;
    let col0: u32 = (gid(0u32) / 256u32) * 64u32;
    let mut acc: matrix[f32, 64, 64, accumulator, workgroup] = coopmat_zero();
    let n_k: u32 = K / 32u32;
    for kb in range(0u32, n_k) {
        let a_mat: matrix[f16, 64, 32, a, workgroup] = coopmat_load(A, row0 * K + kb * 32u32, K);
        let b_mat: matrix[f16, 32, 64, b, workgroup] = coopmat_load(B, kb * 32u32 * N + col0, N);
        acc = coopmat_mul_add(a_mat, b_mat, acc);
    }
    coopmat_store(acc, C, row0 * N + col0, N);
    return;
}
"#;

const WG_MATMUL_NEEDS: Needs = Needs {
    workgroup_invocations: 256,
    types: &[
        (Comp::Float32, 64, 64, Use::Accumulator),
        (Comp::Float16, 64, 32, Use::A),
        (Comp::Float16, 32, 64, Use::B),
    ],
    muls: &[MulNeed { m: 64, n: 64, k: 32, a: Comp::Float16, b: Comp::Float16, c: Comp::Float32 }],
    tensor_addressing: false,
    block_loads: false,
    shared_memory_bytes: 0,
};

/// A 128 x 192 product over K = 96: six workgroups (3 x 2), three K steps each.
#[test]
#[ignore]
fn workgroup_scope_matmul_from_buffers_is_bit_exact() {
    let at = "cm2/wg_matmul";
    let (m, n, k) = (128usize, 192usize, 96usize);
    let a = small_ints(m * k, 1, 3);
    let b = small_ints(k * n, 2, 3);
    let Some(out) = run_kernel(
        at,
        WG_MATMUL_SRC,
        &WG_MATMUL_NEEDS,
        ((n / 64) as u32, (m / 64) as u32, 1),
        &[Buf::In(&f16_bytes(&a)), Buf::In(&f16_bytes(&b)), Buf::Out(m * n * 4)],
        &[("N", n as u32), ("K", k as u32)],
    ) else {
        return;
    };
    let got = f32_from_bytes(&out[2]);
    let want = matmul_reference(&a, &b, m, n, k);
    assert!(want.iter().any(|v| *v != 0.0), "{at}: the reference must not be all zero");
    assert_bit_exact(at, &got, &want, n);
    eprintln!("{at}: {m}x{n} (K={k}) bit-exact");
}
