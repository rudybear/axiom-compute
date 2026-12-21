//! E1 AT-3157 `e1_device_trap`: the checked build (`check_index_wrap`) of `@hoist_index_base` asserts the claim on the
//! device. Each case runs in its own child process, as AT-3074 does: a sticky error poisons the process.
//!
//! Spike S-1 (run before this file was written, in the commit that introduced it; NVRTC 13.0.88 and the default
//! newest-installed NVRTC gave the same result, driver 580.196.11): a device `__assertfail` followed by `__trap()`
//! surfaces at the wait after the launch (`submit_and_wait`, call `cuEventSynchronize`) as
//! `CudaError::Driver { code: 710, name: "CUDA_ERROR_ASSERT" }`, in every one of three runs of each failing case, never
//! 700; and the driver prints
//! ``axc_ib_chk:0: axc_ib_chk: block: [0,0,0], thread: [0,0,0] Assertion `@hoist_index_base: base + index >= bound` failed.``
//! on stderr. So this file pins 710 and asserts the message.

mod common;

use axc_codegen_cuda::CudaCodegenOptions;
use axc_runtime_cuda::{BufferRange, CudaCompileOptions, CudaError};
use common::*;

const FIXTURE: &str = include_str!("fixtures/cu_e1_wrap.axc");
const KERNEL: &str = "cu_e1_wrap";
const N: u32 = 64;
const PINNED_CODE: i32 = 710; // CUDA_ERROR_ASSERT (S-1)

fn checked() -> CudaCodegenOptions {
    CudaCodegenOptions { check_index_wrap: true, ..CudaCodegenOptions::default() }
}

/// (checked build, `off`, `w` length in words)
fn case(name: &str) -> (bool, u32, usize) {
    match name {
        "c0_checked" => (true, 0, 80),
        "c0_unchecked" => (false, 0, 80),
        "c1_unchecked" => (false, 100, 180),
        "c1_checked" => (true, 100, 180),
        "c2_checked" => (true, 0xFFFF_FFF0, 80),
        // C3 (QA F-3): the largest executed sum is `1 + 79 = 80 == bound`, which must trap (`>=`), though every address is in
        // bounds (w has 81 words). C0 is its neighbour: the largest sum is `0 + 79 = bound - 1`, which must not.
        "c3_checked" => (true, 1, 81),
        // `c2_unchecked` does not exist, on purpose: see the test below.
        other => panic!("unknown case {other}"),
    }
}

/// Run one case in this process; prints a result line the parent parses.
fn run_case(name: &str) {
    let (check, off, wlen) = case(name);
    let ctx = context();
    let art = if check { emit_with(FIXTURE, KERNEL, &checked()) } else { emit(FIXTURE, KERNEL) };
    let kernel = ctx.load_kernel(&art, &CudaCompileOptions::default()).expect("loads");
    let w = ctx.alloc((wlen * 4) as u64).unwrap();
    let y = ctx.alloc(u64::from(N) * 4).unwrap();
    let bound = kernel.bind(&[BufferRange::whole(&w), BufferRange::whole(&y)]).unwrap();
    let push = Push::new(kernel.meta()).u32("off", off).u32("n", N).build();
    let mut s = ctx.command_stream().unwrap();
    let wv: Vec<u32> = (0..wlen as u32).map(|j| 3 * j + 1).collect();
    s.write(&w, 0, &bytes_u32(&wv)).unwrap();
    s.fill_zero(&y, 0, y.len()).unwrap();
    s.dispatch(&bound, [1, 1, 1], &push).expect("the launch check passes: the bound is n + 16 = 80");
    match s.submit_and_wait() {
        Ok(()) => {
            let mut out = vec![0u8; (N * 4) as usize];
            s.read(&y, 0, &mut out).unwrap();
            let y = u32s(&out);
            // The language's value: w[(off + (i + 16)) mod 2^32].
            for i in 0..N {
                let idx = off.wrapping_add(i + 16) as usize;
                assert_eq!(y[i as usize], 3 * idx as u32 + 1, "{name}: y[{i}]");
            }
            println!("AT-3157 child {name}: ok");
        }
        Err(CudaError::Driver { code, name: cname, .. }) => println!("AT-3157 child {name}: driver code={code} name={cname}"),
        Err(e) => panic!("{name}: unexpected error {e:?}"),
    }
    println!("AT-3157 child {name} executed");
}

#[test]
#[ignore]
fn e1_child() {
    let Ok(name) = std::env::var("AXC_E1_CASE") else { return };
    run_case(&name);
}

/// The child's stdout (the result line) and stderr.
fn spawn(name: &str) -> (String, String) {
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new(exe)
        .args(["e1_child", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env("AXC_E1_CASE", name)
        .env("AXC_ENABLE_CUDA_TESTS", "1")
        .output()
        .expect("spawn child");
    let (so, se) = (String::from_utf8_lossy(&out.stdout).into_owned(), String::from_utf8_lossy(&out.stderr).into_owned());
    assert!(out.status.success(), "child {name} failed:\n{so}\n{se}");
    assert!(so.contains(&format!("AT-3157 child {name} executed")), "the child must prove it ran:\n{so}");
    assert!(so.contains("1 passed"), "{so}");
    (so, se)
}

#[test]
#[ignore]
fn at_3157_e1_device_trap() {
    let Some(_g) = gate("AT-3157") else { return };
    // The `.cu` text: `__assertfail` once (in the helper) in the checked build, never in the unchecked one.
    let (c, u) = (emit_with(FIXTURE, KERNEL, &checked()), emit(FIXTURE, KERNEL));
    assert_eq!(c.source.matches("__assertfail").count(), 1);
    assert!(!u.source.contains("__assertfail"));
    assert!(c.meta.codegen_options.check_index_wrap && !u.meta.codegen_options.check_index_wrap);

    // C0, the control: a check that always fires fails here. Checked and unchecked both succeed with y[i] = w[i + 16].
    for name in ["c0_checked", "c0_unchecked"] {
        let (so, _) = spawn(name);
        assert!(so.contains(&format!("AT-3157 child {name}: ok")), "{so}");
    }
    // C1, a false claim without a wrap, every address in bounds: the unchecked build succeeds, so a failure of the checked
    // build can only come from the check. It is 710 (S-1) and not 700 (illegal address).
    let (so, _) = spawn("c1_unchecked");
    assert!(so.contains("AT-3157 child c1_unchecked: ok"), "{so}");
    let msg = "Assertion `@hoist_index_base: base + index >= bound` failed";
    let (so, se) = spawn("c1_checked");
    assert!(so.contains(&format!("AT-3157 child c1_checked: driver code={PINNED_CODE} name=CUDA_ERROR_ASSERT")), "{so}");
    assert_ne!(PINNED_CODE, 700);
    assert!(se.contains(msg), "S-1 showed the message on stderr:\n{se}");
    // C3: `base + index == bound` traps (the boundary of the comparison); C0 above is `bound - 1`, which does not.
    let (so, se) = spawn("c3_checked");
    assert!(so.contains(&format!("AT-3157 child c3_checked: driver code={PINNED_CODE} name=CUDA_ERROR_ASSERT")), "{so}");
    assert!(se.contains(msg), "{se}");
    // C2, a wrap: the first sum is 2^32. The language reads w[0], in bounds. The checked build traps before the load.
    //
    // THE UNCHECKED BUILD IS NEVER LAUNCHED IN C2: it would read 16 GiB past the base and could poison a shared context.
    // Do not add a `c2_unchecked` case (E1 design 11).
    let (so, se) = spawn("c2_checked");
    assert!(so.contains(&format!("AT-3157 child c2_checked: driver code={PINNED_CODE} name=CUDA_ERROR_ASSERT")), "{so}");
    assert!(se.contains(msg), "{se}");
}
