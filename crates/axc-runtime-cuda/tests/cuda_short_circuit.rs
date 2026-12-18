//! AT-3069: short-circuit evaluation under compute-sanitizer.
//!
//! `x` holds exactly `n` floats and the grid overshoots `n`, so a right operand evaluated for
//! `i >= n` is an out-of-bounds read. Run with the exact command of design section 10:
//! `AXC_ENABLE_CUDA_TESTS=1 compute-sanitizer --tool memcheck --error-exitcode 1 "$BIN" \
//!  at_3069_short_circuit_overshoot --exact --ignored --nocapture --test-threads=1`.

mod common;

use axc_runtime_cuda::{BufferRange, CudaCompileOptions};
use common::*;

#[test]
#[ignore]
fn at_3069_short_circuit_overshoot() {
    let Some(_g) = gate("AT-3069") else { return };
    let ctx = context();
    let art = emit(&fixture_source("cu_short_circuit_load.axc"), "sc_load");
    let kernel = ctx.load_kernel(&art, &CudaCompileOptions::default()).expect("loads");
    const N: usize = 100; // 100 floats = 400 bytes: the grid below has 128 threads
    let xs: Vec<f32> = (0..N).map(|i| if i % 3 == 0 { -1.0 } else { 1.0 + i as f32 }).collect();
    let x = ctx.alloc((N * 4) as u64).unwrap();
    let out = ctx.alloc((N * 4) as u64).unwrap();
    let bound = kernel.bind(&[BufferRange::whole(&x), BufferRange::whole(&out)]).unwrap();
    let push = Push::new(kernel.meta()).u32("n", N as u32).build();
    let mut s = ctx.command_stream().unwrap();
    s.write(&x, 0, &bytes_f32(&xs)).unwrap();
    s.fill_zero(&out, 0, out.len()).unwrap();
    s.dispatch(&bound, [2, 1, 1], &push).unwrap();
    let mut got = vec![0u8; N * 4];
    s.read(&out, 0, &mut got).unwrap();
    let got = u32s(&got);
    for i in 0..N {
        assert_eq!(got[i], u32::from(xs[i] > 0.0), "element {i}");
    }
    println!("AT-3069 executed");
}
