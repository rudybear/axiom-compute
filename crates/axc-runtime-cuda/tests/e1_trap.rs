//! E1 spike S-1: how a device `__assertfail` + `__trap()` surfaces through the runtime. (AT-3157 is written
//! against this result, see the end of the file once S-1 has run.)

mod common;

use axc_runtime_cuda::{BufferRange, CudaCompileOptions, CudaError};
use common::*;

const FIXTURE: &str = "@kernel\n@workgroup(32, 1, 1)\n@intent(\"E1 device-trap fixture\")\n@complexity(O(n))\nfn cu_e1_wrap(off: u32, n: u32, w: readonly_buffer[u32], y: buffer[u32]) -> void {\n    let base: u32 = off;\n    if gid(0u32) == 0u32 {\n        for i in range(0u32, n) { y[i] = w[base + (i + 16u32)]; }\n    }\n    return;\n}\n";

const HELPER: &str = "static __device__ __forceinline__ unsigned axc_ib_chk(unsigned base, unsigned other, unsigned long long bound, unsigned site) {\n  if ((unsigned long long)base + (unsigned long long)other >= bound) {\n    __assertfail(\"@hoist_index_base: base + index >= bound\", \"axc_ib_chk\", site, \"axc_ib_chk\", sizeof(char));\n    __trap();\n  }\n  return other;\n}\n";

/// Run one case in this process and print its outcome on one line.
fn run_case(case: &str) {
    let (off, wlen): (u32, usize) = match case {
        "c0" => (0, 80),
        "c1" => (100, 180),
        "c2" => (0xFFFF_FFF0, 80),
        other => panic!("unknown case {other}"),
    };
    let ctx = context();
    let mut art = emit(FIXTURE, "cu_e1_wrap");
    let at = art.source.find("extern \"C\"").expect("entry");
    art.source.insert_str(at, HELPER);
    art.source = art.source.replace("p2_w[(b0_base + (b1_i + 16u))]", "p2_w[b0_base + axc_ib_chk(b0_base, (b1_i + 16u), (unsigned long long)p1_n + 16ull, 0u)]");
    assert!(art.source.contains("axc_ib_chk(b0_base"), "the patch must apply");
    let kernel = ctx.load_kernel(&art, &CudaCompileOptions::default()).expect("loads");
    let w = ctx.alloc((wlen * 4) as u64).unwrap();
    let y = ctx.alloc(64 * 4).unwrap();
    let bound = kernel.bind(&[BufferRange::whole(&w), BufferRange::whole(&y)]).unwrap();
    let push = Push::new(kernel.meta()).u32("off", off).u32("n", 64).build();
    let mut s = ctx.command_stream().unwrap();
    let wv: Vec<u32> = (0..wlen as u32).map(|j| 3 * j + 1).collect();
    s.write(&w, 0, &bytes_u32(&wv)).unwrap();
    s.fill_zero(&y, 0, y.len()).unwrap();
    s.dispatch(&bound, [1, 1, 1], &push).unwrap();
    match s.submit_and_wait() {
        Ok(()) => println!("S1 {case}: ok"),
        Err(CudaError::Driver { call, code, name }) => println!("S1 {case}: Driver call={call} code={code} name={name}"),
        Err(e) => println!("S1 {case}: other {e:?}"),
    }
}

#[test]
#[ignore]
fn s1_child() {
    let Ok(case) = std::env::var("AXC_E1_CASE") else { return };
    run_case(&case);
}

#[test]
#[ignore]
fn s1_spike() {
    let Some(_g) = gate("S-1") else { return };
    let exe = std::env::current_exe().unwrap();
    for case in ["c0", "c1", "c1", "c1", "c2", "c2", "c2"] {
        let out = std::process::Command::new(&exe)
            .args(["s1_child", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
            .env("AXC_E1_CASE", case)
            .env("AXC_ENABLE_CUDA_TESTS", "1")
            .output()
            .unwrap();
        let so = String::from_utf8_lossy(&out.stdout);
        let se = String::from_utf8_lossy(&out.stderr);
        println!("--- {case}: status {:?}\nstdout lines: {:?}\nstderr: {}", out.status.code(), so.lines().filter(|l| l.contains("S1 c")).collect::<Vec<_>>(), se.lines().filter(|l| !l.contains("warning") ).take(8).collect::<Vec<_>>().join(" | "));
    }
}
