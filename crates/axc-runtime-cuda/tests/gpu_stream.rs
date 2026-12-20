//! CU1b GPU tests of the runtime itself: chained launches, ordering, lifetime, bench, threads
//! and poisoning. AT-3067, AT-3068, AT-3072, AT-3073, AT-3073b, AT-3074, AT-3075, and (R5.1) AT-3120, AT-3122.

mod common;

use axc_runtime_cuda::{
    bench, process_live_alloc_bytes, BufferRange, CommandStream, CudaBenchConfig, CudaCompileOptions, CudaContext,
    CudaContextOptions, CudaError, CudaKernel, DeviceBuffer, HostWait, IdlePolicy,
};
use common::*;

const N: usize = 256;

struct Chain {
    ctx: CudaContext,
    kernel: CudaKernel,
    x: DeviceBuffer,
    seen: DeviceBuffer,
    sink: DeviceBuffer,
}

impl Chain {
    fn new() -> Chain {
        let ctx = context();
        let art = emit(&fixture_source("cu_inc_chain.axc"), "inc_chain");
        let kernel = ctx.load_kernel(&art, &CudaCompileOptions::default()).expect("loads");
        let x = ctx.alloc((N * 4) as u64).unwrap();
        let seen = ctx.alloc((N * 4) as u64).unwrap();
        let sink = ctx.alloc((N * 4) as u64).unwrap();
        Chain { ctx, kernel, x, seen, sink }
    }
    fn bind(&self) -> axc_runtime_cuda::BoundKernel {
        self.kernel
            .bind(&[BufferRange::whole(&self.x), BufferRange::whole(&self.seen), BufferRange::whole(&self.sink)])
            .expect("binds")
    }
    fn push(&self, spin: u32) -> Vec<u8> {
        Push::new(self.kernel.meta()).u32("n", N as u32).u32("spin", spin).build()
    }
    fn read_x(&self, s: &mut CommandStream) -> Vec<u32> {
        let mut out = vec![0u8; N * 4];
        s.read(&self.x, 0, &mut out).unwrap();
        u32s(&out)
    }
}

// AT-3067
#[test]
#[ignore]
fn at_3067_a_thousand_chained_launches_one_wait() {
    let Some(_g) = gate("AT-3067") else { return };
    let c = Chain::new();
    let bound = c.bind();
    let push = c.push(0);
    let mut s = c.ctx.command_stream().unwrap();
    s.fill_zero(&c.x, 0, c.x.len()).unwrap();
    for _ in 0..1000 {
        s.dispatch(&bound, [(N / 64) as u32, 1, 1], &push).unwrap();
    }
    s.submit_and_wait().unwrap();
    let v = c.read_x(&mut s);
    assert!(v.iter().all(|&e| e == 1000), "every element must be 1000, got {:?}", &v[..8]);
}

// AT-3068 (a): (~50 ms of spinning, measured: 0.8 ns per iteration) a read with no submit_and_wait sees the pending launch's result.
#[test]
#[ignore]
fn at_3068_read_is_ordered_after_a_pending_launch() {
    let Some(_g) = gate("AT-3068") else { return };
    let c = Chain::new();
    let bound = c.bind();
    let mut s = c.ctx.command_stream().unwrap();
    s.write(&c.x, 0, &bytes_u32(&vec![41u32; N])).unwrap();
    s.dispatch(&bound, [(N / 64) as u32, 1, 1], &c.push(64_000_000)).unwrap();
    // No submit_and_wait: the read itself must wait for the launch.
    let v = c.read_x(&mut s);
    assert!(v.iter().all(|&e| e == 42), "read must see the launch's value, got {:?}", &v[..4]);
}

// AT-3068 (b): a write enqueued after a pending launch is ordered after it.
#[test]
#[ignore]
fn at_3068_write_after_a_pending_launch_is_ordered_after_it() {
    let Some(_g) = gate("AT-3068") else { return };
    let c = Chain::new();
    let bound = c.bind();
    let mut s = c.ctx.command_stream().unwrap();
    s.write(&c.x, 0, &bytes_u32(&vec![7u32; N])).unwrap();
    s.dispatch(&bound, [(N / 64) as u32, 1, 1], &c.push(64_000_000)).unwrap();
    s.write(&c.x, 0, &bytes_u32(&vec![100u32; N])).unwrap();
    let after = c.read_x(&mut s);
    let mut seen = vec![0u8; N * 4];
    s.read(&c.seen, 0, &mut seen).unwrap();
    assert!(u32s(&seen).iter().all(|&e| e == 7), "the launch must have seen the OLD data");
    assert!(after.iter().all(|&e| e == 100), "the later write must win over the launch's store, got {:?}", &after[..4]);
}

// AT-3068 (c): pending work on one stream blocks use from another.
#[test]
#[ignore]
fn at_3068_a_buffer_pending_on_another_stream_is_busy() {
    let Some(_g) = gate("AT-3068") else { return };
    let c = Chain::new();
    let bound = c.bind();
    let mut a = c.ctx.command_stream().unwrap();
    let mut b = c.ctx.command_stream().unwrap();
    a.dispatch(&bound, [(N / 64) as u32, 1, 1], &c.push(32_000_000)).unwrap();
    let a_id = a.id();
    match b.write(&c.x, 0, &bytes_u32(&vec![1u32; N])) {
        Err(CudaError::BufferBusyOnOtherStream { stream, .. }) => assert_eq!(stream, a_id),
        other => panic!("expected BufferBusyOnOtherStream, got {other:?}"),
    }
    assert!(matches!(b.dispatch(&bound, [1, 1, 1], &c.push(0)), Err(CudaError::BufferBusyOnOtherStream { .. })));
    let mut out = vec![0u8; 16];
    assert!(matches!(b.read(&c.x, 0, &mut out), Err(CudaError::BufferBusyOnOtherStream { .. })));
    a.submit_and_wait().unwrap();
    // Once the first stream has synchronised, the second may use the buffer.
    b.write(&c.x, 0, &bytes_u32(&vec![5u32; N])).unwrap();
    b.read(&c.x, 0, &mut out).unwrap();
    assert_eq!(u32s(&out), vec![5; 4]);
}

// AT-3072
#[test]
#[ignore]
fn at_3072_bench_reports_every_pass_and_scales_with_the_plan() {
    let Some(_g) = gate("AT-3072") else { return };
    let c = Chain::new();
    let bound = c.bind();
    let push = c.push(2000);
    let mut s = c.ctx.command_stream().unwrap();
    s.fill_zero(&c.x, 0, c.x.len()).unwrap();
    let one: Vec<(&axc_runtime_cuda::BoundKernel, [u32; 3], &[u8])> = vec![(&bound, [(N / 64) as u32, 1, 1], &push)];
    let hundred: Vec<(&axc_runtime_cuda::BoundKernel, [u32; 3], &[u8])> = (0..100).map(|_| one[0]).collect();
    let cfg = CudaBenchConfig { warmup_passes: 3, timed_passes: 9, idle: IdlePolicy::Record };
    let r1 = bench(&mut s, &one, &cfg).unwrap();
    let r100 = bench(&mut s, &hundred, &cfg).unwrap();
    for r in [&r1, &r100] {
        assert_eq!(r.pass_ns.len(), 9, "one entry per timed pass");
        assert!(r.pass_ns.iter().all(|&t| t > 0));
        assert!(r.min_ns <= r.median_ns && r.median_ns <= r.max_ns);
        assert!(r.idle_before.is_some() && r.idle_after.is_some(), "Record keeps the idle reports");
    }
    eprintln!("AT-3072: 1-launch median {} ns, 100-launch median {} ns", r1.median_ns, r100.median_ns);
    assert!(
        r100.median_ns >= 20 * r1.median_ns,
        "a 100-launch plan must take at least 20x a 1-launch plan: {} vs {}",
        r100.median_ns,
        r1.median_ns
    );
}

// CU3 control: the sync-after-every-pass structure (what the reference `mv.cu` does). The test
// counts the host waits the stream completed: `bench` waits twice whatever the number of passes
// (after the warm-up passes and after the timed ones), `bench_sync_each_pass` waits once more per
// pass. Nothing here depends on how long anything took, so machine load cannot fail it; if the mode
// stopped waiting after every pass, the count would.
#[test]
#[ignore]
fn at_3072_bench_sync_each_pass_reports_every_pass() {
    let Some(_g) = gate("AT-3072 sync-each-pass") else { return };
    let c = Chain::new();
    let bound = c.bind();
    let push = c.push(2000);
    let mut s = c.ctx.command_stream().unwrap();
    s.fill_zero(&c.x, 0, c.x.len()).unwrap();
    s.submit_and_wait().unwrap();
    let one: Vec<(&axc_runtime_cuda::BoundKernel, [u32; 3], &[u8])> = vec![(&bound, [(N / 64) as u32, 1, 1], &push)];
    let three: Vec<(&axc_runtime_cuda::BoundKernel, [u32; 3], &[u8])> = (0..3).map(|_| one[0]).collect();
    for (plan, warmup, timed) in [(&one, 3u32, 9u32), (&three, 0, 5), (&one, 2, 1)] {
        let cfg = CudaBenchConfig { warmup_passes: warmup, timed_passes: timed, idle: IdlePolicy::Ignore };
        let before = s.completed_wait_count();
        let once = bench(&mut s, plan, &cfg).unwrap();
        let waits_once = s.completed_wait_count() - before;
        let before = s.completed_wait_count();
        let each = axc_runtime_cuda::bench_sync_each_pass(&mut s, plan, &cfg).unwrap();
        let waits_each = s.completed_wait_count() - before;
        assert_eq!(waits_once, 2, "the once mode waits after the warm-up passes and after the timed passes only");
        assert_eq!(
            waits_each,
            2 + u64::from(warmup) + u64::from(timed),
            "the each-pass mode waits once more after every warm-up and every timed pass ({warmup} + {timed})"
        );
        assert_eq!(s.pending_kernel_count(), 0);
        for r in [&once, &each] {
            assert_eq!(r.pass_ns.len(), timed as usize, "one entry per timed pass");
            assert!(r.pass_ns.iter().all(|&t| t > 0));
            assert!(r.min_ns <= r.median_ns && r.median_ns <= r.max_ns);
        }
    }
    assert!(
        axc_runtime_cuda::bench_sync_each_pass(&mut s, &one, &CudaBenchConfig { warmup_passes: 0, timed_passes: 0, idle: IdlePolicy::Ignore }).is_err(),
        "zero timed passes is refused in this mode too"
    );
}

// AT-3120 (R5.1): the spin-wait bench mode, by counting host waits and polls (no duration is compared:
// `pass_ns > 0` and min <= median <= max only check that the result is well formed, as AT-3072 does).
#[test]
#[ignore]
fn at_3120_bench_sync_each_pass_spin_counts_spin_waits() {
    let Some(_g) = gate("AT-3120") else { return };
    let c = Chain::new();
    let bound = c.bind();
    let push = c.push(2000);
    let mut s = c.ctx.command_stream().unwrap();
    s.fill_zero(&c.x, 0, c.x.len()).unwrap();
    s.submit_and_wait().unwrap();
    let one: Vec<(&axc_runtime_cuda::BoundKernel, [u32; 3], &[u8])> = vec![(&bound, [(N / 64) as u32, 1, 1], &push)];
    let three: Vec<(&axc_runtime_cuda::BoundKernel, [u32; 3], &[u8])> = (0..3).map(|_| one[0]).collect();
    for (plan, warmup, timed) in [(&one, 3u32, 9u32), (&three, 0, 5), (&one, 2, 1)] {
        let cfg = CudaBenchConfig { warmup_passes: warmup, timed_passes: timed, idle: IdlePolicy::Ignore };
        let expect_each = 2 + u64::from(warmup) + u64::from(timed);

        let (w0, p0, q0) = (s.completed_wait_count(), s.completed_spin_wait_count(), s.event_query_count());
        let spin = axc_runtime_cuda::bench_sync_each_pass_spin(&mut s, plan, &cfg).unwrap();
        let (dw, dp, dq) = (s.completed_wait_count() - w0, s.completed_spin_wait_count() - p0, s.event_query_count() - q0);
        assert_eq!(dw, expect_each, "every wait of the spin mode counts, the bookends included");
        assert_eq!(dp, expect_each, "and every one of them spun");
        assert!(dq >= expect_each, "each spin wait polls at least once: {dq} polls for {expect_each} waits");
        assert_eq!(s.pending_kernel_count(), 0);

        let (w0, p0, q0) = (s.completed_wait_count(), s.completed_spin_wait_count(), s.event_query_count());
        let once = bench(&mut s, plan, &cfg).unwrap();
        assert_eq!(s.completed_wait_count() - w0, 2);
        let sleeping = axc_runtime_cuda::bench_sync_each_pass(&mut s, plan, &cfg).unwrap();
        assert_eq!(s.completed_wait_count() - w0, 2 + expect_each);
        assert_eq!(s.completed_spin_wait_count(), p0, "the other modes never spin");
        assert_eq!(s.event_query_count(), q0, "and never poll");

        for r in [&spin, &once, &sleeping] {
            assert_eq!(r.pass_ns.len(), timed as usize, "one entry per timed pass");
            assert!(r.pass_ns.iter().all(|&t| t > 0));
            assert!(r.min_ns <= r.median_ns && r.median_ns <= r.max_ns);
        }
    }
    assert!(
        axc_runtime_cuda::bench_sync_each_pass_spin(&mut s, &one, &CudaBenchConfig { warmup_passes: 0, timed_passes: 0, idle: IdlePolicy::Ignore })
            .is_err(),
        "zero timed passes is refused in this mode too"
    );
    println!("AT-3120 ran: spin/once/each-pass wait counts checked on 3 plans");
}

#[test]
#[ignore]
fn at_3072_ignore_policy_records_no_idle_report_and_require_is_checked() {
    let Some(_g) = gate("AT-3072") else { return };
    let c = Chain::new();
    let bound = c.bind();
    let push = c.push(0);
    let mut s = c.ctx.command_stream().unwrap();
    let plan: Vec<(&axc_runtime_cuda::BoundKernel, [u32; 3], &[u8])> = vec![(&bound, [1, 1, 1], &push)];
    let r = bench(&mut s, &plan, &CudaBenchConfig { warmup_passes: 0, timed_passes: 3, idle: IdlePolicy::Ignore }).unwrap();
    assert!(r.idle_before.is_none() && r.idle_after.is_none());
    assert!(bench(&mut s, &plan, &CudaBenchConfig { warmup_passes: 0, timed_passes: 0, idle: IdlePolicy::Ignore }).is_err());
    // Require with no waiting: either the device is idle, or DeviceBusy (a vLLM server may be running),
    // or NVML is missing. Never a hang and never a silent pass on a busy device.
    match bench(&mut s, &plan, &CudaBenchConfig { warmup_passes: 0, timed_passes: 1, idle: IdlePolicy::Require { wait_secs: 0 } }) {
        Ok(r) => assert!(r.idle_before.as_ref().is_some_and(|i| i.is_idle()), "Ok means it measured an idle device"),
        Err(CudaError::DeviceBusy { report }) => assert!(!report.is_idle()),
        Err(CudaError::IdleCheckUnavailable) => {}
        Err(other) => panic!("unexpected {other:?}"),
    }
}

// AT-3073
#[test]
#[ignore]
fn at_3073_dropping_every_handle_while_a_launch_is_pending_is_safe() {
    let Some(_g) = gate("AT-3073") else { return };
    let ctx = context();
    let base = process_live_alloc_bytes();
    let mut s = ctx.command_stream().unwrap();
    let size = (N * 4) as u64;
    {
        let art = emit(&fixture_source("cu_inc_chain.axc"), "inc_chain");
        let kernel = ctx.load_kernel(&art, &CudaCompileOptions::default()).unwrap();
        let x = ctx.alloc(size).unwrap();
        let seen = ctx.alloc(size).unwrap();
        let sink = ctx.alloc(size).unwrap();
        let bound = kernel.bind(&[BufferRange::whole(&x), BufferRange::whole(&seen), BufferRange::whole(&sink)]).unwrap();
        let push = Push::new(kernel.meta()).u32("n", N as u32).u32("spin", 30_000_000).build();
        s.dispatch(&bound, [(N / 64) as u32, 1, 1], &push).unwrap();
        assert_eq!(process_live_alloc_bytes(), base + 3 * size);
        drop(bound);
        drop(kernel);
        drop(x);
        drop(seen);
        drop(sink);
    }
    // The stream's pending list is now the only owner: nothing is freed under the running kernel.
    assert_eq!(process_live_alloc_bytes(), base + 3 * size, "buffers stay allocated while work is pending");
    s.submit_and_wait().expect("no fault: the module and buffers outlived the launch");
    assert_eq!(process_live_alloc_bytes(), base, "the bytes come back after submit_and_wait");
    // The device is still healthy.
    let again = ctx.alloc(64).unwrap();
    drop(again);
    assert_eq!(process_live_alloc_bytes(), base);
}

// AT-3073b (B2): two different kernels launched alternately on one stream, each `BoundKernel` and
// `CudaKernel` handle dropped right after its launch. The stream's pending list must keep both modules
// alive (de-duplicated by Arc identity, never by a reusable address), so nothing is unloaded under a
// queued launch and the list holds exactly two entries.
#[test]
#[ignore]
fn at_3073b_alternating_kernels_dropped_after_launch_stay_alive() {
    let Some(_g) = gate("AT-3073b") else { return };
    let ctx = context();
    let src = fixture_source("cu_inc_chain.axc");
    let ka = ctx.load_kernel(&emit(&src, "inc_chain"), &CudaCompileOptions::default()).unwrap();
    let kb = ctx.load_kernel(&emit(&src, "add_two"), &CudaCompileOptions::default()).unwrap();
    let size = (N * 4) as u64;
    let (x, seen, sink) = (ctx.alloc(size).unwrap(), ctx.alloc(size).unwrap(), ctx.alloc(size).unwrap());
    let push_a = Push::new(ka.meta()).u32("n", N as u32).u32("spin", 300_000).build();
    let push_b = Push::new(kb.meta()).u32("n", N as u32).build();
    let mut s = ctx.command_stream().unwrap();
    s.fill_zero(&x, 0, size).unwrap();
    let groups = [(N / 64) as u32, 1, 1];
    for _ in 0..4 {
        let a = ka.bind(&[BufferRange::whole(&x), BufferRange::whole(&seen), BufferRange::whole(&sink)]).unwrap();
        s.dispatch(&a, groups, &push_a).unwrap();
        drop(a); // a fresh BoundKernel is then free to reuse this one's address
        let b = kb.bind(&[BufferRange::whole(&x)]).unwrap();
        s.dispatch(&b, groups, &push_b).unwrap();
        drop(b);
    }
    drop(ka);
    drop(kb);
    assert_eq!(s.pending_kernel_count(), 2, "one entry per distinct kernel, however many launches");
    s.submit_and_wait().expect("no fault: both modules outlived their queued launches");
    assert_eq!(s.pending_kernel_count(), 0);
    let mut out = vec![0u8; N * 4];
    s.read(&x, 0, &mut out).unwrap();
    assert!(u32s(&out).iter().all(|&v| v == 12), "4 rounds of +1 then +2");
}

// AT-3075
#[test]
#[ignore]
fn at_3075_a_context_made_on_one_thread_is_used_on_another() {
    let Some(_g) = gate("AT-3075") else { return };
    let ctx = context();
    let h = std::thread::spawn(move || {
        let art = emit(&fixture_source("cu_inc_chain.axc"), "inc_chain");
        let kernel = ctx.load_kernel(&art, &CudaCompileOptions::default()).unwrap();
        let x = ctx.alloc((N * 4) as u64).unwrap();
        let seen = ctx.alloc((N * 4) as u64).unwrap();
        let sink = ctx.alloc((N * 4) as u64).unwrap();
        let bound = kernel.bind(&[BufferRange::whole(&x), BufferRange::whole(&seen), BufferRange::whole(&sink)]).unwrap();
        let push = Push::new(kernel.meta()).u32("n", N as u32).u32("spin", 0).build();
        let mut s = ctx.command_stream().unwrap();
        s.write(&x, 0, &bytes_u32(&vec![9u32; N])).unwrap();
        s.dispatch(&bound, [(N / 64) as u32, 1, 1], &push).unwrap();
        let mut out = vec![0u8; N * 4];
        s.read(&x, 0, &mut out).unwrap();
        u32s(&out)
    });
    let v = h.join().expect("thread B must not panic");
    assert!(v.iter().all(|&e| e == 10));
}

// AT-3074: a sticky error poisons the device for every context in the process. It runs in a
// child process, because poisoning is process-global and would break every other test.
#[test]
#[ignore]
fn at_3074_an_out_of_bounds_kernel_poisons_the_device_in_a_child_process() {
    let Some(_g) = gate("AT-3074") else { return };
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new(exe)
        .args(["at_3074_child", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env("AXC_CUDA_CHILD", "1")
        .env("AXC_ENABLE_CUDA_TESTS", "1")
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "child failed:\n{stdout}\n{stderr}");
    assert!(stdout.contains("AT-3074 child executed"), "the child must prove it ran:\n{stdout}");
    assert!(stdout.contains("1 passed"), "{stdout}");
}

#[test]
#[ignore]
fn at_3074_child() {
    if std::env::var("AXC_CUDA_CHILD").as_deref() != Ok("1") {
        return; // only meaningful when spawned by the parent test
    }
    let ctx = context();
    let second = context();
    let art = emit(&fixture_source("cu_inc_chain.axc"), "oob_write");
    let kernel = ctx.load_kernel(&art, &CudaCompileOptions::default()).unwrap();
    let buf = ctx.alloc(4096).unwrap();
    let bound = kernel.bind(&[BufferRange::whole(&buf)]).unwrap();
    let mut s = ctx.command_stream().unwrap();
    s.dispatch(&bound, [1, 1, 1], &[]).expect("a launch is asynchronous: the fault shows at the wait");
    let err = s.submit_and_wait().expect_err("an out-of-bounds store must fault");
    println!("AT-3074 first error: {err}");
    assert!(matches!(err, CudaError::Driver { .. }), "{err:?}");
    // Every later call on this context, a second context, and an existing stream is refused.
    assert!(matches!(ctx.alloc(256), Err(CudaError::ContextPoisoned { .. })));
    assert!(matches!(second.alloc(256), Err(CudaError::ContextPoisoned { .. })));
    assert!(matches!(ctx.command_stream(), Err(CudaError::ContextPoisoned { .. })));
    assert!(matches!(s.dispatch(&bound, [1, 1, 1], &[]), Err(CudaError::ContextPoisoned { .. })));
    // W9: a context created AFTER the fault is refused too.
    match CudaContext::new(CudaContextOptions::default()) {
        Err(CudaError::ContextPoisoned { .. }) => {}
        Err(other) => panic!("a late context must get ContextPoisoned, got {other:?}"),
        Ok(_) => panic!("a late context must get ContextPoisoned, got a context"),
    }
    println!("AT-3074 child executed");
}

// AT-3122 (R5.1): a spin wait reports a fault. A child process, like AT-3074 (poisoning is process-global).
#[test]
#[ignore]
fn at_3122_spin_wait_reports_a_fault_in_a_child_process() {
    let Some(_g) = gate("AT-3122") else { return };
    let exe = std::env::current_exe().unwrap();
    let out = std::process::Command::new(exe)
        .args(["at_3122_child", "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env("AXC_CUDA_CHILD", "1")
        .env("AXC_ENABLE_CUDA_TESTS", "1")
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "child failed:\n{stdout}\n{stderr}");
    assert!(stdout.contains("AT-3122 child executed"), "the child must prove it ran:\n{stdout}");
    assert!(stdout.contains("1 passed"), "{stdout}");
}

#[test]
#[ignore]
fn at_3122_child() {
    if std::env::var("AXC_CUDA_CHILD").as_deref() != Ok("1") {
        return; // only meaningful when spawned by the parent test
    }
    let ctx = context();
    let art = emit(&fixture_source("cu_inc_chain.axc"), "oob_write");
    let kernel = ctx.load_kernel(&art, &CudaCompileOptions::default()).unwrap();
    let buf = ctx.alloc(4096).unwrap();
    let bound = kernel.bind(&[BufferRange::whole(&buf)]).unwrap();
    let mut s = ctx.command_stream().unwrap();
    s.dispatch(&bound, [1, 1, 1], &[]).expect("a launch is asynchronous: the fault shows at the wait");
    let (waits, spins) = (s.completed_wait_count(), s.completed_spin_wait_count());
    let err = s.submit_and_wait_with(HostWait::Spin).expect_err("an out-of-bounds store must fault");
    println!("AT-3122 first error: {err}");
    assert!(matches!(err, CudaError::Driver { .. }), "{err:?}");
    assert!(matches!(s.submit_and_wait_with(HostWait::Spin), Err(CudaError::ContextPoisoned { .. })));
    assert!(matches!(s.dispatch(&bound, [1, 1, 1], &[]), Err(CudaError::ContextPoisoned { .. })));
    assert!(matches!(ctx.alloc(256), Err(CudaError::ContextPoisoned { .. })));
    assert_eq!((s.completed_wait_count(), s.completed_spin_wait_count()), (waits, spins), "a failed wait completes nothing");
    println!("AT-3122 child executed");
}
