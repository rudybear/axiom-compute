# R5 — small-matrix matvec gap: spin-wait bench mode and a static SASS investigation

**Status:** PROPOSED (r1), for both design reviewers. No code before both APPROVE (CLAUDE.md hard rule 4).
**Author:** Architect agent
**Date:** 2026-12-20
**Branch:** `feat/cuda-backend`, base `85f58ed` (the commit the engine pins)
**AT range:** AT-3120 … AT-3139. The highest AT in the tree before this milestone is AT-3119
(`grep -rhoiE 'AT[-_][0-9]{4}'` over `*.md *.rs *.json *.sh *.py *.yml`; CU reserved AT-3040 … AT-3119).
AT-3135 … AT-3139 are unassigned spares.
**Requester:** the LLM engine (`/home/rudybear/sources/axiom-llm-engine`, read-only here), request R5 in its
`docs/AXC_REQUESTS.md` and its `DESIGN.md` (revisions 6.12, 6.13, 6.20, 6.29; search "R5").
**Stages:** R5.1 spin-wait bench mode (item a) → R5.2 static investigation tool and report (item c, no GPU) →
R5.3 emitter change for hypothesis H1, behind an option whose default changes nothing → R5.4 candidate port
sources and harness switches → R5.5 hand-off packet for the engine's pre-registered session. Each stage has an
exit (§8). Stages R5.3 and R5.4 run only if R5.2 supports their hypothesis.

---

## 0. Ground rules (apply to every stage)

1. **No timing in this repository.** No test, script or report of this milestone measures, asserts or
   reports a kernel or pass time. The workstation GPU is shared and is used for correctness only. Every
   acceptance test below is either host-only, static (NVRTC and `cuobjdump`, CPU only), or a GPU
   correctness test (bit-exact or tolerance-bounded). No test may depend on how long anything took.
2. **Performance claims are made only by the engine's pre-registered session on the DGX Spark (gx10, GB10,
   sm_121)** under rule 2's protocol for later pins: 12 rounds, median of 12 = mean of the 6th and 7th sorted
   values, score min(r, r/c), SE by a fixed-seed bootstrap over rounds (10,000 resamples, seed 0), an item
   passes at floor + 2 SE, fails below floor − 2 SE, and is INDETERMINATE between (engine `DESIGN.md`,
   "Ruling 2", revision 6.20/6.21, lines 2157-2170). This repository supplies kernels, switches and static
   evidence; it never states that a change is faster.
3. **No pin move.** The engine pins `85f58ed`. Only an Architect revision in the engine repository moves the
   pin. Nothing here is pushed (local commits only, as for CU).
4. **No ssh.** The Spark is not used by this milestone's agents.
5. **No change that alters the result of an existing kernel.** Every change in this milestone either leaves
   the emitted CUDA text of every existing kernel byte-identical by default (R5.3), adds new files (R5.4), or
   touches only the host bench path (R5.1). Where a candidate changes the computation, the new kernel must be
   bit-identical to the current one on CUDA (integer-only changes) and inside §9 of `CU-cuda-backend.md` on
   Vulkan.
6. **No new language feature.** None of the ranked hypotheses needs one (§5 says so per hypothesis). A
   funnel-shift or sign-extension builtin (mentioned in the spike's diagnosis, rank 3 there) is out of scope.

---

## 1. The problem, and the evidence exactly

Every figure below is quoted from a file; the path is given. "Median" means the engine's convention (mean of
the two middle values) unless "upper median" is written. Ratios are hand-written time / compiled time, so a
ratio below 1 means the compiled `.axc` kernel is slower.

### 1.1 The measurement of record (engine, rule 2, protocol v2, session s1_a1)

`axiom-llm-engine/reference/results/m2/rule2_v2/s1_a1/analysis.txt` (2026-12-20, gx10, pin `85f58ed`, six kept
rounds; score = min(r, r/c); kernel time only, "once" waiting on both sides):

| item | r | c | r/c | score | cross-check x (each-block / each-pass) |
|---|---|---|---|---|---|
| Q4_K 4096x4096 | 0.9829 | 1.0081 | 0.9750 | 0.9750 | 0.9858 |
| **Q4_K 1024x4096** | 0.9347 | 0.9990 | 0.9356 | **0.9347** | 0.9583 |
| Q4_K 12288x4096 | 0.9859 | 0.9999 | 0.9859 | 0.9859 | 0.9832 |
| Q4_K 4096x12288 | 0.9769 | 1.0006 | 0.9763 | 0.9763 | 0.9761 |
| **Q6_K 1024x4096** | 0.9547 | 0.9887 | 0.9656 | **0.9547** | 0.9819 |
| Q6_K 4096x12288 | 0.9725 | 0.9911 | 0.9813 | 0.9725 | 0.9829 |
| Q6_K 151936x4096 | 0.9794 | 0.9904 | 0.9888 | 0.9794 | 0.9973 |
| whole token (C) | 0.9809 | 0.9968 | 0.9840 | 0.9809 | 0.9798 |

Q4_K 1024x4096 per-round r: 0.9268, 0.9426, 0.9494, 0.9216, 0.9436, 0.9261. Floors: 0.93 per class, 0.95 for
the token. The MemFree band of the session: 61.6 to 62.5 GB (same file, first line).
`reference/results/m2/M2_REPORT.md` line 42: "one standard error above it (SE 0.0047 over rounds)", leave-one-out
below the floor in 3 of 6, bootstrap P(score ≥ 0.93) about 0.55, 95 % interval 0.9206 to 0.9436, lower median
0.9268. The only permitted wording of the result is the one in `docs/AXC_REQUESTS.md` (R5, status entry) and
engine `DESIGN.md` ruling 2: "0.935 of the hand-written CUDA C on the small Q4_K class (a 6.5% gap, at the
floor within noise), 0.955 on the small Q6_K class (4.5%), 0.972 to 0.986 on the other classes, and 0.981 on the
whole token". R5's own acceptance is ≥ 0.95 on both small classes (engine `docs/AXC_REQUESTS.md` line 72);
both are short of it (status entry, line 127).

### 1.2 The earlier controls (CU3)

`.pipeline/benchmarks/cuda/CU3-RESULTS.md`, "Post-hoc controls" (one session, no verdict), table at lines
130-145: `mv_sm121 / axc_each` Q4_K 1024x4096 **0.9164**, Q6_K 1024x4096 **0.9281**; lowest single rounds 0.9040
and 0.9166; large classes 0.9667 to 0.9830 in that column. This is the basis of the engine's original R5 text
(0.916 / 0.928).

### 1.3 The R5 experiments (exploratory, post hoc, unmerged)

Branch `spike/r5` (local, `f9bf391`, `c703552`, `186455a`) in the worktree
`/tmp/claude-1000/s/439074639991/scratchpad/r5wt`; summaries
`/tmp/claude-1000/s/439074639991/scratchpad/cu/r5_experiments.json` (timed sessions s1-s6) and
`.../cu/r5_diagnosis.json` (SASS, no timing). They are scratch files, not evidence of record (engine
`DESIGN.md` line ~3640: "Neither is a pass of record"). Protocol: upper median of 21 passes after 3 warm-ups,
6 rounds (s6: 10), sides interleaved, order reversed on even rounds; every variant checked against the f64
oracle first (worst 4.505e-7). Figures for s1, s2, s5 and s6 below are the `median_true` field (engine
convention). Figures for s3 and s4 are the spike's own summary values (`E4_s3.summary`,
`fix_evaluation_s4.headline_medians_6_rounds`, the s4 split "medians of three"), in the spike tool's convention;
they were not recomputed for this design.

- **Wait mode.** s1, `E1_E2_s1.tables`: Q4_K 1024x4096 kernel-only (both "once") **0.9453**; both spinning
  0.9419; both sleeping 0.9484; CU3's structure (mv spins, harness sleeps) 0.9176. Q6_K 1024x4096: 0.983, 0.984,
  0.988, 0.9481. Per-pass extra time of a sleeping wait over "once": harness 14.46 µs (Q4) / 13.44 µs (Q6), `mv`
  18.13 / 15.20 µs; a spinning harness wait −1.2 / −0.03 µs (noise). The engine's reading (`AXC_REQUESTS.md`
  lines 87-93): the wait asymmetry is about 2.4 (Q4) / 3.6 (Q6) points of CU3's controls.
- **Ruled out.** Runtime and launch path: the same cubin in `mv`'s host loop against the harness, once mode,
  1.0054 (Q4) / 1.0121 (Q6). Occupancy (`E3_s2`): `mv` capped to 40 registers (6 blocks/SM) against axc (6
  blocks/SM) 0.9383; `mv` lr224 against axc lr224 (6 vs 6) 0.9257; `mv` lr224 / `mv` lr256 1.0003. Toolchain and
  ABI (`Q4_bisection_s5_s6.s5`): `mv`'s own `q4_v32<256>` source compiled by NVRTC behind the axc ABI ("mvt")
  against `mv`: 0.9987.
- **Q4 bisection, in `mv`'s host loop ("xb" placement), `Q4_bisection_s5_s6`.** Variants are hand edits of the
  generated `.cu` (`r5wt/experiments/r5/q4var/*.cu`): a0 = committed; a1 = no `__launch_bounds__`; a2 = no
  guards; a2m = no guard 1 (`m == 0` return); a2k = no guard 2 (`k % 256` return); a4 = a1 + a2 + `y
  __restrict__`. s6 (10 rounds): mv/a0 0.9291, mv/a4 0.9568; speed-ups a0/a1 1.0069, a0/a2 1.0160, a0/a2m
  1.0161, a0/a2k 1.0041, a0/a4 1.0298. s5: mv/mvt 0.9987, a0/a4 1.0213. So, in that placement, about 3 points
  are prologue and signature (guards, launch bounds) and **about 4.3 points (mv/a4 0.9568 against mv/mvt
  0.9987) lie between a4 and mvt**, i.e. in the loop body and epilogue. The engine quotes "2.5 to 3.5 points of
  Q4_K's loop body" unexplained (`AXC_REQUESTS.md` line 108); the spike's own attribution table gives
  "2.5-3.5" (`attribution_small_class_gap`) and its s6 conclusion "~3.5-4". The figures differ by placement and
  convention; this design does not pick one, it explains the static difference between a4 and mvt (§4).
- **Fix evaluation in the harness (s4, `fix_evaluation_s4.headline_medians_6_rounds`).** Guard-1 fold into
  `nch = 0` plus the Q6 funnel-shift rewrite: Q4 small cur/fix 1.0131 (0.997-1.033); Q4_K 4096x12288 cur/fix
  **0.9937, below 1 in all six rounds**; pass C 0.9981; removing `__launch_bounds__` on top: Q4_K 4096x12288
  fix/fixlb 1.0100 (1.003-1.023), pass C 1.0054, Q4 small 1.0016. Q6 small cur/fix 1.0032 once, 1.0138 spinning.
- **Machine state.** s4 rounds 1-3 against 4-6 (a foreign GPU job in between, MemFree 16 → 7 GiB): Q4 small
  mv/cur 0.944 against 0.985 (`fix_evaluation_s4.machine_state_caveat`).
- **Q6 rewrite (`E4_s3`, `E5_binary_facts`).** Realignment through `win[8]` compiles to a select ladder: loop
  322 SASS instructions, 48 registers; the funnel-shift rewrite (`r5wt/experiments/r5/q6k_matvec_v14_r5.axc`)
  238 instructions, 40 registers; small current/rewrite 1.0227 (s3, xb placement), +0.3 % once / +1.4 % spinning
  in the harness (s4).

### 1.4 What the Architect read statically for this design (preliminary; R5.2 reproduces it)

From the spike's committed disassembly (`r5wt/experiments/r5/q4var/a0.s`, `a4_all.s`, `mvt.s`, NVRTC 13.0.88,
sm_121, the runtime's options), split with the spike's `r5/tools/sass_regions.py` and counted by opcode. No GPU
was used.

| | a0 (committed) | a4 (guards, launch bounds removed) | mvt (mv source, axc ABI) |
|---|---|---|---|
| registers (`cuobjdump -res-usage`) | 40 | 40 | 44 |
| prologue / loop / epilogue instructions | 42 / 291 / 43 | 29 / 291 / 46 | 28 / 295 / 47 |
| loop: SEL / ISETP / LDC | 15 / 13 / 3 | 15 / 13 / 3 | 5 / 9 / 1 |
| loop: SHF / IMAD / IADD3 | 46 / 13 / 14 | 46 / 13 / 14 | 54 / 21 / 18 |
| loop index of the weight LDGs / first x LDG | 17, 18 / 110 | 17, 18 / 110 | 12, 17 / 95 |

The a4 and mvt loops differ in three places:

1. **Scale decode.** `a4_all.s` loop indices 52-68 (the `jj < 2` path, 17 instructions) and 69-99 (the
   `jj ≥ 2` path, 31) against `mvt.s` 48-60 (13) and 61-84 (24). The excess is `ISETP.GE.U32 … 0x20` / `0x18`
   feeding `SEL Rd, Rs, RZ, !P` after each variable `SHF.R.U32.HI`: ten SELs and four ISETPs, one SEL for each
   of the ten variable-amount `lshr` calls of the decode (`q4k_matvec_v32_lr256_bd256.cu` lines 157-168). They
   are the emitter's clamp for a non-literal shift amount (`crates/axc-codegen-cuda/src/emit.rs:733-759`,
   prelude `axc_lshr`, design `CU-cuda-backend.md` §5.1). `mv` builds a 64-bit `lo = h1 | h2 << 32` and uses
   `SHF.R.U64` without a clamp (`mv.cu` q4_lane, lines 121-132). A warp of the small class has lanes on both
   sides of `jj < 2`, so it executes both paths: about 11 more issue slots per warp, all before the first x
   load.
2. **Weight address.** a4 reloads the `w` base from the constant bank inside the loop (`@!P1 LDC.64 R12,
   c[0x0][0x388]`, index 7, feeding the weight `LDG` at 18; a second predicated LDC for the straddle header at
   11). mvt computes a 64-bit row pointer once in the prologue (`LEA R36 / LEA.HI.X R37`, `mvt.s` 0x150-0x160)
   and uses it from a register (weight LDG at index 12). Cause, as far as reading shows: the port indexes
   `w[rbase + vi]` with a 32-bit `u32` sum, so the address cannot be split into a loop-invariant row pointer;
   NVVM then rematerialises the parameter.
3. **x addresses.** a4 forms one 64-bit base and uses immediate offsets (+0x10 … +0xb0); mvt forms one
   `IMAD.WIDE` per x load. Here a4 is cheaper (fewer IMADs), which offsets part of 1 and 2 in the counts.

In a0 the prologue issues `LDCU`, `ISETP`, `@!P0 EXIT` (guard 1) **before** `S2R SR_TID.X` (`a0.s`
0x0010-0x0040); mvt issues `S2R` first. The x-load order of a4 and mvt is similar (110, 111, 117, 155, 160,
192, 204, 206 against 95, 99, 108, 149, 157, 193, 205, 207); the spike's remark that axc "clusters its 8 x
loads where mv interleaves them" (s6 conclusion) was made against the nvcc-built `mv` and is not visible in
the a4/mvt pair. R5.2 must settle it.

### 1.5 What is not known, and why the investigation is static first

The a4/mvt static difference is small (loop 291 against 295 instructions, and partly in a4's favour), yet
the timed difference in xb placement was about 4.3 points. Raw instruction counts therefore cannot explain it.
On the small class every warp runs at most one loop iteration (K = 4096: 144 vectors per row, `nch = 5`,
step 8 warps; warps 0-3 full, warp 4 with 16 active lanes, warps 5-7 none), so a block's time is close to the
length of one dependent chain: prologue → weight load → shuffles → decode → x loads → FMAs → reduction →
barrier → store. What the static method can establish is how many instructions each side puts on that chain
and where the long-latency operations sit on it. It cannot convert that into time. If the chain analysis does
not separate a4 from mvt, the static method is exhausted, and that is reported as such (exit R5.2-B, §8).

---

## 2. Scope

**In scope.**
- (a) A spin-wait bench mode in the runtime's bench path and the pinned harness, with a test that counts host
  waits (§3).
- (c) The static investigation of the Q4_K 1024x4096 residual: a tool, a report, and ranked hypotheses (§4, §5);
  for the hypotheses R5.2 supports, the code or `.axc` change, delivered so that the engine can A/B it from one
  pin (R5.3, R5.4).
- Q6_K 1024x4096 as a secondary target (hypothesis H5), because it is also below R5's 0.95 acceptance in the
  session of record (0.9547 ≥ 0.95, but r/c 0.9656 and the cross-check 0.9819 say it is the smaller of the two
  gaps).

**Out of scope.**
- Item (b) of the engine's request (adopting port-source changes) is the engine's decision under its
  pre-registered session; this milestone only provides the candidates.
- The 1.5-2.5 % deficit common to the large classes, except where a hypothesis here touches it (H1, H5 run in
  every class's loop, and the risk statement covers it).
- Any new language feature, CUDA graphs, dynamic shared memory, launch-path changes (ruled out, §1.3).
- Going beyond `mv` (for example hoisting the x loads above the decode, or an x-load prefetch). Listed in §5 as
  H6 for later; it changes register pressure and is not needed to match `mv`.
- Vulkan/SPIR-V codegen. Nothing in this milestone changes SPIR-V output (AT-3130 enforces byte identity).

---

## 3. Item (a): the spin-wait bench mode

### 3.1 Why

In each-pass mode the harness waits on its stream's sync event, created with
`CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING` (`crates/axc-runtime-cuda/src/ffi.rs:26-27`,
`stream.rs:79`, waited with `cuEventSynchronize` at `stream.rs:257-264`): the host thread sleeps. `mv`'s
`--sync each` spins (`mv.cu` header lines 16-22). In each-pass mode the start event of pass n+1 is recorded on
an idle stream after the host wakes, so the host's wake-up and its path to the first `cuLaunchKernel` are inside
the timed interval. The engine wants each side's each-pass cross-check matchable from either side: `mv` already
has `--sync each-block` (sleeping); the harness needs a spinning mode (engine `AXC_REQUESTS.md` item (a),
`DESIGN.md` line 3533).

### 3.2 API (signatures only; `crates/axc-runtime-cuda`)

```rust
// src/ffi.rs — one new driver entry point, resolved like the others (and stubbed in `fake`).
event_query = "cuEventQuery"(ev: Handle);
pub(crate) const CUDA_ERROR_NOT_READY: CuResult = 600;

// src/stream.rs
/// How the host thread waits for a stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostWait {
    /// `cuEventSynchronize` on the blocking-sync event: the thread sleeps (the existing behaviour).
    Sleep,
    /// Poll `cuEventQuery` on the same event until it is complete: the thread spins.
    Spin,
}

impl CommandStream {
    /// Wait for everything enqueued on this stream with the given wait primitive.
    /// `submit_and_wait()` stays and is `submit_and_wait_with(HostWait::Sleep)`.
    pub fn submit_and_wait_with(&mut self, how: HostWait) -> Result<(), CudaError>;
    /// Completed waits that used `HostWait::Spin` (test accessor; a subset of `completed_wait_count`).
    #[doc(hidden)] pub fn completed_spin_wait_count(&self) -> u64;
    /// `cuEventQuery` calls made by spin waits on this stream, including the final one (test accessor).
    #[doc(hidden)] pub fn event_query_count(&self) -> u64;
}

// src/bench.rs
/// As `bench_sync_each_pass`, but every host wait of the benchmark spins (`HostWait::Spin`).
pub fn bench_sync_each_pass_spin(
    stream: &mut CommandStream,
    plan: &[(&BoundKernel, [u32; 3], &[u8])],
    cfg: &CudaBenchConfig,
) -> Result<CudaBenchResult, CudaError>;
```

`bench_impl`'s `sync_each_pass: bool` becomes a private enum `PassSync { Once, EachSleep, EachSpin }` (no magic
integers; the spike's `mode: u8` is not reused). `lib.rs` re-exports `HostWait` and `bench_sync_each_pass_spin`.

### 3.3 Semantics

- **Which waits spin.** In `EachSpin`, every wait `bench_impl` makes spins: one after each warm-up pass, the
  wait after the warm-up passes, one after each timed pass, and the wait after the timed passes. The count is
  the same as `bench_sync_each_pass`'s: 2 + warm-up + timed. `elapsed_ns` (`stream.rs:37-53`) keeps its
  `cuEventSynchronize` on the end event; it runs after all passes and is outside every timed interval.
  `bench` and `bench_sync_each_pass` are unchanged, wait for wait.
- **The poll.** `cuEventRecord(sync_event, stream)`, then loop: `rc = cuEventQuery(sync_event)`; count the
  call; `rc == CUDA_SUCCESS` → done; `rc == CUDA_ERROR_NOT_READY` → `std::hint::spin_loop()` and poll again
  (never `ctx.check` it: 600 is not an error and must not reach the poisoning path); any other `rc` → the error
  path. No sleep, no yield, no timeout (the sleeping wait has no timeout either; see open question Q4).
- **Error path: identical to `wait()`** (`stream.rs:271-287`): `ctx.check("cuEventQuery", rc)` (poisons on a
  sticky code), then `cuStreamSynchronize`; on its success `clear_pending()`, on its failure `leak_pending()`;
  return the first error. A failed wait increments no counter. Factor the shared tail of `wait()` into one
  private function so the two paths cannot drift.
- **Counters.** A successful spin wait increments `completed_waits` and `completed_spin_waits`; every
  `cuEventQuery` call increments `event_queries` (also on the error path). The counters are host-side integers,
  never timings.
- **Thread and context.** `submit_and_wait_with` calls `self.ctx.enter()` first, like `submit_and_wait`.

### 3.4 The harness (`crates/axc-runtime-cuda/examples/matvec_pass.rs`)

- `--sync once|each-pass|each-pass-spin`. `once` stays the default (the pre-registered structure); `each-pass`
  keeps its meaning (sleeping), so the CU3 and rule-2 records stay comparable. The parsed value becomes an
  enum `SyncMode { Once, EachPass, EachPassSpin }` (replacing `sync_each_pass: bool`).
- The output JSON's `"sync"` field takes `"once" | "each-pass" | "each-pass-spin"`, and a new object
  `"host_waits": {"total": N, "spin": N, "event_queries": N}` records the stream's counter deltas over the
  benchmark call (counts only). USAGE text updated.
- No other harness behaviour changes (oracle checks before timing, idle policy, holes).

### 3.5 Documentation

`CHANGELOG.md` (R5 entry), the doc comments of `bench.rs`, and the "CUDA test execution" section of
`CLAUDE.md`: one line naming `--sync each-pass-spin` and AT-3120.

---

## 4. Item (c): the static investigation (R5.2)

### 4.1 Tooling

A new host-only example `crates/axc-runtime-cuda/examples/r5_static.rs` (`[[example]] name = "r5_static"`,
`test = true`, like `matvec_pass`), which never creates a CUDA context:

```
r5_static build  --nvrtc PATH --arch sm_121 --out DIR
                 [--port q4|q6] [--lr N --tpb N] [--source FILE.axc] [--shift-lowering guarded|funnel]
                 [--mv PATH/mv.cu --mv-sha256 HEX]
r5_static report --a DIR/A.sass --b DIR/B.sass --lanes q4:1024:4096:256 --json OUT.json
```

- `build` emits CUDA C through the same textual path as the harness (`axc_driver::substitute_strategy_holes`,
  then the CUDA emitter), compiles it with `axc_runtime_cuda::nvrtc::Nvrtc::open(PATH)` and
  `nvrtc_options(CompiledImage::Cubin { arch: (12, 1) }, &CudaCompileOptions::default())` (the runtime's exact
  options, `src/nvrtc.rs:77-92`), writes `.cu`, `.cubin`, `cuobjdump -sass` and `cuobjdump -res-usage` output.
  NVRTC is a CPU library; no GPU is involved.
- For the reference it slices the device code of the engine's `experiments/e0_cuda/mv.cu` (read only, from the
  engine checkout given by `--mv`) from the line `typedef unsigned int u32;` through the end of `q6_v14`, appends
  explicit instantiations `q4_v32<256,1,XF>`, `q4_v32<160,1,XF>`, `q6_v14<256,1,XF>`, `q6_v14<384,1,XF>`, and
  compiles them with the same NVRTC and options. It refuses to run unless the file's SHA-256 equals
  `--mv-sha256` (today `16427d779e2b43b59f7da85a67d0ab9052512585ab079deceac431c999e82d47`). The engine's comment
  (`mv.cu` lines 12-15) says the device code is byte-for-byte that of `d68695e`, and the engine records SASS
  hashes of these instances (`tools/sass_hash.py`, `s1_a1/sass_check.json`). Whether this NVRTC build matches
  the nvcc-built `mv_sm121` that was timed is checked only as far as the engine's recorded normalised hashes
  allow (step S0.3).
- `report` splits each SASS listing into basic blocks (branch targets, `BSSY`/`BSYNC`, `EXIT`), names the
  regions (prologue, loop head, decode A, decode B, x/FMA block, epilogue, lane-0 tail, divergent-shuffle
  fallback), and computes the quantities of §4.3. It fails closed (non-zero exit, message naming the line) on
  any opcode or operand form its dependency parser does not know.
- NVRTC 13.0.88 is the Spark's version (`r5_diagnosis.json`, `scope_and_method.toolchain_reproduction`). A local
  copy is at `/usr/local/lib/ollama/mlx_cuda_v13/libnvrtc.so.13.0.88`; `cuobjdump` 12.9 is at
  `/usr/local/cuda/bin` and reads sm_121 cubins (checked for this design with `-res-usage` on the spike's
  cubins).

### 4.2 What to diff (Q4_K 1024x4096: lr 256, tpb 1; also lr 160 for the 4096x4096 and 12288x4096 classes)

Side A is the emitted kernel; side B is `mv`'s `q4_v32<256,1,XF>`. Additionally the spike's a4 and mvt, rebuilt
from source by the tool, as the "residual pair". For each pair the report lists:

1. **Loop structure.** Loop bounds form (`ch < nch` against `32 * ch < nv`), trip count per warp class, which
   blocks are loop-invariant, what is hoisted to the prologue, unroll decisions (the `kk`/`i` loops must be fully
   unrolled on both sides: count FFMA/FADD/I2FP = 35/33/36 per loop body in today's reading).
2. **Load widths and positions.** Every `LDG`/`LDS`/`LDC`/`LDCU`: width (`.128`, `.64`, `.32`), cache
   qualifier (`.CONSTANT`), predicate, loop index, and the register it feeds. Today: 10 `LDG.E.128.CONSTANT` per
   loop on both sides.
3. **Dequantisation arithmetic.** The decode region instruction by instruction: shift forms (`SHF.R.U32.HI`
   with variable amount + clamp `SEL` against `SHF.R.U64`), `LOP3` masks, `I2FP`, `HADD2.F32` (f16 → f32),
   `FMUL` of `d * sc`.
4. **Register count, and live registers at the first x LDG** (from the dependency pass).
5. **Branchless selects.** Every `SEL`/`FSEL`, with the source construct it comes from (the `first ? e : g`
   selects exist on both sides; the shift clamps only on A).
6. **Bounds, guard and short-circuit code the emitter adds:** guard 1 (`m == 0`), guard 2 (`k % 256`), the row
   clamp, the `__launch_bounds__` effect on the epilogue (the spike reports a reload of `SR_CgaCtaId` after the
   barrier), `__builtin_assume_aligned`, `&&` lowering (`ISETP … .OR`/`.AND` chains), `axc_div`/`axc_rem`
   (none expected: every divisor in the ports is a literal).
7. **Parameter access.** Constant-bank offsets and every in-loop reload of a parameter (today: two predicated
   `LDC.64 c[0x0][0x388]` in A's loop).

### 4.3 How to attribute without a timing

All quantities are per row of the small class, from the lane map (exact, computed from the port's index math
for M = 1024, K = 4096, lr = 256: which warps iterate, which lanes are `act`, `code_lane`, `first`, `jj < 2`).

- **E — executed warp-instructions per row.** Σ over the 8 warps of each basic block's instruction count ×
  whether that warp executes it (a divergent region is executed by a warp if any of its lanes takes it). The
  tool checks flow consistency (for every block, executions in = executions out) and refuses inconsistent
  weights.
- **C — the critical chain of warp 0** (it also runs the final reduction). Build the register, uniform-register
  and predicate def-use graph over warp 0's executed instruction sequence; report the longest path from entry
  to (i) the first weight `LDG`, (ii) the last x `LDG`, (iii) the `STG` of `y`. Each path is reported as a vector
  of counts by class — ALU, `I2FP`/conversion, `SHFL`, `LDC`/`LDCU`, `S2R`, `LDG`, `LDS`/`STS`, `BAR` — with no
  latency attached. A second, clearly labelled column uses a fixed latency table given in the report (ALU 4,
  others as parameters), only to rank, never to predict time.
- **P — issue position.** Instructions issued before the first weight `LDG` and before the last x `LDG`,
  counting the prologue.
- **Attribution rule.** A static difference is "attributed" to a construct when a single-construct edit of A
  (the variants in §5) moves E, C or P toward B by the amount the diff shows, and leaves every other region's
  opcode sequence unchanged. A hypothesis is **statically supported** if its variant shortens C(ii) or C(iii)
  or reduces P before the x loads; **statically refuted** if its variant leaves C and P unchanged; and
  **not decidable statically** otherwise. The report never converts these counts into microseconds or
  percentages.

### 4.4 Steps (each falsifiable)

- **S0.1** Rebuild the five committed kernels (`.pipeline/benchmarks/cuda/kernels/*.cu`) from the examples with
  their holes: the `.cu` must be byte-identical to the committed files, and the cubins built with NVRTC
  13.0.88 must equal the committed `.cubin` files byte for byte (the diagnosis claims this). If not, stop: the
  static basis differs from what was timed.
- **S0.2** Rebuild a0, a4 and mvt from `r5wt/experiments/r5/q4var/*.cu` (copied into the report directory, with
  their SHA-256) and confirm they equal the spike's cubins (`r5_experiments.json`, `binaries_sha256`). If not,
  the spike's timed bisection does not refer to these binaries and the report must say so.
- **S0.3** Compare the tool's `mv` build SASS with the engine's recorded SASS hashes, if the normalisation of
  `tools/sass_hash.py` can be reproduced from the engine repo without running anything there (read only). If it
  cannot, record "not verified" (the diagnosis's E5 states equality modulo branch targets for the gx10 binary,
  `r5_experiments.json`, `E5_binary_facts`).
- **S1** The diff of §4.2 for (committed, `mv`) and (a4, mvt), at lr 256 and lr 160, and for Q6 lr 256 / bd 512
  / lr 384 against `q6_v14<256>` / `<384>`.
- **S2** E, C, P for each, and for each variant of §5 (built by the tool from candidate sources or emitter
  options; no GPU).
- **S3** The report `.pipeline/benchmarks/cuda/R5-STATIC.md` plus `R5-STATIC.json` (all counts, file hashes,
  toolchain versions), with the hypotheses re-ranked by S2's numbers and each marked supported, refuted or not
  decidable. The SASS listings and cubins it rests on are committed next to it
  (`.pipeline/benchmarks/cuda/r5/`), as CU3 committed `kernels/`.

---

## 5. Hypotheses, ranked (for the Q4_K 1024x4096 residual; H5 for Q6_K)

Ranking is by the strength of the static evidence already in hand (§1.4) and the size of the change. None of
the timed figures below is a prediction; they are what the spike measured, exploratory.

### H1 — the emitter's shift-amount clamp lengthens the scale decode (rank 1)

- **Evidence.** §1.4 item 1: ten clamp `SEL`s and four `ISETP`s in the decode, one per variable `lshr`; decode
  paths 17/31 against 13/24 instructions; both paths executed by every active warp; the first x `LDG` at loop
  index 110 against 95. This is the only loop-body difference whose instructions sit on the path from the
  header shuffles to the x loads. `mv` has no clamp (64-bit `lo`, amounts < 64 by construction).
- **Change (emitter, `crates/axc-codegen-cuda`).** A new codegen option selects how a **non-literal** shift
  amount is lowered for 32-bit operands:
  ```rust
  // src/emit.rs
  #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
  pub enum ShiftLowering {
      /// `((unsigned)n < 32) ? x op n : 0` (today's prelude helpers). The default.
      #[default] Guarded,
      /// u32/i32 `shl`: `__funnelshift_lc(0u, (unsigned)x, (unsigned)n)`;
      /// u32 `lshr`: `__funnelshift_rc((unsigned)x, 0u, (unsigned)n)`.
      Funnel,
  }
  pub struct CudaCodegenOptions { pub assume_buffer_align_16: bool, pub shift_lowering: ShiftLowering }
  ```
  `__funnelshift_lc(lo, hi, s)` returns the high 32 bits of `(hi:lo) << min(s, 32)`, and `__funnelshift_rc(lo,
  hi, s)` the low 32 bits of `(hi:lo) >> min(s, 32)`. With the zero operand placed as above they return exactly
  `x << n` / `x >> n` for n < 32 and 0 for every n ≥ 32 (n is unsigned, so a negative i32 amount is ≥ 32), which
  is §5.1's clamped semantics. The helpers are emitted as prelude functions `axc_shl_u32`, `axc_lshr_u32`
  (needs bit `Helper::FunnelShift`); a signed `shl` goes through the unsigned helper and an explicit cast, as
  today. Unchanged in both modes: literal amounts (plain shifts or constants, `emit.rs:747-754`), `shr` (sign
  fill has no funnel form), 64-bit and 8/16-bit operands. If NVRTC does not declare `__funnelshift_*` without a
  header (the prelude has no `#include`), the helpers use inline PTX `shf.l.clamp.b32` / `shf.r.clamp.b32`
  instead; S2 records which.
  - Sidecar: `CudaCodegenOptionsMeta` gains `shift_lowering`, **omitted when `Guarded`**
    (`skip_serializing_if`, `#[serde(default)]`), so every existing sidecar is byte-identical. The cubin cache
    key already includes the source hash.
  - The default stays `Guarded` in this milestone: every existing kernel's `.cu`, sidecar and cubin stay
    byte-identical, the golden files do not change, and the engine at a new pin gets the old SASS unless it asks.
    Flipping the default is a one-line follow-up after the engine's session (open question Q1).
- **Language feature:** none.
- **Risk to other classes.** The decode runs once per 16-byte vector in every Q4 class, so the change reduces
  work everywhere; the risk is a different register allocation or schedule in the loop, which is what hurt
  Q4_K 4096x12288 under the guard fold (−0.6 %, §1.3). Static guard: the variant's loop must differ from the
  current loop only in the decode region (the opcode sequence elsewhere identical up to register names); if not,
  S2 reports it and the risk is flagged for the engine's session. Q6: the realignment `lshr`/`shl` with `bs`
  (`q6k_matvec_v14.axc` lines 99-103) and the scale `lshr`s (138, 140) are non-literal, so Q6 SASS changes too
  (seven `axc_lshr`, one `axc_shl` in each committed Q6 `.cu`).
- **Validation.** Static: S2 with `--shift-lowering funnel` must show the clamp `SEL`/`ISETP` pairs gone from the
  decode (AT-3131). Correctness: an exhaustive-amount shift probe bit-exact against a CPU reference under both
  lowerings (AT-3128); both ports bit-identical between the two lowerings on CUDA (AT-3129); SPIR-V
  byte-identical (AT-3130). Speed: only the engine's session, from one pin, `--shift-lowering guarded` against
  `funnel` (§9).

### H2 — guard 1 is evaluated before the thread-id read (rank 2)

- **Evidence.** `a0.s` 0x0010-0x0040: `LDCU`, `ISETP`, `@!P0 EXIT` precede `S2R SR_TID.X`; removing guard 1 was
  worth a0/a2m 1.0161 in xb placement (s6); folding it into `nch = 0` gave +1.3 % on the small class in the
  harness but −0.6 % on Q4_K 4096x12288 in every round (s4). The fold changed the loop's control (an extra
  bound), which may be what moved the large class; the S2R ordering is the plausible small-class cost.
- **Change (`.axc` source, new file).** `examples/r5/q4k_matvec_v32_g1late.axc`: the port with `if m == 0u32
  { return; }` moved below the lines that read `local_invocation_id(0)` and `gid(0)` (`tid`, `wl`, `team`, `wi`)
  and above the first use of `m` (`row`, `live`). Semantics are unchanged: the moved lines have no side effects
  and are well defined for m = 0 (no clamp is computed before the guard). Guard 2 stays as is (folding it raises
  registers 40 → 48 per the spike, `attribution_small_class_gap`).
- **Language feature:** none.
- **Risk.** NVVM may sink the S2R below the exit again; S2 shows whether the order changed. The loop region must
  be opcode-identical to the current port's (this is the static condition that separates this candidate from
  the fold that regressed the large class).
- **Validation.** Static: S2R before the guard's EXIT; loop identical (AT-3132). Correctness: AT-3090b's guard
  cases (M = 0 dispatch, invalid K → NaN, host refusal) and AT-3089's shapes, bit-identical to the current port on
  CUDA (AT-3133).

### H3 — `__launch_bounds__` changes the epilogue (rank 3, investigation only)

- **Evidence.** a0/a1 1.0069 (xb, s6); harness: fix/fixlb 1.0016 on the small class, but 1.0100 on Q4_K
  4096x12288 (s4). The spike reports an `SR_CgaCtaId` reload after the barrier. Weak and placement-dependent.
- **Change, if S2 puts the reload on C(iii):** an emitter option to omit `__launch_bounds__` when the block size
  is ≤ 256 (at 256 threads the bound cannot cap registers below the 255 maximum, so launch validity does not
  depend on it; above 256 it does and stays). Not built in this milestone unless S2 supports it; if supported,
  it follows H1's pattern (option, default unchanged, sidecar field omitted at default).
- **Validation.** As H1 (bit-identical outputs, static diff confined to the epilogue).

### H4 — the `w` base is rematerialised from the constant bank on the weight-load path (rank 4, investigation only)

- **Evidence.** §1.4 item 2. Whether the `LDC` lies on C(i) depends on scheduling; one iteration per warp means
  it executes once either way, as does `mv`'s prologue computation.
- **Change:** none proposed. `.axc` has no pointers, so the source cannot hold a row pointer; an emitter change
  (for example computing `reinterpret_cast<const uint4*>(w) + row_base` once) would need the emitter to
  recognise loop-invariant index terms, which is beyond this milestone. S2 decides whether it matters; if it
  does, it becomes a design question for a later milestone.

### H5 — Q6_K: the realignment select ladder (rank 1 for the Q6_K small class)

- **Evidence.** `r5_diagnosis.json` `step2_sass`: Q6 loop 322 against 266, 55 `MOV` / 12 `P2R` / 31
  `ISETP.EQ|NE` against `mv`'s `SHF.*.U64` / `SEL.64`; first x load at loop index 151 against 100. The rewrite
  (238 instructions, 40 registers) measured +2.3 % (xb) and +0.3 % once / +1.4 % spinning (harness).
- **Change (`.axc` source, new file).** `examples/r5/q6k_matvec_v14_fs.axc`: the realignment without the
  dynamically indexed `win[8]` (a branch on the word offset with fixed-index funnel shifts, as `mv`'s `shr128`,
  and sign extension by `shr(shl(x, 24), 24)` on i32 instead of `if cl > 127`). The spike's
  `r5wt/experiments/r5/q6k_matvec_v14_r5.axc` is the starting point; the Coder re-derives it against this
  design (guards as in the current port, not the folded `_r5gm` variant).
- **Language feature:** none (the spike's rewrite compiles today).
- **Risk.** It changes the loop of every Q6 class (B and the head class too). Combined with H1's Funnel mode the
  remaining non-literal shifts also lose their clamps; S2 reports both combinations.
- **Validation.** AT-3134 (bit-identical to the current Q6 port on CUDA at AT-3090's shapes and picks, §9 on
  Vulkan, AT-3090b guards); static: no local-memory traffic (`LDL`/`STL` count 0) and no dynamic-index select
  ladder in the loop.

### H6 — beyond `mv` (not in this milestone)

Issuing the eight x loads before the decode (they do not depend on it), or making the decode branch-free so the
two paths are not serialised. Recorded for a later milestone; it changes register pressure on every class.

---

## 6. Acceptance tests

Gating follows `CLAUDE.md`: GPU tests are `#[ignore]` and need `AXC_ENABLE_CUDA_TESTS=1` (CUDA) and, for
differential legs, `AXC_ENABLE_GPU_TESTS=1` with the NVIDIA Vulkan ICD. Static tests that need NVRTC 13.0.88 read
`AXC_R5_NVRTC_LIB=<path>`: unset → the test prints a skip line and returns; set to a library whose
`nvrtcVersion` is not 13.0 → the test fails ("AXC_R5_NVRTC_LIB must be NVRTC 13.0"). Memory per test ≤ 1 GiB.
No test asserts a duration.

**R5.1 (item a)**

- **AT-3120** (`crates/axc-runtime-cuda/tests/gpu_stream.rs`, CUDA-gated) `at_3120_bench_sync_each_pass_spin_counts_spin_waits`.
  For the plans of AT-3072 (`one` 3+9, `three` 0+5, `one` 2+1): `bench_sync_each_pass_spin` increases
  `completed_wait_count` and `completed_spin_wait_count` by exactly 2 + warm-up + timed, and `event_query_count`
  by at least that number; `bench` and `bench_sync_each_pass` on the same stream increase
  `completed_spin_wait_count` by 0 and `completed_wait_count` by 2 and 2 + warm-up + timed; `pass_ns.len() ==
  timed`, every entry > 0, min ≤ median ≤ max; `pending_kernel_count() == 0` after each call; zero timed
  passes is refused. Verified via: cargo test (CUDA-gated), no timing assertion.
- **AT-3121** (`src/stream.rs` unit test over the stub driver of `context.rs:298`, no GPU)
  `at_3121_spin_wait_host_logic`. With an `event_query` stub that returns 600 k times then 0 (k = 0, 1, 1000):
  exactly k + 1 queries, one completed wait, one completed spin wait, pending lists cleared, `event_synchronize`
  stub never called, no poisoning. With a stub returning 700 (sticky): `Err(CudaError::Driver { call:
  "cuEventQuery", code: 700, .. })`, the device poisoned, `stream_synchronize` called once, no counter except
  `event_queries` changed; with a failing `stream_synchronize` stub the pending lists are leaked (kept), with a
  succeeding one they are cleared. With 1 (non-sticky): `Err`, no poisoning.
- **AT-3122** (`gpu_stream.rs`, CUDA-gated, child process like AT-3074)
  `at_3122_spin_wait_reports_a_fault_in_a_child_process`. After the `oob_write` launch, `submit_and_wait_with
  (HostWait::Spin)` returns `CudaError::Driver`, later calls return `ContextPoisoned`, and
  `completed_wait_count` did not increase. The child prints a sentinel line the parent checks.
- **AT-3123** (`examples/matvec_pass.rs` unit tests, no GPU) `sync_modes`: `--sync each-pass-spin` →
  `SyncMode::EachPassSpin`; no `--sync` → `Once`; `each-pass` → `EachPass`; an unknown value is refused; the
  JSON `"sync"` strings for the three modes are `"once"`, `"each-pass"`, `"each-pass-spin"`; the `host_waits`
  object is built from three counter deltas (pure function, tested with fixed inputs).

**R5.2 (item c, static)**

- **AT-3124** (`examples/r5_static.rs` unit tests, no GPU, no NVRTC) `regions_of_committed_sass`. On the
  committed `.pipeline/benchmarks/cuda/kernels/q4k_matvec_v32_lr256_bd256.sass` and the Q6 lr256 listing: total,
  prologue, loop and epilogue counts equal the values the report records (today's reading: Q4 lr256 464 total,
  loop 291; the test pins whatever S1 records, with the file's SHA-256, so a change of either fails it); every
  instruction parses; flow consistency of the lane-map weights holds; an unknown opcode makes `report` fail
  closed.
- **AT-3125** (`r5_static` integration test, `AXC_R5_NVRTC_LIB`-gated) `rebuild_reproduces_committed_cubins`:
  S0.1. The five regenerated `.cu` files equal the committed ones byte for byte, and the NVRTC 13.0.88 cubins
  equal the committed `.cubin` files.
- **AT-3126** (`r5_static`, `AXC_R5_NVRTC_LIB`-gated) `mv_build_is_hash_checked`: `build --mv` refuses a mv.cu
  whose SHA-256 differs from `--mv-sha256` (tested with a temp copy with one byte changed) and, when the engine
  checkout is present at the path given by `AXC_R5_ENGINE_DIR`, builds the four instances and finds the symbols
  `_Z6q4_v32ILi256ELi1E2XFEvPKjPKvPfii` and `_Z6q6_v14ILi256ELi1E2XFEvPKjPKvPfii` in the cubin.

**R5.3 (H1, only if R5.2 supports it)**

- **AT-3127** (`crates/axc-codegen-cuda/tests/golden.rs` + unit tests, no GPU) `shift_lowering_text`. With the
  default options every golden file is unchanged (the existing golden test passes without re-blessing). With
  `ShiftLowering::Funnel`: a non-literal u32 `lshr`/`shl` and an i32 `shl` emit the funnel helpers; literal
  shifts, `shr`, u64 and narrow types emit exactly what `Guarded` emits; the sidecar of a default build has no
  `shift_lowering` key, a Funnel build has `"shift_lowering": "Funnel"`; the source hash differs between the two.
- **AT-3128** (`crates/axc-driver/tests/cuda_differential.rs`, CUDA-gated; fixture `cu_shift_probe.axc`)
  `at_3128_shift_probe_bit_exact_under_both_lowerings`. For x in {0, 1, 0x80000000, 0xFFFFFFFF, 0x12345678} ∪ 59
  seeded values and n in 0..=40 ∪ {63, 64, 255, 2^31, 2^32 − 1} (for i32 also n = −1, −32): u32 `lshr`, u32 `shl`,
  i32 `shl`, all as runtime inputs; CUDA output bit-exact against a CPU reference of §5.1's semantics under both
  `Guarded` and `Funnel`. Vulkan leg on the n < 32 rows only (SPIR-V leaves larger amounts undefined), bit-exact.
- **AT-3129** (`cuda_differential.rs`, CUDA-gated) `at_3129_ports_bit_identical_under_both_lowerings`. The q4 and
  q6 ports on the inputs of AT-3089/AT-3090 (12288x4096 and 1024x4096 at lr 256, the picks including lr 160 and
  bd 512, 4096x12288 at lr 384): y is bit-identical between `Guarded` and `Funnel` on the same device; the Funnel
  build also passes `port_case`'s checks (normwise ≤ 1e-5 against the f64 oracle, per-row bound against Vulkan).
- **AT-3130** (no GPU) `spirv_identity`: `scripts/spirv_identity.py` over every example and fixture against the
  merge base reports no change (this milestone touches no SPIR-V path).
- **AT-3131** (`r5_static`, `AXC_R5_NVRTC_LIB`-gated) `funnel_removes_decode_clamps`. In the sm_121 SASS of the
  q4 port at lr 256 built with `Funnel`: no `SEL Rd, Rs, RZ, !P` whose predicate comes from `ISETP.GE.U32 … 0x20`
  or `… 0x18` in the loop; loop `SEL` count ≤ 5; outside the decode region the loop's opcode sequence equals the
  `Guarded` build's. Failing this falsifies H1 statically (exit R5.3-B).

**R5.4 (H2, H5 candidates, only if R5.2 supports them)**

- **AT-3132** (`r5_static`, `AXC_R5_NVRTC_LIB`-gated) `g1late_static`: in `examples/r5/q4k_matvec_v32_g1late.axc`'s
  sm_121 SASS, `S2R SR_TID.X` precedes the guard's `EXIT`, and the loop region is opcode-identical to the current
  port's.
- **AT-3133** (`cuda_differential.rs`, CUDA- and GPU-gated) `at_3133_g1late_matches_the_port`: AT-3089's shapes
  and picks, y bit-identical to the current q4 port on CUDA and within §9 on Vulkan; AT-3090b's M = 0, invalid-K
  and host-refusal cases pass for the variant.
- **AT-3134** (`cuda_differential.rs`, CUDA- and GPU-gated) `at_3134_q6_fs_matches_the_port`: AT-3090's shapes and
  picks, y bit-identical to the current q6 port on CUDA, within §9 on Vulkan; AT-3090b's cases; plus a static
  check (`r5_static`, NVRTC-gated) that the variant's SASS has no `LDL`/`STL`.
- The harness gains `--q4-source FILE`, `--q6-source FILE` and `--shift-lowering guarded|funnel`, recorded in
  its JSON (`"q4_source"`, `"q6_source"`, `"shift_lowering"`, and the SHA-256 of each loaded cubin); parse tests
  are added to AT-3123's unit tests.

Every stage also runs the CLAUDE.md QA commands (`cargo test --workspace`, the CUDA-gated runtime and driver
suites with `--test-threads=1 --skip at_3002`, and the AT-3069 `compute-sanitizer` run) and `cargo clippy
--workspace --all-targets` clean.

---

## 7. Correctness oracle

Integer-only changes (H1, H2, H5) must be **bit-identical** to the current kernel on CUDA on the same device
and inputs; the reference is the current kernel itself, run in the same test. Against the f64 oracle and across
backends the tolerances are those of `CU-cuda-backend.md` §9 (normwise ≤ 1e-5; per row |a − b| ≤ 1e-5 · Σ|w x|).
The shift probe is bit-exact against a CPU model of §5.1. The engine's session repeats its own oracle check
before timing (rule 2).

---

## 8. Staged plan and exits

| Stage | Work | Needs | Exit |
|---|---|---|---|
| R5.0 | This design; both reviewers | — | both APPROVE (max 3 cycles) |
| R5.1 | §3: `HostWait`, spin wait, `bench_sync_each_pass_spin`, harness `--sync each-pass-spin`, AT-3120 … 3123 | workstation GPU (correctness) | QA + both code reviewers APPROVE; local commit. Independent of R5.2 |
| R5.2 | §4: `r5_static`, S0-S3, report `R5-STATIC.md/.json`, AT-3124 … 3126 | NVRTC 13.0.88, `cuobjdump`; no GPU | **A:** at least one of H1-H5 statically supported → the corresponding stage runs. **B:** none supported, or S0 fails → no compiler or port change; the report says the static method is exhausted (or the basis differs) and lists the timed bisection the engine would need (a4 vs mvt with single-construct swaps). The milestone then closes after R5.1 and R5.5 |
| R5.3 | H1 option, AT-3127 … 3131 | workstation GPU (correctness), NVRTC 13.0.88 | **A:** AT-3131 passes → keep. **B:** AT-3131 fails (NVRTC keeps a select or reschedules the loop) → H1 refuted statically; the option is not merged |
| R5.4 | H2 and H5 candidate files and harness switches, AT-3132 … 3134 | as R5.3 | per candidate, as R5.3: a candidate whose static condition fails is dropped, not merged |
| R5.5 | Hand-off packet (§9) committed with the report | — | handed to the engine's orchestrator; this repository's work on R5 stops here until the engine reports its session |

R5.1 and R5.2 may run in parallel (they touch different files). R5.3 and R5.4 follow R5.2.

**The Coder must not:**
- run anything that measures time on the workstation GPU (no `matvec_pass` timing runs, no `axc bench`, no
  profiler sessions), or claim a speed-up in any commit message, report or comment;
- ssh to gx10 or any other machine, push, or touch the engine repository (read only) or its pin;
- change the default of any codegen option, the emitted text of any existing kernel, `examples/q4k_matvec_v32.axc`
  or `examples/q6k_matvec_v14.axc` (candidates go to `examples/r5/`);
- touch `.pipeline/history/*.jsonl`;
- add a language feature, or reuse spike code without reviewing it against this design (the spike's spin wait
  has no error fallback; its `mode: u8` and environment-variable switch are not to be copied).

---

## 9. Hand-off to the engine (R5.5): what its pre-registration needs from this repository

A file `.pipeline/benchmarks/cuda/R5-HANDOFF.md` listing, for the commit that carries R5:

- the harness invocations for each candidate, all from one binary at one commit:
  current (`--shift-lowering guarded`, default sources); H1 (`--shift-lowering funnel`); H2 (`--q4-source
  examples/r5/q4k_matvec_v32_g1late.axc`); H5 (`--q6-source examples/r5/q6k_matvec_v14_fs.axc`); their
  combinations as the report recommends;
- the SHA-256 of every candidate's sm_121 cubin built with NVRTC 13.0.88 (from R5.2), so the session can check
  it times what was analysed;
- the static evidence per candidate (E, C, P deltas and whether the loop region of other classes changed), with
  the classes at risk named (every Q4 class for H1; Q4 only for H2; every Q6 class for H5);
- the spin-wait mode, for rule 2's each-pass cross-check matched from either side (`--sync each-pass-spin`
  against `mv --sync each`; `--sync each-pass` against `mv --sync each-block`).

The decision rule is the engine's. A suggestion for its Architect (open question Q2): adopt a candidate only if,
in a 12-round session, its target class scores above 1 + 2 SE (current / candidate time) and no class and none of
passes A, B, C scores below 1 − 2 SE; anything else is INDETERMINATE and not adopted. This is R5 item (b)'s
"net win on every class" put in the 12-round terms of ruling 2.

---

## 10. Edge cases

- `cuEventQuery` on an event never recorded returns success; the spin wait always records first.
- A spin wait on a stream with nothing enqueued completes on the first query (k = 0 in AT-3121).
- `CUDA_ERROR_NOT_READY` must never reach `ctx.check` (it would be reported as a driver error).
- Funnel helpers with n exactly 32, 2^31 and 2^32 − 1 (all clamp to 0); i32 `shl` with a negative amount (an
  unsigned amount ≥ 32, result 0, as `axc_shl` today).
- `--q4-source` pointing at a kernel with a different name or signature: the harness refuses it (the sidecar's
  entry point and parameter order must match the port's).
- `r5_static` with a mv.cu whose anchors are missing: refuse, name the anchor.

## 11. Risks

1. **The static method may not explain the residual** (§1.5). Mitigation: exit R5.2-B is a planned outcome, not
   a failure of the milestone.
2. **NVRTC may already fold the clamp in a different build**, or `__funnelshift_*` may be undeclared under
   NVRTC without headers. Mitigation: the inline-PTX fallback; AT-3131 decides on the Spark's NVRTC version.
3. **A candidate helps the small class and costs a large one** (as the guard fold did). Mitigation: candidates are
   new files or a non-default option; the engine's session judges every class and pass.
4. **Machine state moves small-class ratios by about 4 points** (§1.3). Not this repository's to control; the
   engine's MemFree band applies to its session.
5. **The spike's a0/a4/mvt binaries may not be reproducible** (S0.2). Then the bisection numbers of §1.3 refer to
   binaries the report cannot analyse, and it says so.
6. **Spinning burns a host core** during each-pass benches. Accepted: the mode is opt-in and used only for the
   cross-check.

## 12. Open questions for the reviewers

- **Q1.** Should H1's `Funnel` become the default in this milestone (results are bit-identical by construction
  and by AT-3128/AT-3129), or stay opt-in until the engine's session, as proposed? Opt-in keeps every existing
  kernel's text and the golden files unchanged and lets the engine A/B from one pin; the cost is a permanent
  option.
- **Q2.** Is the adoption rule suggested in §9 something this design should state at all, or only the engine?
- **Q3.** Should the static tool also read the nvcc-built `mv_sm121` SASS (the binary that was timed) if the
  engine has a disassembly of it in its repository, instead of relying on the NVRTC rebuild plus hash check?
- **Q4.** Should the spin wait have a timeout (for example `AXC_FENCE_TIMEOUT_MS`, as the Vulkan runtime has)?
  Proposed: no, to keep parity with the sleeping wait, which has none.
- **Q5.** Should the bookend waits of `bench_sync_each_pass_spin` (after the warm-up passes and after the timed
  passes) spin, as proposed, or sleep as in the other modes? Spinning keeps pass 1 like the others; the count is
  the same either way.
- **Q6.** H4 has no proposed change. Is a later emitter feature (loop-invariant base hoisting for buffer indices
  of the form `invariant + varying`) worth a milestone if S2 shows the `LDC` on the critical chain?
- **Q7.** Is `AXC_R5_NVRTC_LIB` acceptable as a path-valued gate, given the project's "set to 1 or unset"
  convention for boolean gates?

---

## 13. Architect output (template format)

```json
{
  "verdict": "PROPOSED",
  "revision": "r1",
  "agent": "architect",
  "milestone_id": "R5-small-matvec",
  "summary": "Engine request R5. (a) Spin-wait bench mode: HostWait::{Sleep,Spin}, CommandStream::submit_and_wait_with polling cuEventQuery with the same error fallback as the sleeping wait, bench_sync_each_pass_spin, harness --sync each-pass-spin, host-wait counters tested without timing. (c) Static investigation of the Q4_K 1024x4096 residual: a host-only tool that rebuilds the emitted and mv.cu kernels with NVRTC 13.0.88 for sm_121 and computes executed warp-instructions per row, the critical dependent chain and issue positions; ranked hypotheses H1 shift-amount clamp selects in the scale decode (emitter option ShiftLowering::Funnel, default unchanged), H2 guard 1 before the thread-id read (new .axc file), H3 launch bounds (investigation), H4 w-base rematerialisation (investigation), H5 Q6 realignment ladder (new .axc file). No timing here; performance judged only by the engine's 12-round pre-registered session; no pin move.",
  "files_to_create": [
    {"path": "crates/axc-runtime-cuda/examples/r5_static.rs", "purpose": "host-only NVRTC build + SASS region/chain analysis (R5.2)"},
    {"path": ".pipeline/benchmarks/cuda/R5-STATIC.md, R5-STATIC.json, r5/", "purpose": "static report and the listings it rests on"},
    {"path": ".pipeline/benchmarks/cuda/R5-HANDOFF.md", "purpose": "inputs for the engine's pre-registration (R5.5)"},
    {"path": "crates/axc-driver/tests/fixtures/cuda/cu_shift_probe.axc", "purpose": "AT-3128 (R5.3)"},
    {"path": "examples/r5/q4k_matvec_v32_g1late.axc", "purpose": "H2 candidate (R5.4)"},
    {"path": "examples/r5/q6k_matvec_v14_fs.axc", "purpose": "H5 candidate (R5.4)"}
  ],
  "files_to_modify": [
    {"path": "crates/axc-runtime-cuda/src/{ffi.rs,stream.rs,bench.rs,lib.rs}", "changes": "cuEventQuery entry and stub, HostWait, submit_and_wait_with, spin counters, bench_sync_each_pass_spin, PassSync enum"},
    {"path": "crates/axc-runtime-cuda/examples/matvec_pass.rs", "changes": "SyncMode with each-pass-spin, host_waits JSON; R5.4: --q4-source, --q6-source, --shift-lowering, cubin hashes"},
    {"path": "crates/axc-runtime-cuda/Cargo.toml", "changes": "[[example]] r5_static, test = true"},
    {"path": "crates/axc-runtime-cuda/tests/gpu_stream.rs", "changes": "AT-3120, AT-3122"},
    {"path": "crates/axc-codegen-cuda/src/{emit.rs,prelude.rs,meta.rs,lib.rs}", "changes": "R5.3: ShiftLowering option, funnel helpers, sidecar field omitted at default"},
    {"path": "crates/axc-driver/tests/cuda_differential.rs", "changes": "AT-3128, AT-3129, AT-3133, AT-3134"},
    {"path": "CHANGELOG.md, CLAUDE.md", "changes": "R5 entry; one line on --sync each-pass-spin"}
  ],
  "dependency_graph": {"axc-runtime-cuda (example r5_static)": ["axc-driver (dev)", "axc-codegen-cuda", "nvrtc module"], "axc-codegen-cuda": ["axc-hir"]},
  "spirv_capabilities_required": [],
  "spirv_extensions_required": [],
  "cuda_requirements": {"driver_api_added": ["cuEventQuery"], "intrinsics": ["__funnelshift_lc", "__funnelshift_rc (or inline PTX shf.l/r.clamp.b32)"], "min_compute_capability": "8.0 (unchanged)"},
  "technical_spec": "Sections 0-11 of .pipeline/milestones/R5-small-matvec.md",
  "acceptance_tests": "AT-3120..AT-3123 (R5.1), AT-3124..AT-3126 (R5.2), AT-3127..AT-3131 (R5.3), AT-3132..AT-3134 (R5.4); AT-3135..AT-3139 spare",
  "correctness_oracle": "Integer-only changes bit-identical to the current kernel on CUDA in the same test; CU-cuda-backend.md section 9 against the f64 oracle and across backends; shift probe bit-exact against a CPU model of section 5.1. No timing.",
  "edge_cases": "Section 10",
  "open_questions": ["Q1 Funnel default", "Q2 adoption rule here or engine only", "Q3 nvcc mv_sm121 SASS", "Q4 spin timeout", "Q5 bookend waits spin", "Q6 loop-invariant base hoisting", "Q7 path-valued gate"],
  "self_check": {"read_claude_md": true, "read_design_md": true, "no_implementation_code": true, "spirv_lowering_specified_for_every_annotation": "n/a (no annotation added)", "no_timing_in_any_test": true, "memory_cap_respected": true}
}
```
