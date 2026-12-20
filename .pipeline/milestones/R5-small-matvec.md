# R5 — small-matrix matvec gap: spin-wait bench mode and a static SASS investigation

**Status:** PROPOSED (r2), for both design reviewers. No code before both APPROVE (CLAUDE.md hard rule 4).
**History:** r1 `cec0d7b`: optimistic APPROVE with six conditions; pessimistic NEEDS_REVISION with 7 blocking
findings and 15 warnings. r2 addresses every one of them. The change log right below maps each finding to its
resolution.
**Author:** Architect agent
**Date:** 2026-12-20
**Branch:** `feat/cuda-backend`, base `85f58ed` (the commit the engine pins)
**AT range:** AT-3120 … AT-3139. The highest AT in the tree before this milestone is AT-3119 (both reviewers
re-checked this). The assignment is in §8. AT-3137 … AT-3139 are spare.
**Requester:** the LLM engine (`/home/rudybear/sources/axiom-llm-engine`, read-only here), request R5 in its
`docs/AXC_REQUESTS.md` and its `DESIGN.md` (revisions 6.12, 6.13, 6.20, 6.29; search "R5").
**Stages:**
- R5.1: the spin-wait bench mode (item a).
- R5.2: the static investigation (item c, no GPU). It runs **before any emitter or port change**.
- R5.3: an opt-in shift lowering for the Q4 port (H1).
- R5.4: the Q6 candidate (H5) and the harness switches.
- R5.5: a hand-off packet for the engine.

The exits are in §9.

---

## Change log r1 → r2

Labels: C = pessimistic blocking finding, W = pessimistic warning, O = optimistic condition or concern,
Q = open question. "§" refers to r2's sections.

| Finding | Resolution in r2 |
|---|---|
| **C1** H1 uses `asm volatile` funnel intrinsics on every non-literal shift. This devectorises the x loads of both ports. | Funnel and inline PTX are **removed**. The new lowering `ShiftLowering::Wide` is pure C: a 64-bit shift by `min(n, 32)`, truncated to 32 bits. It has no intrinsic and no asm, so NVVM can fold and vectorise around it. It applies by a mechanical rule: every shift whose value operand is 32 bits and whose amount is not an HIR literal, in a compile that asks for Wide (§6, H1). Its semantics equal §5.1 of the CU design for shl, lshr and shr; u32 and i32; amounts 0, 31, 32, above, and negative i32. I checked this on the host (§1.6). I also compiled it for all five committed picks with CPU-only NVRTC 13.0.88. The LDG.128 counts are unchanged on every pick (Q4 10, Q6 5). On Q4 the register count is unchanged and the loop shrinks from 291 to 280 instructions. On **Q6 it is longer** (+5 to +14 instructions; the lr256 loop goes from 322 to 338), while registers fall 48 → 40 at lr256 (§1.6). So it **cannot become the default**: no single lowering is never worse (§6, H1, "Default"). New static acceptance tests cover both ports and every pick: LDG width histogram, LDL/STL, register count, and for Q4 lower instruction counts (AT-3131). |
| **C2** R5.3's exit contradicts §5; the regions are undefined. | One rule: a candidate whose static invariants fail is **not proposed for that kernel**. No "refuted" wording. The invariants are whole-function and whole-loop quantities. The **loop region** is defined mechanically as the span of the predicated backward branch with the largest span. No gate depends on a "decode region". That region is defined mechanically for the report only: the innermost `BSSY.RECONVERGENT`…`BSYNC.RECONVERGENT` pair inside the loop that contains an `SHF` with a register shift amount (§5.2). |
| **C3** The R5.2 "supported" gate cannot fail for H1. The register def-use chain cannot see the BSYNC control edge. a4's last x load is not later than mvt's. | Stated plainly (§2, §6 H1): **static analysis cannot establish H1's effect on time; only the engine's session can.** The reviewer's bound is adopted. Fully exposed, the clamp costs about 1 % of a launch. H1 can explain at most about a quarter of the 4.5-point a4→mvt residual. A 12-round session will probably call it INDETERMINATE. The E/C chain analysis and the "supported" verdict are **removed** (also W12). R5.3 is kept on narrower grounds. It is strictly fewer instructions with no static regression on the Q4 picks. It is offered as a code-quality option, not as a claimed speed-up (§6, H1, "Why do it"). |
| **C4** The analyzer has only a self-referential golden. | The analyzer is trimmed to what gates stages (§5.2). Its every computation is tested on hand-built synthetic SASS fixtures with known answers, including negative fixtures (AT-3124). The pinned counts of the committed listings are a second, labelled change detector. |
| **C5** The static tests skip green. | The static tests are `#[ignore]` and gated by `AXC_ENABLE_R5_STATIC_TESTS`. Unset means skip, `1` means run, any other value fails. With `1`, an unset `AXC_R5_NVRTC_LIB`, or one that is not NVRTC 13.0, **fails**. Each test prints a `ran` line. QA must run the documented command (§8, QA commands) and quote the `ran` lines. Why not "fail whenever run with `--ignored`": CI and the existing CUDA QA command run `--ignored` over every test target without NVRTC 13.0. That would fail them for no defect (§13 Q7). |
| **C6** AT-3128/3129 can pass vacuously. | Both tests now assert the following. The two `.cu` texts differ. The Wide text contains `axc_lshr_w32` (or the probe's helpers) and the Guarded text does not. The sidecar has `shift_lowering` only for Wide. The two loaded images' digests differ (`CudaKernel::image_digest()`, §5.3). |
| **C7** H2's static condition must cover every pick, the registers and the prologue. | Done. The AT-3132 conditions are checked at both Q4 picks (lr160 and lr256; the regressing class Q4_K 4096x12288 runs **lr256**, not lr384: `r5_diagnosis.json` `fit_data`, geometry `lr256/bd256`). They cover register count, the loop's normalised opcode sequence, and a prologue that differs only by the moved instructions. They are stated as a **necessary, not sufficient** condition. **I ran the check for this revision (CPU only, §1.6).** At lr256, moving guard 1 raises registers from 40 to 44 and changes the loop. So H2 is expected to be **dropped** at R5.2; R5.4 budgets no work for it. |
| **W1** "4.3 points" mixes sessions. | Same-session figure (s5): mv/a4 0.9538 against mv/mvt 0.9987, **4.5 points** (§1.3). |
| **W2** The acceptance was misquoted. | §1.1 quotes the engine accurately. The ≥ 0.95 acceptance was "under that control" (CU3's) and was **replaced** by "What R5 asks now" (`AXC_REQUESTS.md` lines 72 and 115). Q6_K 1024x4096 scores 0.9547 under rule 2. No numeric target is implied (§1.1, §3). |
| **W3** No plausibility bound. | Adopted in §2 and in the hand-off. H1 is no longer ranked "the explanation". |
| **W4** AT-3121 plumbing. | `CudaContext::fake_with(ordinal, tweak)` (pub(crate), test-only). Programmable stubs keep their state in statics behind a new `FAKE_DRIVER_LOCK`. The sticky case uses ordinal **3121**, which no other test uses (existing tests use 0, 1, 900 and 901). (§4.6) |
| **W5** A failed `cuEventRecord` in the spin path. | It follows the shared tail, like `wait()`. Covered in AT-3121 (§4.3). |
| **W6** §3.1 wording and the "matched" claim. | Rewritten (§4.1): what lies inside the timed interval is the host path after the wait returns, from `cuEventRecord(start)` to `cuLaunchKernel`. The hand-off says that the harness's `cuEventQuery` poll and mv's `cudaEventSynchronize` under `CU_CTX_SCHED_AUTO` are similar primitives, not identical ones. |
| **W7** The engine's CPU gate. | The hand-off asks the engine to confirm that its CPU-busy gate excludes the timed process itself in `each-pass-spin` mode, as it must already do for mv's spinning `--sync each` (§10). |
| **W8** Disassembler version. | Checked: local `cuobjdump` 12.9 on the rebuilt cubins reproduces the committed `.sass` instruction lines exactly (q4 lr256 and q6 lr384; §1.6). S0.4 checks all five. `R5-STATIC.json` records the cuobjdump and NVRTC versions (§5.4). |
| **W9** Two lowerings, Funnel thinly tested. | Funnel is gone. Wide is tested by AT-3127 to AT-3131 and AT-3135. It has a sunset rule (§6, H1, "Sunset"). |
| **W10** AT-3130 and new files. | `scripts/spirv_identity.py` compares only the top-level `.axc` files of `--examples` (`base_src.name`). `examples/r5/` is a subdirectory with no base counterpart and is not compared. The new fixture lives under `crates/axc-driver/tests/fixtures/cuda/`, outside `examples/`. Both are covered by their own ATs. The exact command is in §8. |
| **W11** H2 is likely a no-op. | Measured instead: it is not a no-op. Moving the guard does move `S2R` first (lr160 and lr256), but at lr256 it costs 4 registers and changes the loop (§1.6). The conclusion is the same: no R5.4 work is budgeted for H2. |
| **W12** The analyzer's scope. | Trimmed: no E/C, no lane map, no def-use. The tool computes regions, counts, the width histogram, registers, S2R/EXIT order, normalised sequences and issue positions (§5.2). |
| **W13** H5 combined with Wide. | AT-3134 checks H5 alone and H5 + Wide at every Q6 pick, with the LDG width histogram, LDL/STL and registers. The hand-off's "combined" column lists exactly the combinations R5.2 built (§10). |
| **W14** `pass_ns > 0` in AT-3120. | Noted against ground rule 1 as accepted precedent (AT-3072). It is not a duration comparison (§0). |
| **W15** The mv slice. | The required definitions are named (§5.1). `mv.cu` is copied into the repo with its SHA-256 at step S0.1, so the tool no longer reads the engine checkout. |
| **O1** Gating, and the QA lines in CLAUDE.md. | Covered by C5's resolution and §8's QA commands. They are added to CLAUDE.md (§12). |
| **O2** Split AT-3125. | AT-3125a: `.cu` byte identity, host-only, always on. AT-3125b: cubin byte identity, else normalised-SASS identity, recording which level held; stop only if the SASS differs. Locally all five cubins are byte-identical (§1.6). |
| **O3** A CLI flag for the lowering. | `axc compile --target cuda --cuda-shift-lowering guarded\|wide`, with a CLI test (AT-3135). The MCP server is Vulkan-only (`compile_variant`/`bench_variant`) and gets no change. |
| **O4** Documentation. | DESIGN.md (CUDA section), CU-cuda-backend.md §5.1 (one note: semantics unchanged, an opt-in lowering exists), CHANGELOG (an R5 `[Unreleased]` entry), CLAUDE.md (feature set, environment variables, QA lines) (§12). |
| **O5** AT-3121's fake constructor and locking. | §4.6 (see W4). |
| **O6** How R5.4 obtains cubin hashes, and copying the spike artifacts first. | `CudaKernel::image_digest()` (xxh3-128 of the loaded image, computed at load) goes into the harness JSON. The SHA-256 values of the hand-off come from the cubins that `r5_static build` writes (§5.3, §10). Copying the spike artifacts into the repo is step **S0.1**, the first action of R5.2. |
| Optimistic, others | The hand-off records the exact commit and build line, a check that the default `--sync once` output keeps every key and value it had, per-candidate `.cu` and cubin SHA-256, and a combined column (§10). An old sidecar without the key deserialises to Guarded, and the cache keys differ (AT-3127). The `r5_static` host-only unit tests never dlopen NVRTC (§5.2). |
| **Q1–Q7** | Decided in §13, adopting the reviewers' answers where they agree. Where they differ: Q2 (the adoption rule is removed from this design), Q7 (an enable flag plus a path) and the H1 sunset rule (data-driven, §6). |

---

## 0. Ground rules (apply to every stage)

1. **No timing in this repository.** No test, script or report of this milestone measures, compares or reports
   a kernel or pass time. The workstation GPU is shared and is used for correctness only.
   - Every acceptance test is one of: host-only; static (NVRTC and `cuobjdump`, CPU only); or GPU-correctness
     (bit-exact or tolerance-bounded).
   - One accepted precedent: AT-3120 checks that each `pass_ns` entry is > 0 and that min ≤ median ≤ max, as
     AT-3072 does. That checks the result is well formed. It compares no duration with another or with a
     bound (W14).
2. **Performance claims are made only by the engine's pre-registered session on the DGX Spark** (gx10, GB10,
   sm_121). It runs under rule 2's protocol for later pins:
   - 12 rounds; the median of 12 is the mean of the 6th and 7th sorted values;
   - score = min(r, r/c); SE by a fixed-seed bootstrap over rounds (10,000 resamples, seed 0);
   - pass at floor + 2 SE, fail below floor − 2 SE, INDETERMINATE between (engine `DESIGN.md`, ruling 2,
     revisions 6.20/6.21).

   This repository supplies kernels, switches and static facts. It never states that a change is faster, and
   it states no adoption rule (§13 Q2).
3. **No pin move.** Only an Architect revision in the engine repository moves the pin. Nothing here is pushed.
4. **No ssh.**
5. **No change alters the result of an existing kernel.** Each change is one of:
   - an opt-in option whose default leaves every existing `.cu`, sidecar, golden file and cubin byte-identical
     (R5.3);
   - new files (R5.4);
   - the host bench path (R5.1).

   Candidates must be bit-identical to the current kernel on CUDA, and within §9 of the CU design on Vulkan.
6. **No new language feature.** None of the hypotheses needs one.

---

## 1. The problem, and the evidence exactly

"Median" means the engine's convention (the mean of the two middle values) unless "upper median" is written.
Ratios are hand-written time / compiled time.

### 1.1 The measurement of record (engine, rule 2, protocol v2, session s1_a1)

Source: `axiom-llm-engine/reference/results/m2/rule2_v2/s1_a1/analysis.txt`. The session ran 2026-12-20 on gx10
at pin `85f58ed`, with six kept rounds, score = min(r, r/c), and kernel time only.

| item | r | c | r/c | score | cross-check x |
|---|---|---|---|---|---|
| Q4_K 4096x4096 | 0.9829 | 1.0081 | 0.9750 | 0.9750 | 0.9858 |
| **Q4_K 1024x4096** | 0.9347 | 0.9990 | 0.9356 | **0.9347** | 0.9583 |
| Q4_K 12288x4096 | 0.9859 | 0.9999 | 0.9859 | 0.9859 | 0.9832 |
| Q4_K 4096x12288 | 0.9769 | 1.0006 | 0.9763 | 0.9763 | 0.9761 |
| **Q6_K 1024x4096** | 0.9547 | 0.9887 | 0.9656 | **0.9547** | 0.9819 |
| Q6_K 4096x12288 | 0.9725 | 0.9911 | 0.9813 | 0.9725 | 0.9829 |
| Q6_K 151936x4096 | 0.9794 | 0.9904 | 0.9888 | 0.9794 | 0.9973 |
| whole token (C) | 0.9809 | 0.9968 | 0.9840 | 0.9809 | 0.9798 |

- Q4_K 1024x4096 per-round r: 0.9268, 0.9426, 0.9494, 0.9216, 0.9436, 0.9261.
- The session's MemFree band was 61.6–62.5 GB.
- `M2_REPORT.md` line 42: SE 0.0047; leave-one-out falls below the floor in 3 of 6 cases; P(score ≥ 0.93) is
  about 0.55; 95 % interval 0.9206–0.9436.
- Floors: 0.93 per class, 0.95 for the token.
- The only permitted wording is the engine's (ruling 2): "0.935 … on the small Q4_K class (a 6.5% gap, at the
  floor within noise), 0.955 on the small Q6_K class (4.5%), 0.972 to 0.986 on the other classes, and 0.981 on
  the whole token".

The engine's original R5 acceptance ("both classes >= 0.95 **under that control**", `AXC_REQUESTS.md` line 72)
was about CU3's `mv_sm121 / axc_each` control. It was replaced at line 115 ("What R5 asks now, in place of the
acceptance above"): items (a) to (c), with no numeric target. This design implies none (W2).

### 1.2 The earlier controls (CU3)

Source: `.pipeline/benchmarks/cuda/CU3-RESULTS.md`, "Post-hoc controls", table at lines 136–145.
- `mv_sm121 / axc_each`: Q4_K 1024x4096 0.9164, Q6_K 1024x4096 0.9281.
- Lowest single rounds: 0.9040 and 0.9166.
- Large classes: 0.9667–0.9830.

### 1.3 The R5 experiments (exploratory, post hoc, unmerged)

- **Where the material is:** branch `spike/r5` (`f9bf391`, `c703552`, `186455a`) in
  `/tmp/claude-1000/s/439074639991/scratchpad/r5wt`; summaries in `…/scratchpad/cu/r5_experiments.json` and
  `…/cu/r5_diagnosis.json`. These are scratch files, not records; S0.1 copies them into the repository.
- **Figures used:** the `median_true` field for s1, s2, s5 and s6. For s3 and s4, the spike's summary values in
  its own convention.

The findings:

- **Wait mode (s1).** Q4_K 1024x4096: kernel-only (both "once") 0.9453; both spinning 0.9419; both sleeping
  0.9484; CU3's structure 0.9176. Q6_K 1024x4096: 0.983, 0.984, 0.988, 0.9481.
- **Cost of a sleeping wait per pass.** Harness 14.46 / 13.44 µs, `mv` 18.13 / 15.20 µs (Q4 / Q6). Spinning:
  noise.
- **Ruled out:**
  - the runtime path (the same cubin in mv's loop against the harness: 1.0054 Q4, 1.0121 Q6);
  - occupancy (0.9383, 0.9257; mv lr224 / lr256 1.0003);
  - the toolchain and ABI (mv/mvt 0.9987).
- **Q4 bisection in mv's host loop ("xb").** Variants: a0 committed; a1 no `__launch_bounds__`; a2 no guards;
  a2m no guard 1; a2k no guard 2; a4 = a1 + a2 + `y __restrict__`; mvt = mv's own source behind the axc ABI.
  - **Same session s5:** mv/mvt 0.9987, mv/a4 0.9538, a0/a4 1.0213. So about **4.5 points lie between a4 and
    mvt**, in the loop body and epilogue (W1).
  - **s6 (10 rounds):** a0/a1 1.0069, a0/a2m 1.0161, a0/a2k 1.0041, a0/a4 1.0298. The prologue and signature
    edits are worth about 2–3 points in that placement.
  - The engine quotes "2.5 to 3.5 points of Q4_K's loop body" unexplained (`AXC_REQUESTS.md` line 108). The
    conventions and placements differ; this design does not choose between them.
- **Harness fix evaluation (s4):**
  - guard fold + Q6 rewrite: Q4 small cur/fix 1.0131; Q4_K 4096x12288 0.9937, below 1 in every round;
  - no `__launch_bounds__` on top: Q4_K 4096x12288 1.0100, Q4 small 1.0016;
  - machine state: Q4 small mv/cur 0.944 (rounds 1–3) against 0.985 (rounds 4–6).
- **Q6 rewrite (s3, s4).** Loop 322 → 238 instructions, registers 48 → 40. Small class +2.3 % (xb); +0.3 % once
  / +1.4 % spinning (harness).

### 1.4 Static reading of a4 against mvt (the spike's listings; the reviewer confirmed it)

| | a0 | a4 | mvt |
|---|---|---|---|
| registers | 40 | 40 | 44 |
| prologue / loop / epilogue | 42 / 291 / 43 | 29 / 291 / 46 | 28 / 295 / 47 |
| loop SEL / ISETP / LDC | 15 / 13 / 3 | 15 / 13 / 3 | 5 / 9 / 1 |
| weight LDGs / first x LDG / last x LDG (loop index) | 17, 18 / 110 / 206 | 17, 18 / 110 / 206 | 12, 17 / 95 / 207 |

The loops differ in three places:
1. **Decode clamps.** There are 10 clamp `SEL`s and 4 `ISETP`s, one SEL per variable `lshr`
   (`emit.rs:733-759`, prelude `axc_lshr`). The decode paths are 17 / 31 instructions against 13 / 24. Every
   active warp executes both.
2. **The w base.** The `w` base is reloaded from the constant bank in the loop; mv holds a 64-bit row pointer.
3. **x addresses.** a4's x addresses are cheaper.

**Two facts limit what this shows** (C3):
- The decoded scales feed only FMULs after the x loads, and the x addresses do not depend on the decode. The
  decode delays the x loads only through the reconvergence point (`BSYNC.RECONVERGENT`, `a4_all.s` 0x810).
- a4's last x load is not later than mvt's (206 against 207).

### 1.5 What is not known

The a4/mvt instruction difference is small, and partly in a4's favour. The 4.5-point timed difference in the
same session is not explained by any static quantity in hand. On the small class each warp runs at most one
loop iteration, so latency structure dominates (two memory latencies per block chain), and static counts
cannot be converted into time.

### 1.6 The Architect's CPU-only checks for r2 (scratch: `/tmp/claude-1000/s/439074639991/scratchpad/r5arch/v2/`)

How the checks were run:
- **Compiler:** NVRTC 13.0.88 (`/usr/local/lib/ollama/mlx_cuda_v13`, with `LD_LIBRARY_PATH` set for the
  builtins), sm_121, the runtime's options, using the reviewer's `pdr/drv`.
- **Disassembler:** `cuobjdump` 12.9.
- **Counting:** instructions are the non-`NOP` lines of `cuobjdump -sass`.
- **Loop:** the span of the predicated backward branch with the largest span.
- No GPU was used.

1. **S0 reproduction.** All five committed `.pipeline/benchmarks/cuda/kernels/*.cu` compile to cubins
   byte-identical to the committed `.cubin` files (SHA-256 prefixes 4225336f…, d4b1898e…, ed1fcc16…,
   5c981fb5…, cf700eb7…). The local disassembly of q4 lr256 and q6 lr384 equals the committed `.sass`
   instruction lines exactly.
2. **The Wide lowering**, applied to every non-literal 32-bit shift (the three prelude helpers replaced for
   32-bit T; variant `M`, against the committed `G`):

   | pick (classes that use it) | total G → M | loop G → M | registers G → M | LDG.E.128 G → M | loop FFMA/FADD/I2FP | loop SEL G → M |
   |---|---|---|---|---|---|---|
   | q4 lr160 (Q4 4096x4096, 12288x4096) | 461 → 450 | 289 → 278 | 40 → 40 | 10 → 10 | unchanged | 15 → 5 |
   | q4 lr256 (Q4 1024x4096, 4096x12288) | 465 → 454 | 291 → 280 | 40 → 40 | 10 → 10 | unchanged | 15 → 5 |
   | q6 lr256/bd256 (Q6 1024x4096) | 580 → 585 | 322 → 338 | 48 → 40 | 5 → 5 | unchanged | 6 → 6 |
   | q6 lr256/bd512 (Q6 151936x4096) | 582 → 595 | 332 → 342 | 40 → 40 | 5 → 5 | unchanged | 6 → 6 |
   | q6 lr384 (Q6 4096x12288) | 582 → 596 | 330 → 330 | 40 → 40 | 5 → 5 | unchanged | 6 → 6 |

   - **On Q4** the only opcodes that change are decode-type: SEL 16 → 6, ISETP.GE.U32 10 → 6, SHF.R.U32.HI
     48 → 38, +10 SHF.R.U64, +4 VIMNMX.U32, and ±1 IADD3/IMAD/LEA.
   - **On Q6** the guarded form costs nothing: NVVM already proves its amounts (`bs`, `8*so`, `hs`) are below
     32, so there are no clamp SELs. The Wide form then adds 64-bit shifts (+22 SHF.R.U64).
   - For comparison, the reviewer's funnel-everywhere variant: q4 LDG.128 10 → 2 + 32 scalar; Q6 5 → 1 + 16.
3. **Semantics.** A host C++ check (`sem.cpp`, gcc) compared the Wide forms with §5.1's reference:
   - forms: `shl`/`lshr` on u32, `shl` on i32 via u32, `shr` on i32;
   - x ∈ {0, 1, 0x80000000, 0xFFFFFFFF, 0x12345678, 0x7FFFFFFF, 0xDEADBEEF};
   - amounts 0, 1, 15, 31, 32, 33, 40, 63, 64, 255, 2^31 − 1, 2^31, 2^32 − 2, 2^32 − 1, and a stride-65521 sweep
     of all 2^32 amounts.

   Result: 0 mismatches.
4. **H2 (guard 1 moved below the `tid`/`team`/`wi` reads, in the `.cu`).**
   - Both picks: `S2R SR_TID.X` now issues first.
   - lr160: registers 40, totals unchanged, loop opcode-identical after normalisation.
   - **lr256: registers 40 → 44, and the loop is not opcode-identical.**

   lr256 is the pick of the small class and of the class that regressed under the earlier guard fold. H2 is
   therefore expected to fail its static condition.

---

## 2. Expected value (what R5 can realistically deliver)

- **The gap.** Q4_K 1024x4096 scores 0.9347 (6.5 points). In the exploratory xb placement:
  - about 2–3 points come from prologue and signature (guards, launch bounds);
  - about 4.5 points lie in the loop body and epilogue (s5, same session).

  In the harness, the guard fold measured only +1.3 % on the small class, cost 0.6 % on Q4_K 4096x12288, and
  launch bounds were about 0.
- **H1 (the decode clamps), by the reviewer's bound.**
  - The arithmetic: about 11 issue slots per warp × about 5 active warps × about 21 rows per SM (48 SMs) is
    about 1.2 K warp-instructions per SM. That is about 300 issue cycles on 4 schedulers, or **at most about
    1 % of a ~13.8 µs launch** even if fully exposed (`r5_diagnosis.json`, `fit_data`: axc once 13.84 µs per
    launch).
  - In practice it is partly hidden behind two memory latencies. So H1 can explain **at most about a quarter
    of the 4.5-point residual**, plausibly less.
  - The session of record's SE was 0.0047 over 6 rounds. If the per-round spread is similar, 12 rounds give
    about 0.0033, so a change needs about 0.7 points to clear 2 SE (an assumption, not a measurement).
  - **The engine's session will probably call H1 INDETERMINATE.**
- **H2.** Expected to be dropped on static grounds (§1.6 item 4).
- **H5.** Concerns only Q6 (exploratory +0.3 % to +2.3 % on the small class).
- **Unexplained territory, which R5 does not close.**
  - The other ~3.5 points of the a4→mvt loop/epilogue residual: the engine's "2.5 to 3.5 points of Q4_K's loop
    body".
  - The ~1–2 points of prologue the harness does not reproduce.
  - The common 1.5–2.5 % on the large classes.
  - Candidate mechanisms that static reading cannot decide: issue order around the reconvergence point; the w
    base reload (H4); what mv keeps in its 4 extra registers; nvcc-built against NVRTC-built reference code (side
    B of §5.1); and the epilogue.

  Deciding them needs a **timed single-construct bisection between a4 and mvt on gx10**. For example: mvt with
  the clamped decode inserted; a4 with a 64-bit row pointer. Those variants are hand-edited CUDA C. Running
  them is the engine's decision under its rules (`experiments/` only). R5.2 builds them statically and lists
  them in the hand-off.
- **What R5 delivers, honestly:**
  - item (a), which removes a measurement asymmetry worth about 2.4 / 3.6 points in CU3-style controls;
  - a reproducible static record of the two ports against mv;
  - a small, opt-in code-quality option for the Q4 port;
  - a Q6 candidate;
  - a list of what only a timed experiment can decide.

  It is **unlikely to move the Q4 small-class score measurably**.
- **Order.** R5.2 comes before any emitter or port change. R5.3 and R5.4 use R5.2's tool, and they start only
  after S0 has passed and the tool's tests are green.

---

## 3. Scope

**In scope:**
- item (a) (§4);
- item (c) as static investigation (§5);
- H1 as an opt-in lowering (R5.3);
- H5 as a candidate file;
- the harness switches;
- the hand-off.

**Out of scope:**
- adopting any change (the engine's item (b));
- timed experiments of any kind;
- dependence-chain analysis (removed in r2);
- H4 changes (loop-invariant base hoisting; §13 Q6);
- H6 (going beyond mv);
- any SPIR-V change;
- any language feature;
- any MCP change (the MCP tools are Vulkan-only).

---

## 4. Item (a): the spin-wait bench mode (R5.1)

### 4.1 Why

In each-pass mode the harness waits with `cuEventSynchronize` on an event created with
`CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING`, so the host thread sleeps (`ffi.rs:26-27`, `stream.rs:79`,
`stream.rs:257-264`).
- When the wait returns, the host records the next pass's start event on an idle stream.
- So the GPU-timed interval contains the host path after the wake-up: from `cuEventRecord(start)` to the first
  `cuLaunchKernel` (W6).
- mv's `--sync each` calls `cudaEventSynchronize` under the default `CU_CTX_SCHED_AUTO`, which spins or yields
  by a driver heuristic. Its `--sync each-block` sleeps.
- The new harness mode polls `cuEventQuery`. That is a spinning primitive similar to mv's, not identical.

### 4.2 API (signatures only; `crates/axc-runtime-cuda`)

```rust
// src/ffi.rs: a new driver_api! entry (the macro generates its fake stub)
event_query = "cuEventQuery"(ev: Handle);
pub(crate) const CUDA_ERROR_NOT_READY: CuResult = 600;

// src/stream.rs
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HostWait { Sleep, Spin }   // Spin: no timeout (doc comment says so, and that it occupies a core)
impl CommandStream {
    pub fn submit_and_wait_with(&mut self, how: HostWait) -> Result<(), CudaError>; // submit_and_wait() == Sleep
    #[doc(hidden)] pub fn completed_spin_wait_count(&self) -> u64;
    #[doc(hidden)] pub fn event_query_count(&self) -> u64;
}
// src/bench.rs
pub fn bench_sync_each_pass_spin(stream: &mut CommandStream, plan: &[(&BoundKernel, [u32; 3], &[u8])],
                                 cfg: &CudaBenchConfig) -> Result<CudaBenchResult, CudaError>;
// bench_impl: `sync_each_pass: bool` becomes the private `enum PassSync { Once, EachSleep, EachSpin }`
```

### 4.3 Semantics

- **Which waits spin.** In `EachSpin` every wait of `bench_impl` spins, the bookend waits included, so there
  are 2 + warm-up + timed of them (§13 Q5). `elapsed_ns` is unchanged; it runs after all passes. `bench` and
  `bench_sync_each_pass` are unchanged.
- **The spin wait:**
  1. `self.ctx.enter()`.
  2. `cuEventRecord(sync_event, stream)`. If it fails, take the shared tail.
  3. Loop: call `cuEventQuery` and count the call. On `CUDA_SUCCESS`, stop. On `CUDA_ERROR_NOT_READY`, call
     `std::hint::spin_loop()` and poll again; 600 never reaches `ctx.check`. On any other code, take the
     shared tail.

  There is no sleep, no yield, no timeout, and no clock read.
- **The shared tail**, used by `wait()` and the spin wait alike (W5): `ctx.check(call, rc)`, which poisons on a
  sticky code. Then `cuStreamSynchronize`: on success `clear_pending()`, on failure `leak_pending()`. Then
  return the first error. A failed wait increments no completion counter.
- **Counters.** A successful spin wait increments `completed_waits` and `completed_spin_waits`. Each query
  increments `event_queries`.

### 4.4 Harness (`examples/matvec_pass.rs`)

- `--sync once|each-pass|each-pass-spin`, parsed into `SyncMode`. `once` stays the default.
- The JSON `"sync"` field takes the same three strings.
- New JSON object: `"host_waits": {"total", "spin", "event_queries"}`, the counter deltas over the benchmark
  call.
- The default output keeps every existing key and value; only new keys are added (AT-3123).

### 4.5 Why not the spike's code

The spike's `submit_and_wait_spin` has no fallback on error and passes a bare `mode: u8`. Neither is reused.

### 4.6 Test plumbing for AT-3121 (W4, O5)

- `#[cfg(test)] pub(crate) fn CudaContext::fake_with(ordinal: u32, tweak: impl FnOnce(&mut ffi::Driver)) ->
  CudaContext` builds the fake context and lets the test replace driver entries.
- Programmable stubs: `extern "C"` functions whose behaviour and call counts live in statics (`AtomicU32`
  sequences). Every test that uses them holds the new `pub(crate) static FAKE_DRIVER_LOCK: Mutex<()>` and
  resets the statics.
- The sticky-error case uses ordinal **3121**. It must be unused elsewhere; the poison map is global per
  ordinal (`context.rs:72-76`).

---

## 5. Item (c): the static investigation (R5.2)

### 5.1 Steps

- **S0.1 (first action).** Copy into `.pipeline/benchmarks/cuda/r5/`, with a `MANIFEST.sha256`, before the
  scratchpad can be cleaned:
  - the spike's `q4var/{a0,a2,a2m,a2k,a4_all,mvt_q4_256}.{cu,cubin,s}`;
  - `q6k_matvec_v14_r5.axc`;
  - `r5_experiments.json` and `r5_diagnosis.json` (as `spike/`);
  - the E5 disassembly of the timed nvcc-built `mv_sm121` (`scratchpad/r5x/e5/*.raw`, `*.s`), with its
    provenance as far as the spike records it ("E5_binary_facts");
  - the engine's `experiments/e0_cuda/mv.cu` (read-only copy, SHA-256 `16427d779e2b43b5…`), as a measuring
    stick, never compiled into anything shipped.
- **S0.2** Regenerate the five committed kernels from the examples with their holes. The `.cu` must be
  byte-identical (AT-3125a).
- **S0.3** Rebuild their cubins with NVRTC 13.0.88. Byte identity is preferred. Otherwise the normalised SASS
  must be identical (normalisation of `tools/sass_hash.py`: addresses and encodings dropped, control-flow
  targets replaced). The report records which level held. Stop only if the SASS differs (AT-3125b).
- **S0.4** Disassemble all five locally and compare with the committed `.sass` instruction lines. Record the
  cuobjdump version (W8).
- **S0.5** Rebuild a0/a4/mvt from the copied `.cu`. Compare with the copied cubins, and record equality or the
  difference.
- **S1** The static facts (§5.2) for each pick:
  - current (Guarded) and Wide, both ports, all five picks;
  - a4 and mvt;
  - mv's `q4_v32<160|256>` and `q6_v14<256|384>` from the NVRTC slice (side B);
  - the E5 nvcc disassembly as a third reference, if S0.1 established its provenance; otherwise labelled
    "unverified".
- **S2** The facts for the R5.4 candidates: H5 alone, H5 + Wide, and H2 (guard moved) at both Q4 picks.
- **S3** Write the report `.pipeline/benchmarks/cuda/R5-STATIC.md` and `R5-STATIC.json`, and commit the
  listings in `.pipeline/benchmarks/cuda/r5/`. The report gives facts, not verdicts on speed. It lists:
  - for each candidate, whether its static invariants hold (§6), which decides whether it is offered;
  - the a4↔mvt single-construct bisection variants that only a timed experiment could judge (§2).

**The mv slice (W15).**
- Prepend `#include <cuda_fp16.h>` (NVRTC's built-in header).
- Take the text of the copied `mv.cu` from the line `typedef unsigned int u32;` through the closing brace of
  `q6_v14`. It must contain the definitions of `u32`, `u64`, `FI`, `ABL` (from its `#ifndef ABL` block, default
  0), `h2f`, `XF`, `reduce_write`, `q4_lane`, `q4_v32`, `shr128` and `q6_v14`.
- Append explicit instantiations of `q4_v32<256,1,XF>`, `q4_v32<160,1,XF>`, `q6_v14<256,1,XF>` and
  `q6_v14<384,1,XF>`.
- The tool refuses to run, naming what is missing, if either anchor or any named definition is absent, or if
  the SHA-256 differs.

### 5.2 The tool: `crates/axc-runtime-cuda/examples/r5_static.rs`

It is `[[example]]` with `test = true`. Its host-only unit tests never dlopen NVRTC and never create a CUDA
context. It has two modes.

**`build`** (needs `--nvrtc PATH`):
- emits a port at given holes, through the harness's textual path, with `--shift-lowering guarded|wide`; or
  takes a `.cu` file; or the mv slice;
- compiles with `Nvrtc::open` and `nvrtc_options(CompiledImage::Cubin { arch: (12, 1) }, &default)`;
- writes `.cu`, `.cubin`, `cuobjdump -sass` and `cuobjdump -res-usage` output, and SHA-256 of the `.cu` and the
  cubin (via `sha256sum`, recorded with its version).

**`facts`** (host-only; reads a listing) computes, per function:
- `total`: non-`NOP` instruction count.
- `loop`: the span `[target, branch]` of the predicated (`@P`/`@!P`/`@UP`) backward `BRA` with the largest span.
  Unpredicated backward branches (for example a self-loop after `EXIT`) are excluded. If there is none, the
  result is an error.
- Counts per region (prologue = before the loop, loop, rest): by opcode root and by full mnemonic for every
  memory operation (`LDG*`, `LDS*`, `LDL*`, `STL*`, `LDC*`, `STG*`, `STS*`), predicated forms included.
- The `.128`/`.64`/32-bit **LDG width histogram**, and the **LDL/STL count**.
- **Registers**, from `-res-usage` `REG:`.
- **`s2r_before_first_exit`**: a boolean.
- The **normalised opcode sequence** of each region: registers → `R`, uniform registers → `UR`, predicates →
  `P`, immediates and addresses → `#`, predicate guards kept as `@P`/`@!P`. It supports sequence equality and an
  LCS diff of changed spans (report only).
- **Issue positions** (report only): loop indices of the first and last `LDG`.
- **The decode region** (report only, C2): the innermost `BSSY.RECONVERGENT`…`BSYNC.RECONVERGENT` pair inside
  the loop that contains an `SHF*` whose shift-amount operand is a register; its instruction count.

Any line that looks like an instruction but does not parse is an error naming the line (fail closed). Unknown
opcodes are counted under their root and are not errors; no gate depends on a list of known opcodes.

### 5.3 Runtime accessor (O6, C6)

`CudaKernel::image_digest(&self) -> u128` is the xxh3-128 of the image bytes actually loaded (compiled or from
the cache), computed once in `load_kernel` and stored in `KernelInner`. `xxhash-rust` is already a dependency.
The harness JSON records it per kernel. AT-3128/3129 compare it.

### 5.4 Report metadata

`R5-STATIC.json` records:
- the NVRTC version (`nvrtcVersion`) and library path;
- the `cuobjdump --version` output;
- every input's SHA-256;
- the commit;
- the date.

---

## 6. Hypotheses, the candidates, and their static invariants

The invariants are **necessary conditions for offering a candidate, never evidence of speed**.

### H1 — the emitter's shift-amount clamp in the Q4 scale decode (R5.3)

**Evidence.** §1.4 item 1; the reviewer confirmed it instruction by instruction. **The limit** (C3, §2):
- the clamp delays the x loads only through the reconvergence point;
- it is bounded at about 1 % of a launch;
- static analysis cannot establish its effect on time.

**The lowering** (`crates/axc-codegen-cuda`):

```rust
// src/emit.rs
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ShiftLowering { #[default] Guarded, Wide }
pub struct CudaCodegenOptions { pub assume_buffer_align_16: bool, pub shift_lowering: ShiftLowering }
```

**The rule** (mechanical, per compile, no per-site selection). In a `Wide` compile:
- **Which shifts:** every `shl`, `lshr` or `shr` whose value type is u32 or i32 and whose amount is not an
  `HirExprKind::IntLit`.
- **The helper:** each is emitted through a prelude helper, new `Helper::WideShift`:
  - `axc_shl_w32(x, n)` = `(unsigned)((unsigned long long)(unsigned)x << s)`;
  - `axc_lshr_w32(x, n)` = `(unsigned)((unsigned long long)(unsigned)x >> s)`;
  - `axc_shr_w32i(x, n)` = `(int)((long long)(int)x >> s)`, for i32 `shr`;
  - u32 `shr` uses `axc_lshr_w32`.

  In each helper, `s = ((unsigned)n < 32u) ? (unsigned)n : 32u`. An i32 `shl` goes through `axc_shl_w32` with
  explicit casts. (`lshr` on i32 is rejected by HIR, CU §5.1.)
- **Unchanged in both modes:**
  - literal amounts (`emit.rs:747-754`);
  - 8-, 16- and 64-bit value types (Guarded templates);
  - SPIR-V.
- **Semantics:** equal to §5.1 for every amount (checked on the host, §1.6 item 3; AT-3128 checks it on the
  GPU). There is no `asm` and no intrinsic: NVVM sees plain 64-bit shifts and a `umin`, folds constant amounts
  after unrolling, and keeps the loads vectorised (§1.6 item 2).

**Default: Guarded, and Wide cannot become the default.**
- On Q6, NVVM already proves the amounts are in range, so Guarded costs nothing there, and Wide is longer at
  every Q6 pick (§1.6 item 2).
- No lowering is never worse. Which one is better depends on NVVM's range knowledge, which the emitter does not
  have.
- With the default unchanged, every existing `.cu`, sidecar, golden and cubin stays byte-identical, and the
  engine can compare from one commit.
- The sidecar's `CudaCodegenOptionsMeta.shift_lowering` is omitted when Guarded (`skip_serializing_if`) and
  defaults to Guarded on read (`#[serde(default)]`).

**Surfaces:**
- the CLI `axc compile --target cuda --cuda-shift-lowering guarded|wide` (default guarded; refused with
  `--target spirv`);
- the harness `--shift-lowering q4=wide` (repeatable, `QUANT=MODE`);
- `r5_static build --shift-lowering`.

**Sunset (W9; decided here).** After the engine's session on a pin that carries R5:
- If the engine adopts Wide for some kernel, Wide stays as a documented per-compile option. The Q6 data is the
  standing reason why it cannot be the default.
- If the engine does not adopt it, a follow-up deletes Wide and `--cuda-shift-lowering`.

Either way there is no third lowering.

**Why do it at all.** On both Q4 picks it removes 11 instructions (the loop goes from 291 to 280 at lr256)
with registers, vector loads and FMA work unchanged. That is a code-quality improvement for the port the
decode cost was found in. It is offered as an option; **no speed-up is claimed**. It is small: one enum, one
branch in `bitwise()`, three helpers, one CLI flag, a meta field.

**Static invariants for offering Wide for a kernel** (AT-3131, at each pick, Wide against Guarded):
1. the LDG width histogram is equal;
2. the LDL/STL count is 0;
3. the register count is not higher;
4. the loop FFMA, FADD and I2FP counts are equal (the unrolled `lshr(wq, 8*i)` region is intact);
5. total and loop instruction counts are strictly lower.

All five hold on both Q4 picks (§1.6). On the Q6 picks 1–4 hold and 5 fails, so **Wide is offered for the Q4
port only**. The Q6 rows are recorded, with the expected failure of 5 asserted, so a change in NVVM's behaviour
is noticed.

**Risk.** Register allocation or scheduling could shift on a large Q4 class (the guard fold cost 0.6 % on Q4_K
4096x12288). The invariants are necessary, not sufficient; the engine's session judges every class.

### H2 — guard 1 before the thread-id read (decided in R5.2; expected dropped)

The evidence is in §1.3 and §1.6 item 4. The candidate is the port with `if m == 0u32 { return; }` moved below
the `tid`, `wl`, `team` and `wi` lines.

**Static invariants, at both Q4 picks:**
- `s2r_before_first_exit`;
- registers equal;
- the loop's normalised sequence equal;
- the prologue LCS diff contains only the moved guard's instructions.

They are **necessary, not sufficient** (C7). The preliminary check fails at lr256 (registers 40 → 44, loop
changed). If S2 confirms it, H2 is recorded as dropped: no file under `examples/r5/`, and AT-3132/3133 are
retired. If S2 contradicts the preliminary check, AT-3132/3133 are implemented as specified in §8.

### H3 — `__launch_bounds__` (report only)

The S1 facts record whether the epilogue reloads `SR_CgaCtaId` after the barrier (the spike's claim). No change
is made in this milestone. The evidence (a0/a1 1.0069 xb; about 0 in the harness on the small class) does not
justify one.

### H4 — the w base reloaded from the constant bank (report only)

The S1 facts record the in-loop `LDC` count and position for current, a4, mvt and the nvcc reference. Note: mvt
also reloads the x base in its loop (`mvt.s` 0x730). No change is made (§13 Q6).

### H5 — Q6 realignment select ladder (R5.4)

- **The candidate:** `examples/r5/q6k_matvec_v14_fs.axc`, re-derived from the spike's
  `q6k_matvec_v14_r5.axc` with the current port's guards (not the folded `_r5gm`). It realigns without the
  dynamically indexed `win[8]`, and sign-extends with `shr(shl(x, 24), 24)` on i32. The reviewer confirmed
  both are equal for every input.
- **Static invariants**, at every Q6 pick (lr256/bd256, lr256/bd512, lr384), both alone and with Wide:
  - LDG width histogram equal to the current port's;
  - LDL/STL 0;
  - registers not higher;
  - loop instruction count lower than the current port's.

  A combination that fails is not offered.
- **Risk:** it changes every Q6 class's loop (B and the head class).

### H6 — beyond mv (not in this milestone)

Issuing the x loads before the decode, or a branch-free decode. Both change register pressure on every class.

---

## 7. Correctness oracle

- Candidates must be bit-identical on CUDA, against the current kernel run in the same test on the same device.
  Wide and H5 are integer-only.
- The f64 oracle and the cross-backend checks use the tolerances of the CU design §9 (normwise ≤ 1e-5; per row
  ≤ 1e-5 · Σ|w x|).
- The shift probe must be bit-exact against a CPU model of §5.1.

---

## 8. Acceptance tests

**Gates.**
- **GPU tests:** CLAUDE.md's gates. CUDA tests need `AXC_ENABLE_CUDA_TESTS=1`. Differential tests also need
  `AXC_ENABLE_GPU_TESTS=1` and the NVIDIA Vulkan ICD.
- **Static tests** (`#[ignore]`): `AXC_ENABLE_R5_STATIC_TESTS`.
  - Unset: skip line.
  - `1`: run.
  - Any other value: fail ("set to 1 or unset").
  - With `1`, `AXC_R5_NVRTC_LIB` must name a library whose `nvrtcVersion` is 13.0; otherwise the test fails.
  - Each static test prints `AT-31xx ran: …`.
- Memory per test ≤ 1 GiB. No test compares durations.

**R5.1**
- **AT-3120** (`tests/gpu_stream.rs`, CUDA) `at_3120_bench_sync_each_pass_spin_counts_spin_waits`. Plans: those
  of AT-3072 (one 3+9, three 0+5, one 2+1).
  - Spin mode: `completed_wait_count` and `completed_spin_wait_count` each increase by exactly 2 + warm-up +
    timed; `event_query_count` by at least that.
  - `bench` and `bench_sync_each_pass` on the same stream: spin count +0; waits +2 and +2 + warm-up + timed.
  - `pass_ns.len() == timed`, each entry > 0, min ≤ median ≤ max (precedent, §0).
  - Pending kernels are 0 after each call. Zero timed passes are refused.
- **AT-3121** (`src/stream.rs` unit test, under `FAKE_DRIVER_LOCK`, ordinal 3121 for the sticky case)
  `at_3121_spin_wait_host_logic`.
  - **Query returns 600 k times then 0** (k = 0, 1, 1000): exactly k + 1 queries; one completed wait and one
    completed spin wait; pending cleared; `event_synchronize` never called; no poisoning.
  - **A Spin wait followed by a Sleep wait** on the same stream: the counters are independent.
  - **Query returns 700:** `Driver { call: "cuEventQuery", code: 700 }`; ordinal 3121 poisoned;
    `stream_synchronize` called once; only `event_queries` changed. A failing `stream_synchronize` leaks the
    pending lists; a succeeding one clears them.
  - **Query returns 1:** error, no poisoning.
  - **`cuEventRecord` returns 1:** `Driver { call: "cuEventRecord", .. }`, zero queries, the shared tail is
    taken (`stream_synchronize` called).
- **AT-3122** (`gpu_stream.rs`, CUDA, child process as AT-3074)
  `at_3122_spin_wait_reports_a_fault_in_a_child_process`. After `oob_write`, `submit_and_wait_with(Spin)`
  returns `Driver`, later calls return `ContextPoisoned`, the completion counters are unchanged, and the
  sentinel line is printed.
- **AT-3123** (`matvec_pass.rs` unit tests)
  - The `SyncMode` parse: default `Once`; `each-pass`; `each-pass-spin`; unknown values refused.
  - The JSON strings of the three modes.
  - `host_waits` built from fixed counter deltas.
  - A fixed-input JSON builder test: the default (`once`) output keeps every key the pinned harness wrote, with
    the same `"sync"` value.

**R5.2**
- **AT-3124** (`r5_static.rs` unit tests, host-only, in `cargo test --workspace`)
  `facts_on_synthetic_listings`. Hand-built SASS fixtures with hand-derived answers:
  - no backward branch → error;
  - two predicated backward branches → the larger span is the loop;
  - an unpredicated backward `BRA` is ignored;
  - predicated and unpredicated `LDG.E.128`/`LDG.E.64`/`LDG.E` → the histogram;
  - `LDL`/`STL` counted;
  - S2R before EXIT and EXIT before S2R;
  - `-res-usage` parsing;
  - two `Function :` sections selected by name;
  - normalisation: equal under register renaming and immediates; unequal under an opcode change or a guard
    polarity change;
  - an LCS diff with one inserted span;
  - the decode-region rule on a nested BSSY fixture (inner pair chosen; a pair without a register-amount `SHF`
    is skipped);
  - an unparsable instruction line → error naming the line.

  Separately, as a labelled change detector, the facts of the committed `q4k_matvec_v32_lr256_bd256.sass` and
  `q6k_matvec_v14_lr256_bd256.sass` are pinned to the values S1 records, with the files' SHA-256. The values
  are filled in after S1; they are not taken from §1.
- **AT-3125a** (`r5_static.rs` unit test, host-only; emitter only, no NVRTC) `regenerated_cu_is_identical`: the
  five committed `.cu` files equal the regenerated ones byte for byte.
- **AT-3125b** (static) `rebuilt_cubins_match`: per kernel, the cubin is byte-identical; otherwise the
  normalised SASS is identical. It prints which level held and fails otherwise.
- **AT-3126** (static) `mv_slice_is_checked`:
  - a copy of `mv.cu` with one byte changed is refused;
  - a copy with an anchor removed is refused, naming it;
  - the real copy builds;
  - the four symbols `_Z6q4_v32ILi256ELi1E2XFEvPKjPKvPfii`, `…ILi160…`, `_Z6q6_v14ILi256ELi1E2XFEvPKjPKvPfii`
    and `…ILi384…` are in the cubin.

**R5.3** (after R5.2's S0 and AT-3124)
- **AT-3127** (`axc-codegen-cuda` unit tests and `tests/golden.rs`, host-only) `wide_lowering_text`:
  - With default options every golden is unchanged, with no re-blessing.
  - With Wide: non-literal u32 `shl`/`lshr`/`shr`, i32 `shl` and i32 `shr` use the `_w32` helpers; literal
    amounts and 8/16/64-bit types emit exactly what Guarded emits.
  - The sidecar has no `shift_lowering` key by default and `"shift_lowering": "Wide"` under Wide.
  - An old sidecar JSON without the key deserialises to Guarded.
  - The source hashes and runtime `cache_key`s of the two builds differ.
- **AT-3128** (`crates/axc-driver/tests/cuda_differential.rs`, CUDA+GPU; fixture `cu_shift_probe.axc`)
  `at_3128_shift_probe_bit_exact_under_both_lowerings`.
  - Inputs: x ∈ {0, 1, 0x80000000, 0xFFFFFFFF, 0x12345678} ∪ 59 seeded values; n ∈ 0..=40 ∪ {63, 64, 255, 2^31,
    2^32 − 1}, plus −1 and −32 for i32; all runtime inputs.
  - Operations: u32 `lshr`/`shl`/`shr` and i32 `shl`/`shr`.
  - CUDA must be bit-exact against the CPU model under Guarded and under Wide. The Vulkan leg covers only the
    n < 32 rows, bit-exact.
  - **Non-vacuity:** the two `.cu` texts differ; only the Wide text contains `axc_lshr_w32`; the sidecar key is
    present only for Wide; the `image_digest()`s differ.
- **AT-3129** (`cuda_differential.rs`, CUDA+GPU) `at_3129_ports_bit_identical_under_both_lowerings`.
  - Kernels: q4 at lr160 and lr256; q6 at lr256/bd256, lr256/bd512 and lr384. These are every pick a class
    uses, on AT-3089/AT-3090's synthetic shapes including 1024x4096.
  - y must be bit-identical between Guarded and Wide on the same device.
  - The Wide builds also pass `port_case` (the f64 oracle and the cross-backend bound).
  - The same non-vacuity assertions as AT-3128.
- **AT-3130** (host-only, script) SPIR-V identity: `python3 scripts/spirv_identity.py --base-axc BASE/axc
  --new-axc target/release/axc --examples BASE/examples --new-examples examples --out OUT` must print `N/N
  identical`, where BASE is a worktree of the merge base. `examples/r5/` and the new fixture are outside its
  scope (W10).
- **AT-3131** (static) `wide_static_invariants`: at each of the five picks, invariants 1–4 of §6 H1 hold. On
  the two Q4 picks invariant 5 holds; on the three Q6 picks the test asserts that it does not (a recorded
  expectation).
- **AT-3135** (`crates/axc-driver/tests/cuda_cli.rs`, host-only):
  - `axc compile q4k… --target cuda --cuda-shift-lowering wide` exits 0, and the sidecar has the key.
  - With `guarded` or without the flag, the output is byte-identical to today's.
  - `--cuda-shift-lowering sometimes` is refused.
  - The flag with `--target spirv` is refused.

**R5.4**
- **AT-3132 / AT-3133** (only if S2 contradicts §1.6 item 4):
  - AT-3132, static: H2's invariants (§6) at lr160 and lr256.
  - AT-3133, CUDA+GPU: AT-3089's shapes and picks bit-identical to the current q4 port on CUDA, within §9 on
    Vulkan; AT-3090b's M = 0, invalid-K and host-refusal cases.
- **AT-3134** H5:
  - CUDA+GPU: AT-3090's shapes and picks bit-identical to the current q6 port on CUDA, within §9 on Vulkan;
    AT-3090b's cases.
  - Static: §6 H5's invariants at the three Q6 picks, alone and with Wide.
- **AT-3136** (`matvec_pass.rs` unit tests, host-only) for the new harness switches:
  - parse `--q4-source FILE`, `--q6-source FILE` and `--shift-lowering q4=wide` (repeatable; an unknown quant
    or mode is refused);
  - a source whose entry point or parameter order differs from the port's is refused;
  - the JSON records `q4_source`, `q6_source`, `shift_lowering` and per-kernel `image_digest`.

**QA commands** (added to CLAUDE.md; QA quotes every `ran` line):

```
cargo test --workspace
AXC_ENABLE_CUDA_TESTS=1 cargo test -p axc-runtime-cuda -- --ignored --test-threads=1
AXC_ENABLE_CUDA_TESTS=1 AXC_ENABLE_GPU_TESTS=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json \
    cargo test -p axc-driver --features cuda -- --ignored --test-threads=1 --skip at_3002
AXC_ENABLE_R5_STATIC_TESTS=1 AXC_R5_NVRTC_LIB=/usr/local/lib/ollama/mlx_cuda_v13/libnvrtc.so.13.0.88 \
    LD_LIBRARY_PATH=/usr/local/lib/ollama/mlx_cuda_v13 \
    cargo test -p axc-runtime-cuda --example r5_static -- --ignored --nocapture --test-threads=1
python3 scripts/spirv_identity.py ...   # AT-3130, as above
```

QA also runs the existing AT-3069 compute-sanitizer command, and `cargo clippy --workspace --all-targets` must
be clean.

---

## 9. Staged plan and exits

| Stage | Work | Exit |
|---|---|---|
| R5.0 | This design (r2) | both reviewers APPROVE |
| R5.1 | §4; AT-3120 … 3123 | QA + both code reviewers APPROVE; local commit. Independent of R5.2 |
| R5.2 | S0.1 first, then §5; AT-3124, 3125a/b, 3126; the report | **A:** S0.2/S0.3 pass → the report is committed, and R5.3/R5.4 may start for the candidates whose invariants S1/S2 found to hold. **B:** S0.2 or S0.3 fails → the static basis differs from what was timed. Stop, report, and make no emitter or port change |
| R5.3 | H1 Wide; AT-3127 … 3131, 3135 | AT-3131 holds on the Q4 picks → keep, offered for Q4 only. Otherwise not merged |
| R5.4 | H5 (and H2 only if S2 contradicts §1.6), harness switches; AT-3134, 3136 (3132/3133 conditional) | per candidate: invariants hold and bit identity holds → offered; otherwise dropped |
| R5.5 | Hand-off (§10) | delivered; this repository's R5 work pauses until the engine reports |

**The Coder must not:**
- time anything on the workstation GPU (no `matvec_pass` timing runs, no `axc bench`, no profiler), or write a
  speed claim anywhere;
- ssh, push, touch the engine repository or its pin;
- change any codegen default, the emitted text of any existing kernel, or `examples/q4k_matvec_v32.axc` or
  `examples/q6k_matvec_v14.axc`;
- touch `.pipeline/history/*.jsonl`;
- add a language feature, `asm`, or intrinsics to the shift lowering;
- reuse spike code without reviewing it against this design.

---

## 10. Hand-off to the engine (R5.5): `.pipeline/benchmarks/cuda/R5-HANDOFF.md`

The file contains:
- **The build.** The exact commit, the build line (`cargo build --release -p axc-runtime-cuda --example
  matvec_pass`), and a statement checked by AT-3123: the default (`--sync once`, no new switches) output keeps
  the pinned harness's keys and values.
- **The invocations**, from one binary:
  - current;
  - `--shift-lowering q4=wide`;
  - `--q6-source examples/r5/q6k_matvec_v14_fs.axc`;
  - the **combined** column: exactly the combinations R5.2 built and checked statically, which are H1 (Q4) + H5
    (Q6) if both are offered.
- **Per candidate and pick:**
  - the SHA-256 of the emitted `.cu` and of the NVRTC 13.0.88 sm_121 cubin (from `r5_static build`);
  - the `image_digest`;
  - the static facts (§5.2), with the classes at risk: every Q4 class for H1, every Q6 class for H5.
- **Expectations, stated plainly:**
  - the bound of §2 for H1 and the likely INDETERMINATE;
  - that the decode cost does not exist on the Vulkan path (plain `OpShiftRightLogical`).
- **The spin-wait mode** for rule 2's each-pass cross-check:
  - `--sync each-pass-spin` against `mv --sync each`;
  - `--sync each-pass` against `mv --sync each-block`;
  - with W6's note that the primitives are similar, not identical;
  - with W7's request to confirm the CPU-busy gate excludes the timed process itself.
- **Bisection variants.** The a4↔mvt single-construct variants that R5.2 built statically, with their facts,
  for a timed bisection the engine may choose to run under its rules.
- **The decision rule.** One sentence pointing to ruling 2 for the decision rule. No rule is stated here.

---

## 11. Edge cases

- `cuEventQuery` on a never-recorded event returns success; the spin wait always records first.
- A spin wait on an empty stream completes on the first query.
- 600 never reaches `ctx.check`.
- Wide with n = 32, 2^31, 2^32 − 1 and negative i32 amounts gives 0, or the sign fill for `shr`.
- A Wide compile of a kernel with no non-literal 32-bit shift emits text identical to Guarded except for the
  sidecar key. AT-3127 covers this; the non-vacuity assertions of AT-3128/3129 therefore use kernels that do
  have such shifts.
- `--shift-lowering q6=wide` is allowed (Wide is legal everywhere), but the hand-off does not offer it.
- An `r5_static` anchor or definition is missing: the tool refuses and names it.

---

## 12. Documentation updates

- **DESIGN.md**, CUDA section: R5 (the spin-wait mode, `ShiftLowering::Wide` opt-in, the static tool; no timing
  claims).
- **CU-cuda-backend.md §5.1**: one note that the shift semantics are unchanged and that an opt-in Wide lowering
  of non-literal 32-bit shifts exists (R5).
- **CHANGELOG.md**: `[Unreleased] — R5 (AT-3120..AT-3136)`.
- **CLAUDE.md**:
  - "Current feature set": two or three lines;
  - environment variables: `AXC_ENABLE_R5_STATIC_TESTS` and `AXC_R5_NVRTC_LIB`, next to `AXC_NVRTC_LIB`;
  - the QA command lines of §8.

---

## 13. Risks

1. R5 will probably not move the Q4 small score measurably (§2). That is a planned outcome.
2. NVVM's behaviour differs across NVRTC versions. AT-3131 pins the facts to 13.0.88 and records the Q6
   expectation, so a change is noticed.
3. A candidate could help the small class and cost a large one. Candidates are opt-in or new files; the
   engine's session judges every class and pass.
4. Machine state moves small-class ratios by about 4 points (§1.3). This is the engine's to control.
5. The provenance of the E5 disassembly cannot be fully established offline. It is labelled "unverified" if
   so, and it is never a gate.
6. Spinning occupies a host core. The mode is opt-in.

## 14. Open questions: decisions

- **Q1 (opt-in or default).** Opt-in; both reviewers agree. The sunset rule is decided by data (§6 H1): Wide
  cannot be the default because of Q6.
- **Q2 (adoption rule).** Engine only. The hand-off points to ruling 2 and states no rule (pessimistic; the
  optimistic reviewer allowed this).
- **Q3 (the nvcc-built reference).** Yes, as a third reference from the E5 disassembly copied at S0.1, labelled
  by provenance; not a gate. Both reviewers agree.
- **Q4 (spin timeout).** No timeout and no poll-count guard. This keeps parity with the sleeping wait; a faulted
  device ends the loop through the error path. Both reviewers agree.
- **Q5 (bookend waits).** Spin the bookend waits. Both reviewers agree.
- **Q6 (H4).** Deferred. A future milestone needs both a chain analysis that sees the reconvergence point and
  an engine-side signal. Both reviewers agree.
- **Q7 (the static-test gate).** `AXC_ENABLE_R5_STATIC_TESTS` (boolean, CLAUDE.md convention) plus
  `AXC_R5_NVRTC_LIB` (path, checked to be 13.0).
  - Reusing `AXC_NVRTC_LIB` (the optimistic suggestion) would change which NVRTC the GPU tests load in the same
    command.
  - Failing every `--ignored` run without NVRTC 13.0 (the pessimistic suggestion) would fail CI's and the
    CUDA QA command's `--ignored` runs, which have no such library, for no defect.
  - The enable flag, the fail-on-misconfiguration rule, the documented command and the quoted `ran` lines give
    the same protection as the CUDA tests' convention.

---

## 15. Architect output (template format)

```json
{
  "verdict": "PROPOSED",
  "revision": "r2",
  "agent": "architect",
  "milestone_id": "R5-small-matvec",
  "summary": "Engine request R5, revised after review. (a) Spin-wait bench mode: HostWait::Spin polling cuEventQuery with the sleeping wait's shared error tail (record failure included), bench_sync_each_pass_spin, harness --sync each-pass-spin; tests count waits and queries, and test the host error logic on programmable stubs. (c) A static investigation that runs before any code change: S0 reproduction (all five committed cubins already rebuild byte-identically with NVRTC 13.0.88), and a trimmed fact tool tested on synthetic listings. H1 is redesigned as ShiftLowering::Wide, a pure-C 64-bit shift by min(n,32) applied mechanically to every non-literal 32-bit shift of a compile. It is opt-in: on Q4 it is 11 instructions shorter with loads and registers unchanged, on Q6 it is longer, so it is not the default. It is offered for the Q4 port as a code-quality option with a stated bound (about 1% of a launch, at most about a quarter of the residual, probably INDETERMINATE). H2 is expected dropped (registers 40 to 44 at lr256). H5 is a Q6 candidate. H3 and H4 are report only. No timing; the engine's 12-round session judges; no pin move.",
  "files_to_create": [
    {"path": "crates/axc-runtime-cuda/examples/r5_static.rs", "purpose": "NVRTC build + SASS facts (R5.2)"},
    {"path": ".pipeline/benchmarks/cuda/r5/ (spike artifacts, mv.cu copy, E5 listings, MANIFEST.sha256, listings)", "purpose": "S0.1 provenance"},
    {"path": ".pipeline/benchmarks/cuda/R5-STATIC.md, R5-STATIC.json, R5-HANDOFF.md", "purpose": "report and hand-off"},
    {"path": "crates/axc-driver/tests/fixtures/cuda/cu_shift_probe.axc", "purpose": "AT-3128"},
    {"path": "examples/r5/q6k_matvec_v14_fs.axc", "purpose": "H5 candidate"}
  ],
  "files_to_modify": [
    {"path": "crates/axc-runtime-cuda/src/{ffi.rs,stream.rs,bench.rs,context.rs,module.rs,lib.rs}", "changes": "cuEventQuery, HostWait, submit_and_wait_with, shared wait tail, counters, bench_sync_each_pass_spin, PassSync, fake_with + FAKE_DRIVER_LOCK (test), image_digest"},
    {"path": "crates/axc-runtime-cuda/examples/matvec_pass.rs, Cargo.toml", "changes": "SyncMode, host_waits, --q4-source/--q6-source/--shift-lowering, image_digest; [[example]] r5_static test=true"},
    {"path": "crates/axc-codegen-cuda/src/{emit.rs,prelude.rs,meta.rs,lib.rs}", "changes": "ShiftLowering {Guarded, Wide}, Helper::WideShift, sidecar field omitted at default"},
    {"path": "crates/axc-driver/src/{cli.rs,main.rs}", "changes": "--cuda-shift-lowering"},
    {"path": "crates/axc-runtime-cuda/tests/gpu_stream.rs, crates/axc-driver/tests/{cuda_differential.rs,cuda_cli.rs}, crates/axc-codegen-cuda/tests/golden.rs", "changes": "ATs"},
    {"path": "DESIGN.md, .pipeline/milestones/CU-cuda-backend.md (section 5.1 note), CHANGELOG.md, CLAUDE.md", "changes": "documentation and QA lines"}
  ],
  "dependency_graph": {"axc-runtime-cuda (example r5_static)": ["axc-driver (dev)", "axc-codegen-cuda", "nvrtc module"], "axc-codegen-cuda": ["axc-hir"]},
  "spirv_capabilities_required": [],
  "spirv_extensions_required": [],
  "cuda_requirements": {"driver_api_added": ["cuEventQuery"], "intrinsics": [], "min_compute_capability": "8.0 (unchanged)"},
  "technical_spec": "Sections 0-12 of .pipeline/milestones/R5-small-matvec.md (r2)",
  "acceptance_tests": "AT-3120..3123 (R5.1); AT-3124, 3125a, 3125b, 3126 (R5.2); AT-3127..3131, 3135 (R5.3); AT-3134, 3136, and AT-3132/3133 only if S2 contradicts the H2 preliminary check (R5.4); AT-3137..3139 spare",
  "correctness_oracle": "Candidates bit-identical to the current kernel on CUDA in the same test; CU design section 9 against the f64 oracle and across backends; shift probe bit-exact against a CPU model of section 5.1; non-vacuity asserted (texts, sidecars and image digests differ). No timing.",
  "edge_cases": "Section 11",
  "open_questions": [],
  "self_check": {"read_claude_md": true, "read_design_md": true, "no_implementation_code": true, "spirv_lowering_specified_for_every_annotation": "n/a (no annotation added)", "no_timing_in_any_test": true, "memory_cap_respected": true, "every_review_finding_mapped": true}
}
```
