# R5 — small-matrix matvec gap: spin-wait bench mode and a static SASS investigation

**AT-3133 is historical as of E1** (`.pipeline/milestones/E1-hoist-index-base.md`; its last run was clean at `177f29c`).

**Status:** r3 implemented (`d6a9f2b`..`0606279`). **r4/r5 = Addendum B** (end of file): the engine's R5 timing
results, the decision on the Wide emitter option, and the "port + row pointer" request. **Addendum B is implemented** (`86d9239`, `66f542e`, `2fa79b6`, `65ed778`): QA
and both code reviewers APPROVE. A follow-up for low-severity review items is in progress. r7 records two
design-text corrections and the Coder's accepted deviation (B.9).
**History:**
- r1 `cec0d7b`: optimistic APPROVE with conditions; pessimistic NEEDS_REVISION (7 blocking findings).
- r2 `8ab68cb`: the pessimistic re-review confirmed C1–C7 resolved and the Wide lowering correct. It returned
  NEEDS_REVISION for two mechanical fixes (B1, B2) and four warnings, and recommended a smaller scope.
- r3 (this revision): applies B1, B2 and the warnings, and adopts the scope recommendation. The emitter option
  R5.3 is deferred to Appendix A with its AT numbers reserved; the Wide lowering is delivered as a text-transform
  bisection variant instead.
- r4 (Addendum B), r5 (Addendum B revised after its reviews): see the end of the file.

**Author:** Architect agent
**Date:** 2026-12-20
**Branch:** `feat/cuda-backend`, base `85f58ed` (the commit the engine pins)
**AT range:** AT-3120 … AT-3139, after the highest existing AT-3119.
- Active: AT-3120 … AT-3133 (§8).
- Reserved for the deferred R5.3 (Appendix A): AT-3134 … AT-3139.

**Requester:** the LLM engine (`/home/rudybear/sources/axiom-llm-engine`, read-only here), request R5 in its
`docs/AXC_REQUESTS.md` and its `DESIGN.md` (revisions 6.12, 6.13, 6.20, 6.29; search "R5").
**Stages (final):**
- R5.1: the spin-wait bench mode.
- R5.2: the static investigation. It starts with S0.1, copying the spike files out of the scratchpad, and it
  builds the bisection variants, including Wide.
- R5.4: the H5 Q6 source candidate and the `--q6-source` harness switch.
- R5.5: the hand-off.
- **R5.3 is deferred** (Appendix A). Its build condition is in §9.

**No compiler crate changes in this milestone** (AT-3133).

---

## Change log r2 → r3

Labels: B and W-r2 = pessimistic re-review of r2 (`r5_design_pessimistic_r2.json`); S = the coordinator's scope
decision.

| Finding | Resolution in r3 |
|---|---|
| **B1** u32 `shr` is specified, but HIR rejects it (`typecheck.rs:5184-5191`, `ShiftRequiresSignedLhs`). | Deleted everywhere. The Wide-covered set is exactly **u32 `shl`, u32 `lshr`, i32 `shl` and i32 `shr`**, the set `sem.cpp` verified. In the text transform (§5.3), `axc_shr`'s new branch is `sizeof(T) == 4 && axc_is_signed<T>::value`, so an unsigned 32-bit `axc_shr` instantiation keeps the existing guarded body. The probe fixture (AT-3128) uses only the four legal operations. One negative case is added (AT-3128 fixture check): a copy of the probe with a u32 `shr` must fail to compile with `ShiftRequiresSignedLhs`, so the omission stays deliberate. The same set is written into Appendix A. |
| **B2** AT-3121's stubs increment the global `ffi::fake::CALLS` while the AT-3062 tests assert `CALLS == 0` under `TEST_CAP_LOCK`; and a poisoned ordinal stays poisoned for the whole process. | **One lock.** `TEST_CAP_LOCK` (`context.rs:367`) is renamed `FAKE_DRIVER_LOCK`, and every unit test that touches the fake driver table, `CALLS` or the programmable-stub statics takes it: the AT-3062 tests (`context.rs:389-430`), the poison tests (`context.rs:~455`) and AT-3121. **Ordinals.** AT-3121 is split into two test functions. `at_3121a_spin_wait_host_logic` covers every non-sticky case on ordinal **3120**, which it never poisons. `at_3121b_spin_wait_sticky_error` covers the single sticky case (query → 700) on ordinal **3121**, used by no other test. Each function starts by asserting its ordinal is not poisoned. (§4.6) |
| **W-r2-1** The §1.6 evidence used the in-template form, not the separate `_w32` helpers. | §1.6 is labelled accordingly. In r3 the in-template form **is** the delivered form (the §5.3 transform), so the evidence and the deliverable coincide. Appendix A notes that a future emitter implementation must be re-measured. |
| **W-r2-2** "Offered for Q4 only" by a strictly-fewer-instructions criterion is a speed proxy. | The criterion is gone. R5.2 builds the Wide transform at **all five picks**, Q6 included, as bisection variants. It records the facts (Q6 lr256/bd256: registers 48 → 40 at +5 instructions; Q4: −11 instructions at equal registers) and makes no offer decision. Which variant is worth timing is the engine's call. In Appendix A, invariant 5 is relabelled a code-quality criterion. |
| **W-r2-3** The removal rule's likely path is build-then-delete churn. | Resolved by S: no flag, option or sidecar field is built now. |
| **W-r2-4** AT-3131 pins a negative. | That AT is deferred (now Appendix A, AT-3139), and the note is kept there. In r3 no test pins a negative instruction-count expectation. The Wide facts are report data, and AT-3130 checks only that they are present and well formed. |
| **W-r2-5** The loop rule assumes a predicated back edge. | Documented in §5.2 as a limitation of the tool, not a property of kernels. A function with no predicated backward branch (for example a rotated loop with an unconditional back edge) makes `facts` stop with "no predicated back edge: the loop rule does not apply to this listing". It does not guess. AT-3124 has the fixture. |
| **W-r2-6** Wide's i32 `shr` relies on an arithmetic right shift of a negative `long long`. | The transformed helper carries the comment "assumes `>>` on a negative signed operand is arithmetic: implementation-defined in C++17, arithmetic under NVVM, the same assumption axc_shr already makes (CU design §5.1)". AT-3127 checks that the comment text is present. AT-3128 checks the behaviour on the GPU (negative x, every amount). |
| **S** Scope. | Adopted. Nothing in the code argues against it: the transform needs no emitter change (the prelude helpers are templates in the emitted text, `prelude.rs:75-100`, and `CudaKernelArtifact`'s fields are public, so a test can load a transformed source); and mv's `--cubin FILE --entry NAME --cubin-geom LR:TPB` already times axc-ABI cubins (`mv.cu` lines 8–9, the spike's xb placement). **Kept:** R5.1; R5.2 with S0.1 first, the facts, and the a4↔mvt variants plus Wide; H5 as an `.axc` candidate with `--q6-source`; R5.5. **Deferred:** R5.3 (Appendix A, AT-3134…3139 reserved). **Removed with R5.3:** `CudaKernel::image_digest` (its only use was R5.3's non-vacuity check; the harness records an xxh3-128 of each emitted `.cu` instead), `--shift-lowering`, `--q4-source`, the SPIR-V identity AT (no compiler change is left; AT-3133 checks that instead) and the documentation edits for the option. Acceptance tests renumbered (table in §8). |

The r1 → r2 change log is kept below for history. Its references to R5.3 ATs (3127–3131, 3135) refer to r2's
numbering; Appendix A maps them to the reserved numbers.

## Change log r1 → r2 (history)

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
   it states no adoption rule (§14 Q2).
3. **No pin move.** Only an Architect revision in the engine repository moves the pin. Nothing here is pushed.
4. **No ssh.**
5. **No change alters the result of an existing kernel.** Each change is one of:
   - new files (R5.2's variants and tool, R5.4's candidate);
   - the host bench path and the harness (R5.1, R5.4).

   No compiler crate changes (AT-3133). Candidates must be bit-identical to the current kernel on CUDA, and
   within §9 of the CU design on Vulkan where they have a Vulkan form (H5).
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

### 1.6 The Architect's CPU-only checks (made for r2) (scratch: `/tmp/claude-1000/s/439074639991/scratchpad/r5arch/v2/`)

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
2. **The Wide lowering**, applied to every non-literal 32-bit shift.
   - Form (W-r2-1): the in-template form, a `sizeof(T) == 4` branch added to each of the three prelude helpers
     by `mk.py`, compared as variant `M` against the committed `G`. This is the form r3 delivers (§5.3), so the
     numbers describe the deliverable.
   - Caveat: the r2 scratch `mk.py` gated `axc_shr`'s branch on size only. B1's signedness condition does not
     change these kernels, which contain no unsigned `axc_shr`. S1 rebuilds every Wide variant from the
     committed transform, and the report's numbers are the ones that count.

   The results:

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
   - forms: `shl`/`lshr` on u32, `shl` on i32 via u32, `shr` on i32 (exactly the four the language has; there is
     no u32 `shr`, B1);
   - x ∈ {0, 1, 0x80000000, 0xFFFFFFFF, 0x12345678, 0x7FFFFFFF, 0xDEADBEEF};
   - amounts 0, 1, 15, 31, 32, 33, 40, 63, 64, 255, 2^31 − 1, 2^31, 2^32 − 2, 2^32 − 1, and a stride-65521 sweep
     of all 2^32 amounts.

   Result: 0 mismatches.
4. **H2 (guard 1 moved below the `tid`/`team`/`wi` reads, in the `.cu`).**
   - Both picks: `S2R SR_TID.X` now issues first.
   - lr160: registers 40, totals unchanged, loop opcode-identical after normalisation.
   - **lr256: registers 40 → 44, and the loop is not opcode-identical.**

   lr256 is the pick of the small class and of the class that regressed under the earlier guard fold. H2 is
   therefore expected to fail its static condition. The pessimistic re-review reproduced this.

---


---

## 2. Expected value (what R5 can realistically deliver)

**The gap.** Q4_K 1024x4096 scores 0.9347 (6.5 points). In the exploratory xb placement:
- about 2–3 points come from prologue and signature (guards, launch bounds);
- about 4.5 points lie in the loop body and epilogue (s5, same session).

In the harness, the guard fold measured only +1.3 % on the small class and cost 0.6 % on Q4_K 4096x12288; launch
bounds were about 0.

**H1 (the decode clamps), by the reviewer's bound.**
- About 11 issue slots per warp × about 5 active warps × about 21 rows per SM (48 SMs) is about 1.2 K
  warp-instructions per SM. That is about 300 issue cycles on 4 schedulers, or **at most about 1 % of a ~13.8 µs
  launch**, even fully exposed (`r5_diagnosis.json` `fit_data`: 13.84 µs).
- Partly hidden behind two memory latencies, H1 can explain **at most about a quarter of the 4.5-point residual**.
- A 12-round session needs about 0.7 points to clear 2 SE (assuming a per-round spread like s1_a1's), so it would
  probably call H1 INDETERMINATE.
- **This is why R5.3 is deferred.** The Wide variant goes to the engine as a cubin it can time in mv's host loop
  first (the spike's xb placement, a few minutes of gx10 time). The emitter option is built only if that shows a
  signal (§9, R5.3 build condition).

**The other hypotheses.**
- H2: expected to be dropped on static grounds (§1.6 item 4).
- H5: concerns only Q6 (exploratory +0.3 % to +2.3 % on the small class).

**Unexplained territory, which R5 does not close.**
- The other ~3.5 points of the a4→mvt loop/epilogue residual: the engine's "2.5 to 3.5 points of Q4_K's loop
  body".
- The ~1–2 points of prologue that the harness does not reproduce.
- The common 1.5–2.5 % on the large classes.
- Candidate mechanisms that static reading cannot decide:
  - issue order around the reconvergence point;
  - the w base reload (H4);
  - what mv keeps in its 4 extra registers;
  - nvcc-built against NVRTC-built reference code;
  - the epilogue.

Deciding them needs a timed single-construct bisection between a4 and mvt on gx10. R5.2 builds those variants
statically (§5.4) and hands them over. Running them is the engine's decision under its rules.

**What R5 delivers:**
- item (a), which removes a measurement asymmetry worth about 2.4 / 3.6 points in CU3-style controls;
- a reproducible static record of both ports against mv, kept in the repository and not in a scratchpad;
- a set of cubins ready to time, among them the Wide variant at every pick;
- a Q6 source candidate.

It is unlikely to move the Q4 small-class score measurably by itself.

**Order.** R5.2 comes before any port change. R5.4 uses R5.2's tool and starts after S0 has passed. R5.1 is
independent.

---

## 3. Scope

**In scope:**
- item (a) (§4);
- item (c), as static investigation and variant building (§5), including the Wide text transform;
- H5 as a candidate `.axc` with the `--q6-source` harness switch;
- the hand-off.

**Out of scope:**
- any change to a compiler crate (`axc-lexer`, `axc-parser`, `axc-hir`, `axc-codegen`, `axc-codegen-cuda`,
  `axc-driver`'s compile path), guarded by AT-3133;
- R5.3, the Wide emitter option (deferred, Appendix A);
- adopting any change (the engine's item (b));
- timed experiments of any kind;
- dependence-chain analysis;
- H4 changes;
- H6;
- SPIR-V, the language, MCP.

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
  are 2 + warm-up + timed of them (§14 Q5). `elapsed_ns` is unchanged; it runs after all passes. `bench` and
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

### 4.6 Test plumbing for AT-3121 (W4, O5, B2)

- `#[cfg(test)] pub(crate) fn CudaContext::fake_with(ordinal: u32, tweak: impl FnOnce(&mut ffi::Driver)) ->
  CudaContext` builds the fake context and lets the test replace driver entries.
- Programmable stubs: `extern "C"` functions whose behaviour and call counts live in statics (`AtomicU32`
  sequences), reset at the start of each test.
- **One lock (B2).** The existing `TEST_CAP_LOCK` (`context.rs:367`) is renamed `FAKE_DRIVER_LOCK`. Every
  unit test that touches the fake driver table, `ffi::fake::CALLS` or the programmable-stub statics takes it:
  - the AT-3062 tests (`context.rs:389-430`, which assert `CALLS == 0`);
  - the poison-map tests (`context.rs:~455`, ordinals 900 and 901);
  - both AT-3121 functions.

  The Coder greps for `CudaContext::fake`, `fake::table` and `CALLS` and adds the lock wherever one is missing.
- **Ordinals (B2).** The poison map is global per ordinal and never cleared (`context.rs:72-76`), so:
  - `at_3121a_spin_wait_host_logic`: every non-sticky case, on ordinal **3120**, which it never poisons.
  - `at_3121b_spin_wait_sticky_error`: only the query → 700 case, on ordinal **3121**.

  No other test uses either ordinal (existing tests use 0, 1, 900 and 901). Each function first asserts that its
  ordinal is not poisoned, so a collision fails loudly instead of passing for the wrong reason.

---
## 5. Item (c): the static investigation and the variants (R5.2)

### 5.1 Steps

**S0.1 (the first action of the milestone, before any other R5.2 work).** Copy into
`.pipeline/benchmarks/cuda/r5/spike/`, with a `MANIFEST.sha256` listing every file. A scratchpad cleanup could
delete these:
- the whole spike `experiments/r5/` directory
  (`/tmp/claude-1000/s/439074639991/scratchpad/r5wt/experiments/r5/`): `q4var/` with every `.cu`, `.cubin`,
  `.raw` and `.s`, `sass/`, the `.axc` variants, `xb.cu`, `variants.inc`, `mv_orig.cu` and `gen/`;
- the spike's `r5/tools/sass_regions.py` and `r5/sass/` (reference only, not used by the tool);
- `…/scratchpad/cu/r5_experiments.json` and `…/scratchpad/cu/r5_diagnosis.json`;
- the E5 disassembly of the timed nvcc-built `mv_sm121` (`…/scratchpad/r5x/e5/*.raw`, `*.s`, `sass/`), with its
  provenance as far as the spike records it ("E5_binary_facts");
- `git log --format='%H %s' 85f58ed..spike/r5` of the spike branch, as `spike/BRANCH.txt`;
- the engine's `experiments/e0_cuda/mv.cu`, as `r5/mv.cu` (a read-only copy, SHA-256
  `16427d779e2b43b59f7da85a67d0ab9052512585ab079deceac431c999e82d47`): a measuring stick, never compiled into
  anything shipped.

If a listed file is missing, the manifest says so and S0.5 reports it. This is not a stop condition.

**S0.2–S0.5: reproduction.**
- **S0.2** Regenerate the five committed kernels from the examples at their holes. The `.cu` must be
  byte-identical (AT-3125a).
- **S0.3** Rebuild their cubins with NVRTC 13.0.88. Byte identity is preferred; otherwise the normalised SASS
  must be identical. The normalisation is that of the engine's `tools/sass_hash.py`: offsets and encodings
  dropped, control-flow targets replaced. The report records which level held. Stop only if the SASS differs
  (AT-3125b). The Architect's check found byte identity at all five (§1.6).
- **S0.4** Disassemble all five locally and compare with the committed `.sass` instruction lines. Record the
  cuobjdump version.
- **S0.5** Rebuild every copied spike `.cu` and compare it with the copied cubin. Record equality or the
  difference. Not a stop condition.

**S1** The static facts (§5.2), all with the same tool, for:
- the current ports at the five picks;
- every bisection variant (§5.4);
- a0/a4/mvt;
- mv's `q4_v32<160|256>` and `q6_v14<256|384>` from the NVRTC mv slice;
- the E5 nvcc disassembly, as a third reference, labelled "unverified" if S0.1 could not establish its
  provenance.

**S2** The facts of the R5.4 candidate (H5 alone, and H5 + Wide), and of H2 (the guard moved, at both Q4 picks,
report only, §6).

**S3** Write the report `.pipeline/benchmarks/cuda/R5-STATIC.md` and `R5-STATIC.json`. It gives facts, not
verdicts on speed. All built `.cu`, `.cubin`, `.sass` and `.res` files go into
`.pipeline/benchmarks/cuda/r5/variants/` with SHA-256 values (AT-3130).

**The mv slice.**
- Prepend `#include <cuda_fp16.h>`.
- Take the copied `mv.cu` from the line `typedef unsigned int u32;` through the closing brace of `q6_v14`. That
  span must contain `u32`, `u64`, `FI`, `ABL` (its `#ifndef ABL` block, default 0), `h2f`, `XF`,
  `reduce_write`, `q4_lane`, `q4_v32`, `shr128` and `q6_v14`.
- Append explicit instantiations of `q4_v32<256,1,XF>`, `q4_v32<160,1,XF>`, `q6_v14<256,1,XF>` and
  `q6_v14<384,1,XF>`.
- The tool refuses, naming what is missing, if an anchor or definition is absent or the SHA-256 differs.

### 5.2 The tool: `crates/axc-runtime-cuda/examples/r5_static.rs`

A new `[[example]]` with `test = true`. Its host-only unit tests never dlopen NVRTC and never create a CUDA
context. Its `#[ignore]` tests are gated as in §8.

**`build`** (needs `--nvrtc PATH`) takes one of these inputs:
- a port emitted at given holes, through the harness's textual emit path;
- a `.cu` file;
- the mv slice.

Options: `--wide`, which applies the §5.3 transform to the input `.cu` before compiling. It compiles with
`Nvrtc::open` and `nvrtc_options(CompiledImage::Cubin { arch: (12, 1) }, &default)`. It writes:
- the `.cu` and the `.cubin`;
- the `cuobjdump -sass` and `cuobjdump -res-usage` output;
- the SHA-256 of the `.cu` and of the cubin, via `sha256sum`, recorded with its version.

**`facts`** (host-only; reads a listing) computes, per function:
- **`total`:** the non-`NOP` instruction count.
- **`loop`:** the span `[target, branch]` of the predicated (`@P`/`@!P`/`@UP`) backward `BRA` with the largest
  span. Unpredicated backward branches are excluded.
  - **Limitation (W-r2-5):** this rule assumes the compiler emits the loop's back edge as a predicated branch,
    as it does for every listing in this milestone. It is a limitation of the tool, not a property of kernels.
  - A function with no predicated backward branch (for example a rotated loop with an unconditional back
    edge) makes `facts` stop with "no predicated back edge: the loop rule does not apply to this listing". It
    does not guess.
- **Counts per region** (prologue = before the loop; loop; rest): by opcode root, and by full mnemonic for every
  memory operation (`LDG*`, `LDS*`, `LDL*`, `STL*`, `LDC*`, `STG*`, `STS*`). Predicated forms are included.
- **The LDG width histogram** (`.128` / `.64` / 32-bit) and **the LDL/STL count**.
- **Registers**, from the `-res-usage` `REG:` field.
- **`s2r_before_first_exit`**: a boolean.
- **The normalised opcode sequence of each region:**
  - registers become `R`, uniform registers `UR`, predicates `P`, immediates and addresses `#`;
  - predicate guards are kept as `@P` / `@!P`;
  - it supports sequence equality and an LCS diff of changed spans.
- **Issue positions:** the loop indices of the first and last `LDG`.
- **The decode region** (report only): the innermost `BSSY.RECONVERGENT`…`BSYNC.RECONVERGENT` pair inside the
  loop that contains an `SHF*` with a register shift amount, and its instruction count.

Any line that looks like an instruction but does not parse is an error naming the line. Unknown opcodes are
counted under their root; no check depends on a list of known opcodes.

### 5.3 The Wide text transform (H1 as a variant, not an emitter option)

`fn wide_transform(cu: &str) -> Result<String, WideError>` lives in `r5_static.rs`.

**The pattern.** The three prelude helper definitions `axc_shl`, `axc_shr` and `axc_lshr`, exactly as
`prelude.rs` emits them at `85f58ed`. Their text is pinned in the tool as constants, with a unit test that they
equal the emitter's current prelude output (AT-3127).

**What it does.** Each of the three must occur exactly once. Otherwise it returns
`WideError::Helper { name, found }`. It replaces each with the same template plus a first branch:

```cpp
// R5 Wide (text transform; not an emitter option). For a 32-bit T: a 64-bit shift by min(n, 32), truncated.
// Same results as the guarded form for every amount (CU design section 5.1).
// shl, lshr: if (sizeof(T) == 4)  { unsigned s = ((unsigned)n < 32u) ? (unsigned)n : 32u;
//                                   return (T)(unsigned)((unsigned long long)(unsigned)x OP s); }
// shr:       if (sizeof(T) == 4 && axc_is_signed<T>::value) { unsigned s = ...;
//                                   return (T)(int)((long long)(int)x >> s); }
// The shr form assumes that >> on a negative signed operand is arithmetic: implementation-defined in C++17,
// arithmetic under NVVM; the same assumption axc_shr already makes (CU design section 5.1).
```

**What it does not touch:**
- 8-, 16- and 64-bit instantiations, and unsigned 32-bit `axc_shr` (unreachable, because HIR rejects `shr` on
  unsigned values: `typecheck.rs:5184-5191`), keep the existing guarded body;
- literal-amount shifts, which the emitter writes as plain shifts and never routes through the helpers;
- every byte outside the three definitions.

**Coverage.** The covered operations are exactly u32 `shl`, u32 `lshr`, i32 `shl` and i32 `shr` (B1).
- **Semantics:** equal to §5.1 for every amount (host check, §1.6 item 3; GPU check, AT-3128).
- **Why a text transform:**
  - it gives the engine the exact Wide cubins to time at no compiler cost;
  - it is the form whose static facts §1.6 measured;
  - if the timing justifies it, Appendix A's emitter option is specified and its numbers will be re-measured on
    the emitter's output.

### 5.4 The bisection variants

All of these are Q4 at lr256 unless noted. Each is a `.cu` plus its cubin and facts in
`r5/variants/<name>.{cu,cubin,sass,res}`.

| name | base | the single change | how made |
|---|---|---|---|
| `port_wide_<pick>` (5) | the current port at each of the five picks | the Wide transform | mechanical (`build --wide`) |
| `a4_wide` | the spike's `a4_all.cu` | the Wide transform | mechanical |
| `mvt_guarded` | the spike's `mvt_q4_256.cu` | in `q4_lane`'s scale decode, every shift with a non-constant amount `x >> e` (on u32 or u64) becomes `((e) < W ? x >> (e) : 0)`, where W is the width of x | hand edit, committed with `mvt_guarded.diff` |
| `a4_rowptr` | `a4_all.cu` | the weight-row base `w + row * stride` is computed once into a 64-bit `const unsigned* __restrict__` local before the block loop, and the loop indexes from it | hand edit, committed with `a4_rowptr.diff` |
| `h5`, `h5_wide` (3 picks each) | §6 H5 | — / the Wide transform | emitted / mechanical |
| `h2_<pick>` (2) | the current port | guard 1 moved below the `tid`, `wl`, `team` and `wi` reads (`.cu` edit, as §1.6) | hand edit with `.diff`, report only |

Rules for the hand edits:
- each `.diff` changes only the named construct;
- the report shows its changed-line count;
- a hand edit that would need more than the named construct is recorded as "not single-construct" and not
  built.

AT-3129 checks that every variant gives correct results on the GPU.

---

## 6. Hypotheses

The static facts are **never evidence of speed**. A variant whose facts show devectorised loads or LDL/STL is
still built and handed over, with those facts stated. Only H5, which is offered as a source candidate, has
gating conditions.

### H1 — the emitter's shift-amount clamp in the Q4 scale decode

**Evidence:** §1.4 item 1. **Bound:** §2. **Delivered as:** the `port_wide_*` and `a4_wide` variants (§5.4).
The facts already measured (§1.6) are:
- **Q4:** 11 fewer instructions at both picks, with registers, LDG.128 count and FMA work unchanged.
- **Q6:** +5 to +14 instructions. At the Q6 small-class pick (lr256/bd256), registers fall from 48 to 40
  (W-r2-2).

No offer decision is made here; the engine decides which, if any, to time.

**The emitter option (R5.3) is deferred** to Appendix A. Its build condition is in §9.

### H2 — guard 1 before the thread-id read (report only; expected dropped)

The `h2_<pick>` variants are built and their facts recorded at both Q4 picks:
- `s2r_before_first_exit`;
- registers;
- the loop's normalised sequence against the current port;
- the prologue LCS diff.

The preliminary check (§1.6 item 4) found registers 40 → 44 and a changed loop at lr256. If S2 confirms it, the
report records H2 as dropped. If S2 contradicts it (equal registers and an equal loop at both picks), the report
says so, and an `.axc` candidate is left to a follow-up milestone. No R5 AT depends on H2.

### H3 — `__launch_bounds__` (report only)

The S1 facts record whether the epilogue reloads `SR_CgaCtaId` after the barrier. No change is made.

### H4 — the w base reloaded from the constant bank (report only, plus `a4_rowptr`)

The S1 facts record the in-loop `LDC` count and position for the current port, a4, mvt and the nvcc reference.
mvt also reloads its x base in the loop (`mvt.s` 0x730). `a4_rowptr` is the single-construct variant for a
timed bisection. No port change is made (§14 Q6).

### H5 — Q6 realignment select ladder (R5.4)

**The candidate:** `examples/r5/q6k_matvec_v14_fs.axc`, re-derived from the spike's `q6k_matvec_v14_r5.axc` with
the current port's guards (not the folded `_r5gm`). It realigns without the dynamically indexed `win[8]`, and
sign-extends with `shr(shl(x, 24), 24)` on i32. Both are legal operations, and the reviewer confirmed they are
equal for every input.

**Gating conditions for offering it**, at every Q6 pick (lr256/bd256, lr256/bd512, lr384):
- correct on the GPU (AT-3131);
- the LDG width histogram is equal to the current port's;
- LDL/STL is 0.

Registers and instruction counts are reported, not gated (W-r2-2). The `h5_wide` facts are reported.

**Risk:** it changes every Q6 class's loop.

### H6 — beyond mv (not in this milestone)

---

## 7. Correctness oracle

- **Variants derived from the port** (`port_wide_*`, `a4_wide`, `h2_*`, `h5`, `h5_wide`): y bit-identical on
  CUDA to the current port at the same pick, in the same test and on the same device. a4 itself is the spike's
  edit of a0; it removes the guards, so it is checked only on shapes where those guards are inactive.
- **mvt-derived variants** (`mvt_guarded`, and `mvt` itself as a control): mvt's summation order differs, so
  they are checked against the f64 oracle within the CU design §9 bound (normwise ≤ 1e-5; per row
  ≤ 1e-5 · Σ|w x|).
- **H5 on Vulkan:** within §9 against the current Q6 port.
- **The shift probe:** bit-exact against a CPU model of §5.1.

---

## 8. Acceptance tests

**Gates.**
- **GPU tests:** CLAUDE.md's gates. CUDA tests need `AXC_ENABLE_CUDA_TESTS=1`. The H5 Vulkan leg also needs
  `AXC_ENABLE_GPU_TESTS=1` and the NVIDIA ICD.
- **Static tests** (`#[ignore]`): `AXC_ENABLE_R5_STATIC_TESTS`.
  - Unset: they print a skip line.
  - `1`: they run.
  - Any other value: they fail ("set to 1 or unset").
  - With `1`, `AXC_R5_NVRTC_LIB` must name a library whose `nvrtcVersion` is 13.0, or the test fails.
  - Each static test prints `AT-31xx ran: …`.
- Memory per test ≤ 1 GiB. No test compares durations. `pass_ns > 0` in AT-3120 follows AT-3072's precedent
  (§0).

**Renumbering against r2:**

| r2 | r3 |
|---|---|
| 3120–3126 | unchanged; 3121 split into 3121a/b |
| 3127 (Wide text), 3128 (probe), 3129 (ports), 3130 (SPIR-V identity), 3131 (invariants), 3135 (CLI) | deferred, Appendix A: 3134, 3136, 3137, 3138, 3139, 3135 |
| — | **new** 3127 (transform), 3128 (probe through the transform), 3129 (variants on the GPU), 3130 (report completeness) |
| 3134 (H5) | 3131 |
| 3136 (harness switches) | 3132 (`--q6-source` only) |
| 3132/3133 (H2) | retired; H2 is report only |
| — | **new** 3133 (no compiler change) |

### R5.1

**AT-3120** (`crates/axc-runtime-cuda/tests/gpu_stream.rs`, CUDA)
`at_3120_bench_sync_each_pass_spin_counts_spin_waits`. It uses AT-3072's plans (one 3+9, three 0+5, one 2+1).
- **Spin mode:** `completed_wait_count` and `completed_spin_wait_count` each increase by exactly 2 + warm-up +
  timed; `event_query_count` increases by at least that.
- **`bench` and `bench_sync_each_pass`** on the same stream: spin count +0; waits +2 and +2 + warm-up + timed
  respectively.
- `pass_ns.len() == timed`; each entry > 0; min ≤ median ≤ max.
- Pending is 0 after each call. Zero timed passes are refused.

**AT-3121a** (`src/stream.rs` unit test, `FAKE_DRIVER_LOCK`, ordinal 3120, which it never poisons)
`at_3121a_spin_wait_host_logic`. It first asserts that ordinal 3120 is not poisoned.
- **Query returns 600 k times then 0** (k = 0, 1, 1000): exactly k + 1 queries; one completed wait and one
  completed spin wait; pending cleared; `event_synchronize` never called.
- **A Spin wait then a Sleep wait:** independent counters.
- **Query returns 1:** a `Driver` error, no poisoning; `stream_synchronize` called. A succeeding sync clears
  pending; a failing one leaks it.
- **`cuEventRecord` returns 1:** `Driver { call: "cuEventRecord", .. }`, zero queries, the shared tail taken.
- **At the end:** ordinal 3120 is still not poisoned.

**AT-3121b** (`src/stream.rs` unit test, `FAKE_DRIVER_LOCK`, ordinal 3121) `at_3121b_spin_wait_sticky_error`.
It first asserts that ordinal 3121 is not poisoned.
- Query returns 700: `Driver { call: "cuEventQuery", code: 700 }`.
- Ordinal 3121 is poisoned, and a later `enter()` returns `ContextPoisoned`.
- `stream_synchronize` is called once; only `event_queries` changed.

**B2 plumbing in the same change:** `TEST_CAP_LOCK` is renamed `FAKE_DRIVER_LOCK`, and the AT-3062 and
poison-map tests take it (§4.6). The full `cargo test -p axc-runtime-cuda --lib` passes with the default
parallel test threads, run three times by QA.

**AT-3122** (`gpu_stream.rs`, CUDA, in a child process like AT-3074)
`at_3122_spin_wait_reports_a_fault_in_a_child_process`. After `oob_write`, `submit_and_wait_with(Spin)` returns
`Driver`. Later calls return `ContextPoisoned`, the completion counters are unchanged, and the sentinel line is
printed.

**AT-3123** (`matvec_pass.rs` unit tests)
- The `SyncMode` parse: `once` is the default; `each-pass` and `each-pass-spin` are accepted; unknown values are
  refused.
- The JSON strings of the three modes.
- `host_waits` built from fixed counter deltas.
- A fixed-input JSON test: the default output keeps every key the pinned harness wrote, with the same values.

### R5.2

**AT-3124** (`r5_static.rs` unit tests, host-only, in `cargo test --workspace`) `facts_on_synthetic_listings`.
Hand-built fixtures with hand-derived answers:
- no backward branch → error;
- **a rotated loop with only an unconditional backward `BRA` → the documented "no predicated back edge" error**
  (W-r2-5);
- two predicated backward branches → the larger span is the loop;
- an unpredicated backward branch next to a predicated one is ignored;
- predicated and unpredicated `LDG.E.128` / `.64` / 32-bit loads → the histogram;
- `LDL` / `STL` counted;
- S2R before EXIT, and EXIT before S2R;
- `-res-usage` parsing;
- two `Function :` sections selected by name;
- normalisation: equal under register renaming and immediates; unequal under an opcode change or a guard
  polarity change;
- an LCS diff with one inserted span;
- the decode-region rule on a nested BSSY fixture;
- an unparsable instruction line → an error naming the line.

Also a labelled change detector: the facts of the committed `q4k_matvec_v32_lr256_bd256.sass` and
`q6k_matvec_v14_lr256_bd256.sass`, pinned with the files' SHA-256 to the values S1 records.

**AT-3125a** (host-only unit test, emitter only) `regenerated_cu_is_identical`: the five committed `.cu` files
equal the regenerated ones byte for byte.

**AT-3125b** (static) `rebuilt_cubins_match`: for each kernel, the cubin is byte-identical or else the
normalised SASS is identical. The test prints which level held and fails otherwise.

**AT-3126** (static) `mv_slice_is_checked`:
- a copy with one byte changed is refused;
- a copy with an anchor removed is refused, naming it;
- the real copy builds, and the four instantiation symbols are in the cubin.

**AT-3127** (host-only unit tests) `wide_transform`:
- the pinned helper constants equal the current emitter's prelude text;
- on each of the five committed `.cu` files the transform succeeds, and the output differs from the input;
- every line outside the three helper definitions is unchanged;
- each new branch is present, and `axc_shr`'s branch condition includes `axc_is_signed<T>::value`;
- the W-r2-6 comment text is present;
- applying the transform to its own output fails (the helpers are no longer found);
- an input with a helper missing, or with one duplicated, fails with `WideError::Helper` naming it.

**AT-3128** (CUDA; in `r5_static.rs`, `#[ignore]`)
`at_3128_shift_probe_bit_exact_guarded_and_wide`.
- **Fixture:** `crates/axc-runtime-cuda/tests/fixtures/r5_shift_probe.axc`, using only u32 `shl`, u32 `lshr`,
  i32 `shl` and i32 `shr` with runtime amounts.
- **Inputs:** x ∈ {0, 1, 0x80000000, 0xFFFFFFFF, 0x12345678} ∪ 59 seeded values. n ∈ 0..=40 ∪ {63, 64, 255,
  2^31, 2^32 − 1}, and also −1 and −32 for the i32 operations.
- **Run:** the emitted artifact, and the same artifact with `wide_transform` applied to its source (same meta).
  Both must be bit-exact against the CPU model.
- **Non-vacuity:** the emitted `.cu` calls `axc_shl`, `axc_lshr` and `axc_shr`, and the two sources differ.
- **Negative (B1):** a copy of the fixture with one u32 `shr` fails to compile with `ShiftRequiresSignedLhs`.

**AT-3129** (CUDA; in `r5_static.rs`, `#[ignore]`) `at_3129_variants_correct`. It runs every §5.4 variant except
`h5*`, loaded with the port's meta for its pick (with the entry name replaced by the variant's own, for example
`mvt_q4_v32_256`, whose parameters `(m, k, w, x, y)` match the port's), on AT-3089/AT-3090's synthetic shapes (including 1024x4096) and
picks. The oracle is §7: bit-identical for port-derived variants, §9 for mvt-derived ones. a4-derived variants
are checked on shapes with M > 0 and K % 256 == 0. Variants are loaded from the committed `r5/variants/*.cu`.

**AT-3130** (static) `report_complete`:
- every variant in §5.4 (unless recorded "not single-construct") has `.cu`, `.cubin`, `.sass` and `.res` files
  in `r5/variants/`;
- every file's SHA-256 matches `R5-STATIC.json`;
- `spike/MANIFEST.sha256` matches the copied files;
- rebuilding any variant from its committed `.cu` yields the committed cubin, or else identical normalised SASS.

### R5.4

**AT-3131** H5:
- **CUDA + GPU:** AT-3090's shapes and picks bit-identical to the current Q6 port on CUDA, and within §9 on
  Vulkan; AT-3090b's M = 0, invalid-K and host-refusal cases.
- **Static:** at the three Q6 picks, the LDG width histogram equals the current port's and LDL/STL is 0. The
  `h5_wide` facts are recorded.

**AT-3132** (`matvec_pass.rs` unit tests, host-only) `--q6-source FILE`:
- parsing, and a missing file refused;
- a source whose entry point or parameter order differs from the port's refused;
- the JSON records `q6_source` and, for every emitted kernel, `cu_xxh3` (the xxh3-128 of its `.cu` text,
  `xxhash-rust` already a dependency);
- the default (no switch) JSON is unchanged apart from the added `cu_xxh3` keys (AT-3123's key check accepts a
  superset).

### Global

**AT-3133** (host-only, QA command) `no_compiler_change`.

`git diff --exit-code 85f58ed -- crates/axc-lexer crates/axc-parser crates/axc-hir crates/axc-codegen
crates/axc-codegen-cuda crates/axc-driver/src crates/axc-optimize crates/axc-runtime ':(glob)examples/*.axc'`

must print nothing and exit 0. The goldens are under `crates/axc-codegen-cuda`. The `:(glob)` pathspec magic
makes `*` stop at `/`, so new files under `examples/r5/` are allowed while every top-level example is guarded. A
plain `examples/*.axc` would match `examples/r5/` too, because git's default pathspec `*` crosses `/`.

### QA commands (also added to CLAUDE.md; QA quotes every `ran` line)

```
cargo test --workspace
for i in 1 2 3; do cargo test -p axc-runtime-cuda --lib; done                      # B2: parallel unit tests
AXC_ENABLE_CUDA_TESTS=1 cargo test -p axc-runtime-cuda -- --ignored --test-threads=1   # AT-3120/3122/3128/3129
AXC_ENABLE_CUDA_TESTS=1 AXC_ENABLE_GPU_TESTS=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json \
    cargo test -p axc-driver --features cuda -- --ignored --test-threads=1 --skip at_3002   # AT-3131 GPU legs
AXC_ENABLE_R5_STATIC_TESTS=1 AXC_R5_NVRTC_LIB=/usr/local/lib/ollama/mlx_cuda_v13/libnvrtc.so.13.0.88 \
    LD_LIBRARY_PATH=/usr/local/lib/ollama/mlx_cuda_v13 \
    cargo test -p axc-runtime-cuda --example r5_static -- --ignored --nocapture --test-threads=1
git diff --exit-code 85f58ed -- <AT-3133 paths>                                     # AT-3133
cargo clippy --workspace --all-targets
```

QA also runs the existing AT-3069 compute-sanitizer command from CLAUDE.md. AT-3131's GPU test lives in
`crates/axc-driver/tests/cuda_differential.rs`, next to AT-3090, because it needs both backends.

---

## 9. Staged plan and exits

| Stage | Work | Exit |
|---|---|---|
| R5.0 | This design (r3) | both reviewers APPROVE |
| R5.1 | §4; AT-3120, 3121a, 3121b, 3122, 3123; the B2 lock rename | QA + both code reviewers APPROVE; local commit. Independent of R5.2 |
| R5.2 | **S0.1 first, as its own commit**; then S0.2–S3, the tool, the transform, the variants; AT-3124, 3125a, 3125b, 3126, 3127, 3128, 3129, 3130 | **A:** S0.2/S0.3 pass → the report and variants are committed, and R5.4 may start. **B:** S0.2 or S0.3 fails → stop and report. The static basis differs from what was timed, so no variant or candidate is handed over |
| R5.4 | H5 candidate, `--q6-source`; AT-3131, 3132 | H5's gating conditions and AT-3131 hold → offered. Otherwise the file is not added, and the report records why |
| R5.5 | Hand-off (§10); AT-3133 over the whole milestone | delivered; R5 pauses until the engine reports |
| R5.3 | **Deferred** (Appendix A) | not started in this milestone |

**R5.3 build condition.** R5.3 is designed again only if the engine reports **both** of the following:
1. An exploratory timing of `port_wide_lr256` against the current port in mv's host loop (`mv --cubin`) shows a
   ratio whose lower bound (the engine's own exploratory statistic) is above 1.0 on Q4_K 1024x4096.
2. No Q4 class is below 1.0 by more than its noise in the same run.

Even then, the 12-round session is run on the emitter's output, not on the transform.

**The Coder must not:**
- time anything on the workstation GPU (no `matvec_pass` timing runs, no `axc bench`, no profiler), or write a
  speed claim;
- ssh, push, or touch the engine repository or its pin;
- change any file under the AT-3133 paths. This includes any codegen default, the prelude, goldens and the two
  ports' `.axc` files;
- implement anything from Appendix A;
- touch `.pipeline/history/*.jsonl`;
- add a language feature, `asm` or intrinsics;
- reuse spike code without reviewing it against this design. Spike files are copied as evidence only.

---

## 10. Hand-off to the engine (R5.5): `.pipeline/benchmarks/cuda/R5-HANDOFF.md`

**The build.**
- The exact commit and the build line (`cargo build --release -p axc-runtime-cuda --example matvec_pass`).
- The statement, checked by AT-3123 and AT-3132, that the default (`--sync once`) output keeps the pinned
  harness's keys and values, plus `cu_xxh3`.

**The spin-wait mode, for rule 2's each-pass cross-check.**
- `--sync each-pass-spin` pairs with `mv --sync each`; `--sync each-pass` pairs with `mv --sync each-block`.
- The primitives are similar, not identical.
- A request to confirm that the CPU-busy gate excludes the timed process itself in spin mode.

**The variants ready to time.**
- Every §5.4 variant, with its cubin path in the repository (NVRTC 13.0.88, sm_121) and its `.cu` and cubin
  SHA-256.
- The `mv --cubin FILE --entry NAME --cubin-geom LR:TPB` line for each (NAME is `axk_q4k_matvec_v32` or
  `axk_q6k_matvec_v14` for port-derived variants, and `mvt_q4_v32_256` for the mvt-derived ones).
- Its facts, and the single construct it changes.
- `port_wide_lr256` first, as the input to the R5.3 build condition. Then the a4↔mvt bisection set (`a4_wide`,
  `mvt_guarded`, `a4_rowptr`), the only route §2 names to the unexplained ~3.5 points.

**H5.** Through `--q6-source examples/r5/q6k_matvec_v14_fs.axc` (pinned harness, rule 2), or through its cubin
in `mv --cubin`.

**Expectations, stated plainly.**
- The §2 bound for H1.
- The decode cost does not exist on the Vulkan path.
- No adoption rule: a pointer to ruling 2.

---

## 11. Edge cases

- `cuEventQuery` on a never-recorded event returns success; the spin wait always records first.
- A spin wait on an empty stream completes on the first query.
- 600 never reaches `ctx.check`.
- A `.cu` with no non-literal 32-bit shift: the transform still replaces the helper definitions. The output
  differs only inside them and compiles to the same SASS. Not an error.
- A transformed source compiled twice gives the same cubin (determinism, AT-3130).
- An `r5_static` anchor, definition or helper is missing: the tool refuses and names it.
- A listing without a predicated back edge: the documented error (§5.2).

---

## 12. Documentation updates

- **DESIGN.md**, CUDA section: R5, covering the spin-wait mode, the static tool, the variants and the deferral of
  the Wide option. No timing claims.
- **CHANGELOG.md:** `[Unreleased] — R5 (AT-3120..AT-3133)`.
- **CLAUDE.md:**
  - "Current feature set": two lines (`--sync each-pass-spin`; `r5_static`);
  - the environment variables `AXC_ENABLE_R5_STATIC_TESTS` and `AXC_R5_NVRTC_LIB`;
  - the §8 QA lines.
- CU-cuda-backend.md is **not** changed: the shift semantics and the emitter are unchanged.

---

## 13. Risks

1. R5 will probably not move the Q4 small-class score by itself (§2). This is planned; the variants exist so
   that the engine can find out cheaply.
2. NVVM's behaviour differs across NVRTC versions. The facts are pinned to 13.0.88, and the hand-off says so.
3. A candidate could help the small class and cost a large one. The engine's session judges every class.
4. Machine state moves small-class ratios by about 4 points (§1.3). This is the engine's to control.
5. E5's provenance may not be establishable offline. It is labelled, and it is never a gate.
6. Spinning occupies a host core. The mode is opt-in.
7. The B2 lock rename touches existing tests. QA runs the unit tests three times in parallel.

---

## 14. Open questions: decisions

- **Q1 (the Wide option, opt-in or default):** superseded by the deferral. Appendix A keeps "opt-in, never the
  default".
- **Q2 (adoption rule):** engine only.
- **Q3 (an nvcc reference):** yes, from E5 as a labelled third reference; never a gate.
- **Q4 (spin timeout):** none.
- **Q5 (bookend waits):** they spin too.
- **Q6 (H4):** no port change; the `a4_rowptr` variant only.
- **Q7 (static-test gate):** `AXC_ENABLE_R5_STATIC_TESTS` plus `AXC_R5_NVRTC_LIB`, checked to be NVRTC 13.0.
- **Scope:** adopted from the re-review (change log, S).

---

## 15. Architect output (template format)

```json
{
  "verdict": "PROPOSED",
  "revision": "r3",
  "agent": "architect",
  "milestone_id": "R5-small-matvec",
  "summary": "Engine request R5, reduced scope. R5.1: a spin-wait bench mode (HostWait::Spin polls cuEventQuery and shares the sleeping wait's error tail), with host-wait counting tests and a single fake-driver lock (B2). R5.2: S0.1 first, copying the spike evidence out of the scratchpad; then reproduction (S0), a trimmed SASS fact tool tested on synthetic listings, and ready-to-time bisection variants: the Wide shift lowering as a text transform of the prelude at all five picks (only the four legal shift operations, B1), a4_wide, mvt_guarded and a4_rowptr. R5.4: the H5 Q6 source candidate with --q6-source. R5.5: the hand-off. R5.3, the Wide emitter option, is deferred (Appendix A, AT-3134..3139 reserved), to be built only if the engine's mv --cubin timing of port_wide_lr256 shows a signal. No compiler crate changes (AT-3133). No timing in this repo.",
  "stages": ["R5.1", "R5.2", "R5.4", "R5.5", "R5.3 deferred"],
  "acceptance_tests": {
    "R5.1": ["AT-3120", "AT-3121a", "AT-3121b", "AT-3122", "AT-3123"],
    "R5.2": ["AT-3124", "AT-3125a", "AT-3125b", "AT-3126", "AT-3127", "AT-3128", "AT-3129", "AT-3130"],
    "R5.4": ["AT-3131", "AT-3132"],
    "global": ["AT-3133"],
    "reserved_deferred_R5.3": ["AT-3134", "AT-3135", "AT-3136", "AT-3137", "AT-3138", "AT-3139"]
  },
  "files_to_create": [
    {"path": ".pipeline/benchmarks/cuda/r5/spike/ (copied spike evidence, MANIFEST.sha256, BRANCH.txt), r5/mv.cu", "purpose": "S0.1"},
    {"path": "crates/axc-runtime-cuda/examples/r5_static.rs", "purpose": "build, facts, wide_transform, AT-3124..3130"},
    {"path": "crates/axc-runtime-cuda/tests/fixtures/r5_shift_probe.axc", "purpose": "AT-3128"},
    {"path": ".pipeline/benchmarks/cuda/r5/variants/*.{cu,cubin,sass,res,diff}", "purpose": "the bisection variants"},
    {"path": ".pipeline/benchmarks/cuda/R5-STATIC.md, R5-STATIC.json, R5-HANDOFF.md", "purpose": "report and hand-off"},
    {"path": "examples/r5/q6k_matvec_v14_fs.axc", "purpose": "H5"}
  ],
  "files_to_modify": [
    {"path": "crates/axc-runtime-cuda/src/{ffi.rs,stream.rs,bench.rs,context.rs,lib.rs}", "changes": "cuEventQuery, HostWait, submit_and_wait_with, shared wait tail, counters, bench_sync_each_pass_spin, PassSync; test-only fake_with, programmable stubs, TEST_CAP_LOCK renamed FAKE_DRIVER_LOCK and taken by every fake-driver test"},
    {"path": "crates/axc-runtime-cuda/examples/matvec_pass.rs", "changes": "SyncMode incl. each-pass-spin, host_waits, --q6-source, cu_xxh3"},
    {"path": "crates/axc-runtime-cuda/Cargo.toml", "changes": "[[example]] r5_static, test = true"},
    {"path": "crates/axc-runtime-cuda/tests/gpu_stream.rs", "changes": "AT-3120, AT-3122"},
    {"path": "crates/axc-driver/tests/cuda_differential.rs", "changes": "AT-3131 (H5, both backends)"},
    {"path": "DESIGN.md, CHANGELOG.md, CLAUDE.md", "changes": "documentation, env vars, QA lines"}
  ],
  "files_not_to_touch": "the AT-3133 paths (all compiler crates, axc-driver/src, axc-runtime, top-level examples/*.axc, goldens), .pipeline/history/*.jsonl, the engine repository",
  "spirv_capabilities_required": [],
  "spirv_extensions_required": [],
  "cuda_requirements": {"driver_api_added": ["cuEventQuery"], "intrinsics": [], "min_compute_capability": "8.0 (unchanged)"},
  "correctness_oracle": "Section 7: port-derived variants bit-identical on CUDA; mvt-derived within CU section 9 of the f64 oracle; H5 bit-identical on CUDA and within section 9 on Vulkan; shift probe bit-exact against a CPU model of section 5.1. No timing.",
  "open_questions": [],
  "self_check": {"no_implementation_code": true, "no_timing_in_any_test": true, "no_compiler_crate_change": true, "every_review_finding_mapped": true, "memory_cap_respected": true}
}
```

---

## Appendix A — R5.3, the Wide emitter option (DEFERRED; not to be implemented in this milestone)

Kept so that it does not need to be designed again. **Build condition:** §9. Reserved ATs: AT-3134 … AT-3139. If
it is ever built, its static numbers must be re-measured on the emitter's output (W-r2-1), and it gets its own
design review.

**The option.**

```rust
// crates/axc-codegen-cuda/src/emit.rs
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ShiftLowering { #[default] Guarded, Wide }
pub struct CudaCodegenOptions { pub assume_buffer_align_16: bool, pub shift_lowering: ShiftLowering }
```

**The rule.** In a Wide compile, every `shl`, `lshr` or `shr` whose amount is not an `HirExprKind::IntLit`, in
exactly these four forms (B1; HIR admits no others): **u32 `shl`, u32 `lshr`, i32 `shl`, i32 `shr`**.
- These go through prelude helpers: `axc_shl_w32` (u32 and i32 `shl`, with casts), `axc_lshr_w32`, and
  `axc_shr_w32i`. The last carries W-r2-6's comment on the arithmetic shift.
- Everything else is unchanged in both modes: literal amounts, 8/16/64-bit types, and SPIR-V.

**The default** stays Guarded, and Wide is never the default: no lowering is never worse, since Q6 is longer
under Wide. The sidecar field is omitted when Guarded and defaults to Guarded on read.

**Surfaces.**
- `axc compile --target cuda --cuda-shift-lowering guarded|wide`, refused with `--target spirv`;
- the harness `--shift-lowering QUANT=MODE`;
- `CudaKernel::image_digest()` for non-vacuity.

**Removal rule.** If the engine's 12-round session does not adopt Wide for any kernel, the option and the flag
are deleted. There is no third lowering.

**Reserved ATs** (r2's numbers in brackets):
- **AT-3134** [3127] Text and sidecar.
  - Default goldens are unchanged.
  - Wide uses the `_w32` helpers for exactly the four forms; literal amounts and 8/16/64-bit types are
    unchanged.
  - The sidecar key appears only for Wide, and an old sidecar deserialises to Guarded.
  - The source hashes and cache keys differ.
  - A u32 `shr` is a HIR error.
- **AT-3135** [3135] The CLI flag: accepted, refused values, refused with `--target spirv`, and the default
  output byte-identical.
- **AT-3136** [3128] The shift probe on CUDA (both lowerings) and Vulkan (n < 32), with non-vacuity (texts,
  sidecar, `image_digest`).
- **AT-3137** [3129] Both ports bit-identical under both lowerings at the five picks, plus `port_case`.
- **AT-3138** [3130] SPIR-V identity via `scripts/spirv_identity.py`.
- **AT-3139** [3131] Static facts at the five picks: LDG histogram equal, LDL/STL 0, registers not higher, FMA
  work equal. "Strictly fewer instructions" is a **code-quality criterion, not a speed criterion** (W-r2-2). If
  the test asserts its failure on Q6, its message reads "recorded expectation for NVRTC 13.0.88: a pass means
  NVVM changed, not a bug" (W-r2-4).

---

## Addendum B (r4, revised r5, 2026-12-21) — the timing results, the Wide decision, and "port + row pointer"

IMPLEMENTED (`86d9239`, `66f542e`, `2fa79b6`, `65ed778`; see B.9 for r7's corrections). Approved at r5; r6 folds in their non-blocking warnings and nits (change log r5 → r6 below), so
the Coder implements from this text. Scope: this addendum only. §0's ground rules still apply: no timing in this repository, no pin
move, no ssh. AT-3133's protected paths stay unchanged: the compiler crates, `axc-runtime` (Vulkan),
`axc-driver/src`, and the top-level `examples/*.axc`. The addendum changes one library function in
`crates/axc-runtime-cuda/src/nvrtc.rs` (B.5.3). That crate is not on AT-3133's list. It is the CUDA runtime, which
R5.1 already changed. It is not a compiler crate.

**Sources:**
- `axiom-llm-engine/reference/results/m2/r5/REPORT.md`;
- the engine's `DESIGN.md` revision 6.32 (`c0f2efb`);
- `…/scratchpad/cu/engine_r5timing_verify.json` (CONFIRMED_WITH_FINDINGS);
- r4's reviews: `r5_design_optimistic_r4.json` and `r5_design_pessimistic_r4.json`.

My CPU-only checks (NVRTC 13.0.88 sm_121, cuobjdump/nvdisasm 12.9, no GPU) are in
`/tmp/claude-1000/s/439074639991/scratchpad/r5arch/r4/`. The load-order table of B.5.2 comes from `r4/all/an2.py`:
every committed Q4 variant `.cu` was rebuilt there (all 10 cubins byte-identical to the committed ones), plus the
port and the emitter form at both picks.

### Change log r5 → r6 (non-blocking review items folded in; no design change)

| Item | Resolution |
|---|---|
| **W-r5-1** B.3.0 claimed the variant can read out of bounds. | Corrected. The variant never reads past `m·nv − 1`, and in `(2^32, 2^32 + nv)` it is the port that is wrong. AT-3145 asserts that every hoisted-form index is below `m·nv`. |
| **W-r5-2** One `e1_golden_sha256` for two files. | It is now a per-row field: each `port_rowptr_q4_*` row carries its own. |
| **W-r5-3** Several loads per class. | Each class's index is its first in-loop `LDG` in offset order, and `lane_first = min(lane) < min(straddle)`. The `LDG` count per class is recorded and pinned (B.5.2). |
| **W-r5-4** The CPU model is not tied to the kernel. | AT-3145 asserts that the committed `.cu` files contain the exact index expressions the model copies. |
| **W-r5-5** AT-3143(b) could fail as a cascade. | A launch or sync error fails (b). (b) runs last, in its own `CudaContext` created after (a) and (c) finish, so a fault is reported as (b) and cannot poison them. The poison map is per ordinal, so a fault in (b) still poisons later CUDA tests in the same process, which is correct for a real failure. |
| **W-r5-6** The `nvrtc.rs` message and doc comment. | Both are updated together with the allow-list (B.5.3). |
| **N1** | QA reports the observed 14-row table from AT-3141's output. |
| **N2** | The sentinel is uploaded through `dispatch_once`'s input slice for binding 2 (B.6). |
| **N3** | No change: the 12.9 tools are already documented. |

### Change log r4 → r5

| Finding | Resolution |
|---|---|
| **B-r4-1** The verdict `lane_first && no reload` would call the fast `h2_q4_lr256` `absent`. | The verdict is now **`lane_first`** alone. `w_reloads_in_loop` is a separate column. The expected values for all 14 Q4 cubins are stated (B.5.2), measured, not assumed. All four fast cubins are `lane_first = true`, and every other one is `false`. `h2_q4_lr256` (lane first, 2 reloads, 44 registers) and `h2_q4_lr160` (not lane first, 2 reloads) are pinned in AT-3141. |
| **B-r4-2** The bit-identity claim has no precondition, and the boundary is untested. | The precondition **`m · 9 · (k/256) ≤ 2^32`** is stated in B.3, B.5, the JSON facts and the hand-off rows. It is the port's own limit: beyond it, `row·nv` already wraps in the port. Its consequences are stated in B.3.0. A new host-only test (AT-3145) checks both index forms around the boundary and at the engine's shapes. |
| **C1** (optimistic) a4_rowptr's lane spelling, and the expected verdicts for the 8 % group. | The lane and straddle patterns are listed per spelling, a4_rowptr and the mvt family included. The classification is restricted to the lines that in-loop loads map to, so a multi-kernel file cannot match twice (B.5.2). The expected table is in B.5.2 and pinned by AT-3141. |
| **C2** The `-lineinfo` plumbing. | B.5.3 specifies the exact `nvrtc.rs` change and its unit test. The runtime's own compilations are unchanged. The `-lineinfo` build and the nvdisasm output are temporary; the only committed trace is the `load_order` block. The join key is the instruction byte offset, valid because the two builds' normalised SASS is identical (fail-closed). `nvdisasm` is added to CLAUDE.md's host tools, and its version to the JSON. |
| **C3** AT-3143 and AT-3144 are underspecified. | AT-3143 is now in `r5_static.rs` next to AT-3129, with named helpers and shapes, an explicit launch for M = 0 and for invalid K, and anti-vacuity guards. AT-3144 parses the hand-written hand-off tables and compares 16-character prefixes with the JSON's full hashes (B.6). |
| **M1** Integration with the tool. | A new `Source::Rowptr(String)` arm, with its three match sites. AT-3130's transform-equality loop covers it, and the Wide-only SEL check does not apply to it. Its non-vacuity check: the cubin differs from the port's, and `lane_first` goes false → true with reloads 2 → 0. `build --rowptr` is added next to `--wide`. `h2_*` stays a Hand variant (B.5.1). |
| **M2** ELF layout and parameter ordinal. | The AT-3142 ELF fixtures are verbatim excerpts of `cuobjdump -elf` on the committed port cubin. The ordinal table lives in the tool: **every Q4 variant in this table uses ordinal 2**, `mvt_q4_v32_256(m, k, w, x, y)` included. This corrects r4, which said mvt used ordinal 0. Only the mv slice's own kernels (`q4_v32(w, …)`) use ordinal 0, and they are not rows of this table (B.5.4). |
| **M3** No estimate for this addendum. | B.8: about 800–1,000 lines, one cycle. |
| **M4 / W-r4-3** The E1 rule's ambiguities. | Listed in B.3.2 as open questions that E1's own design must close before its tests are written. The transform's committed `.cu` SHA-256 becomes E1's golden. The reserved E1 ATs move to AT-3150 … 3154, because AT-3145 is used here. AT-3146 … 3149 stay unused, so the E1 block is contiguous. |
| **L1** Hand-off. | The rows say the variants run under the port's meta unchanged. The tool's 16-character hashes replace my scratch 8-character ones. The single-change text quotes the diff. A second table gives `lane_first`, reloads, `ldc_in_loop` and registers for all 14 cubins (B.5.5). |
| **L2** | AT-3143 carries AT-3129's "port output not all zero" guard, plus NaN-fill and sentinel checks for the edge cases. |
| **W-r4-1** Pre-stated predictions, and the different spelling. | B.5.6 states the load-order hypothesis, its predictions at each pick and class, and its falsifiers, as a hypothesis for the engine. The hand-off says that the 8 % was measured on `a4_rowptr`, which is a different spelling (a 64-bit `row·(nv·4)` computation, `__restrict__`, `assume_aligned`, on top of a4's other edits), not on the delivered emitter form. |
| **W-r4-2** E1 as a bare assumption flag. | E1's future design **must** derive the bound from the kernel's guards, or emit a host-checked precondition plus a debug-mode wrap check. A bare flag is no longer an option (B.3.2). |
| **W-r4-4** | nvdisasm is documented, and its version recorded. |
| **W-r4-5** UB safety of forming the pointer. | B.3.0 records the argument for the Q4 port. E1 must re-establish it wherever the base is not bounded by the guards. |

### B.1 The timing results (one exploratory session each; rates, above 1 = faster, against the port, mv path)

| item (class) | ratio ± SE | note |
|---|---|---|
| `port_wide_q4_lr256` (Q4_K 1024x4096), the pre-registered primary | 1.0104 ± 0.0024 (lower bound 1.0056) | against the byte-identical `a0` in another position: 1.0048 ± 0.0025 (lower bound 0.9998); `a0` itself read 1.0029 |
| `port_wide_*` on the other Q4 classes | 0.9999, 1.0017, 1.0130 | none slower |
| `a4` / `a4_wide` | 1.0244 / 1.0278 | |
| `a4_rowptr` | 1.0782 ± 0.0025 | 12/12 rounds; against `a4` (derived) 1.0501 |
| `mvt` / `mvt_guarded` | 1.0836 / 1.0755 | at parity with mv's own kernel |
| `h2_q4_lr256` | 1.0835 ± 0.0041 | 12/12; a scheduling side effect at lr256 only (at lr160 its loop equals the port's) |
| `mvt` on Q4_K 4096x12288 | 1.0182 ± 0.0023 | consistent with a first-load effect that shrinks with K |
| `h5` / `h5_wide` (Q6_K 1024x4096) | 1.0204 ± 0.0048 / 1.0387 ± 0.0036 | indistinguishable on the other Q6 classes |

- **Whole-token value** (engine arithmetic): the Q4 8 % group is at most about 0.45 % of a token. The Wide primary
  is 0.04 %, `h5_wide` 0.06 %, `h5` 0.03 %.
- **The verifier's SASS reading**, a static hypothesis with no counters: in the four fast cubins the per-lane
  128-bit weight load issues before the lead-straddle load and its /9 decode, and the in-loop reload of the
  weight pointer from constant memory is gone (`a4_rowptr`, `mvt`) or moved (`h2`).

### B.2 Decision on the Wide emitter option (R5.3, Appendix A): **not built**

**My rule (§9)** has two parts:
1. a lower bound above 1.0 on Q4_K 1024x4096;
2. no Q4 class below 1.0 beyond noise.

**Both parts are met by the letter** (1.0056; 0.9999 / 1.0017 / 1.0130). But §9 states the rule as the condition
under which R5.3 "is designed again". It is necessary, not sufficient. I decline for three reasons:

1. **The margin does not survive the session's own control.**
   - `a0`, byte-identical to the port's cubin, read 1.0029 in another slot. Up to half of the 1.04 % may be a
     position offset.
   - Against `a0` directly, the lower bound is 0.9998, which fails part 1.
   - My rule named the port measured in its own slot as the reference and did not require position control.
     That was a design gap in the rule. I record it, and I do not lean on the letter.
2. **The payoff is 0.04 % of a token.** An emitter option, a CLI flag, a sidecar field and five ATs are not
   justified by that, and Appendix A's own removal rule makes deletion the likely path.
3. **The stronger Wide signal is on top of H5 on Q6:** `h5_wide` against `h5` is about +1.8 %, derived, 0.03 % of
   a token. It does not change the arithmetic.

**Status after this decision:**
- Appendix A stays deferred, and its reserved ATs (AT-3134 … 3139) stay unused.
- It is reopened only if a **position-controlled** session that the engine chooses to run shows a lower bound
  above 1.0 for a Wide variant against a byte-identical control timed in more than one slot. This addendum
  requests no such session.
- The Wide transform stays available in `r5_static` for bisection.

### B.3 What the row-pointer change is, at the `.axc` and emitter level (the answer to request item 3)

**The construct.** The port reads its weights as

```
reinterpret_cast<const uint4*>(p2_w)[(b8_rbase + b13_vi)]
```

and the same for the straddle load, `(b8_rbase + (9u * b17_fb))`. The index is a **u32 sum**:
- The language defines buffer indices as u32 with wrapping arithmetic (CU design §5.1: "Index arithmetic is u32
  element indices on both paths").
- So NVVM must compute `p2_w + 16·zext32(b8_rbase + b13_vi)` and may not split it into a loop-invariant
  `p2_w + 16·b8_rbase` plus a per-iteration part: that split differs whenever the u32 sum wraps.
- The address is therefore rebuilt from the parameter in every iteration. ptxas reloads `p2_w` from the constant
  bank with two in-loop `LDC.64 c[0x0][0x388]`, and that reload sits ahead of the per-lane load.

"Row pointer" means computing `p2_w + 16·b8_rbase` once as a 64-bit pointer and indexing it with the
per-iteration part. That is the same address whenever the u32 sum does not wrap.

**What I measured (CPU only), at both Q4 picks:**

| `.cu` form | lr256: loop / total / regs | in-loop LDC of `p2_w` | first weight LDG | lr160 |
|---|---|---|---|---|
| the port (committed cubins, reproduced byte-identically) | 291 / 465 / 40 | 2 | straddle (17), then per-lane (18) | the same pattern (289 / 461 / 40, 2, straddle first) |
| port + row pointer (the `a4_rowptr` edit applied to the port; guards and launch bounds kept) | 287 / 474 / 40 | **0** | **per-lane (9)**, then straddle (15) | 285 / 470 / 40, 0, per-lane first |
| the same without `__restrict__` and without `__builtin_assume_aligned` | identical SASS to the line above | 0 | per-lane first | identical |
| **the emitter form** (B.3.2: `const uint4* axc_ib0 = reinterpret_cast<const uint4*>(p2_w) + (unsigned long long)b8_rbase;` after `b8_rbase`'s declaration, accesses `axc_ib0[b13_vi]` and `axc_ib0[(9u * b17_fb)]`) | **287 / 465 / 40** | **0** | **per-lane (9)**, then straddle (15) | 285 / 461 / 40, 0, per-lane first |
| a 64-bit index sum only (`p2_w[(u64)b8_rbase + (u64)b13_vi]`, no pointer local) | 291 / 470 / 40 | 1 | straddle first | the same |
| the parameter copied into a pointer local at entry, index unchanged | identical to the port | 2 | straddle first | identical |

So what matters is a **loop-invariant 64-bit base pointer**:
- `__restrict__` is not the cause, and alignment is not the cause.
- Reading the parameter into a register at entry is not the cause; it changes nothing, since that is already
  SSA.
- A wider index alone is not the cause.

The emitter form reaches the effect with **the port's instruction total and registers unchanged**.

#### B.3.0 The precondition, and what holds beyond it (B-r4-2, W-r4-5)

Write `nv = 9·(k/256)` (vectors per row).

**Every executed weight index is at most `m·nv − 1`.** In the port's own index math:
- the row is clamped to `m − 1`;
- a per-lane read executes only under `act = vi < nv`;
- the straddle read uses `9·fb ≤ v0 < nv`.

**Inside the precondition `m · nv ≤ 2^32`** (the `w` binding is at most 2^32 16-byte vectors, 64 GiB):
- no u32 sum `rbase + vi` or `rbase + 9·fb` wraps, and `rbase = row·nv` does not wrap either;
- so the hoisted form `axc_ib0[vi] = w4 + (u64)rbase + vi` addresses exactly what `w4[(u32)(rbase + vi)]` does,
  and `port_rowptr` is **bit-identical to the port**.

**The port has the same limit, undocumented until now.** Neither the guards (`m == 0`, `k % 256`) nor the runtime
exclude shapes beyond it. Beyond the limit (corrected in r6, W-r5-1):
- **For `m·nv` in `(2^32, 2^32 + nv)`**, `(m − 1)·nv < 2^32`, so no row's `rbase` wraps.
  - The variant's 64-bit indices are exact, so the **variant is correct**.
  - The **port is wrong**: its u32 sum wraps in the last row.
- **For larger `m·nv`**, `rbase = row·nv` itself wraps in both kernels for the high rows, so **both read wrong
  rows**, and they can differ.
- **The variant never reads out of bounds of an `m·nv`-vector binding.**
  - Its index is `(u32)(row·nv) + vi ≤ row·nv + vi ≤ m·nv − 1`.
  - Unwrapped rows are exact, and wrapped rows have a smaller base.
  - The port's wrapped sum also stays below `2^32`.

So neither kernel reads out of bounds in any shape. Beyond the limit they read wrong rows, the port from
`m·nv > 2^32` on and the variant only once a whole row's base wraps.

This is recorded wherever bit identity is claimed: B.5, the JSON `precondition` field, the hand-off rows and the
CHANGELOG line. It is checked by the host-only AT-3145. AT-3143's GPU shapes lie far inside the bound, because a
64 GiB binding is impossible under the 1 GiB test cap.

**Forming the pointer is UB-safe here.**
- Inside the precondition, `rbase ≤ (m − 1)·nv < m·nv`, so `w4 + rbase` stays within the binding.
- Every index is a zero-extended u32 and never negative, so an in-bounds read through `axc_ib0` implies an
  in-bounds base. NVVM's `getelementptr inbounds` cannot turn a valid read into poison.
- E1 must re-establish this argument wherever the base is not bounded by the kernel's guards (B.3.2).

#### B.3.1 Route S: a hand rewrite of `examples/q4k_matvec_v32.axc`. **Not possible in today's language.**

- `.axc` has no pointers and no buffer views. A buffer read takes one u32 index (`IndexNotU32`-class errors in
  `typecheck.rs:189`), and `vload4`'s `vec_index` is u32 too.
- Any source spelling of the read is `w[u32 sum]`, which the emitter must lower with wrapping semantics.
- The only source-level edit that reached the fast SASS is `h2` (the guard moved below the index reads). It is a
  legal `.axc` edit, but it reaches the effect by an NVRTC scheduling accident: at lr256 only, with 44 registers
  instead of 40, and the reload is kept. It is fragile across NVRTC versions and absent at lr160. I do not
  recommend adopting it; the confirming session times it as a reference.

#### B.3.2 Route E1: an opt-in emitter rule `hoist_index_base`. **Recommended.**

**The option:** `CudaCodegenOptions::hoist_index_base: bool`, default `false`.
- It is recorded in the sidecar only when `true`, defaulting to `false` on read.
- CLI: `axc compile --target cuda --cuda-hoist-index-base`.
- Harness: `matvec_pass --hoist-index-base q4`.

**The rule** (mechanical, per compile). A **buffer read** (scalar `buf[i]` or `vload4`) is rewritten when all of
these hold:
- its index expression's top node is an `add`;
- one operand is a plain reference to an **immutable `let` binding `x`** (not a parameter, not a `var`);
- the read is inside a loop whose body does not contain `x`'s declaration.

**The emitted text:**
- Immediately after `x`'s declaration, the emitter writes `const uint4* axc_ib<N> =
  reinterpret_cast<const uint4*>(<param>) + (unsigned long long)<x>;` for a `vload4`, or `const <T>* axc_ib<N> =
  <param> + (unsigned long long)<x>;` for a scalar read.
  - It writes this once per (buffer, binding, view) pair.
  - `N` counts the pairs in the order of their first use in source order.
- The read becomes `axc_ib<N>[<other operand>]`.

**What it changes, and what it does not:**
- Writes, and indices of any other shape, are unchanged.
- On the Q4 port the rule matches exactly the two weight reads.
  - The `x` reads are `(b57_xi + 4u*kk) + i`, whose top-level left operand is not a binding.
  - The `y` writes are writes.
- So its output is the emitter form measured above.

**Semantics.** With the option, `x + e` is a 64-bit sum. A program whose `x + e` wraps in u32 reads a different
address: the wrapped index can be in bounds while the 64-bit one is not. That changes defined behaviour (in-bounds
wrapped indexing is legal under §5.1), so **it cannot be the default**.

**Requirement on E1's own design (W-r4-2): not a bare assumption flag.** At every rewritten site, E1 must do
**one** of the following:
- **(a) A bound from the guards.** Apply the rewrite only where the emitter can derive the no-wrap bound from the
  kernel's own guards and loop facts. For Q4 that is B.3.0's derivation: `vi < nv` under `act`, the row clamped,
  `9·fb < nv`.
- **(b) A host-checked precondition.** Emit the precondition into the sidecar as a host-checked inequality over
  the scalar parameters and binding lengths (for Q4, `m · 9 · (k/256) ≤ 2^32`), refused at launch when it does
  not hold. Also emit a debug-mode wrap check at each rewritten site: the M3.17 observational runtime-check
  mechanism, whose CUDA counterpart E1 must design.

A compiler that verifies what is claimed should not change §5.1 behaviour silently.

**Open questions E1's design must close before its tests (AT-3150 … 3154) are written** (M4, W-r4-3):
1. Which loop counts: the innermost loop enclosing the read, or any enclosing loop.
2. Which operand is `x` when both are eligible bindings, and whether `e + x` (binding on the right) matches and
   what text it produces.
3. What a "view" is in "(buffer, binding, view)": the scalar element type, or `uint4` for `vload4`.
4. Whether `const` and `__restrict__` are carried for a buffer that is both read and written.
5. Scope, when `x` is declared inside a branch. The pointer's scope ends with the branch, and no read can occur in
   a sibling scope; E1 must state this.
6. That the `axc_ib<N>` names cannot collide with the emitter's other generated names (`b<N>_`, `p<N>_`, `r<N>_`,
   `axc_`); the collision guard is to be stated.
7. Whole-file equality.
   - Under the option, E1's output must equal the committed `port_rowptr_q4_*.cu` byte for byte. The golden is the
     tool's recorded SHA-256 of those files: launch bounds, `assume_aligned` lines and the prelude untouched.
   - With the option off, the output must equal today's goldens.
8. The UB-safety argument of B.3.0, for bases that the guards do not bound.

**Which kernels change:**
- With the default (`false`): none. Every existing `.cu`, sidecar, golden and cubin stays byte-identical.
- With the option: any kernel with the pattern. The matvec ports, and probably several matmul and attention
  examples. That is why the engine opts in per kernel, as it does for every candidate.

**Risks:**
- One 64-bit pointer is live across the loop per pair. That can cost 2 registers per pair. On the Q4 port it
  costs 0 (40 → 40), but elsewhere it could cut occupancy.
- The semantics caveat above.
- The 8 % is a static hypothesis until the confirming session.

**Estimate:**
- About 150–250 lines in `axc-codegen-cuda`: loop-depth and binding-depth tracking during emission, the
  insertion after the declaration, and the option, sidecar and CLI plumbing.
- About 300 lines of tests, plus the requirement above, which adds a sidecar inequality or a guard-derived bound
  (likely +150–300 lines). The optimistic reviewer judged 150–250 slightly low once every loop form is covered.
- One pipeline cycle. No SPIR-V change: on Vulkan `OpAccessChain` takes the u32 index, and the rule is
  CUDA-only.

#### B.3.3 Route E2: a language construct. **Not recommended now.**

The construct is an exact, verifiable form, for example a row-offset `vload4(dst, dst_at, src, base, vec_index)`
or a buffer view, whose index is defined as a mathematical (non-wrapping) sum.
- It needs the parser, HIR, both codegens (the SPIR-V lowering stays u32), docs and differential tests.
- Estimate: about 1–2 k lines, a full milestone.
- It is the principled long-term form (an annotation the compiler can check, per the thesis), but not for a
  0.27–0.45 % payoff before the effect is confirmed.

#### B.3.4 Recommendation, and what is timed

- **Route E1 for adoption.**
- **The confirming session's variants are produced now by a text transform** whose output is specified to be
  byte-identical to what E1 will emit (the `axc_ib0` form, B.3.2).
- **E1 itself is built only if the confirming session's primary passes, and only with B.3.2's requirement.** Its
  first test (reserved AT-3150) will require the emitter's output for the Q4 port at both picks, with the option, to be byte-identical to the
  committed `port_rowptr_q4_*.cu`.
- So what is timed is what would be adopted, without building an option ahead of evidence (the B.2 lesson).

### B.4 The Q6 port and H5 (request item 4)

**The reload.**
- The Q6 port reloads its weight pointer in the loop: one `LDC.64 c[0x0][0x388]` at loop index 3, at all three
  picks.
- H5 also reloads it: one at loop index 2, at all three picks, Wide or not.
- mv's `q6_v14` has no in-loop reload of its weight pointer. Its weight parameter is ordinal 0 at `0x380`; its
  in-loop `0x388` is x.

**But the Q4 mechanism is absent.**
- Q6 has one weight load per lane per iteration. It is already the first load of the loop (index 10–12), so
  there is no straddle-before-lane order to fix.

**E1's rule does not match Q6 as written.**
- The index is `((rowoff + boff - s) >> 4) + hl`, with the row term inside the shift.
- A source rewrite would make it match: `rv + ((((ro & 15u) + boff - s) >> 4) + hl)`, with `rv = lshr(ro, 4u)`
  a `let`. It is exact whenever the original u32 sum does not wrap.
- Whether removing one reload matters on Q6 is unknown. H5's +2 % comes from the realignment, not from this.

**Out of scope for this addendum.** It is listed in the hand-off as a follow-up: a `q6`/`h5` row-pointer
variant after the Q4 confirming session.

### B.5 The deliverable: `port_rowptr_q4_lr256` and `port_rowptr_q4_lr160`

#### B.5.1 The variants and their place in the tool (M1)

**The transform.** `rowptr_transform(cu) -> Result<String, RowptrError>` in `r5_static.rs`.
- **Anchors**, each required exactly once, otherwise an error naming the anchor:
  1. `const unsigned b8_rbase = (b6_row * b5_nv);`
  2. `reinterpret_cast<const uint4*>(p2_w)[(b8_rbase + b13_vi)]`
  3. `reinterpret_cast<const uint4*>(p2_w)[(b8_rbase + (9u * b17_fb))]`
- **The edit:** after anchor 1, one line with the same indentation:
  `const uint4* axc_ib0 = reinterpret_cast<const uint4*>(p2_w) + (unsigned long long)b8_rbase;`. Anchors 2 and 3
  become `axc_ib0[b13_vi]` and `axc_ib0[(9u * b17_fb)]`.
- Nothing else changes: the guards, `__launch_bounds__`, the `assume_aligned` lines and the prelude stay as they
  are.

**The tool's model.**
- A new arm `Source::Rowptr(String)`, with the same base syntax as `Source::Wide` (`port:q4_lr256`,
  `port:q4_lr160`).
- Its match sites:
  - `variant_cu` applies `rowptr_transform` to the base's `.cu`;
  - `base_cubin_path` resolves the base like `Wide`;
  - the report's kind is `mechanical`.
- AT-3130's "the committed `.cu` is exactly what the transform writes" check matches `Source::Wide(_) |
  Source::Rowptr(_)`. The Wide-only SEL check stays Wide-only.
- AT-3130 gains a Rowptr non-vacuity check: the cubin differs from the base's committed cubin, and the `load_order`
  facts go from `lane_first = false`, 2 reloads to `true`, 0 reloads.
- The CLI `build` gains `--rowptr`, next to `--wide`. Both may be given; Wide is applied first.
- `h2_*` stays a `Hand` variant.

**Names:** `port_rowptr_q4_lr256` (`LR:TPB` 256:1) and `port_rowptr_q4_lr160` (160:1), entry
`axk_q4k_matvec_v32`. They run under the port's meta unchanged, like the Wide rows.

**The committed hashes come from the tool.** My scratch prefixes (`9120bece…`/`87891ba4…` at lr256,
`53c5910e…`/`34b191c5…` at lr160, `.cu`/cubin) are a cross-check only. The tool's `.cu` SHA-256 is recorded on
each of the two rows as its own `e1_golden_sha256` field (W-r5-2), the golden for E1's AT-3150 at that pick.

**Precondition:** each row's facts carry `"precondition": "m * 9 * (k/256) <= 2^32 (the port's own limit; B.3.0)"`.
The two port rows carry the same field.

#### B.5.2 The verdict, and the expected values (B-r4-1, C1)

**Facts per cubin:** `lane_first`, `lane_idx`, `strad_idx`, `lane_ldg_count`, `strad_ldg_count`,
`w_reloads_in_loop`, `ldc_in_loop`, `regs`.
- `lane_idx` and `strad_idx` are the loop index of the **first** in-loop `LDG` of that class in offset order.
- `lane_first` is `lane_idx < strad_idx`.
- The per-class `LDG` counts are recorded and pinned in AT-3141, so unrolling or a duplicated tail that adds a
  load fails the test instead of passing silently (W-r5-3).
- With NVRTC 13.0.88 every row of the table below has exactly 1 lane `LDG` and 1 straddle `LDG` in the loop
  (`r4/all/an2.py` counted them through the line map).

**The verdict is `lane_first`** (one of `true`, `false` or `undecidable: <reason>`). The reload count is reported
next to it and is not part of the verdict: the fast `h2_q4_lr256` keeps both reloads.

**The patterns** are matched against the `.cu` source line that each in-loop `LDG` maps to. Only lines that some
in-loop `LDG` of the selected function maps to are candidates, so a file holding several kernels (mvt) cannot match
twice.
- **lane** (any one of):
  - `(b8_rbase + b13_vi)]` (port, a0, a4, h2, every `*_wide`);
  - `r8_rowp)[b13_vi]` (a4_rowptr);
  - `axc_ib0[b13_vi]` (port_rowptr);
  - `if (act) v = rp[vi];` (mvt, mvt_guarded).
- **straddle** (any one of): `9u * b17_fb)` (every port-derived text) and `e = rp[9 * fb];` (mvt family).

Exactly one candidate line must match each class; otherwise the result is `undecidable: pattern`.

**Measured with NVRTC 13.0.88** (all 10 committed cubins rebuilt byte-identically; `-lineinfo` and plain SASS
identical everywhere; no unmapped in-loop `LDG`). These are the values AT-3141 pins:

| cubin | timed against the port (Q4_K 1024x4096 unless noted) | `lane_first` | lane / straddle index | `w_reloads_in_loop` | regs |
|---|---|---|---|---|---|
| port lr256, `a0` | 1.0000, 1.0029 | false | 18 / 17 | 2 | 40 |
| port lr160 | (lr160 classes) | false | 18 / 17 | 2 | 40 |
| `port_wide_q4_lr256` / `_lr160` | 1.0104 / (lr160) | false | 18 / 17 | 2 | 40 |
| `a4`, `a4_wide` | 1.0244, 1.0278 | false | 18 / 17 | 2 | 40 |
| `h2_q4_lr160` | null on the lr160 classes | false | 18 / 17 | 2 | 40 |
| **`h2_q4_lr256`** | **1.0835** | **true** | 12 / 21 | **2** | 44 |
| **`a4_rowptr`** | **1.0782** | **true** | 9 / 15 | 0 | 40 |
| **`mvt`** | **1.0836** | **true** | 12 / 17 | 0 | 44 |
| **`mvt_guarded`** | **1.0755** | **true** | 15 / 17 | 0 | 44 |
| `port_rowptr_q4_lr256` / `_lr160` | not yet timed | **true** | 9 / 15 | 0 | 40 |

Among the timed cubins, the four fast ones are exactly the four with `lane_first = true`. Six rows are lane-first
in all; the two `port_rowptr` rows are not yet timed. That is the static side of the verifier's reading. It is still a correlation, not a mechanism.

**If a pick ever shows `false`:** the variant is still handed over, and its row says "construct present in the
source, the per-lane load is not issued first at this pick: timing it tests the construct, not the load-order
hypothesis".

#### B.5.3 Line mapping: plumbing, artefacts, join key (C2, W-r4-4)

**The library change.** It is in `crates/axc-runtime-cuda/src/nvrtc.rs`, `all_options` (line 77).
- The allow-list for `extra` options gains one exact string, `-lineinfo`, the spelling I verified. NVRTC's long
  form `--generate-line-info` is not accepted.
- The unit test `r5_extra_options_are_include_paths_only` is renamed `r5_extra_options_allow_list`. It asserts:
  - `-lineinfo` is accepted, alone and with an include path;
  - `-lineinfo=1`, `--generate-line-info`, `-G` and `-lineinfo --fmad=false` are rejected;
  - everything it rejects today is still rejected.
- The `InvalidArgument` error text and the doc comment of `all_options` are updated with the list, to "only
  --include-path=DIR and -lineinfo are accepted" (W-r5-6). Any test that matches the old text is updated in the
  same change.
- `nvrtc_options`, `CompiledImage`, and every runtime compilation are unchanged. The runtime never passes extras;
  only `r5_static` does.

**The artefacts.** The `-lineinfo` cubin and the nvdisasm output are written to a temporary directory and not
committed, so AT-3130's "every file in `variants/` is listed" rule is unaffected. The committed trace is the
`load_order` block in `R5-STATIC.json`:
- the facts above for each cubin;
- the offset and class of each in-loop `LDG`;
- the nvdisasm and cuobjdump versions.

AT-3141 rebuilds the trace from the committed `.cu` files.

**Identity first.** The normalised SASS of the `-lineinfo` build must equal that of the plain build (AT-3125b's
normalisation). The plain build must in turn equal the committed cubin (AT-3130). Otherwise the result is
`undecidable: lineinfo changes code`.

**The join key** is the instruction byte offset.
- The tool runs `nvdisasm --print-line-info -c <cubin>` on the whole cubin and keeps only the entry's
  `.text.<entry>` section. This is the Coder's accepted deviation: `-fun` takes only a function index, not a name
  (B.9). From that section it reads only two kinds of line: the `/*hhhh*/` offset comments, and the `//## File "…", line N` markers, each applying to the instructions that follow it.
  Instruction text and labels are ignored, so nvdisasm's label syntax never reaches `parse_inst_line`.
- Offsets join the committed listing's loop (§5.2) because the two builds are identical instruction by
  instruction.
- An in-loop `LDG` offset absent from the map gives `undecidable: mapping`.

**Host tools.** `nvdisasm` is resolved from `PATH`, like `cuobjdump`, and its version line is recorded. CLAUDE.md's
R5 static line lists it next to cuobjdump: CUDA 12.9 tools in `/usr/local/cuda/bin`.

#### B.5.4 Weight-pointer reloads (M2)

- **The parameter area:** `cuobjdump -elf`'s `EIATTR_PARAM_CBANK` gives `0x200380`, so the base is `0x380`.
- **The weight parameter's offset:** `EIATTR_KPARAM_INFO`, for the ordinal in the tool's table: **2** for every
  row of B.5.2 (`axk_q4k_matvec_v32(m, k, w, x, y)` and `mvt_q4_v32_256(m, k, w, x, y)`). It gives offset `0x8`,
  size 8.
- **The count:** `w_reloads_in_loop` counts in-loop `LDC*` and `ULDC*` whose `c[0x0][a]` operand range overlaps
  `[0x388, 0x390)`.
- A missing attribute, or a variant missing from the ordinal table, gives `undecidable: elf`.
- The format is undocumented and can change between toolkits, so the fixtures are verbatim excerpts of the real
  dump, and the cuobjdump version is recorded.

#### B.5.5 Hand-off rows (L1, W-r4-1)

`R5-HANDOFF.md` is hand-written; the tool does not write it. It gets the following.

**Two rows in the existing variants table**, in its format:
- 16-character `.cu` and cubin SHA-256 prefixes;
- entry, `LR:TPB`, facts;
- the single-change text: "weight base hoisted to a 64-bit pointer, the E1 form: one inserted line
  `const uint4* axc_ib0 = …(p2_w) + (unsigned long long)b8_rbase;` and the two weight reads become
  `axc_ib0[b13_vi]` / `axc_ib0[(9u * b17_fb)]`; guards and launch bounds kept; runs under the port's meta;
  bit-identical to the port for m·9·(k/256) ≤ 2^32, the port's own limit".

**A new table, "Load order (static, NVRTC 13.0.88)"**, with columns `cubin | lane_first | lane / straddle |
w_reloads_in_loop | ldc_in_loop | regs`, holding all 14 rows of B.5.2.

**Two sentences:**
- "The 8 % on Q4_K 1024x4096 was measured on `a4_rowptr`, a different spelling: a 64-bit `row·(nv·4)` computation
  with `__restrict__` and `assume_aligned`, on top of a4's removed guards and launch bounds and `y` restrict. It
  was not measured on the delivered `port_rowptr` form, which keeps the u32 `rbase`, the guards and the launch
  bounds. Both are `lane_first` with 0 reloads and 40 registers."
- B.5.6's prediction.

#### B.5.6 A pre-stated hypothesis for the engine (W-r4-1; a hypothesis, not a speed claim)

**The hypothesis (L):** the port is slower on the classes where a warp runs about one loop iteration because the
per-lane weight load issues after the straddle load and its /9 decode. A cubin that issues it first
(`lane_first`) closes that gap.

**Where a warp runs one loop iteration.** With `nv = 9·(k/256)` and K = 4096, `nv = 144`, so 5 chunks:
- at lr256 (8 warps, step 8) each active warp runs one iteration;
- at lr160 (5 warps, step 5) each warp also runs exactly one;
- at K = 12288 and lr256, `nv = 432`, 14 chunks, so 1–2 iterations.

**Predictions under L:**
1. `port_rowptr_q4_lr256` gains on Q4_K 1024x4096, of the order of the 8 % group.
2. `port_rowptr_q4_lr160` gains on Q4_K 4096x4096 and 12288x4096, which run one iteration per warp like the small
   class.
3. On Q4_K 4096x12288 (lr256) the gain is smaller, like `mvt`'s 1.018.
4. `h2_q4_lr160` (not lane first) stays null, consistent with its earlier null.

**Falsifiers:**
- **A null for `port_rowptr_q4_lr256` on 1024x4096** falsifies L for the delivered form. The 8 % then belonged to
  a4_rowptr's spelling or to a4's other edits, and E1 should not be built.
- **A gain at lr256 with a null at lr160 on the K = 4096 classes** falsifies L as the mechanism: both picks are
  `lane_first` with one iteration per warp. It points to a pick-specific schedule effect, the h2 kind. The gain
  could then still be adopted for lr256, but on weaker grounds.
- **A gain at lr160** is consistent with L. It is not proof, since there are no counters.

The engine pre-registers whichever of these it chooses. This repository claims none of them.

### B.6 Acceptance tests (after the reserved AT-3134 … 3139)

**AT-3140** (host-only, `r5_static` unit tests) `rowptr_transform`:
- On both committed Q4 `.cu` files: the output differs from the input by exactly the inserted line and the two read
  sites, and the inserted line's text is exact.
- The guards, `__launch_bounds__(…)` and the `assume_aligned` lines are byte-identical.
- Self-application fails, because anchors 2 and 3 are gone.
- A missing or duplicated anchor fails, naming it.
- The Q6 `.cu` files fail, naming the anchor.

**AT-3141** (static, `AXC_ENABLE_R5_STATIC_TESTS`) `load_order_check`:
- For all 14 cubins of B.5.2, rebuilt from their committed `.cu` (the two port rows from
  `.pipeline/benchmarks/cuda/kernels/`): the `-lineinfo` and plain normalised SASS are identical, and every verdict
  is decided.
- `lane_first`, both indices, both per-class `LDG` counts (1 and 1), `w_reloads_in_loop` and `regs` equal the
  table. This includes `h2_q4_lr256` (true,
  2 reloads, 44 registers) and `h2_q4_lr160` (false, 2 reloads).
- The message on a mismatch: "pinned to NVRTC 13.0.88: a change means the compiler changed. Report it to the
  Architect. Do not edit the transform or the patterns to restore it."
- The test prints the observed 14-row table, and QA quotes it in its report (N1).

**AT-3142** (host-only) `load_order_on_synthetic`:
- **ELF fixtures** are verbatim excerpts of `cuobjdump -elf` on the committed
  `kernels/q4k_matvec_v32_lr256_bd256.cubin` (the `EIATTR_PARAM_CBANK` and five `EIATTR_KPARAM_INFO` blocks), plus
  copies with each attribute removed (→ `undecidable: elf`).
- **nvdisasm fixtures:** a hand-written excerpt with offset comments and `//## File … line N` markers, including an
  instruction before any marker (→ unmapped) and a label line (ignored).
- **Overlap cases:** `LDC.64 c[0x0][0x388]`, `ULDC.64 c[0x0][0x388]` and `LDC c[0x0][0x38c]` overlap;
  `LDC.64 c[0x0][0x390]` does not.
- **Pattern cases:** each of the four lane spellings and the two straddle spellings; a pattern matching zero
  candidate lines, or two (→ `undecidable: pattern`); a non-candidate line that matches the pattern but has no
  in-loop `LDG` (ignored).
- **Order cases:** lane first, and straddle first.

**AT-3143** (CUDA, `AXC_ENABLE_CUDA_TESTS`; `#[ignore]` in `r5_static.rs` next to AT-3129)
`at_3143_port_rowptr_bit_identical`.
- **Setup:** for each pick, `art = port_artifact(p)` with `art.source` replaced by the committed
  `port_rowptr_q4_<pick>.cu`, compared with `port_artifact(p)` loaded in the same test.
- **(a) Shapes:** AT-3129's (1024x4096, 1000x4096, 100x4608) plus the engine's four Q4 shapes, which fit under the
  1 GiB cap: 4096x4096, 12288x4096, 4096x12288, 1024x4096.
  - Inputs: `synth_q4k` and `synth_x` with AT-3129's seeds, through `run_matvec`.
  - Assertions: y is bit-identical, and the port's y is not all zero bytes (AT-3129's guard).
- **(b) M = 0:** `run_matvec` derives the grid from m, and a 0-block grid is a launch error. So a new helper
  `run_matvec_grid(ctx, art, grid, weights, x, y_init, m, k)` dispatches **one block** with `m = 0` in the push
  constants.
  - **The upload (N2):** `y_init` (64 rows of the sentinel bytes `0xA5`) is passed as binding 2's input slice of
    `dispatch_once`, with output size `y_init.len()`. Its contract (`stream.rs:430-433`) allocates the larger of
    the two, fills it from the input, and returns that many bytes.
  - Weights from `synth_q4k(1, 4096)`.
  - Assertions: both kernels return y equal to `y_init` byte for byte (nothing written).
  - Anti-vacuity: the same helper with `m = 1` changes row 0 for both, so the upload and the launch path are live.
  - **A launch or sync error from either kernel fails (b)**, with the error in the message (W-r5-5). A kernel
    without guard 1 would fault on the wrapped row `m − 1` rather than write the sentinel.
  - **(b) runs last**, after (a) and (c), in its own `CudaContext` created for (b) only, so a fault there is
    reported as AT-3143(b) and cannot poison (a) or (c). The poison map is per ordinal, so the test creates the (b)
    context only after (a) and (c) have finished.
- **(c) K % 256 ≠ 0:** m = 300, k = 4224, grid from m, weights from `synth_q4k(300, 4096)` (no load executes:
  the guard returns first).
  - Assertions: both kernels' y are bit-identical. In the port's y, every row is the same NaN bit pattern: the f32
    of the port's f16 `32256u` fill through `cvt.f32.f16`, which gives PTX's canonical NaN `0x7FFFFFFF`, not
    `0x7FC00000` (corrected in r7). The test asserts bit equality with the port, NaN, and uniform rows, and prints
    the pattern. That second check makes the comparison non-vacuous.
- **Report:** prints `AT-3143 ran: …` with the shapes and picks.
- The two variants are also picked up automatically by AT-3129 through `variants()`. That costs nothing and adds
  nothing.

**AT-3144** (static) `report_and_handoff_rows`:
- **The report:** AT-3130's completeness covers the two variants, and `R5-STATIC.json` has the `load_order` block
  for all 14 cubins, the `precondition` fields, and one `e1_golden_sha256` per `port_rowptr_q4_*` row, equal to
  that row's `.cu` SHA-256.
- **The variants table:** `R5-HANDOFF.md` is parsed as markdown tables. In the variants table, a row is a line
  whose first cell is a backticked name. Its `.cu` and `.cubin` cells must be 16 lowercase hex characters equal to
  the first 16 characters of the JSON's full SHA-256, for both new rows and every existing row.
- **The load-order table:** its 14 rows must equal the JSON's `load_order` facts.
- **The text:** the precondition sentence and the "different spelling" sentence are present.

**AT-3145** (host-only, `r5_static` unit test) `index_forms_agree_inside_the_precondition`.
- **The model:** a CPU model of the port's index math (u32: `rbase = row·nv`, `vi`, `9·fb`, with the row clamp and
  the `act` and straddle conditions) and of the hoisted form (`(u64)rbase + vi`).
- **Shapes:**
  - for k ∈ {4096, 4608, 12288, 256·2^16}, the largest m with `m·nv ≤ 2^32`, and that m + 1 (exactly 2^32 ± 1 is
    unreachable: nv is a multiple of 9);
  - the engine's four Q4 shapes.
- **Enumeration:** rows {0, 1, m/2, m − 2, m − 1}, plus the first row where `row·nv + nv > 2^32`. For each, every
  executed `vi < nv` and every straddle `9·fb`.
- **Assertions:**
  - both forms are equal everywhere when `m·nv ≤ 2^32`;
  - for each `m + 1` shape, at least one executed index differs, which documents the limit;
  - the boundary `row·nv + vi` values `2^32 − 1`, `2^32` and `2^32 + 1` are crossed by the enumeration.
- Every hoisted-form index of every enumerated row is below `m·nv`, for both the in-bound and the `m + 1` shapes.
  This checks B.3.0's no-out-of-bounds statement (W-r5-1).
- **The model is tied to the kernel (W-r5-4):** the test asserts that the committed files contain the exact
  expressions the model copies.
  - `kernels/q4k_matvec_v32_lr{256_bd256,160_bd160}.cu` contain `const unsigned b8_rbase = (b6_row * b5_nv);`,
    `(b8_rbase + b13_vi)]`, `(b8_rbase + (9u * b17_fb))]`, `const unsigned b5_nv = (b4_bpr * 9u);` and the clamp
    `b6_row = (p0_m - 1u);`.
  - `variants/port_rowptr_q4_lr{256,160}.cu` contain `reinterpret_cast<const uint4*>(p2_w) + (unsigned long
    long)b8_rbase;`, `axc_ib0[b13_vi]` and `axc_ib0[(9u * b17_fb)]`.
- No GPU and no allocation of the shapes: index arithmetic only.

**Reserved for E1** (renumbered from r4's AT-3145 … 3149, because AT-3145 is used above; AT-3146 … 3149 stay unused):
- **AT-3150:** byte identity with the committed `port_rowptr_q4_*.cu`, by `e1_golden_sha256`.
- **AT-3151:** option off → today's goldens; the sidecar field.
- **AT-3152:** the rule's negative cases.
- **AT-3153:** the CLI.
- **AT-3154:** differential bit identity, plus the precondition or bound requirement of B.3.2.

Their text is written only after E1's open questions (B.3.2) are closed in E1's own design review.

**QA commands:** §8's lines as in CLAUDE.md, with `nvdisasm` on `PATH`; the full R5 line sets both gates. Plus
AT-3133's `git diff` line, and `cargo test -p axc-runtime-cuda --lib` for the `nvrtc.rs` test.

### B.7 Out of scope

- Any timing or speed claim here. The 8 % is the engine's exploratory measurement; L is a hypothesis.
- Any change on AT-3133's protected paths, E1 included. The one library change is B.5.3's allow-list entry in
  `axc-runtime-cuda`.
- Existing kernels and committed variants: unchanged.
- The Q6 row-pointer variant (B.4), and the Wide emitter option (B.2).
- The engine's pin does not move. The confirming session and adoption are the engine's, under its ruling 2.

### B.8 Estimate (M3)

| part | lines |
|---|---|
| `rowptr_transform` + `Source::Rowptr` + `build --rowptr` | about 80 |
| nvdisasm line-map parser, ELF attribute parser, classifier, `load_order` block | about 250–350 |
| report and JSON additions | about 100 |
| `nvrtc.rs` allow-list and its test | about 15 |
| tests AT-3140 … 3145 and fixtures | about 400–500 |
| hand-off rows and tables, CLAUDE.md and CHANGELOG lines | text |

Total: about 850–1,050 lines, one pipeline cycle.

### B.9 r7: corrections after implementation (design text only)

- **AT-3143(c)'s fill value.**
  - The invalid-K fill is PTX's canonical NaN, `0x7FFFFFFF`. The port's `axc_f16_bits_to_f32(32256u)` goes
    through `cvt.f32.f16`, which produces it.
  - r5 and r6 wrongly expected `0x7FC00000`.
  - The test asserts bit equality with the port, NaN, and uniform rows; it pins no particular payload.
- **An accepted Coder deviation (B.5.3).**
  - `nvdisasm`'s `-fun` option takes a function index, not a name.
  - So the tool disassembles the whole cubin with `--print-line-info` and filters to the entry's
    `.text.<entry>` section before reading offsets and line markers.
  - The join key (the instruction byte offset) and the fail-closed rules are unchanged.
- **B.5.2's wording.** "The four fast cubins are exactly the four lane-first" now reads "among the timed
  cubins". With the two `port_rowptr` rows there are six lane-first rows; those two are not yet timed.
