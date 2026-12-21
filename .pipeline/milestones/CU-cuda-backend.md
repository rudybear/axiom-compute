# CU — CUDA backend: one `.axc` source, SPIR-V or CUDA

**Status:** APPROVED (both design reviewers, r4 `fc3c4d7`), **revision r4.3**:
- r4.1 folded in eight non-blocking items (§17.4).
- r4.2 recorded the decisions from CU1a QA and code review (§17.5).
- r4.3 records the decisions from CU1b QA and code review (§17.6).
- r4.4 records two decisions from the CU1b fix re-review (§17.7).
- r4.5 records the decisions from CU2 QA and code review (§17.8).
- r4.6 revises the r4.5 delta (§8.4, §8.5, §0.5) after design review (§17.9).
- r4.7 is a narrow revision after the r4.6 review (§17.10), sent back for confirmation.

The CU1a coding contract is §0.1. The fix lists are: CU1a §0.2; CU1b §0.3, round 2 §0.4; **CU2 §0.5**.
- r1 (`1b8e68a`): optimistic APPROVE with 8 findings; pessimistic NEEDS_REVISION with 7 blocking findings and 19
  warnings.
- r2 (`cbc619b`): optimistic APPROVE with 8 findings; pessimistic NEEDS_REVISION with 2 blocking findings and 10
  warnings.
- r3 (`00ae633`): optimistic APPROVE with 4 findings; pessimistic NEEDS_REVISION with 1 blocking finding and 6
  warnings. r4 is a narrow revision (§17.3).

§17 maps every finding of both rounds to its resolution.
**Author:** Architect agent
**Date:** 2026-12-18
**Branch:** `feat/cuda-backend`
**AT range:** AT-3040 … AT-3119 (renumbered in r2; the highest AT in the tree before this milestone is AT-3037)
**Stages:** CU1a (codegen half, CI-testable) → CU1b (runtime half, workstation GPU) → CU2 (16-byte vector loads,
shuffle-by-lane and `@subgroup_size(32)` on both backends) → CU3 (Spark performance against the hand-written
CUDA kernels) → CU4 (`sqrt`/`inverse_sqrt`, independent of the others) → CU5 (tooling parity, f16 arithmetic) →
CU6 (CUDA graphs, dynamic shared memory). CU1a+CU1b form the first merge gate. Each later stage gets a short
design delta before coding.
**File location note:** the request named `.pipeline/designs/cuda_backend_r1.md`. This repo keeps milestone
designs in `.pipeline/milestones/<id>.md`, so the design lives here and carries its revision in the header.

---

## 0. Motivation, scope, non-scope

The LLM-engine project runs on a DGX Spark (GB10, aarch64, driver 580.196.07, CUDA 13.0). Two experiments there
decide this milestone's shape.

**E0, Vulkan** (`axiom-llm-engine/experiments/e0/REPORT.md`):
- best `.axc` streaming read 228 GB/s over real tensor sizes;
- best `.axc` Q4_K matvec 186.8 GB/s median;
- projection 35.7 tok/s, against llama.cpp CUDA at 44.8.

**E0-CUDA** (`experiments/e0_cuda/REPORT.md`, `mv.cu`, commit `d68695e`), hand-written CUDA on the same tensors
with the same oracle:
- All 253 weight tensors of one token are read by correct matvecs at 242.5 GB/s by the sum of per-class medians,
  and in 19.79 ms (236.1 GB/s) by one whole-token pass timed with events.
- That projects to 48.9–50.2 tok/s, against llama.cpp CUDA at 44.68.
- The plain **one-warp-per-row** design (the Vulkan design) **plateaus at 188.5 GB/s on CUDA too**.
- The winners are `q4_v32` (Q4_K, 250.1 GB/s at 12288×4096) and `q6_v14` (Q6_K, 242.6 GB/s at 4096×12288).
  They need two things:
  - (a) one load instruction per warp in which 32 (Q4_K) or 28 (Q6_K) lanes read neighbouring 16-byte vectors;
  - (b) warp shuffle from an arbitrary lane, to hand headers, scales and realigned bytes to the lanes that need
    them.

So a CUDA backend that emits only today's scalar language would land on the same plateau as Vulkan.
**16-byte vector loads and shuffle-by-lane are part of this milestone** (stage CU2), designed for both backends.
The performance acceptance (CU3) is stated against the hand-written kernels.

**In scope:**
- `axc compile --target cuda`, emitting self-contained CUDA C.
- A shared uniformity analysis: errors on CUDA, warnings on SPIR-V.
- A CUDA runtime crate, loaded at run time.
- `vload4`, `subgroup_shuffle`, `subgroup_shuffle_xor`, `@subgroup_size(32)` on both backends.
- `sqrt`, `inverse_sqrt`.
- Differential tests, and the Spark measurement against `mv.cu`.

**Not in scope:**
- Cooperative-matrix (tensor-core) kernels on CUDA. They stay on Vulkan; `--target cuda` rejects them
  (`CudaUnsupported::CooperativeMatrix`).
  *Correction to the original brief:* CUDA C does expose tensor cores, through the WMMA API (`nvcuda::wmma`
  in `mma.h`, which NVRTC would need an include path for) and through `mma.sync` / `wmma.*` PTX via inline
  assembly. Tensor cores are out of scope for this CUDA path anyway, by decision. A lowering would also be its
  own design: Vulkan's `VK_KHR_cooperative_matrix` and `VK_NV_cooperative_matrix2` have opaque layouts,
  device-enumerated M/N/K shapes and workgroup scope, which do not map onto WMMA fragments one to one.
- The CUDA↔Vulkan zero-copy path in `crates/axc-py` (M4.1), which is untouched (§7.6).
- A backend-neutral runtime facade (§7.5).
- The NVRTC-wheel CI job: a deferred follow-up (Q4 decision, §10).
- Editing `axiom-llm-engine` in any way, including its DESIGN.md rule 1, which the user rewords.

---

## 0.1 CU1a coding contract (the Coder's scope for the first stage)

This section is self-contained. The rest of the document is the reference it points into; where they appear to
differ for CU1a, this section wins and the discrepancy is a bug to report to the Architect, not to resolve in code.

**Goal.** `axc compile … --target cuda` emits self-contained CUDA C for every non-coopmat kernel, and a shared HIR
uniformity analysis plus a shared limits pass run on both targets. No GPU, no CUDA runtime, no NVRTC, and no change
to emitted SPIR-V. Specification: §2, §3 (all of it), §4, §5, §6, and the CU1a rows of §12.

**Files to create.**
- `crates/axc-hir/src/uniformity.rs`: `analyze_uniformity`, `SubgroupFacts`, `Uniformity`, `UniformityViolation`,
  `UniformitySite`, `NonUniformReason` (§3.3; the reason set includes every reason named in §4.1, including the r3
  loop-condition reasons). Rules: §4.1 in full (lattice, warp-index forms (a)–(d) with `k > 0`, `m > 0`,
  workgroup-index rule, `for` induction row, control level, loop caps, loop-condition rule, fixpoint).
- `crates/axc-hir/src/limits.rs`: `check_codegen_limits` (§3.1).
- `crates/axc-codegen-cuda/` (new crate, §3.2 deps): `Cargo.toml`, `src/{lib.rs,emit.rs,support.rs,prelude.rs,names.rs,meta.rs}`.
  `emit_cuda`, `check_cuda_support`, `CudaKernelArtifact`, `CudaCodegenOptions`, `CudaCodegenError`,
  `CudaUnsupported` (§3.3, §4.2); every S/S\* row of §6; §5 UB neutralisation; single shared arena; `axk_` mangling
  and `b/p/s/l<id>_` names; sidecar `schema_version` 1001.
- `crates/axc-codegen-cuda/tests/{golden.rs,golden/*.cu,support_negative.rs}`.
- `crates/axc-driver/tests/cuda_cli.rs` (CLI-subprocess ATs), `crates/axc-driver/tests/cuda_feature_guard.rs`
  (panic text exactly `AXC_ENABLE_CUDA_TESTS=1 but axc-driver was built without --features cuda`), and the
  fixtures under `crates/axc-driver/tests/fixtures/cuda/` that the CU1a ATs use (at least `cu_names.axc`,
  `cu_short_circuit.axc`, and the AT-3044/3046/3048/3049/3052/3053 sources).
- `examples/q4k_matvec_warp.axc` (§10 Fixtures; golden in AT-3041).

**Files to modify.**
- `Cargo.toml` (workspace): add `crates/axc-codegen-cuda` to `members` and `default-members`.
- `crates/axc-hir/src/lib.rs`: `pub mod uniformity; pub mod limits;` and re-exports.
- `crates/axc-driver/Cargo.toml`: depend on `axc-codegen-cuda`; add feature `cuda = []` (**empty in CU1a**; CU1b
  changes it to `["dep:axc-runtime-cuda"]`).
- `crates/axc-driver/src/{lib.rs,cli.rs,main.rs}`: `Target` and `--target` (§3.3, §3.4); the private `front_end()`
  refactor; `check_codegen_limits` and `analyze_uniformity` on both paths (errors on CUDA, `warning:` lines on
  SPIR-V, de-duplicated against `SubgroupOpInDivergentContext` as §3.3 says); `DebugChecksUnsupportedForTarget`.
- `crates/axc-codegen/src/body.rs`: **test module only**, the AT-3047 `classify` inventory test. No non-test
  change to `crates/axc-codegen`.
- `.github/workflows/ci.yml`: add `cargo clippy -p axc-driver --features cuda --all-targets -- -D warnings` next to
  the existing clippy step (`ci.yml:60`), and the AT-3055 step of §10 in the Lavapipe job.
- `CHANGELOG.md`: one entry.

**Out of scope for CU1a (do not touch).** `crates/axc-runtime-cuda` (CU1b), `crates/axc-runtime` (CU2),
`crates/axc-py`, `py/`, `cuda_differential.rs`, any CU2 language feature (`vload4`, shuffles, `@subgroup_size`),
`DESIGN.md`/`CLAUDE.md` (docs land with CU1b), and any file in `/home/rudybear/sources/axiom-llm-engine`.

**ATs it must pass.** AT-3040, AT-3041, AT-3042, AT-3043, AT-3044a–h, AT-3044i–m, AT-3044n–o (r4.2), AT-3045, AT-3046, AT-3047,
AT-3048, AT-3049, AT-3050, AT-3051, AT-3052, AT-3053, AT-3054, AT-3055 (§12, "CU1a" table). Each AT test function
carries its ID in its name (`at_3044i_…`) so QA can count them. Plus: every existing test still passes unmodified.

**Exact commands QA runs** (workstation, repo root; `SCR` is QA's scratch directory):
```
cargo build --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo clippy -p axc-driver --features cuda --all-targets -- -D warnings
cargo test --workspace --no-fail-fast 2>&1 | tee $SCR/cu1a_test.log
grep -oE 'at_30(4[0-9]|5[0-5])[a-z]?_[A-Za-z0-9_]+ \.\.\. ok' $SCR/cu1a_test.log | sort -u   # every CU1a AT listed
# AT-3055 (the §10 step, verbatim)
set +e; out=$(AXC_ENABLE_CUDA_TESTS=1 cargo test -p axc-driver --test cuda_feature_guard 2>&1); rc=$?; set -e
echo "$out"; test "$rc" -ne 0
grep -qF 'AXC_ENABLE_CUDA_TESTS=1 but axc-driver was built without --features cuda' <<<"$out"
grep -qE 'test result: FAILED\. 0 passed; 1 failed' <<<"$out"
# No regression on Lavapipe (existing GPU tests)
AXC_ENABLE_GPU_TESTS=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json \
    cargo test --workspace --no-fail-fast --lib --bins --tests -- --ignored
# SPIR-V byte-identity against the merge base, for EVERY example (r4.2: holes and --all included)
BASE=$(git merge-base main HEAD); git worktree add $SCR/base $BASE
(cd $SCR/base && cargo build --release -p axc-driver); cargo build --release -p axc-driver
python3 scripts/spirv_identity.py --base-axc $SCR/base/target/release/axc --new-axc target/release/axc \
    --examples $SCR/base/examples --new-examples examples --out $SCR/ident      # pass = exit 0, "N/N identical"
git diff --exit-code $BASE -- crates/axc-codegen/tests/golden   # SPIR-V goldens untouched
git worktree remove $SCR/base
```

`scripts/spirv_identity.py` (r4.2, new, created in the §0.2 fix round): for every `.axc` in `--examples`, it reads
each non-comment line matching `^\s*@strategy\s*\{`, takes the **first** value of every `name: ?[v, …]` hole
(de-duplicated by name), and runs both binaries with `compile <f> --all -o <dir>/<stem>.spv` plus one
`--strategy-value name=v` per hole. It compares exit codes, stderr (after replacing the input and output paths with fixed placeholders), and every
produced file (`.spv` and sidecars)
byte for byte, and prints `N/N identical` or each difference, exiting non-zero on any difference. An example that
fails on both sides with identical stderr counts as identical but is listed as `both-fail` so a reviewer can see
it; QA and the code reviewer found 0 such cases at 34292ee (56/56 and 66/66 identical).

**Exit.** All of the above clean, **and** a green pull-request CI run on the CU branch with its URL attached (§10
"Passes in CI"), whose log shows the CU1a AT names executing. Memory: no CU1a test allocates more than 1 GiB.

## 0.2 CU1a fix list for the Coder (r4.2; from QA and code review of `34292ee`)

Small, mechanical, CU1a-scoped. Nothing here changes the SPIR-V path's output. Each item names the AT that pins it.

1. **Workgroup-index rule:** require `X` to be a power of two in `block_index_form` (`uniformity.rs:645-658`, §4.1).
   Add AT-3044n.
2. **Facts independence test:** add AT-3044o (`SubgroupFacts { Some(16), true }` and `{ Some(32), false }` both
   reject; `{ Some(32), true }` accepts).
3. **AT-3052 f16 literal:** add `let a: f16 = 0.5;` to the `cu_f16` fixture and assert `axc_f16{0x3800u}`.
4. **AT-3045 for 3044l:** a CLI test that `--target spirv` prints the uniformity warning before the
   `return inside a loop` error (exit 1). Drop 3044l from the "compiles for SPIR-V" set.
5. **`uses_warp_collectives`:** false for a kernel whose only subgroup op is `subgroup_elect` (§3.3 comment). Add a
   unit assertion.
6. **Readable `NonUniform` message:** implement `Display` for `NonUniformReason` with one prose sentence per reason
   (for example `InShortCircuitRhs` → "inside the right-hand side of `and`/`or`, which only some lanes evaluate").
   Use it in `support.rs:26` and `uniformity.rs` `Display`. Tests match on the prose for at least AT-3044c and 3044i.
7. **Emitter lookup fallbacks → `CudaCodegenError::Internal`:** the `"unbound"` name (`emit.rs:350`), the `init.ty`
   type fallback (`:369`), and the `map_or(0, …)` sites (`:138`, `:146`). No behaviour change on valid HIR.
8. **Output atomicity (`.cu` + sidecar, `--all`):** write every output to a temporary file in the destination
   directory (`<name>.tmp.<pid>`), then rename each into place only after all writes succeed. On any I/O error,
   delete every temporary file and every file already renamed in this run, and exit 1. The SPIR-V path is not
   changed in CU1a. Test: `-o /dev/null` style failure on the sidecar leaves no `.cu` behind (use a read-only
   temp directory for the sidecar's target).
9. **`scripts/spirv_identity.py`:** create it as §0.1 specifies, and use it in the §0.1 QA commands. Not run in CI.
10. **Optional, if trivial:** add `BodyCodegenError::Subgroup(_)` to the sample table in
    `at_3047_classify_covers_every_body_codegen_error`. Add a `// ---- kernel ----` marker line before the kernel
    signature in emitted CUDA, which regenerates the goldens with `AXC_UPDATE_GOLDENS=1`. Print `@strict` and the
    preconditions in the banner (§6).

Not for the Coder:
- The emitted-CUDA compile check belongs to CU1b's AT-3057.
- The shuffle forms are AT-3094 and AT-3095 in CU2.
- The green pull-request CI URL is the orchestrator's job.

QA re-runs the §0.1 commands, plus the specific tests of items 1–8.

## 0.3 CU1b fix list for the Coder (r4.3; from QA and code review of `af1cf60`)

These are the required fixes, in order. Item 1 is the only one allowed to change SPIR-V bytes, together with item
2's single example.

1. **B1, signed `%` on SPIR-V.** Change `axc-codegen/src/body.rs` `BinOp::Rem` signed arm to the §5.1 r4.3
   lowering: `OpSDiv`/`OpIMul`/`OpISub`, with `OpSelect` guarding a non-literal divisor, and constant 0 for
   literal 0 and literal −1. Never emit `OpSRem`.
   - **Identity exception, enumerated.** Add `scripts/spirv_identity_exceptions.txt`, with one line per expected
     change: `<example> <reason>`, where the reason is `signed-rem (B1)` or `shared_reduce fix (W2)`. Give
     `spirv_identity.py` an `--expect-changed FILE` option. It passes only if the changed set equals the file's
     set exactly; an unexpected change and an expected-but-unchanged example both fail.
   - Re-bless only the SPIR-V goldens (`crates/axc-codegen/tests/golden`) of kernels that use signed `%`. The
     commit message lists each one with "B1: OpSRem is poison for negative operands in the Vulkan environment".
     QA checks that every re-blessed golden's source contains a signed `%`.
   - **Tests:**
     - Remove the skips at `cuda_differential.rs:342-356` and `:392`. AT-3063 `cu_int_ops`/`int_ops64` then
       compare negative-operand `%` on CUDA and NVIDIA Vulkan, including `x % 0` → 0 and `MIN % −1` → 0.
     - Add **AT-3063b**, a Lavapipe CI test (`AXC_ENABLE_GPU_TESTS`, existing Lavapipe job) that dispatches a
       signed-`%` kernel over 64 (x, y) pairs with negative operands, `y = 0` and `MIN % −1`, and compares
       against a CPU model of truncated remainder with the §5.1 zero cases.
     - Add a SPIR-V unit test: no `OpSRem` in any module emitted from a source with signed `%`.
   - Delete every "NVIDIA OpSRem defect" claim: in comments, test names and CHANGELOG. Add a **Fixed** CHANGELOG
     entry: "signed `%` on SPIR-V emitted OpSRem, poison for negative operands under Vulkan; now lowered via
     OpSDiv".
2. **W2, `examples/shared_reduce.axc` is out of bounds and racy.** Rewrite each tree step as
   `if lid < S { tile[lid] = tile[lid] + tile[lid + S]; }`, with S = 128 and then 64. Keep the barriers outside
   the `if`. The output stays `tile[0]`, which now equals the sum of `input[i]` for i ≡ 0 (mod 64), that is
   i ∈ {0, 64, 128, 192}.
   - Update AT-1606 (`dispatch_shared_m32.rs:302-345`) to that oracle.
   - Keep `cu_shared_reduce.axc` as the AT-3065 fixture; the in-bounds substitution is signed off. Then also
     run the fixed example in AT-3065.
   - The example's SPIR-V change is the second enumerated identity exception.
3. **W1, the `while` loop that crashes the driver.** Keep the CUDA-only case. Add a Vulkan-and-CUDA differential
   case with a data-dependent `while` that does not trigger the driver bug, for example
   `while k > 0u32 { acc = acc + 1u32; k = k - 1u32; }` with `k = x[g] & 7u32`. Correct the descriptions at
   `cu_control.axc:3`, `cuda_differential.rs:729` and in CHANGELOG to "NVIDIA driver bug in the induction-sum
   loop shape (§14 risk 11)". Remove the redundant manual gate block in the CUDA-only test.
4. **B2, the kernel keepalive.** In `stream.rs`, replace `last_bound` with Arc identity de-duplication against
   the pending list, as §7.3 now says. Add **AT-3073b**:
   - two different kernels, launched alternately on one stream;
   - drop each `BoundKernel` and `CudaKernel` after its launch, before `submit_and_wait`;
   - no fault, correct results, and `pending_kernels` holds two entries (test accessor).
5. **W6:** the `wait`/`read` fallback to `cuStreamSynchronize`, and leak-on-failure (§7.3).
6. **W4:** remove the thread-local current-context cache (§7.1).
7. **W5:** `bind()` checks that every buffer belongs to the kernel's device, and returns `InvalidArgument`
   otherwise. Unit test with two contexts on device 0 and a fake device id, or skip if the box has one GPU but
   test the check function directly.
8. **W7:** `elapsed_ns` returns `CudaError::InvalidArgument` for a negative interval instead of 0.
9. **W8:** `dispatch_once` uses checked arithmetic, and an overflow is `AllocationCapExceeded`. Unit test with
   `output_sizes = [2^63, 2^63]`.
10. **W9:**
    - `Drop` paths record poisoning when `cuStreamSynchronize` or `cuMemFree` returns a sticky error.
    - AT-3074 adds a `CudaContext` created **after** the fault, which must get `ContextPoisoned`.
11. **W3, the idle check fails open.** Under `IdlePolicy::Require`:
    - an unavailable utilisation reading is **not** idle. The result is `IdleCheckUnavailable`, never 0 %.
    - NVML also queries `nvmlDeviceGetGraphicsRunningProcesses`, so Vulkan compute in another process counts.
12. **W10:** add `VulkanContext::vendor_id() -> u32` (a read accessor in `axc-runtime`, no other change). The
    differential gate checks `vendor_id() == 0x10DE` and subgroup size 32, as §10 says, not the device name.
13. **W11:** `at_3070_float_ops` computes real expected values for the f64 slots 4–7 and stops stripping them.
14. **W12 and the optimistic CI note:**
    - Move the CUDA steps out of the `continue-on-error` `pytorch-interop` job into a new `cuda` job with the
      same runner guard (`vars.NVIDIA_RUNNER_ONLINE` plus the same-repo check) and no `continue-on-error`.
    - The job runs the §10 commands, including the `compute-sanitizer` AT-3069 step and the
      `--skip at_3002` driver run. It stays inert until a runner is online.
15. **W13 and the optimistic `AXC_CUDA_DEVICE_INDEX` note:**
    - The gate variables accept unset or `1`. Any other value **fails** the test with "set to 1 or unset".
    - An unparsable `AXC_CUDA_DEVICE_INDEX` makes `CudaContext::new` return `InvalidArgument`.
16. **F2:** the AT-3069 kernel stores the loaded value into the output on the guarded path, as
    `y[i] = x[i] > 0.0 ? x[i] : 0.0` under the `and`, so an unconditionally hoisted out-of-bounds load is
    observable by the sanitizer.
17. **F3:** wherever a differential test skips cases, it asserts a minimum number of compared slots. That number
    is written in the test, with each skipped class stated. After item 1 only the CUDA-only signed `/` rows remain.
18. **F1, docs.** CLAUDE.md gets:
    - the `--target cuda` feature line;
    - a "CUDA test execution" block listing `AXC_ENABLE_CUDA_TESTS`, `AXC_CUDA_DEVICE_INDEX`,
      `AXC_CUDA_DRIVER_LIB` and `AXC_NVRTC_LIB`, the `--features cuda` requirement, and the §10 QA commands;
    - a "known driver issue" line pointing to §14 risk 11.

    DESIGN.md gets the CUDA target in the architecture diagram, and the MIR mention is corrected: typed HIR is the
    branch point and there is no MIR crate.
19. **Small cleanups:**
    - one-line SAFETY comments on every `unsafe impl Send/Sync`;
    - remove the `AXC_DIFF_DEBUG` blocks;
    - use `BlockExceedsDeviceLimit` for workgroup-size errors (`module.rs:114, 153`) and keep
      `GridExceedsDeviceLimit` for grids (`stream.rs:182`);
    - make the cubin-cache temporary name unique per pid, thread and counter (`cache.rs:85`).

**Backlog, not in CU1b:**
- **W14, a multi-thread stress test.** There is no known defect, and AT-3068 and AT-3075 cover the contract. A
  stress test belongs with CU6's graph and launch work.
- **One wait for all reads in `dispatch_once`.** This is only a performance item; the function is test-only.
- **Signed `/` by 0 and `MIN / −1` on SPIR-V.** These are undefined there and defined on CUDA (§5.1).

**QA for the fix round:**
- the §10 commands, with `--skip at_3002`;
- `scripts/spirv_identity.py --expect-changed scripts/spirv_identity_exceptions.txt`, which must show exactly
  the listed examples changed;
- the Lavapipe `--ignored` run (AT-3063b, AT-1606);
- the specific tests of items 1–17.

## 0.4 CU1b fix list, round 2 (r4.4; from the re-review of `9bd5c7f`)

R2-B1 is a code bug: the narrow signed-`%` constants are not sign-extended. It went to the Coder directly and is
listed here only so the record is complete.

1. **R2-W1, the idle rule.** Implement the §7.1 r4.4 rule. The verdict comes from a pure
   `evaluate_idle(&IdleSamples) -> IdleVerdict`. Unit tests with injected readings must show:
   - graphics pids present with all samples at 0 % → idle;
   - graphics pids present with one sample at 3 % → busy;
   - one foreign compute pid with 0 % → busy;
   - one sample missing → `IdleCheckUnavailable`;
   - NVML unavailable → `IdleCheckUnavailable`;
   - our own pid in the compute list → ignored;
   - exactly 2 % → idle.

   `IdleReport` gains `graphics_pids` and `util_samples`.
2. **R2-W3:** add the §7.3 leak consequences to the doc comments of `leak_pending` and `read`. No behaviour change.
3. **R2-W2:** the CUDA-only class for signed `/` shrinks to `y == 0`, and to `x == MIN && y == −1`. Other `/ −1`
   rows (for example `7 / −1`, `MAX / −1`, `−1 / −1`) are compared on Vulkan in `int_ops` and `int_ops64`, and the
   minimum compared-slot counts (§0.3 item 17) are raised to match.
4. **R2-W4:** the CI AT-3069 step prints the sanitizer output before failing:
   `out=$(… 2>&1) || { echo "$out"; exit 1; }`, then `echo "$out"` and the existing greps.
5. **R2-W5, decided now.** One helper, `gpu_tests_enabled()`, used by AT-3063b **and** every existing
   `AXC_ENABLE_GPU_TESTS` test:
   - unset → skip;
   - `1` → run;
   - any other value → fail with "set to 1 or unset".

   This matches §0.3 item 15 for the CUDA gates. It is a mechanical change across the existing GPU tests, done
   with one shared helper in `crates/axc-driver/tests/common_helpers.rs` and the runtime crate's test common
   module. QA checks with `grep` that no `== Ok("1")` gate on that variable remains.

QA re-runs the §0.3 QA list plus the item 1 unit tests.

## 0.5 CU2 fix list for the Coder (r4.5; from QA and code review of `f7ba5a8`)

**Implementation order (r4.6).** Each item is a separate commit in this order, so that every check runs against
a known base:

2 → 3 → 1 → 4 → 5 → 6 → 9 → 15 → 8 → 10–14 → 16.

Each test lands in the commit that makes it passable (r4.7): the NVIDIA all-invalid test (`?[48, 80]`) is part of
item 1, not item 3.

- Item 2 (B2) **must be its own commit**, built and identity-checked before any port edit.
- Item 3 comes before item 1, because item 1's test needs per-variant invalid.
- Item 5 comes before item 6, because the ports use folding.

**Blocking:**

1. **B1, the subgroup-size shape check is skipped when the workgroup has holes.**
   - `resolve_single_variant` re-runs `validate_workgroup_dims` and the §8.3 shape check on the resolved
     workgroup (§8.4 ordering). A failure is `EnumerateError::SubgroupSizeWorkgroupShape { x, y, z }`, which has
     no span. The variant becomes invalid (item 3).
   - The textual path already checks in `lower.rs`.
   - In the runtime, `scan_kernel_requirements` records the full `LocalSize (x, y, z)` (W6).
     `check_kernel_requirements` returns `WorkgroupShapeIncompatibleWithRequiredSubgroupSize { x, y, z, required }`
     when a size is required and `!(y == 1 && z == 1 && x % required == 0)`. The condition is written that way, not
     as a product, which could wrap. The check runs before any pipeline is created, so raw `prepare_kernel` is
     covered too. The probe uses the recorded shape.
   - Tests:
     - an `axc optimize` subprocess on a `@subgroup_size(32)` kernel with `?workgroup_x: ?[48, 64]`: the report
       marks 48 invalid with text containing `SubgroupSizeWorkgroupShape`, and 64 is measured and written;
     - the same through an MCP `grid_search` subprocess. MCP reaches the shape check through `lower.rs` on the
       textual path, not through `resolve_single_variant` (r4.7);
     - unit tests of `check_kernel_requirements` with `LocalSize (48,1,1)`, `(64,2,1)` and `(64,3,2863311531)`;
     - (r4.7, moved here from item 3, because the variants only become invalid once this item's shape check
       exists) **all-invalid**: a `@subgroup_size(32)` kernel with `?workgroup_x: ?[48, 80]` on NVIDIA. The CLI
       exits 1 and leaves the output directory empty; MCP `grid_search` returns a JSON-RPC error and no winner.
2. **B2, the GLSL extension names declared as SPIR-V extensions.** The emitter declares
   `SPV_KHR_shader_subgroup_basic`, `_vote`, `_arithmetic` and `_ballot` (`emit.rs:497-511`). These are the GLSL
   extensions `GL_KHR_shader_subgroup_*`, not SPIR-V extensions: none of them is in the SPIR-V grammar or in
   `vk.xml`'s `spirvextensions`, and the validation layer reports `VUID-VkShaderModuleCreateInfo-pCode-08741`. The
   `GroupNonUniform*` capabilities are core in SPIR-V 1.3. The bug predates CU2.
   - Delete the four `b.extension(...)` calls. Invert the unit tests at `emit.rs:1894-1935` to assert **zero**
     `OpExtension` in subgroup-only modules. Coopmat extensions are unaffected.
   - Re-bless the affected SPIR-V goldens, with the reason in the commit message.
   - **Identity exceptions** (`scripts/spirv_identity_exceptions.txt`):
     - **Class `subgroup-ext (B2)`**: every example whose only change is B2. `spirv_identity.py` checks each one
       **structurally against a build of the B2 commit's parent**. It parses both word streams and removes from
       the base every opcode-10 (`OpExtension`) instruction whose **decoded, NUL-terminated literal equals**, by
       exact string comparison and not by prefix, one of the four names. The remainder must equal the new module
       word for word, header and id bound included. This is exact because `OpExtension` has no result id.
     - **Class `port-rewrite (W3/W4)`**: `examples/q4k_matvec_v32.axc` and `examples/q6k_matvec_v14.axc`. They
       change for B2, for §8.4 (new holes LR/TPB, folded forms) and for §8.5 (guards), and their hole names
       differ between base and new, so their bytes are **not** compared. Instead they are verified by AT-3089,
       AT-3090 and AT-3090b and by AT-3091's warning rule. The script lists them as `port-rewrite: not
       byte-compared`.
     - The existing classes from §0.3 stay.
     - `--expect-changed` still requires the changed set to equal the union of the listed sets exactly.
     - **An example belongs to exactly one class** (r4.7). The script rejects an exceptions file that lists an
       example twice. If a future change ever needs two classes for one example, it gets its own named class
       whose verification is stated, and the B2 structural check is not applied to it in the merge-base run.
       Today there is no overlap: `scalar_demo.axc` and `shared_reduce.axc` use no subgroup ops, and the ports
       are only in `port-rewrite`.
   - AT-3087f and AT-3087g run on a kernel that uses `subgroup_shuffle` and `subgroup_reduce_add`, with zero
     validation errors. The same test also asserts that a word scan of the module finds zero `OpExtension`
     instructions.
3. **W1/N2 and CRITICAL-3, per-variant validity and no fallback winner.**
   - **"Valid" is defined precisely, in the code's order** (r4.7: correctness runs before timing, as
     `grid_search.rs:216-230` does). A variant is valid iff all of these hold:
     1. hole resolution succeeds (`resolve_single_variant` on the CLI, or substitution plus lowering on MCP),
        including the item 1 checks and §8.4 folding;
     2. codegen succeeds;
     3. `prepare_kernel` succeeds (requirements, probe, pipeline);
     4. when a correctness check is configured, the output passes it;
     5. every timed dispatch completes.

     Any failure marks the variant invalid with a `VariantStatus` enum value, not a string prefix:
     `Resolve(e)`, `Codegen(e)`, `Requirements(e)`, `Bench(e)` or `Correctness(e)`. The search then continues.
   - **The R3 fallback is removed.** At present, when no variant succeeded, `grid_search.rs:253-270` returns
     ordinal 0–3 as the winner, and MCP `grid_search.rs:373-376` picks the first ranked entry. r4.6 changes both:
     - with no valid variant, `grid_search` returns `Err(GridSearchError::NoValidVariants { statuses })`;
     - `axc optimize` writes **no artifact** (no `.spv`, no strategy sidecar), prints every variant's status on
       stderr, and exits non-zero (exit code 1);
     - MCP `grid_search` returns a JSON-RPC error whose `data` lists the statuses.
     - Existing tests that expected a fallback winner are rewritten to expect `NoValidVariants`. QA greps for
       `fallback_used` to find them.
     - The `fallback_used` field is removed from the result types.
   - **VariantsDiverge (r4.7: evaluated after all statuses are known).** At present `correctness_fn` seeds the
     differential reference while it runs. r4.7 changes this:
     - each variant's correctness output is **recorded**;
     - the divergence decision is computed **after the loop**, over the variants whose final status is valid,
       with the first valid variant as the reference;
     - a variant that passes correctness and then fails a timed run (step 5) is therefore not in the comparison.

     The ordinal mapping (`optimize.rs:427`) is built from `VariantStatus`, not from string prefixes. A test puts
     an invalid variant before two valid ones and checks that a divergence report names the right ordinals.
   - **Public API change (r4.7):**
     - `GridSearchError::NoValidVariants { statuses: Vec<(u64, VariantStatus)> }` **replaces**
       `NoSuccessfulVariants`; there is no second error;
     - `GridSearchResult.fallback_used` is removed, and `BenchOutcome::Failed(String)` becomes part of
       `VariantStatus::Bench`;
     - the MCP `grid_search` result JSON drops `fallback_used`, and its error case returns a JSON-RPC error with
       `data.statuses`;
     - documented in the CHANGELOG (**Changed**) and in the MCP tool description.

     `VariantStatus`'s `Display` names its variant: `Resolve: …`, `Codegen: …`, `Requirements: …`,
     `Correctness: …`, `Bench: …`.
   - **Tests to rewrite against the old behaviour:**
     - `axc-optimize/src/enumerator.rs`: AT-1019 and AT-1020, and the `KernelAnnotations` constructors at :176,
       :341, :603 and :708;
     - `axc-optimize/src/grid_search.rs`: AT-1022 to AT-1026, where AT-1024 (`fallback_when_all_bench_fail`)
       becomes a `NoValidVariants` test, and the constructors at :303 and :333;
     - the constructors in `axc-codegen/src/emit.rs:1248`, `axc-driver/src/optimize.rs:228` and
       `axc-hir/src/lower.rs:388`, which gain `workgroup_exprs`. The struct is defined at `hir.rs:89`.

     AT-1027 to AT-1030 (`optimize.rs`) test argument parsing and the sidecar path, and are not affected.
   - Device-level failures, such as `SubgroupSizeMismatch` on Lavapipe, make every variant invalid. The run
     therefore exits non-zero, which is AT-3087's `axc optimize` leg.
   - Tests in this item's commit, using triggers that already exist at this point:
     - all-invalid on Lavapipe: a `@subgroup_size(32)` kernel through `axc optimize` and MCP `grid_search`.
       Every variant is `Requirements(SubgroupSizeMismatch)`; the CLI exits 1 and writes nothing; MCP returns a
       JSON-RPC error;
     - the divergence-mapping test above;
     - the rewritten AT-1024.

     The NVIDIA all-invalid and mixed tests land with item 1.
4. **W2, CUDA accepts a vector buffer length that Vulkan rejects.** CUDA `dispatch_once` checks the
   caller-supplied lengths of `vector_buffers` (a multiple of 16) **before** rounding allocations. A 20-byte
   `vload4` input is then `VectorBindingLengthNotMultipleOf16` on CUDA as well as on Vulkan. Add a test.
5. **W3, the port holes can be set inconsistently.**
   - Implement §8.4 in full: the AST node, `fold_const_expr`, both sites, the HIR-level path in
     `resolve_single_variant`, and the ordering.
   - Rewrite both ports to use only the holes LR and TPB, with step `?lr / 32` and `@workgroup(?lr * ?tpb, 1, 1)`.
   - Tests: the §8.4 test list, including the measured, checked and written equality through `axc optimize` and
     MCP; and the ports at every `picks_x32` geometry through `axc compile --strategy-value`.
6. **W4, wrong K or M runs silently.** Add the §8.5 guards (M = 0 and K) to both ports, and `check_q4_k` next to
   `check_q6_row_alignment`, both called from the CU3 harness entry.
   - **AT-3090b, revised in r4.6.** Run on CUDA and on NVIDIA Vulkan (the ports carry `@subgroup_size(32)`, so
     they do not run on Lavapipe). On Lavapipe, AT-3090b's leg is a **compile-and-`spirv-val`-only** check of the
     guarded ports; it is not conditional, and it must pass. The cases:
     - q4 at **K = 4224** (16.5 × 256, invalid): every live row is NaN, checked with `is_nan`, not a bit
       pattern, because the NaN payload may be canonicalised;
     - q4 at K = 4352 (17 × 256, valid): **positive control**, no NaN, matches the oracle within §9;
     - q6 at **K = 2304** (invalid): all-NaN;
     - q6 at K = 4096 (valid): positive control, matches the oracle;
     - **partial last workgroup:** M = 1001 with TPB = 2 and an invalid K. `y` is allocated with a 256-byte
       canary tail filled with a sentinel; the canary must be untouched and rows 0–1000 must be NaN;
     - **M = 0 (r4.7, so the guard is actually reached):** the grid normally computed as ceil(M·LR / wg) would be 0
       workgroups, which is a no-op on Vulkan and rejected by CUDA's `Stream::dispatch` (`stream.rs:202`). So the
       test **dispatches exactly 1 workgroup explicitly**, with `m = 0` and a valid K (4352 for q4, 4096 for q6).
       `w`, `x` and `y` have minimal **non-zero** allocations: one block row of `w`, K floats of `x`, and `y` of
       just the 256-byte canary, so no allocation of zero bytes happens on either runtime. Asserts:
       - the dispatch completes without error on CUDA and on NVIDIA Vulkan;
       - the canary is untouched;
       - CUDA runs under `compute-sanitizer --tool memcheck` with 0 errors. Without the guard, `row = m - 1` wraps
         and the loads go out of bounds, so the test can fail;
     - host checks: `check_q4_k(4224)` and `check_q6_row_alignment(2304)` return their typed errors in the
       harness path.
7. **W6:** covered by item 1.
8. **W7, a test knob in production.** `AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL` is honoured only when
   `cfg!(debug_assertions)`. AT-3087f's positive control uses debug binaries, as `cargo test` builds them. When
   the variable is active, a `tracing::warn!` names it. Release builds ignore it.
9. **W9, out-of-range literal lanes.**
   - On CUDA, a literal `subgroup_shuffle` lane or `subgroup_shuffle_xor` mask ≥ 32 is
     `CudaUnsupported::ShuffleLaneOutOfRange`.
   - On SPIR-V it is a `HirError` under `@subgroup_size(32)`, and a `warning:` otherwise, because the device may
     have 64 lanes.
   - Negative tests on both targets, with boundary values: lane and mask 31 are accepted, and 32 is rejected or
     warned as above (r4.6).
10. **N3:** AT-3087d goes through `prepare_kernel_checked_meta`, using a stripped-marker module plus its
    schema-5 sidecar on Lavapipe. It expects `MetadataSpirvMismatch` before the size check.
11. **N4:** trim the filler words in the `DispatchError` messages, and make `at_801` check the variant name
    instead of keywords.
12. **N5:** fix the stale schema comments in `metadata.rs`: versions 1–5 accepted, and what `supported` reports.
13. **N6:** add legends to the ports' bodies:
    - Q4_K header word layout;
    - `first`, `strad` and `src`;
    - the `jj`/`lp`/`xi` index math;
    - the q6 `win` realignment.
14. **N7:** CLAUDE.md notes that `AXC_TRACE_PIPELINE` also prints the probe's pipelines.
15. **N8:** move `vload4` from the parser's name special case into a **separate** reserved-name list,
    `is_reserved_vload_builtin` in `axc-lexer`. It is **not** appended to the subgroup reserved list, whose callers
    dispatch subgroup builtins. Tests: binding `vload4` as an identifier is an error, and
    `let x: u32 = vload4(...)` is still an error, because `vload4` is a statement.
16. **Flaky Lavapipe run.** On the reviewer's first run, 5 of 7 tests failed at `lavapipe_subgroup.rs:43` and
    `:214`, and 5 reruns passed. Look for a race:
    - fixture reads or temp paths shared between tests;
    - the context or probe cache under parallel tests.

    Run the file 20 times with the default thread count, and 20 times with `--test-threads=1`. If a cause is
    found, fix it and record it. If nothing reproduces, record the 40 runs and add a per-test unique temp
    directory anyway.

**Backlog:**
- **W8:** axc-py should reuse one `VulkanContext` instead of one per compile (§14 risk 12).
- **W5:** the size marker can be stripped (§14 risk 13). CU3 must not strip the modules it ships.

**AT wording amended in r4.5** (no code change beyond what is listed above):
- AT-3091: allows exactly one `WorkgroupExceedsPortableFloor` warning when workgroup > 128, and no other warning.
  `@subgroup_size(32)` does **not** suppress it, because 128 is Vulkan's portable minimum for
  `maxComputeWorkGroupInvocations`, and requiring 32-lane subgroups says nothing about that limit.
- AT-3076c: `ptr_read_u8_zext` needs a `u8` buffer and `vload4` cannot take one, so that arm is unreachable. The AT
  covers `coopmat_load` and `--debug`, and the typecheck arm stays as defence in depth.
- AT-3087b: there is no `axc optimize` leg for the 20-byte case. `optimize` sizes its own buffers from the problem
  size, so it cannot be given a 20-byte binding. The `dispatch`, `dispatch_handle`, `upload_resident` and MCP legs
  remain. The `dispatch_zero_copy` length check remains **untested by design**: it needs a torch tensor, and code
  review is its coverage.
- AT-3087f: runs through `axc optimize` (as built), not `axc bench`, on the shuffle-and-reduce kernel of item 2.
- §8.5 replaces r3's `@precondition(K % 2048)`.
- (r4.6) §8.5 no longer claims coverage through `axc optimize` or MCP `grid_search`: the ports cannot load there
  (§8.4).
- §16 names the file `kernel_requirements.rs`.

**QA for the fix round:**
- the §0.3 QA list;
- `spirv_identity.py --expect-changed` with the structural B2 check against the B2 commit's parent, and the full
  run against the merge base with all classes;
- the B1, W1, W3, W4 and W9 tests;
- AT-3087f/g on the subgroup kernel;
- the 40-run Lavapipe loop.

## 1. Facts this design rests on (checked, with paths)

| Claim | Evidence |
|---|---|
| There is no MIR crate. The pipeline is lexer → parser → typed HIR → SPIR-V codegen. `@strategy` holes are substituted textually before lexing. | Workspace members in `Cargo.toml`. `axc_driver::substitute_strategy_holes` (`crates/axc-driver/src/lib.rs:489`). Codegen backstops at `crates/axc-codegen/src/emit.rs:81-133`. CLAUDE.md's diagram shows a MIR that was never built. |
| Codegen consumes one-kernel `HirModule`s; the driver splits multi-kernel files upstream. | `CodegenError::TooManyKernelsInM0`; `compile_source_with_meta_kernel` (`lib.rs:146-258`). |
| The complete typed HIR node set the emitter must cover. | `crates/axc-hir/src/expr.rs:95-247` has 18 `HirExprKind` variants. `expr.rs:299-418` has 15 `HirStmt` variants. Plus `KernelBody::Empty`. The optimistic reviewer independently confirmed both counts. |
| Builtins that exist today. | **Subgroup**: `subgroup_invocation_id, subgroup_size, subgroup_elect, subgroup_reduce_{add,min,max}` (i32/u32/f32/f64), `subgroup_broadcast_first` (also bool), `subgroup_all, subgroup_any` (`axc-hir/src/subgroup.rs:15-62`; `typecheck.rs:3222-3260`). **Barrier**: `workgroup_barrier` only. **Ext-inst**: `exp, floor, round` (RoundEven), `abs, fmin, fmax` (`ext_inst.rs:30-79`). **Casts**: 10 (`cast.rs:65-116`). **Byte/f16**: 6 (`q4_0.rs:28-101`). **Bitwise**: `band bor bxor bnot shl shr lshr` (`typecheck.rs:4812-4818`); the shift amount has the value's type. |
| Not in the language: atomics (outside the `--debug` lowering), `sqrt`, shuffle, vector loads, tuples or vector types. | `grep atomic` over `crates/axc-hir/src` finds nothing; `crates/axc-codegen/src/debug_checks.rs`. |
| `and` / `or` / `not` are keywords; `&&` is not lexed. | `crates/axc-lexer/src/token.rs:251-253`. |
| Accepted parameter and element types. Scalar params: i32, u32, i64, u64, f16, f32, f64. **`bool` params are rejected** (`HirError::UnsupportedParamType`). Buffer elements: i8, u8, i32, u32, i64, u64, f16, f32, f64. f16 scalar arithmetic compiles. | `crates/axc-hir/src/lower.rs` ~720-780 (`TypeRef::F16 => Scalar(F16)`, `TypeRef::Bool => UnsupportedParamType`, `lower_scalar_type_ref`). The f16 and u64 probe compiled with `target/release/axc`. |
| `ShortCircuit` gives the right-hand side its own block; HIR does not treat it as divergent. `g < n and subgroup_all(x[g] > 0.0)` compiles with exit 0 and **no warning**. | `body.rs:2299-2360`. I re-ran the reviewer's `sc.axc` myself. |
| **HIR rejects a barrier only inside `if`/`else` (`conditional_depth`), not inside `while` or `for`.** `examples/two_pass_reduce.axc:58-63` has `workgroup_barrier()` inside `while stride > 0u32`, and it compiles. Collectives inside `if`/`while` only warn (`SubgroupOpInDivergentContext`); `for` bodies count as uniform. | `typecheck.rs:3127-3135` (the comment says so), `typecheck.rs:1960-1977, 2183-2187, 3163-3190`. |
| The only codegen-level rejection that a well-typed, non-coopmat program can reach is `BodyCodegenError::ReturnInsideLoopDeferred`. The other `BodyCodegenError` variants are coopmat-loop restrictions (moot, since CUDA rejects coopmat) or internal-invariant `UnexpectedHir`/`Rspirv`. | `body.rs:110-160`; the `UnexpectedHir("…")` inventory (all "HIR should have caught this"-class). The reviewer's `br.axc` fails SPIR-V codegen with this error; I re-ran it. |
| Float `!=` is ordered (`OpFOrdNotEqual`). `shr`/`lshr` are arithmetic/logical. No `NoContraction`, `NoSignedWrap`, robust buffer access or denorm modes. Barrier semantics are `0x108` (`AcquireRelease|WorkgroupMemory`, no `UniformMemory`). | `body.rs:760, 2236, 2187-2211, 2395-2433`; `subgroup.rs:31, 300`. |
| `for range`: u32 induction, `end` evaluated once, constant step. | `control_flow.rs:43-74`; `body.rs:1360-1489`. |
| Local arrays: Function storage, no initializer, ≤ 4096 B. Shared memory: ≤ 65536 B total. | `codegen/src/local.rs:11`; `hir/src/local.rs:27`; `hir/src/shared.rs:30`. |
| Push constants: std430, ≤ 128 B, with slots carrying `offset` and `position`. | `crates/axc-hir/src/param.rs:92-128`. |
| The Vulkan sidecar loader accepts schema {1,2,3,4}. The current version is 4. `debug_checks` is skip-serialized when `None`. | `crates/axc-runtime/src/metadata.rs:193-205, 270-278`. |
| The Vulkan runtime already reads `subgroup_size` from `VkPhysicalDeviceVulkan11Properties` and has a `preflight_kernel_support` with a `subgroup_size != 32` guard for coopmat. | `crates/axc-runtime/src/context.rs:443-449, 1555-1640`. |
| `@equiv_fp_tol` is not an annotation. Tolerances are `TolerancePolicy::{BitExact, Ulp, Relative}`. `max_rel_diff_combined(gpu, ref, abs_scale)` and `q4km_abs_dot_scale` / `q6k_abs_dot_scale` already implement an `abs + rel·Σ|terms|` bound. | `crates/axc-driver/src/rewrite_verify.rs:55-80`; `q4km_oracle.rs:196, 233`; `q6k_oracle.rs:237`. |
| GPU tests use `#[ignore]` plus `AXC_ENABLE_GPU_TESTS=1`; CI runs `--ignored` on Lavapipe with that variable set. A self-hosted `[self-hosted, nvidia, cuda]` job exists, guarded by `vars.NVIDIA_RUNNER_ONLINE` and a same-repo check. | `crates/axc-runtime/src/icd.rs:50-57`; `.github/workflows/ci.yml:61-68, 132-157`. |
| `libloading 0.8.9` is already in `Cargo.lock`. | `Cargo.lock:667-669`. |

### 1.1 Installed toolchains

| | Workstation (x86_64) | Spark `gx10` (aarch64) |
|---|---|---|
| GPU / CC | RTX PRO 6000 Blackwell Workstation, 12.0 | GB10, 12.1 |
| Driver / max CUDA | 580.196.11 / 13.0 | 580.196.07 / 13.0 |
| `/usr/local/cuda` | → 12.9 (12.8 also installed; torch reports 12.8) | → 13.0 |
| libnvrtc | `.so.12` (12.9.86) in `ldconfig` | `.so.13` (13.0.88) in `ldconfig` |
| NVRTC arch list | … 90, 100, 101, 103, 120, 121 | … 110, 103, 120, 121 (`nvcc --list-gpu-arch`) |
| compute-sanitizer, cuobjdump, nvdisasm | present | present |
| Vulkan ICDs | `nvidia_icd.json` (subgroup 32; ops BASIC…QUAD + PARTITIONED_NV); `lvp_icd.json`, Mesa 25.2.8, **subgroup size 8** (min = max = 8), ops BASIC, VOTE, ARITHMETIC, BALLOT, SHUFFLE, SHUFFLE_RELATIVE, CLUSTERED, QUAD | NVIDIA ICD (subgroup 32) |
| `cuda.h` | both `cuEventElapsedTime` and `_v2` | `#define cuEventElapsedTime cuEventElapsedTime_v2`, `cuCtxCreate → _v4` |

Probes (workstation):
- NVRTC 12.9 cannot open `<cuda_fp16.h>` without `-I`.
- A self-contained source using inline PTX (`cvt.f32.f16`, `cvt.rn.f16.f32`, `%laneid`), warp intrinsics,
  `__builtin_assume_aligned` and `__launch_bounds__` compiles to a cubin for sm_120 and sm_121. Both reviewers
  reproduced this; the pessimistic reviewer also saw `LDG.E.128` from `__builtin_assume_aligned`.
- A non-blocking stream does not order against a "synchronous" `cuMemcpyDtoH` on the legacy stream (`race.cu`
  reads 0 instead of 42).
- Four `__shared__ __align__(16)` arrays totalling 49,152 raw bytes fail ptxas at 0xc02d bytes (`shm2.cu`).
- A kernel named `expf` collides with NVRTC's built-in declaration.
- `cvt.rn.f16.f32` turns NaN into 0x7fff.
- `__float2int_rz` / `__float2uint_rz` saturate, and NaN gives 0 (`cvt.cu`).

---

## 2. Decision 1 — emission form: CUDA C text, compiled at run time by NVRTC to cubin

| Option | For | Against |
|---|---|---|
| **CUDA C text + NVRTC (chosen)** | NVRTC is present on both machines and is redistributable. It runs the full NVVM `-O3` pipeline plus ptxas. `nvrtcGetCUBIN` emits cubin directly for the exact device. The output is readable by people and agents. Inline PTX closes the remaining gaps. | C++ has UB that SPIR-V lacks, so the emitter must neutralise every case (§5). No `cuda_fp16.h` under NVRTC, so we need our own prelude. Compiles take ~0.1–0.3 s, so we need a disk cache. |
| CUDA C + nvcc offline | Same code quality. | nvcc needed wherever kernels are built; the genome search compiles hundreds of variants on the target. |
| NVVM IR → libnvvm | No C-level UB. | libnvvm accepts an LLVM dialect pinned to an old version, fragile from 12.9 to 13.0. No LLVM emitter exists in this repo. Not readable. |
| PTX direct | Fully specified semantics. | We would own instruction selection and control flow, and NVVM's `-O3` would not run. Inline PTX already gives the exact instructions where needed. |

The source is C++17 with no `#include`. NVRTC is loaded with `dlopen`. It compiles to a cubin for the device's CC
when NVRTC lists that CC, else to PTX for the highest listed `compute_XY` ≤ the device. Minimum CC is 8.0
(`__reduce_*_sync`).

NVRTC options are fixed and structured (`CudaCompileOptions`, no free strings):
`--std=c++17 -default-device --gpu-architecture=… --ftz=false --prec-div=true --prec-sqrt=true --fmad=<b>`.
`--use_fast_math` is never passed. `fmad` defaults to true (§5.2).

---

## 3. Decision 2 — where it branches, crates, CLI

### 3.1 Branch point: typed HIR, plus two shared analyses
The CUDA emitter consumes the same one-kernel `HirModule` that `axc-codegen` consumes, after `@strategy`
substitution.

Two things must be shared by both targets so that "one source, either target" holds (pessimistic CRITICAL-4 and
the principle violation):

1. **Uniformity analysis** (§4.1), in `axc-hir`. Its results are errors under `--target cuda` and warnings under
   `--target spirv`. Promoting them to SPIR-V errors is a later decision; it would break, for example, kernels
   that rely on Vulkan's per-active-invocation semantics.
2. **Target-independent codegen limitations**, moved into a new HIR pass `axc_hir::limits::check_codegen_limits`
   that both drivers call before codegen. Today the only one is "return inside a loop" (the
   `ReturnInsideLoopDeferred` rule). The SPIR-V path keeps its codegen backstop unchanged, so SPIR-V output and
   SPIR-V error behaviour do not change. The driver reports the HIR-level error first, with the same message.
   The coopmat-loop restrictions stay codegen-only because coopmat never reaches the CUDA path.

A **codegen-limit inventory test** (AT-3047) classifies every `BodyCodegenError` variant. Rust cannot list enum
variants at run time, so the test is a function `fn classify(e: &BodyCodegenError) -> LimitClass` written as an
exhaustive `match` with **no wildcard arm** (`#[deny(clippy::wildcard_enum_match_arm)]` on the function). Its
classes are `MirroredInLimits(LimitKind)`, `CoopMatOnly`, and `Internal` (for `Rspirv` and `UnexpectedHir`). A new
variant then fails to compile until someone classifies it. The test body builds one value of each variant and
asserts:
- every `MirroredInLimits(k)` variant has a matching `limits` rule;
- that rule has a negative source fixture which `check_codegen_limits` rejects with kind `k`.

This prevents silent drift. The enum is `pub` (`body.rs:112`), and the test lives in `crates/axc-codegen`'s
test module. The rule table comes from `axc-hir`, which `axc-codegen` already depends on (`Cargo.toml:10`).

### 3.2 Crates

```
axc-lexer → axc-parser → axc-hir (+ uniformity, limits) ─┬→ axc-codegen (SPIR-V; CU2 adds shuffle/vload4)
                                                         └→ axc-codegen-cuda (NEW, pure Rust)
axc-runtime (Vulkan; CU2 adds requirement checks in prepare_kernel)   axc-runtime-cuda (NEW; dlopen libcuda/libnvrtc/libnvidia-ml)
axc-driver ── always depends on axc-codegen-cuda; depends on axc-runtime-cuda only with feature "cuda" (default OFF)
axc-py     ── untouched
```

- **`crates/axc-codegen-cuda`.** Deps: `axc-hir` (serde), `axc-lexer` (for `Span`, r4.2), `thiserror`, `miette`, `serde`, `serde_json`,
  `xxhash-rust`. In `default-members`; tested in CI.
- **`crates/axc-runtime-cuda`.** Deps: `axc-hir`, `axc-codegen-cuda` (artifact type), `libloading`, `thiserror`,
  `miette`, `parking_lot`, `tracing`, `xxhash-rust`. No build script and no link-time CUDA dependency. In
  `default-members`; its non-GPU unit tests run in CI.
- **`crates/axc-driver`.** New feature `cuda = ["dep:axc-runtime-cuda"]`, default off (user decision Q2).
  `axc compile --target cuda` needs no feature.

### 3.3 Public API (signatures only)

`axc-hir` (new modules `uniformity.rs`, `limits.rs`):

```rust
/// What the target guarantees about subgroups. CUDA: { size: Some(32), linear: true }.
/// SPIR-V: { size: Some(32), linear: true } iff the kernel declares @subgroup_size(32), because the Vulkan
/// runtime then refuses any device or pipeline that cannot give 32-lane subgroups formed from consecutive
/// local invocation indices (§7.4, checked by a probe). Otherwise { size: None, linear: false }.
pub struct SubgroupFacts { pub size: Option<u32>, pub linear: bool }

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Uniformity { Varying, Warp, Block, Dispatch }      // lattice, Varying < Warp < Block < Dispatch

#[derive(Clone, Debug, PartialEq)]
pub struct UniformityViolation { pub site: UniformitySite, pub required: Uniformity, pub got: Uniformity,
                                 pub reason: NonUniformReason, pub span: Span }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniformitySite { Collective(SubgroupOp), Shuffle, Barrier }   // r4.2: the existing HIR `SubgroupOp`; no `SubgroupOpKind` exists
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NonUniformReason {
    InsideIf, InsideWhile, InShortCircuitRhs, InLoopWithNonUniformBound,
    InLoopWithConditionalBreakOrContinue, InLoopWithConditionalReturn, AfterConditionalReturn,
    PartialWarp,           // collective/shuffle with workgroup product % 32 != 0 (CUDA) / % size (SPIR-V, when known)
}
pub fn analyze_uniformity(kernel: &Kernel, facts: SubgroupFacts) -> Vec<UniformityViolation>;

pub enum LimitViolation { ReturnInsideLoop { span: Span } }
pub fn check_codegen_limits(kernel: &Kernel) -> Vec<LimitViolation>;
```

`axc-codegen-cuda` (`lib.rs`, `emit.rs`, `support.rs`, `prelude.rs`, `names.rs`, `meta.rs`):

```rust
pub struct CudaCodegenOptions { pub assume_buffer_align_16: bool }                // default true
pub struct CudaKernelArtifact { pub source: String, pub meta: CudaKernelMeta }

#[derive(serde::Serialize, serde::Deserialize, Clone, Debug, PartialEq)]
pub struct CudaKernelMeta {
    pub schema_version: u32,                 // CUDA_META_SCHEMA_VERSION = 1001 (Vulkan loader accepts only 1..=5)
    pub kernel_name: String,                 // source name
    pub entry_point: String,                 // the extern "C" symbol: "axk_" + kernel_name (§4.2)
    pub workgroup_size: [u32; 3],
    pub binding_plan: axc_hir::ParamBindingPlan,
    pub param_order: Vec<CudaParamKind>,     // declaration order of the CUDA signature
    pub vector_buffers: Vec<u32>,            // buffer_positions used by vload4: byte length must be a multiple of 16
    pub shared_memory_bytes: u32,            // the arena size actually emitted (§4.2), not a raw sum
    pub uses_warp_collectives: bool,         // r4.2: true iff the emitted text contains a `__*_sync` warp intrinsic; `subgroup_elect` alone (lowered to `axc_laneid()==0u`) does not set it
    pub min_compute_capability: (u32, u32),  // (8, 0)
    pub source_hash: u64,                    // r4.2: xxh3-64 of the EMITTED CUDA text (`art.source`); the runtime cache key (CU1b) uses this meaning
    pub codegen_options: CudaCodegenOptionsMeta,
}
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaCodegenOptionsMeta { pub assume_buffer_align_16: bool }
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaParamKind { Buffer { buffer_position: u32 }, Scalar { member_index: u32 } }

/// Takes `&Kernel`: workgroup dims and annotations are in `kernel.annotations`, the body in `kernel.body`.
/// Collects ALL problems: CUDA-only restrictions, uniformity violations (as errors), codegen limits.
pub fn check_cuda_support(kernel: &axc_hir::Kernel) -> Vec<CudaUnsupported>;
pub fn emit_cuda(module: &axc_hir::HirModule, opts: &CudaCodegenOptions) -> Result<CudaKernelArtifact, CudaCodegenError>;

pub enum CudaCodegenError {
    NoKernels, TooManyKernels { got: usize },
    UnresolvedStrategyHole { kernel_name: String, holes: Vec<String> },
    UnresolvedSharedLenHole { kernel_name: String, name: String },
    Unsupported(Vec<CudaUnsupported>),
    Internal { what: String },   // r4.2 (accepted Coder addition): HIR inconsistencies the type system cannot rule out
}
```

(r4.2) Also accepted from the CU1a implementation: `CudaUnsupported::SubgroupSizeUnsupported { declared }` is in the
enum (it was in the §4.2 table only), and `axc-driver` has `DriverError::CudaKernelsFailed` listing every failing
kernel of an `--all` build (§3.4).

`axc-driver`:

```rust
#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)] pub enum Target { Spirv, Cuda }   // default Spirv
pub fn compile_source_cuda(source: &str, kernel: Option<&str>, opts: &CudaCodegenOptions) -> Result<CudaKernelArtifact, DriverError>;
pub fn compile_module_all_cuda(source: &str, opts: &CudaCodegenOptions) -> Result<Vec<CudaKernelArtifact>, DriverError>;
pub fn compile_file_cuda(input: &Path, output: &Path, kernel: Option<&str>) -> Result<(), DriverError>;
// DriverError gains: CudaCodegen(CudaCodegenError), DebugChecksUnsupportedForTarget { target }, Limits(Vec<LimitViolation>)
```

The duplicated front end of `compile_source_with_meta_kernel` and `compile_module_all` is factored into a
private `front_end()`. The SPIR-V path then:
- calls `check_codegen_limits`, which reports `ReturnInsideLoop` (same message, exit 1);
- calls `analyze_uniformity(kernel, facts)` and prints each violation as a `warning:` line, the way HIR warnings
  are printed today. `facts` is `{ Some(32), linear: true }` under `@subgroup_size(32)` and `{ None, false }`
  otherwise; §8.3 explains why the first is sound. This does not touch `HirWarning`, so no existing warning test
  changes.
- **De-duplication (r3).** The existing `HirWarning::SubgroupOpInDivergentContext` already covers a collective
  inside an `if` or a `while` body (`typecheck.rs` `check_subgroup_call`, `divergent_context_depth > 0`). The
  driver drops a uniformity violation when both of these hold:
  - an existing `SubgroupOpInDivergentContext` warning has the same span;
  - the violation's reason is `InsideIf` or `InsideWhile`.

  Other reasons are always printed, even at a site the HIR warning also flags, because they carry information the
  HIR warning lacks. Those reasons are `InShortCircuitRhs`, the loop caps, the loop-condition reasons,
  `AfterConditionalReturn`, `PartialWarp`, and barrier reasons. The HIR warning text is unchanged. So the
  reviewer's `ci.axc` (a collective in an `if`) still prints exactly one `warning:` line, as it does today,
  and I confirmed that with `target/release/axc`. AT-3045 pins this.
- Uniformity violations are also not de-duplicated among themselves, except that one site reports one reason:
  the innermost cap, as §4.1 says.
- On CUDA, the uniformity violations are errors and `SubgroupOpInDivergentContext` is not printed for a site
  that already has an error;
- emits byte-identical SPIR-V for every program that compiled before.

### 3.4 CLI
- `axc compile <in.axc> -o <out.cu> --target cuda [--kernel K | --all] [--strategy-value n=v]…` writes `out.cu`
  and `out.cu.axc.meta.json` (existing `metadata_sidecar_path` rule). `--all` writes `<stem>.<kernel>.cu`. On
  any error it exits 1, prints all diagnostics, and writes no file. If one kernel of an `--all` build fails, the
  command fails and every failing kernel is listed.
- `--target spirv` (default) behaves as today, plus the new uniformity warnings.
- `--debug --target cuda` → `DebugChecksUnsupportedForTarget` until CU5.
- CU5 adds `axc time --target {spirv,cuda} …`.

---

## 4. Restrictions and diagnostics

### 4.1 The uniformity analysis (both targets)

**Lattice.** `Varying < Warp < Block < Dispatch`. Expression levels:

| Expression | Level |
|---|---|
| literals, scalar params, `subgroup_size()` | Dispatch |
| `subgroup_reduce_*`, `subgroup_broadcast_first`, `subgroup_all`, `subgroup_any` results | Warp (uniform within one warp only; this answers CRITICAL-3) |
| `subgroup_shuffle*` results, `subgroup_invocation_id()`, `local_invocation_id(a)`, `gid(a)` | Varying, except the index rules below |
| **warp-index rule** (requires `facts.linear`, `facts.size == Some(32)`, workgroup `(X,1,1)` with `X % 32 == 0`). Let a *lane-index term* T be exactly `gid(0)`, `local_invocation_id(0)`, or an immutable `let` bound to one of them (directly, not through arithmetic). Warp level is given to exactly these forms, with literal `k`, `m`, `s`, where **`k > 0` and `m > 0`** (r4: a literal 0 satisfies `0 % 32 == 0`, but `OpUDiv`/`OpUMod` by 0 is undefined per lane on SPIR-V): (a) `T / k` with `k % 32 == 0`; (b) `lshr(T, s)` with `s ≥ 5`; (c) `(T % m) / k` and `lshr(T % m, s)` with `m % 32 == 0` and `k % 32 == 0` or `s ≥ 5`; (d) `(T / k) % m`, `lshr(T, s) % m`, `(T / k) & c` and `lshr(T, s) & c` for any literal `m`, `c`, with `k`, `s` as in (a)/(b). Both operands of `%`, `/`, `&` and `lshr` must be u32. Anything else (for example `lshr(lid + 16u32, 5u32)`, `lshr(x[lid], 5u32)`, `(lid % 48u32) / 32u32`) falls back to the min-of-operands row, which is Varying. Soundness: T values of one warp are 32 consecutive integers starting at a multiple of 32 (because `X % 32 == 0` and `facts.linear`); `% m` with `m % 32 == 0` maps them to 32 consecutive integers starting at a multiple of 32; dividing by a multiple of 32 or shifting right by ≥ 5 then gives one value per warp; any function of a warp-uniform value is warp-uniform. Form (c) is what the ports need when BD ≠ LR (`wi = lshr(tid % LR, 5)`; `picks_x32.txt` row `Q6_K:151936:4096 q6_v14_lr256_r1_x32_bd512`). | Warp |
| **workgroup-index rule** (workgroup `(X,1,1)` with **X a power of two**, r4.2): `T / k` with T as above restricted to `gid(0)` (or a `let` bound to it), literal `k > 0` with `k % X == 0`. Why the power of two: `gid(0)` is a u32 and wraps at 2³²; a workgroup starts at `b·X mod 2³²`, so it never straddles the wrap only if X divides 2³². With X = 96 one workgroup holds gids on both sides of the wrap and `gid/96` takes two values in it (pessimistic CU1a review W1; I reproduced `@workgroup(96,1,1)` + `if gid/96 >= n {return;}` + barrier: accepted at 34292ee). The warp forms are unaffected because 32 divides 2³². Other X fall back to min-of-operands (Varying). AT-3044n | Block |
| `for i in range(start, end)` induction variable | min(level of start, level of end, control level at the `for`) (the step is a literal; `end` is evaluated once, `control_flow.rs:43-74`) |
| read of a `readonly_buffer` at index level L | L (readonly memory does not change during a dispatch; a readonly binding overlapping a writable one is rejected on CUDA (§5.3); on SPIR-V the buffer is `NonWritable`) |
| reads of writable buffers, shared or local arrays | Varying |
| unary, binary, bitwise, cast or builtin of operands | minimum of the operand levels |
| `a and b`, `a or b` | min(level a, level b) |
| immutable `let x = e` | level of e, capped by the control level at the `let` |
| mutable binding | greatest fixpoint: the minimum over its initialiser and every assignment of min(value level, control level at the assignment) |

**Control level** of a program point is the minimum of:
- the enclosing `if` conditions;
- the enclosing `while` conditions;
- the enclosing `for` start and end levels;
- the left operand's level, for points inside the right operand of `and`/`or` (CRITICAL-1, reason
  `InShortCircuitRhs`);
- the "lane-exit cap": after a `return` nested under a condition of level L, every later point in the kernel is
  capped at L (reason `AfterConditionalReturn`);
- the loop caps: a `break`/`continue` nested under a condition of level L caps the whole enclosing loop body,
  including points before it, because of the back edge (`InLoopWithConditionalBreakOrContinue`); a nested
  `return` caps the whole loop body and everything after it (`InLoopWithConditionalReturn`).

**Where a loop condition is evaluated (r3, BLOCKING-1).** A `while` condition is a program point. It runs once
per iteration, and from the second iteration on it is reached through the back edge, only by the lanes that are
still in the loop. Its control level is:

`cond_ctl = min(L_stmt, L_value, every loop cap of this loop)`

where:
- `L_stmt` is the control level at the `while` statement;
- `L_value` is the condition's own value level. A lane whose condition was false left at the previous check, so on
  later iterations the condition runs only where the earlier value was true;
- the loop caps are the `break`, `continue` and `return` caps from the body, as defined above. A lane that broke out
  does not evaluate the condition again. A lane that continued reaches it while other lanes are still in the body.

A collective or shuffle anywhere inside the condition expression, including any sub-expression, is checked
against `cond_ctl`. Barriers are statements and cannot appear in a condition. The body's control level is
`min(cond_ctl, L_value)` plus the body's own caps.

`L_value` and the caps depend on mutable bindings and on the body, so `cond_ctl` is computed inside the same
greatest fixpoint: every level starts at Dispatch and only decreases. The first iteration is no exception. A
collective that is safe on iteration 1 and unsafe on iteration 2 is still undefined behaviour, so the analysis
uses the minimum over all iterations.

`for range` headers are evaluated once, before the loop. Their `start` and `end` are at the control level of the
`for` statement and are not capped by the body.

Reasons are reported most specific first:
- `InLoopConditionAfterConditionalBreakOrContinue`
- `InLoopConditionAfterConditionalReturn`
- `InLoopConditionAfterDivergentExit` (`L_value` is the minimum)

Today's code accepts both reviewer probes on SPIR-V with no warning. I re-ran `cu_r2p/wb.axc` with
`target/release/axc compile`: exit 0, no `warning:` line. Under r3 each probe and test case below gets a CUDA
error and a SPIR-V warning, except where noted:

| AT | Case | Result |
|---|---|---|
| AT-3044i | wb: `while subgroup_all(i < 8u32) { if lid == 3u32 { break; } i = i + 1u32; }` | `InLoopConditionAfterConditionalBreakOrContinue` |
| AT-3044j | wd: `while subgroup_any(i < 8u32) == (i < lid) { … }`; `L_value` is Varying | `InLoopConditionAfterDivergentExit` |
| AT-3044k | `continue` under a Varying `if`, with a collective in the condition | `InLoopConditionAfterConditionalBreakOrContinue` |
| AT-3044l | `return` under a Varying `if`, with a collective in the condition | `InLoopConditionAfterConditionalReturn` |
| AT-3046 (positive) | a collective in a `while` condition whose `L_value` is Dispatch, with no early exit | accepted on both targets |
| AT-3046 (positive) | a shuffle in a `while` condition whose `L_value` is Warp, with a `break` under a Warp-level `if` | accepted on both targets: Warp ≥ Warp |

**Requirements:**
- collectives (`elect`, `reduce_*`, `broadcast_first`, `all`, `any`) and shuffles require control level ≥ Warp;
- `workgroup_barrier` requires control level ≥ Block.

The reason reported is the innermost cap that brought the level down. The fixpoint terminates because levels only
decrease in a finite lattice.

`PartialWarp` applies to collectives and shuffles when the workgroup product is not a multiple of 32 (CUDA) or of
the declared `@subgroup_size` (SPIR-V; no check when the size is unknown). (r4.2) A site can carry both a control
reason and `PartialWarp`; both are reported, one diagnostic per (site, reason).

**Results on today's code (each pinned by an AT):**
- The E0 matvec `sg_S1_R1` passes: its collectives sit after the `if row < M` block, and its loops have literal
  bounds.
- `two_pass_reduce.axc` passes on both targets: `stride` is a mutable binding initialised by a literal and
  assigned `lshr(stride, 1u32)` at a point whose control level is that of `stride > 0u32`, so the fixpoint keeps
  it at Dispatch, and the barrier inside the `while` sits at control level Dispatch.
- The reviewer's `sc.axc` is rejected on CUDA (`InShortCircuitRhs`) and warned on SPIR-V.
- `br.axc`'s first loop is rejected on CUDA (the barrier in a `for` bounded by a Warp value needs Block).
- `br.axc`'s second loop is rejected by `ReturnInsideLoop` on both targets, and would be `InLoopWithConditionalReturn`
  if that limit were lifted.
- The `mv.cu` designs ported in CU3 pass. They are written as follows (mv.cu:237-262, 443-455):
  - `team = gid(0) / LR`: form (a), Warp.
  - `wi = lshr(local_invocation_id(0) % LR, 5u32)`: form (c), Warp.
  - `row` is a mutable binding, assigned `M - 1` under `if !live`, where `live = row < M` is Warp: Warp.
  - The per-warp loop is `for ch in range(wi, (nv + 31u32) / 32u32, W) { … }`, which visits the same `ch` as
    mv.cu's `32*ch < nv`. (r4.5, W3) The step is written `?lr / 32` and the workgroup `@workgroup(?lr * ?tpb, 1, 1)`,
    using the constant-expression folding of §8.4. The only holes are LR and TPB, the teams per block, so
    `W == LR/32` and `BD % LR == 0` hold by construction for every assignment. r4.4's separate W and BD holes
    could be set inconsistently, which gave silently wrong results (normwise 2.66, CU2 review W3). The CU3 picks
    map `bdB` to `TPB = B / LR`; `B % LR != 0` is a harness error.
    - The induction variable's level is min(Warp, Dispatch) = Warp.
    - The loop has no `break`, `continue` or `return`.
    - The shuffles in its body therefore pass.
    - The `for` form is chosen over `while` on purpose: the existing HIR warning `SubgroupOpInDivergentContext`
      fires on collectives in a `while` body but treats `for` bodies as uniform (`typecheck.rs:1960-1977`). A
      faithful port therefore prints **no** `warning:` line of any kind on SPIR-V. AT-3091 asserts that.
  - The cross-warp reduction barrier sits after the loop, at Block control level (inside `for i in range(0, R)`
    with a literal R). Rows are clamped rather than returned from.
  AT-3091 pins this. It checks two things:
  - `check_cuda_support` accepts both ports;
  - `axc compile --target spirv` prints zero `warning:` lines for them, with `@subgroup_size(32)` facts. §8.3
    explains why those facts are sound on Vulkan.

### 4.2 CUDA-only restrictions

| Diagnostic (`CudaUnsupported::…`) | Trigger | Why |
|---|---|---|
| `CooperativeMatrix { builtin, span }` | any coopmat or coopmat2 builtin, `coopmat_store*`, decode function, `CoopMatrix` binding, **or the `@cooperative_matrix` annotation flag** | Vulkan-only (§0). |
| `NonUniform { site, reason, span }` | each `UniformityViolation` from `analyze_uniformity(k, {Some(32), true})` | Collectives, shuffles and `__syncthreads` are lowered with full masks or whole-block semantics; a lane or warp that does not reach them is undefined behaviour in CUDA. |
| `Limit(LimitViolation)` | `check_codegen_limits` | The CUDA target must accept no more than SPIR-V (CRITICAL-4). |
| `SharedMemoryExceedsStaticLimit { bytes, limit: 49152 }` | arena size > 48 KiB, where the arena is laid out in declaration order with each array at an offset aligned to `max(16, elem size)` and the total is rounded up to 16 | Static `__shared__` is capped at 48 KiB. The emitter emits **one** `__shared__ __align__(16) unsigned char axc_smem[TOTAL]` and typed pointers at the computed offsets, so the checked size is the emitted size (CRITICAL-6). `meta.shared_memory_bytes` = TOTAL. |
| `SubgroupSizeUnsupported { declared }` | `@subgroup_size(n)` with n ≠ 32 | CUDA warps are 32 lanes. |
| `F16ArithmeticNotYetSupported { span }` (until CU5) | f16 `Binary`/`Unary` arithmetic or comparison | f16 storage, literals, `let` bindings, copies, params and all conversions are supported. f16 arithmetic moved to CU5 because E0-CUDA found no gain from f16 x (§0). |
| driver `DebugChecksUnsupportedForTarget` (until CU5) | `--debug --target cuda` | §5.9. |

**Identifiers.** The entry symbol is always `axk_<name>`, recorded in `meta.entry_point`, so no deny-list is
needed. That removes r1's `ReservedIdentifier`: a kernel named `expf`, `min` or `template` compiles. Locals,
params, shared pointers and local arrays are emitted as `b<id>_<name>`, `p<pos>_<name>`, `s<id>_<name>` and
`l<id>_<name>`, with non-ASCII characters replaced by `_`. Every emitted identifier therefore starts with a
lowercase letter followed by a digit, which no C++, CUDA or NVRTC-predeclared name does.

---

## 5. Semantics: where SPIR-V and CUDA C differ, and how the emitter removes the difference

The rule: where SPIR-V gives an undefined value, CUDA gives some defined value. The emitter never produces C++ UB
that SPIR-V lacks.

### 5.1 Integers
- **All integer arithmetic and shifts are computed on unsigned types** of at least 32 bits and converted back with
  explicit casts. This covers signed `+ − *`, unary `−` and narrow (8/16-bit) types; unsigned→signed conversion
  is modular under NVCC and C++20.
- **Shifts** (`shl`, `shr`, `lshr`; amount `n` has the value's type, so it can be negative for signed types):
  - literal `n` in `[0, W)` → plain shift on the unsigned type (for `shr`, an arithmetic shift of the signed
    value, which is implementation-defined in C++17 and arithmetic under NVCC);
  - any other literal → its constant result;
  - non-literal → `((unsigned)n < W) ? …shift… : (shl/lshr: 0; shr: sign fill)`.
  This reproduces PTX clamping, and nothing reaches a C shift by a negative or oversized amount or a left shift
  of a negative value (pessimistic warning). The language still has no `>>` operator.
- **Division and remainder:**
  - literal divisor ∉ {0, −1} → plain `/` `%` (keeps NVVM's strength reduction: `g / 32u`, `vi / 9`);
  - literal 0 → constant 0;
  - signed literal −1 → wrapped negation for `/`, and 0 for `%` (C++ `MIN % -1` is UB);
  - non-literal → guarded: `b == 0 ? 0 : …`, and for signed also `(a == MIN && b == -1) ? (/: MIN, %: 0) : …`.
- **Index arithmetic** is u32 element indices on both paths; neither wraps at byte granularity.
- (r4.2, accepted Coder deviation) The guarded forms above are emitted as **prelude helper templates**
  (`axc_shl`, `axc_shr`, `axc_lshr`, `axc_div`, `axc_rem`, and `axc_fne` for §5.2's `!=`), `__device__
  __forceinline__` and not `static`, rather than expanded inline. Each operand is evaluated once; HIR expressions
  have no side effects, so argument order is unobservable. Fine for the single-TU NVRTC compile; if a later stage
  links several TUs, add `static` or an anonymous namespace.
- **Signed `%` on SPIR-V (r4.3, bug fix B1).** The SPIR-V path emitted `OpSRem` (`axc-codegen/src/body.rs:2199-2202`).
  The Vulkan environment makes `OpSRem`/`OpSMod` **poison when either operand is negative**, unless `maintenance8`
  is enabled. The spec appendix "Precision and Operation of SPIR-V Instructions" says so; I read it in the
  reviewer's copy, `cr_cu1b/spirvenv.adoc:4328-4333`. NVIDIA executes it as an unsigned remainder: -7 % 3 = 0.
  This is **our** bug: it predates the milestone, it is portable to every vendor, and it is not a driver defect.
  - From r4.3, signed `%` on SPIR-V never emits `OpSRem`. It is lowered with `OpSDiv`, which the Vulkan
    environment does not restrict:
    - literal divisor ∉ {0, −1}: `x − (x / y) · y` (`OpSDiv`, `OpIMul`, `OpISub`; the last two are modular);
    - literal 0 or literal −1: the constant 0;
    - non-literal y: `y' = (y == 0 || (x == MIN && y == −1)) ? 1 : y` (`OpSelect`), then `x − (x / y') · y'`.
      That gives **0 for `x % 0` and for `MIN % −1`**, exactly the §5.1 CUDA results, and it never executes an
      undefined `OpSDiv`.
  - Unsigned `%` (`OpUMod`) and float `%` (`OpFRem`) are unchanged.
  - Signed `/` on SPIR-V by 0 or `MIN / −1` remains undefined there; CUDA defines it. Differential tests keep
    those rows CUDA-only, as AT-3071 already marks them. Fixing that is backlog.
  - This is an **enumerated exception to the SPIR-V byte-identity gate**: only kernels containing a signed `%`
    may change (§0.3 item 1).
- `lshr` on signed operands is rejected by HIR (verified at 34292ee: `lshr(a_i32, 1u32)` → HIR error), and
  narrow scalar bindings do not exist, so the QA-noted `axc_lshr<signed char>` divergence is unreachable. No AT
  now; any future relaxation of that HIR rule must add a differential AT.

### 5.2 Floating point
- **Contraction:** no `NoContraction` in SPIR-V, NVIDIA's Vulkan driver fuses, and `--fmad=true` matches that.
  Cross-backend equality is within §9's bounds. `fmad=false` is available for CPU-bit-exact legs.
- **Denormals:** `--ftz=false`. Differential inputs avoid denormals; one CUDA-only test covers them.
- `--prec-div=true`; `exp` → `expf`; `round` → `rintf`; `floor` → `floorf`; `abs` → `fabsf`.
  `fmin`/`fmax` → `fminf`/`fmaxf` for f32 and **`fmin`/`fmax` for f64** (r1 wrongly said `fminf` for f64).
- **Ordered `!=`:** `(a < b || a > b)`.
- **Literals:** f32 `__int_as_float(0x…u)`, f64 `__longlong_as_double(0x…ll)`, **f16 `axc_f16{0x…}`** (the bit
  pattern from `fit_float_literal`).
- **float → int:** `__float2int_rz` / `__float2uint_rz` (saturating, NaN → 0).
- **Forward progress:** a side-effect-free loop that never terminates is UB in C++17, and NVVM may delete it. On
  Vulkan such a kernel never finishes (device lost). This is accepted and documented, not mitigated: no
  terminating program is affected.

### 5.3 Memory, out of bounds, aliasing, ordering
- **Out of bounds** is undefined on both paths. On CUDA it usually poisons the context (§7.3).
- **Short-circuit:** `and`/`or` → `&&`/`||`.
- **Local arrays** are emitted zero-initialised (`= {}`; reading an indeterminate value is UB in C++), and
  (r4.2, accepted) **hoisted to the top of the kernel**, so they are initialised once per invocation, like SPIR-V
  Function variables in the entry block. Reading before writing is undefined on SPIR-V and 0 on CUDA, a
  refinement. CU3's SASS
  check requires no `STL`/`LDL` in the matvec kernels (local arrays fully promoted to registers).
- **`__restrict__`:** `readonly_buffer[T]` → `const T* __restrict__`; writable buffers → `T*`. `bind` rejects
  overlapping byte ranges when at least one side is writable (`OverlappingWritableBindings`). Overlapping
  readonly views are allowed.
- **Alignment:** binding offsets must be multiples of 16, which makes `__builtin_assume_aligned(p, 16)` and
  `vload4`'s 16-byte loads sound.
- **Host transfers are ordered with kernels** (§7.3, CRITICAL-5).

### 5.4 f16
- No `cuda_fp16.h`. The prelude defines `struct axc_f16 { unsigned short bits; }` and helpers on inline PTX
  `cvt.f32.f16` / `cvt.rn.f16.f32`.
- Supported in CU1: f16 buffers, params, literals, `let` bindings, copies and conversions.
- f16 arithmetic in CU5: `add/sub/mul.rn.f16`, division through f32, then `cvt.rn`.
- `cvt.rn.f16.f32` maps NaN to 0x7fff, so f16 bit-exact comparisons exclude NaN inputs. A NaN result is checked
  as "is NaN" on both sides.
- Vulkan's f16 rounding direction is implementation-defined, so the cross-backend bound is ≤ 1 f16 ULP.

### 5.5 Subgroups and the 32-lane assumption
- `CudaContext::new` asserts `WARP_SIZE == 32`. Warps are consecutive linear thread indices (x fastest); this is
  documented by CUDA, and it is what `SubgroupFacts { linear: true }` encodes.
- On Vulkan neither the size nor the mapping is guaranteed. Kernels that hard-code 32 lanes declare
  `@subgroup_size(32)` (CU2). `prepare_kernel` then does three things on every path (§7.4):
  - it requires 32-lane subgroups, either natively or through `requiredSubgroupSize`;
  - it requires full subgroups;
  - it probes for a linear layout.

  Lavapipe (8 on this box) is refused with a typed error rather than producing wrong results. AMD parts with
  `subgroupSizeControl` covering 32 run under `requiredSubgroupSize = 32` (unmeasured here: no AMD hardware).
- Reduction order: CUDA uses a fixed butterfly; Vulkan's order is unspecified. Integer results are bit-identical;
  float results are compared by the bounds in §9.

### 5.6 Launch limits
- `@workgroup` → `blockDim`, with `__launch_bounds__(x*y*z)`.
- Group counts → `gridDim`, unchanged.
- Device limits are checked before launch (`GridExceedsDeviceLimit`, per-axis block limits).

### 5.7 Scalar parameters
Scalar params (i32, u32, i64, u64, f16, f32, f64; HIR rejects bool) are by-value kernel arguments in declaration
order. The host passes the same std430 push-constant blob as on Vulkan. The runtime slices each slot at its
`offset` and size into 8-byte-aligned argument storage; an f16 slot is 2 bytes, passed as `axc_f16`. The 128-byte
HIR cap stays.

### 5.8 `@strategy`
Holes are substituted before HIR. Workgroup holes become `__launch_bounds__` and `blockDim`.

### 5.9 `--debug`
CU5: a trailing `unsigned int*` flag parameter and `atomicOr`, with the same flag layout and `decode_debug_flags`.
Release output does not change.

---

## 6. Construct → CUDA mapping (complete)

**Status codes:**
- S: supported in CU1.
- S\*: supported, with a difference described in the § given.
- R: rejected, with the named diagnostic.
- CUn: arrives in that stage.

| Construct (HIR) | CUDA C | Status |
|---|---|---|
| `@kernel fn k(...)` | `extern "C" __global__ void __launch_bounds__(X*Y*Z) axk_k(...)` | S (§4.2 identifiers) |
| `KernelBody::Empty` | `{ return; }` | S |
| `@intent @complexity @strict @precondition(true) @subgroup_uniform @optimization_log` | banner comment only | S |
| `@cooperative_matrix` | — | R (`CooperativeMatrix`) |
| `@subgroup_size(32)` (new, CU2) | nothing to emit (always true on CUDA); other values rejected | CU2 |
| `@workgroup(x,y,z)`, `@strategy` | §5.6, §5.8 | S |
| `readonly_buffer[T]` / `buffer[T]` / `writeonly_buffer[T]` | `const T* __restrict__` / `T*` / `T*` | S\* (§5.3) |
| buffer elements `i8 u8 i32 u32 i64 u64 f16 f32 f64` | `signed char`, `unsigned char`, `int`, `unsigned`, `long long`, `unsigned long long`, `axc_f16`, `float`, `double` (prelude typedefs with `static_assert` on sizes) | S |
| `buf[i]`, `buf[i] = v` | `p[i]`, `p[i] = v` | S |
| scalar params | by-value args | S\* (§5.7) |
| `gid(a)`, `local_invocation_id(a)` | `(blockIdx.a*blockDim.a + threadIdx.a)`, `threadIdx.a` (unsigned) | S |
| `let`, `let mut`, assignment | typed C locals | S |
| int / float / bool / f16 literals | §5.2 | S |
| integer `+ − *` and unary `−` | unsigned arithmetic, cast back | S\* (§5.1) |
| float `+ − * /` | plain C | S\* (§5.2, fmad) |
| integer `/ %` | §5.1 rules | S\* |
| float `%` | `fmodf` / `fmod` | S\* |
| `not` | `!` | S |
| comparisons on int/bool; on float | plain; ordered with `!=` → `(a<b \|\| a>b)` | S / S\* |
| `and`, `or` | `&&`, `\|\|` | S |
| `band bor bxor bnot` | `& \| ^ ~` on the unsigned type, cast back | S |
| `shl shr lshr` | §5.1 | S\* |
| `if/else`, `while`, `break`, `continue`, `return` | same C statements | S (`ReturnInsideLoop` mirrored) |
| `for i in range(s, e, k)` | `{ const unsigned e_ = (e); for (unsigned i = (s); i < e_; i += k) … }` | S |
| `shared[T, N]` | typed pointer into the single `axc_smem` arena | S (`SharedMemoryExceedsStaticLimit`) |
| `array[T, N]` (local) | `T l<id>[N] = {};` | S\* (§5.3) |
| `workgroup_barrier()` | `__syncthreads()` | S (uniformity: Block) |
| `subgroup_invocation_id()`, `subgroup_size()` | inline PTX `%laneid`, `32u` | S |
| `subgroup_elect()` | `(axc_laneid() == 0u)` | S (uniformity: Warp) |
| `subgroup_reduce_add/min/max` u32, i32 | `__reduce_{add,min,max}_sync(0xffffffffu, v)` | S (Warp) |
| `subgroup_reduce_add/min/max` f32, f64 | `__shfl_xor_sync` butterfly with `__fadd_rn`/`__dadd_rn`, `fminf`/`fmaxf`, `fmin`/`fmax` | S\* (§5.5; Warp) |
| `subgroup_broadcast_first(v)` | `__shfl_sync(0xffffffffu, v, 0)` (bool via unsigned) | S (Warp) |
| `subgroup_all/any(p)` | `__all_sync/__any_sync(0xffffffffu, p)` | S (Warp) |
| `subgroup_shuffle(v, lane)` (new) | `__shfl_sync(0xffffffffu, v, lane)` | CU2 (Warp) |
| `subgroup_shuffle_xor(v, mask)` (new) | `__shfl_xor_sync(0xffffffffu, v, mask)` | CU2 (Warp) |
| `vload4(dst, d, buf, v)` (new) | `{ const uint4 t = ((const uint4*)p)[v]; l[d]=t.x; l[d+1]=t.y; l[d+2]=t.z; l[d+3]=t.w; }` (`int4` for i32, `float4` for f32) | CU2 |
| `exp floor round abs fmin fmax` | §5.2 | S\* |
| `sqrt`, `inverse_sqrt` (new) | `sqrtf`, `rsqrtf` | CU4 |
| `f32_from_f16`, `f32_to_f16`, `f16_bits_to_f32`, `f16_bits_from_f32` | inline PTX cvt | S\* (§5.4) |
| `f32_from_i32`, `f32_from_u32` | `(float)` | S |
| `i32_from_f32`, `u32_from_f32` | `__float2int_rz`, `__float2uint_rz` | S\* |
| `i32_from_u32`, `u32_from_i32`, `u8_from_u32`, `i8_from_i32`, `u32_from_u8`, `i32_from_i8` | modular casts | S |
| `ptr_read_u8_zext`, `ptr_read_u16_zext` | byte loads, OR-ed | S |
| f16 arithmetic and comparison | inline PTX `.rn` | R until CU5 |
| coopmat / coopmat2 everything | — | R (`CooperativeMatrix`) |
| `--debug` checks | flag pointer + `atomicOr` | R until CU5 |

Output is deterministic: same input and options give a byte-identical `.cu`.

---

## 7. Runtime: `crates/axc-runtime-cuda`

### 7.1 Loading
- **libcuda:** `CudaContextOptions::driver_lib`, else `AXC_CUDA_DRIVER_LIB`, else `libcuda.so.1`. Only `cuInit`,
  `cuDriverGetVersion` and `cuGetProcAddress_v2` are looked up by name. Everything else comes from
  `cuGetProcAddress_v2(name, …, 12000, CU_GET_PROC_ADDRESS_DEFAULT, …)`, which sidesteps the `_v2`/`_v4` macro
  differences between the 12.9 and 13.0 headers.
- **Symbol table:** device query, primary context retain/release, `cuCtxSetCurrent`, module load/unload/get
  function, `cuFuncGetAttribute`, `cuMemAlloc`/`Free`, `cuMemcpyHtoDAsync`/`DtoHAsync`, `cuMemsetD8Async`,
  stream create/destroy/synchronize, `cuLaunchKernel`, event create/destroy/record/synchronize/elapsed, error
  name/string.
- **libnvrtc:** `nvrtc_lib` option, else `AXC_NVRTC_LIB`, else the candidates `libnvrtc.so.13`, `libnvrtc.so.12`,
  `libnvrtc.so`. Each candidate that opens is version-queried. The runtime uses **the newest whose version is ≤
  the driver's CUDA version**, and fails with `NvrtcNewerThanDriver` only if every candidate is newer (pessimistic
  warning).
- **libnvidia-ml.so.1** is optional and used only by the idle policy. It is matched to the CUDA device by PCI bus
  id. If NVML is unavailable, `IdleReport { nvml_available: false }`, and `IdlePolicy::Require` fails with
  `IdleCheckUnavailable` rather than measuring blind. NVML on GB10 is not verified yet; CU3's first step checks
  it.
- **Idle rule (r4.4, R2-W1).** r4.3 counted graphics processes, so a GPU that drives a display could never be
  idle. `nvidia-smi` on both the workstation and gx10 lists Xorg and gnome-shell as `G` processes, so the rule is
  now this. `IdlePolicy::Require` passes only if all of the following hold:
  - NVML is available;
  - **no foreign compute process** is listed (`nvmlDeviceGetComputeRunningProcesses`, excluding our own pid);
  - **10 utilisation samples**, taken 100 ms apart (a 1 s window), are all readable, and the maximum of them is
    **≤ 2 %**.

  Graphics processes (`nvmlDeviceGetGraphicsRunningProcesses`) are **recorded** in `IdleReport.graphics_pids`.
  On their own they never fail the gate, but any real load they cause shows up in utilisation and does. A missing
  or failed reading is **not idle**: `IdleCheckUnavailable`, never 0 %. `Require { wait_secs }` re-evaluates the
  whole rule, window included, every 20 s until `wait_secs` runs out, then returns `DeviceBusy` with the last
  report. The decision is a pure function, `evaluate_idle(&IdleSamples) -> IdleVerdict`, tested with injected
  readings (§0.4 item 1). Both machines read 0 % when idle today, which is what the rule needs to pass.
- **Context:** the device's primary context. **Every public entry point calls `cuCtxSetCurrent` first**, so any
  thread may call. (r4.3, W4) The thread-local cache of the last context set is **removed**: entry points, and the
  `Drop` impls that free or unload, call `cuCtxGetCurrent` and set only when it differs. Other code on the thread
  (torch, `cuCtxPushCurrent`/`Pop`, another library) can change the current context without our knowledge, and a
  stale cache hit would run frees and unloads against the wrong context. The cost is one driver call per entry. `CudaContext`, `CudaKernel`,
  `DeviceBuffer` and `BoundKernel` are `Send + Sync`. `CommandStream` is `Send` and not `Sync` (methods take
  `&mut self`).
- **Device:** `AXC_CUDA_DEVICE_INDEX`, a CUDA ordinal, separate from `AXC_PHYSICAL_DEVICE_INDEX`.

### 7.2 API (signatures only)

(r4.3) The CU1b implementation also has these items, which are accepted as part of the API:
- `CudaContext::compile_check(&self, source, &CudaCompileOptions) -> Result<(CompiledImage, String), CudaError>`:
  compile only, used by AT-3057;
- `CudaError::Nvrtc { call, code, message }` and `CudaError::InvalidArgument { what }`;
- `process_alloc_cap() -> u64` and `DEFAULT_ALLOC_CAP_BYTES = 40 << 30`;
- `CudaContextOptions { disable_cache, .. }` and `CudaContextOptions::no_cache()`;
- `BufferRange::whole(&DeviceBuffer)`, `CommandStream::id() -> u64` and `DeviceBuffer::is_empty()`.

r4.3 adds `CudaError::BlockExceedsDeviceLimit { requested, max }`. Workgroup-size errors used
`GridExceedsDeviceLimit`, and its "launch dimension" text read as a grid problem.

```rust
pub struct CudaContextOptions {
    pub device_index: Option<u32>, pub driver_lib: Option<PathBuf>, pub nvrtc_lib: Option<PathBuf>,
    pub cubin_cache_dir: Option<PathBuf>,  // else $XDG_CACHE_HOME/axc/cuda; None disables
}
pub struct CudaDeviceInfo { pub name: String, pub compute_capability: (u32, u32), pub sm_count: u32, pub warp_size: u32,
    pub max_threads_per_block: u32, pub max_block_dim: [u32; 3], pub max_grid_dim: [u32; 3],
    pub shared_mem_per_block: u32, pub total_mem_bytes: u64, pub driver_version: u32,
    pub nvrtc_version: (u32, u32), pub nvrtc_path: PathBuf, pub pci_bus_id: String }
pub struct CudaContext;   // Arc<Inner>
impl CudaContext {
    pub fn new(opts: CudaContextOptions) -> Result<Self, CudaError>;
    pub fn device_info(&self) -> &CudaDeviceInfo;
    pub fn load_kernel(&self, art: &CudaKernelArtifact, opts: &CudaCompileOptions) -> Result<CudaKernel, CudaError>;
    pub fn alloc(&self, bytes: u64) -> Result<DeviceBuffer, CudaError>;      // exact size
    pub fn command_stream(&self) -> Result<CommandStream, CudaError>;
    pub fn dispatch_once(&self, k: &CudaKernel, grid: [u32; 3], inputs: &[&[u8]], output_sizes: &[u64],
                         push_constants: &[u8]) -> Result<Vec<Vec<u8>>, CudaError>;   // mirrors VulkanContext::dispatch
}
/// Process-global allocation cap (hard rule #1). Default 40 GiB (42.9e9 bytes, below 50 GB in either unit).
pub fn set_process_alloc_cap(bytes: u64);
pub fn process_live_alloc_bytes() -> u64;

pub struct CudaCompileOptions { pub fmad: bool, pub arch_override: Option<(u32, u32)> }
pub enum CompiledImage { Cubin { arch: (u32, u32) }, Ptx { virtual_arch: (u32, u32) } }
pub struct CudaKernel;    // Arc: module + function + meta
impl CudaKernel { pub fn meta(&self) -> &CudaKernelMeta; pub fn image(&self) -> CompiledImage;
                  pub fn compile_log(&self) -> &str; pub fn bind(&self, r: &[BufferRange<'_>]) -> Result<BoundKernel, CudaError>; }
pub struct DeviceBuffer;  // Arc<Allocation>; NO host read/write methods of its own (CRITICAL-5)
impl DeviceBuffer { pub fn len(&self) -> u64; }
pub struct BufferRange<'a> { pub buffer: &'a DeviceBuffer, pub offset: u64, pub len: u64 }
pub struct BoundKernel;   // kernel Arc + device pointers + allocation Arcs

pub struct CommandStream; // private non-blocking stream
impl CommandStream {
    pub fn write(&mut self, dst: &DeviceBuffer, offset: u64, data: &[u8]) -> Result<(), CudaError>;   // stream-ordered
    pub fn fill_zero(&mut self, dst: &DeviceBuffer, offset: u64, len: u64) -> Result<(), CudaError>;  // stream-ordered
    pub fn dispatch(&mut self, bound: &BoundKernel, groups: [u32; 3], push_constants: &[u8]) -> Result<(), CudaError>;
    pub fn timestamp(&mut self) -> Result<CudaEvent, CudaError>;
    /// Stream-ordered read: enqueues the copy after all prior work, then waits (blocking-sync event).
    pub fn read(&mut self, src: &DeviceBuffer, offset: u64, out: &mut [u8]) -> Result<(), CudaError>;
    pub fn submit_and_wait(&mut self) -> Result<(), CudaError>;
}
pub fn elapsed_ns(start: &CudaEvent, end: &CudaEvent) -> Result<u64, CudaError>;

pub enum IdlePolicy { Ignore, Record, Require { wait_secs: u32 } }
pub struct CudaBenchConfig { pub warmup_passes: u32, pub timed_passes: u32, pub idle: IdlePolicy }
pub struct IdleReport { pub other_compute_pids: Vec<u32>, pub gpu_util_percent: Option<u32>, pub nvml_available: bool }
/// One pass = every (kernel, groups, push constants) entry of `plan` launched once, back to back,
/// between two events (the E0-CUDA method).
pub struct CudaBenchResult { pub pass_ns: Vec<u64>, pub median_ns: u64 /* upper median */, pub min_ns: u64,
                             pub max_ns: u64, pub idle_before: Option<IdleReport>, pub idle_after: Option<IdleReport> }
pub fn bench(stream: &mut CommandStream, plan: &[(&BoundKernel, [u32; 3], &[u8])], cfg: &CudaBenchConfig)
    -> Result<CudaBenchResult, CudaError>;
```

`CudaError` variants:
- loading: `LibraryNotFound { lib, tried }`, `SymbolMissing`, `NvrtcNewerThanDriver { candidates, driver }`;
- device: `Driver { call, code, name }`, `NoDevice`, `UnsupportedComputeCapability`, `UnsupportedWarpSize`;
- compilation: `NvrtcCompile { log }`, `MetaSchemaMismatch`;
- arguments: `BindingCountMismatch`, `PushConstantSizeMismatch`, `MisalignedBindingOffset`, `BindingOutOfRange`,
  `BindingElementMisaligned`, `VectorBindingLengthNotMultipleOf16 { binding, len }`,
  `OverlappingWritableBindings`, `GridExceedsDeviceLimit`;
- resources: `AllocationCapExceeded { requested, live, cap }`, `BufferBusyOnOtherStream { buffer, stream }`;
- state: `ContextPoisoned { first_error }`, `DeviceBusy { report }`, `IdleCheckUnavailable`.

### 7.3 Behaviour
- **Ordering (CRITICAL-5).** Every host↔device transfer of a `DeviceBuffer` goes through a `CommandStream`, as an
  async copy on that stream, so it is ordered after every launch already enqueued there. `read` then waits on a
  blocking-sync event. `write` from pageable memory returns after the source has been staged, so the caller may
  reuse the slice; it is ordered before later launches.
  Each allocation records the id of the stream that has pending work on it, cleared by that stream's
  `submit_and_wait`/`read`. Touching it from another stream while that is set returns `BufferBusyOnOtherStream`.
  There is no unordered path left: `DeviceBuffer` has no host-transfer methods.
- **Many launches without host sync:** `dispatch` enqueues and returns. Launches on one stream execute in order and
  each sees the previous one's writes.
- **Lifetime:**
  - `dispatch` pushes onto the stream's pending list Arc clones of the **kernel module and of every allocation**
    it uses (pessimistic warning). (r4.3, B2) De-duplication is by **identity of a held Arc** (`Arc::ptr_eq`
    against the Arcs already in the pending list), never by a raw address: an address can be reused once its
    owner is dropped, which let a module unload with its launch still queued. The list therefore holds each
    distinct kernel at most once until the next wait, so alternating kernels no longer grow it (W15).
  - (r4.3, W6) If recording the completion event fails, `wait` and `read` fall back to `cuStreamSynchronize`
    before releasing keepalives or the `read` destination. If that also fails, the context is poisoned and the
    keepalives are **leaked**, not freed: a leak is safe, freeing under a running DMA is not.
  - (r4.4, R2-W3) Consequences of that leak, accepted and documented:
    - each affected allocation keeps its `pending_stream` mark, so any handle the user still holds returns
      `BufferBusyOnOtherStream` on every other stream;
    - its bytes never return to the process allocation cap;
    - in `read`, if both syncs fail, the destination slice is released to the caller while a DMA may still target
      it. This is the one residual unsoundness, reachable only on a device that has already faulted.

    All three happen only after a failed synchronisation, which in practice means a poisoned device, and every
    later call on it returns `ContextPoisoned`. The recovery is to restart the process. The `read` case is stated
    in its doc comment.
  - (r4.4, R2-W6, accepted) `make_current` always calls `cuCtxSetCurrent` and does not restore the caller's
    previous context. torch uses the primary context, so this is harmless in practice; it is documented on
    `CudaContext`.
  - `submit_and_wait` / `read` clear the list.
  - `Drop for CommandStream` synchronises first, and `cuModuleUnload` runs only when the last Arc goes.
- **Waiting:** `submit_and_wait` records an event created with `CU_EVENT_BLOCKING_SYNC | CU_EVENT_DISABLE_TIMING`
  and calls `cuEventSynchronize` on it. The host thread sleeps, and the primary context's flags (shared with
  torch) are never changed. Timing events use `CU_EVENT_DEFAULT`.
- **Poisoning:** a sticky error (`ILLEGAL_ADDRESS`, `LAUNCH_FAILED`, …) sets a **process-global, per-device**
  poisoned flag (a static map keyed by CUDA ordinal). Every `CudaContext` on that device returns
  `ContextPoisoned` from then on (pessimistic warning: the primary context is shared process-wide).
- **Allocation cap:** one process-global atomic counter of live device bytes across all contexts. `alloc` fails
  before calling the driver when live + requested > cap. `dispatch_once` also checks its host-side input copies
  and output vectors against the cap before allocating. Default 40 GiB (user decision); the test harness sets
  1 GiB. On GB10 the device memory is host RAM, so this also bounds host RAM used through the runtime.
- **Idle-aware bench** (Q3 confirmed): `Require` waits up to `wait_secs` for "no foreign compute process and 0%
  utilisation", otherwise fails with `DeviceBusy`. It records idleness before and after every bench. It never
  busy-waits.
- **Cubin cache:** key = xxh3-128 of (source, compile options, arch, NVRTC version, driver version). Entries are
  written atomically. A truncated entry is ignored and recompiled (lesson of `e20cce5`).

### 7.4 Vulkan runtime additions (CU2): requirements travel in the SPIR-V and are enforced in `prepare_kernel`
r2 put these checks only in `preflight_kernel_support`, and read the subgroup size only from the sidecar. Several
paths skip that function:
- `VulkanContext::dispatch` calls raw `prepare_kernel` (`dispatch.rs:110-116`);
- `axc optimize` calls it too (`optimize.rs:280, 333`);
- so does the MCP `bench_variant` tool (`mcp/tools/bench_variant.rs:282`);
- `context.rs:1666-1671` records "raw `prepare_kernel` callers remain UNPROTECTED by design".

r3 makes the requirements part of the module and enforces them on every path.

**1. Carrier: the SPIR-V itself.** The requirements are recovered from the words passed to `prepare_kernel`, so no
caller can drop them:
- **Shuffle:** `OpCapability GroupNonUniformShuffle` in the module (already emitted by §8.2).
- **Subgroup size:** for `@subgroup_size(32)`, the emitter adds one `OpModuleProcessed "axc.required_subgroup_size=32"`.
  This instruction is legal in SPIR-V 1.3 and in Vulkan, and is ignored by drivers. Kernels without the
  annotation emit byte-identical SPIR-V, and their goldens stay unchanged. axc runs no spirv-opt pass, and
  spirv-opt is not even installed on this box. If an external tool strips debug instructions, the requirement is
  lost; see the cross-check below.
- **Vector buffers:** a StorageBuffer block whose member 0 is `OpTypeRuntimeArray` of a 4-component
  `OpTypeVector` with `ArrayStride 16` (§8.1). Its `Binding` decoration names the binding. This is derived from
  the type, so no marker is needed.

**2. Parse once, in `prepare_kernel`.** A new pure function:

```rust
pub(crate) fn scan_kernel_requirements(spirv: &[u32]) -> Result<KernelRequirements, DispatchError>
pub(crate) struct KernelRequirements {
    uses_shuffle: bool,
    required_subgroup_size: Option<u32>,
    vector_bindings: Vec<u32>,   // sorted binding numbers
    workgroup_x: u32,
}
```

It walks the instruction stream: word count in the high 16 bits of each instruction's first word, and opcodes
from the SPIR-V spec. It returns `DispatchError::MalformedSpirv` on a truncated stream. Raw `prepare_kernel`
calls it and then calls a second pure function:

```rust
check_kernel_requirements(&KernelRequirements, &DeviceSubgroupProps) -> Result<(), DispatchError>
```

The second function returns:
- `SubgroupOperationUnsupported { op: "shuffle" }` when the compute stage lacks `VK_SUBGROUP_FEATURE_SHUFFLE_BIT`;
- `SubgroupSizeMismatch { required, found }` when the size is required and the device can provide neither of
  these:
  - `subgroupSize == 32`;
  - `subgroupSizeControl` **and** `computeFullSubgroups` both **enabled at device creation** (r4; see
    point 4a), with `minSubgroupSize ≤ 32 ≤ maxSubgroupSize` and compute in `requiredSubgroupSizeStages`. In that
    case the pipeline requests 32 (point 4). The decision reads `EnabledDeviceFeatures`, not the reported
    features.

  NVIDIA reports 32, and Lavapipe reports min = max = 8, so it is refused;
- `SubgroupLayoutNotLinear { workgroup_x }` (see 4).

Both checks run before `vkCreateShaderModule`. The result is stored as `KernelHandleInner.requirements`. The
cache key stays as is: the words are the key, and the requirements are a function of the words.
`preflight_kernel_support` keeps its coopmat and shared-memory checks and no longer repeats these.

**3. Buffer lengths: checked at every entry point that binds buffers.** A helper
`check_vector_buffer_lengths(&handle.inner.requirements, lens) -> Result<(), DispatchError>` returns
`VectorBufferSizeNotMultipleOf16 { binding, len }`. It runs before any allocation or submit in:
- `dispatch` (through `dispatch_handle`);
- `dispatch_handle`;
- `upload_resident` (`resident.rs:348`), which sizes the resident buffers. `dispatch_resident` then reuses those
  buffers, and `ResidentBuffers` records the handle's cache key; a mismatch is the existing typed error;
- `dispatch_debug_checked` (`dispatch.rs:144`);
- `dispatch_zero_copy` (`context.rs:1088`), using `SharedBufferSet::sizes()`. This is one check inside
  `context.rs`. No file under `crates/axc-py`, `py/` or `external_memory.rs` changes, so §7.6 still holds.

The list was taken from `grep -n "pub fn dispatch_\|pub fn upload_" crates/axc-runtime/src`. A code-review item
for CU2: any new public entry point that binds buffers must call the helper.

**4. Linear lane layout.** Vulkan does not promise that subgroup k holds local invocations `32k … 32k+31`. The
warp-index rule (§4.1) and the ports depend on it, so for `@subgroup_size(32)` it is a stated precondition, and it
is checked:
- **Required size.** The pipeline is created with
  `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo { requiredSubgroupSize: 32 }` and
  `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` when all of these hold:
  - both features were enabled at device creation (4a);
  - 32 lies in `[minSubgroupSize, maxSubgroupSize]`;
  - compute is in `requiredSubgroupSizeStages`;
  - (r4.1) `workgroup_x ≤ 32 × maxComputeWorkgroupSubgroups` (from `VkPhysicalDeviceSubgroupSizeControlProperties`;
    VUID `VkPipelineShaderStageCreateInfo-pNext-02756`, checked in the installed `validusage.json`). If the first three hold but this one does not, the
    result is `DispatchError::WorkgroupExceedsRequiredSubgroupLimit { workgroup_x, required: 32,
    max_compute_workgroup_subgroups }` **before** any pipeline is created; the runtime does not fall back. The
    check is in the pure `check_kernel_requirements` and is tested by AT-3081 with injected properties (for
    example `maxComputeWorkgroupSubgroups = 4`, `workgroup_x = 256` → the error; `workgroup_x = 128` → Ok).

  Otherwise the pipeline uses no flags and no pNext, and the device must report `subgroupSize == 32` (point 2).
  Full subgroups need `workgroup_x % 32 == 0`. Typecheck enforces that for `@subgroup_size(32)`: a workgroup that
  is not `(X, 1, 1)` with `X % 32 == 0` is `HirError::SubgroupSizeWorkgroupShape` (AT-3076b).
- **The probe.** On the first `@subgroup_size(32)` prepare for a given `(device, workgroup_x, spirv_version,
  stage-create config)`, the runtime runs a probe and caches the result on the context. A false entry gives
  `SubgroupLayoutNotLinear { workgroup_x }`.
  - The probe is **hand-built SPIR-V**, emitted with rspirv in `crates/axc-runtime/src/layout_probe.rs`. It
    cannot be an `.axc` kernel, because the language has no `SubgroupId` or `LocalInvocationIndex` builtin.
  - It uses the builtins `SubgroupId`, `SubgroupSize`, `SubgroupLocalInvocationId` and `LocalInvocationIndex`,
    and writes `SubgroupId * SubgroupSize + SubgroupLocalInvocationId == LocalInvocationIndex`, plus
    `SubgroupSize == expected_size`, per invocation for one workgroup of `(workgroup_x, 1, 1)`. (r4.1) The
    expected size is a **parameter** of the probe: `run_layout_probe(&self, workgroup_x: u32, expected_size: u32,
    stage: &StageCreateConfig, spirv_version: u32) -> Result<bool, DispatchError>`. Kernels pass 32; AT-3087g
    passes the size it tests (Lavapipe's `minSubgroupSize`, 8).
  - Its pipeline is built **exactly like the kernel's**: the same `VkPipelineShaderStageCreateInfo` flags, the
    same pNext chain (the required size, or none), and the same SPIR-V version as the kernel's module header.
    A 1.6 module implies a varying subgroup size unless a size is required, so the version matters.
  - It carries **no** `axc.required_subgroup_size` marker, so preparing it cannot recurse into another probe.
  - It is prepared and dispatched **after** the kernel-cache lock is released (phase 2 of `prepare_kernel`,
    `context.rs:1830`). It takes the shared queue and buffer locks as an ordinary dispatch does. The probe result
    cache has its own mutex, held only for lookup and insert, never across the dispatch.
- The probe is evidence, not a spec guarantee, and §14 says so. On NVIDIA it passes; Lavapipe never reaches it,
  because the size check fails first.

**4a. Device creation (r4, BLOCKING-A).** `VUID-VkPipelineShaderStageCreateInfo-pNext-02755` requires the
`subgroupSizeControl` feature to be **enabled** for a required-size pNext, and `…-flags-02784` requires
`computeFullSubgroups` for `REQUIRE_FULL_SUBGROUPS` (`/usr/share/vulkan/registry/validusage.json:14604, 14624`,
cited by the reviewer). Today `context.rs` queries with `VkPhysicalDeviceVulkan12Features` but creates the device by chaining individual
feature structs (timeline, buffer device address, 16/8-bit storage, float16/int8, memory model; the comment at
`context.rs:587-591` explains why: `pNext-02830`). It enables neither feature. That corrects the reviewer's "chains
only the Vulkan 1.2 feature struct"; the conclusion stands. I checked: there is no `Vulkan13Features` and no `subgroup_size_control` anywhere in
`crates/axc-runtime/src`. r4 changes device creation in `context.rs`:
- Query `VkPhysicalDeviceSubgroupSizeControlFeatures` (core in 1.3; `VK_EXT_subgroup_size_control` before that)
  through `vkGetPhysicalDeviceFeatures2`.
- If both `subgroupSizeControl` and `computeFullSubgroups` are reported, chain the **same individual struct**
  into `VkDeviceCreateInfo` with both set.
  - Use the individual struct, not `VkPhysicalDeviceVulkan13Features`. That matches the file's existing pattern,
    which already avoids aggregate structs at device creation. It
    also avoids VUID `pNext-06532`, which forbids chaining both the 1.3 aggregate and the individual struct.
  - When the effective API version (`context.rs:525`) is below 1.3, also enable the device extension
    `VK_EXT_subgroup_size_control`, provided it is present.
  - If neither 1.3 nor the extension is available, enable nothing; the required-size path is then off.
- Record `subgroup_size_control: bool` and `compute_full_subgroups: bool` in `EnabledDeviceFeatures`
  (`coopmat.rs:172`), and read the size properties from `VkPhysicalDeviceSubgroupSizeControlProperties`.
- Point 2 and point 4 decide **on the enabled flags only**.

Tests:
- **AT-3087f**, NVIDIA workstation. A `@subgroup_size(32)` kernel is prepared and dispatched by an `axc bench`
  subprocess with `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`, following the pattern of
  `crates/axc-driver/tests/rewrite_verify_cli.rs:252-290`.
  - The test first asserts that the layer loaded.
  - It then requires **zero** lines containing `Validation Error`. That covers `pNext-02755`, `flags-02784`,
    `pNext-06532` and the device-creation VUIDs.
  - It asserts that the required-size path was taken: a stderr trace line from the runtime under
    `AXC_TRACE_PIPELINE=1`. (r4.1) This is **new code** in `context.rs` (no such variable exists today). When
    the variable equals `1`, pipeline creation prints exactly one line to stderr per created pipeline:
    `axc-trace: pipeline entry=<entry> required_subgroup_size=<32|none> full_subgroups=<true|false> workgroup_x=<X>`.
    AT-3087f greps for `required_subgroup_size=32 full_subgroups=true`. The variable is added to CLAUDE.md's
    env-var list with the CU2 docs.
  - (r4.1) **Positive control.** In the same test, a second subprocess runs a known-bad configuration through
    the test-only entry point: the required-size pNext on a context created with
    `AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL=1`, which makes 4a enable nothing. The test asserts that this run
    **does** print a `Validation Error` naming `VUID-VkPipelineShaderStageCreateInfo-pNext-02755` to the
    captured stream. Without that, zero errors would also be the result of a debug messenger swallowing the
    output. `AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL` is read only by `#[doc(hidden)]` test plumbing.
  - Where r1 let the existing validation test skip when the layer was missing, AT-3087f **fails** when the layer
    is missing. The layer is present on the workstation
    (`/usr/share/vulkan/explicit_layer.d/VkLayer_khronos_validation.json`, package `vulkan-validationlayers`).
    (r4.1) The layer is **required only on the workstation and in CI**. It is not a runtime dependency of axc,
    nothing outside AT-3087f/g loads it, and gx10 is not required to have it (unchecked there).
- **AT-3087g**, CI Lavapipe, which reports both features, with min = max = 8. A `#[doc(hidden)]` runtime entry
  `prepare_kernel_with_required_subgroup_size_for_test(spirv, …, size)` builds a pipeline with
  `requiredSubgroupSize` = the device's `minSubgroupSize` and `REQUIRE_FULL_SUBGROUPS`, for a workgroup of
  `minSubgroupSize` lanes, under the validation layer.
  - It also runs the layout probe at that size.
  - Zero validation errors are required, with the same positive control as AT-3087f.
  - This exercises the device-creation change in CI even though Lavapipe never runs a 32-lane kernel.
  - (r4.1) CI installs the layer: the Lavapipe job's apt line (`ci.yml:87`) adds `vulkan-validationlayers`,
    the package that owns the manifest (`dpkg -S`). AT-3087g **fails, not skips**, when the layer did not load,
    unlike the skip at `rewrite_verify_cli.rs:280-283`.

**5. Cross-check against the sidecar.** Callers that have a sidecar (`prepare_kernel_checked`, `axc bench`, `axc
optimize`, the MCP tools) compare it with the module:
- If `meta.required_subgroup_size` disagrees with the scanned requirement, the result is
  `DispatchError::MetadataSpirvMismatch { field }`. This catches a module that was stripped after compile.
- If `meta.vector_buffers` disagrees with `vector_bindings`, the result is the same error.

The sidecar fields `required_subgroup_size: Option<u32>` and `vector_buffers: Vec<u32>` are skip-serialized when
empty. A sidecar that carries either gets **schema_version 5**, and the loader accepts {1..5}. Every other
sidecar stays at 4, byte-identical. The bump is still useful: an old runtime refuses a schema-5 sidecar instead of
reading it as if the requirements were absent.

**Tests (r3: the unchecked entry points are covered).** AT-3081 tests the pure functions with injected
properties. AT-3087, AT-3087b and AT-3087c run on Lavapipe through the paths that bypassed r2's preflight. AT-3087d
is the cross-check, and AT-3087e the linear-layout probe.

### 7.5 Relation to the existing Vulkan runtime and the engine's planned API
`dispatch_once` mirrors `VulkanContext::dispatch`. The CUDA nouns `DeviceBuffer`, `BoundKernel` and
`CommandStream { dispatch, timestamp, submit_and_wait }` match the engine DESIGN.md plan, so a later facade is
mechanical. Neither the Vulkan multi-dispatch API (spike branch only) nor the facade is built here.

### 7.6 `crates/axc-py` and zero-copy
Not touched. No file under `crates/axc-py`, `py/` or `crates/axc-runtime/src/external_memory.rs` changes.

---

## 8. New language features (stage CU2, both backends)

### 8.1 `vload4` — one 16-byte load into four local-array elements
The language has no vector or tuple types. Rather than add a type system feature, `vload4` is a **statement
builtin**, following the precedent of `coopmat_store` and `workgroup_barrier`. It writes into a local array, and
both NVVM and the Vulkan driver promote constant-indexed local arrays to registers.

```
vload4(dst, dst_at, src, vec_index);
```
- `dst`: a local `array[T, N]`, T ∈ {u32, i32, f32}.
- `dst_at`: an integer **literal** with `dst_at + 4 ≤ N` (checked statically).
- `src`: a `readonly_buffer[T]` or `buffer[T]` with the same T (not `writeonly`).
- `vec_index`: a `u32` expression counted **in 16-byte units**. It reads elements `4·v … 4·v+3`, so alignment
  holds by construction given 16-byte binding offsets.
- Out of range is undefined, as for scalar reads.

Typecheck errors: `Vload4DstNotLocalArray`, `Vload4DstIndexNotLiteral`, `Vload4DstOutOfRange`,
`Vload4ElemTypeMismatch`, `Vload4UnsupportedElemType`, `Vload4WriteonlySource`, and (r3)
`Vload4BufferUsedByOtherAccess { buffer, other: &'static str, span }`.

**r3: one access form per buffer.** I counted the codegen `access_chain` sites:
- body.rs: 4. Sites 2493 and 2526 are the scalar buffer read and write.
- buffers.rs: 1.
- coopmat.rs: 7.
- coopmat2.rs: 1.
- q4_0.rs: 3. These are the `ptr_read_u8_zext`/`ptr_read_u16_zext` byte reads.
- local.rs: 2 and shared.rs: 2. These are not buffers.

Retyping a buffer to `RuntimeArray v4T` would silently change the stride for every buffer site except body.rs's
two. So r3 does not touch those sites. A buffer that is the `src` of any `vload4` may otherwise be used only by:
- scalar `buf[i]` reads and writes;
- `vload4`.

Any use in a coopmat or coopmat2 load or store, a `ptr_read_*` builtin, a `decode` function, or as a `CoopMatrix`
binding is rejected by `Vload4BufferUsedByOtherAccess`, naming the other use. `--debug` on any kernel that uses
`vload4` is rejected by the driver (`DebugChecksVectorBufferUnsupported`), because the debug instrumentation
reads buffers through its own access chains. The check runs in typecheck over the whole kernel, after all statements are typed, because the order of
uses does not matter. AT-3076c has one negative case for each of `ptr_read_u8_zext`, `coopmat_load`, and
`--debug`. For `--debug` the rejection comes from the driver: `DebugChecksVectorBufferUnsupported`. Only body.rs
(the two buffer sites) and buffers.rs (the declaration) change for vload4.

**r4: the compiler zero-initialises `vload4` destinations on SPIR-V (W-E).** Any local array that is the `dst` of a
`vload4` is declared as `OpVariable %ptr_Function_arr Function %null_arr`, with an `OpConstantNull` initialiser,
which Function-storage variables allow. Every other local array is unchanged, so kernels without `vload4` stay
byte-identical. CUDA already emits `= {}` for every local array. The two backends therefore agree by construction
for an array's **first** use, and AT-3077 checks for the initialiser. (r4.1 correction) Local arrays are declared at
function top level, so the initialiser zeroes **once per invocation**, not once per loop iteration. mv.cu re-zeroes
`v` on every iteration (mv.cu:254, 462). The ports therefore **keep the explicit in-loop zero-fill**
(`l[0..4] = 0` before each conditional `vload4`) to match mv.cu. Without it, inactive lanes would carry the previous
iteration's values: deterministic and the same on both backends, but not mv.cu's semantics. A general
definite-assignment analysis for other local arrays is still out of scope.

**r3 (kept): zero-fill is explicit in ports and fixtures.** CUDA emits `T l[N] = {}`. SPIR-V Function-storage
arrays without an initialiser are undefined until written, so an element that a lane never writes is undefined on
SPIR-V. The `mv.cu` designs zero `v` for
inactive lanes and then shuffle it (mv.cu:243-247, 458). The `.axc` ports and the AT-3084/3085/3088 fixtures
therefore write `l[0..4] = 0` explicitly before the conditional `vload4`. The two backends are then bit-exact by
construction, not by luck. A review item for CU2 and CU3: every local array that is read after a conditional
write must be zero-filled in source. The compiler does not check this; a definite-assignment analysis is out of
scope. (§5.3's CUDA `= {}` stays, as defence in depth.)
HIR: `HirStmt::VectorLoad4 { local_array_id, dst_at: u32, buffer_binding: u32, param_position: u32, vec_index: HirExpr, span }`.

**SPIR-V lowering.** A buffer used by any `vload4` is declared with block member
`OpTypeRuntimeArray %v4T` and `ArrayStride 16`, instead of `%T` with `ArrayStride 4`.
- `vload4`: `OpAccessChain %ptr_v4T %var %c0 %v`, then `OpLoad %v4T`, then 4 × `OpCompositeExtract`, each stored
  into the local array.
- Scalar `buf[i]` on such a buffer: `OpAccessChain %ptr_T %var %c0 (i >> 2) (i & 3)` (`OpShiftRightLogical`,
  `OpBitwiseAnd`). Access chains may index vector components in StorageBuffer.
- Required capabilities: core `Shader` only, so it works on Lavapipe.
- The binding's byte length must be a multiple of 16 (detected from the module and checked at every Vulkan
  dispatch entry point, §7.4; CUDA `bind` enforces it too), so no scalar access lands in a partially covered vector.
- Kernels that do not use `vload4` emit byte-identical SPIR-V.

**CUDA lowering:** see §6, through a `const uint4*` / `const int4*` / `const float4*` cast of the parameter.
CU3's SASS check expects `LDG.E.128`.

### 8.2 `subgroup_shuffle`, `subgroup_shuffle_xor`
- `subgroup_shuffle(v: T, lane: u32) -> T` and `subgroup_shuffle_xor(v: T, mask: u32) -> T`, T ∈ {u32, i32, f32}.
  64-bit values are shuffled as two halves; 64-bit shuffles need `shaderSubgroupExtendedTypes` on Vulkan and are
  deferred.
- **Semantics:** every lane of the subgroup must execute the call. The uniformity analysis requires control level
  ≥ Warp and the `PartialWarp` rule applies. The result is lane `lane`'s `v`. A source lane ≥ the subgroup size
  gives an undefined value on SPIR-V; on CUDA it gives lane `lane % 32`, a refinement.
- **SPIR-V:** `OpGroupNonUniformShuffle %T %scope_subgroup %v %lane` and `OpGroupNonUniformShuffleXor`. Capability
  `GroupNonUniformShuffle`, core in SPIR-V 1.3, so no extension. The device must report
  `VK_SUBGROUP_FEATURE_SHUFFLE_BIT` in `subgroupSupportedOperations` for the compute stage (§7.4). NVIDIA and
  Lavapipe both report it on the workstation.
- **CUDA:** `__shfl_sync` / `__shfl_xor_sync` with `0xffffffffu` (sm_30+, so within the sm_80 minimum).
- `subgroup_shuffle_down` is not added: `subgroup_shuffle(v, lane + 1u32)` expresses it. The `q6_v14` realignment
  uses exactly that, and lane 31's result is unused there.

### 8.3 `@subgroup_size(32)`
- Annotation with literal 32 only; any other value is `HirError::UnsupportedSubgroupSize`. The workgroup must be
  `(X, 1, 1)` with `X % 32 == 0`, else `HirError::SubgroupSizeWorkgroupShape`. Field
  `KernelAnnotations.required_subgroup_size: Option<u32>`.
- SPIR-V: one `OpModuleProcessed "axc.required_subgroup_size=32"` (r3), plus the sidecar fields (schema 5).
  `prepare_kernel` enforces it on every path (§7.4): size check, required-size pipeline creation where supported,
  and the linear-layout probe.
- On CUDA it is always satisfied.
- It feeds `SubgroupFacts { size: Some(32), linear: true }` for the SPIR-V uniformity warnings. That is sound
  because the runtime refuses to run the kernel where those facts do not hold (§7.4 points 2 and 4).

**Lavapipe:** subgroup size 8 on this box. Kernels with `@subgroup_size(32)` are refused with
`SubgroupSizeMismatch`, a typed error, not a silent skip. Shuffle and vload4 semantics are still tested on
Lavapipe in CI with size-agnostic fixtures that use `subgroup_size()` (AT-3086, AT-3088).

---

### 8.4 Constant-expression folding in `@workgroup` and `for` steps (r4.5, rewritten in r4.6)

**Why.** It lets the ports derive the warp count and workgroup size from their holes (W3), so an inconsistent
assignment cannot be expressed.

**Where it applies: exactly two sites.**
- **`@workgroup` arguments.** The parser's shared `parse_annotation_arg` is not changed. When the annotation name
  is `workgroup`, the parser calls a new `parse_workgroup_arg` for each argument. Every other annotation
  (`@complexity`, `@precondition`, `@optimization_log`, `@strategy`, …) parses exactly as today and can never
  contain the new node, so rewrite-verify, log-opt and the annotation comparisons are unaffected. Commas between
  `@workgroup` arguments stay optional, as today. An argument is the maximal sequence
  `term (('*' | '/') term)*`, so `@workgroup(8 * 2 1 1)` is three arguments.
- **`for` steps.** These are `past::Expr` in `typecheck.rs` (`:2116-2182`).

Body expressions are **not** folded. For example, `gid(0) / (?lr * 2)` is still a non-literal divisor. The
warp-index and block-index rules (§4.1) need a literal, so such a body is conservatively Varying.

**AST.**
- New variant `AnnotationArg::ConstExpr(Spanned<ConstExpr>)`, with:
  - `ConstExpr { first: ConstTerm, rest: Vec<(ConstOp, ConstTerm)> }`;
  - `ConstOp { Mul, Div }`;
  - `ConstTerm { Int { value: i128, suffix: Option<IntSuffix> }, Hole { name: String } }`.
- It is produced **only** when at least one operator is present. A lone literal or a lone `?hole` keeps today's
  `AnnotationArg::Int` / `AnnotationArg::HoleRef`, so every existing source parses to the identical AST.
- For `for` steps, no new node is needed: the existing `past::Expr` binary chain is accepted when it has the shape
  above.

**One folding function, used by every path.** In `axc-hir`:

```rust
pub fn fold_const_expr(e: &ConstExpr, hole: &dyn Fn(&str) -> Option<i64>) -> Result<u32, ConstExprError>
```

The for-step site converts its `Expr` chain to a `ConstExpr` first, then calls the same function.

```rust
pub enum ConstExprError {
    NonExactDivision { lhs: u64, rhs: u64 },
    OutOfRange { what: ConstRangeReason },   // Negative | Zero | DivByZero | Overflow
    UnresolvedHole { name: String },
    BadSuffix { suffix: String },
}
```

Rules:
- Terms are integer literals in any form the lexer accepts for a single literal today, hex included.
- A suffix must be absent or `u32`; any other suffix is `BadSuffix`. The result has no suffix and is a u32.
- A negative term is `OutOfRange(Negative)`. This covers a literal `-64`, which the annotation parser already folds
  to `Int(-64)`, and a negative hole value, whether substituted textually or supplied through `hole`. There is
  never an `i64 → u64` cast.
- Evaluation is left to right with **checked** arithmetic. Every operand and every intermediate must be at most
  `u32::MAX`, else `OutOfRange(Overflow)`; nothing panics in debug builds.
- `x / 0` is `OutOfRange(DivByZero)`. A division that leaves a remainder is `NonExactDivision`, which makes
  `?lr / 32` a checked statement that LR is a multiple of 32.
- A final value of 0 is `OutOfRange(Zero)`.

**Error enums per site.**
- `@workgroup`: `HirError::WorkgroupConstExpr { dim: u8, error: ConstExprError, span }`, raised in `lower.rs`.
- `for` step: `TypecheckError::ForStepConstExpr { error: ConstExprError, span }`, raised in `typecheck.rs`. A
  non-u32 suffix there is still reported as the existing `TypecheckError::ForStepNotU32`, as for a single literal
  today.
- Parentheses: one outer `( … )` around a step is accepted, as today. Nested parentheses and parentheses inside a
  `@workgroup` argument are `ForStepNotConstant` / a parse error. A unary minus in a step stays
  `ForStepNotConstant`, as today.
- The step must still be a constant after substitution. A `?hole` in a step cannot reach typecheck, because body
  holes do not parse before substitution.
- Enumerator (span-less): `EnumerateError::WorkgroupConstExpr { dim, error }` and
  `EnumerateError::SubgroupSizeWorkgroupShape { x, y, z }`. Their `Display` text contains the variant name, so the
  CLI and MCP tests can assert on it.

**The two parse paths: one rule.**
- **Textual path.** This covers `axc compile --strategy-value`, MCP `bench_variant` / `compile_variant`, **MCP
  `grid_search`**, the identity script and the CU3 harness. MCP `grid_search` (r4.7 correction) parses the
  unsubstituted source only to discover holes. It benches each variant through `bench_variant::handle`
  (`mcp/tools/grid_search.rs:322`), which is the textual path, and it never calls `resolve_single_variant`. Holes are substituted as text before lexing, so a `ConstExpr` holds only
  `Int` terms, and `lower.rs` folds it immediately with a `hole` callback that always returns `None`.
- **HIR-level path.** This covers `axc optimize` only. It parses and lowers the unsubstituted source and then
  resolves each variant with `enumerator::resolve_single_variant`.
  - In `lower.rs`, a `ConstExpr` with `Hole` terms sets `wg_has_holes = true` (placeholder 1, as for a `HoleRef`
    today).
  - The expression is stored in a new field `KernelAnnotations.workgroup_exprs: [Option<ConstExpr>; 3]`.
  - (r4.7) A **lone `?hole` dimension** is also stored there, as the one-term expression
    `ConstExpr { first: Hole { name }, rest: [] }`. Today `extract_workgroup_dim` (`lower.rs:1086-1087`) maps
    `HoleRef` to the placeholder 1 and drops the name. Storing it gives every hole-bearing dimension the
    `fold_const_expr` u32 range check. Today `resolve_wg_dim` does `value as u32`, so `?[4294967360]`
    silently truncates to 64 on the optimize path, while the textual path reports an overflow.
  - Its hole names are registered as used, so `UnusedStrategyHole` and `UndefinedStrategyHole` see them.
  - `resolve_single_variant` then computes each dimension as follows:
    - a dimension with `workgroup_exprs[d] = Some(e)` is `fold_const_expr(e, |n| assignment.get(n))`, with the
      same function and the same errors, mapped to `EnumerateError::WorkgroupConstExpr`;
    - a lone-`HoleRef` dimension resolves the same way, by **its own hole name**, through its one-term expression.
      **This is a behaviour change and a bug fix (r4.7 correction).** The legacy lookup only ever read the keys
      `workgroup_x`/`_y`/`_z`. `examples/two_pass_reduce.axc` and the fixture of AT-3014 use `?WG`, and other test
      fixtures use `?wg_x`, `?wg_size`, `?x`, `?a`, `?b` and `?n`. `axc optimize` therefore silently benchmarked
      those kernels at workgroup size 1, while the shared length and the written artifact used the hole value.
      The identity script does not cover this, because it uses the textual path, so a dedicated test does
      (§0.5 item 5). The CHANGELOG gets a **Fixed** line: "`axc optimize` benchmarked kernels whose `@workgroup`
      hole is not named `workgroup_x/y/z` at workgroup size 1".
    - a literal dimension stays as it is.
  - The legacy convention-key lookup (`resolve_wg_dim("workgroup_x")`, `enumerator.rs:226`) is replaced by this
    rule. A variant's workgroup can therefore never be taken from a hole name that the annotation does not
    reference.

**Ordering.** On both paths the folded value is written into `KernelAnnotations.workgroup` **before** any of the
following reads it:
- `validate_workgroup_dims` (zero and the 1024 cap; on the HIR-level path this check is re-run per variant in
  `resolve_single_variant`);
- the §8.3 `SubgroupSizeWorkgroupShape` check (likewise re-run per variant, §0.5 item 3);
- `analyze_uniformity` (block-index form, warp-index form, `PartialWarp`);
- SPIR-V `LocalSize`;
- the CUDA `__launch_bounds__` and `blockDim`;
- the metadata sidecar.

**Tests** (§0.5 item 5):
- each `ConstExprError` case;
- folding goldens: `@workgroup(8 * 2, 1, 1)` is byte-identical to `@workgroup(16, 1, 1)`;
- a for-step chain;
- a mixed-suffix case and a negative hole value;
- (r4.7) left-to-right associativity, at both sites: `8 / 4 * 2` folds to 4, and `16 / 3 * 3` is
  `NonExactDivision`;
- (r4.7) `@workgroup(?WG, 1, 1)` with `?WG: [32, 64]` through an `axc optimize` subprocess runs each variant at
  workgroup 32 and 64 (`AXC_TRACE_PIPELINE`), not at 1, using `two_pass_reduce.axc`;
- (r4.7) `?workgroup_x: [4294967360]` on the optimize path → `EnumerateError::WorkgroupConstExpr` (`Overflow`),
  not 64;
- `4294967295 * 4294967295 * 2` → `Overflow` with no panic in a debug build;
- `@complexity(O(n * m))` unchanged;
- byte-identity of every source that does not use the feature;
- **equality of measured, checked and written sizes.** A kernel with `@workgroup(?wgx * 2, 1, 1)` and
  `?wgx: [16, 32]` (no body holes) goes through an `axc optimize` subprocess (the HIR-level path) and through MCP
  `grid_search` (the textual path). For
  each variant, three values must all equal 32 or 64:
  - the workgroup the runtime built the pipeline with (`AXC_TRACE_PIPELINE=1`, `workgroup_x=`);
  - the value the shape and limit checks saw (from the report);
  - the `LocalSize` of the written artifact.

**What the ports can use.** Body holes, such as `?lr` in an expression or a step, do not parse before
substitution: `axc compile examples/q4k_matvec_v32.axc` without values gives 7 parse errors today. So the ports
run **only** through the textual path, not through `axc optimize` or MCP `grid_search`, and no AT is written
against those two for the ports.

### 8.5 Problem-size guards in the ports (r4.5, rewritten in r4.6)
**Why.** The ports need `K % 256 == 0` (`q4k_matvec_v32`: whole Q4_K super-blocks) and `K % 2048 == 0`
(`q6k_matvec_v14`: the §11 row alignment), and `M ≥ 1`. The M3.18 `@precondition` grammar has no `%`, so r3's
`@precondition` item is **dropped**.

**In-kernel guards.** Both are Dispatch-level conditions on scalar params, so they are uniformity-clean:
1. **At kernel entry,** before anything else: `if m == 0u32 { return; }`. Without it, the row clamp
   `row = m - 1` wraps to `u32::MAX` and the loads go far out of bounds.
2. **After `team`, `row` and `live` are computed, and before the first collective, shuffle or barrier:**

   ```
   if k % 256u32 != 0u32 {                         // q6: k % 2048u32
       if local_invocation_id(0u32) % LR == 0u32 {  // one writer lane per team
           if live { y[row] = f16_bits_to_f32(0x7E00u32); }   // live == (row < m): never past y
       }
       return;                                     // whole-dispatch level: outside the lane-level ifs
   }
   ```

   - With R rows per team, the writer does this for each of its rows `i` with `team·R + i < m`. The `picks_x32`
     geometries all use R = 1.
   - Nested `if`s are used because HIR rejects `and` in an `if` header (`UnsupportedShortCircuitInHeader`).
   - The `return` sits directly in the Dispatch-level guard body, so it adds only a Dispatch-level lane-exit cap
     (§4.1). The later shuffles and barrier keep their levels, and `PartialWarp` is unaffected.

**What this covers.** Every path that runs the ports, which is only the textual path (§8.4): `axc compile
--strategy-value` plus any runtime, MCP `bench_variant`, and the CU3 harness. A wrong K yields all-NaN rows, never
a plausible wrong answer. A wrong M = 0 yields no work and an untouched `y`.

**Timing hazard.** A guarded launch returns almost at once, so a time taken without an output check would look
like a large speedup.
- The CU3 harness checks every tensor against the oracle **before** timing (§11). It refuses any output with a
  NaN, and it checks on the host first: `check_q6_row_alignment` (K % 2048) and a new `check_q4_k` (K % 256).
  Both have non-test callers in the harness.
- `axc optimize` and MCP `bench_variant` report times as they do today. A run without an output check (no
  oracle, or `--correctness none`) carries `correctness: "unchecked"` in its report, as it does today, and such a
  time is not a valid measurement for the ports.
- The engine's genome fitness path lives in the engine repository, outside this design's scope. The same rule
  applies there, and it is noted for the engine.

## 9. Tolerances and the oracle

There is no `@equiv_fp_tol`; tolerances are verifier-owned. Element-wise **relative** bounds are not used for
outputs that can be near zero (pessimistic warning).

| Output class | CUDA vs CPU reference | CUDA vs Vulkan |
|---|---|---|
| integers, bools, f16 patterns from exact conversions (NaN excluded) | bit-exact | bit-exact |
| single f32 ops without `a*b+c` chains (CPU leg uses `fmad=false`) | bit-exact; `expf` ≤ 2 ULP | `Ulp{2}`; `exp` ≤ 3+2\|x\| ULP |
| f16 rounding results (non-NaN) | bit-exact vs CPU RNE | ≤ 1 f16 ULP |
| float reductions over n values | \|a − ref\| ≤ 4·n·2⁻²⁴·Σ\|vᵢ\| (f32), with `ref` in f64 | same bound between the two |
| Q4_K / Q6_K matvec | normwise ‖y − y_ref‖₂/‖y_ref‖₂ ≤ 1e-5 vs the f64 oracle (E0 criterion) | per row \|a − b\| ≤ 1e-5·Σₖ\|wₖxₖ\| (the existing `max_rel_diff_combined` with `q4km_abs_dot_scale` / `q6k_abs_dot_scale`) |

The f64 matvec oracle accumulates in f64 and may reuse the dequantisation code of `q4km_oracle.rs` /
`q6k_oracle.rs`.
- **Synthetic data:** seeded bytes with `d`/`dmin` forced to finite f16 values in [2⁻¹⁰, 2⁻⁴], and x uniform in
  [−1, 1].
- **Real data (CU3):** the GGUF tensors, plus E0's x vectors and reference outputs (`e0/results/ref`).

---

## 10. Test plan

Rules:
- No mocked GPU execution.
- Every rejected construct has a negative test.
- Memory per test ≤ 1 GiB (`set_process_alloc_cap(1 GiB)` in the test harness). The CU3 measurement harness
  (`examples/matvec_pass.rs`) is not a test. It holds up to about 4.7 GB of weights (pass C) and sets its own cap
  of **8 GiB** with `set_process_alloc_cap(8 << 30)`. That is under the 40 GiB runtime default and well under
  hard rule 1's 50 GB. On GB10 it also bounds host RAM, which is the same pool.
- **What the no-mock rule allows (r3).** Some ATs check host-side accounting or selection logic with injected
  tables. They do **no** GPU execution and claim nothing about GPU behaviour, so they are host-logic unit tests,
  not GPU mocks:
  - AT-3058 to AT-3062: the loader version table, arch selection from injected lists, option assembly, and the
    allocation cap with a fake driver table that fails the test if it is ever called;
  - AT-3081: the Vulkan requirement checks with injected subgroup properties;
  - the pure parts of AT-3087 (`scan_kernel_requirements` on golden words).

  Every behaviour these tests model also has at least one real-GPU AT: AT-3063 onwards on CUDA, and AT-3087 to
  AT-3087e on Lavapipe or NVIDIA.
- **"Passes in CI"** means a green **pull-request** CI run on the CU branch. QA attaches the run's URL, and the
  job log must show the named tests executing. A local `cargo test` run does not count, and neither does a run
  on a push to a branch with no PR. (The Dec 2026 audit found CI was never green, so this is stated
  explicitly.)
- QA attaches the full test output of every GPU command, showing executed test names and the `N passed` count.
  The expected counts are written in the CU1b/CU2 deltas.

**Gating (CRITICAL-7).**
- CUDA tests are `#[ignore]` and return early only when `AXC_ENABLE_CUDA_TESTS` is unset. If it is set and CUDA
  cannot be initialised, the test fails.
- **Feature guard:** `crates/axc-driver/tests/cuda_feature_guard.rs` is always compiled. It panics when
  `AXC_ENABLE_CUDA_TESTS=1` and the crate was built without `--features cuda`, so the green-with-zero-tests case
  is impossible.
- **Differential tests** (`cuda_differential.rs`, `#![cfg(feature = "cuda")]`):
  - if neither variable is set, return early;
  - if exactly one of `AXC_ENABLE_CUDA_TESTS` / `AXC_ENABLE_GPU_TESTS` is set, fail;
  - the Vulkan leg must be the NVIDIA ICD: `vendorID == 0x10DE` and `subgroupSize == 32`, else fail. Lavapipe is
    never a differential leg.
- **QA commands (workstation, CU1b):**
  ```
  cargo test --workspace                                   # CI-equivalent, no GPU variables
  AXC_ENABLE_CUDA_TESTS=1 cargo test -p axc-runtime-cuda -- --ignored
  AXC_ENABLE_CUDA_TESTS=1 AXC_ENABLE_GPU_TESTS=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json \
      cargo test -p axc-driver --features cuda -- --ignored --skip at_3002
  # (r4.3) --skip at_3002: a pre-existing debug-build CPU-reference test that takes ~14 minutes and is unrelated
  # to CUDA; CI's Lavapipe job still runs it. QA records the `test result` lines of every binary.
  # AT-3069 (r3: exact). Test file crates/axc-runtime-cuda/tests/cuda_short_circuit.rs, test fn
  # at_3069_short_circuit_overshoot. It needs only AXC_ENABLE_CUDA_TESTS (no Vulkan) and lives in the runtime crate,
  # with axc-driver as a dev-dependency to compile the fixture, so no feature flag is needed.
  BIN=$(cargo test -p axc-runtime-cuda --test cuda_short_circuit --no-run --message-format=json \
        | jq -r 'select(.reason=="compiler-artifact" and .target.name=="cuda_short_circuit" and .executable!=null) | .executable')
  AXC_ENABLE_CUDA_TESTS=1 compute-sanitizer --tool memcheck --error-exitcode 1 \
      "$BIN" at_3069_short_circuit_overshoot --exact --ignored --nocapture --test-threads=1
  # pass = exit 0, sanitizer "ERROR SUMMARY: 0 errors", libtest "1 passed"; "0 passed" is a failure
  ```
  `jq` and `compute-sanitizer` are present on both the workstation and gx10. The test asserts that it ran, by
  printing `AT-3069 executed` and checking the output values, so a filter typo cannot pass silently.
- **CI:**
  - It builds both new crates without CUDA, runs clippy with and without `-p axc-driver --features cuda`, and runs
    every codegen golden, negative test, uniformity test, runtime unit test and CLI test.
  - Lavapipe runs the SPIR-V shuffle and vload4 semantics tests and the AT-3087 entry-point tests (CU2). The CI
    Lavapipe job sets `AXC_LAVAPIPE_LEG=1` for them (AT-3087 gating).
  - **AT-3055 budget (r3).** r2 ran a nested `cargo test` in a temporary target directory. On CI that means a
    cold build of rspirv, ash and the rest. A nested cargo in the same target directory would instead block on
    the build lock the outer `cargo test` holds. r3 drops the nesting and makes AT-3055 a CI shell step in the
    Linux Lavapipe job, run after `cargo test --workspace`:

    ```
    set +e
    out=$(AXC_ENABLE_CUDA_TESTS=1 cargo test -p axc-driver --test cuda_feature_guard 2>&1); rc=$?
    set -e
    echo "$out"
    test "$rc" -ne 0
    grep -qF 'AXC_ENABLE_CUDA_TESTS=1 but axc-driver was built without --features cuda' <<<"$out"
    grep -qE 'test result: FAILED\. 0 passed; 1 failed' <<<"$out"
    ```

    r4 changes this step so it cannot pass by accident (W-C). A bare `!` passed on any non-zero exit, including
    a build failure or a missing test target, and under `bash -e` a `!` line that is not last never fails the
    step. The step now requires all three:
    - a non-zero exit;
    - the guard's **exact** panic text. `cuda_feature_guard.rs` panics with exactly that string, and AT-3055 pins
      it;
    - libtest's one-failure summary.

    It reuses the artifacts already built, with the same features and profile, so it costs seconds. QA runs the
    same lines on the workstation.
  - The existing guarded self-hosted NVIDIA job (`ci.yml:132-157` pattern) gets a step running the two CUDA
    commands above, inert until a runner is online.
  - **Deferred follow-up (Q4):** a CI job that installs the pinned `nvidia-cuda-nvrtc-cu12` wheel and compiles
    every eligible example with NVRTC, with no GPU.

**Fixtures** (`crates/axc-driver/tests/fixtures/cuda/`): `cu_int_ops`, `cu_overflow_probe` (runtime-input
probes), `cu_float_ops`, `cu_casts` (incl. i8 buffers), `cu_control`, `cu_subgroup`, `cu_params` (incl. f16 and
u64/f64 scalars), `cu_short_circuit`, `cu_barrier` (race-free: each lane writes its own shared slot, barrier,
reads a different slot; replaces `workgroup_barrier_demo`, which races), `cu_inc_chain`, `cu_f16_storage`,
`cu_names` (kernel `expf`, locals `int`, `threadIdx`). Plus `examples/q4k_matvec_warp.axc`: the E0 `sg_S1_R1`
design with M and K as scalar params, and a provenance comment naming the engine generator.

---

## 11. Staging and acceptance criteria

### CU1a — codegen half (CI-testable, no GPU)
- **Scope:** `axc_hir::uniformity` and `axc_hir::limits`; SPIR-V-path warnings; `axc-codegen-cuda` (every S/S\*
  row of §6, support check, arena, mangling, meta, goldens); driver `--target cuda`; CLI.
- **ATs:** AT-3040 … AT-3055.
- **Exit:**
  - all of these pass in CI;
  - SPIR-V output byte-identical for every example and golden;
  - every example that compiled to SPIR-V before still compiles (including `two_pass_reduce`).

### CU1b — runtime half (workstation GPU)
- **Scope:** `axc-runtime-cuda` (§7.1–7.3) and the differential suite.
- **ATs:** AT-3056 … AT-3075.
- **Exit:**
  - the QA commands of §10 pass with attached logs;
  - Q4_K warp matvec normwise ≤ 1e-5 on CUDA;
  - cross-backend bound met;
  - timing reported, no threshold. This is the scalar plateau design: correctness only.
- CU1a and CU1b together are the first merge.

### CU2 — vector loads, shuffle, `@subgroup_size` (both backends)
- **Scope:** §8, §7.4.
- **ATs:** AT-3076 … AT-3093.
- **Exit:**
  - `spirv-val` clean;
  - Lavapipe semantics tests pass in CI;
  - NVIDIA Vulkan and CUDA differential pass on the workstation;
  - the `mv.cu` designs `q4_v32` and `q6_v14` are written as `.axc` examples (`examples/q4k_matvec_v32.axc`,
    `examples/q6k_matvec_v14.axc`, with LR/BD as `@strategy` holes) and pass the f64 oracle on synthetic data on
    both backends.

### CU3 — Spark performance against the hand-written kernels
- **Where and how:** on `gx10`, inside `~/axiom-compute` and `~/axiom-llm-engine` (rsync copies) only. No sudo.
  Never `ssh dgx`. Timed runs only when the idle gate passes.
- **Harness:** `crates/axc-runtime-cuda/examples/matvec_pass.rs`. It reads tensors from the GGUF, given E0's
  `tensors.txt` format: `name type K M offset bytes`. **Column order (r3):** `tensors.txt` gives K before M, for
  example `output.weight Q6_K 4096 151936 …`, which is K = 4096 and M = 151936. The tables here, `mv`'s
  `--classes` argument (`Q%d_K:M:K`, mv.cu:777) and `picks_x32.txt` all write **M first**. So "Q4_K 12288×4096"
  means M = 12288, K = 4096. Every tensor gets its own buffer padded by 256 bytes, as `mv.cu` does. x and the f64
  oracle are as in E0-CUDA. The harness sets its own allocation cap of 8 GiB (§10).
- **q6_v14 alignment precondition (r3).** `q6_v14` loads 16-byte vectors at a row base of `row · bpr · 210` bytes,
  where `bpr = K / 256` (mv.cu:452-458). Those loads are aligned only if `bpr % 8 == 0`, because
  `210 · 8 = 1680 = 16 · 105`. In the `.axc` port, `vload4`'s index is counted in 16-byte units from the buffer
  start, so a misaligned row would read the wrong bytes. That is a silent wrong result, not a fault. The
  precondition is checked in three places:
  - in the kernel: an `@precondition` on `q6k_matvec_v14` that states `K % 2048 == 0`, written in the M3.18
    predicate grammar (functional form, as in `examples/fuzz_unsat.axc:13`), so that `axc verify` fuzzing
    respects it. If that grammar cannot express `%`, this item is dropped and the CU2 delta says so; the harness
    check below remains the gate;
  - in the harness: before the first launch, a tensor that violates it is `MatvecPassError::Q6RowAlignment`,
    a hard error;
  - in the example's host oracle test (AT-3085b): one case with K = 2304 (bpr = 9) must be refused.

  All Spark Q6_K shapes satisfy it: K = 4096 gives bpr = 16, and K = 12288 gives bpr = 48. `q4_v32` has no such
  condition, because its 144-byte blocks are 16-byte multiples.
- **Reference:** `axiom-llm-engine/experiments/e0_cuda/mv.cu` at `d68695e`, built with
  `nvcc -O3 -std=c++17 -Xcompiler -fopenmp mv.cu -o mv` on gx10.
- **Fixed in advance (shapes, variants, metric):**

  | Pass | Tensors | `.axc` kernel and geometry | `mv.cu` reference variant |
  |---|---|---|---|
  | A: Q4_K 12288×4096 | all 72 | `q4k_matvec_v32`, LR = 160, BD = 160 | `q4_v32_lr160_r1_x32_bd160` |
  | B: Q6_K 4096×12288 | all 18 | `q6k_matvec_v14`, LR = 384, BD = 384 | `q6_v14_lr384_r1_x32_bd384` |
  | C: whole token | all 253, file order | per class the same geometry as `results/picks_x32.txt` | `mv` with `--token results/picks_x32.txt` |

- **Metric:** whole-pass time with CUDA events, one launch per tensor back to back, 3 warm-up passes, then
  **21** timed passes, upper median. This is E0-CUDA's final-series method. `mv` defaults to 12 reps
  (mv.cu:737), so `--reps 21` is always passed explicitly.
- **Exact reference commands (r3).** Run on gx10 in `~/axiom-llm-engine/experiments/e0_cuda`. `run.sh NAME args…`
  applies the idle gate, logs idleness to `results/NAME.idle.txt`, and runs `./mv <model> tensors.txt ../e0/results/ref
  --out results/NAME.jsonl args…`. Round r is 1, 2 or 3.
  ```
  ./run.sh cu3_A_r$r --variants q4_v32_lr160_r1_x32_bd160 --classes Q4_K:12288:4096 --reps 21   # pass A
  ./run.sh cu3_B_r$r --variants q6_v14_lr384_r1_x32_bd384 --classes Q6_K:4096:12288 --reps 21   # pass B
  ./run.sh cu3_C_r$r --token results/picks_x32.txt --reps 21                                    # pass C
  ```
  The `.axc` side runs the same passes in `~/axiom-compute`:
  ```
  AXC_ENABLE_CUDA_TESTS=1 cargo run --release -p axc-runtime-cuda --example matvec_pass -- \
      --model ~/models/axiom-engine/Qwen3-8B-Q4_K_M.gguf --tensors ../axiom-llm-engine/experiments/e0_cuda/tensors.txt \
      --pass A|B|C --reps 21 --warmup 3 --idle require --out .pipeline/benchmarks/cuda/cu3_<pass>_axc_r$r.json
  ```
  For pass C, `--pass C` reads the per-class geometry from `picks_x32.txt` (path flag `--picks`, defaulting to the
  engine copy). The harness maps each `q4_v32_lrL_r1_x32_bdB` or `q6_v14_lrL_r1_x32_bdB` name to the `.axc`
  example with `@strategy` LR = L and TPB = B / L (r4.5; `B % L != 0` is an error). A picks name with any other family is an error.
- **Procedure:** for each pass, the `.axc` harness and `mv` alternate over 3 rounds (A1 M1 A2 M2 A3 M3) in one
  idle session. Each round is one invocation of each, and each invocation reports its upper median of 21.
- **Gates:**
  - **Correctness:** every tensor must be within normwise 1e-5 of the f64 oracle, checked before timing, for every
    pass.
  - **Speed, with the rule fixed before measuring (r3).**
    - Per round r, `ratio_r = mv_time_r / axc_time_r`, where 1.0 means equal speed and higher is better for
      `.axc`.
    - The round-to-round spread is `spread = max((max ratio_r − min ratio_r) / 2, 0.01)`. The 1 % floor is new in
      r4: three tight rounds could otherwise give a near-zero spread, an empty INCONCLUSIVE band, and a final
      MISS at R = 0.945 without the rerun.
    - Both sides report the **upper median** of 21 passes: `mv`'s `med` is `v[v.size()/2]` of the sorted values
      (mv.cu:730), and the harness uses the same definition.
    - Every round's ratio and both raw times are recorded in the results JSON.
    - The verdict uses `R = median(ratio_r)` over the rounds:
      - **PASS** if `R ≥ 0.95`.
      - **INCONCLUSIVE** if `0.95 − spread ≤ R < 0.95`, so at least `[0.94, 0.95)`. Then exactly one rerun of 3 more rounds is done in a new
        idle session, and the verdict is recomputed on all 6 rounds (the median of 6 is the mean of the middle
        two). The 6-round result is final: PASS if `R₆ ≥ 0.95`, otherwise MISS. No third session is run.
      - **MISS** if `R < 0.95 − spread`.
    - Passes A, B and C are judged separately. The milestone's speed gate passes only if all three pass.
    - For scale: REPORT.md shows a within-class tensor spread of about ±3 % (Q4_K 12288×4096: min 233.9, median
      250.1, max 257.8 GB/s). That is tensor-to-tensor spread, not round-to-round, so the rule uses the measured
      round spread, not that number.
  - **SASS:** the cubins for A and B contain `LDG.E.128` for the weight loads and no `STL`/`LDL` (`nvdisasm`).
- **Results:** committed under `.pipeline/benchmarks/cuda/` with the raw JSON and idle logs. The five other
  classes are reported without a gate.
- **If missed** (a final MISS on any pass): the result is recorded as an honest negative, with the SASS diff against `mv.cu`'s cubin
  (instruction counts per warp-step, loads, shuffles), not hidden or re-shaped.
- NVML on GB10 is checked first. If it is unavailable, the `run.sh` `nvidia-smi` gate is used and noted.

### CU4 — `sqrt`, `inverse_sqrt` (both backends; independent, may run earlier)
`ExtInstBuiltin::{Sqrt, InverseSqrt}`: GLSL.std.450 31/32, no new capability. CUDA `sqrtf` / `rsqrtf`.
**ATs:** AT-3110 … AT-3112.

### CU5 — tooling parity, f16 arithmetic
- `--debug` on CUDA (§5.9).
- `axc optimize --target cuda`.
- MCP `bench_variant` / `grid_search` gain a `target` field.
- `axc time`.
- f16 arithmetic (§5.4).

**ATs:** AT-3113 … AT-3117.

### CU6 — launch overhead and limits
CUDA graph replay and dynamic shared memory above 48 KiB. **ATs:** AT-3118, AT-3119.

---

## 12. Acceptance tests

### CU1a (CI, no GPU)

| ID | What | Verified by |
|---|---|---|
| AT-3040 | `axc compile examples/saxpy.axc --target cuda -o saxpy.cu` → exit 0, `.cu` + sidecar (`schema_version` 1001, `entry_point` `axk_saxpy`); two runs byte-identical | CLI subprocess |
| AT-3041 | Goldens for `saxpy`, `vector_add`, `subgroup_reduce`, `shared_reduce`, `local_histogram`, `two_pass_reduce` (holes substituted), `q4k_matvec_warp` | `tests/golden.rs` |
| AT-3042 | SPIR-V unchanged: all existing tests pass unmodified; `--target spirv` output = no-flag output for every example. (r4.2) That in-tree test compares the new binary with itself; the real guard is the §0.1 merge-base comparison, which r4.2 strengthens to cover every example (holes and `--all`) via `scripts/spirv_identity.py` | suite + loop test + QA script |
| AT-3043 | Each coopmat family **and** the bare `@cooperative_matrix` flag → `CooperativeMatrix`, exit 1, no file; the same files compile for SPIR-V | negative + CLI |
| AT-3044a–h | Uniformity on CUDA: collective in `if`; in `while`; in a short-circuit RHS (reviewer's `sc.axc`); after a conditional `return`; in a `for` with a Varying bound; in a loop with a conditional `break`; a barrier in a `while` with a Varying condition; a barrier in a `for` bounded by `subgroup_reduce_max` (reviewer's `br.axc` first loop) — each rejected with the matching `NonUniformReason` | `support_negative.rs` |
| AT-3044i–m | r3 loop-condition and warp-index cases on CUDA, each rejected with the named reason: (i) wb, `InLoopConditionAfterConditionalBreakOrContinue`; (j) wd, `InLoopConditionAfterDivergentExit`; (k) `continue` under a Varying `if` with a collective in the condition; (l) `return` under a Varying `if` with a collective in the condition (reported as `ReturnInsideLoop` by `limits` as well; the test asserts both diagnostics); (m) a **collective** (CU1a; the shuffle and `@subgroup_size(32)` form moves to AT-3094 in CU2) in a `for` whose start is `lshr(local_invocation_id(0u32) + 16u32, 5u32)` → `NonUniform`, because the operand is not a lane-index term. Also `(lid % 48u32) / 32u32` → Varying | `support_negative.rs` |
| AT-3044n | (r4.2) Workgroup-index wrap: `@workgroup(96,1,1)`, `if gid(0u32) / 96u32 >= n { return; }` then `workgroup_barrier()` → `NonUniform` (barrier after a Varying conditional return); the same with `@workgroup(128,1,1)` and `/ 128u32` → accepted | `support_negative.rs` |
| AT-3044o | (r4.2) Facts independence: the warp-index forms need **both** `facts.linear` and `facts.size == Some(32)`. With `SubgroupFacts { size: Some(16), linear: true }` and with `{ size: Some(32), linear: false }`, `lshr(lid, 5u32)` as a collective's loop bound → Varying (rejected); with `{ Some(32), true }` → accepted. Unit test calling `analyze_uniformity` directly (kills QA mutation M10) | unit |
| AT-3045 | The sources of AT-3044a–h, AT-3044i–k and AT-3044m compile for SPIR-V (exit 0). (r4.2) AT-3044l is excluded: it also returns inside a loop, which SPIR-V rejects through `limits` (AT-3047); for it, the test asserts the uniformity `warning:` line is printed **before** the `return inside a loop` error. Each prints **at least one** new uniformity `warning:` line naming the expected reason (r3: "at least one", because some sources also hit the existing HIR warning). Where the site is also covered by `SubgroupOpInDivergentContext` with reason `InsideIf`/`InsideWhile`, the de-duplication of §3.3 leaves exactly one line for that site. The reviewer's `ci.axc` prints exactly one `warning:` line, as today. Existing `HirWarning` assertions unchanged | CLI subprocess |
| AT-3046 | Accepted by the analysis on both targets: E0 `sg_S1_R1`; `two_pass_reduce`; a collective in a `for` bounded by a scalar param; a collective after `if uniform_param > 0u32 { return; }` (Dispatch-level cap); a `while` with a mutable uniform counter. r3 adds (r4.2 wording): a collective in a `while` condition with **no early exit**, where the condition is Warp-valued (a collective's result is at best Warp, which meets the Warp requirement); under CUDA facts, `@workgroup(512,1,1)`, a **collective** in a `for ch in range(lshr(local_invocation_id(0u32) % 256u32, 5u32), n, 8u32)` body (form (c), BD ≠ LR; the shuffle and `@subgroup_size(32)` form moves to AT-3095 in CU2); `let t = gid(0u32); let w = t / 64u32;` (form (a) through an immutable `let`); a `for` whose start is form (d) `lshr(t, 5u32) % 3u32` | positive tests |
| AT-3047 | Return inside a loop → `Limit(ReturnInsideLoop)` on CUDA and the same message from `--target spirv` (now reported by HIR `limits`). The inventory test is `classify(&BodyCodegenError) -> LimitClass`, an exhaustive `match` with no wildcard arm (§3.1). It asserts that every `MirroredInLimits(k)` variant has a `limits` rule with a rejecting fixture. Adding a variant does not compile until it is classified | negative + inventory |
| AT-3048 | `@workgroup(48,1,1)` + collective → `NonUniform{PartialWarp}`; without collectives → compiles | ± |
| AT-3049 | Shared arena: four u8 arrays 17+17+17+49,101 (raw 49,152) → `SharedMemoryExceedsStaticLimit` (arena 49,200); one array of exactly 49,152 → compiles, meta 49,152; 1 + 49,151 → rejected (arena 49,168) | ± |
| AT-3050 | Kernel names `expf`, `min`, `template`, `threadIdx` and locals `int`, `float`, `threadIdx` compile (`cu_names.axc`) | positive |
| AT-3051 | `--debug --target cuda` → `DebugChecksUnsupportedForTarget`, exit 1 | CLI |
| AT-3052 | f16 `a * b` → `F16ArithmeticNotYetSupported`; f16 buffer, param, literal, `let`, copy and conversions compile. (r4.2) "Literal" means an **unsuffixed** literal with an f16 expected type, `let a: f16 = 0.5;`, which must emit `axc_f16{0x3800u}`; the suffixed `0.5f16` is rejected by HIR today and is not part of this AT | ± |
| AT-3053 | Three different unsupported constructs in one file → three diagnostics in one run | negative |
| AT-3054 | Emission rules visible in the goldens: signed `+` via unsigned; non-literal shift guarded on `(unsigned)n < W`; signed `%` by literal −1 → 0; float `!=` ordered; f64 reduce uses `fmin`/`fmax` | golden-grep unit tests |
| AT-3055 | `cuda_feature_guard`: with `AXC_ENABLE_CUDA_TESTS=1` and no feature, the guard test fails | CI shell step of §10 (r4): non-zero exit **and** the exact guard panic text **and** `0 passed; 1 failed` |

### CU1b (workstation, CUDA- and Vulkan-gated)

| ID | What | Verified by |
|---|---|---|
| AT-3056 | `CudaContext::new`: CC (12,0), warp 32, every symbol resolved, NVRTC path and version reported | CUDA |
| AT-3057 | Every eligible example (computed via `check_cuda_support`) compiles with NVRTC to a cubin; the printed list includes the seven of AT-3041 plus `q4km_dequant_matvec`. (r4.2) **Owner of the emitted-CUDA compile check:** it also compiles every `crates/axc-codegen-cuda/tests/golden/*.cu` and the `cu_names` output, so a name collision (AT-3050) is caught by a compiler. Gated on `AXC_ENABLE_CUDA_TESTS` with NVRTC present (fails, not skips, when the variable is set and NVRTC is missing) | CUDA |
| AT-3058 | Unit (no GPU, CI): argument packing for (`u32, buffer, f32, u64, buffer, f64, f16`) from a std430 blob | unit |
| AT-3059 | Unit (CI): `bind` → `MisalignedBindingOffset`, `BindingOutOfRange`, `OverlappingWritableBindings`, `VectorBindingLengthNotMultipleOf16`; overlapping readonly views Ok | unit |
| AT-3060 | Unit (CI): arch selection (121 listed → cubin sm_121; max 120 → PTX compute_120; CC 7.5 → error); NVRTC candidate choice (13 and 12 present, driver 12.8 → picks 12; only 13 → `NvrtcNewerThanDriver`) | unit, injected lists |
| AT-3061 | Unit (CI): cache key changes with each input; truncated entry → recompiled | unit |
| AT-3062 | Unit (CI): process-global cap: with cap 1 MiB, a 2 MiB `alloc` → `AllocationCapExceeded` before any driver call (fake driver table); counter shared by two contexts | unit |
| AT-3063 | Differential: `vector_add`, `saxpy`, `cu_int_ops`, `cu_casts`, `cu_params`, `cu_f16_storage` per §9 | both gates, NVIDIA ICD |
| AT-3064 | Differential: `cu_subgroup` (reduce × 4 types, elect, all, any, broadcast_first, size, invocation_id, 2-D workgroup) per §9 | both gates |
| AT-3065 | Differential: `shared_reduce`, `cu_barrier`, `local_histogram`, `cu_control`, `two_pass_reduce` | both gates |
| AT-3066 | `q4k_matvec_warp` at 4096×4096 and 1024×4096 (synthetic): CUDA normwise ≤ 1e-5 vs f64; cross-backend per-row bound; median of ≥ 9 pass times printed | both gates |
| AT-3067 | 1000 chained `cu_inc_chain` launches on one `CommandStream`, one `submit_and_wait`; every element = 1000 | CUDA |
| AT-3068 | **Ordering:** a `cu_inc_chain` launch that spins ~50 ms, then `stream.read` with no `submit_and_wait` → sees the kernel's value; `stream.write` of new data after a pending launch → that launch saw the old data (checked by its output); using the buffer on a second stream while pending → `BufferBusyOnOtherStream` | CUDA |
| AT-3069 | Short-circuit `i < n and x[i] > 0.0` with grid overshoot, in `crates/axc-runtime-cuda/tests/cuda_short_circuit.rs::at_3069_short_circuit_overshoot`. Run with the exact §10 command (`compute-sanitizer --tool memcheck --error-exitcode 1 "$BIN" at_3069_short_circuit_overshoot --exact --ignored`). Passes on exit 0, `ERROR SUMMARY: 0 errors`, `1 passed`, and correct outputs. Needs only `AXC_ENABLE_CUDA_TESTS` | CUDA + sanitizer |
| AT-3070 | NaN compares: `(nan != nan) == false`, `(nan < 1.0) == false`, `(1.0 != 2.0) == true`, both backends | both gates |
| AT-3071 | `cu_overflow_probe` with **runtime inputs from a buffer**: `x + 1 > x` for x = i32::MAX is false; `x * 2 / 2 == x` false for x = 2³⁰; `-x == x` for x = MIN; CUDA-only: `/0 → 0`, `MIN / -1 → MIN`, `MIN % -1 → 0`, shift by 40 and by −1 → 0 / sign fill | both gates (CUDA-only rows marked) |
| AT-3072 | `bench`: `timed_passes` entries, all > 0; a 100-launch plan's median ≥ 20 × a 1-launch plan's | CUDA |
| AT-3073 | Lifetime: drop the `DeviceBuffer`, `BoundKernel` and `CudaKernel` handles while a launch is pending → no fault; `process_live_alloc_bytes()` drops by the buffer size after `submit_and_wait` | CUDA |
| AT-3074 | Poisoning (child process): an OOB kernel → driver error; later calls on that context **and on a second `CudaContext`** → `ContextPoisoned` | CUDA |
| AT-3075 | Threads: a context created on thread A is used to load, bind, dispatch and read on thread B | CUDA |

### CU2

| ID | What | Verified by |
|---|---|---|
| AT-3076 | `vload4` typecheck: each of the 7 errors of §8.1 | negative |
| AT-3076b | `@subgroup_size(32)` with `@workgroup(48,1,1)` or `(32,2,1)` → `SubgroupSizeWorkgroupShape` | negative |
| AT-3076c | `Vload4BufferUsedByOtherAccess` for a `vload4` buffer also used by `ptr_read_u8_zext`, by `coopmat_load`, and `--debug` on a vload4 kernel → `DebugChecksVectorBufferUnsupported` (driver); scalar reads and writes of the same buffer are accepted | negative |
| AT-3077 | `vload4` SPIR-V: the buffer is declared as a v4 runtime array with stride 16; scalar accesses use two-index access chains; the destination local array's `OpVariable` has an `OpConstantNull` initialiser (r4); `spirv-val` clean; kernels without `vload4` byte-identical | unit + spirv-val |
| AT-3078 | `subgroup_shuffle`/`_xor` typecheck (types, arity) and uniformity (in `if` → CUDA error, SPIR-V warning) | negative |
| AT-3079 | Shuffle SPIR-V: `OpCapability GroupNonUniformShuffle`, the two opcodes, `spirv-val` clean | unit + spirv-val |
| AT-3080 | `@subgroup_size(16)` → `UnsupportedSubgroupSize`. `@subgroup_size(32)` → sidecar schema 5 with the field, plus exactly one `OpModuleProcessed "axc.required_subgroup_size=32"` in the module, `spirv-val` clean. Kernels and sidecars without it stay byte-identical (schema 4) | ± |
| AT-3081 | Host-logic unit tests, no GPU (§10 no-mock note). `scan_kernel_requirements` on the golden words of the shuffle, `@subgroup_size(32)` and vload4 fixtures returns the expected `KernelRequirements`; a truncated stream gives `MalformedSpirv`. `check_kernel_requirements` with injected properties: no SHUFFLE bit → `SubgroupOperationUnsupported`; size 8 against required 32 → `SubgroupSizeMismatch`. `check_vector_buffer_lengths` with length 20 → `VectorBufferSizeNotMultipleOf16` | unit |
| AT-3081b | Host-logic unit test, no GPU: the CU3 harness refuses a Q6_K tensor with K = 2304 (`bpr` = 9) with `Q6RowAlignment` before allocating | unit |
| AT-3082 | CUDA goldens for `vload4` (`uint4`/`int4`/`float4`) and shuffle | golden |
| AT-3083 | NVRTC: the `vload4` kernel's cubin contains `LDG.E.128` (`cuobjdump -sass`) | CUDA |
| AT-3084 | Differential: a `vload4` fixture (u32, i32, f32; readonly and read-write; mixed with scalar reads of the same buffer) is bit-exact on CUDA, NVIDIA Vulkan and CPU | both gates |
| AT-3085 | Differential: shuffle fixture (constant lane, per-lane lane, xor masks 1..16, f32/i32/u32) bit-exact | both gates |
| AT-3086 | **Lavapipe (CI):** the size-agnostic shuffle fixture matches the CPU model for the device's reported size. The fixture computes `v = subgroup_invocation_id() * 7u32 + 3u32`, a function of `subgroup_invocation_id` only, so the expected value does not depend on how invocations are grouped into subgroups. It then outputs `subgroup_shuffle(v, (subgroup_invocation_id() + 1u32) % subgroup_size())` and `subgroup_shuffle_xor(v, 1u32)`, with the size read back from the device | CI Lavapipe |
| AT-3087 | **Lavapipe (CI), r3: on the paths that bypassed r2's preflight.** A `@subgroup_size(32)` kernel → `SubgroupSizeMismatch { required: 32, found: 8 }` through each of: raw `VulkanContext::prepare_kernel`; `VulkanContext::dispatch` with a plain `DispatchRequest` (no sidecar); `prepare_kernel_checked`; an `axc optimize` CLI subprocess (exit non-zero, error named on stderr); and (r4, W-F) an MCP `bench_variant` request over an `axc mcp` stdio subprocess (the AT-1114 pattern). The JSON-RPC error must name `SubgroupSizeMismatch`. The test first asserts that the device is llvmpipe and that `subgroupSize != 32`. r4 relaxes this from `== 8`, because llvmpipe's size follows the host's vector width, and an AVX-512 runner may report 16. The test then expects `found` to equal the reported size. If the device is not llvmpipe or reports 32, the test **fails** rather than skips, because the leg is then not the one intended. Gating (r3): AT-3086 to AT-3088 and AT-3087b/c live in `crates/axc-runtime/tests/lavapipe_subgroup.rs`. They return early unless `AXC_LAVAPIPE_LEG=1`, which only the CI Lavapipe job sets, and a workstation QA run sets it together with `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`. When the variable is set and the device is not llvmpipe, or reports size 32, they fail. The NVIDIA `--ignored` run therefore never executes them, and a misconfigured Lavapipe leg cannot skip them | CI Lavapipe |
| AT-3087b | **Lavapipe (CI):** a vload4 kernel (no `@subgroup_size`) with a 20-byte binding → `VectorBufferSizeNotMultipleOf16 { binding, len: 20 }` through each of `dispatch`, `dispatch_handle`, `upload_resident`, an `axc optimize` CLI subprocess, and (r4) an MCP `bench_variant` call over an `axc mcp` stdio subprocess, using the AT-1114 pattern in `crates/axc-driver/tests/mcp_roundtrip.rs:536`. Two entry points are not exercised here. `dispatch_debug_checked` cannot receive a vload4 kernel, because `--debug` rejects them (AT-3076c), but it keeps the check as defence in depth. `dispatch_zero_copy` needs a torch CUDA tensor, so it is covered by code review of the one helper call (§7.4 point 3) and is named in the CU2 delta as untested. The same kernel with a 32-byte binding dispatches and matches the CPU result on each path | CI Lavapipe |
| AT-3087c | **Lavapipe (CI):** the shuffle fixture prepares and runs through raw `prepare_kernel`; its `KernelHandle` records `uses_shuffle` (Lavapipe reports the SHUFFLE bit). This proves the check sits on the raw path without needing a device that lacks the bit | CI Lavapipe |
| AT-3087d | Unit (CI): a sidecar with `required_subgroup_size: 32` plus a module without the marker (marker removed from the words in the test) → `MetadataSpirvMismatch { field: "required_subgroup_size" }` from `prepare_kernel_checked`; the same for `vector_buffers` | unit |
| AT-3087e | **NVIDIA Vulkan (workstation):** the linear-layout probe passes for workgroup_x ∈ {32, 160, 256, 384, 512}, and its result is cached (a second prepare runs no probe, counted by a test hook). Where `subgroupSizeControl` covers 32, pipeline creation uses `requiredSubgroupSize` with `REQUIRE_FULL_SUBGROUPS`, and the test records whether that path was taken | Vulkan gate, NVIDIA ICD |
| AT-3088 | **Lavapipe (CI):** the `vload4` fixture is bit-exact vs CPU | CI Lavapipe |
| AT-3089 | `examples/q4k_matvec_v32.axc` (the `q4_v32` design, `@subgroup_size(32)`): f64 oracle ≤ 1e-5 on synthetic 12288×4096 and 4096×4096, CUDA and NVIDIA Vulkan | both gates |
| AT-3090 | `examples/q6k_matvec_v14.axc` (the `q6_v14` design): same at 4096×12288 and 1024×4096 | both gates |
| AT-3091 | Both v32/v14 examples, with every LR/BD of `picks_x32.txt` substituted (including LR = 256, BD = 512), pass `check_cuda_support`, and `axc compile --target spirv` prints **zero** `warning:` lines of any kind (uniformity or `HirWarning`). The ports use the `for` form of §4.1 and zero-fill local arrays explicitly (§8.1) | CLI subprocess |
| AT-3092 | The uniformity analysis covers shuffle: a shuffle after a Varying conditional return → rejected on CUDA | negative |
| AT-3093 | `vload4` into a local array of length 4 with `dst_at` 1 → `Vload4DstOutOfRange` | negative |
| AT-3094 | (r4.2, carried from AT-3044m) Under `@subgroup_size(32)`, a **shuffle** in a `for` whose start is `lshr(local_invocation_id(0u32) + 16u32, 5u32)` → CUDA `NonUniform`, SPIR-V warning | negative |
| AT-3095 | (r4.2, carried from AT-3046) Under `@subgroup_size(32)`, `@workgroup(512,1,1)`, a **shuffle** in a `for ch in range(lshr(local_invocation_id(0u32) % 256u32, 5u32), n, 8u32)` body → accepted on both targets, no SPIR-V warning | positive |

### CU3–CU6

| ID | What | Verified by |
|---|---|---|
| AT-3100 | CU3 correctness: every tensor of passes A, B and C normwise ≤ 1e-5 vs the f64 oracle (and the oracle vs `e0/results/ref` on the 7 class-first tensors ≤ 1e-12) | QA on gx10 |
| AT-3101 | CU3 speed: the exact §11 commands and the pre-registered rule (PASS when the median of the per-round ratios is ≥ 0.95; INCONCLUSIVE inside the measured round spread, which triggers exactly one 3-round rerun and a final verdict on 6 rounds; MISS otherwise), for A, B and C separately. Per-round values, idle logs and raw JSON are committed | QA on gx10 |
| AT-3102 | CU3 SASS: `LDG.E.128` present and no `STL`/`LDL` in the A and B kernels | `nvdisasm` |
| AT-3103 | CU3 `IdlePolicy::Require` → `DeviceBusy` while a second process runs a kernel; succeeds when idle; NVML availability on GB10 recorded | QA on gx10 |
| AT-3110 … 3112 | CU4: SPIR-V `spirv-val` + opcodes 31/32; both backends within 3 ULP of f64; negative arity and type tests | spirv-val + both gates |
| AT-3113 … 3117 | CU5: `--debug` on CUDA; `optimize --target cuda`; MCP `target`; `axc time`; f16 arithmetic differential | per CU5 delta |
| AT-3118, 3119 | CU6: graph replay bit-identical to direct launches and faster per launch; dynamic shared > 48 KiB | per CU6 delta |

---

## 13. Edge cases
- `empty_kernel.axc` → valid `.cu` with zero params.
- An unused buffer param stays in the signature.
- `for` with start ≥ end runs zero iterations; an end near `u32::MAX` wraps identically on both paths.
- NVRTC failure on emitted code is an internal bug. `NvrtcCompile { log }` is returned, and the source is saved
  next to the cache entry.
- `CUDA_VISIBLE_DEVICES` empty → `NoDevice`.
- `vload4` on a buffer that is also written in the same kernel: allowed (`buffer[T]`); ordering is the same as for
  scalar accesses.
- The `q6_v14` design reads up to 14 bytes past a block. The CU3 harness pads every buffer by 256 bytes, as
  `mv.cu` does, and binding ranges include the padding.

## 14. Risks
1. **C++ UB slipping through.** Mitigation: one helper per operation, a fixture per rule, runtime-input probes
   (AT-3071), and reviewers read the `.cu` goldens.
2. **The uniformity analysis is too strict for some real kernel.** False rejections are named and visible; a false
   acceptance hangs a GPU. The warp-index rule exists because the `mv.cu` designs need it.
3. **The `.axc` ports cost more instructions than `mv.cu`.** For example, `q6_v14` uses u64 shuffles and funnel
   shifts, and the language has no u64↔u32 casts, so the port uses u32 word arithmetic. A CUDA u64 shuffle is two
   `SHFL` instructions anyway. AT-3101 may still miss 95 %; the SASS diff then names the gap.
4. **Vulkan and CUDA disagree beyond §9's bounds** for an unlisted reason. Per-group differential fixtures isolate
   it.
5. **Toolchain skew** (12.8 torch, 12.9 workstation, 13.0 Spark). Handled by choosing NVRTC per driver and by
   per-version cache keys.
6. **NVML on GB10 unverified.** There is a fallback.
7. **Schema 5 for sidecars** with the new fields. Only those sidecars change; older runtimes refuse them instead of
   ignoring the guards.
8. **The linear lane layout on Vulkan is not a spec guarantee** (r3). `@subgroup_size(32)` kernels rely on it, and
   so does the SPIR-V uniformity analysis under those facts. Mitigations:
   - where the device supports it, `requiredSubgroupSize = 32` with `REQUIRE_FULL_SUBGROUPS`;
   - a per-`(device, workgroup_x)` probe that refuses non-linear layouts.

   The probe tests one dispatch, not every possible one. A driver that changed its layout between pipelines
   would not be caught. No such driver is known. NVIDIA, the only `@subgroup_size(32)` target in this
   milestone, is linear.
9. **The SPIR-V requirement marker can be stripped** by an external `spirv-opt --strip-debug` or a similar tool.
   Within axc nothing strips it. When a sidecar is present, the cross-check catches it (AT-3087d). A stripped
   module run without its sidecar loses the size check, the same as hand-written SPIR-V today. Shuffle and
   vector-buffer detection come from the capability and from types, which cannot be stripped.
10. **Zero-fill outside `vload4` destinations, and per-iteration zero-fill, is a source discipline** (§8.1). r4
    makes the compiler zero-initialise `vload4` destinations once per invocation. A non-`vload4` local array that is read before it is written is still
    undefined on SPIR-V and zero on CUDA.

11. **NVIDIA Vulkan driver bug: `while` loops with an induction sum** (r4.3, known issue). On 580.196.11,
    `vkCreateComputePipelines` dies with SIGILL for the loop shape `while k > 0 { acc += k * c; k -= 1 }` when k is
    unknown at compile time. The reviewer reproduced it with hand-written GLSL through glslc at `-O0` and `-O`, so
    no AXIOM SPIR-V is involved; it looks like the driver's closed-form sum recognition. Other shapes run:
    `acc ^= k`, `acc += 1`, `k -= 2`. Mitigations:
    - the triggering case stays CUDA-only in the differential tests;
    - a non-triggering data-dependent `while` runs on both legs (§0.3 item 3).

    Whether to file an upstream report is the user's decision, since it is outward-facing. The reproducer files
    are in the reviewer's scratch directory (`cr_cu1b/cw.comp`, `vkrun.c`).

12. **NVIDIA Vulkan driver: about 26 instance creations per process** (r4.5, W8). The 27th
    `vkCreateInstance`/device creation in one process fails on 580.196.11. The reviewer reproduced this in plain C,
    so it is not an axc leak. The CU2 differential file now shares one context. `crates/axc-py` creates one
    `VulkanContext` per compile (`crates/axc-py/src/lib.rs:423`), so a long Python session can hit the limit.
    That is backlogged: axc-py should cache a context. An upstream report is the user's decision.
13. **The size marker is a debug instruction** (CU2 review W5, already risk 9). `spirv-opt --strip-debug` removes it,
    and raw `prepare_kernel` then runs the module without size enforcement. CU3 must not strip the modules it
    ships.

## 15. Open questions
None are blocking. Q1–Q6 from r1 are decided and folded into §0, §3.2, §7.3, §10, §3.1 and §0 respectively. One
item is left for the user: whether to promote the SPIR-V uniformity warnings to errors later (§3.1).

---

## 16. Architect output (template format)

```json
{
  "verdict": "PROPOSED",
  "revision": "r4.7",
  "agent": "architect",
  "milestone_id": "CU-cuda-backend",
  "summary": "CUDA target from typed HIR: self-contained CUDA C (inline PTX for f16/laneid), NVRTC at run time to cubin; dlopen runtime with stream-ordered transfers, process-global cap (40 GiB) and poisoning, idle-aware whole-pass bench. A shared HIR uniformity analysis (Varying<Warp<Block<Dispatch, short-circuit RHS, loop caps, fixpoint over mutable bindings, warp-index rule) gives errors on CUDA and warnings on SPIR-V; codegen-only limits move to a shared HIR pass. New for both backends (CU2): vload4 (16-byte load into a local array; SPIR-V via v4 runtime array), subgroup_shuffle/_xor (GroupNonUniformShuffle), @subgroup_size(32); r3: while conditions checked at min(statement level, condition value level, loop caps); the warp-index rule's operand is restricted to lane-index terms with explicit % and & forms; Vulkan requirements (shuffle, subgroup size, vector buffers) are recovered from the SPIR-V and enforced inside raw prepare_kernel and at every buffer-binding entry point, with a linear-layout probe. CU3 gates the .axc ports of mv.cu's q4_v32/q6_v14 at >= 95% of mv.cu's whole-pass rate on fixed Spark shapes, with exact commands and a pre-registered PASS/INCONCLUSIVE/MISS rule. Stages: CU1a codegen (CI), CU1b runtime (workstation), CU2 language, CU3 Spark perf, CU4 sqrt, CU5 tooling+f16, CU6 graphs.",
  "files_to_create": [
    {"path": "crates/axc-hir/src/uniformity.rs", "public_api": ["pub fn analyze_uniformity(kernel: &Kernel, facts: SubgroupFacts) -> Vec<UniformityViolation>"]},
    {"path": "crates/axc-hir/src/limits.rs", "public_api": ["pub fn check_codegen_limits(kernel: &Kernel) -> Vec<LimitViolation>"]},
    {"path": "crates/axc-codegen-cuda/{Cargo.toml,src/lib.rs,emit.rs,support.rs,prelude.rs,names.rs,meta.rs}", "public_api": ["pub fn emit_cuda(module: &HirModule, opts: &CudaCodegenOptions) -> Result<CudaKernelArtifact, CudaCodegenError>", "pub fn check_cuda_support(kernel: &Kernel) -> Vec<CudaUnsupported>"]},
    {"path": "crates/axc-codegen-cuda/tests/{golden.rs,golden/*.cu,support_negative.rs}"},
    {"path": "crates/axc-runtime-cuda/{Cargo.toml,src/{lib,ffi,nvrtc,nvml,context,module,buffer,stream,bench,cache,args,error}.rs}"},
    {"path": "crates/axc-runtime-cuda/tests/gpu_*.rs"},
    {"path": "crates/axc-runtime-cuda/examples/matvec_pass.rs", "purpose": "CU3 harness"},
    {"path": "crates/axc-driver/tests/{cuda_cli.rs,cuda_differential.rs,cuda_feature_guard.rs,fixtures/cuda/*.axc}"},
    {"path": "crates/axc-runtime-cuda/tests/cuda_short_circuit.rs", "purpose": "AT-3069 under compute-sanitizer"},
    {"path": "crates/axc-runtime/tests/lavapipe_subgroup.rs", "purpose": "AT-3086..3088, 3087b/c (AXC_LAVAPIPE_LEG=1)"},
    {"path": "examples/{q4k_matvec_warp.axc,q4k_matvec_v32.axc,q6k_matvec_v14.axc}"}
  ],
  "files_to_modify": [
    {"path": "Cargo.toml", "changes": "add new crates to members and default-members"},
    {"path": "crates/axc-driver/{Cargo.toml,src/lib.rs,src/cli.rs,src/main.rs}", "changes": "feature cuda (default off); Target; front_end refactor; limits + uniformity calls; --target"},
    {"path": "crates/axc-lexer, axc-parser, axc-hir (typecheck, expr, hir, subgroup, lower, coopmat_flow, coopmat2_flow)", "changes": "CU2: vload4 stmt (+ every exhaustive HirStmt walker), Vload4BufferUsedByOtherAccess, subgroup_shuffle/_xor, @subgroup_size + SubgroupSizeWorkgroupShape"},
    {"path": "crates/axc-codegen/src/{body.rs,buffers.rs,subgroup.rs,emit.rs,coopmat2.rs,lib.rs}", "changes": "CU2: v4 buffer declaration + two-index scalar access when vload4 used (body.rs buffer sites only; other access-chain sites unreachable by typecheck); shuffle ops; OpModuleProcessed marker for @subgroup_size(32); exhaustive HirStmt walkers"},
    {"path": "crates/axc-runtime/src/{context.rs,coopmat.rs,dispatch.rs,resident.rs,kernel_handle.rs,kernel_requirements.rs (new; r4.5 name as built),layout_probe.rs (new),metadata.rs,error.rs}", "changes": "r4: context.rs device creation queries and enables subgroupSizeControl + computeFullSubgroups via VkPhysicalDeviceSubgroupSizeControlFeatures (plus VK_EXT_subgroup_size_control below 1.3), EnabledDeviceFeatures gains both flags (coopmat.rs); hand-built rspirv layout probe (expected size as a parameter); AXC_TRACE_PIPELINE trace; WorkgroupExceedsRequiredSubgroupLimit; CU2: scan_kernel_requirements + check_kernel_requirements inside raw prepare_kernel; requiredSubgroupSize/REQUIRE_FULL_SUBGROUPS; linear-layout probe; vector-buffer length check in dispatch, dispatch_handle, upload_resident, dispatch_debug_checked, dispatch_zero_copy; sidecar cross-check; schema 5 only when new fields present"},
    {"path": ".github/workflows/ci.yml", "changes": "Lavapipe job installs vulkan-validationlayers (CU2); clippy/test with --features cuda; guarded self-hosted NVIDIA step; NVRTC wheel job deferred"},
    {"path": "DESIGN.md, CLAUDE.md, CHANGELOG", "changes": "document target, env vars, new builtins; correct the MIR mention"}
  ],
  "dependency_graph": {"axc-codegen-cuda": ["axc-hir"], "axc-runtime-cuda": ["axc-hir", "axc-codegen-cuda", "libloading"], "axc-driver": ["axc-codegen-cuda", "axc-runtime-cuda (feature cuda)"], "axc-py": ["unchanged"]},
  "spirv_capabilities_required": ["GroupNonUniformShuffle (CU2, only when shuffle is used)"],
  "spirv_extensions_required": [],
  "vulkan_device_requirements": ["VK_SUBGROUP_FEATURE_SHUFFLE_BIT in compute (shuffle)", "subgroupSize == 32, or subgroupSizeControl covering 32 for compute (kernels with @subgroup_size(32))", "linear invocation-to-subgroup layout, probed (kernels with @subgroup_size(32))"],
  "cuda_requirements": {"min_compute_capability": "8.0", "warp_size": 32, "nvrtc": "newest available <= driver CUDA version", "headers": "none"},
  "technical_spec": "Sections 1-11 of .pipeline/milestones/CU-cuda-backend.md (r4)",
  "acceptance_tests": "AT-3040..3055 incl. 3044i-o (CU1a), 3056..3075 (CU1b), 3076..3095 incl. 3076b/c, 3081b, 3087b-g (CU2), 3100..3103 (CU3), 3110..3119 (CU4-CU6)",
  "correctness_oracle": "Section 9: f64 oracle normwise <= 1e-5 for matvec; cross-backend per-row abs bound 1e-5*sum|w x|; integers bit-exact; reductions abs bound 4 n 2^-24 sum|v|.",
  "edge_cases": "Section 13",
  "open_questions": ["Later: promote SPIR-V uniformity warnings to errors?"],
  "self_check": {"read_claude_md": true, "read_design_md": true, "no_implementation_code": true, "spirv_lowering_specified_for_every_annotation": true, "cuda_lowering_specified_for_every_hir_node": true, "memory_cap_50gb_respected": true}
}
```

---

## 17. Changes since r1 (r1 → r2; the r2 → r3 map is §17.2)

### 17.1 r1 → r2

#### Pessimistic review, blocking

| Finding | Verified? | Resolution |
|---|---|---|
| CRITICAL-1: collective in an `and`/`or` RHS | Yes: `sc.axc` compiles to SPIR-V with no warning | §4.1: RHS control level capped by the LHS level (`InShortCircuitRhs`); AT-3044c, AT-3045 |
| CRITICAL-2: barrier in `while` not rejected by HIR; r1's claim was false | Yes: `typecheck.rs:3127-3135`; `two_pass_reduce.axc:58-63` | r1 claim corrected in §1. §4.1 gives barriers a Block-level requirement covering `while`/`for`/returns. `two_pass_reduce` is **accepted** via the mutable-binding fixpoint (pinned by AT-3046, AT-3065), not rejected; AT-3044g covers a Varying `while` |
| CRITICAL-3: warp-uniform values used as barrier bounds | Yes (by construction: subgroup results are per-warp) | §4.1 lattice: subgroup results are `Warp`, barriers require `Block`; AT-3044h |
| CRITICAL-4: codegen-level rejections not mirrored; return inside a loop and the back edge | Yes: `br.axc` → `ReturnInsideLoopDeferred`; inventory of `BodyCodegenError` done | §3.1 shared HIR `limits` pass used by both drivers + inventory test (AT-3047); §4.1 `InLoopWithConditionalReturn` |
| CRITICAL-5: host copies race the non-blocking stream | Yes: `race` prints 0, then 42 | §7.2/§7.3: transfers only through `CommandStream` (stream-ordered), per-allocation pending-stream guard; AT-3068 |
| CRITICAL-6: shared limit ignores the emitter's padding | Yes: `shm2.cu` fails ptxas at 0xc02d | §4.2: one shared arena with computed offsets; the checked size = emitted size = meta; AT-3049 multi-array cases |
| CRITICAL-7: tests can pass without running | Yes (by reading §10 r1) | §10: feature-guard test (AT-3055), fail if only one gate is set, NVIDIA ICD with subgroup 32 required, exact QA commands, attached logs with counts |

#### Pessimistic review, warnings

| Warning | Resolution |
|---|---|
| Signed `shl` by literal; negative shift amounts | §5.1: shifts always on unsigned types, guard `(unsigned)n < W`; AT-3054, AT-3071 |
| AT-3071 cannot catch the bug | Runtime-input probes (`x+1 > x`, `x*2/2`) in `cu_overflow_probe`; AT-3071 |
| AT-3069 cannot fail | Runs under `compute-sanitizer memcheck --error-exitcode 1` (present on both machines) |
| `workgroup_barrier_demo` is racy | Replaced by race-free `cu_barrier.axc` in AT-3065 |
| Element-wise relative tolerances near zero | §9: per-row `abs + rel·Σ\|terms\|` bound (existing `max_rel_diff_combined`), absolute bound for reductions |
| `ReservedIdentifier` incomplete (`expf`) | Verified (`nm.cu`). Entry symbol always `axk_<name>`, deny-list dropped; AT-3050 |
| Context affinity across threads | §7.1: every entry point sets the context; Send/Sync stated; AT-3075 |
| Poisoning per `Inner` | §7.3: process-global per-device flag; AT-3074 second context |
| AT-3064 `cuMemGetInfo` flaky | Uses the runtime's live-bytes counter (AT-3073) |
| Kernel module lifetime with queued launches | §7.3: `dispatch` keeps the module Arc alive; AT-3073 drops the kernel too |
| `submit_and_wait` spin vs blocking event | §7.3: blocking-sync event, primary context flags untouched |
| `AXC_CUDA_DRIVER_LIB` undefined | §7.1: `driver_lib` option + env var defined |
| NVRTC search stricter than needed | §7.1: newest candidate ≤ driver version, fall back across sonames; AT-3060 |
| Mapping omissions (i8 buffers, f16 params, `@cooperative_matrix` flag, f64 min/max, bool params, literal 0 / `MIN % -1`) | All fixed in §5–§6; bool params documented as HIR-rejected; AT-3043, AT-3052, AT-3054, AT-3071 |
| 48 GiB cap vs 50 GB; per-context; host readbacks | 40 GiB (user decision), process-global, `dispatch_once` host buffers checked; AT-3062 |
| CU2 metric unspecified / cherry-pick risk | Superseded by CU3: whole-pass events, shapes, variants and the 95 % gate fixed in advance; interleaved rounds |
| f16 NaN → 0x7fff | Verified (`cvt`). §5.4/§9: NaN excluded from bit-exact f16, compared by class |
| Zero-init local arrays may cost local-memory stores | CU3 SASS gate: no `STL`/`LDL` (AT-3102) |

#### Optimistic review, non-blocking

| Finding | Resolution |
|---|---|
| `AXC_CUDA_DRIVER_LIB` undefined | Fixed (§7.1) |
| 48 GiB cap unit | 40 GiB (§7.3) |
| Mapping gaps: i8, f16 literals, bool params, f16 locals | §6 rows; f16 literal form `axc_f16{0x…}`; bool params HIR-rejected (verified `lower.rs`) |
| Forward-progress UB | §5.2: accepted and documented |
| AT-3066 can be a unit test; AT-3064 flaky; AT-3063 vague | AT-3062 unit with a fake driver table; AT-3073 live counter; AT-3072 ratio ≥ 20× |
| Use the self-hosted NVIDIA CI job | §10: guarded step added (inert until a runner is online) |
| Split CU1 | CU1a (codegen, CI) + CU1b (runtime, GPU) (user decision) |
| `CudaCodegenOptionsMeta` undefined; `&Kernel` | Defined in §3.3; `&Kernel` rationale stated |

#### Coordinator input
- E0-CUDA results restaged the milestone: §0; CU2 language features (§8); CU3 gate against `mv.cu` (§11).
- Q1–Q6 decisions folded in.
- Tensor-core correction recorded accurately in §0.
- Memory cap 40 GiB.
- NVRTC-wheel CI job deferred (§10).

#### Declined or not resolved
- **Not declined, but changed from the reviewer's proposed fix:** CRITICAL-2 suggested rejecting
  `two_pass_reduce`'s barrier on CUDA. Instead, the fixpoint analysis proves it uniform and accepts it on both
  targets. This is sound: the only mutable binding feeding the condition is assigned uniform values at
  uniform-control points.
- **Not resolved here:**
  - NVML on GB10 (checked at the start of CU3, with a fallback);
  - `cuModuleUnload` behaviour with queued launches is avoided by design (the Arc keepalive), not tested against
    the driver;
  - `__syncthreads` with exited threads is avoided by the Block requirement, not tested;
  - the ggml byte-dump cross-check of the f64 oracle is covered only by E0's `gguf-py` comparison (AT-3100).
- **64-bit shuffles** are deferred: they need `shaderSubgroupExtendedTypes` on Vulkan, and the ports use u32
  halves.

### 17.2 r2 → r3

I re-ran the reviewers' key probes before accepting:
- `cu_r2p/wb.axc` and `wd.axc` compile to SPIR-V with no warning, so BLOCKING-1 is real. `ci.axc` prints exactly
  one `warning: SubgroupOpInDivergentContext` line.
- `VulkanContext::dispatch` (`dispatch.rs:110-116`), `axc optimize` (`optimize.rs:280, 333`) and MCP
  `bench_variant` (`bench_variant.rs:282`) call raw `prepare_kernel`. `context.rs:1666-1671` documents the gap.
  BLOCKING-2 is real, and the MCP path is one the reviewer did not list.
- The codegen access-chain counts are body.rs 4, buffers.rs 1, coopmat.rs 7, coopmat2.rs 1, q4_0.rs 3, local.rs 2
  and shared.rs 2.
- The `mv.cu` kernel bodies (237-268, 443-490), `--classes` parsing (`Q%d_K:M:K`, :777), the reps default (12,
  :737), `run.sh`, and `picks_x32.txt` (which includes `q6_v14_lr256_r1_x32_bd512`).
- `range(start, end, step)` takes a literal step (`control_flow.rs`).
- `BodyCodegenError` is `pub` (`body.rs:112`).
- `jq` and `compute-sanitizer` exist on both machines.

#### Pessimistic review, blocking

| Finding | Verified? | Resolution |
|---|---|---|
| BLOCKING-1: collectives in a `while` condition escape the loop caps | Yes (`wb.axc`, exit 0, no warning) | §4.1, "Where a loop condition is evaluated": `cond_ctl = min(L_stmt, L_value, every break/continue/return cap of the loop)`, inside the same greatest fixpoint. Three new reasons. Tests: AT-3044i (wb), 3044j (wd), 3044k (`continue`), 3044l (`return`); SPIR-V warnings in AT-3045; positives in AT-3046 |
| BLOCKING-2: new Vulkan checks only in `preflight_kernel_support`; subgroup size only in the sidecar | Yes, plus the MCP `bench_variant` path | §7.4 rewritten. The requirements are carried in the SPIR-V: the shuffle capability, an `OpModuleProcessed "axc.required_subgroup_size=32"` marker, and vector buffers detected from the v4 runtime-array type. They are scanned and enforced inside **raw** `prepare_kernel` and stored on `KernelHandleInner`. Buffer lengths are checked in `dispatch`, `dispatch_handle`, `upload_resident`, `dispatch_debug_checked` and `dispatch_zero_copy`. The sidecar is cross-checked. Tests: AT-3087 (raw `prepare_kernel`, `VulkanContext::dispatch`, `prepare_kernel_checked`, `axc optimize` subprocess), AT-3087b (length on every entry point reachable on Lavapipe), 3087c, 3087d |

#### Pessimistic review, warnings

| Warning | Resolution |
|---|---|
| W1: `lshr(…, s)` operand unspecified; `let` handling | §4.1: operand restricted to lane-index terms (`gid(0)`, `local_invocation_id(0)`, or an immutable `let` bound directly to one of them). Forms (a)–(d) enumerated with a soundness argument, including `lshr(T % m, s)` with `m % 32 == 0` for BD ≠ LR. Negatives in AT-3044m (`lshr(lid + 16u32, 5u32)`, `(lid % 48u32) / 32u32`); positives in AT-3046 |
| W2: no level for a `for` induction variable | §4.1 row: min(start, end, control level at the `for`) |
| W3: AT-3091 vs a faithful port on SPIR-V; linear mapping unchecked | `@subgroup_size(32)` now gives `SubgroupFacts { Some(32), linear: true }` on SPIR-V. That is sound because `prepare_kernel` enforces 32-lane full subgroups and a linear-layout probe (§7.4 point 4, §8.3, AT-3087e). The ports use the `for range(wi, (nv+31)/32, W)` form, so neither the new analysis nor the old `SubgroupOpInDivergentContext` fires. AT-3091 keeps "zero `warning:` lines". The mapping assumption is a stated precondition (§5.5) and risk 8 |
| W4: AT-3045 counts vs the existing HIR warning | §3.3 de-duplication: a violation with reason `InsideIf`/`InsideWhile` at a span already warned by `SubgroupOpInDivergentContext` is dropped. AT-3045 says "at least one new warning naming the reason"; `ci.axc` stays at exactly one line |
| W5: vload4 buffer also used by coopmat or other access-chain sites | §8.1: `Vload4BufferUsedByOtherAccess` (coopmat, coopmat2, `ptr_read_*`, decode, `CoopMatrix` binding) and the driver's `DebugChecksVectorBufferUnsupported`. Only body.rs's two buffer sites and buffers.rs change. AT-3076c |
| W6: AT-3069 command names no file or filter | Dedicated `crates/axc-runtime-cuda/tests/cuda_short_circuit.rs`. Exact `jq`-located binary, `--exact` filter, needs only `AXC_ENABLE_CUDA_TESTS`; pass criteria include `1 passed` (§10, AT-3069) |
| W7: AT-3087 on NVIDIA can only skip; AT-3086's model depends on the mapping | Lavapipe ATs gated on `AXC_LAVAPIPE_LEG=1`. With it set, a device that is not llvmpipe size 8 **fails** them. AT-3086's `v` depends only on `subgroup_invocation_id` |
| W8: reference variants verified | No change needed; exact commands added (§11) |
| W9: q6_v14 needs `bpr % 8 == 0` | §11 checked precondition: an `@precondition` in the kernel where the grammar allows it, `Q6RowAlignment` in the harness, and AT-3081b (K = 2304 refused). The gated shapes have bpr 16 and 48 |
| W10: "pass in CI" | §10: means a green pull-request CI run, with its URL attached and the tests visible in the log |

#### Optimistic review, non-blocking

| Finding | Resolution |
|---|---|
| Warp-index rule must cover `tid % LR` | Form (c) of §4.1; the `bd512` pick is in AT-3091's substitution set |
| vload4 vs the other access-chain sites | Same as W5 |
| Zero-fill local arrays in ports and fixtures | §8.1: explicit zero-fill before a conditional `vload4` in the ports and the AT-3084/3085/3088 fixtures; a review item; risk 10 |
| De-duplication against `SubgroupOpInDivergentContext` | Same as W4 |
| Inventory test mechanism | §3.1/AT-3047: exhaustive `match` with no wildcard arm (`classify`), clippy lint denied on the function |
| AT-3055 cold build; injected-table ATs vs rule 9 | AT-3055 becomes a CI shell step that reuses built artifacts. §10 says which ATs are host-logic tests with injected tables (AT-3058–3062, AT-3081, AT-3081b, AT-3087d) and that each modelled behaviour also has a real-GPU AT |
| CU3 harness memory and tensor order | The harness sets its own 8 GiB cap (§10, §11). `tensors.txt` is K then M; tables, `--classes` and the picks are M first (§11) |
| 95 % gate near the noise floor | Per-round ratios recorded. The PASS/INCONCLUSIVE/MISS rule is fixed before measuring, with one 3-round rerun on INCONCLUSIVE and the verdict on 6 rounds (§11, AT-3101) |
| `HirStmt::VectorLoad4` touches ~7 walkers | §16 `files_to_modify` lists lower, coopmat_flow, coopmat2_flow, emit.rs and coopmat2.rs |

#### Also changed
- AMD: `@subgroup_size(32)` is accepted where `subgroupSizeControl` covers 32, through `requiredSubgroupSize`.
  This answers the reviewer's vendor concern in part. It is untested, because there is no AMD hardware here.
- `@subgroup_size(32)` requires a workgroup `(X, 1, 1)` with `X % 32 == 0` (`SubgroupSizeWorkgroupShape`,
  AT-3076b).

#### Declined or not resolved in r3
- **`dispatch_zero_copy`'s length check is not exercised by a test.** It needs a torch CUDA tensor. It is one
  helper call reviewed in code and is named as untested in the CU2 delta.
- **The linear-layout probe is evidence, not a guarantee** (risk 8).
- **The SPIR-V size marker can be stripped by external tools.** The sidecar cross-check catches that when a
  sidecar is present (risk 9).
- **The kernel-side q6 `@precondition`** depends on the M3.18 grammar expressing `%`. If it cannot, the harness
  check is the gate.
- **The ports' extra `W` hole must equal LR/32.** The harness derives it, and a mismatch is caught by the
  oracle, not the compiler.
- **Carried over from r2:** NVML on GB10, `cuModuleUnload` with queued launches, `__syncthreads` with exited
  threads, the ggml byte-dump cross-check, and 64-bit shuffles.
- **Not checked by me:** the full-mask UB on sm_121, and Intel's subgroup behaviour.

### 17.3 r3 → r4 (narrow)

What I checked before accepting:
- `grep` finds no `subgroup_size_control`, `compute_full_subgroups` or `Vulkan13Features` anywhere in
  `crates/axc-runtime/src`, so BLOCKING-A is real. The device is created from individual feature structs
  (`context.rs:587-591`), not from the 1.2 aggregate the reviewer named, but neither feature is enabled.
- The validation-layer pattern is at `rewrite_verify_cli.rs:252-290`, and the layer manifest is installed on this
  box.
- `prepare_kernel` compiles outside the cache lock (`context.rs:1821-1832`).
- MCP `bench_variant` has a Lavapipe subprocess test pattern (`mcp_roundtrip.rs:536`, AT-1114).
- mv.cu's `med` is the upper median (`v[v.size()/2]`, :730).

| Finding | Resolution |
|---|---|
| BLOCKING-A: `requiredSubgroupSize` and `REQUIRE_FULL_SUBGROUPS` need `subgroupSizeControl` and `computeFullSubgroups` **enabled** | New §7.4 point 4a. At device creation, query `VkPhysicalDeviceSubgroupSizeControlFeatures` and, when both features are reported, chain the individual struct with both enabled, adding `VK_EXT_subgroup_size_control` below 1.3. Not the 1.3 aggregate (`pNext-06532`). Record both in `EnabledDeviceFeatures`; points 2 and 4 decide on **enabled** flags. `context.rs` and `coopmat.rs` are in §16. AT-3087f (NVIDIA, `axc bench` under `VK_LAYER_KHRONOS_validation`, zero `Validation Error` lines, layer-missing = fail) and AT-3087g (Lavapipe CI, required size = the device minimum, zero validation errors) |
| W-A: k = 0 / m = 0 satisfy the divisibility conditions | The warp-index and workgroup-index rules now require `k > 0` and `m > 0` |
| W-B and optimistic #1: probe construction | §7.4 point 4. Hand-built rspirv SPIR-V (`layout_probe.rs`) using `SubgroupId`, `SubgroupSize`, `SubgroupLocalInvocationId` and `LocalInvocationIndex`. Built with the kernel's exact stage flags, pNext and SPIR-V version. Cache key includes these. No marker, so no recursion. Runs after the kernel-cache lock is released; its own result mutex is never held across the dispatch |
| W-C and optimistic #3: AT-3055 passes on any failure | §10 step captures the output and requires a non-zero exit, the guard's exact panic text, and `0 passed; 1 failed` |
| W-D: llvmpipe's size depends on the host | AT-3087 asserts llvmpipe with size ≠ 32 and expects `found` = the reported size; the gating text matches |
| W-E: zero-fill as source discipline | Taken: `vload4` destination arrays get an `OpConstantNull` initialiser on SPIR-V (AT-3077); other arrays and non-`vload4` kernels unchanged; risk 10 narrowed |
| W-F: no MCP test | AT-3087 and AT-3087b add an MCP `bench_variant` call over an `axc mcp` subprocess (the AT-1114 pattern) |
| Optimistic #2: enable the features | Same as BLOCKING-A |
| Optimistic #4: CU3 spread floor; upper median | `spread = max(measured, 0.01)`, so INCONCLUSIVE always covers at least [0.94, 0.95). Both sides use the upper median of 21 |
| Optimistic informational (entry-point list) | No change |

#### Declined in r4
- **Rejecting a literal-zero divisor outright in typecheck** (W-A's "ideally"). It would change which existing
  SPIR-V programs compile, and this revision is meant to be narrow. On CUDA, §5.1 already folds `/0` and `%0` to
  0. The analysis no longer treats such an expression as uniform. That can be a later cleanup.

#### Still open
- **AT-3087f runs only on the NVIDIA workstation.** CI covers the device-creation change only through AT-3087g,
  with Lavapipe's 8-lane size.
- **Everything listed open in §17.2** remains so, except the zero-fill item, which r4 now covers for `vload4`
  destinations.

### 17.4 r4 → r4.1 (mechanical; both reviewers APPROVED r4)

| Item | Resolution |
|---|---|
| P1: CI lacks the validation layer; 3087g could skip | Lavapipe job installs `vulkan-validationlayers` (owner of the manifest per `dpkg -S`); AT-3087g fails when the layer did not load (§7.4 4a; §16 ci.yml) |
| P2: workgroup ≤ required size × `maxComputeWorkgroupSubgroups` | §7.4 point 4: checked before pipeline creation, `WorkgroupExceedsRequiredSubgroupLimit`, AT-3081 injected cases. The VUID is `pNext-02756` (verified in `validusage.json`) |
| P3: zero-fill wording | §8.1: the initialiser runs once per invocation; the ports keep mv.cu's in-loop zero-fill; risk 10 reworded |
| P4: AT-3087f positive control | Known-bad run with `AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL=1` must print `VUID-…-pNext-02755`; AT-3087g has the same control |
| O5: §16 JSON did not parse | Fixed; checked with `json.loads` |
| O6: `AXC_TRACE_PIPELINE` is new code | Stated in §7.4 4a and §16, with the exact line `axc-trace: pipeline entry=<entry> required_subgroup_size=<32\|none> full_subgroups=<true\|false> workgroup_x=<X>` |
| O7: probe size parameter | `run_layout_probe(…, expected_size, …)`; kernels pass 32, AT-3087g passes 8 |
| O8: layer scope | Required only on the workstation and in CI; not a runtime dependency; gx10 unchecked |
| Coordinator: CU1a contract | New **§0.1** |
| Consistency (mechanical) | The de-duplication text said `InsideWhileBody`; the §3.3 enum names it `InsideWhile`. Renamed in the text (3 occurrences); no semantic change |

Nothing declined.

### 17.5 r4.1 → r4.2 (decisions from CU1a QA and code review; mechanical)

What I checked before deciding:
- **W1 is real.** At `34292ee`, `@workgroup(96,1,1)` plus `if gid(0u32) / 96u32 >= n { return; }` plus a barrier
  compiles for CUDA with exit 0.
- **The narrow `lshr` divergence is unreachable.** `lshr` on an i32 operand is a HIR error.
- **There is no hole-listing CLI,** hence the new script.

| Item | Decision |
|---|---|
| W1: workgroup-index rule unsound across the u32 wrap | Require X to be a power of two (§4.1). This was chosen over a launch-grid limit because it is static, needs no runtime cooperation, and covers both targets. AT-3044n; fix item 1 |
| `source_hash` meaning | The xxh3-64 of the emitted CUDA text (§3.3). This matches the code, and it is the better cache key, since it covers codegen options and emitter version. CU1b's cache key uses this meaning |
| AT-3046 "Dispatch-valued condition containing a collective" | Reworded: a Warp-valued condition with no early exit |
| AT-3045 for 3044l | 3044l excluded from the "compiles for SPIR-V" set; the warning-before-error assertion is added instead (fix item 4) |
| AT-3052 f16 literal | Means the unsuffixed `let a: f16 = 0.5;` (QA's evidence: it emits `axc_f16{0x3800u}`). `0.5f16` is out of scope (fix item 3) |
| AT-3044m and the shuffle half of AT-3046 | CU1a tests use a collective. The shuffle and `@subgroup_size(32)` forms are AT-3094 and AT-3095 in CU2 |
| Coder deviations | **All accepted**, and recorded in the doc where the doc said otherwise: guarded ops as prelude helper templates (§5.1); `CudaCodegenError::Internal`, `DriverError::CudaKernelsFailed` and `CudaUnsupported::SubgroupSizeUnsupported` (§3.3); the `axc-lexer` dependency (§3.2); `UniformitySite::Collective(SubgroupOp)` (§3.3); local arrays hoisted and zero-initialised once (§5.3); `PartialWarp` reported alongside a control reason (§4.1); the coopmat-binding diagnostic once per kernel (AT-3043/3053 unaffected); loop-reason ordering as in §4.1's most-specific-first list; uniformity warnings printed before the `Limits` error on SPIR-V (exit codes unchanged); prelude helpers not `static` (single TU); the `Limits` Display prefix change (the CLI text is still `codegen error: return inside a loop …`; the old "internal rspirv" wording was misleading) |
| AT-3042 compares the binary with itself; the §0.1 loop skips ~22 examples | `scripts/spirv_identity.py` substitutes the first value of every hole and always uses `--all` (§0.1; fix item 9) |
| M10 mutation survived | AT-3044o (fix item 2) |
| Compile check of emitted `.cu` | Owned by CU1b's AT-3057, gated on NVRTC presence |
| I/O atomicity | Temporary files then rename, with cleanup on error, for the CUDA path (fix item 8). The SPIR-V path behaves the same as before and is left alone; that goes in the backlog |
| `uses_warp_collectives` for elect-only kernels | Means "emits a `__*_sync` intrinsic"; elect-only kernels are false (fix item 5) |
| `NonUniform` message shows the Debug name | Prose `Display` per reason (fix item 6) |
| Emitter lookup fallbacks | Changed to `Internal` errors (fix item 7) |

#### Backlog (not CU1a)
- **SPIR-V internal error on f16 literals.** `let a: f16 = 0.5;` on `--target spirv` fails with the internal
  rspirv error `float lit with non-float type`. This predates the milestone, and `body.rs` is untouched. File it
  for a SPIR-V-path fix; an AT comes with that fix.
- **Narrow signed `lshr` (CUDA zero-extends at 32 bits; SPIR-V shifts at 8 or 16 bits).** This is unreachable:
  HIR rejects `lshr` on signed operands, and narrow scalar bindings do not exist. No AT in CU1b. Any relaxation of
  that HIR rule must add a differential AT.
- **CLI prints only `N hir errors` without detail** for some HIR errors, for example `0.5f16`. This predates the
  milestone.
- **SPIR-V output atomicity** (the same partial-write behaviour as the CUDA path before fix item 8).
- **Remove the `axc-codegen-cuda` dev-dependency on `axc-driver`,** which is there only for hole substitution, to
  keep that crate's test builds light.
- **Point `CooperativeMatrix` diagnostics for decode functions and the annotation flag at the construct's span**
  rather than the kernel's.

### 17.6 r4.2 → r4.3 (decisions from CU1b QA and code review; mechanical)

Checked at `af1cf60` before deciding:
- **B1:** `body.rs:2199-2202` emits `s_rem`, and the Vulkan environment text calls `OpSRem` with a negative operand
  poison (`spirvenv.adoc:4328-4333`).
- **B2:** `stream.rs` compares `Arc::as_ptr(&bound.inner) as usize` with `last_bound`, so a reused address
  skips the push.
- **Shared reduce:** `shared_reduce.axc` reads `tile[lid + 128]` for lid up to 255 in a `shared[f32, 256]` and
  writes `tile[lid]` while other lanes read it.
- **Error naming:** `GridExceedsDeviceLimit` is also used for workgroup dimensions.
- **API names:** the extra API names in §7.2 exist as listed.

| Item | Decision |
|---|---|
| B1: signed `%` emitted as `OpSRem` | Our bug, fixed now. Lowered via `OpSDiv`, with `x % 0` and `MIN % −1` giving 0 as on CUDA (§5.1). This is an enumerated byte-identity exception with re-blessed goldens. Adds AT-3063b on Lavapipe, removes the differential skips, adds a CHANGELOG **Fixed** entry, and deletes the "driver defect" wording (§0.3 item 1) |
| B2: keepalive by raw address | Arc-identity de-duplication against the pending list (§7.3), which also bounds the alternating-kernel growth. AT-3073b (§0.3 item 4) |
| `while` SIGILL | A real NVIDIA driver bug, recorded as §14 risk 11. The CUDA-only case is kept; a non-triggering data-dependent `while` is added on both legs; descriptions corrected. An upstream report is the user's decision (§0.3 item 3) |
| `shared_reduce.axc` out of bounds and racy | Fixed now, with the AT-1606 oracle updated. This is the second enumerated identity exception. The `cu_shared_reduce` fixture for AT-3065 is signed off (§0.3 item 2) |
| F1 docs | Fix now (item 18) |
| F2 AT-3069 | Fix now (item 16) |
| F3 compared-slot minimum | Fix now (item 17) |
| F4 identity unverified | QA runs the script with the exceptions file in the fix round |
| F5 CI narrower than §10 | The new `cuda` job runs the §10 commands (item 14) |
| W3 idle fails open | Fix now (item 11) |
| W4 stale context cache | Fix now. The §7.1 cache is removed, a design change (item 6) |
| W5 `bind` device | Fix now (item 7) |
| W6 `wait`/`read` on error | Fix now (item 5) |
| W7 negative interval | Fix now (item 8) |
| W8 overflow | Fix now (item 9) |
| W9 poisoning from `Drop`; a later context | Fix now (item 10) |
| W10 vendorID | Fix now, with an accessor (item 12) |
| W11 f64 checks | Fix now (item 13) |
| W12 `continue-on-error` | Fix now: a separate `cuda` job (item 14) |
| W13 gate values; `AXC_CUDA_DEVICE_INDEX` | Fix now (item 15) |
| W14 multi-thread test | Backlog to CU6. No defect is known, and the contract is covered by AT-3068 and AT-3075 |
| W15 pending growth; cache temporary name | Fixed by B2's change, and by item 19 |
| SAFETY comments; `AXC_DIFF_DEBUG`; `GridExceedsDeviceLimit` text | Fix now (item 19) |
| §7.2 API sync | Recorded in §7.2 |
| §10 driver command | `--skip at_3002`, with the reason stated (§10) |
| `dispatch_once` single wait | Backlog: performance only, and the function is test-only |

### 17.7 r4.3 → r4.4 (re-review of the CU1b fixes; mechanical)

Checked first:
- `is_idle` (`nvml.rs:23-28`) requires an empty graphics list.
- `nvidia-smi` lists Xorg and gnome-shell as `G` processes on gx10 too.
- Both GPUs read 0 % when idle.

| Item | Decision |
|---|---|
| R2-W1: the graphics list makes `Require` impossible on display GPUs | Foreign compute processes fail the gate. Graphics processes are recorded and fail it only through utilisation: 10 samples at 100 ms, maximum ≤ 2 %. A missing reading counts as not idle. Unit tests use injected readings (§7.1; §0.4 item 1) |
| R2-W3: leak consequences | Accepted and documented in §7.3: the busy marks stay, the cap bytes are not returned, and the `read` destination case is the residual risk after a fault |
| R2-W2: signed `/` skip too wide | Only `y == 0` and `MIN / −1` stay CUDA-only (§0.4 item 3) |
| R2-W4: sanitizer log lost | Print before failing (§0.4 item 4) |
| R2-W5: GPU gate accepts only `1` silently | Decided now: a shared helper fails on any value other than unset or `1`, for every GPU test (§0.4 item 5) |
| R2-W6: `make_current` does not restore the previous context | Accepted, as §7.1 already allows; documented |
| R2-B1: narrow signed-`%` constants | A code bug, sent to the Coder by the coordinator |

### 17.8 r4.4 → r4.5 (decisions from CU2 QA and code review; mechanical)

Checked before deciding:
- `lower.rs:298-319` skips the shape check while the workgroup holds holes.
- `emit.rs:497-511` emits `SPV_KHR_shader_subgroup_*`. None of these names is in the SPIR-V core grammar or in
  `vk.xml`'s `spirvextensions`; only `SPV_KHR_subgroup_vote`, `SPV_KHR_subgroup_rotate` and
  `SPV_KHR_subgroup_uniform_control_flow` exist.
- `WorkgroupExceedsPortableFloor` predates CU2.
- `ptr_read_u8_zext` and `vload4` cannot share a buffer, because their element types are incompatible.

| Item | Decision |
|---|---|
| B1: shape check skipped with holes | Re-check after hole resolution on every path. The runtime refuses `x % required != 0` and `y·z != 1` (§0.5 item 1) |
| B2: GLSL names declared as SPIR-V extensions | Remove them. The identity exception is verified structurally: only those `OpExtension` instructions may differ (item 2) |
| W1/N2: optimize aborts the run | Per-variant invalid; exit non-zero only when no variant is valid (item 3) |
| W2: CUDA rounds before checking | Check before rounding (item 4) |
| W3: port holes inconsistent | Constant-expression folding (§8.4); holes LR and TPB only (item 5) |
| W4: K unenforced | In-kernel NaN guards (§8.5), AT-3090b, and the harness check (item 6) |
| W5: marker strippable | Risk 13; CU3 note |
| W6: only x scanned | Item 1 |
| W7: test knob in production | Debug builds only, with a warning (item 8) |
| W8: driver instance limit | Risk 12; axc-py context reuse backlogged |
| W9: literal lanes ≥ 32 | Error on CUDA, and on SPIR-V under `@subgroup_size(32)`; warning otherwise (item 9) |
| N3–N8 | Items 10–15 |
| Flaky Lavapipe run | Investigation item 16 |
| W11 / AT-3091 | Ratified: exactly one portable-floor warning when workgroup > 128; not suppressed by `@subgroup_size(32)` |
| AT-3076c, AT-3087b, AT-3087f, `@precondition(K % 2048)`, `dispatch_zero_copy`, file name | Amended as listed in §0.5 |

### 17.9 r4.5 → r4.6 (design review of the r4.5 delta; for re-review)

I checked these before revising:
- `4352 = 17 × 256` (valid) and `4224 % 256 = 128` (invalid).
- `grid_search.rs:253-270` returns a fallback winner when no variant succeeded, and MCP `grid_search.rs:373-376`
  does the same.
- `resolve_wg_dim` resolves by the convention keys (`enumerator.rs:226`).
- The ports do not parse without substitution (the reviewer reproduced 7 parse errors).
- No genome fitness path exists in this repo.

| Finding | Resolution |
|---|---|
| CRITICAL-1: AT-3090b's q4 K is valid | q4 uses K = 4224 (invalid) with K = 4352 as a positive control; q6 uses 2304 with 4096 as a positive control (§0.5 item 6) |
| CRITICAL-2: §8.4 on the HIR-level path | One rule (§8.4): `resolve_single_variant` evaluates the stored workgroup expression by hole name with the same `fold_const_expr` the textual path uses. Lone `HoleRef` dims resolve by their own name, and the convention-key lookup is removed. Expression holes count for `wg_has_holes` and the hole validators. The section also specifies the AST node, the per-site error enums, the scope (only `@workgroup` args and `for` steps), parentheses, hex, suffix and negative rules, checked arithmetic, and the ordering before limits, shape check, uniformity, `LocalSize`, the CUDA block size and the sidecar. The measured, checked and written equality is tested through `axc optimize` and MCP |
| CRITICAL-3: fallback winner when all variants fail | "Valid" is defined: resolve, codegen, prepare, bench, and correctness if configured. The R3 fallback is removed on CLI and MCP. With no valid variant there is no artifact, exit 1, and a JSON-RPC error. All-invalid tests on both (§0.5 item 3) |
| W-A: unchecked arithmetic | Checked: every intermediate ≤ u32::MAX; negative, zero and division by zero rejected; no casts; an overflow test in a debug build (§8.4) |
| W-B: grammar scope | Only `@workgroup` (through a dedicated `parse_workgroup_arg`) and `for` steps; other annotations are unchanged. Parentheses, hex and suffix rules stated (§8.4) |
| W-C: ordering | Stated explicitly (§8.4), with the note that body expressions are not folded |
| W-D: the guard writes past y | The writer is `lid % LR == 0` and `live`; the `return` is at guard level, outside the lane `if`s; a partial-workgroup canary test (§8.5; AT-3090b) |
| W-E: the timing hazard | The harness checks the oracle before timing and rejects NaN; host-side `check_q4_k` is added; unchecked runs are labelled; the engine genome path is out of scope and noted (§8.5) |
| W-F: product wrap | `y == 1 && z == 1 && x % required == 0`, with a wrap test (§0.5 item 1) |
| W-G and NB3: identity classes | A separate `port-rewrite (W3/W4)` class, verified by ATs rather than bytes. B2 is its own commit, structurally checked against its parent with exact name comparison (§0.5 item 2) |
| W-H: the §8.5 coverage claim | Corrected: the ports run only on the textual path (§8.4, §8.5) |
| W-I: the definition of "valid"; VariantsDiverge mapping | `VariantStatus` enum; only valid variants are compared; the mapping is built from statuses (§0.5 item 3) |
| M = 0 wrap (pessimistic, not checked) | A guard at kernel entry; AT-3090b case (§8.5) |
| NB1: the two sites | §8.4: an AST node, both sites, and their error enums |
| NB2: resolution by convention key | §8.4: resolution by hole name; the convention lookup is removed |
| NB4: AT-3090b on Lavapipe | The Lavapipe leg is compile plus `spirv-val` only, unconditional; NaN checked with `is_nan` (the payload may be canonicalised, per the pessimistic reviewer's vendor note, so not a bit pattern) |
| NB5: guard placement | Placed after `row`/`live` and before the first collective; writer and return placement stated (§8.5) |
| NB6: order | Implementation order at the top of §0.5 |
| NB7: span-less enumerator error | `EnumerateError::SubgroupSizeWorkgroupShape { x, y, z }`, whose text contains the variant name |
| NB8: the vload4 reserved list | A separate `is_reserved_vload_builtin` list, plus a test (§0.5 item 15) |
| NB9: suffix and negative rules | Stated (§8.4), with a test for each |
| Optimistic test suggestions | Folded into §8.4's test list and §0.5 items 1, 2 and 6. For W9, the boundary values 31 and 32 are added to item 9's tests |

One reviewer suggestion conflicts with the other: NB4 asked for a bit-pattern NaN check, while the pessimistic
vendor note said payloads may be canonicalised. I chose `is_nan`, so a result that contains any non-NaN value
still fails the all-NaN check.

### 17.10 r4.6 → r4.7 (narrow; back to the pessimistic reviewer)

I checked these before revising:
- `examples/two_pass_reduce.axc:39,81` use `@workgroup(?WG, 1, 1)`.
- MCP `grid_search` calls `bench_variant::handle` (`mcp/tools/grid_search.rs:322`), not `resolve_single_variant`.
- `grid_search.rs:216-230` runs correctness before bench.
- `KernelAnnotations` is constructed at the nine sites listed in §0.5 item 3; AT-1019 and AT-1020 are in
  `enumerator.rs`, and AT-1022 to AT-1026 are in `grid_search.rs`.
- AT-1027 to AT-1030 are argument-parsing tests in `optimize.rs`, so they are listed as unaffected rather than as
  to-rewrite, as the request had it.

| Finding | Resolution |
|---|---|
| CRITICAL-A: the M = 0 case cannot fail | Dispatch exactly 1 workgroup with `m = 0` and a valid K; non-zero minimal buffers; assert completion, the untouched canary, and 0 sanitizer errors on CUDA (§0.5 item 6) |
| W-1 (a): false "unchanged" claim | Restated as a behaviour change and bug fix (non-`workgroup_x` hole names were benched at size 1). A `?WG` optimize test and a CHANGELOG **Fixed** line; the tests and constructors to rewrite are listed (§8.4; §0.5 item 3) |
| W-2 (b): lone `?hole` not stored | Stored as a one-term `ConstExpr` and folded through `fold_const_expr`, giving the u32 range check; a test with `?[4294967360]` (§8.4) |
| W-3 (c): the MCP path | MCP `grid_search` is on the textual path through `bench_variant`; the path table and item 1 are corrected |
| W-4 (d): validity order and divergence | Code order (correctness, then timing); divergence decided after all statuses are known, over valid variants only; an ordinal-mapping test (§0.5 item 3) |
| N3 (e): API change | `NoValidVariants` replaces `NoSuccessfulVariants`; `fallback_used` removed from the Rust and MCP results; CHANGELOG **Changed** and MCP tool description (§0.5 item 3) |
| N5 (f): test order | The NVIDIA all-invalid test moves to item 1; item 3 uses the Lavapipe all-invalid trigger that exists at its commit |
| N6 (g): associativity | `8 / 4 * 2` → 4 and `16 / 3 * 3` → `NonExactDivision`, at both sites (§8.4 tests) |
| W-5 (h): two classes | One class per example, enforced by the script; how a future overlap would be handled is stated (§0.5 item 2) |
| W-6: M = 0 buffer sizes | Minimal non-zero `w`, `x` and `y` (§0.5 item 6) |


## E1 — `@hoist_index_base` (CUDA pointer hoist; form verified, bound trusted, launch checked against 2^32, optional device trap)

Full design: `.pipeline/milestones/E1-hoist-index-base.md` (r5). `@hoist_index_base(buffer, bound)` is a **trusted claim, not a verified one**: form verified, bound trusted, launch checked against 2^32, optional device trap.

- **The claim, on u32 values.** For every executed rewritten read of the annotated readonly buffer, `base + index < bound`, so the u32 sum never wraps. `bound` is a small expression (`INT`, a u32 scalar parameter, `add`, `mul`, `div`) whose worst case must stay below 2^64 (checked in HIR); a hole, a literal zero divisor or another name is `HoistIndexBaseBadBound`.
- **The rule.** A read `B[idx]` or `vload4(dst, at, B, idx)` of the annotated buffer is rewritten when `idx` is a u32 `add` with exactly one operand an immutable kernel-body `let` u32 (not a parameter, not an induction variable) declared outside the innermost enclosing loop. Seven new `HirError` variants report the misuses (`HoistIndexBase{UnknownBuffer,NotReadonly,BadBound,Duplicate,NoSite,MixedViews,AmbiguousSite}`).
- **Emitted form.** After the base's `let`: `const uint4* axc_ib<N> = reinterpret_cast<const uint4*>(<param>) + (unsigned long long)<base>;` (scalar view: `const T* axc_ib<N> = <param> + (unsigned long long)<base>;`); reads become `axc_ib<N>[<other>]`. The emitter counts every site exactly once (`CudaCodegenError::Internal`, "index-base site mismatch", otherwise).
- **Sidecar.** Schema 1002 only for kernels with rewritten reads, with `index_base_hoists` as the LAST field of `CudaKernelMeta` (serde-skipped when empty, so every other sidecar stays schema 1001 and byte-identical). Each entry: `buffer_position`, `param`, `view` (scalar or vec4 element type), `sites`, `bound` (the term: `Lit`, `Scalar{member_index,name}`, `Add`, `Mul`, `Div`), `bound_text` (canonical, e.g. `mul(m, mul(9, div(k, 256)))`) and `bound_status`; the checked build also records `check_index_wrap`. The runtime accepts a sidecar iff `schema == (1002 if hoists non-empty else 1001)`, and for a 1002 sidecar also requires `xxh3_64(source) == source_hash` (`SourceHashMismatch`, before NVRTC; 1001 is not hash-checked because R5's hand variants load that way on purpose). The runtime does **not** check any binding length against the bound: the claim is about index values, not buffer sizes.
- **Launch check.** `CommandStream::dispatch` evaluates each bound first, in checked u64 arithmetic, and refuses on a zero divisor, an overflow, or a bound above 2^32 (`CudaError::IndexBasePrecondition`). A refused launch launches nothing and leaves the stream usable.
- **Device trap (optional).** `axc compile --target cuda --cuda-check-index-wrap` (`CudaCodegenOptions.check_index_wrap`) emits `axc_ib_chk(base, other, bound, site)`, which fails an `__assertfail` + `__trap()` when `base + other >= bound`. Spike S-1: the driver reports `CUDA_ERROR_ASSERT` (710), not 700, and prints the assertion on stderr (AT-3157). It is a test build, not the default. **CU5 rule:** `--debug` on the CUDA target will imply `check_index_wrap`.
- **C++ UB.** The pointer `param + base` is formed at the base's declaration, also on paths where no read follows. In C++ ([expr.add]) forming a pointer beyond the array object is undefined at evaluation, not merely at use. E1 relies on NVRTC/NVVM lowering it to a `getelementptr` whose unused out-of-range `inbounds` result is poison only if used: C++-level UB tolerated by the NVVM lowering, like the prelude's reliance on NVVM for the arithmetic right shift. It does not arise for Q4 (the pointer is formed after both guards, with `row <= m - 1`), and R5's timed `port_rowptr` cubins already do it.
- **Vulkan.** The annotation is validated and otherwise inert: no rewrite, no check, SPIR-V byte-identical (`scripts/spirv_identity.py`). The asymmetry is intended: a launch with `bound > 2^32` is refused on CUDA and runs on Vulkan with the defined u32 wrapping semantics. Because the SPIR-V is identical with or without the annotation, the CPU oracle and the CUDA-vs-Vulkan differential cannot see a wrong annotation; what catches one is HIR (the form), the launch check (a bound above 2^32), the device trap in a checked build, and `axc rewrite-verify` (below).
- **Hand-off requirement.** A consumer that compiles the emitted `.cu`, or loads its cubin, without `axc-runtime-cuda` must, for every launch of a kernel whose sidecar has `index_base_hoists`, evaluate each `bound` from that launch's arguments in checked 64-bit arithmetic. It must refuse the launch if a divisor is 0, if any step overflows, or if the bound exceeds 2^32.
- **Graphs.** A captured launch is checked once, at capture; a replay with patched parameters bypasses the check, so a graph path must re-check on every patch.
- **Identity.** `scripts/cuda_identity.py` against the pre-E1 base: all but `q4k_matvec_v32.axc` byte-identical (`.pipeline/benchmarks/cuda/E1-IDENTITY.txt`). AT-3133 (R5's git-diff guard) is retired.
- **`axc rewrite-verify` and the MCP `verify_rewrite` (r4/r5).** A rewrite that keeps or adds a claim on a kernel is rejected (`interface_mismatch`, sub `trusted_claim_changed`, with `added`, `changed`, `body_changed`, `strategy_changed`, `space_exceeds_cap`) unless that kernel is unchanged: its default CUDA `.cu` is byte-identical and its sidecar claim entries are equal, at every assignment of the strategy-hole product (256 assignments at most; the two files' hole maps must be identical) and at the request's own assignment (r7), for every kernel of both files regardless of `--kernel`. Dropping a claim passes. A `rewrite-verify` PASS on a rewrite that keeps a claim certifies that every claimed kernel's CUDA program and claims are unchanged at exactly every assignment of the declared candidate product and the request's own assignment. Compiling the certified file later at any other `--strategy-value` is outside the certificate, on CUDA as on Vulkan. An agent-facing CUDA path must compile at certified assignments.
- **What the source-hash check does not cover (r7).** It refuses a schema-1002 sidecar paired with a different `.cu`. It does not cover a sidecar edited down to schema 1001 with `index_base_hoists` removed and kept next to the hoisted `.cu`: that pair loads with no launch check, because 1001 loads are never hash-checked (R5's hand variants load that way on purpose). Follow-up: tag those variant loads explicitly, then hash-check 1001 too.
