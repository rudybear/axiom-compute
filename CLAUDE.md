# AXIOM-Compute -- Project Context

## Project Identity

AXIOM-Compute is the **GPU/GPGPU sister project to [AXIOM](https://github.com/rudybear/axiom)**. Same thesis (AI-first language with semantic annotations that unlock downstream optimizations), different target (SPIR-V → Vulkan compute / OpenCL / WebGPU, instead of LLVM IR → clang -O2 → native CPU).

**This is NOT a shader/graphics language.** It is a compute language for AI agents to produce optimized GPGPU kernels across NVIDIA/AMD/Intel/Apple/mobile without CUDA lock-in.

**Repository:** https://github.com/rudybear/axiom-compute

See `DESIGN.md` for the living design document and `.pipeline/PIPELINE.md` for the 7-agent development workflow.

---

## Thesis (two sentences)

LLMs iteratively optimize CUDA kernels today at the source-text level, but every published system (Sakana AI CUDA Engineer, Kevin, CUDA-L1, EvoEngineer, STARK) operates on raw CUDA where optimization intent is implicit, leaving the rewrites vulnerable to reward hacking and correctness regressions. AXIOM-Compute makes that intent first-class (`@coalesced`, `@occupancy`, `@cooperative_matrix`, `@equiv_fp_tol`) so the compiler *verifies* what the LLM claims, producing portable SPIR-V that downstream vendor drivers can finish optimizing.

---

## What transfers from AXIOM, what doesn't

**Transfers:**
- Rust multi-crate compiler skeleton (lexer → parser → HIR → MIR → codegen → driver)
- `Spanned<T>` AST/IR node wrapper
- Annotations as first-class data
- MCP server for agent integration
- `@strategy { ?holes }` for LLM-driven autotuning
- `@strict` module discipline (`@intent` + `@complexity` + at least one pre/postcondition)
- 7-agent development pipeline
- Self-optimize loop (LLM reads → proposes rewrite → benchmark → iterate)

**Does NOT transfer (CPU-specific):**
- `noalias` on every pointer param (GPU has no pointer aliasing model like LLVM's)
- `nsw` on integer arithmetic (GPU ALUs don't poison like LLVM)
- `fast-math` via `@pure` (shader compilers have their own fast-math)
- Arena allocators (kernels don't have heaps)
- `@lifetime(scope)` heap-to-stack promotion (no stack/heap distinction on GPU)

The GPU optimization vocabulary is different and ~3× larger than CPU. See `DESIGN.md §3.2`.

---

## Beachhead

**llama.cpp Vulkan backend.** Current gaps (2025-2026):
- ggml-org/llama.cpp #16230: Vulkan-vs-CUDA performance regression
- ggml-org/llama.cpp #17273: Vulkan-vs-CUDA gap on A100
- ollama/ollama #15601: AMD users leaving ~56% tok/s on table
- ggml-org/llama.cpp #21517: Intel Arc Q8_0 at 21-24% of peak bandwidth

First target: match hand-tuned llama.cpp Vulkan within 5% on RTX 4090, beat it by ≥25% on AMD APU / Intel Arc, using **a single annotated source** producing portable SPIR-V.

---

## Architecture

```
AXIOM-Compute Source (.axc)        <- AI agents read/write
       |
       v
Lexer / Parser                     <- Port from AXIOM
       |
       v
HIR (annotation validation)
       |
       v
MIR (@strategy holes)              <- Autotuner resolves here
       |
       v
Dual codegen:
   Path A: LLVM IR -> LLVM SPIR-V backend (official Jan 2025, OpenCL flavor)
   Path B: rspirv direct -> Vulkan flavor with decorations
       |
       v
spirv-val  (reject malformed IR)
spirv-opt  (peephole, DCE)
       |
       v
SPIR-V binary -> Vulkan compute (ash) / OpenCL / WebGPU
       |
       v
Correctness oracle (@equiv_fp_tol) + benchmark
       |
       v
Self-optimize loop (LLM reads metrics -> proposes next @strategy values)
```

---

## Technology stack

- **Language:** Rust (target ~30-50K LOC across 7 crates, mirrors AXIOM)
- **SPIR-V emission:** `rspirv` (direct) + LLVM SPIR-V backend (via `.ll` text, mirror AXIOM)
- **GPU runtime:** `ash` for Vulkan, OpenCL ICD for OpenCL compute
- **Validator/optimizer:** `spirv-val`, `spirv-opt` from SPIRV-Tools
- **Build:** Cargo workspace
- **CI:** GitHub Actions (Linux + Lavapipe software fallback; NVIDIA/AMD/Intel smoke tests on self-hosted runners later)
- **Testing:** unit + integration + `spirv-val` + cross-vendor execution smoke + benchmark baselines

---

## Current milestone

**M0 -- Bootstrap.** Cargo workspace, crate skeletons, lexer port, "empty kernel" SPIR-V codegen, CI. Exit gate: `axc compile empty_kernel.axc -o empty.spv && spirv-val empty.spv` clean on CI.

After M0 is approved by both design reviewers → implement via Coder → QA → dual code review → merge.

---

## Hard rules (from parent project + verified incidents)

1. **Memory limits:** test executables must not exceed 50 GB (prior 336 GB crash incident).
2. **Independent verification is mandatory.** Agents lie about their own work. Every implementation claim is verified by a separate agent that reads the actual diff.
3. **Verdict enforcement:** every reviewer emits `{"verdict": "APPROVE|REJECT|NEEDS_REVISION", ...}` as the first key. Supervisor parses and gates the next phase on FAIL.
4. **No coding before design approval:** both design reviewers must APPROVE (via JSON verdict) before Coder starts.
5. **Issues go to Architect, not Coder:** if code review finds design problems, the Architect revises.

---

## 7-Agent pipeline (mirrors AXIOM)

| # | Agent | Model | Role |
|---|---|---|---|
| 1 | Architect | Opus | Design spec + plan + test requirements |
| 2 | Optimistic Design Reviewer | Sonnet | Validate feasibility, completeness |
| 3 | Pessimistic Design Reviewer | Opus | Adversarial review, UB/principle holes |
| 4 | Coder | Sonnet | Implement exactly what was agreed |
| 5 | QA | Sonnet | Verify diff conforms to plan -- never trust, always verify |
| 6 | Optimistic Code Reviewer | Sonnet | Spec compliance, quality |
| 7 | Pessimistic Code Reviewer | Opus | UB, races, correctness holes |

Templates live under `.pipeline/templates/`. Config under `.pipeline/config.json`.

---

## Anti-patterns to avoid

1. **No type inference.** Every type is explicit.
2. **No implicit returns.** Every function has `return`.
3. **No operator overloading.** `+` is always numeric add.
4. **No feature without a test.** Every feature ships with at least one correctness test on at least one GPU vendor.
5. **Annotations are first-class data, not decorations.**
6. **Parser must recover gracefully** -- report ALL errors.
7. **No string types for structured data.**
8. **No `>>` operator.** Use `shr()` / `lshr()` (same rationale as AXIOM).
9. **No mocking GPU execution in tests.** Correctness must be verified against real GPU (Lavapipe software GPU is the CI fallback).

---

## Current feature set

M0 complete: 7 crate skeletons, empty-kernel SPIR-V 1.3 codegen, spirv-val integration test. GPU execution (Lavapipe fallback) begins M1 — anti-pattern #9 is formally relaxed for M0 codegen-only milestone (syntactic validation via spirv-val substitutes).

M1.5 complete: real Vulkan compute dispatch via ash 0.38; saxpy + vector_add execute on Lavapipe (CI) with bit-close-to-CPU-reference correctness; anti-pattern #9 formally re-armed.

CUDA backend (CU1a/CU1b): `axc compile FILE --target cuda -o out.cu` emits self-contained CUDA C plus a sidecar
(crates `axc-codegen-cuda` and `axc-runtime-cuda`; the runtime loads libcuda/NVRTC/NVML with `dlopen`). It needs
`--features cuda` on `axc-driver` to run. Kernels that use cooperative matrices are rejected on this target. Design:
`.pipeline/milestones/CU-cuda-backend.md`.

Known driver issue: the NVIDIA Vulkan driver (580.196.11) dies with SIGILL at pipeline creation for a `while` loop
that sums its induction variable with a trip count loaded from a buffer. The module is valid and runs on Lavapipe
and CUDA. See design §14 risk 11; the CUDA-only case `control_while` in `cuda_differential.rs` covers it.

CU2 (CUDA backend stage 2, language features on both backends): `vload4(dst, dst_at, src, vec_index)` (16-byte loads into a local `array[T,N]`; the source buffer is a "vector buffer", used otherwise only by scalar `buf[i]`), `subgroup_shuffle` / `subgroup_shuffle_xor` (u32/i32/f32), `@subgroup_size(32)` (a runtime requirement: 32-lane full subgroups, verified at pipeline creation, plus a linear-layout probe). Sidecar schema 5 only for kernels that use them. Ports of the E0-CUDA `q4_v32` and `q6_v14` matvec designs: `examples/q4k_matvec_v32.axc`, `examples/q6k_matvec_v14.axc`.

R5 (small-matrix matvec, engine request; design `.pipeline/milestones/R5-small-matvec.md`): `matvec_pass --sync each-pass-spin` (a host wait that polls `cuEventQuery`; `HostWait::{Sleep,Spin}` and `host_waits` counters in the result JSON), `matvec_pass --q6-source FILE` (an ABI-checked alternative Q6 source; the JSON records `q6_source` and each kernel's `cu_xxh3`), and the static tool `crates/axc-runtime-cuda/examples/r5_static.rs` (SASS facts, the Wide shift-lowering text transform, bisection variants; writes `.pipeline/benchmarks/cuda/R5-STATIC.{json,md}` and `r5/variants/`). Nothing in R5 measures time; static facts are never evidence of speed. Hand-off: `.pipeline/benchmarks/cuda/R5-HANDOFF.md`. H5 candidate: `examples/r5/q6k_matvec_v14_fs.axc`. R5 Addendum B adds the row-pointer variants `port_rowptr_q4_lr256`/`_lr160` (a text transform of the Q4 port, `r5_static build --rowptr`) and the static load-order check (`lane_first`, weight-pointer reloads; a `-lineinfo` rebuild, `nvdisasm`, the ELF parameter offsets) over the 14 Q4 cubins, AT-3140..3145. `Nvrtc::compile_with_extra` accepts only `--include-path=DIR` and `-lineinfo`.

E1 (`@hoist_index_base(buffer, bound)`, design `.pipeline/milestones/E1-hoist-index-base.md`): form verified, bound trusted, launch checked against 2^32, optional device trap. A trusted claim, not a verified one. CUDA rewrites the annotated reads through a 64-bit pointer `axc_ib<N>` (sidecar schema 1002 only for such kernels); the runtime refuses a launch whose bound exceeds 2^32; `axc compile --target cuda --cuda-check-index-wrap` builds the device trap (`CUDA_ERROR_ASSERT` 710); Vulkan ignores it. Only `examples/q4k_matvec_v32.axc` carries it. Hand-off: a consumer that loads the emitted cubin without `axc-runtime-cuda` must evaluate each sidecar bound per launch in checked 64-bit arithmetic and refuse on a zero divisor, overflow, or a bound above 2^32. `axc rewrite-verify` rejects a rewrite that keeps or adds a claim on a kernel unless the claim and the kernel's default CUDA program are unchanged at every assignment of an identical strategy space and at the request's own assignment (a certificate covers exactly those; compile a certified file only at them).

---

## GPU test execution (M1.5+)

GPU-dispatch integration tests are `#[ignore]`-gated and require `AXC_ENABLE_GPU_TESTS=1` plus a responsive Vulkan ICD. CI uses Lavapipe via `VK_DRIVER_FILES`. Env vars:

- `AXC_ENABLE_GPU_TESTS=1` — enables GPU integration tests; unset skips them; any other value FAILS the test ("set to 1 or unset"). Every GPU test goes through `axc_runtime::gpu_tests_enabled()`
- `AXC_PHYSICAL_DEVICE_INDEX=N` — override physical device selection (default: first compute-capable)
- `AXC_FENCE_TIMEOUT_MS=N` — fence wait timeout in milliseconds (default: 10000)
- `AXC_TRACE_PIPELINE=1` — (CU2) print one `axc-trace: pipeline entry=<entry> required_subgroup_size=<32|none> full_subgroups=<true|false> workgroup_x=<X>` line to stderr per created compute pipeline. The layout probe's own pipelines print this line too (`entry=` is the probe's entry point); filter on the kernel's `entry=` when counting pipelines
- `AXC_LAVAPIPE_LEG=1` — (CU2) set only by the CI Lavapipe job; enables the Lavapipe-leg tests in `crates/axc-runtime/tests/lavapipe_subgroup.rs` (they fail if the device is not llvmpipe or reports a 32-lane subgroup). Workstation QA sets it together with `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`
- `AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL=1` — (CU2, test plumbing only, honoured only in debug builds (`cfg!(debug_assertions)`), logs a `tracing::warn!` when active) record `subgroupSizeControl`/`computeFullSubgroups` as enabled but do not enable them on the device; the positive control of AT-3087f/g
- `VK_DRIVER_FILES=<path>` — Vulkan ICD JSON path (Vulkan Loader 1.3.207+, Mesa 23+)
- `VK_ICD_FILENAMES=<path>` — legacy ICD path (older Vulkan Loaders)

CI runs `cargo test --workspace && cargo test --workspace --lib --bins --tests -- --ignored`.

For Lavapipe: `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json`
_The ICD file name depends on the Mesa package: current Ubuntu 24.04 (Mesa 25.2) installs `lvp_icd.json`; older builds use `lvp_icd.x86_64.json`. CI lists both, colon-separated, and fails if no llvmpipe device is found. Run `ls /usr/share/vulkan/icd.d/` to confirm which is present._

---

## CUDA test execution (CU1b+)

CUDA tests are `#[ignore]`-gated. They need a CUDA driver, an NVRTC, and `--features cuda` on `axc-driver`
(`crates/axc-runtime-cuda` needs no feature). A CUDA test run on a build without the feature fails
(`cuda_feature_guard`), so a skipped run cannot look green.

- `AXC_ENABLE_CUDA_TESTS` — set to `1` to run the CUDA tests; unset to skip them. Any other value FAILS the test
  ("set to 1 or unset"). The differential tests also need `AXC_ENABLE_GPU_TESTS=1` and the NVIDIA Vulkan ICD
  (`VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json`); setting exactly one of the two fails.
- `AXC_ENABLE_R5_STATIC_TESTS` — (R5) set to `1` to run the `#[ignore]` tests of `crates/axc-runtime-cuda/examples/r5_static.rs`; unset to skip. Any other value FAILS ("set to 1 or unset"). With `1`, `AXC_R5_NVRTC_LIB` must be set.
- `AXC_R5_NVRTC_LIB=<path>` — (R5) the NVRTC 13.0 library the static tests build with (the facts are pinned to 13.0; another version fails). Headers for the one source that includes `<cuda_fp16.h>` are read from `include/` next to the library. It needs `LD_LIBRARY_PATH` to include the library's directory (the builtins library is found there).
- `AXC_ENABLE_HISTORY_TESTS` — (E1) set to `1` to run the `#[ignore]` history test AT-3151 (a) (`crates/axc-driver/tests/e1_cuda.rs`: no existing codegen golden was modified or deleted since design base `177f29c`); unset skips; any other value FAILS ("set to 1 or unset"); with `1` a checkout without `177f29c` FAILS (fetch full history). CI's depth-1 checkout cannot run it, so CI does not set it; workstation QA does.
- `AXC_CUDA_DEVICE_INDEX=N` — CUDA ordinal (default 0). A value that is not a non-negative integer is an error.
- `AXC_CUDA_DRIVER_LIB=<path>` — libcuda to load (default `libcuda.so.1`).
- `AXC_NVRTC_LIB=<path>` — libnvrtc to load (default: the newest installed NVRTC that the driver can run).

QA commands (GPU tests share one device: use `--test-threads=1`, report correctness, not timings):

```
cargo test --workspace
AXC_ENABLE_CUDA_TESTS=1 cargo test -p axc-runtime-cuda -- --ignored --test-threads=1
AXC_ENABLE_CUDA_TESTS=1 AXC_ENABLE_GPU_TESTS=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json \
    cargo test -p axc-driver --features cuda -- --ignored --test-threads=1 --skip at_3002
BIN=$(cargo test -p axc-runtime-cuda --test cuda_short_circuit --no-run --message-format=json \
      | jq -r 'select(.reason=="compiler-artifact" and .target.name=="cuda_short_circuit" and .executable!=null) | .executable')
AXC_ENABLE_CUDA_TESTS=1 compute-sanitizer --tool memcheck --error-exitcode 1 \
    "$BIN" at_3069_short_circuit_overshoot --exact --ignored --nocapture --test-threads=1
```

R5 static line (host tools: NVRTC 13.0, and `cuobjdump` and `nvdisasm` from the CUDA 12.9 toolkit in `/usr/local/cuda/bin`, which must be on `PATH`; no GPU for the static tests). With only `AXC_ENABLE_R5_STATIC_TESTS=1` the CUDA-gated R5 tests (AT-3128, AT-3129) print "skipping" and pass; with only `AXC_ENABLE_CUDA_TESTS=1` (the CUDA line above) the static-gated ones (AT-3125b, AT-3126 build half, AT-3130, AT-3131 static leg) skip the same way. The one command that runs every R5 `#[ignore]` test sets both gates (and needs the GPU):

```
AXC_ENABLE_CUDA_TESTS=1 AXC_ENABLE_R5_STATIC_TESTS=1 AXC_R5_NVRTC_LIB=/usr/local/lib/ollama/mlx_cuda_v13/libnvrtc.so.13.0.88 \
    LD_LIBRARY_PATH=/usr/local/lib/ollama/mlx_cuda_v13 \
    cargo test -p axc-runtime-cuda --example r5_static -- --ignored --nocapture --test-threads=1
AXC_ENABLE_HISTORY_TESTS=1 cargo test -p axc-driver --test e1_cuda -- --ignored   # AT-3151 (a): needs `177f29c` in the checkout
# E1 identity (AT-3133, the R5 git-diff guard, is retired as of E1): every example but the Q4 one is byte-identical to the pre-E1 base
git worktree add "$SCRATCH/e1-base" 177f29c
(cd "$SCRATCH/e1-base" && cargo build --release -p axc-driver) && cargo build --release -p axc-driver
python3 scripts/cuda_identity.py --base-axc "$SCRATCH/e1-base/target/release/axc" --new-axc target/release/axc \
    --examples "$SCRATCH/e1-base/examples" --new-examples examples --out "$SCRATCH/cuid" \
    --expect-changed scripts/e1_expected.txt --report .pipeline/benchmarks/cuda/E1-IDENTITY.txt
python3 scripts/spirv_identity.py --base-axc "$SCRATCH/e1-base/target/release/axc" --new-axc target/release/axc \
    --examples "$SCRATCH/e1-base/examples" --new-examples examples --out "$SCRATCH/spid"
```

`--skip at_3002` leaves out a pre-existing debug-build CPU-reference test (about 14 minutes) unrelated to CUDA.
