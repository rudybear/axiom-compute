# CU — CUDA backend: one `.axc` source, SPIR-V or CUDA

**Status:** PROPOSED (architect), **revision r2**. r1 (`1b8e68a`) was reviewed: the optimistic reviewer
approved with 8 non-blocking findings, the pessimistic reviewer returned NEEDS_REVISION with 7 blocking findings
and 19 warnings. §17 maps every finding to its resolution.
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

A **codegen-limit inventory test** (AT-3047) enumerates the user-reachable `BodyCodegenError` variants by name.
If someone adds a new one, that test fails until it is classified as "mirrored in `limits`" or "coopmat-only".
This prevents silent drift.

### 3.2 Crates

```
axc-lexer → axc-parser → axc-hir (+ uniformity, limits) ─┬→ axc-codegen (SPIR-V; CU2 adds shuffle/vload4)
                                                         └→ axc-codegen-cuda (NEW, pure Rust)
axc-runtime (Vulkan; CU2 adds preflight checks)   axc-runtime-cuda (NEW; dlopen libcuda/libnvrtc/libnvidia-ml)
axc-driver ── always depends on axc-codegen-cuda; depends on axc-runtime-cuda only with feature "cuda" (default OFF)
axc-py     ── untouched
```

- **`crates/axc-codegen-cuda`.** Deps: `axc-hir` (serde), `thiserror`, `miette`, `serde`, `serde_json`,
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
/// SPIR-V: { size: kernel's @subgroup_size or None, linear: false }.
pub struct SubgroupFacts { pub size: Option<u32>, pub linear: bool }

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Uniformity { Varying, Warp, Block, Dispatch }      // lattice, Varying < Warp < Block < Dispatch

#[derive(Clone, Debug, PartialEq)]
pub struct UniformityViolation { pub site: UniformitySite, pub required: Uniformity, pub got: Uniformity,
                                 pub reason: NonUniformReason, pub span: Span }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UniformitySite { Collective(SubgroupOpKind), Shuffle, Barrier }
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
    pub uses_warp_collectives: bool,
    pub min_compute_capability: (u32, u32),  // (8, 0)
    pub source_hash: u64,                    // xxh3-64 of the source after substitution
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
}
```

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
- calls `analyze_uniformity(kernel, SubgroupFacts { size: annotation, linear: false })` and prints each violation
  as a `warning:` line, the way HIR warnings are printed today. This does not touch `HirWarning`, so no
  existing warning test changes;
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
| **warp-index rule** (requires `facts.linear`, `facts.size == Some(32)`, workgroup `(X,1,1)` with `X % 32 == 0`): `gid(0) / k` or `local_invocation_id(0) / k` with literal `k % 32 == 0`, or `lshr(…, s)` with literal `s ≥ 5` | Warp |
| **workgroup-index rule** (workgroup `(X,1,1)`): `gid(0) / k` with literal `k % X == 0` | Block |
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

**Requirements:**
- collectives (`elect`, `reduce_*`, `broadcast_first`, `all`, `any`) and shuffles require control level ≥ Warp;
- `workgroup_barrier` requires control level ≥ Block.

The reason reported is the innermost cap that brought the level down. The fixpoint terminates because levels only
decrease in a finite lattice.

`PartialWarp` applies to collectives and shuffles when the workgroup product is not a multiple of 32 (CUDA) or of
the declared `@subgroup_size` (SPIR-V; no check when the size is unknown).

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
- The `mv.cu` designs ported in CU3 pass. Their per-warp loops run `ch = warp_index; 32*ch < nv; ch += W`: Warp
  level by the warp-index rule and the fixpoint. Their cross-warp reduction barrier sits after the loop, at
  Dispatch control level, because rows are clamped with `if !live { row = M - 1 }` and nothing returns early.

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
- **Local arrays** are emitted zero-initialised (`= {}`; reading an indeterminate value is UB in C++). CU3's SASS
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
  `@subgroup_size(32)` (CU2), and the Vulkan preflight then refuses devices that do not report 32. That refuses
  Lavapipe (8 on this box) and AMD wave64 with a typed error instead of producing wrong results.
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
- **Context:** the device's primary context. **Every public entry point calls `cuCtxSetCurrent` first**, through
  a thread-local cache of the last context set, so any thread may call. `CudaContext`, `CudaKernel`,
  `DeviceBuffer` and `BoundKernel` are `Send + Sync`. `CommandStream` is `Send` and not `Sync` (methods take
  `&mut self`).
- **Device:** `AXC_CUDA_DEVICE_INDEX`, a CUDA ordinal, separate from `AXC_PHYSICAL_DEVICE_INDEX`.

### 7.2 API (signatures only)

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
    it uses (pessimistic warning).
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

### 7.4 Vulkan runtime additions (CU2)
Preflight in `crates/axc-runtime/src/context.rs::preflight_kernel_support`:
- if the module declares `GroupNonUniformShuffle`, the device must report `VK_SUBGROUP_FEATURE_SHUFFLE_BIT` for
  compute (`VkPhysicalDeviceVulkan11Properties.subgroupSupportedOperations`), else
  `DispatchError::SubgroupOperationUnsupported { op }`;
- if the sidecar carries `required_subgroup_size: 32`, the device's `subgroupSize` must equal 32, else
  `DispatchError::SubgroupSizeMismatch { required, found }`;
- `vector_buffers` bindings must have byte lengths that are multiples of 16, else
  `DispatchError::VectorBufferSizeNotMultipleOf16`.

Sidecar: `required_subgroup_size: Option<u32>` and `vector_buffers: Vec<u32>`, both skip-serialized when empty.
A sidecar that carries either gets **schema_version 5**, and the loader's allowed set becomes {1..5}. Every other
sidecar stays at 4, byte-identical. Why bump at all: an older runtime would otherwise silently ignore the new
guards.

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
`Vload4ElemTypeMismatch`, `Vload4UnsupportedElemType`, `Vload4WriteonlySource`.
HIR: `HirStmt::VectorLoad4 { local_array_id, dst_at: u32, buffer_binding: u32, param_position: u32, vec_index: HirExpr, span }`.

**SPIR-V lowering.** A buffer used by any `vload4` is declared with block member
`OpTypeRuntimeArray %v4T` and `ArrayStride 16`, instead of `%T` with `ArrayStride 4`.
- `vload4`: `OpAccessChain %ptr_v4T %var %c0 %v`, then `OpLoad %v4T`, then 4 × `OpCompositeExtract`, each stored
  into the local array.
- Scalar `buf[i]` on such a buffer: `OpAccessChain %ptr_T %var %c0 (i >> 2) (i & 3)` (`OpShiftRightLogical`,
  `OpBitwiseAnd`). Access chains may index vector components in StorageBuffer.
- Required capabilities: core `Shader` only, so it works on Lavapipe.
- The binding's byte length must be a multiple of 16 (`vector_buffers` in the meta; Vulkan preflight and CUDA
  `bind` enforce it), so no scalar access lands in a partially covered vector.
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
- Annotation with literal 32 only; any other value is `HirError::UnsupportedSubgroupSize`. Field
  `KernelAnnotations.required_subgroup_size: Option<u32>`.
- SPIR-V emission is unchanged. The sidecar gets `required_subgroup_size: 32` and schema 5, and the Vulkan
  preflight refuses devices that do not report 32 (§7.4). No pipeline subgroup-size control is requested: NVIDIA
  is fixed at 32, and requesting a size on devices with `subgroupSizeControl` is a later item.
- On CUDA it is always satisfied.
- It also feeds `SubgroupFacts.size` for the SPIR-V uniformity warnings.

**Lavapipe:** subgroup size 8 on this box. Kernels with `@subgroup_size(32)` are refused with
`SubgroupSizeMismatch`, a typed error, not a silent skip. Shuffle and vload4 semantics are still tested on
Lavapipe in CI with size-agnostic fixtures that use `subgroup_size()` (AT-3086, AT-3088).

---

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
- Memory per test ≤ 1 GiB (`set_process_alloc_cap(1 GiB)` in the harness).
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
      cargo test -p axc-driver --features cuda -- --ignored
  AXC_ENABLE_CUDA_TESTS=1 compute-sanitizer --tool memcheck --error-exitcode 1 \
      target/debug/deps/<cuda_short_circuit test binary> --ignored          # AT-3069
  ```
- **CI:**
  - It builds both new crates without CUDA, runs clippy with and without `-p axc-driver --features cuda`, and runs
    every codegen golden, negative test, uniformity test, runtime unit test and CLI test.
  - Lavapipe runs the SPIR-V shuffle and vload4 semantics tests (CU2).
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
  `tensors.txt` format (name, type, K, M, offset, bytes). Every tensor gets its own buffer padded by 256 bytes, as
  `mv.cu` does. x and the f64 oracle are as in E0-CUDA.
- **Reference:** `axiom-llm-engine/experiments/e0_cuda/mv.cu` at `d68695e`, built with
  `nvcc -O3 -std=c++17 -Xcompiler -fopenmp mv.cu -o mv` on gx10.
- **Fixed in advance (shapes, variants, metric):**

  | Pass | Tensors | `.axc` kernel and geometry | `mv.cu` reference variant |
  |---|---|---|---|
  | A: Q4_K 12288×4096 | all 72 | `q4k_matvec_v32`, LR = 160, BD = 160 | `q4_v32_lr160_r1_x32_bd160` |
  | B: Q6_K 4096×12288 | all 18 | `q6k_matvec_v14`, LR = 384, BD = 384 | `q6_v14_lr384_r1_x32_bd384` |
  | C: whole token | all 253, file order | per class the same geometry as `results/picks_x32.txt` | `mv` with `--token results/picks_x32.txt` |

- **Metric:** whole-pass time with CUDA events, one launch per tensor back to back. 3 warm-up passes, then 21
  timed passes, upper median. This is exactly E0-CUDA's method.
- **Procedure:** the `.axc` harness and `mv` alternate in 3 rounds per pass (ABABAB) in one idle session, and
  idleness is logged (`run.sh`-style gate + `IdlePolicy::Require`).
- **Gates:**
  - correctness: every tensor normwise ≤ 1e-5 against the f64 oracle, before timing, for every pass;
  - speed: `.axc` median pass time ≤ **1/0.95** × `mv.cu` median, i.e. **≥ 95 % of mv.cu's rate**, on A, B and
    C, each judged on the median of its 3 rounds;
  - the cubin for A and B contains `LDG.E.128` for the weight loads and no `STL`/`LDL` (`nvdisasm`).
- **Results:** committed under `.pipeline/benchmarks/cuda/` with the raw JSON and idle logs. The five other
  classes are reported without a gate.
- **If missed:** the result is recorded as an honest negative, with the SASS diff against `mv.cu`'s cubin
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
| AT-3042 | SPIR-V unchanged: all existing tests pass unmodified; `--target spirv` output = no-flag output for every example | suite + loop test |
| AT-3043 | Each coopmat family **and** the bare `@cooperative_matrix` flag → `CooperativeMatrix`, exit 1, no file; the same files compile for SPIR-V | negative + CLI |
| AT-3044a–h | Uniformity on CUDA: collective in `if`; in `while`; in a short-circuit RHS (reviewer's `sc.axc`); after a conditional `return`; in a `for` with a Varying bound; in a loop with a conditional `break`; a barrier in a `while` with a Varying condition; a barrier in a `for` bounded by `subgroup_reduce_max` (reviewer's `br.axc` first loop) — each rejected with the matching `NonUniformReason` | `support_negative.rs` |
| AT-3045 | The same eight sources compile for SPIR-V with one `warning:` line each naming the reason; existing `HirWarning` assertions unchanged | CLI subprocess |
| AT-3046 | Accepted by the analysis on both targets: E0 `sg_S1_R1`, `two_pass_reduce`, a collective in a `for` bounded by a scalar param, a collective after `if uniform_param > 0u32 { return; }` (Dispatch-level cap), a `while` with a mutable uniform counter | positive tests |
| AT-3047 | Return inside a loop → `Limit(ReturnInsideLoop)` on CUDA and the same message from `--target spirv` (now reported by HIR `limits`); the codegen-limit inventory test lists every `BodyCodegenError` variant as mirrored or coopmat-only | negative + inventory |
| AT-3048 | `@workgroup(48,1,1)` + collective → `NonUniform{PartialWarp}`; without collectives → compiles | ± |
| AT-3049 | Shared arena: four u8 arrays 17+17+17+49,101 (raw 49,152) → `SharedMemoryExceedsStaticLimit` (arena 49,200); one array of exactly 49,152 → compiles, meta 49,152; 1 + 49,151 → rejected (arena 49,168) | ± |
| AT-3050 | Kernel names `expf`, `min`, `template`, `threadIdx` and locals `int`, `float`, `threadIdx` compile (`cu_names.axc`) | positive |
| AT-3051 | `--debug --target cuda` → `DebugChecksUnsupportedForTarget`, exit 1 | CLI |
| AT-3052 | f16 `a * b` → `F16ArithmeticNotYetSupported`; f16 buffer, param, literal, `let`, copy and conversions compile | ± |
| AT-3053 | Three different unsupported constructs in one file → three diagnostics in one run | negative |
| AT-3054 | Emission rules visible in the goldens: signed `+` via unsigned; non-literal shift guarded on `(unsigned)n < W`; signed `%` by literal −1 → 0; float `!=` ordered; f64 reduce uses `fmin`/`fmax` | golden-grep unit tests |
| AT-3055 | `cuda_feature_guard`: with `AXC_ENABLE_CUDA_TESTS=1` and no feature, the guard test fails | subprocess `cargo test` in a temp target dir |

### CU1b (workstation, CUDA- and Vulkan-gated)

| ID | What | Verified by |
|---|---|---|
| AT-3056 | `CudaContext::new`: CC (12,0), warp 32, every symbol resolved, NVRTC path and version reported | CUDA |
| AT-3057 | Every eligible example (computed via `check_cuda_support`) compiles with NVRTC to a cubin; the printed list includes the seven of AT-3041 plus `q4km_dequant_matvec` | CUDA |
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
| AT-3069 | Short-circuit `i < n and x[i] > 0.0` with grid overshoot: run under `compute-sanitizer --tool memcheck --error-exitcode 1`, 0 errors, outputs correct | CUDA + sanitizer |
| AT-3070 | NaN compares: `(nan != nan) == false`, `(nan < 1.0) == false`, `(1.0 != 2.0) == true`, both backends | both gates |
| AT-3071 | `cu_overflow_probe` with **runtime inputs from a buffer**: `x + 1 > x` for x = i32::MAX is false; `x * 2 / 2 == x` false for x = 2³⁰; `-x == x` for x = MIN; CUDA-only: `/0 → 0`, `MIN / -1 → MIN`, `MIN % -1 → 0`, shift by 40 and by −1 → 0 / sign fill | both gates (CUDA-only rows marked) |
| AT-3072 | `bench`: `timed_passes` entries, all > 0; a 100-launch plan's median ≥ 20 × a 1-launch plan's | CUDA |
| AT-3073 | Lifetime: drop the `DeviceBuffer`, `BoundKernel` and `CudaKernel` handles while a launch is pending → no fault; `process_live_alloc_bytes()` drops by the buffer size after `submit_and_wait` | CUDA |
| AT-3074 | Poisoning (child process): an OOB kernel → driver error; later calls on that context **and on a second `CudaContext`** → `ContextPoisoned` | CUDA |
| AT-3075 | Threads: a context created on thread A is used to load, bind, dispatch and read on thread B | CUDA |

### CU2

| ID | What | Verified by |
|---|---|---|
| AT-3076 | `vload4` typecheck: each of the 6 errors of §8.1 | negative |
| AT-3077 | `vload4` SPIR-V: the buffer is declared as a v4 runtime array with stride 16; scalar accesses use two-index access chains; `spirv-val` clean; kernels without `vload4` byte-identical | unit + spirv-val |
| AT-3078 | `subgroup_shuffle`/`_xor` typecheck (types, arity) and uniformity (in `if` → CUDA error, SPIR-V warning) | negative |
| AT-3079 | Shuffle SPIR-V: `OpCapability GroupNonUniformShuffle`, the two opcodes, `spirv-val` clean | unit + spirv-val |
| AT-3080 | `@subgroup_size(16)` → `UnsupportedSubgroupSize`; `@subgroup_size(32)` → sidecar schema 5 with the field; sidecars without it stay schema 4 byte-identical | ± |
| AT-3081 | Vulkan preflight: a device without the SHUFFLE bit (unit, injected props) → `SubgroupOperationUnsupported`; size 8 vs required 32 → `SubgroupSizeMismatch`; `vector_buffers` length 20 → `VectorBufferSizeNotMultipleOf16` | unit |
| AT-3082 | CUDA goldens for `vload4` (`uint4`/`int4`/`float4`) and shuffle | golden |
| AT-3083 | NVRTC: the `vload4` kernel's cubin contains `LDG.E.128` (`cuobjdump -sass`) | CUDA |
| AT-3084 | Differential: a `vload4` fixture (u32, i32, f32; readonly and read-write; mixed with scalar reads of the same buffer) is bit-exact on CUDA, NVIDIA Vulkan and CPU | both gates |
| AT-3085 | Differential: shuffle fixture (constant lane, per-lane lane, xor masks 1..16, f32/i32/u32) bit-exact | both gates |
| AT-3086 | **Lavapipe (CI):** the size-agnostic shuffle fixture (`subgroup_shuffle(v, (subgroup_invocation_id() + 1u32) % subgroup_size())`) matches the CPU model for the device's reported size | CI Lavapipe |
| AT-3087 | **Lavapipe (CI):** a `@subgroup_size(32)` kernel → `SubgroupSizeMismatch` (typed failure, asserted) | CI Lavapipe |
| AT-3088 | **Lavapipe (CI):** the `vload4` fixture is bit-exact vs CPU | CI Lavapipe |
| AT-3089 | `examples/q4k_matvec_v32.axc` (the `q4_v32` design, `@subgroup_size(32)`): f64 oracle ≤ 1e-5 on synthetic 12288×4096 and 4096×4096, CUDA and NVIDIA Vulkan | both gates |
| AT-3090 | `examples/q6k_matvec_v14.axc` (the `q6_v14` design): same at 4096×12288 and 1024×4096 | both gates |
| AT-3091 | Both v32/v14 examples pass `check_cuda_support` and produce no SPIR-V uniformity warnings | unit |
| AT-3092 | The uniformity analysis covers shuffle: a shuffle after a Varying conditional return → rejected on CUDA | negative |
| AT-3093 | `vload4` into a local array of length 4 with `dst_at` 1 → `Vload4DstOutOfRange` | negative |

### CU3–CU6

| ID | What | Verified by |
|---|---|---|
| AT-3100 | CU3 correctness: every tensor of passes A, B and C normwise ≤ 1e-5 vs the f64 oracle (and the oracle vs `e0/results/ref` on the 7 class-first tensors ≤ 1e-12) | QA on gx10 |
| AT-3101 | CU3 speed: on A, B and C the `.axc` median pass ≥ 95 % of `mv.cu`'s median rate, 3 interleaved rounds, idle logs | QA on gx10 |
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

## 15. Open questions
None are blocking. Q1–Q6 from r1 are decided and folded into §0, §3.2, §7.3, §10, §3.1 and §0 respectively. One
item is left for the user: whether to promote the SPIR-V uniformity warnings to errors later (§3.1).

---

## 16. Architect output (template format)

```json
{
  "verdict": "PROPOSED",
  "revision": "r2",
  "agent": "architect",
  "milestone_id": "CU-cuda-backend",
  "summary": "CUDA target from typed HIR: self-contained CUDA C (inline PTX for f16/laneid), NVRTC at run time to cubin; dlopen runtime with stream-ordered transfers, process-global cap (40 GiB) and poisoning, idle-aware whole-pass bench. A shared HIR uniformity analysis (Varying<Warp<Block<Dispatch, short-circuit RHS, loop caps, fixpoint over mutable bindings, warp-index rule) gives errors on CUDA and warnings on SPIR-V; codegen-only limits move to a shared HIR pass. New for both backends (CU2): vload4 (16-byte load into a local array; SPIR-V via v4 runtime array), subgroup_shuffle/_xor (GroupNonUniformShuffle), @subgroup_size(32) with Vulkan preflight. CU3 gates the .axc ports of mv.cu's q4_v32/q6_v14 at >= 95% of mv.cu's whole-pass rate on fixed Spark shapes. Stages: CU1a codegen (CI), CU1b runtime (workstation), CU2 language, CU3 Spark perf, CU4 sqrt, CU5 tooling+f16, CU6 graphs.",
  "files_to_create": [
    {"path": "crates/axc-hir/src/uniformity.rs", "public_api": ["pub fn analyze_uniformity(kernel: &Kernel, facts: SubgroupFacts) -> Vec<UniformityViolation>"]},
    {"path": "crates/axc-hir/src/limits.rs", "public_api": ["pub fn check_codegen_limits(kernel: &Kernel) -> Vec<LimitViolation>"]},
    {"path": "crates/axc-codegen-cuda/{Cargo.toml,src/lib.rs,emit.rs,support.rs,prelude.rs,names.rs,meta.rs}", "public_api": ["pub fn emit_cuda(module: &HirModule, opts: &CudaCodegenOptions) -> Result<CudaKernelArtifact, CudaCodegenError>", "pub fn check_cuda_support(kernel: &Kernel) -> Vec<CudaUnsupported>"]},
    {"path": "crates/axc-codegen-cuda/tests/{golden.rs,golden/*.cu,support_negative.rs}"},
    {"path": "crates/axc-runtime-cuda/{Cargo.toml,src/{lib,ffi,nvrtc,nvml,context,module,buffer,stream,bench,cache,args,error}.rs}"},
    {"path": "crates/axc-runtime-cuda/tests/gpu_*.rs"},
    {"path": "crates/axc-runtime-cuda/examples/matvec_pass.rs", "purpose": "CU3 harness"},
    {"path": "crates/axc-driver/tests/{cuda_cli.rs,cuda_differential.rs,cuda_feature_guard.rs,fixtures/cuda/*.axc}"},
    {"path": "examples/{q4k_matvec_warp.axc,q4k_matvec_v32.axc,q6k_matvec_v14.axc}"}
  ],
  "files_to_modify": [
    {"path": "Cargo.toml", "changes": "add new crates to members and default-members"},
    {"path": "crates/axc-driver/{Cargo.toml,src/lib.rs,src/cli.rs,src/main.rs}", "changes": "feature cuda (default off); Target; front_end refactor; limits + uniformity calls; --target"},
    {"path": "crates/axc-lexer, axc-parser, axc-hir (typecheck, expr, hir, subgroup)", "changes": "CU2: vload4 stmt, subgroup_shuffle/_xor, @subgroup_size"},
    {"path": "crates/axc-codegen/src/{body.rs,buffers.rs,subgroup.rs}", "changes": "CU2: v4 buffer declaration + two-index scalar access when vload4 used; shuffle ops"},
    {"path": "crates/axc-runtime/src/{context.rs,metadata.rs,error.rs}", "changes": "CU2: shuffle/subgroup-size/vector-buffer preflight; schema 5 only when new fields present"},
    {"path": ".github/workflows/ci.yml", "changes": "clippy/test with --features cuda; guarded self-hosted NVIDIA step; NVRTC wheel job deferred"},
    {"path": "DESIGN.md, CLAUDE.md, CHANGELOG", "changes": "document target, env vars, new builtins; correct the MIR mention"}
  ],
  "dependency_graph": {"axc-codegen-cuda": ["axc-hir"], "axc-runtime-cuda": ["axc-hir", "axc-codegen-cuda", "libloading"], "axc-driver": ["axc-codegen-cuda", "axc-runtime-cuda (feature cuda)"], "axc-py": ["unchanged"]},
  "spirv_capabilities_required": ["GroupNonUniformShuffle (CU2, only when shuffle is used)"],
  "spirv_extensions_required": [],
  "vulkan_device_requirements": ["VK_SUBGROUP_FEATURE_SHUFFLE_BIT in compute (shuffle)", "subgroupSize == 32 (kernels with @subgroup_size(32))"],
  "cuda_requirements": {"min_compute_capability": "8.0", "warp_size": 32, "nvrtc": "newest available <= driver CUDA version", "headers": "none"},
  "technical_spec": "Sections 1-11 of .pipeline/milestones/CU-cuda-backend.md (r2)",
  "acceptance_tests": "AT-3040..3055 (CU1a), 3056..3075 (CU1b), 3076..3093 (CU2), 3100..3103 (CU3), 3110..3119 (CU4-CU6)",
  "correctness_oracle": "Section 9: f64 oracle normwise <= 1e-5 for matvec; cross-backend per-row abs bound 1e-5*sum|w x|; integers bit-exact; reductions abs bound 4 n 2^-24 sum|v|.",
  "edge_cases": "Section 13",
  "open_questions": ["Later: promote SPIR-V uniformity warnings to errors?"],
  "self_check": {"read_claude_md": true, "read_design_md": true, "no_implementation_code": true, "spirv_lowering_specified_for_every_annotation": true, "cuda_lowering_specified_for_every_hir_node": true, "memory_cap_50gb_respected": true}
}
```

---

## 17. Changes since r1

### Pessimistic review, blocking

| Finding | Verified? | Resolution |
|---|---|---|
| CRITICAL-1: collective in an `and`/`or` RHS | Yes: `sc.axc` compiles to SPIR-V with no warning | §4.1: RHS control level capped by the LHS level (`InShortCircuitRhs`); AT-3044c, AT-3045 |
| CRITICAL-2: barrier in `while` not rejected by HIR; r1's claim was false | Yes: `typecheck.rs:3127-3135`; `two_pass_reduce.axc:58-63` | r1 claim corrected in §1. §4.1 gives barriers a Block-level requirement covering `while`/`for`/returns. `two_pass_reduce` is **accepted** via the mutable-binding fixpoint (pinned by AT-3046, AT-3065), not rejected; AT-3044g covers a Varying `while` |
| CRITICAL-3: warp-uniform values used as barrier bounds | Yes (by construction: subgroup results are per-warp) | §4.1 lattice: subgroup results are `Warp`, barriers require `Block`; AT-3044h |
| CRITICAL-4: codegen-level rejections not mirrored; return inside a loop and the back edge | Yes: `br.axc` → `ReturnInsideLoopDeferred`; inventory of `BodyCodegenError` done | §3.1 shared HIR `limits` pass used by both drivers + inventory test (AT-3047); §4.1 `InLoopWithConditionalReturn` |
| CRITICAL-5: host copies race the non-blocking stream | Yes: `race` prints 0, then 42 | §7.2/§7.3: transfers only through `CommandStream` (stream-ordered), per-allocation pending-stream guard; AT-3068 |
| CRITICAL-6: shared limit ignores the emitter's padding | Yes: `shm2.cu` fails ptxas at 0xc02d | §4.2: one shared arena with computed offsets; the checked size = emitted size = meta; AT-3049 multi-array cases |
| CRITICAL-7: tests can pass without running | Yes (by reading §10 r1) | §10: feature-guard test (AT-3055), fail if only one gate is set, NVIDIA ICD with subgroup 32 required, exact QA commands, attached logs with counts |

### Pessimistic review, warnings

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

### Optimistic review, non-blocking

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

### Coordinator input
- E0-CUDA results restaged the milestone: §0; CU2 language features (§8); CU3 gate against `mv.cu` (§11).
- Q1–Q6 decisions folded in.
- Tensor-core correction recorded accurately in §0.
- Memory cap 40 GiB.
- NVRTC-wheel CI job deferred (§10).

### Declined or not resolved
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
