# Changelog

All notable changes to AXIOM-Compute, by milestone. This is a **milestone-level**
backfill (not per-commit) — one entry per merged milestone family with a one-line
summary and its AT (acceptance-test) range where applicable. Backfilled from
`ROADMAP.md`'s status snapshot and `git log --oneline` at M3.15. See `ROADMAP.md`
for the living, detailed record and `DESIGN.md` for the design rationale.

---

## [Unreleased] — E1 (AT-3150..AT-3159)

`@hoist_index_base(buffer, bound)`: form verified, bound trusted, launch checked against 2^32, optional device trap. On CUDA the rewritten reads go through a loop-invariant 64-bit pointer `axc_ib<N>`; the annotated
`examples/q4k_matvec_v32.axc` now emits the text of R5's `port_rowptr_q4_*` variants. Sidecar schema 1002 (`index_base_hoists`) only for kernels with rewritten
reads; the runtime checks every bound against 2^32 before launch (first in `CommandStream::dispatch`); `--cuda-check-index-wrap` builds a device trap (`CUDA_ERROR_ASSERT`, 710).
Vulkan validates and ignores the annotation (SPIR-V byte-identical). `axc rewrite-verify` (and the MCP tool) rejects a rewrite that keeps or adds a claim on a kernel unless the claim and the kernel's default CUDA program are unchanged at every assignment of an identical strategy space, over every kernel of both files (`trusted_claim_changed`; dropping a claim passes). A `rewrite-verify` PASS on a rewrite that keeps a claim certifies that every claimed kernel's CUDA program and claims are unchanged at exactly every assignment of the declared candidate product and the request's own assignment. Compiling the certified file later at any other `--strategy-value` is outside the certificate, on CUDA as on Vulkan. An agent-facing CUDA path must compile at certified assignments. Schema-1002 loads check `source_hash`.
`scripts/cuda_identity.py` and `.pipeline/benchmarks/cuda/E1-IDENTITY.txt`. R5's `port_source` and the report output directory. **AT-3133 is historical as of E1**
(its last run: `git diff --exit-code 85f58ed 177f29c -- <R5 paths>`, rc 0); CLAUDE.md carries the E1 identity block instead. No timing.

## [Unreleased] — R5 Addendum B (AT-3140..AT-3145)

`port_rowptr_q4_lr256` and `port_rowptr_q4_lr160`: a text transform of the committed Q4 port `.cu` (`rowptr_transform`, `Source::Rowptr`,
`r5_static build --rowptr`) that hoists the weight base to a 64-bit pointer (the form a future emitter rule would write; one SHA-256 golden
per variant in `R5-STATIC.json`). Bit-identical to the port for `m * 9 * (k/256) <= 2^32`, the port's own limit (CPU model AT-3145, GPU AT-3143).
A static load-order check over the 14 Q4 cubins (`lane_first`, per-class `LDG` counts, weight-pointer reloads, registers; `-lineinfo` rebuild with
a SASS-equality precondition, `nvdisasm`, ELF parameter offsets) and its pinned table (AT-3141); `Nvrtc::compile_with_extra` now also accepts the
exact option `-lineinfo`. Hand-off rows, the load-order table and the engine hypothesis with its falsifiers in `R5-HANDOFF.md`. No timing, no
emitter rule (AT-3150..3154 stay reserved), no change on AT-3133's protected paths.

## [Unreleased] — R5 (AT-3120..AT-3133)

Engine request R5, small-matrix matvec, reduced scope. R5.1: `HostWait::Spin` (polls `cuEventQuery`; error tail shared with the
sleeping wait), host-wait counters, `bench_sync_each_pass_spin`, `matvec_pass --sync each-pass-spin` and `--q6-source`; one lock for
every fake-driver test. R5.2: the spike evidence copied into the repository with a SHA-256 manifest; the `r5_static` tool (SASS
facts, the Wide shift-lowering text transform, bisection variants) and `R5-STATIC.{json,md}`. R5.4: the H5 Q6 candidate
`examples/r5/q6k_matvec_v14_fs.axc`. R5.5: `.pipeline/benchmarks/cuda/R5-HANDOFF.md`. No compiler crate changed (AT-3133), no timing is
recorded or relied on, `Nvrtc::compile_with_extra` (include paths only; used by the static tool for the one source that includes `<cuda_fp16.h>`; `compile` is unchanged) was added to `axc-runtime-cuda`, and R5.3 (the Wide emitter option) is deferred (AT-3134..3139 reserved).

## [Unreleased] — CUDA backend, stage CU4 (AT-3110..AT-3112)

New builtins `sqrt(x: f32) -> f32` and `inverse_sqrt(x: f32) -> f32` on both backends (SPIR-V: GLSL.std.450
`Sqrt` 31 / `InverseSqrt` 32, no new capability; CUDA: `sqrtf` / `rsqrtf`). Both names are now reserved.
Accuracy: within 3 ULP of an f64 reference on CUDA, NVIDIA Vulkan and Lavapipe (measured worst: `sqrt` 0 / 1 / 0,
`inverse_sqrt` 2 / 2 / 1). NVIDIA Vulkan flushes denormal operands (`sqrt` -> 0, `inverse_sqrt` -> +inf); add
`eps >= FLT_MIN` before `inverse_sqrt` in a normalisation. Fixture `cu_sqrt.axc` includes an RMSNorm-shaped kernel.

## [Unreleased] — CUDA backend, stage CU2 (AT-3076..AT-3095)

Three language features on both backends. `vload4(dst, dst_at, src, vec_index)` loads 16 bytes into a
local array (SPIR-V: the buffer becomes a `vec4` runtime array with stride 16; CUDA: `uint4`/`int4`/`float4`,
`LDG.E.128`). `subgroup_shuffle` / `subgroup_shuffle_xor` (SPIR-V `GroupNonUniformShuffle`, CUDA
`__shfl_sync`/`__shfl_xor_sync`) are covered by the uniformity analysis. `@subgroup_size(32)` marks the module
(`OpModuleProcessed "axc.required_subgroup_size=32"`) and the sidecar (schema 5 only when it, or a vector
buffer, is present; every other sidecar stays at schema 4). Runtime (§7.4): `scan_kernel_requirements` /
`check_kernel_requirements` / `check_vector_buffer_lengths` run on every raw entry path; the sidecar is
cross-checked against the module; `subgroupSizeControl` and `computeFullSubgroups` are enabled at device creation;
a required-size pipeline (`requiredSubgroupSize` + `REQUIRE_FULL_SUBGROUPS`) is used where the device covers 32;
a linear-layout probe verifies that subgroups are consecutive invocation indices. New errors:
`SubgroupOperationUnsupported`, `SubgroupSizeMismatch`, `SubgroupLayoutNotLinear`,
`WorkgroupExceedsRequiredSubgroupLimit`, `VectorBufferSizeNotMultipleOf16`, `MalformedSpirv`,
`MetadataSpirvMismatch`; `axc optimize` stops on them with the runtime's error text. Examples:
`q4k_matvec_v32.axc`, `q6k_matvec_v14.axc` (ports of the E0-CUDA designs, `@strategy` holes for LR, BD and W).
New env vars `AXC_TRACE_PIPELINE`, `AXC_LAVAPIPE_LEG`. CI: the Lavapipe job installs `vulkan-validationlayers`.

### CU2 fix round — Changed

- `axc optimize` and MCP `grid_search`: a variant that cannot be resolved, compiled, prepared on the device,
  checked or timed is **invalid** (`VariantStatus::{Resolve, Codegen, Requirements, Bench, Correctness}`) and the
  search continues. There is **no fallback winner** any more: with no valid variant `axc optimize` writes no
  artifact (no `.spv`, no strategy sidecar), prints every variant's status on stderr and exits 1, and MCP
  `grid_search` returns a JSON-RPC error whose `data.statuses` lists them. API: `GridSearchError::NoValidVariants {
  statuses }` replaces `NoSuccessfulVariants`; `GridSearchResult.fallback_used` and the MCP result's `fallback_used`
  are removed; `BenchOutcome::Failed(String)` and `CorrectnessRejected` become `BenchOutcome::Invalid(VariantStatus)`;
  `CorrectnessFn` / `BenchFn` return a `VariantStatus` on failure. A device requirement error (for example
  `SubgroupSizeMismatch` on a device without 32-lane subgroups) is now a per-variant `Requirements` status instead of
  aborting the run (the run still exits 1 when every variant fails it). `VariantsDiverge` is decided after the
  search, over the variants whose final status is valid.

### CU2 fix round — Added

- Constant expressions (design §8.4) in `@workgroup` arguments and `for` steps: `term (('*' | '/') term)*` over integer
  literals and `?holes`, evaluated left to right by one function, `axc_hir::fold_const_expr`. Every operand and
  intermediate must be at most `u32::MAX`; a negative value, a zero result, a division by zero, a division with a
  remainder, a suffix other than `u32` and an unresolved hole are typed errors (`HirError::WorkgroupConstExpr`,
  `TypecheckError::ForStepConstExpr`, `EnumerateError::WorkgroupConstExpr`). `@workgroup(8 * 2, 1, 1)` produces the
  same SPIR-V as `@workgroup(16, 1, 1)`. Body expressions are not folded. `KernelAnnotations.workgroup_exprs` keeps the
  expression of a hole-bearing dimension for `axc optimize`; MCP `bench_variant` / `grid_search` report the
  compiled `workgroup_size`, and `axc optimize`'s strategy sidecar reports each variant's resolved `workgroup`.
- `examples/q4k_matvec_v32.axc` and `examples/q6k_matvec_v14.axc` use two holes, `lr` and `tpb`: `@workgroup(?lr * ?tpb,
  1, 1)` and the loop step `?lr / 32` (the redundant `wv` and `workgroup_x` holes are gone; an `lr` that is not a
  multiple of 32 is a compile error).

### CU2 fix round — Fixed

- `AXC_TEST_DISABLE_SUBGROUP_SIZE_CONTROL` (W7) is honoured only when `cfg!(debug_assertions)`; release builds ignore it,
  and a `tracing::warn!` names it when it is active.
- `vload4` has its own reserved-name list (`axc_lexer::is_reserved_vload_builtin`, N8), separate from the subgroup list:
  binding it as a variable, loop variable or parameter-like name is `ReservedBuiltinName`, and
  `let x: u32 = vload4(...)` is still an error because `vload4` is a statement.
- Stale schema comments in `axc-runtime/src/metadata.rs` (N5): versions 1 to 5 load, and `MetadataSchemaMismatch.supported`
  reports `CURRENT_SCHEMA_VERSION` (4), the version of a sidecar without a CU2 field. AT-3087d also goes through
  `prepare_kernel_checked_meta` (N3).
- A literal `subgroup_shuffle` lane or `subgroup_shuffle_xor` mask of 32 or more (W9): `CudaUnsupported::ShuffleLaneOutOfRange`
  on CUDA (a warp has 32 lanes); on SPIR-V a `HirError::ShuffleLaneOutOfRange` under `@subgroup_size(32)` and a
  `warning:` (`HirWarning::ShuffleLaneMayBeOutOfRange`) otherwise, because the device may have 64 lanes. 31 is accepted
  everywhere. Computed lanes are not checked.
- The two ports ran silently on a wrong problem size (W4): `q4k_matvec_v32` and `q6k_matvec_v14` now return at once for
  `m == 0` (the row clamp `m - 1` used to wrap) and write a quiet NaN to every live row when `k % 256 != 0`
  (`k % 2048` for Q6_K), so a wrong K is never a plausible wrong answer. `check_q4_k` (next to
  `check_q6_row_alignment`) and `check_matvec_problem` refuse the size on the host before anything is allocated or
  timed. Both ports also carry legends for the header layout, `first` / `strad` / `src`, the index math and the Q6_K
  window realignment.
- `axc optimize` benchmarked every kernel whose `@workgroup` hole is not named `workgroup_x` / `workgroup_y` /
  `workgroup_z` at workgroup size 1 (for example `?WG` in `examples/two_pass_reduce.axc`): `resolve_single_variant`
  looked the dimension up under that convention key. A dimension is now evaluated from the expression it was written
  as, reading each hole by its own name (`EnumerateError::WorkgroupConstExpr` replaces `NegativeWorkgroupDim`).
- CUDA `dispatch_once` accepted a `vload4` buffer length that the Vulkan runtime rejects (W2): the sizes are now
  checked (`max(input, output)` per vector binding, a multiple of 16) before they are rounded up, so a 20-byte input
  is `VectorBindingLengthNotMultipleOf16` on both backends.
- `@subgroup_size(32)` with a strategy hole in `@workgroup` (B1): the `(X, 1, 1)`, `X % 32 == 0` shape check was skipped
  while the workgroup held holes and never run again. `axc optimize` (`resolve_single_variant`) now re-runs the
  workgroup limits and the shape check on every resolved workgroup (`EnumerateError::SubgroupSizeWorkgroupShape`,
  `EnumerateError::BadResolvedWorkgroupDim`; the variant is invalid), and the runtime refuses a module whose
  `LocalSize` is not `(X, 1, 1)` with `X % required == 0` before creating a pipeline
  (`DispatchError::WorkgroupShapeIncompatibleWithRequiredSubgroupSize`, checked as three comparisons so that a
  wrapping product cannot pass).
- The SPIR-V emitter no longer declares `OpExtension "SPV_KHR_shader_subgroup_basic"`, `_vote`, `_arithmetic` and
  `_ballot` (B2). They are GLSL extension names (`GL_KHR_shader_subgroup_*`), not SPIR-V extensions; the Khronos
  validation layer reported `VUID-VkShaderModuleCreateInfo-pCode-08741`. The `GroupNonUniform*` capabilities are core in
  SPIR-V 1.3. The bug predates CU2: every module with a subgroup operation or a cooperative matrix lost 1-2 `OpExtension`
  instructions (26 examples change by exactly that; verified structurally by `scripts/spirv_identity.py`, class
  `subgroup-ext`). Goldens re-blessed: `upstream/matmul_q4_k_f32_cm1_axiom.spv` and its `.hpp.fragment` byte array
  (11036 -> 11000 bytes).

## CUDA backend, stage CU1b (AT-3056..AT-3075)

New crate `axc-runtime-cuda`: libcuda, libnvrtc and NVML are loaded with `dlopen` (no build
script, no link-time CUDA). `CudaContext` (primary context, NVRTC compile with a fixed option set,
cubin cache keyed on source, options and tool versions), `DeviceBuffer` (no host methods),
`BoundKernel` (validated sub-ranges), `CommandStream` (stream-ordered host transfers, event
timing, bench with an idle policy), process-wide device poisoning on sticky errors, and a 40 GiB
process-wide allocation cap. The driver `cuda` feature now pulls the runtime in
(`axc_driver::cuda_runtime`). New fixtures under `tests/fixtures/cuda/` and a CUDA-versus-Vulkan
differential suite (`crates/axc-driver/tests/cuda_differential.rs`). Known NVIDIA Vulkan driver bug:
SIGILL at pipeline creation for the induction-sum `while` loop shape (design §14 risk 11); the CUDA-only
case covers it. New CI job `cuda` (self-hosted, inert until a runner is online) runs the CUDA tests, the
differential tests and the AT-3069 compute-sanitizer step.

**Fixed.** Signed `%` on SPIR-V emitted `OpSRem`, which is poison for negative operands under Vulkan;
it is now lowered via `OpSDiv` (`x - (x / y) * y`, with `x % 0` and `MIN % -1` giving 0 as on CUDA).
SPIR-V changes only for kernels that use signed `%` (in `examples/`: `scalar_demo.axc`). Also fixed:
`examples/shared_reduce.axc` read `tile[lid + 128]` out of bounds and raced; each tree step now runs under
`if lid < S` (its SPIR-V changes; `tile[0]` is the sum of `input[i]` for `i` = 0 mod 64).
`scripts/spirv_identity.py --expect-changed scripts/spirv_identity_exceptions.txt` checks that exactly
these two examples differ. Runtime fixes: the stream keeps kernels alive by `Arc` identity, not a raw
address (B2); the idle check fails closed and counts graphics processes; `VulkanContext::vendor_id()`.

---

## [Unreleased] — CUDA backend, stage CU1a (AT-3040..AT-3055)

`axc compile FILE --target cuda -o out.cu` emits self-contained CUDA C (no `#include`) plus a
`schema_version` 1001 sidecar, for the kernels CU1a covers; coopmat kernels are rejected with a
`CooperativeMatrix` diagnostic. New HIR passes shared by both targets: `axc_hir::uniformity`
(collectives and barriers reached by only some lanes; on SPIR-V these print a new `warning:`
line, on CUDA they reject) and `axc_hir::limits` (return-inside-loop). The SPIR-V output of
every example is byte-identical to before. New crate `axc-codegen-cuda`, example
`examples/q4k_matvec_warp.axc`, CI step for the `cuda` feature clippy and AT-3055 guard.
No CUDA runtime yet (CU1b).

---

## [Unreleased] — VK_NV_cooperative_matrix2

New syntax. The matrix type takes an optional fifth argument, the scope:
`matrix[T, M, N, use, workgroup]` (`subgroup` is the default), with dimensions that
are multiples of the device's granularities instead of the enumerated KHR shapes.
Three load builtins, each the initialiser of a typed `let`:
`coopmat_load_tensor(buf, dim0, dim1, off0, off1)`,
`coopmat_load_tensor_t(...)` (the transposed read) and
`coopmat_load_decode(buf, f, dim0, dim1, block0, block1, off0, off1)`, where `f` is a
decode function: `@decode fn f(b0: u32, b1: u32, i0: u32, i1: u32) -> T { lets; return e; }`,
declared at the top level of the kernel body, pure by construction, returning `f16`,
`f32`, `i32` or `u32`. Example: `examples/q4km_matmul_cm2.axc`.

Output. A kernel that uses any of this is emitted as SPIR-V 1.6 (every global in the
entry-point interface) with `SPV_NV_cooperative_matrix2` / `SPV_NV_tensor_addressing`
and exactly the capabilities its instructions need; every other kernel is unchanged,
byte for byte. Such a module needs a Vulkan 1.3 device with the extension (NVIDIA;
Lavapipe does not have it) and is validated against the Vulkan 1.3 `spirv-val`
environment, in the tests and in the product (`axc rewrite-verify`, MCP
`compile_variant` / `bench_variant`).

Runtime. The context now requests Vulkan 1.3 where the instance has it (1.2 before),
enables the extension with every feature bit the device reports plus
`bufferDeviceAddress`, and preflights each module against the Vulkan valid-usage rules
(capabilities, SPIR-V version, scope, flexible dimensions, workgroup size, reserved
shared memory) with typed refusals. `timelineSemaphore` / `bufferDeviceAddress` are
requested through their own feature structures (fixes
VUID-VkDeviceCreateInfo-pNext-02830, which predates this entry).

Checked at compile time: an unused decode function; a shared array a decode function
reads being written with no `workgroup_barrier()` between the write and the load, in
either order, loop back edges included; a workgroup-scope matrix operation inside
`if` / `else`; literal block sizes of 0 and literal slices outside the stated layout;
`coopmat_*` builtin names used as identifiers (`ReservedCoopMatBuiltinName`, which is
now raised for every kind of declaration and so also rejects such names in kernels
that use no cooperative matrix).

Not implemented: `OpCooperativeMatrixStoreTensorNV`, the per-element operation,
reductions, the NV conversions and transpose, tensor-layout clamp modes (shapes must
be multiples of the tile), decode functions returning `i8` / `u8` (the scalar type
grammar has no `i8` / `u8`), and flexible-dimension shapes at subgroup scope (the
preflight refuses them). See `DESIGN.md` §3.1.50.

## [Unreleased] — Bit-reinterpreting cooperative-matrix load / store

`coopmat_load_bits(src, word_offset, word_stride)` and
`coopmat_store_bits(m, dst, word_offset, word_stride)` load / store an `f16` (two per
word, low 16 bits first), `i8` or `u8` (four per word) cooperative matrix from / to
`u32` storage (`shared[u32, N]`, `buffer[u32]`, `readonly_buffer[u32]`). Offset and
stride count u32 WORDS of the storage and reach SPIR-V unchanged
(SPV_KHR_cooperative_matrix: "Stride is in elements of the pointee type"). New scalar
builtin `f16_bits_from_f32(x: f32) -> u32`. `coopmat_load` / `coopmat_store` are
unchanged and still require the storage element type to equal the component type.
GPU-verified on NVIDIA for f16 (bit-identical to the `shared[f16]` staging); no
benchmark. See `DESIGN.md` §3.1.49.

## [Unreleased] — Cooperative-matrix review fixes

A cooperative-matrix binding (or a matrix-producing builtin call) where a scalar is
expected is now a typecheck error (`CoopMatrixInScalarContext`) instead of invalid
SPIR-V; so are a matrix `let` initialised with a non-matrix (`CoopMatInitNotMatrix`),
a matrix `let` that reads itself or a later binding (`CoopMatUsedBeforeInit`), and a
matrix assignment inside `if` / `while`, or inside a nested `for` whose enclosing
`for` does not also assign it (`CoopMatAssignNotMergeable`). Nested `for` loops that
each assign the matrix now compile (one phi per loop). New warning
`coopmat_scale_scalar_not_provably_uniform`: the scalar of `coopmat_scale` must be
the same in every invocation of the subgroup; the warning is best-effort, not a
sound check. Runtime: the cooperative-matrix preflight follows the Vulkan valid-usage
rules for matrix types and multiplies and reports `DispatchError::CoopMatModuleUnsupported`
with a typed reason; required device features are also derived from the module's
capabilities (`Int8` -> `shaderInt8`, ...). M3.13 PRONG B (fused dequantization in
registers) is re-labelled OPEN and unmeasured: a per-element matrix write is still
not expressible, a whole-matrix route now is. See `DESIGN.md` §3.1.47, §3.1.41, §3.1.34.

## [Unreleased] — Explicit scalar conversions + f32 rounding / clamping helpers

New conversion builtins `f32_from_f16`, `f32_from_i32`, `i32_from_f32`,
`u32_from_f32`, `i32_from_u32`, `u32_from_i32`, `u8_from_u32`, `i8_from_i32`,
`u32_from_u8`, `i32_from_i8`, and GLSL.std.450 f32 helpers `floor`, `round`
(ties to even), `abs`, `fmin`, `fmax`. A kernel can now quantize f16 activations
to int8 and stage narrowed values in `shared[u8, N]` / `shared[i8, N]`. The new
names are reserved identifiers (`floor`, `round`, `abs`, `fmin`, `fmax` can no
longer be variable names). A fixed-result-type builtin used where another type is
required (`let h: f32 = f32_to_f16(x);`) is now a `TypeMismatch` instead of
compiling. See `DESIGN.md` §3.1.48.

## [Unreleased] — Element-wise cooperative-matrix builtins + integer cooperative matrices

New builtins `coopmat_add`, `coopmat_sub`, `coopmat_mul` (component-wise),
`coopmat_neg`, `coopmat_scale` and `coopmat_convert`; integer cooperative matrices
end to end (`coopmat_mul_add` signed-component operands, `buffer[i8]`); a declared
matrix type must now match its initialiser exactly; the runtime's
`VkComponentTypeKHR` integer decode table is corrected; `prepare_kernel_checked`
checks the module's own cooperative-matrix types against the device; new
`coopmat_props` example prints the device's enumerated properties. See
`DESIGN.md` §3.1.47.

## [Unreleased] — M3.15 — Engineering-debt + polish bundle

`axc bench` CLI subcommand (EB.3, pure `build_bench_command` seam); robust
lexer-token-anchored `strip_strategy_annotation_block` fix (closes the M3.14
`source.find("@strategy")` comment/string-literal decoy footgun); EB.4 baseline
re-bless (NVIDIA refresh + new Lavapipe `llvmpipe_*` key, two-machine-shape
round-trip test); AT-103 golden full-bytes upgrade for the empty-kernel SPIR-V
regression guard; this `CHANGELOG.md` backfill; doc-accuracy sweep (BENCHMARKS.md
freshness note, CLAUDE.md Lavapipe-ICD-name environment-dependence note,
grep-fence regression test). No kernel, codegen, or perf-campaign work; FROZEN
1e-3 and production kernels untouched. AT-2826..2840.

## M0 → M2.6 — Bootstrap → Q4_K_M bit-exact

The founding arc: 7-crate Cargo workspace skeleton, lexer/parser/HIR/codegen
pipeline, SPIR-V 1.3 emission + `spirv-val`, real Vulkan compute dispatch (`ash`),
cooperative-matrix codegen, the `@strategy { ?holes }` grid-search autotuner, an
MCP JSON-RPC server for LLM-agent integration, and the first LLM kernels: Q4_0
quantized matmul (M2.5) then the Q4_K_M superblock matmul (M2.6) — the
llama.cpp-beachhead kernel proven bit-exact on real NVIDIA hardware.

## M3.0 — Dispatch bandwidth rework

Pinned-memory + concurrent-transfer dispatch path: 7.5× `saxpy_1m`, 39× small
dispatch. The `<1ms` gate was re-scoped to a GPU-resident metric after
discovering host-round-trip benches mostly measure PCIe, not kernel quality.

## M3.1 / M3.1.5 — Cooperative-matrix dispatch + GPU-resident benchmark

First `cooperative_matrix` dispatch on Blackwell tensor cores (bit-exact). The
GPU-resident benchmark (upload-once / dispatch-N / kernel-only timestamp timing)
landed in M3.1.5, measuring saxpy at 2.0 µs kernel-only.

## M3.2 / M3.2b / M3.2c — shared memory, FlashAttention-2, real exp()

`shared[T,N]` workgroup-local memory as a first-class language feature
(GPU-validated). FlashAttention-2 streaming online-softmax landed in M3.2b
(scalar, Taylor-series exp), then M3.2c added a real `exp()` builtin
(GLSL.std.450 — the first SPIR-V extended instruction), coopmat-accelerated QKᵀ
(M3.2c-perf), and coopmat P·V (M3.2c-PV) — both matmuls of attention on tensor
cores.

## M3.3 / M3.3b / M3.3c / M3.3d — OpPhi + register-blocked matmul

`OpPhi` loop-carried SSA (GPU-proven) unlocked a working f32 matmul and
attention. M3.3b delivered a bit-exact multi-tile coopmat matmul (5 TFLOPS).
M3.3c added 2×2 register blocking: 6.2× uplift to 31 TFLOPS (24.96% of cuBLAS
datasheet). M3.3d (`local_invocation_id()` + multi-subgroup) was an honest
negative — no uplift over single-subgroup.

## M3.4 → M3.6 — The llama.cpp Q4_K_M A/B campaign (thesis-closing arc, part 1)

M3.4 established the honest kill-criterion baseline: AXIOM's single-row matvec
was ~87,000× behind llama.cpp's Q4_K GEMV on NVIDIA. M3.5 fused the Q4_K_M
dequant into the register-blocked coopmat matmul, closing the gap to ~9× — but
the f16 accumulator was numerically wrong at production K. M3.5b switched to an
f32 accumulator: numerically valid, gap 9.3×. M3.6 added scale-caching
(`shared[f32,256]` per-superblock scale cache, filled once, reused across 16
k-blocks): gap closed to **2.39×**, bit-identical to M3.5b — the project's
long-standing performance leader.

## M3.7 / M3.8 — Double-buffering and larger register tiles (honest negatives)

M3.7 (software-pipelined double-buffered staging) regressed ~3% — the kernel
was occupancy-bound, not latency-bound. M3.8 (4×2 / 4×4 register tiles)
regressed further (0.61–0.66×) — more registers per thread cut resident warps.
Together these established M3.6's 2×2 tiling as the occupancy/compute sweet
spot.

## M3.9 / M3.10 / M3.10b — Warptile, bank padding, vec-load (the "fix the
compiler" campaign)

M3.9 added a multi-subgroup warptile (4 subgroups cooperating on a 64×64 tile,
bit-identical, pure source) — honest negative, 0.955× A/B. M3.10a (shared-memory
bank padding) also regressed at every pad width, ruling out bank conflicts as
the bottleneck. M3.10b (a DIAGNOSE-FIRST feasibility study, no kernel built)
corrected the gap decomposition: the 2.39× gap is **1.35× matmul-core ×
1.77× dequant front-end**, with the front-end dominant and ALU/issue-bound, not
load-bound — ruling out vectorized loads as a lever.

## M3.11 / M3.12 / M3.13 — Pinpointing and closing the dequant front-end (thesis-
closing arc, part 2)

M3.11 hand-strength-reduced the per-element dequant index-decode (affine
`/256 /64 /32` chain → loop-carried counters) — ALU dropped but TFLOPS stayed
flat (1.048×): the integer decode is latency-hidden under the HMMA pipeline.
M3.12's ablation diagnostic pinpointed the true cause: the 1.77× tax is the
per-element dequant **work**, register-pressure/occupancy-driven, not the
scale-cache structure. M3.13 closed the campaign: PRONG A (live-range
tightening) was a double honest-negative (register pressure isn't
source-addressable in AXIOM's current codegen); PRONG B (fusing dequant directly
into a coopmat fragment) was ruled infeasible — `VK_KHR_cooperative_matrix`
exposes only 4 opaque builtins with no per-element fragment write. **Verdict:**
AXIOM's portable coopmat Q4_K_M kernel sits at the VK_KHR achievable ceiling;
the residual 2.39× is the portable-coopmat tax versus llama's vendor-tuned
in-register fusion. M3.6 remains the production leader.

## M3.14 — Q6_K + Q5_K_M quantization variants (FG.5)

Coverage milestone (no TFLOPS gate — M3.13 closed the perf campaign): real
"Q4_K_M" GGUFs store `output`/`attn_v` tensors as Q6_K, so this closes an actual
beachhead hole. Zero compiler changes — CPU oracles + portable kernels for both
formats, bit-exact on real NVIDIA (AT-2811..2823).

## M4.1 — PyTorch `torch.library` custom-op frontend

Phases 1–4, MERGED. CUDA↔Vulkan zero-copy proven on NVIDIA (external-memory-fd +
timeline external semaphore, no host copy). M3.6's Q4_K_M matmul and the
FlashAttention kernel registered as `torch.ops.axiom.*` custom ops, composing
under `torch.compile(fullgraph=True)` with zero graph breaks. `crates/axc-py`
(PyO3) + `py/axiom_compute` (pip/maturin).

## M4.3 — `torch.compile(backend="axiom")`

Auto-lowers matching `scaled_dot_product_attention` calls to the AXIOM attention
op under `torch.compile`.

## EB.2 — Per-machine-keyed bench-regression baselines

`.pipeline/benchmarks/baselines.json` moved to a `schema_version: 2`,
per-machine-keyed shape (keyed by sanitized Vulkan `deviceName`), making the
bench-regression harness safe to re-bless independently across NVIDIA / AMD /
Intel / Lavapipe machines without clobbering other machines' entries.

---

_Not itemized here (see `ROADMAP.md` for status): EB.1 (cross-vendor real GPU
CI, hardware-gated / open), M4.2 (upstream PR to llama.cpp, prepared-and-held)._
