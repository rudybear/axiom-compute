# Corrections (2026-12-17)

An external review challenged several headline claims. Checking them showed the review was
right. The milestone write-ups in `BENCHMARKS.md`, `ROADMAP.md`, `DESIGN.md` and
`docs/OVERVIEW_PRESENTATION.md` are kept as a historical record; **where they disagree with
this page, this page is correct.**

## 1. "2.39× behind llama.cpp" understates the gap

The 102.49 TFLOPS llama.cpp figure came from a build that reported
`matrix cores: KHR_coopmat`. The GPU also supports `VK_NV_cooperative_matrix2`, but the
shader compiler used for that build was too old to enable it.

The same llama.cpp commit, rebuilt with a current Vulkan SDK:

| Path | TFLOPS, three runs |
|---|---|
| `NV_coopmat2` | 34.55 / 30.34 / 35.10 |
| `KHR_coopmat` | 19.46 / 19.51 / 19.48 |

The GPU was fully loaded by other jobs during these runs. The absolute numbers are therefore
not valid, and the 1.56–1.80× ratio is only indicative. Applied to the old result it implies a
real gap of **roughly 3.7–4.3×**. This is an estimate until both are rerun on an idle GPU.

The stored comparison also uses AXIOM's *minimum* GPU-timestamp time against llama.cpp's
*mean* wall-clock time, which slightly favours AXIOM.

**"At the portable ceiling" / "portability tax" is withdrawn.** The 2.39× was measured against
llama.cpp's own `KHR_coopmat` path, the same portable extension AXIOM uses. The gap is
therefore not the price of portability.

**Update:** a kernel built from llama.cpp's design decisions is now several times faster than
the kernel discussed above. See [LLAMA_ANALYSIS.md](LLAMA_ANALYSIS.md); its numbers are provisional.

## 2. "Numerically valid" used a different metric from "invalid"

The f16 kernel was called invalid under raw maximum relative error. The gate was then changed
to a condition-aware metric, `|gpu-ref| / max(|ref|, sum|w*x|)`, and the f32 kernel was called
valid under that one. The 1e-3 threshold stayed the same, but the metric under it did not, so
"the tolerance was never loosened" was misleading.

Errors against an exact f64 reference at K=14336 (64×64 outputs, synthetic random data):

| Metric | f16 kernel | f32 kernel |
|---|---|---|
| raw maximum relative error | 3.27 | 8.7e-3 |
| normwise error | 3.73e-3 | 1.54e-5 |
| condition-aware (the current gate) | **5.67e-4 (passes 1e-3)** | 1.4e-6 |

- By the original raw metric the f32 kernel still fails 1e-3 (2.098 at the A/B shape).
- By the current gate the f16 kernel passes too, so the gate does not separate the two.
- Raw maximum relative error is a poor gate: outputs near zero dominate it, and a plain f32
  sum on the CPU also fails it (2.2e-3).
- The f32 improvement is real: about 240× lower normwise error.

A normwise gate at 1e-3 separates the kernels at K=14336 but not at K=512. No replacement
gate has been chosen yet.

## 3. The annotations in the thesis are mostly not implemented

| Annotation | State |
|---|---|
| `@strategy`, `@cooperative_matrix` | implemented and used by the examples |
| `@equiv_fp_tol`, `@occupancy`, `@divergence_free`, `@coalesced` | **not implemented** |

Tolerance checks do exist, in the tests and in the separate `axc rewrite-verify` tool, which
compares a rewritten kernel with the original. The compiler does not check a tolerance written
in the source. No controlled experiment comparing an agent with and without these annotations
has been reported, so the claim that they help agents is untested.

## 4. The MCP server did not work with standard MCP clients (fixed)

Until December 2026 its `initialize` reply lacked `protocolVersion`, `capabilities` and
`serverInfo`, and it had no `tools/list` or `tools/call`, so standard clients rejected it.
Both are now implemented and were tested with the official Python SDK (v1 and v2).
Its `bench_variant` and `grid_search` tools also timed host copies along with the kernel; they
now report GPU time only.

## 5. CI had never passed

Until December 2026 every run of the `CI` workflow had failed, so statements that a milestone
was "CI-green" were not based on a passing GitHub run. The main cause was a Vulkan driver path
that does not exist on the runner. Fixing it exposed a runtime hang when GPU buffers were
freed before first use, and a timing gate whose work the compiler had optimized away.

## 6. Still unmeasured

The goal of beating llama.cpp by ≥25% on AMD or Intel has no data in either direction.
