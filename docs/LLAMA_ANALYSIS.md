# What llama.cpp's Vulkan matmul does, and what AXIOM-Compute took from it

Source read: `ggml/src/ggml-vulkan/vulkan-shaders/mul_mm.comp`, `mul_mm_funcs.glsl`,
`mul_mm_cm2.comp` and the tile tables in `ggml-vulkan.cpp`, at llama.cpp `6b80c74f2`.

## The portable path (`VK_KHR_cooperative_matrix`)

| Decision | llama.cpp | AXIOM M3.6 leader |
|---|---|---|
| Output tile per workgroup | 128 x 128 | 32 x 32 |
| Subgroups sharing the staged tiles | 4 (2 x 2), each with 4 x 4 accumulators | 1, with 2 x 2 |
| K elements staged between barriers | 32 | 16 |
| Weights decoded per load | 4, from one 32-bit word | 1, from one byte |
| Shared-memory row padding | 4 two-element slots | none |
| Staging loops | `[[unroll]]` | plain loops |
| Block scales | decoded next to each group of 4 weights | cached per superblock |

The first row matters most. A decoded weight is used once for every output column of the
tile, so a 128-wide tile gets four times the use out of each decode and each global load.
The dequantization front end was the M3.6 leader's dominant cost.

Earlier milestones tried several of these one at a time and rejected them: larger register
tiles (M3.8), multiple subgroups (M3.9), padding (M3.10a), wide loads (M3.10b, not built).
Measured together they help. Across all 1,744 combinations the median design is about 1.2x
the old one, and the best is several times faster.

## The NVIDIA-only path (`VK_NV_cooperative_matrix2`)

This path does not stage through shared memory at all:

- matrices have workgroup scope and flexible dimensions, so one matrix covers the whole tile;
- `coopMatLoadTensorNV` loads straight from the buffer and calls a per-element decode
  function, so dequantization happens inside the load;
- only the block scales go through shared memory, fetched one superblock ahead;
- the K loop is unrolled over a whole 256-element superblock.

AXIOM-Compute cannot express any of this today. It would need the extension in the compiler
and runtime, and the result would run on NVIDIA only.

## What was applied

The portable-path decisions are genes in `axiom-genome` (`genome/gpu/matmul_genome.py`).
Every combination renders to ordinary `.axc` source: **no compiler change was needed**.
`examples/q4km_matmul_genome_best.axc` is the best design found. Its output is bit-identical
to the M3.6 leader's at 4096 x 512 x 14336.

## Measurements (provisional)

NVIDIA RTX PRO 6000, **shared with other jobs that kept it fully busy**. Both sides use GPU
timestamps (llama.cpp via `GGML_VK_PERF_LOGGER`), runs alternated, best sample of 60 to 150,
three rounds, shape 4096 x 512 x 14336:

| Kernel | TFLOPS |
|---|---|
| llama.cpp, `NV_coopmat2` | 116-126 |
| AXIOM, best genome design | 91-94 |
| llama.cpp, `KHR_coopmat` | 64-72 |
| AXIOM, llama.cpp's design as a genome seed | 70-71 |
| AXIOM, old design | 24 |

Treat these as provisional:

- Under load every kernel alternates between a fast and a slow state, and speed ratios between
  kernels changed with the load level. Best-of-N is the least distorted statistic, but it is
  not an idle-GPU measurement.
- Wall-clock comparisons on this shared GPU were unusable: each submission waited about 2 ms
  for a time slice, regardless of the kernel.
- The earlier 2.39x figure (42.86 against 102.49 TFLOPS) was measured on an idle GPU with
  different metrics on each side. It is not comparable with this table.

## Portability cost

The best design uses 256 invocations per workgroup and 27 KB of shared memory. Vulkan only
guarantees 128 and 16 KB, and the compiler warns about both. llama.cpp's own large tile also
exceeds the 16 KB minimum, and it ships smaller tiles for such devices. A portable kernel
needs the same fallback, which the genome can supply by filtering on those two limits.

## Update: genes from other engines

After this analysis the genome grew from 9 to 22 genes, taken from vLLM/Marlin, Basalt, ncnn,
MNN, CUTLASS and CLBlast, and the compiler gained the builtins some of them need
(`coopmat_add/sub/mul/neg/scale/convert`, integer matrices, scalar casts). The gene list and
what each measured is in `axiom-genome/genome/gpu/CANDIDATE_GENES.md`.

Same shared GPU, at a lighter load than the table above, so the two tables are not
comparable with each other. Same method: GPU timestamps on both sides, alternated, best
sample per run, three rounds.

| Kernel | TFLOPS |
|---|---|
| AXIOM, best design, weights repacked at load (6.0 bits per weight) | 157-172 |
| llama.cpp, `NV_coopmat2` | 157-165 |
| AXIOM, best design on the GGUF layout | 134-140 |
| AXIOM, best design of the first sweep (`examples/q4km_matmul_genome_best.axc`) | 116 |
| llama.cpp, `KHR_coopmat` | 89-92 |

What moved it: eight weights decoded per load from repacked codes, problem dimensions as
literals, and 4-way split-K with a second dispatch that sums the parts. The runner that
measures multi-dispatch kernels is `crates/axc-driver/examples/q4km_fitness.rs`.

Still provisional for the same reason: the GPU was shared throughout.

## Open

1. Re-measure on an idle GPU. Nothing here should reach the README before that.
2. Run the genome on AMD and Intel. The best design there is likely to differ.
3. Decide whether the NVIDIA-only `NV_coopmat2` path (now implemented, see the update below) fits the project's portability goal.

## Update: `VK_NV_cooperative_matrix2` (provisional)

The compiler now has the part of the extension that llama.cpp's `mul_mm_cm2.comp` uses:
workgroup-scope matrices of flexible size, tensor-addressed loads, and loads that call a
`@decode fn` per element (DESIGN.md §3.1.50). `examples/q4km_matmul_cm2.axc` is a
hand-written kernel in that style; axiom-genome generates the family as its `matrices` gene.

Same shared GPU, GPU timestamps on both sides, runs alternated, best sample per run, three
rounds, 4096 x 512 x 14336, all reading the GGUF Q4_K blocks as stored:

| Kernel | Dispatches | TFLOPS |
|---|---|---|
| AXIOM, workgroup matrices, shape as literals, split-K 4 | 2 | 171-179 |
| llama.cpp `mul_mm_cm2` | 1 | 156-157 |
| AXIOM, workgroup matrices, shape as literals | 1 | 136-138 |
| AXIOM, workgroup matrices, shape as push constants | 1 | 102-103 |
| llama.cpp `mul_mm` (`VK_KHR_cooperative_matrix`) | 1 | 89-92 |

llama.cpp takes the shape at run time in one dispatch, so like for like AXIOM is at 0.65 of
it. The first row is 1.10-1.14x llama.cpp at the cost of a kernel compiled per shape, a
second dispatch and a partial-sum buffer four times the result. All AXIOM rows have a
normwise error of 2.2e-4 against the true Q4_K weights. NVIDIA only, one GPU, under load:
not a number for the README until it is repeated on an idle GPU.
