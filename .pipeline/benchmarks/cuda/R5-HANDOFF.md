# R5 hand-off (engine request R5, small-matrix matvec)

Written by the R5 Coder for the engine's timing session. **This repository contains no timing of any R5 artifact, and
nothing below is evidence of speed.** Facts are static facts of NVRTC 13.0.88 / sm_121 listings (`R5-STATIC.md`).
Whether a variant is faster is decided only by the engine's own pinned harness and ruling 2; this file states no adoption rule.

## Build

- Commit: a file cannot contain the hash of the commit that adds it, so none is written here; the delivering message names the exact commit. `R5-STATIC.json` records `generated_on_top_of` (the HEAD the report was generated on) and the NVRTC library's path, version and SHA-256.
- Build line: `cargo build --release -p axc-runtime-cuda --example matvec_pass`
- The sm_121 cubins under `.pipeline/benchmarks/cuda/r5/variants/` were built from the `.cu` beside them with NVRTC
  13.0.88 and the runtime's options (`R5-STATIC.json`, `tools`). **The cubins are tied to their `.cu` files only through
  AT-3130's rebuild check** (it rebuilds each `.cu` and compares: byte-identical, or else identical normalised SASS). Nothing
  else records that relation, so re-run `AXC_ENABLE_R5_STATIC_TESTS=1 AXC_R5_NVRTC_LIB=<libnvrtc 13.0> cargo test -p axc-runtime-cuda --example r5_static -- --ignored --test-threads=1` after any change.

## The spin-wait mode (R5.1)

`matvec_pass --sync each-pass-spin` waits for each pass by polling `cuEventQuery` (no sleep, no yield, no timeout), bookends
included. The JSON records `sync` and `host_waits` (an object with the keys `total`, `spin` and `event_queries`: waits completed, of which spin waits, and `cuEventQuery` calls) and, for each
emitted kernel, `cu_xxh3` (the xxh3-128 of its `.cu`).

- `--sync each-pass-spin` pairs with mv's `--sync each`; `--sync each-pass` pairs with mv's `--sync each-block`. The primitives are
  similar, **not identical** (different event/stream code); compare like with like and say so.
- **Request:** the engine should confirm that its CPU-busy gate excludes the timed process in spin mode: a spinning host thread
  is busy by construction.

The default (`--sync once`) output keeps every key and value the pinned harness (85f58ed) wrote; the only additions are `host_waits`, each kernel's `cu_xxh3`, and `q6_source` when the switch is given (AT-3123, AT-3132).

## Variants

Time them with mv's cubin path, one line each:

`mv --cubin FILE --entry NAME --cubin-geom LR:TPB`

`NAME` is `axk_q4k_matvec_v32` or `axk_q6k_matvec_v14` for the port-derived variants and `mvt_q4_v32_256` for the mvt-derived ones
(`mvt`, `mvt_guarded`); the table gives the value. `LR:TPB` is the pick's `lr` and its teams (rows) per block, as mv reads it (block dimension = LR x TPB, grid = ceil(M / TPB)). Files are
`.pipeline/benchmarks/cuda/r5/variants/NAME.{cu,cubin,sass,res}`; hand edits also have `NAME.diff`. The two SHA-256 columns are the first 16 hex digits
(full values: `R5-STATIC.json`, `files`). The last column is total / loop instructions / registers / loop SEL count: facts, not predictions.

Suggested order: `port_wide_q4_lr256` first (the cheapest single construct on the Q4 lr256 class), then `a4_wide`, `mvt_guarded`,
`a4_rowptr`. Each is one construct changed against its base.

| variant | kind | base | the single change | entry | LR:TPB | `.cu` sha256 | `.cubin` sha256 | facts |
|---|---|---|---|---|---|---|---|---|
| `port_wide_q4_lr256` | mechanical | `port_q4_lr256` | the Wide shift lowering (text transform) | `axk_q4k_matvec_v32` | 256:1 | `d265c82617370a8a` | `523f7242e5229a68` | 454 / 280 / 40 / SEL 5 |
| `a4_wide` | mechanical | `a4` | the Wide shift lowering (text transform) | `axk_q4k_matvec_v32` | 256:1 | `c5487558d6b29751` | `8765948913601eed` | 444 / 280 / 40 / SEL 5 |
| `mvt_guarded` | hand | `mvt` | every non-constant shift amount in q4_lane's scale decode is guarded (x >> e becomes (e) < W ? x >> e : 0) | `mvt_q4_v32_256` | 256:1 | `aa025795818a02a1` | `e4f86e4a17fb104d` | 475 / 311 / 44 / SEL 13 |
| `a4_rowptr` | hand | `a4` | the weight-row base is computed once into a 64-bit const unsigned* __restrict__ local before the block loop | `axk_q4k_matvec_v32` | 256:1 | `ecafd2de634f7baa` | `5742b032b1fb21fd` | 466 / 287 / 40 / SEL 15 |
| `port_wide_q4_lr160` | mechanical | `port_q4_lr160` | the Wide shift lowering (text transform) | `axk_q4k_matvec_v32` | 160:1 | `f8402abed4d08928` | `ef4b48d6a58e60ce` | 450 / 278 / 40 / SEL 5 |
| `h2_q4_lr256` | hand | `port_q4_lr256` | guard 1 (m == 0) moved below the tid, wl, team and wi reads (report only) | `axk_q4k_matvec_v32` | 256:1 | `40cf853c6a79008b` | `45168d3457d2e5ca` | 465 / 291 / 44 / SEL 15 |
| `h2_q4_lr160` | hand | `port_q4_lr160` | guard 1 (m == 0) moved below the tid, wl, team and wi reads (report only) | `axk_q4k_matvec_v32` | 160:1 | `0150d70c987df9fd` | `c53abfbcc76f679c` | 461 / 289 / 40 / SEL 15 |
| `a0` | reference | `port_q4_lr256` | reference: the spike's hand-edited copy of the committed lr256 port | `axk_q4k_matvec_v32` | 256:1 | `0d6006cc7dfc9005` | `d4b1898e59c17640` | 465 / 291 / 40 / SEL 15 |
| `a4` | reference | `a0` | reference: a0 without launch bounds, guards and with `y` restrict (the spike's a4_all) | `axk_q4k_matvec_v32` | 256:1 | `bdf2ed78c63fa2e7` | `9d0ff03f39e0fe10` | 455 / 291 / 40 / SEL 15 |
| `mvt` | reference | `mv_q4_v32_lr256` | reference: mv.cu's q4_v32<256,1,XF> body behind the axc kernel ABI (the spike's mvt) | `mvt_q4_v32_256` | 256:1 | `782537b42f986ebe` | `bd898ea2abb4d07d` | 459 / 295 / 44 / SEL 5 |
| `port_wide_q6_lr256_bd256` | mechanical | `port_q6_lr256_bd256` | the Wide shift lowering (text transform) | `axk_q6k_matvec_v14` | 256:1 | `35c4e5074354de00` | `bafc992727de4622` | 585 / 338 / 40 / SEL 6 |
| `port_wide_q6_lr256_bd512` | mechanical | `port_q6_lr256_bd512` | the Wide shift lowering (text transform) | `axk_q6k_matvec_v14` | 256:2 | `5430ffb4f259acae` | `cc0309fd5c9c14d9` | 595 / 342 / 40 / SEL 6 |
| `port_wide_q6_lr384` | mechanical | `port_q6_lr384` | the Wide shift lowering (text transform) | `axk_q6k_matvec_v14` | 384:1 | `bed67ebe83cb4637` | `594de826376cb783` | 596 / 330 / 40 / SEL 6 |
| `h5_q6_lr256_bd256` | emitted | `port_q6_lr256_bd256` | H5: the Q6 realignment select ladder and shift sign extension | `axk_q6k_matvec_v14` | 256:1 | `682bd241f34abcf9` | `86f8a7fc95de369b` | 486 / 238 / 40 / SEL 11 |
| `h5_wide_q6_lr256_bd256` | mechanical | `h5_q6_lr256_bd256` | the Wide shift lowering (text transform) | `axk_q6k_matvec_v14` | 256:1 | `f879d6639bda7911` | `eec7b239917f754c` | 493 / 233 / 48 / SEL 11 |
| `h5_q6_lr256_bd512` | emitted | `port_q6_lr256_bd512` | H5: the Q6 realignment select ladder and shift sign extension | `axk_q6k_matvec_v14` | 256:2 | `12907295f30ad329` | `471eb79fd46bbe49` | 489 / 238 / 40 / SEL 11 |
| `h5_wide_q6_lr256_bd512` | mechanical | `h5_q6_lr256_bd512` | the Wide shift lowering (text transform) | `axk_q6k_matvec_v14` | 256:2 | `3320a10601999e6b` | `77eda6f82810a43b` | 489 / 238 / 40 / SEL 11 |
| `h5_q6_lr384` | emitted | `port_q6_lr384` | H5: the Q6 realignment select ladder and shift sign extension | `axk_q6k_matvec_v14` | 384:1 | `c8832fd79ebdf279` | `a2e5cce5469b1e3f` | 492 / 238 / 40 / SEL 11 |
| `h5_wide_q6_lr384` | mechanical | `h5_q6_lr384` | the Wide shift lowering (text transform) | `axk_q6k_matvec_v14` | 384:1 | `d87978cec1c0282e` | `0e35bf3defd18f55` | 492 / 238 / 40 / SEL 11 |

**What was checked on the GPU:** the other eleven non-H5 variants ran byte-for-byte as committed (compiled for the host GPU's architecture, not sm_121). `mvt` and `mvt_guarded` were run through a shim for the two fp16 intrinsics they take from `<cuda_fp16.h>` (`__ushort_as_half`, `__half2float` via `cvt.f32.f16`), because the runtime's NVRTC has no include path, so the committed `.cu` text itself was not run. The link from each committed cubin to its `.cu` rests only on AT-3130's rebuild check. The `h5_wide_*` cubins have not been run on a GPU (H5 and the Wide shifts were each checked separately: AT-3131 and AT-3128). At two Q6 picks `h5_wide` has the same counts as `h5` but different code and cubin bytes.

`mvt` and `mvt_guarded` take `NAME = mvt_q4_v32_256` and the Q4 lr256 geometry `256:1`. Their `.cu` begins with `#include <cuda_fp16.h>`
(they were built with `--include-path` to the CUDA 13.0 headers; the runtime's own NVRTC path never compiles them).

Any cubin from the table, `h5_wide_*` in particular (never run on a GPU here), must pass the engine's own f64 oracle before it is timed.

## H5 (Q6 realignment ladder)

`examples/r5/q6k_matvec_v14_fs.axc` is offered: at the three Q6 picks its LDG width histogram equals the port's and LDL/STL is 0
(AT-3131, static leg), and it is bit-identical to the port on CUDA and within CU section 9 on Vulkan (AT-3131, GPU leg).
Time it through the pinned harness with `--q6-source examples/r5/q6k_matvec_v14_fs.axc` (the result JSON records `q6_source`
and each kernel's `cu_xxh3`), or through the `h5_*` cubins above. `h5_wide_*` is H5 plus the Wide text transform.

## Bounds and caveats

- The section 2 bound for H1 (what the Wide lowering could possibly remove) stands as written in the design; it is an upper bound on
  a static quantity, not an estimate.
- The decode cost does not exist on the Vulkan path (design section 11); a CUDA-side win here says nothing about Vulkan.
- No adoption rule is stated here: see ruling 2.
- The `e5_*` rows of `R5-STATIC.md` come from a disassembly whose provenance could not be established; they are unverified.
- R5.3 (the Wide emitter option) was not built (design Appendix A; AT-3134..3139 reserved).
