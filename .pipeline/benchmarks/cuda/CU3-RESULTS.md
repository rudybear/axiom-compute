# CU3 results: `.axc`-generated CUDA kernels against the hand-written `mv.cu` on the Spark

2026-12-19 (gx10 clock), `gx10`: NVIDIA GB10, aarch64, unified memory, driver 580.196.07, CUDA 13.0
(nvcc 13.0.88, NVRTC 13.0, cubins for sm_121), model `Qwen3-8B-Q4_K_M.gguf`. Branch `feat/cuda-backend`.
Design: `.pipeline/milestones/CU-cuda-backend.md` r4.7, section 11 (CU3), AT-3100 to AT-3103.

## Verdict

| Pass | `.axc` kernel | `mv.cu` variant | R = median of mv/axc | Spread | Verdict (3 rounds) |
|---|---|---|---|---|---|
| A: Q4_K 12288x4096, 72 tensors | `q4k_matvec_v32`, LR 160, BD 160 | `q4_v32_lr160_r1_x32_bd160` | 0.9888 | 0.0168 | **PASS** |
| B: Q6_K 4096x12288, 18 tensors | `q6k_matvec_v14`, LR 384, BD 384 | `q6_v14_lr384_r1_x32_bd384` | 0.9756 | 0.0100 (floor) | **PASS** |
| C: whole token, 253 tensors | per class as `picks_x32.txt` | `--token results/picks_x32.txt` | 0.9963 | 0.0100 (floor) | **PASS** |

All three pass on the first three rounds, so no rerun under the INCONCLUSIVE rule was needed. The speed gate
of the milestone passes. Pass C was measured twice; see "Pass C was repeated" below. Both sets pass.

The generated kernels are 1 to 3 % slower than the hand-written ones in the medians (A 1.1 %, B 2.4 %,
C 0.4 % in the reported session and 2.8 % in the set-aside one). That is inside the 5 % gate, not parity.

## Per-round values

Times are the upper median of 21 timed passes after 3 warm-up passes, CUDA events around one pass (one launch
per tensor, back to back, file order). GB/s = bytes / time. ratio = mv time / axc time (above 1 means the
`.axc` kernel was faster). Error = worst normwise `|y - yref| / |yref|` over the tensors of the pass.

### Pass A (2,038,431,744 bytes)

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 8.3529 | 244.04 | 8.2591 | 246.81 | 0.9888 | 4.51e-07 | 4.51e-07 |
| 2 | 8.3911 | 242.93 | 8.4939 | 239.99 | 1.0123 | 4.51e-07 | 4.51e-07 |
| 3 | 8.4487 | 241.27 | 8.2691 | 246.51 | 0.9787 | 4.51e-07 | 4.51e-07 |

R = 0.9888, spread = (1.0123 - 0.9787) / 2 = 0.0168, INCONCLUSIVE band [0.9332, 0.95). PASS.

### Pass B (743,178,240 bytes)

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 3.2012 | 232.15 | 3.1545 | 235.60 | 0.9854 | 1.17e-07 | 1.17e-07 |
| 2 | 3.2453 | 229.00 | 3.1564 | 235.45 | 0.9726 | 1.17e-07 | 1.17e-07 |
| 3 | 3.2271 | 230.29 | 3.1483 | 236.06 | 0.9756 | 1.17e-07 | 1.17e-07 |

R = 0.9756, measured spread 0.0064, floor 0.01 applies, band [0.94, 0.95). PASS.

### Pass C (4,670,533,632 bytes), the reported session

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 19.7389 | 236.62 | 19.4717 | 239.86 | 0.9865 | 4.51e-07 | 4.51e-07 |
| 2 | 19.7368 | 236.64 | 19.6637 | 237.52 | 0.9963 | 4.51e-07 | 4.51e-07 |
| 3 | 19.7563 | 236.41 | 19.8158 | 235.70 | 1.0030 | 4.51e-07 | 4.51e-07 |

R = 0.9963, measured spread 0.0083, floor 0.01 applies, band [0.94, 0.95). PASS.

### Pass C was repeated: the first set is set aside, and it also passes

The first session ran A, B and C in one go (00:17 to 00:21). Its idle logs show that during pass C (the
after-snapshot of the first invocation and both snapshots of the other five) a root `journalctl` job (piped into `grep`, next to an `nvidia-bug-report` process) used one CPU core at about
100 %. It was not started on purpose by this work and its trigger is unknown (the fault-injection test AT-3074, an
out-of-bounds kernel, had run about ten minutes earlier); the same job is described in
`experiments/e0_cuda/REPORT.md`. The GPU
gate was satisfied (no compute process, utilisation 0, NVML and nvidia-smi), so by the design's idle rule the
runs count. The task rule is stricter (no numbers from a busy machine), so those six files were moved to
`void_cpu_busy/` and pass C was run again (00:48 to 00:50) with an extra condition in the gate (no process
above 20 % of a core). The decision to repeat was taken from the idle logs; the set-aside values are:

| Round | .axc ms | mv.cu ms | ratio |
|---|---|---|---|
| 1 | 20.0666 | 19.5101 | 0.9723 |
| 2 | 20.0819 | 19.4271 | 0.9674 |
| 3 | 19.8117 | 19.4314 | 0.9808 |

R = 0.9723, spread floor 0.01: PASS as well. The two sets differ by 2.4 % in R, which is more than the
within-session spread of either; treat 0.97 to 1.00 as the honest range for pass C. Passes A and B and the five
other classes have no such job in their snapshots (snapshots are taken before and after each invocation, not
during).

### The five other classes (not gated)

Same procedure, 3 rounds each, geometry from `picks_x32.txt`, `mv` with `--variants <pick> --classes <class>`.

| Class (type M x K) | Tensors | Bytes | .axc GB/s per round | mv.cu GB/s per round | Ratios | Median ratio | .axc err |
|---|---|---|---|---|---|---|---|
| Q4_K 4096x4096 | 72 | 679,477,248 | 223.17 / 222.72 / 222.43 | 227.30 / 227.23 / 227.14 | 0.9818 / 0.9802 / 0.9792 | 0.9802 | 3.45e-07 |
| Q6_K 151936x4096 | 1 | 510,504,960 | 244.28 / 246.41 / 246.89 | 251.25 / 250.89 / 251.26 | 0.9723 / 0.9821 / 0.9826 | 0.9821 | 1.01e-07 |
| Q4_K 4096x12288 | 18 | 509,607,936 | 233.38 / 225.88 / 231.56 | 235.49 / 234.94 / 237.74 | 0.9910 / 0.9614 / 0.9740 | 0.9740 | 3.20e-07 |
| Q4_K 1024x4096 | 54 | 127,401,984 | 172.05 / 172.27 / 171.55 | 180.79 / 180.31 / 181.51 | 0.9517 / 0.9554 / 0.9451 | 0.9517 | 3.64e-07 |
| Q6_K 1024x4096 | 18 | 61,931,520 | 189.43 / 190.04 / 189.61 | 191.75 / 190.62 / 191.89 | 0.9879 / 0.9970 / 0.9881 | 0.9881 | 1.11e-07 |

The weakest class is Q4_K 1024x4096 (launch-bound, 2.4 MB per tensor): median 0.9517, one round at 0.9451.
It carries no gate, but it would be INCONCLUSIVE-adjacent if it did.

## Correctness (AT-3100)

- Every tensor of every invocation was checked against the f64 oracle before timing: y filled with NaN, one
  launch, read back; a NaN or a normwise error above 1e-5 stops the harness with no result file. Worst errors:
  pass A 4.505e-07, pass B 1.172e-07, pass C 4.505e-07 (per class in pass C: Q4_K 1024x4096 3.64e-07,
  12288x4096 4.51e-07, 4096x12288 3.20e-07, 4096x4096 3.45e-07; Q6_K 1024x4096 1.11e-07, 151936x4096
  1.01e-07, 4096x12288 1.17e-07). `mv.cu` reports the same worst errors to the printed digits.
- The harness's host oracle against the gguf-py references `e0/results/ref/yref_*.bin` on the first tensor of
  each of the 7 classes: 2.28e-16 to 4.75e-16 (limit 1e-12); the values equal those `mv` prints.
- Host K checks (`check_matvec_problem`) run for every tensor before anything is allocated.
- The `.cu` text the harness compiled is byte-identical to `axc compile --target cuda --strategy-value lr=L
  --strategy-value tpb=T` for all five (kernel, geometry) pairs (compared on the workstation).

## Disassembly (AT-3102)

`cuobjdump -sass` (CUDA 13.0) on the cubins NVRTC produced on gx10, kept in `kernels/` with the `.cu` text:

| Cubin | Instructions | Global loads | Local memory | Shuffles | Shared |
|---|---|---|---|---|---|
| `q4k_matvec_v32_lr160_bd160` (pass A) | 472 | 10 `LDG.E.128.CONSTANT`, nothing narrower | 0 `LDL`, 0 `STL` | 16 `SHFL.IDX`, 10 `SHFL.BFLY` | 1 `STS`, 1 `LDS`, 1 `LDS.128` |
| `q6k_matvec_v14_lr384_bd384` (pass B) | 592 | 5 `LDG.E.128.CONSTANT`, nothing narrower | 0 `LDL`, 0 `STL` | 34 `SHFL.IDX`, 10 `SHFL.BFLY` | 1 `STS`, 3 `LDS.128` |
| `q4k_matvec_v32_lr256_bd256` | 480 | 10 `LDG.E.128.CONSTANT` | 0 / 0 | 16 / 10 | 1 `STS`, 2 `LDS.128` |
| `q6k_matvec_v14_lr256_bd256` | 592 | 5 `LDG.E.128.CONSTANT` | 0 / 0 | 34 / 10 | 1 `STS`, 2 `LDS.128` |
| `q6k_matvec_v14_lr256_bd512` | 592 | 5 `LDG.E.128.CONSTANT` | 0 / 0 | 34 / 10 | 1 `STS`, 8 `LDS` |

Every global load in every kernel is a 16-byte load (the weight loads and, vectorised by the compiler, the x
loads); there is no local-memory load or store. Since no pass missed, the SASS diff against `mv.cu`'s cubin that
the design asks for on a MISS was not made.

## Idle gate (AT-3103)

- NVML works on GB10: `IdlePolicy::Require` was used for every `.axc` invocation, and every `idle_before` report
  has `nvml_available: true`, no foreign compute pid and ten utilisation samples of at most 2 % (the limit of the
  rule; most are 0). No fallback was needed.
  The nvidia-smi gate of `run.sh` was applied to both sides as well (`*.idle.txt`); every log ends with
  `foreign compute-app sightings during the run: 0`.
- `Require` refuses a busy device: with `mv --token ... --reps 3000` running in a second process, the harness
  (`--idle require --idle-wait 0`) exited 1 with `the device is busy: IdleReport { other_compute_pids:
  [3392090], ... util_samples: [Some(93), ...] }` and wrote no result (`logs/at3103_busy.err`).
- Some `idle_after` reports are not idle by utilisation: they are taken right after the timed passes and see the
  harness's own load. None lists a foreign compute pid.

## Correctness tests on gx10 before timing (sm_121, CUDA 13.0, aarch64)

| Command | Result |
|---|---|
| `AXC_ENABLE_CUDA_TESTS=1 cargo test -p axc-runtime-cuda --no-fail-fast -- --ignored` | 17 passed, **1 failed**: `at_3056_context_reports_the_device_and_toolchain` asserts compute capability `(12, 0)` ("this workstation's GPU is sm_120"); gx10 reports `(12, 1)`. The test pins the workstation; nothing else in it ran after the assertion. Not changed here. |
| `AXC_ENABLE_CUDA_TESTS=1 AXC_ENABLE_GPU_TESTS=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json cargo test -p axc-driver --features cuda --test cuda_differential -- --ignored` | 38 passed, 0 failed (CUDA against NVIDIA Vulkan against CPU, including AT-3089 and AT-3090 for the two ports and AT-3083) |
| AT-3069 under `compute-sanitizer --tool memcheck --error-exitcode 1` | exit 0, `ERROR SUMMARY: 0 errors`, `1 passed`, `AT-3069 executed` |

Logs: `logs/runtime_cuda_ignored.log`, `logs/driver_cuda_differential.log`, `logs/at_3069_sanitizer.log`.

## Projection (not a measurement)

tokens/s = 1000 / (whole-token pass ms + non-weight ms), the formula of `experiments/e0_cuda/REPORT.md`, with
its non-weight assumption of 327 small kernel launches at 2.048 us = 0.670 ms. No norm, RoPE, attention,
sampling or embedding kernel exists or was timed; context depth 0. Pass time: the median over the three rounds
of the per-round event medians (REPORT.md used `mv`'s host-clock median, which is 0.005 ms above its event
median).

| Weights from | Pass ms | Total ms | Tokens/s | llama.cpp CUDA (measured, 44.68 +- 0.03) |
|---|---|---|---|---|
| `.axc`-generated kernels, reported session | 19.739 | 20.409 | 49.00 | +4.32 |
| `mv.cu`, same session | 19.664 | 20.333 | 49.18 | +4.50 |
| `.axc`-generated kernels, set-aside session | 20.067 | 20.736 | 48.22 | +3.54 |
| `mv.cu`, set-aside session | 19.431 | 20.101 | 49.75 | +5.07 |
| `mv.cu`, REPORT.md (host clock) | 19.791 | 20.460 | 48.87 | +4.19 |

llama.cpp's number is a real end-to-end measurement; these are projections whose non-weight part is assumed.

## How it was run

- Harness: `crates/axc-runtime-cuda/examples/matvec_pass.rs`. Rounds: `scripts/cu3_rounds.sh 1 3 A B C`, then
  the five classes, then `scripts/cu3_rounds.sh 1 3 C` again. Verdict: `scripts/cu3_verdict.py`
  (`cu3_verdict.md`, `cu3_summary.json`).
- `.axc` side: the design's command, plus `--dump-dir` to keep the `.cu` and cubin:
  `AXC_ENABLE_CUDA_TESTS=1 cargo run --release -q -p axc-runtime-cuda --example matvec_pass -- --model ...
  --tensors .../e0_cuda/tensors.txt --pass A|B|C --reps 21 --warmup 3 --idle require --out ...`.
- Reference side: the design's commands through `run.sh` (`--reps 21`), the `mv` binary already on gx10.
- Resident set: like for like. `mv` with `--classes` loads only the tensors of the class, so passes A and B
  hold 72 and 18 tensors on both sides; pass C holds all 253 on both sides (4,671,271,680 bytes live in the
  harness, cap 8 GiB). Every tensor is in its own buffer padded by 256 zero bytes, on both sides.
- NVRTC options: `--fmad=true` (the runtime default), as `nvcc -O3` for `mv.cu`.

## Deviations and things to know

1. Pass C is reported from a second 3-round session; the first is set aside for the CPU job described above.
   Both pass. This is a repetition for a busy machine, not the INCONCLUSIVE rerun of the rule.
2. The gate in `scripts/cu3_rounds.sh` gained a CPU condition after the first session. A, B and the five classes
   ran under the GPU-only gate.
3. `--class TYPE:M:K` and `--dump-dir` are additions to the harness's command line of the design (for the five
   ungated classes and for AT-3102). `--idle-wait` sets the wait of `Require` (default 600 s).
4. The harness times through `axc_runtime_cuda::bench`: all 3 + 21 passes are enqueued on one stream and
   waited for once. `mv` synchronises after every pass. Both time a pass between two events on the stream.
5. `mv` also allocates f16 copies of x and a small scratch buffer (under 100 KB) that the harness does not.
6. The harness is started through `cargo run`, which stays as an idle parent process during the run.
7. AT-3056 fails on gx10 as described; the test's expectation, not the backend, is workstation-specific.

## Not verified

- That the `mv` binary on gx10 is built from `mv.cu` at `d68695e` with the stated flags: it was not rebuilt.
  `mv.cu` on gx10 has the same md5 as the engine repository's copy at `d68695e`, and the binary is 29 s newer.
- Thermal state and power mode beyond the idle checks. CPU activity is only seen in the before/after snapshots.
- The cause of the 1 to 3 % gap, and of the run-to-run movement of `mv` in pass C (19.43 to 19.82 ms).
- No kernel ran inside a real forward pass; y is overwritten and nothing consumes it.
- The Vulkan path was not timed here (CU3 is the CUDA measurement); the SPIR-V modules were not stripped or
  otherwise touched.
- "Passes in CI" for the harness's unit tests: they pass locally (`cargo test --workspace`); no PR run exists.
