# CU3 results: `.axc`-generated CUDA kernels against the hand-written `mv.cu` on the Spark

2026-12-19 (gx10 clock), `gx10`: NVIDIA GB10, aarch64, unified memory, driver 580.196.07, CUDA 13.0
(nvcc 13.0.88, NVRTC 13.0, cubins for sm_121), model `Qwen3-8B-Q4_K_M.gguf`. Branch `feat/cuda-backend`.
Design: `.pipeline/milestones/CU-cuda-backend.md` r4.7, section 11 (CU3), AT-3100 to AT-3103.

## Verdict

| Pass | `.axc` kernel | `mv.cu` variant | R = median of mv/axc | Spread | Verdict (3 rounds) |
|---|---|---|---|---|---|
| A: Q4_K 12288x4096, 72 tensors | `q4k_matvec_v32`, LR 160, BD 160 | `q4_v32_lr160_r1_x32_bd160` | 0.9888 | 0.0168 | **PASS** |
| B: Q6_K 4096x12288, 18 tensors | `q6k_matvec_v14`, LR 384, BD 384 | `q6_v14_lr384_r1_x32_bd384` | 0.9756 | 0.0100 (floor) | **PASS** |
| C: whole token, 253 tensors | per class as `picks_x32.txt` | `--token results/picks_x32.txt` | 0.9723 | 0.0100 (floor) | **PASS** |

All three pass on the first three rounds, so no rerun under the INCONCLUSIVE rule was needed. The speed gate
of the milestone passes.

Pass C's pre-registered result is the first session, R = 0.9723: by the design's GPU-only idle gate that
session was valid. A CPU job ran next to it, so pass C was repeated afterwards, with the first result already
known; the repeat gave R = 0.9963. The repeat is a post-hoc rerun and is shown alongside, not as the verdict.
Both pass. Per-round ratios of pass C over both sessions: 0.967 to 1.003.

The generated kernels are 1 to 3 % slower than the hand-written ones in the medians (A 1.1 %, B 2.4 %,
C 2.8 % in the first session and 0.4 % in the repeat). That is inside the 5 % gate, not parity.

The comparison has known asymmetries (timing structure, build target of the reference). They were measured
afterwards in a control session, reported under "Post-hoc controls". The controls do not change the verdict,
which stays the pre-registered one above. With both asymmetries removed the gated ratios are A 0.979, B 0.979,
C 0.980; no control moves a gated ratio below 0.95. Two of the five ungated classes are below 0.95 under the
controls: Q4_K 1024x4096 under all four (0.916 with both asymmetries removed) and Q6_K 1024x4096 under matched
timing structure (0.928 with both removed).

R is less certain than the rule's band suggests. Pass C gave R = 0.9723, 0.9963 and 0.9917 in three sessions:
a range of 0.024 between sessions (the largest among the gated passes; the ungated Q4_K 4096x12288 moved by
0.026 over two sessions), against a within-session spread, (max - min) / 2, of 0.007 to 0.010. The
INCONCLUSIVE band is built from the within-session spread (floor 0.01), so it understates the uncertainty of
R; from these sessions it is about +-0.012. The lowest gated R (0.9723) is 0.022 above the gate, which is
about one such between-session range and not more.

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

### Pass C (4,670,533,632 bytes), first session: the pre-registered result

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 20.0666 | 232.75 | 19.5101 | 239.39 | 0.9723 | 4.51e-07 | 4.51e-07 |
| 2 | 20.0819 | 232.57 | 19.4271 | 240.41 | 0.9674 | 4.51e-07 | 4.51e-07 |
| 3 | 19.8117 | 235.75 | 19.4314 | 240.36 | 0.9808 | 4.51e-07 | 4.51e-07 |

R = 0.9723, measured spread 0.0067, floor 0.01 applies, band [0.94, 0.95). PASS. Files: `session1_cpu_job/`.

The first session ran A, B and C in one go (00:17 to 00:21). Its idle logs show that during pass C (the
after-snapshot of the first invocation and both snapshots of the other five) a root `journalctl` job (piped
into `grep`, next to an `nvidia-bug-report` process) used one CPU core at about 100 %. It was not started on
purpose by this work and its trigger is unknown (the fault-injection test AT-3074, an out-of-bounds kernel, had
run about ten minutes earlier); the same job is described in `experiments/e0_cuda/REPORT.md`. The GPU gate was
satisfied (no compute process, utilisation 0, NVML and nvidia-smi), so by the design's idle rule these runs
count, and they are the result.

### Pass C, post-hoc repeat (not the verdict)

Made at 00:48 to 00:50, after the CPU job had been noticed in the idle logs and after the first result
(PASS, 0.9723) was known, with an extra condition in the script's gate (no process above 20 % of a core).

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 19.7389 | 236.62 | 19.4717 | 239.86 | 0.9865 | 4.51e-07 | 4.51e-07 |
| 2 | 19.7368 | 236.64 | 19.6637 | 237.52 | 0.9963 | 4.51e-07 | 4.51e-07 |
| 3 | 19.7563 | 236.41 | 19.8158 | 235.70 | 1.0030 | 4.51e-07 | 4.51e-07 |

R = 0.9963 by the same rule (PASS). The two sessions differ by 2.4 % in R, more than the within-session spread
of either. The `.axc` time moved by 1.6 % (20.067 to 19.739 ms) and `mv`'s the other way by 1.2 % (19.431 to
19.664 ms). Passes A and B and the five other classes have no such job in their snapshots (snapshots are taken
before and after each invocation, not during).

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
It carries no gate, but it would be INCONCLUSIVE-adjacent if it did, and on passes this short (0.3 to 0.7 ms) the
timing-structure asymmetry of deviation 4 may be worth several percent in the `.axc` side's favour, so 0.9517
may be flattered.

## Post-hoc controls (not the pre-registered measurement, no verdict)

Run after the review of the harness, with the pre-registered results known. Same machine, model, kernels
(the dumped `.cu` files are byte-identical to `kernels/*.cu`), 3 warm-up + 21 timed passes, upper median,
idle rule and correctness checks as before. Six rounds per pass or class. The script was started five times
(`manifest.tsv` holds five session ids, with 33, 16, 2, 2 and 144 lines) because pass B round 3 and pass C
round 1 were restarted, as described below; the four invocations of every kept round come from one script
run, which `scripts/cu3_verdict.py` checks. Each round has four invocations:

- `axc_once`: the harness as pre-registered (all passes queued, one wait);
- `axc_each`: the harness with `--sync each-pass`, which waits for the stream after every pass as `mv` does
  (`axc_runtime_cuda::bench_sync_each_pass`);
- `mv`: the reference binary as used for the verdict (sm_75 PTX, compiled by the driver at load);
- `mv_sm121`: the same `mv.cu` built with `-arch=sm_121`.

Odd rounds ran the two `.axc` invocations first, even rounds the two `mv` invocations first: three rounds in
each order. Every ratio is reference time / `.axc` time, median of the six per-round ratios.

| Pass or class | Pre-registered R | `mv / axc_once` (same structure, this session) | `mv / axc_each` (matched timing) | `mv_sm121 / axc_once` (matched build) | `mv_sm121 / axc_each` (both) | lowest single round, any of the four |
|---|---|---|---|---|---|---|
| A (gated) | 0.9888 | 0.9892 | 0.9840 | 0.9847 | 0.9789 | 0.9603 |
| B (gated) | 0.9756 | 0.9839 | 0.9828 | 0.9786 | 0.9792 | 0.9610 |
| C (gated) | 0.9723 (repeat 0.9963) | 0.9917 | 0.9920 | 0.9788 | 0.9799 | 0.9729 |
| Q4_K 4096x4096 | 0.9802 | 0.9834 | 0.9791 | 0.9843 | 0.9830 | 0.9576 |
| Q6_K 151936x4096 | 0.9821 | 0.9788 | 0.9767 | 0.9824 | 0.9767 | 0.9682 |
| Q4_K 4096x12288 | 0.9740 | 0.9999 | 0.9923 | 0.9739 | 0.9667 | 0.9566 |
| Q4_K 1024x4096 | 0.9517 | **0.9455** | **0.9309** | **0.9264** | **0.9164** | 0.9040 |
| Q6_K 1024x4096 | 0.9881 | 0.9877 | **0.9444** | 0.9685 | **0.9281** | 0.9166 |

Bold is below 0.95. No gated ratio is below 0.95 under any control, in the medians or in any single round.
Two ungated classes are: the generated Q4_K 1024x4096 kernel is 5 to 8 % slower than the reference under
every control (it was 4.8 % slower in the pre-registered run), and Q6_K 1024x4096 is 6 to 7 % slower once the
timing structure is matched. These classes carry no gate; together they are 4.1 % of pass C's bytes.

Timing structure (review W1, B1). The effect of waiting once instead of after every pass, measured as the
harness against itself (`axc_once / axc_each`, and the paired difference per pass):

| Pass or class | pass time | `axc_once / axc_each`, median | per round | `axc_each - axc_once`, median | per round |
|---|---|---|---|---|---|
| A | 8.3 ms | 0.9962 | 0.977 to 1.005 | +46 us | -46 to +198 us |
| B | 3.2 ms | 0.9977 | 0.994 to 1.013 | +10 us | -42 to +19 us |
| C | 19.8 ms | 1.0014 | 0.995 to 1.015 | -26 us | -288 to +95 us |
| Q4_K 4096x4096 | 3.1 ms | 0.9972 | 0.994 to 1.021 | +14 us | -63 to +18 us |
| Q6_K 151936x4096 | 2.1 ms | 0.9939 | 0.988 to 1.006 | +17 us | -13 to +25 us |
| Q4_K 4096x12288 | 2.2 ms | 0.9934 | 0.991 to 1.010 | +15 us | -21 to +20 us |
| Q4_K 1024x4096 | 0.75 ms | 0.9850 | 0.978 to 0.994 | +13 us | +5 to +17 us |
| Q6_K 1024x4096 | 0.33 ms | 0.9566 | 0.944 to 0.972 | +16 us | +9 to +19 us |

Where the pass is short enough to resolve it (the last two rows), waiting after every pass costs 13 and 16 us
per pass by the median, and 5 to 19 us in every single round. That is the bias the pre-registered structure
gave the `.axc` side. Per gated pass: A 0.4 % by the median (0.2 % if the 16 us of the short classes is taken
instead), B 0.2 % (0.5 % by 16 us), C not detected (-0.1 % by the median, 0.1 % by 16 us). On A, B and C the effect is smaller than the round-to-round scatter of
the same column, so these are estimates, not bounds; the bound that matters is the directly measured
matched-structure ratio in the table above. The earlier text of this report ("at most about 0.1 to 0.4 %",
from "about 30 us" per pass) was an estimate with no committed data behind it and understated pass B; it is
withdrawn. On the two short classes the bias is 1.5 % and 4.3 %.

Build target (review W9). `mv_sm121 / mv`, median: A 0.9969, B 0.9968, C 0.9889, Q4_K 4096x4096 1.0072,
Q6_K 151936x4096 1.0048, Q4_K 4096x12288 0.9749, Q4_K 1024x4096 0.9812, Q6_K 1024x4096 0.9810. The sm_121
build of the reference is 0.3 to 2.5 % faster than the driver-compiled sm_75 PTX on six of eight and 0.5 to
0.7 % slower on two; single rounds scatter by more than that. Against it the gated ratios are 0.979 to 0.985 (`axc_once`).

Order (review W2). Medians of the three rounds in each order, `mv / axc_once`: A 0.9873 (`.axc` first) and
0.9911 (`mv` first); B 0.9843 and 0.9761; C 0.9888 and 0.9946. `mv_sm121 / axc_each`: A 0.9654 and 0.9818;
B 0.9874 and 0.9763; C 0.9804 and 0.9793. The sign differs from pass to pass and the differences (up to
0.016, three rounds a side) are within the scatter of single rounds; no order effect is visible at this
resolution. An effect smaller than about 1.5 % would not be seen. The pre-registered rounds all ran `.axc`
first.

Between sessions (review W3). `mv / axc_once` repeats the pre-registered measurement in a new session: A
0.9888 then 0.9892; B 0.9756 then 0.9839; C 0.9723, 0.9963, 0.9917 (range 0.024); Q4_K 4096x12288 0.9740 then
0.9999 (0.026, the largest of all). R moves by up to 0.024 on a gated pass and 0.026 on an ungated class
between sessions, which is more than the 0.01 floor of the rule's spread.

Idle rule in the control session. 192 invocations were kept. Each has the idle log of the pre-registered runs
(compute apps every 2 s) with no foreign process, and the harness's NVML reports.

GPU jobs of another agent of this same project (`llama-perplexity`, short runs) started on gx10 during the
session. That is a coordination failure of the measuring side, not machine noise: the project ran unrelated
GPU work on the machine while it was measuring. They were caught in one `.axc` invocation of pass B round 3;
that round was discarded and rerun, and a second watcher (compute apps every 0.5 s, judged by pid) was added
to the scripts from then on. Passes A (all rounds) and B rounds 1 and 2 ran before it and have the 2 s log
only. Pass C round 1 was discarded twice more for reasons of the scripts, not the machine (the first version
of the watcher counted `mv`'s own exiting process; then a leftover file name made the restart refuse).

The discard rule: a round is kept whole or not at all. When one invocation of a round fails (non-zero exit,
a foreign compute process in either log, no result), the invocations of that round that had already succeeded
are discarded with it and the whole round is rerun, so the four sides of a kept round are never from different
script runs. In this session that was done by hand (the files named `*.incomplete-round*` in
`controls/failed/`); `scripts/cu3_lib.sh` now states the rule and applies it itself. Nothing was discarded for
any other reason, and nothing was discarded after its ratio had been looked at. All discarded files are in
`controls/failed/` (26 files) and the session logs in `controls/logs/`.

CPU activity. The gate's CPU condition (no process above 20 % of a core) is checked before an invocation
starts. In this session it read `ps -eo pcpu`, which is a process's average over its lifetime, not its current
load: a long-lived process that bursts scarcely registers, and any process that has just started, `ps` itself
included, shows near 100 % (the snapshots list `ps` first seven times, and some of the logged waits of the
gate may have been for such readings). So the condition was weaker than it reads, and the "top cpu" lines of the snapshots have the
same defect. The scripts now sample current load (the second of two `top` samples one second apart); no
committed session used that version. The snapshots show a foreign CPU job in three kept invocations:

- `ctl_A_axc_once_r1`, at its start: `nvdisasm` at 100 %, with `cuobjdump` and `diff`. These were not commands
  of the measuring session. At that time a `cuobjdump -sass` of llama.cpp's `llama-bench` was running on the
  machine under the same account, which is other work on this project (the same kind of self-inflicted
  disturbance as the GPU jobs above); who started it was not established.
- `ctl_Q6_K_1024_4096_mv_sm121_r5` and `_r6`, at their end: `apt-check` and `mstflint` (system jobs).

They are kept. The design's idle rule is about the GPU, the CPU condition is a gate before the start and not
a discard criterion, and dropping rounds after their results are known would be selection by outcome. The
sensitivity, computed by the reviewer and reproduced here (medians without the rounds in question; with four
rounds left the reviewer's figure is the mean of the middle two, and the upper median this report uses
elsewhere is given beside it):

| | `mv / axc_once` | `mv / axc_each` | `mv_sm121 / axc_once` | `mv_sm121 / axc_each` |
|---|---|---|---|---|
| Pass A, all six rounds (reported) | 0.9892 | 0.9840 | 0.9847 | 0.9789 |
| Pass A without round 1 | 0.9873 | 0.9791 | 0.9854 | 0.9818 |
| Q6_K 1024x4096, all six rounds (reported) | 0.9877 | 0.9444 | 0.9685 | 0.9281 |
| Q6_K 1024x4096 without rounds 5 and 6 | 0.9892 | 0.9423 | 0.9693 | 0.9240 |
| the same, upper median | 0.9904 | 0.9448 | 0.9749 | 0.9269 |

No conclusion changes (at most 0.005 on A and 0.006 on Q6_K 1024x4096, in both directions). On Q6_K 1024x4096
the two kept rounds slightly flatter the `.axc` side in the `mv_sm121 / axc_each` column (0.9281 against
0.9240): the CPU jobs ran at the end of the reference's invocations.

The reference binary. `mv.cu` on gx10 has sha256 `b7d2566ce194a06c2b8f66e40ca6df887c048292b30d9a9001826f8162f83b1c`
and `variants.inc` `45814f21f9a4873b253aebd17bf5e270bafcbc5e56a109f7d803068c922900cc`; both equal the files of the
engine repository at `d68695e`. Rebuilding there with `nvcc -O3 -std=c++17 -Xcompiler -fopenmp mv.cu` (nvcc
13.0.88) gives a binary whose embedded PTX and two sm_75 cubins are byte-identical to those inside the `mv`
that was timed (compared after `cuobjdump -xptx all -xelf all`; sha256 of the PTX starts `156ae264d8fd2383`).
The host parts of the two binaries differ (sha256 `8132b3a7...` for `mv`, `a1149eed...` for the rebuild); the
difference was not examined. `mv_sm121` is the same command with `-arch=sm_121` (sha256 `2d6abf3d...`; it
holds sm_121 cubins and sm_121 PTX).

Raw files: `controls/ctl_<pass>_{axc_once,axc_each,mv,mv_sm121}_r<1..6>.{json|jsonl,idle.txt,err,watch.txt}`,
`controls/manifest.tsv` (session, name, start, end, sha256 of each result), `controls/cu3_controls.md` and
`controls/cu3_controls_summary.json` (all per-round values; `scripts/cu3_verdict.py --controls`), run by
`scripts/cu3_controls.sh`.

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
| `AXC_ENABLE_CUDA_TESTS=1 cargo test -p axc-runtime-cuda --no-fail-fast -- --ignored` | 17 passed, **1 failed**: `at_3056_context_reports_the_device_and_toolchain` asserted compute capability `(12, 0)` ("this workstation's GPU is sm_120"); gx10 reports `(12, 1)`. The test pinned the workstation; nothing else in it ran after the assertion. Fixed afterwards, see below the table. |
| `AXC_ENABLE_CUDA_TESTS=1 AXC_ENABLE_GPU_TESTS=1 VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json cargo test -p axc-driver --features cuda --test cuda_differential -- --ignored` | 38 passed, 0 failed (CUDA against NVIDIA Vulkan against CPU, including AT-3089 and AT-3090 for the two ports and AT-3083) |
| AT-3069 under `compute-sanitizer --tool memcheck --error-exitcode 1` | exit 0, `ERROR SUMMARY: 0 errors`, `1 passed`, `AT-3069 executed` |

Logs (committed with a `.txt` suffix, because `.gitignore` excludes `*.log`): `logs/runtime_cuda_ignored.log.txt`,
`logs/driver_cuda_differential.log.txt`, `logs/at_3069_sanitizer.log.txt`; the round scripts' output is in
`logs/rounds_*.log.txt`. These are the runs made before the AT-3056 fix below.

AT-3056 was then changed to assert consistency instead of one machine: the reported capability must equal the
toolkit's own device query (`__nvcc_device_query`) and the cubin must be for exactly that architecture; the
other checks are kept. After the change `cargo test -p axc-runtime-cuda --test gpu_basic -- --ignored
--test-threads=1` gives `2 passed; 0 failed` on the workstation (cc 12.0) and on gx10 (cc 12.1).

## Projection (not a measurement)

tokens/s = 1000 / (whole-token pass ms + non-weight ms), the formula of `experiments/e0_cuda/REPORT.md`, with
its non-weight assumption of 327 small kernel launches at 2.048 us = 0.670 ms. No norm, RoPE, attention,
sampling or embedding kernel exists or was timed; context depth 0. Pass time: the median over the three rounds
of the per-round event medians (REPORT.md used `mv`'s host-clock median, which is 0.005 ms above its event
median).

| Weights from | Pass ms | Total ms | Tokens/s | llama.cpp CUDA (measured, 44.68 +- 0.03) |
|---|---|---|---|---|
| `.axc`-generated kernels, first session (pre-registered) | 20.067 | 20.736 | 48.22 | +3.54 |
| `mv.cu`, first session | 19.431 | 20.101 | 49.75 | +5.07 |
| `.axc`-generated kernels, post-hoc repeat | 19.739 | 20.409 | 49.00 | +4.32 |
| `mv.cu`, post-hoc repeat | 19.664 | 20.333 | 49.18 | +4.50 |
| `mv.cu`, REPORT.md (host clock) | 19.791 | 20.460 | 48.87 | +4.19 |

The projection for the generated kernels is 48.2 tokens/s from the pre-registered session (49.0 from the repeat).

llama.cpp's number is a real end-to-end measurement; these are projections whose non-weight part is assumed.

## How it was run

- Harness: `crates/axc-runtime-cuda/examples/matvec_pass.rs`. Rounds: `scripts/cu3_rounds.sh 1 3 A B C`, then
  the five classes, then `scripts/cu3_rounds.sh 1 3 C` again. Verdict: `scripts/cu3_verdict.py`
  (`cu3_verdict.md`, `cu3_summary.json`).
- `.axc` side: the design's command, plus `--dump-dir` to keep the `.cu` and cubin:
  `AXC_ENABLE_CUDA_TESTS=1 cargo run --release -q -p axc-runtime-cuda --example matvec_pass -- --model ...
  --tensors .../e0_cuda/tensors.txt --pass A|B|C --reps 21 --warmup 3 --idle require --out ...`.
- Reference side: the design's commands through `run.sh` (`--reps 21`), the `mv` binary already on gx10.
- Resident set. Passes A and B are like for like: `mv` with `--classes` loads only the tensors of the class, so
  both sides hold 72 and 18 tensors. Pass C is **not** like for like: both sides hold all 253 tensors
  (4,671,271,680 bytes live in the harness, cap 8 GiB), but in `--token` mode `mv` keeps its variant glob `*`,
  `variants.inc` registers 38 `_pad212` variants, and so `mv` additionally allocates a 212-byte-block copy of
  every Q6_K tensor (mv.cu:806-815), 1,328,153,856 bytes (about 1.33 GB) that the harness does not hold. Those
  copies are not read during the timed pass. Every tensor is in its own buffer padded by 256 zero bytes, on
  both sides.
- Builds are not matched. The `.axc` side is compiled by NVRTC 13.0 to a cubin for sm_121 with `--fmad=true`
  (the runtime default). The reference binary `mv` (nvcc 13.0 `-O3`, default target) carries sm_75 cubins and
  sm_75 PTX (`cuobjdump -lelf -lptx mv`), so on GB10 the driver JIT-compiles its kernels from the sm_75 PTX at
  load. The likely bias is small and in the `.axc` side's favour (a native sm_121 target against a generic
  sm_75 one); it was not measured.
- A smoke run of pass B was made before the sessions to check the harness (`logs/trial_B_smoke.json`, 3.250 ms,
  228.66 GB/s, 21 passes, idle gate satisfied). It is not one of the rounds.

## Deviations and things to know

1. Pass C was run in two 3-round sessions. The first is the pre-registered result; the second is a post-hoc
   repeat made after a CPU job was noticed and after the first result was known. Both pass. The repeat is not
   the INCONCLUSIVE rerun of the rule.
2. The gate in `scripts/cu3_rounds.sh` gained a CPU condition after the first session. A, B and the five classes
   ran under the GPU-only gate.
3. `--class TYPE:M:K` and `--dump-dir` are additions to the harness's command line of the design (for the five
   ungated classes and for AT-3102). `--idle-wait` sets the wait of `Require` (default 600 s).
4. Timing structure. The harness times through `axc_runtime_cuda::bench`: all 3 + 21 passes are enqueued on one
   stream and waited for once. `mv` synchronises after every pass. This favours the `.axc` side; the size is
   measured under "Post-hoc controls" (13 to 16 us per pass; about 0.4 % on A, 0.2 % on B, not detectable on
   C, 1.5 % and 4.3 % on the two short classes). Separately, `IdlePolicy::Require` made the harness wait about
   20 s between its correctness check and its timing in 14 of the 27 `.axc` invocations of the pre-registered
   sessions (all six of pass C; seen as 24 to 27 s invocations against 4 s), while `mv` always goes from check
   to timing at once. The direction of that effect is unknown and no control isolates it.
5. `mv` also allocates f16 copies of x and a small scratch buffer (under 100 KB) that the harness does not, and
   in pass C the 1.33 GB of 212-byte Q6_K copies described under "How it was run".
6. The harness is started through `cargo run`, which on Unix replaces itself with the harness binary (`exec`);
   there is no parent cargo process during the run (the pid in the idle logs is the harness's).
7. AT-3056 failed on gx10 as described; the test's expectation, not the backend, was workstation-specific. It
   now asserts consistency and passes on both machines.

8. Changes after the code review, none of which touches the pre-registered data or rule: the harness fails
   when a gguf-py reference file is missing or has the wrong length (before, it recorded "no reference" and
   went on); `scripts/cu3_verdict.py` refuses a round whose `mv` variant, `.axc` geometry or reference checks
   are not the pre-registered ones, accepts rounds 4 to 6 only after an INCONCLUSIVE on 1 to 3, and writes no
   summary when A, B or C is missing; `scripts/cu3_rounds.sh` stops on the first failure of either side,
   never overwrites or reuses an existing result, keeps failed attempts, and writes a manifest that the
   verdict script uses to pair the sides of a round. The committed pre-registered files predate the manifest
   and are paired by name only. Regenerating `cu3_verdict.md` from them gives the same numbers as before.

## Not verified

- Why the host part of the `mv` binary differs from a rebuild (its device code is identical; see "The reference
  binary").
- The controls are one session per pass, after the fact. They were not pre-registered and their own
  session-to-session repeatability is unknown.
- AT-3056 with `AXC_CUDA_DEVICE_INDEX` other than 0: both machines have one GPU, so only the loud failure for
  a missing device was exercised, not the query of a second device.
- Thermal state and power mode beyond the idle checks. CPU activity is only seen in the before/after snapshots,
  and in all committed sessions those read lifetime-average CPU, not current load (see "CPU activity").
- The cause of the 1 to 3 % gap, and of the run-to-run movement of `mv` in pass C (19.43 to 19.82 ms).
- The size of two asymmetries: the idle wait of the harness, and the extra 1.33 GB resident in `mv` for pass C.
  (The other two, timing structure and build target, are measured under "Post-hoc controls".)
- No kernel ran inside a real forward pass; y is overwritten and nothing consumes it.
- The Vulkan path was not timed here (CU3 is the CUDA measurement); the SPIR-V modules were not stripped or
  otherwise touched.
- "Passes in CI" for the harness's unit tests: they pass locally (`cargo test --workspace`); no PR run exists.
