### Pass A

72 tensors, 2,038,431,744 bytes.

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio mv/axc | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 8.3529 | 244.04 | 8.2591 | 246.81 | 0.9888 | 4.51e-07 | 4.51e-07 |
| 2 | 8.3911 | 242.93 | 8.4939 | 239.99 | 1.0123 | 4.51e-07 | 4.51e-07 |
| 3 | 8.4487 | 241.27 | 8.2691 | 246.51 | 0.9787 | 4.51e-07 | 4.51e-07 |

R = median ratio = 0.9888; spread = max((max - min) / 2, 0.01) = 0.0168; INCONCLUSIVE band [0.9332, 0.95). **PASS** on 3 rounds.

### Pass B

18 tensors, 743,178,240 bytes.

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio mv/axc | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 3.2012 | 232.15 | 3.1545 | 235.60 | 0.9854 | 1.17e-07 | 1.17e-07 |
| 2 | 3.2453 | 229.00 | 3.1564 | 235.45 | 0.9726 | 1.17e-07 | 1.17e-07 |
| 3 | 3.2271 | 230.29 | 3.1483 | 236.06 | 0.9756 | 1.17e-07 | 1.17e-07 |

R = median ratio = 0.9756; spread = max((max - min) / 2, 0.01) = 0.0100; INCONCLUSIVE band [0.9400, 0.95). **PASS** on 3 rounds.

### Pass C (first session: the pre-registered result)

253 tensors, 4,670,533,632 bytes.

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio mv/axc | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 20.0666 | 232.75 | 19.5101 | 239.39 | 0.9723 | 4.51e-07 | 4.51e-07 |
| 2 | 20.0819 | 232.57 | 19.4271 | 240.41 | 0.9674 | 4.51e-07 | 4.51e-07 |
| 3 | 19.8117 | 235.75 | 19.4314 | 240.36 | 0.9808 | 4.51e-07 | 4.51e-07 |

R = median ratio = 0.9723; spread = max((max - min) / 2, 0.01) = 0.0100; INCONCLUSIVE band [0.9400, 0.95). **PASS** on 3 rounds.

### Pass C, post-hoc repeat (made after the first result was known; not the verdict)

253 tensors, 4,670,533,632 bytes.

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio mv/axc | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 19.7389 | 236.62 | 19.4717 | 239.86 | 0.9865 | 4.51e-07 | 4.51e-07 |
| 2 | 19.7368 | 236.64 | 19.6637 | 237.52 | 0.9963 | 4.51e-07 | 4.51e-07 |
| 3 | 19.7563 | 236.41 | 19.8158 | 235.70 | 1.0030 | 4.51e-07 | 4.51e-07 |

R = median ratio = 0.9963; spread = max((max - min) / 2, 0.01) = 0.0100; INCONCLUSIVE band [0.9400, 0.95). **not gated (PASS by the same rule)** on 3 rounds.

### Class Q4_K_1024_4096 (not gated)

54 tensors, 127,401,984 bytes.

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio mv/axc | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 0.7405 | 172.05 | 0.7047 | 180.79 | 0.9517 | 3.64e-07 | 3.64e-07 |
| 2 | 0.7396 | 172.27 | 0.7066 | 180.31 | 0.9554 | 3.64e-07 | 3.64e-07 |
| 3 | 0.7427 | 171.55 | 0.7019 | 181.51 | 0.9451 | 3.64e-07 | 3.64e-07 |

R = median ratio = 0.9517; spread = max((max - min) / 2, 0.01) = 0.0100; INCONCLUSIVE band [0.9400, 0.95). **not gated (PASS by the same rule)** on 3 rounds.

### Class Q4_K_4096_12288 (not gated)

18 tensors, 509,607,936 bytes.

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio mv/axc | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 2.1836 | 233.38 | 2.1640 | 235.49 | 0.9910 | 3.20e-07 | 3.20e-07 |
| 2 | 2.2561 | 225.88 | 2.1691 | 234.94 | 0.9614 | 3.20e-07 | 3.20e-07 |
| 3 | 2.2008 | 231.56 | 2.1435 | 237.74 | 0.9740 | 3.20e-07 | 3.20e-07 |

R = median ratio = 0.9740; spread = max((max - min) / 2, 0.01) = 0.0148; INCONCLUSIVE band [0.9352, 0.95). **not gated (PASS by the same rule)** on 3 rounds.

### Class Q4_K_4096_4096 (not gated)

72 tensors, 679,477,248 bytes.

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio mv/axc | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 3.0446 | 223.17 | 2.9893 | 227.30 | 0.9818 | 3.45e-07 | 3.45e-07 |
| 2 | 3.0508 | 222.72 | 2.9903 | 227.23 | 0.9802 | 3.45e-07 | 3.45e-07 |
| 3 | 3.0548 | 222.43 | 2.9914 | 227.14 | 0.9792 | 3.45e-07 | 3.45e-07 |

R = median ratio = 0.9802; spread = max((max - min) / 2, 0.01) = 0.0100; INCONCLUSIVE band [0.9400, 0.95). **not gated (PASS by the same rule)** on 3 rounds.

### Class Q6_K_1024_4096 (not gated)

18 tensors, 61,931,520 bytes.

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio mv/axc | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 0.3269 | 189.43 | 0.3230 | 191.75 | 0.9879 | 1.11e-07 | 1.11e-07 |
| 2 | 0.3259 | 190.04 | 0.3249 | 190.62 | 0.9970 | 1.11e-07 | 1.11e-07 |
| 3 | 0.3266 | 189.61 | 0.3227 | 191.89 | 0.9881 | 1.11e-07 | 1.11e-07 |

R = median ratio = 0.9881; spread = max((max - min) / 2, 0.01) = 0.0100; INCONCLUSIVE band [0.9400, 0.95). **not gated (PASS by the same rule)** on 3 rounds.

### Class Q6_K_151936_4096 (not gated)

1 tensors, 510,504,960 bytes.

| Round | .axc ms | .axc GB/s | mv.cu ms | mv.cu GB/s | ratio mv/axc | .axc err | mv.cu err |
|---|---|---|---|---|---|---|---|
| 1 | 2.0898 | 244.28 | 2.0319 | 251.25 | 0.9723 | 1.01e-07 | 1.01e-07 |
| 2 | 2.0718 | 246.41 | 2.0348 | 250.89 | 0.9821 | 1.01e-07 | 1.01e-07 |
| 3 | 2.0677 | 246.89 | 2.0317 | 251.26 | 0.9826 | 1.01e-07 | 1.01e-07 |

R = median ratio = 0.9821; spread = max((max - min) / 2, 0.01) = 0.0100; INCONCLUSIVE band [0.9400, 0.95). **not gated (PASS by the same rule)** on 3 rounds.

Pass C per-round ratios over both sessions: 0.9674 to 1.0030. R moved by 0.0240 between the
two sessions; the largest within-session spread, (max - min) / 2, is 0.0083. The INCONCLUSIVE band is built
from the within-session spread (floor 0.01) and so understates the session-to-session uncertainty of R.

### Projection (not a measurement)

tokens/s = 1000 / (whole-token pass ms + 0.670 ms), the formula and the non-weight assumption of
`experiments/e0_cuda/REPORT.md` (327 small launches at 2.048 us). Pass time: median over the rounds of
the per-round event medians (REPORT.md used mv's host-clock median, 0.005 ms above its event median).

| Weights from | Pass ms | Total ms | Tokens/s | Against llama.cpp CUDA 44.68 |
|---|---|---|---|---|
| .axc-generated kernels, first session (pre-registered) | 20.067 | 20.736 | 48.22 | +3.54 |
| mv.cu, first session (pre-registered) | 19.431 | 20.101 | 49.75 | +5.07 |
| .axc-generated kernels, post-hoc repeat | 19.739 | 20.409 | 49.00 | +4.32 |
| mv.cu, post-hoc repeat | 19.664 | 20.333 | 49.18 | +4.50 |

Speed gate of the milestone (all three must pass): **PASS** (A PASS, B PASS, C PASS).
