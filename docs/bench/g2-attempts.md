# G2 attempts measured and reverted

Each section is one measured attempt that missed its keep bar and was reverted. It lists the bar written
before the A/B, every figure with its 1-minute load, and the per-node numbers that the follow-up task starts from.

## Task 2: warm pool workers for the length of a lone run (G2-R3, approach 3), reverted

**What was tried.** On a lone `Session::run` at 2 or more threads (the run already handed to a pool worker),
the run posted a `rayon::spawn_broadcast` warm job. On each of the other workers that job looped
`rayon::yield_now()` with a `spin_loop` back-off, so a kernel's parallel region found the workers awake
and did not pay a wake-up. The run's own worker got the job too and returned from it at once.

- **Bounded.** A warm job returned once nothing had run for 50 µs. Before each node, the run re-armed the
  jobs when fewer than threads − 1 were live (an atomic count, and no broadcast when all were live).
- **The run's end.** It set a done flag and waited, running its own pending jobs, for the live count to
  reach 0.
- **Bits.** Unchanged: no split moved.

**Why the brief's unbounded job was replaced.** A job that spins until the run's done flag is set can
deadlock. In rayon-core 1.13, `wait_until_cold` → `take_local_job` pops the worker's broadcast queue. A
worker waiting inside a join (the run's own worker, or one in a nested split) can therefore pick up its own
warm job and hold the join's continuation under it forever. A watchdog test on the unbounded form hung
(10 s watchdog fired on the first 4-thread child).

**Keep bar (written before the A/B).** Every line had to hold:

1. MiniFASNet M2 default ≤ 1.00× ORT.
2. RTMPose M2 default ≥ 15% faster than BASE beyond the no-op swing.
3. E8 (default ≤ 1.05× the 6-thread time) on MiniFASNet, RTMPose, PP-OCRv5 det and PP-OCRv5 rec.
4. No model > 2% slower (or the no-op swing on that row, if larger) at 1T, N1-2T or default.
5. Bits unchanged (37-output byte compare: 0 differing files), and the task gate green.

Erratum (corrected after the A/B; verdict unaffected): line 2's swing term was first written as
`|1 − NOOP/BASE|`. Because the no-op is HEAD's source plus a cold function, the swing is in fact the
layout swing `|1 − NOOP/HEAD|`. The verdict is the same either way.

**Result: missed lines 1, 2 and 3. Reverted.** Line 5: bits held; the full gate was not run on HEAD (only
workspace tests and host clippy), which is moot after the misses.

### R-O6 A/B (8 kept rounds each, order rotated; ratios of the medians; loads are the kept rounds' range)

Binaries: BASE `a1ffcf77…` (ee9d546), HEAD `0b6033f9…`, no-op `41d9e7e0…` (HEAD plus one cold function only
an unset environment variable reaches). `bench --inputs test_data_set_0`, unprofiled.

| model | threads | BASE ms | HEAD ms | no-op ms | HEAD/BASE | no-op/BASE | no-op/HEAD | load |
|---|---|---|---|---|---|---|---|---|
| MiniFASNet v2 | 2 (dotprod) | 1.442 | 1.335 | 1.333 | 0.926 | 0.925 | 0.999 | 2.67–2.73 |
| RTMPose-t | 2 (dotprod) | 10.288 | 9.934 | 10.318 | 0.966 | 1.003 | 1.039 | 2.47–2.67 |
| PP-OCRv5 det | 2 (dotprod) | 61.334 | 60.966 | 60.888 | 0.994 | 0.993 | 0.999 | 2.43–2.80 |
| PP-OCRv5 rec deva | 2 (dotprod) | 13.603 | 13.421 | 13.410 | 0.987 | 0.986 | 0.999 | 2.62–2.80 |
| RF-DETR nano int8 | 2 (dotprod) | 141.200 | 139.835 | 139.669 | 0.990 | 0.989 | 0.999 | 2.59–2.71 |
| STT int8 | 2 (dotprod) | 425.038 | 421.123 | 422.659 | 0.991 | 0.994 | 1.004 | 1.93–2.71 |
| MiniFASNet v2 | default | 2.183 | 1.685 | 1.663 | **0.772** | 0.762 | 0.987 | 1.94–2.82 |
| RTMPose-t | default | 8.662 | 7.862 | 9.378 | 0.908 | 1.083 | **1.193** | 2.72–2.98 |
| PP-OCRv5 det | default | 38.071 | 34.919 | 37.044 | 0.917 | 0.973 | 1.061 | 2.64–3.00 |
| PP-OCRv5 rec deva | default | 11.931 | 10.272 | 9.988 | 0.861 | 0.837 | 0.972 | 2.67–3.00 |
| RF-DETR nano int8 | default | 70.215 | 64.014 | 63.787 | 0.912 | 0.908 | 0.996 | 2.63–2.92 |
| STT int8 | default | 166.010 | 167.601 | 168.283 | 1.010 | 1.014 | 1.004 | 2.50–2.86 |

The warm builds are bimodal at default threads where BASE is not. RTMPose HEAD rounds sit at either about
7.0 or about 9.2 ms, against BASE's 8.57–8.72. PP-OCRv5 rec runs at about 10 or 15 ms in the budget
exploration. RTMPose's 9.2% gain is inside its own 19% HEAD/no-op swing.

### E8 and M2 with HEAD (`o2_compare.py`, 7 rounds; tool prints one decimal)

| model | default ms | 6T ms | default / 6T | ×ORT default | load |
|---|---|---|---|---|---|
| MiniFASNet v2 | 1.8 | 1.5 | 1.20 (miss) | 1.79 | 2.6 / 2.6 |
| RTMPose-t | 8.2 | 5.9 | 1.39 (miss) | 1.61 | 2.6 / 2.6 |
| PP-OCRv5 det | 34.0 | 34.8 | 0.98 | 0.83 | 2.5 / 2.8 |
| PP-OCRv5 rec deva | 10.3 | 9.1 | 1.13 (miss) | 0.97 | 2.8 / 3.0 |

Full M2 column with HEAD (×ORT; BASE's column from Task 1 in brackets):

| model | 1T | default | load |
|---|---|---|---|
| YuNet | 1.03 (1.03) | 0.65 (0.68) | 3.0 / 2.8 |
| AuraFace | 0.83 (0.83) | 0.69 (0.73) | 2.8 / 3.4 (over) |
| MiniFASNet v2 | 0.95 (0.95) | **1.72** (2.20) | 3.0 / 3.0 |
| RTMPose-t | 1.13 (1.12) | 1.48 (1.74) | 3.0 / 3.2 (over) |
| RF-DETR nano fp32 | 0.97 (0.97) | 0.90 (0.93) | 2.6 / 2.5 |
| RF-DETR nano int8 | 1.07 (1.07) | 1.06 (1.11) | 2.5 / 2.9 |
| PP-OCRv6 det | 0.86 (0.86) | 0.69 (0.65) | 2.9 / 3.4 (over) |
| PP-OCRv5 det | 0.93 (0.93) | 0.86 (0.89) | 2.8 / 3.1 (over) |
| PP-OCRv5 rec deva | 0.78 (0.78) | 0.95 (1.11) | 2.6 / 2.5 |
| STT int8 | 1.03 (1.03) | 0.82 (0.93) | 2.3 / 2.4 |

The 1T column is unchanged, as expected: there is no warm path at 1 thread. PP-OCRv6 det default (+6%
×ORT) was measured over load 3 and was not re-measured, since lines 1–3 had already failed.

### Idle budget (exploration before the A/B, scratch build, budget from an env var; 4 kept rounds, load 2.5–3.0)

| budget | MiniFASNet default | RTMPose default | PP-OCRv5 det default | PP-OCRv5 rec default | MiniFASNet 2T | RTMPose 2T |
|---|---|---|---|---|---|---|
| 20 µs | 0.835 | 0.994 | | | 0.937 | 1.005 |
| 35 µs | 0.808 | 1.023 | | | 0.935 | 1.014 |
| 50 µs | 0.821 / 0.784 | 1.069 / 1.029 | 0.944 | 0.959 | 0.926 | 0.994 |
| 100 µs | 0.707 / 0.727 | 1.025 / 1.083 | 0.985 | 0.850 | 0.919 | 1.012 |
| 200 µs | 0.727 | 1.112 | 0.905 | 0.923 | | |
| 400 µs | 0.697 | 1.205 | | | 0.919 | 1.000 |

The figures are ×BASE, and the two values in a cell come from two separate runs. Longer budgets help
MiniFASNet and hurt RTMPose. 50 µs, the top of the 20–50 µs range set for the attempt, was taken. No
budget reaches MiniFASNet ≤ 1.0× ORT (its best, 0.70× BASE, is about 1.5× ORT) or a 15% RTMPose gain.

### Correctness of the attempt (before the revert)

- **Bits.** 37-output byte compare, BASE vs HEAD, optimiser off and on, 1 and default threads: 0 differing
  files.
- **Tests and clippy.** `cargo test --workspace --release` and host clippy were green.
- **Warm-worker guards** (all green on the bounded form):
  - no warm job is live after `run` returns, on success, on `Err` and on panic;
  - none for overlapping runs, runs from inside a pool worker, or 1 thread;
  - the bits are the 1-thread bits, at 4 threads and at the default pool size;
  - CPU in the 200 ms after the last run is ≈ 0;
  - 300 runs in each of a 4-thread and a default-pool child pass under a 10 s watchdog.

### Per node at default threads, BASE (for the fallback, approach 2: an own spinning pool)

`o2_compare.py --threads default --nodes 15` on ee9d546. Summary: MiniFASNet 2.3 ms against ORT 1.0
(2.33×, load 3.0 / 3.0), RTMPose 9.0 against 5.3 (1.71×, 2.2 / 2.2), PP-OCRv5 det 37.1 against 42.7
(0.87×, 2.9 / 3.0), PP-OCRv5 rec 12.2 against 10.7 (1.14×, 3.0 / 3.0).

#### Per node: MiniFASNet v2, default

| gap ms | node | op | tnx ms | ORT ms | weight shape, kernel, stride, group |
|---|---|---|---|---|---|
| +0.112 | node_Conv_735 | FusedConv | 0.141 | 0.029 | W[32, 3, 3, 3] k3x3 s2x2 g1 |
| +0.068 | node_Conv_815 | Conv | 0.094 | 0.026 | W[128, 308, 1, 1] k1x1 s1x1 g1 |
| +0.061 | node_Conv_779 | FusedConv | 0.114 | 0.053 | W[128, 231, 1, 1] k1x1 s1x1 g1 |
| +0.056 | node_Conv_773 | Conv | 0.112 | 0.056 | W[128, 231, 1, 1] k1x1 s1x1 g1 |
| +0.047 | node_Conv_831 | Conv | 0.066 | 0.019 | W[512, 1, 5, 5] k5x5 s1x1 g512 |
| +0.046 | node_Conv_813 | FusedConv | 0.076 | 0.030 | W[308, 1, 3, 3] k3x3 s2x2 g308 |
| +0.040 | node_Conv_777 | FusedConv | 0.059 | 0.019 | W[231, 1, 3, 3] k3x3 s1x1 g231 |
| +0.036 | node_Conv_743 | Conv | 0.074 | 0.038 | W[64, 103, 1, 1] k1x1 s1x1 g1 |
| +0.026 | node_Conv_809 | FusedConv | 0.044 | 0.018 | W[128, 26, 1, 1] k1x1 s1x1 g1 |
| +0.021 | node_Conv_797 | FusedConv | 0.046 | 0.025 | W[128, 77, 1, 1] k1x1 s1x1 g1 |
| +0.021 | node_Conv_755 | FusedConv | 0.045 | 0.024 | W[64, 13, 1, 1] k1x1 s1x1 g1 |
| +0.021 | node_Conv_761 | FusedConv | 0.045 | 0.024 | W[64, 13, 1, 1] k1x1 s1x1 g1 |
| +0.019 | node_Conv_769 | FusedConv | 0.079 | 0.060 | W[231, 64, 1, 1] k1x1 s1x1 g1 |
| +0.018 | node_Conv_757 | FusedConv | 0.033 | 0.015 | W[13, 64, 1, 1] k1x1 s1x1 g1 |
| +0.018 | node_Conv_771 | FusedConv | 0.064 | 0.046 | W[231, 1, 3, 3] k3x3 s2x2 g231 |

- Unmatched ORT nodes (fused or renamed): 33, 0.345 ms; largest: node_prelu_2 0.018, node_prelu_1 0.018, node_prelu 0.018, node_prelu_12 0.017, node_prelu_26 0.017, node_prelu_3 0.016, node_prelu_32 0.014, node_prelu_15 0.014, node_prelu_13 0.013, node_prelu_14 0.013, node_prelu_27 0.011, node_prelu_17 0.009, node_prelu_5 0.009, node_prelu_21 0.009, node_prelu_7 0.009

#### Per node: RTMPose-t, default

| gap ms | node | op | tnx ms | ORT ms | weight shape, kernel, stride, group |
|---|---|---|---|---|---|
| +0.874 | Conv_126 | Conv | 1.454 | 0.580 | W[17, 384, 7, 7] k7x7 s1x1 g1 |
| +0.310 | Conv_9 | FusedConv | 0.646 | 0.336 | W[48, 24, 3, 3] k3x3 s2x2 g1 |
| +0.300 | Conv_18 | FusedConv | 0.476 | 0.176 | W[24, 24, 3, 3] k3x3 s1x1 g1 |
| +0.269 | Conv_6 | FusedConv | 0.597 | 0.328 | W[24, 12, 3, 3] k3x3 s1x1 g1 |
| +0.251 | Conv_3 | FusedConv | 0.471 | 0.220 | W[12, 12, 3, 3] k3x3 s1x1 g1 |
| +0.214 | Conv_63 | FusedConv | 0.482 | 0.269 | W[192, 96, 3, 3] k3x3 s2x2 g1 |
| +0.204 | Conv_36 | FusedConv | 0.488 | 0.284 | W[96, 48, 3, 3] k3x3 s2x2 g1 |
| +0.170 | Conv_0 | FusedConv | 0.266 | 0.096 | W[12, 3, 3, 3] k3x3 s2x2 g1 |
| +0.130 | Conv_90 | FusedConv | 0.472 | 0.343 | W[384, 192, 3, 3] k3x3 s2x2 g1 |
| +0.099 | Conv_109 | FusedConv | 0.315 | 0.215 | W[192, 192, 3, 3] k3x3 s1x1 g1 |
| +0.067 | Conv_12 | FusedConv | 0.114 | 0.047 | W[24, 48, 1, 1] k1x1 s1x1 g1 |
| +0.055 | Conv_72 | FusedConv | 0.208 | 0.153 | W[96, 96, 3, 3] k3x3 s1x1 g1 |
| +0.053 | Conv_115 | FusedConv | 0.083 | 0.030 | W[192, 192, 1, 1] k1x1 s1x1 g1 |
| +0.051 | MatMul_169 | MatMul | 0.078 | 0.027 |  |
| +0.051 | Conv_78 | FusedConv | 0.080 | 0.029 | W[96, 96, 1, 1] k1x1 s1x1 g1 |

- Unmatched ORT nodes (fused or renamed): 35, 0.692 ms; largest: Mul_8/QuickGeluFusion/ 0.056, Mul_11/QuickGeluFusion/ 0.035, Mul_5/QuickGeluFusion/ 0.035, Mul_35/QuickGeluFusion/ 0.034, Mul_2/QuickGeluFusion/ 0.034, Mul_26/QuickGeluFusion/ 0.025, Mul_38/QuickGeluFusion/ 0.023, Mul_20/QuickGeluFusion/ 0.023, Mul_62/QuickGeluFusion/ 0.022, Mul_23/QuickGeluFusion/ 0.022, Mul_14/QuickGeluFusion/ 0.022, Mul_89/QuickGeluFusion/ 0.022, Mul_17/QuickGeluFusion/ 0.022, Mul_117/QuickGeluFusion/ 0.019, Mul_53/QuickGeluFusion/ 0.019
- Unmatched turbonnx nodes: 4, 0.048 ms; largest: Sigmoid_152 0.039, MatMul_162 0.006, Transpose_161 0.003, Div_164 0.001

#### Per node: PP-OCRv5 det, default

| gap ms | node | op | tnx ms | ORT ms | weight shape, kernel, stride, group |
|---|---|---|---|---|---|
| +1.042 | ConvTranspose.0 | ConvTranspose | 2.157 | 1.115 |  |
| +0.428 | Conv.0 | Conv | 1.302 | 0.873 | W[16, 3, 3, 3] k3x3 s2x2 g1 |
| +0.350 | Conv.52 | Conv | 0.676 | 0.327 | W[24, 96, 3, 3] k3x3 s1x1 g1 |
| +0.259 | Mul.114 | Mul | 0.386 | 0.127 |  |
| +0.213 | ConvTranspose.2 | ConvTranspose | 0.509 | 0.296 |  |
| +0.198 | Resize.2 | Resize | 0.394 | 0.196 |  |
| +0.175 | Concat.0 | Concat | 0.318 | 0.143 |  |
| +0.168 | Conv.61 | FusedConv | 5.461 | 5.293 | W[24, 96, 3, 3] k3x3 s1x1 g1 |
| +0.155 | Conv.55 | Conv | 1.528 | 1.373 | W[24, 96, 3, 3] k3x3 s1x1 g1 |
| +0.119 | Mul.122 | Mul | 0.160 | 0.040 |  |
| +0.114 | Conv.49 | Conv | 0.229 | 0.115 | W[24, 96, 3, 3] k3x3 s1x1 g1 |
| +0.107 | Conv.46 | Conv | 0.323 | 0.216 | W[96, 12, 1, 1] k1x1 s1x1 g1 |
| +0.080 | Conv.32 | Conv | 0.445 | 0.365 | W[384, 384, 1, 1] k1x1 s1x1 g1 |
| +0.079 | Conv.36 | Conv | 0.424 | 0.345 | W[360, 384, 1, 1] k1x1 s1x1 g1 |
| +0.070 | Mul.86 | Mul | 0.089 | 0.019 |  |

- Unmatched ORT nodes (fused or renamed): 48, 1.873 ms; largest: Mul_505 0.208, HardSigmoid_504 0.116, Mul_503 0.096, Mul_507 0.085, Mul_509 0.081, Mul_511 0.079, HardSigmoid_502 0.066, HardSigmoid_510 0.057, HardSigmoid_506 0.057, HardSigmoid_508 0.054, Mul_513 0.043, Mul_515 0.042, Mul_517 0.038, HardSigmoid_512 0.035, Mul_519 0.033
- Unmatched turbonnx nodes: 24, 1.371 ms; largest: HardSwish.1 0.192, HardSwish.0 0.100, HardSwish.2 0.086, HardSwish.4 0.084, HardSwish.3 0.081, HardSwish.5 0.074, HardSwish.6 0.063, HardSwish.7 0.062, HardSwish.15 0.055, HardSwish.8 0.050, HardSwish.23 0.050, HardSwish.14 0.050, HardSwish.16 0.048, HardSwish.13 0.042, HardSwish.11 0.042

#### Per node: PP-OCRv5 rec deva, default

| gap ms | node | op | tnx ms | ORT ms | weight shape, kernel, stride, group |
|---|---|---|---|---|---|
| +0.105 | Mul.84 | Mul | 0.121 | 0.016 |  |
| +0.085 | Mul.94 | Mul | 0.105 | 0.020 |  |
| +0.069 | Conv.0 | Conv | 0.112 | 0.043 | W[16, 3, 3, 3] k3x3 s2x2 g1 |
| +0.065 | AveragePool.0 | AveragePool | 0.082 | 0.017 |  |
| +0.062 | Conv.36 | FusedConv | 0.275 | 0.213 | W[60, 960, 1, 3] k1x3 s1x1 g1 |
| +0.059 | Conv.33 | FusedConv | 0.171 | 0.112 | W[60, 480, 1, 3] k1x3 s1x1 g1 |
| +0.055 | Mul.72 | Mul | 0.076 | 0.021 |  |
| +0.049 | Conv.20 | Conv | 0.453 | 0.404 | W[240, 240, 1, 1] k1x1 s1x1 g1 |
| +0.045 | Mul.60 | Mul | 0.068 | 0.023 |  |
| +0.043 | MatMul.10 | MatMulBias | 0.061 | 0.018 |  |
| +0.041 | Conv.35 | FusedConv | 0.074 | 0.034 | W[480, 120, 1, 1] k1x1 s1x1 g1 |
| +0.039 | Mul.104 | Mul | 0.058 | 0.019 |  |
| +0.039 | Mul.36 | Mul | 0.063 | 0.024 |  |
| +0.037 | Mul.62 | Mul | 0.054 | 0.017 |  |
| +0.035 | Add.98 | Add | 0.060 | 0.025 |  |

- Unmatched ORT nodes (fused or renamed): 88, 1.474 ms; largest: MatMul.12/MatmulTransposeFusion/ 0.032, Mul_567 0.026, Mul_571 0.026, Mul_603 0.026, Mul_599 0.025, Mul_579 0.025, Mul_587 0.025, Mul_569 0.025, Mul_595 0.024, Mul_583 0.024, Mul_585 0.024, Mul_605 0.024, Mul_607 0.024, Mul_575 0.024, Mul_577 0.024
- Unmatched turbonnx nodes: 58, 1.221 ms; largest: HardSwish.16 0.060, MatMul.7 0.059, MatMul.1 0.047, MatMul.12 0.046, HardSwish.3 0.040, HardSwish.22 0.039, HardSwish.12 0.038, HardSwish.18 0.036, HardSwish.10 0.036, HardSwish.21 0.035, HardSwish.23 0.034, HardSwish.13 0.034, HardSwish.11 0.033, HardSwish.15 0.033, HardSwish.9 0.032

**What the numbers say for the fallback.** Warm rayon workers recover part of the default-thread loss on
small nodes: MiniFASNet goes from 2.18 to 1.69 ms, and four of six models at default threads improve
beyond their no-op swing (MiniFASNet, PP-OCRv5 det and rec, RF-DETR int8). RTMPose's 9.2% sits inside
its 19% swing. That is not enough, and on rayon it is erratic.

- **MiniFASNet.** At BASE (the per-node table above, measured without warm workers), its small 1×1 and
  stride-2 convs are 2–5× ORT's per-node time. Hypothesis, not measured: a warm thief still pays
  rayon's steal and join per region.
- **RTMPose.** Its 3×3 convs and the 7×7 head (Conv_126, 1.45 ms against 0.58) are the gap. The per-node
  data shows that gap is largely conv kernel cost, not wake-ups: the rank-1/2 im2col rebuild (commit
  bbf4a0b) cut RTMPose's Conv total from 17.8 to 14.8 ms at 1T and from 7.3 to 5.7 ms at default
  threads. RTMPose is still 1.15–1.28× ORT at default threads after it.
- **The bimodal runs.** The warm builds' bimodal times suggest busy-waiting on rayon competes badly with
  other load on a shared machine.

An own pool (approach 2) would need to:

- hand out fixed per-thread partitions without stealing;
- spin a bounded time and then park;
- be measured on the same nodes above.

## Task 2, P5: re-land attempt under a no-harm bar, missed on contention, stays reverted

**Why a second bar.** The first bar (above) was a goal bar. The second is a no-harm bar for a partial win,
written before any new figure.

**The bar.** Fresh BASE = the commit that added this file; HEAD = BASE + the same warm-worker change
(identical binaries to the first attempt: BASE `a1ffcf77…`, HEAD `0b6033f9…`, no-op `41d9e7e0…`). R-O6,
10 kept rounds per row, load ≤ 2.5 at each round's start and end.

- (a) At default threads, every one of the 10 models has HEAD/BASE ≤ 1.02 (or within its own no-op/HEAD
  swing if larger).
- (b) A median gain of ≥ 5% on at least 3 of the 6 models from the first A/B, at default threads.
- (c) The N1-2T and 1T rows have HEAD/BASE ≤ 1.02.
- (d) Contended: MiniFASNet and RTMPose at default threads beside a 4-thread busy background load
  (4 × `yes >/dev/null`), HEAD/BASE ≤ 1.05.
- (e) 0 differing bits, and the gate green.

**Result: (a), (b) and (c) held; (d) missed. (e): bits held; the full gate was not run on HEAD (moot
after (d)). The change stays reverted.**

| line | result |
|---|---|
| (a) | default HEAD/BASE ≤ 0.982 on all 10 models |
| (b) | ≥ 5% median gain on 5 of 6 (MiniFASNet, PP-OCRv5 det, PP-OCRv5 rec, RF-DETR int8, STT int8) |
| (c) | max 1.015 at N1-2T (PP-OCRv6 det), max 1.002 at 1T |
| (d) | **MiniFASNet 1.80, RTMPose 1.22**: slower in every one of the 20 contended rounds |
| (e) | bits held: identical binaries to the first attempt, whose 37-output compare showed 0 differing files; the full gate was not run on HEAD (moot after (d)) |

### Calm rows (ms; ratios of the medians; load is the kept rounds' range)

| model | threads | kept | BASE | HEAD | no-op | HEAD/BASE | no-op/BASE | no-op/HEAD | load |
|---|---|---|---|---|---|---|---|---|---|
| minifasnet | default | 10 | 2.157 | 1.664 | 1.667 | 0.772 | 0.773 | 1.002 | 2.21-2.46 |
| rtmpose | default | 10 | 9.061 | 8.755 | 8.919 | 0.966 | 0.984 | 1.019 | 2.36-2.47 |
| ppocr_v5_det | default | 10 | 37.590 | 35.187 | 37.064 | 0.936 | 0.986 | 1.053 | 2.29-2.46 |
| ppocr_v5_rec_deva | default | 10 | 11.716 | 10.092 | 10.003 | 0.861 | 0.854 | 0.991 | 2.14-2.49 |
| rfdetr_nano_int8 | default | 10 | 71.148 | 63.450 | 65.142 | 0.892 | 0.916 | 1.027 | 2.14-2.36 |
| stt_int8 | default | 10 | 167.327 | 154.140 | 150.625 | 0.921 | 0.900 | 0.977 | 1.95-2.43 |
| yunet | default | 10 | 7.214 | 6.683 | 6.426 | 0.926 | 0.891 | 0.962 | 2.28-2.46 |
| auraface | default | 10 | 84.969 | 83.420 | 84.837 | 0.982 | 0.998 | 1.017 | 1.99-2.46 |
| rfdetr_nano | default | 10 | 114.203 | 109.891 | 108.781 | 0.962 | 0.953 | 0.990 | 2.15-2.47 |
| ppocr_v6_det | default | 10 | 231.976 | 221.963 | 222.326 | 0.957 | 0.958 | 1.002 | 2.16-2.50 |
| minifasnet | 2@dotprod | 10 | 1.440 | 1.333 | 1.337 | 0.926 | 0.928 | 1.002 | 2.16-2.36 |
| rtmpose | 2@dotprod | 10 | 10.348 | 10.033 | 10.181 | 0.970 | 0.984 | 1.015 | 2.36-2.43 |
| ppocr_v5_det | 2@dotprod | 10 | 61.814 | 61.194 | 61.549 | 0.990 | 0.996 | 1.006 | 2.27-2.43 |
| ppocr_v5_rec_deva | 2@dotprod | 10 | 13.597 | 13.482 | 13.439 | 0.992 | 0.988 | 0.997 | 2.14-2.29 |
| rfdetr_nano_int8 | 2@dotprod | 10 | 141.388 | 140.206 | 139.968 | 0.992 | 0.990 | 0.998 | 2.08-2.40 |
| stt_int8 | 2@dotprod | 10 | 422.726 | 423.176 | 423.610 | 1.001 | 1.002 | 1.001 | 1.99-2.49 |
| yunet | 2@dotprod | 10 | 10.177 | 10.121 | 10.100 | 0.995 | 0.992 | 0.998 | 2.29-2.37 |
| auraface | 2@dotprod | 10 | 168.343 | 167.842 | 168.648 | 0.997 | 1.002 | 1.005 | 1.93-2.30 |
| rfdetr_nano | 2@dotprod | 10 | 265.699 | 265.068 | 264.851 | 0.998 | 0.997 | 0.999 | 1.93-2.10 |
| ppocr_v6_det | 2@dotprod | 10 | 583.068 | 591.875 | 585.245 | 1.015 | 1.004 | 0.989 | 2.23-2.44 |
| minifasnet | 1 | 10 | 2.096 | 2.097 | 2.096 | 1.000 | 1.000 | 0.999 | 2.14-2.25 |
| rtmpose | 1 | 10 | 18.508 | 18.535 | 18.565 | 1.001 | 1.003 | 1.002 | 1.72-2.14 |
| ppocr_v5_det | 1 | 10 | 115.046 | 115.228 | 115.156 | 1.002 | 1.001 | 0.999 | 1.35-1.72 |
| ppocr_v5_rec_deva | 1 | 10 | 24.973 | 24.960 | 24.962 | 0.999 | 1.000 | 1.000 | 1.56-1.78 |
| rfdetr_nano_int8 | 1 | 10 | 258.493 | 258.206 | 258.241 | 0.999 | 0.999 | 1.000 | 1.61-1.80 |
| stt_int8 | 1 | 10 | 800.854 | 800.015 | 799.873 | 0.999 | 0.999 | 1.000 | 1.29-2.28 |
| yunet | 1 | 10 | 19.002 | 19.018 | 18.966 | 1.001 | 0.998 | 0.997 | 1.22-1.37 |
| auraface | 1 | 10 | 324.984 | 324.528 | 324.671 | 0.999 | 0.999 | 1.000 | 1.28-1.61 |
| rfdetr_nano | 1 | 10 | 510.113 | 509.656 | 509.484 | 0.999 | 0.999 | 1.000 | 1.55-1.82 |
| ppocr_v6_det | 1 | 10 | 1132.099 | 1132.251 | 1130.865 | 1.000 | 0.999 | 0.999 | 1.42-1.73 |

### Contended rows (4 × `yes` started for this row; the load cap lifted for it only)

| model | threads | kept | BASE | HEAD | no-op | HEAD/BASE | no-op/BASE | no-op/HEAD | load |
|---|---|---|---|---|---|---|---|---|---|
| minifasnet | default | 10 | 2.203 | 3.968 | 3.990 | 1.801 | 1.812 | 1.006 | 2.05-5.64 |
| rtmpose | default | 10 | 11.378 | 13.875 | 14.095 | 1.219 | 1.239 | 1.016 | 5.64-8.53 |

**What the contended row shows.** The machine has 6 performance and 4 efficiency cores. With 4 cores
taken by busy processes, MiniFASNet's BASE barely moves (2.16 → 2.20 ms) while the warm build more than
doubles (1.66 → 3.97 ms). RTMPose's BASE does slow (9.06 → 11.38 ms, at load up to 8.5), but the paired
ratio still holds: HEAD is slower than BASE in every contended round. The likely mechanism, not
measured: a spinning worker that the OS has descheduled holds rayon work it cannot run, and each
`yield_now` loop competes with the busy processes for the cores the run needs. The no-op build
collapses the same way, so this is the change, not code layout.

**For the fallback (an own spinning pool).** It must:

- detect contention and stop spinning: spin only while a core is idle, or park after a much shorter
  budget once a spin round finds no work;
- be checked against the same contended row before anything else;
- land the calm-load default-thread gains above (−2% to −23% on all 10 models) without the contended
  collapse.

## Task 4, half A: the DQL-guarded Erf as four interleaved groups (G2-R4), reverted

**What was tried.** `erf_in_place`'s NEON body handled 16 values per iteration as four independent
`float32x4_t` groups, each computing exactly today's per-lane operations, so the bits stayed the same.
The large half ran for all 16 values when any lane passed the split; the per-lane select kept each
value's own half. Groups of 4 and the portable tail were unchanged. Bits: unchanged (`to_bits` against
`erf_f32` on 100,003 seeded values, every offset 0..4 and length 0..=40; 0 differing files for RF-DETR
int8 and STT in the 37-output byte compare). The other half of the task (MLAS's fused Erf on the Erf and
Gelu nodes no DynamicQuantizeLinear reads) was kept and is measured in the task's commit.

**Where it runs.** With the optimiser on, every DQL-reaching Erf of both int8 models sits inside a fused
`Gelu` node (`.../activation/Div`), whose erf is `erf_in_place`: 12 on RF-DETR int8 and 32 on STT.

**Bar (written before any figure).**
- A1: RF-DETR int8 Erf per-op at M2 1T, `g − s ≥ 0.10` (o2 HEAD against o2 BASE).
- A2: the same on STT.
- A3: each named Gelu node ≤ 0.90× BASE: RF-DETR int8 `layer.0` and `layer.11`; STT
  `feature_extractor/layers.0`, `encoder/layers.0` and `encoder/layers.23`.

**Figures, 1 thread.**
- **o2.** BASE is 0927577; HEAD has both halves. Both runs were flagged over load 3 at their end, so the
  paired run below decides.

  | model | o2 BASE | o2 HEAD | HEAD/BASE |
  |---|---|---|---|
  | RF-DETR int8, Erf per-op | 30.5 ms | 31.3 ms | 1.026 |
  | STT, Erf per-op | 50.6 ms | 54.6 ms | 1.079 |

- **Paired per-node A/B.** o2's per-node source (`bench --profile --json`, 2 warm-ups + 7 runs, 1 + 7 for
  STT), BASE and HEAD interleaved with the order rotated, 8 kept rounds at load ≤ 3 (RF-DETR int8 2.67–2.96, 0 dropped; STT 2.01–2.92, 1 dropped):

  | model | node | BASE ms | HEAD ms | HEAD/BASE |
  |---|---|---|---|---|
  | RF-DETR int8 | `layer.0/mlp/activation/Div` (Gelu) | 2.522 | 2.648 | 1.050 |
  | RF-DETR int8 | `layer.11/mlp/activation/Div` | 2.555 | 2.643 | 1.034 |
  | RF-DETR int8 | all 12 Gelu | 29.981 | 31.384 | 1.047 |
  | STT | `feature_extractor/layers.0/activation/Div` | 4.942 | 5.058 | 1.023 |
  | STT | `encoder/layers.0/ffn/inner_activation/Div` | 1.284 | 1.657 | 1.290 |
  | STT | `encoder/layers.23/ffn/inner_activation/Div` | 1.755 | 1.812 | 1.032 |
  | STT | all 32 Gelu | 50.009 | 54.059 | 1.081 |

- **R-O6 rows of the two-half HEAD** (8 kept rounds, load ≤ 3; medians, HEAD/BASE, with no-op/HEAD in
  brackets): STT 1T 1.028 (0.991); RF-DETR int8 1T 1.008 (1.005); RF-DETR int8 default 1.033 (0.977);
  STT default 0.973 (1.048).

**Verdict.** A1, A2 and A3 all missed, in the wrong direction: the guarded Erf got 3–8% slower, not 10%
faster.

**Revert.** `mlas_math.rs` was restored from an md5-checked copy (BASE's `erf_in_place` and NEON loop
with the fused half kept), not `git checkout`.

**Why it lost (reading, not measured separately).**
- One branch per 16 values runs the large half (three times the small one's cost) for all four groups
  whenever any of the 16 lanes passes 0.921875. The four-value loop skipped it per group.
- On these activations, many four-value groups sit wholly inside the split while their 16-value block
  does not. STT's `encoder/layers.0` (1.29×) is the clearest case.
- The old loop's iterations were already independent, so the M2's out-of-order core overlapped them
  without the unrolling.

**For a follow-up.** G2-R4 as written in the spec: the large half only for the four-value groups that
need it. That means per-group branches inside the unrolled body, or a compacting pass that gathers the
large lanes. Measure it against the guarded Erf's real cost, the unfused arithmetic itself: the fused,
branch-free body runs the same RF-DETR nodes in 1.53 ms against the guarded body's 2.55 ms.

## Task 6: the i8mm tile's write-back de-interleaved in registers (G2-R7), reverted

**What was tried.** `i8mm::tile` wrote its 16 SMMLA blocks to the `[i32; 64]` accumulator through a
4-value scratch array and 64 scalar stores. The attempt de-interleaved each row pair's four blocks
(`[r0c0, r0c1 | r1c0, r1c1]`) on their `s64` views with `vzip1q_s64` / `vzip2q_s64` and stored whole rows,
16 four-value stores per tile. Signature and `acc` layout unchanged. Bits: unchanged (148-file byte compare,
37 outputs × optimiser off/on × 1T/default: 0 differing files; the guard below exact at 1 and 8 threads).

**Bar (written before any figure).**
1. Every `MatMulInteger`, `MatMulIntegerToFloat` and `DynamicQuantizeMatMul` node, summed, at M2 1T in a
   paired per-node A/B: HEAD ≤ 0.95× BASE on RF-DETR int8 and on STT. With the optimiser on, both models'
   int8 matmuls are all `DynamicQuantizeMatMul` (103 on RF-DETR int8, 146 on STT).
2. No model slower: R-O6 rows of both at 1T and default ≤ 1.02× (or the no-op swing), then a full M2 column.
3. Bits the same, gate green.

**Paired per-node A/B, 1 thread.** `bench --profile --json`, 2 warm-ups + 7 runs (1 + 7 for STT), BASE
(5fbcb47), HEAD and no-op interleaved, order rotated, 8 kept rounds at load ≤ 3 (RF-DETR int8 2.17–2.78,
1 dropped; STT 1.64–2.45, 0 dropped). Median over rounds of each run's sum:

| model | nodes | BASE ms | HEAD ms | no-op ms | HEAD/BASE | no-op/BASE |
|---|---|---|---|---|---|---|
| RF-DETR int8 | 103 `DynamicQuantizeMatMul` | 112.064 | 112.017 | 112.001 | 1.000 | 0.999 |
| RF-DETR int8 | 9 `ConvInteger` (same tile; not in the bar) | 14.149 | 14.166 | 14.139 | 1.001 | 0.999 |
| RF-DETR int8 | all nodes | 244.360 | 244.369 | 244.230 | 1.000 | 0.999 |
| STT | 146 `DynamicQuantizeMatMul` | 359.255 | 359.189 | 359.169 | 1.000 | 1.000 |

**R-O6 A/B** (unprofiled `bench`, 8 kept rounds, order rotated; loads are the kept rounds' range):

| model | threads | BASE ms | HEAD ms | no-op ms | HEAD/BASE | no-op/BASE | load |
|---|---|---|---|---|---|---|---|
| RF-DETR int8 | 1 | 245.804 | 245.870 | 245.741 | 1.000 | 1.000 | 1.61–1.72 |
| STT | 1 | 783.173 | 782.897 | 782.669 | 1.000 | 0.999 | 1.35–1.74 |
| RF-DETR int8 | default | 66.223 | 66.476 | 66.142 | 1.004 | 0.999 | 1.42–2.54 |
| STT | default | 159.665 | 160.908 | 161.968 | 1.008 | 1.014 | 2.31–2.95 (8 dropped) |

**Verdict.** Line 1 missed: 1.000× on both models, not ≤ 0.95×. Lines 2 and 3 held on the rows run; the
full M2 column was not run, because line 1 had already decided. `crates/turbonnx-cpu/src/qgemm/i8mm.rs`
was restored from an md5-checked copy, not `git checkout`. The guard `i8mm_tile_edges_match_scalar`
(m 1–17; n 7, 8, 9, 15, 16, 17; k 8, 9, 255, 256, 257; all sign pairs; 1 and 8 threads) is kept; it
fails with the `vzip` halves swapped.

**Why it lost (read from the two binaries' disassembly).** LLVM had already compiled BASE's scatter into
this de-interleave: after the last SMMLA, BASE runs 8 `mov.d` lane inserts (what `zip1.2d` does), 8
`zip2.2d` and 8 `stp q, q`. HEAD runs 8 `zip1.2d`, 8 `zip2.2d` and the same paired stores. The write-back
was never scalar, so there was nothing to remove.

**For a follow-up: the hand-scheduled `asm!` inner loop.** BASE's loop body per 8-deep block is already 4
`ldp q` (2 for A, 2 for B; per operand one at offset −32 and one post-indexed by 64) and 16 `smmla`, then
`subs` / `b.ne`. All 16 accumulators and the 8 operands stay in registers. An `asm!` version would unroll
k by 2 and load block k + 1 while block k's SMMLAs issue. Its bar should be set on the same per-node sums
(≥ 5% at M2 1T on both models), and its headroom is only what the M2's out-of-order core does not already
hide. These numbers are its BASE.
