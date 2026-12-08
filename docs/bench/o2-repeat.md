# turbonnx vs ORT (tools/o2_compare.py)

Repeat pass for `o2.md` (verbatim output). It replaces the old `o2-pass3.md`, whose ratios timed ORT
with its profiler on and are superseded. This pass ran at fc5c537, whose arena best fit used a 1/8
bound; HEAD uses 2× (see `o2.md`, Scope choices), so its RSS column differs from HEAD's.

- Date: 2026-12-08T21:56
- turbonnx: HEAD fc5c537 (plus any uncommitted changes), release build
- ORT: 1.32.0, CPUExecutionProvider
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Inputs: each fixture's test_data_set_0; method as in tools/o2_compare.py's docstring

## Summary (median ms; x = turbonnx / ORT)

Both totals unprofiled, interleaved in 7 rounds per model and thread mode.

| model | tnx 1T | ORT 1T | x | tnx default | ORT default | x | load avg (start / end) |
|---|---|---|---|---|---|---|---|
| YuNet | 21.6 | 19.3 | 1.12 | 9.8 | 10.3 | 0.95 | 2.6 / 2.8 |
| AuraFace | 443.6 | 393.4 | 1.13 | 132.4 | 116.9 | 1.13 | 2.8 / 4.3 (over) |
| MiniFASNet v2 | 2.2 | 2.2 | 0.96 | 2.3 | 1.1 | 2.15 | 3.0 / 3.0 |
| RTMPose-t | 20.9 | 17.5 | 1.19 | 11.9 | 5.3 | 2.26 | 3.0 / 3.1 (over) |
| RF-DETR nano fp32 | 602.7 | 528.6 | 1.14 | 177.9 | 125.6 | 1.42 | 2.6 / 2.7 |
| RF-DETR nano int8 | 360.0 | 249.2 | 1.44 | 156.5 | 68.0 | 2.30 | 2.9 / 3.9 (over) |
| PP-OCRv6 det | 1329.5 | 1349.7 | 0.98 | 294.4 | 365.4 | 0.81 | 2.8 / 2.9 |
| PP-OCRv5 det | 132.5 | 124.5 | 1.06 | 50.4 | 41.4 | 1.22 | 2.9 / 3.1 (over) |
| PP-OCRv5 rec deva | 27.7 | 32.6 | 0.85 | 17.0 | 13.2 | 1.29 | 3.1 / 3.0 (over) |
| STT int8 | 949.5 | 804.6 | 1.18 | 272.8 | 194.3 | 1.40 | 2.8 / 4.3 (over) |

## Against the 1.0x target (gap = turbonnx ms - ORT ms; negative is faster)

| model | x 1T | gap 1T ms | <= 1.10 1T | <= 1.0 1T | x default | gap default ms | <= 1.10 default | <= 1.0 default |
|---|---|---|---|---|---|---|---|---|
| YuNet | 1.12 | 2.4 | **no** | no | 0.95 | -0.5 | yes | yes |
| AuraFace | 1.13 | 50.3 | **no** | no | 1.13 | 15.6 | **no** | no |
| MiniFASNet v2 | 0.96 | -0.1 | yes | yes | 2.15 | 1.2 | **no** | no |
| RTMPose-t | 1.19 | 3.3 | **no** | no | 2.26 | 6.7 | **no** | no |
| RF-DETR nano fp32 | 1.14 | 74.0 | **no** | no | 1.42 | 52.3 | **no** | no |
| RF-DETR nano int8 | 1.44 | 110.8 | **no** | no | 2.30 | 88.5 | **no** | no |
| PP-OCRv6 det | 0.98 | -20.3 | yes | yes | 0.81 | -71.0 | yes | yes |
| PP-OCRv5 det | 1.06 | 8.0 | yes | no | 1.22 | 9.1 | **no** | no |
| PP-OCRv5 rec deva | 0.85 | -4.9 | yes | yes | 1.29 | 3.8 | **no** | no |
| STT int8 | 1.18 | 144.9 | **no** | no | 1.40 | 78.6 | **no** | no |

## Peak RSS (MiB)

| model | model file | tnx after load | tnx load + 1 run | tnx after all runs | ORT raw | Python baseline | ORT net | 1 run / ORT net | <= 1.2x | <= 1.0x | load bar (1.3x file + 30) | load ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 0.2 | 5 | 45 | 53 | 96 | 72 | 24 | 1.88 | **no** | no | 30 | yes |
| AuraFace | 248.6 | 265 | 285 | 289 | 442 | 63 | 379 | 0.75 | yes | yes | 353 | yes |
| MiniFASNet v2 | 1.7 | 7 | 10 | 12 | 76 | 63 | 14 | 0.75 | yes | yes | 32 | yes |
| RTMPose-t | 12.7 | 20 | 34 | 36 | 93 | 64 | 30 | 1.14 | yes | no | 47 | yes |
| RF-DETR nano fp32 | 103.1 | 124 | 151 | 154 | 244 | 66 | 178 | 0.85 | yes | yes | 164 | yes |
| RF-DETR nano int8 | 27.5 | 46 | 77 | 86 | 161 | 66 | 95 | 0.82 | yes | yes | 66 | yes |
| PP-OCRv6 det | 59.2 | 68 | 290 | 294 | 329 | 72 | 257 | 1.13 | yes | no | 107 | yes |
| PP-OCRv5 det | 4.6 | 11 | 94 | 99 | 153 | 72 | 80 | 1.17 | yes | no | 36 | yes |
| PP-OCRv5 rec deva | 7.6 | 15 | 22 | 24 | 92 | 63 | 29 | 0.75 | yes | yes | 40 | yes |
| STT int8 | 348.4 | 391 | 525 | 524 | 669 | 63 | 606 | 0.87 | yes | yes | 483 | yes |

turbonnx after load and load + 1 run: median of 3 fresh `bench --warmup 0 --iters 1` processes at default threads. After all runs: the default-thread profiled bench process (warm-ups plus timed runs). The model file stands in for the weight bytes.

## Load per model (`uptime` before and after)

- YuNet: load averages: 2.60 5.25 8.91 → load averages: 2.80 5.24 8.89 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- AuraFace: load averages: 2.80 5.24 8.89 → load averages: 4.30 5.13 8.59 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- MiniFASNet v2: load averages: 2.99 3.96 6.39 → load averages: 2.99 3.96 6.39 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- RTMPose-t: load averages: 2.99 3.96 6.39 → load averages: 3.07 3.96 6.38 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- RF-DETR nano fp32: load averages: 2.62 3.79 6.23 → load averages: 2.75 3.67 6.08 (timed runs tnx/ORT: 1T 7/7, default 7/7)
- RF-DETR nano int8: load averages: 2.93 3.69 6.08 → load averages: 3.88 3.86 6.08 (timed runs tnx/ORT: 1T 7/7, default 7/7)
- PP-OCRv6 det: load averages: 2.84 3.78 5.65 → load averages: 2.88 3.60 5.43 (timed runs tnx/ORT: 1T 7/7, default 7/7)
- PP-OCRv5 det: load averages: 2.94 4.03 5.27 → load averages: 3.13 4.01 5.24 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- PP-OCRv5 rec deva: load averages: 3.13 4.01 5.24 → load averages: 2.96 3.96 5.21 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- STT int8: load averages: 2.81 3.91 5.19 → load averages: 4.30 4.04 5.14 (timed runs tnx/ORT: 1T 7/7, default 7/7)

Per-op tables: from the profiled runs (both sides), not the totals above.


### Per op type: YuNet

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 53 | 21.5 | 87.3 | 18.3 | 3.3 | 8.5 | 84.1 | 11.7 | -3.2 |
| MaxPool | 4 | 1.9 | 7.7 | 1.0 | 0.9 | 0.7 | 6.6 | 0.3 | 0.4 |
| (other 6 op types) | 34 | 0.5 |  | 0.3 |  | 0.9 |  | 0.5 |  |

### Per op type: AuraFace

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 103 | 435.2 | 99.2 | 385.7 | 49.5 | 114.7 | 95.9 | 114.4 | 0.3 |
| Gemm | 1 | 1.7 | 0.4 | 1.6 | 0.1 | 0.6 | 0.5 | 0.7 | -0.1 |
| BatchNormalization | 51 | 0.9 | 0.2 | 0.8 | 0.1 | 1.3 | 1.0 | 1.0 | 0.3 |
| PRelu | 50 | 0.6 | 0.1 | 1.0 | -0.4 | 2.7 | 2.3 | 1.0 | 1.8 |
| (other 2 op types) | 1 | 0.3 |  | 0.0 |  | 0.5 |  | 0.0 |  |

### Per op type: MiniFASNet v2

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 49 | 2.0 | 94.3 | 2.2 | -0.2 | 2.3 | 86.5 | 1.2 | 1.1 |
| (other 5 op types) | 37 | 0.1 |  | 0.2 |  | 0.3 |  | 0.3 |  |

### Per op type: RTMPose-t

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 18.7 | 87.1 | 15.2 | 3.6 | 8.9 | 74.8 | 4.6 | 4.3 |
| Sigmoid | 34 | 1.5 | 6.9 | 1.5 | 0.0 | 1.4 | 11.5 | 0.7 | 0.7 |
| (other 19 op types) | 58 | 1.3 |  | 0.8 |  | 1.2 |  | 0.6 |  |

### Per op type: RF-DETR nano fp32

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMul | 129 | 424.7 | 71.5 | 406.7 | 18.0 | 92.9 | 54.2 | 90.8 | 2.2 |
| Softmax | 16 | 48.3 | 8.1 | 8.3 | 40.0 | 7.9 | 4.6 | 2.0 | 5.9 |
| Erf | 12 | 43.4 | 7.3 | 19.6 | 23.9 | 7.6 | 4.5 | 4.2 | 3.5 |
| Conv | 9 | 32.1 | 5.4 | 29.7 | 2.4 | 8.5 | 5.0 | 7.4 | 1.2 |
| LayerNormalization | 36 | 15.1 | 2.5 | 42.4 | -27.3 | 8.9 | 5.2 | 9.0 | -0.1 |
| Add | 160 | 4.8 | 0.8 | 5.6 | -0.7 | 20.8 | 12.1 | 3.3 | 17.4 |
| Transpose | 84 | 4.6 | 0.8 | 4.0 | 0.6 | 5.4 | 3.1 | 2.8 | 2.5 |
| Tile | 4 | 3.2 | 0.5 | 0.0 | 3.1 | 3.2 | 1.9 | 0.0 | 3.1 |
| Concat | 90 | 2.7 | 0.5 | 0.6 | 2.2 | 2.9 | 1.7 | 0.6 | 2.3 |
| Where | 4 | 2.7 | 0.5 | 0.1 | 2.6 | 2.7 | 1.6 | 0.1 | 2.6 |
| GridSample | 2 | 1.6 | 0.3 | 0.7 | 0.9 | 0.7 | 0.4 | 0.5 | 0.2 |
| Mul | 93 | 1.5 | 0.2 | 2.2 | -0.7 | 2.0 | 1.2 | 1.5 | 0.5 |
| Reshape | 106 | 1.4 | 0.2 | 0.3 | 1.2 | 1.5 | 0.9 | 0.6 | 0.9 |
| Gemm | 2 | 1.2 | 0.2 | 1.1 | 0.1 | 0.5 | 0.3 | 0.3 | 0.2 |
| _session_bookkeeping | 0 | 1.1 | 0.2 | 0.0 | 1.1 | 1.6 | 0.9 | 0.0 | 1.6 |
| ReduceMean | 18 | 0.6 | 0.1 | 1.6 | -1.0 | 0.7 | 0.4 | 0.5 | 0.2 |
| Sigmoid | 8 | 0.5 | 0.1 | 0.5 | 0.0 | 0.8 | 0.5 | 0.2 | 0.6 |
| Slice | 37 | 0.3 | 0.0 | 0.8 | -0.5 | 0.3 | 0.2 | 0.9 | -0.5 |
| Div | 32 | 0.2 | 0.0 | 0.4 | -0.3 | 0.2 | 0.1 | 0.5 | -0.3 |
| (other 27 op types) | 431 | 2.5 |  | 1.8 |  | 2.6 |  | 2.2 |  |

### Per op type: RF-DETR nano int8

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 103 | 154.4 | 43.4 | 103.9 | 50.5 | 55.4 | 41.1 | 26.0 | 29.4 |
| Softmax | 16 | 48.3 | 13.6 | 8.2 | 40.1 | 7.9 | 5.8 | 2.0 | 5.9 |
| MatMul | 28 | 44.9 | 12.6 | 41.3 | 3.6 | 14.5 | 10.8 | 9.4 | 5.1 |
| Erf | 12 | 44.6 | 12.5 | 17.0 | 27.6 | 8.1 | 6.0 | 3.7 | 4.4 |
| ConvInteger | 9 | 17.8 | 5.0 | 9.4 | 8.4 | 5.7 | 4.3 | 4.0 | 1.8 |
| LayerNormalization | 36 | 15.2 | 4.3 | 42.1 | -26.9 | 8.9 | 6.6 | 9.1 | -0.3 |
| DynamicQuantizeLinear | 28 | 7.1 | 2.0 | 1.7 | 5.4 | 6.4 | 4.8 | 0.8 | 5.6 |
| Transpose | 84 | 4.8 | 1.4 | 3.9 | 0.9 | 5.9 | 4.4 | 3.0 | 2.9 |
| Tile | 4 | 3.1 | 0.9 | 0.0 | 3.1 | 3.2 | 2.4 | 0.0 | 3.2 |
| Concat | 90 | 2.8 | 0.8 | 0.5 | 2.3 | 3.0 | 2.2 | 0.6 | 2.4 |
| Where | 4 | 2.7 | 0.7 | 0.1 | 2.6 | 2.7 | 2.0 | 0.1 | 2.6 |
| Mul | 111 | 1.6 | 0.4 | 2.3 | -0.7 | 2.4 | 1.8 | 1.8 | 0.6 |
| GridSample | 2 | 1.5 | 0.4 | 0.7 | 0.7 | 0.6 | 0.5 | 0.5 | 0.1 |
| Reshape | 106 | 1.4 | 0.4 | 0.3 | 1.2 | 1.5 | 1.1 | 0.7 | 0.8 |
| Add | 60 | 1.3 | 0.4 | 1.5 | -0.3 | 1.6 | 1.2 | 1.3 | 0.4 |
| _session_bookkeeping | 0 | 1.2 | 0.3 | 0.0 | 1.2 | 1.7 | 1.3 | 0.0 | 1.7 |
| ReduceMean | 18 | 0.6 | 0.2 | 1.6 | -1.0 | 0.7 | 0.5 | 0.6 | 0.2 |
| Sigmoid | 8 | 0.6 | 0.2 | 0.5 | 0.0 | 0.8 | 0.6 | 0.2 | 0.6 |
| Slice | 37 | 0.3 | 0.1 | 0.8 | -0.5 | 0.3 | 0.3 | 0.9 | -0.6 |
| Div | 32 | 0.2 | 0.0 | 0.4 | -0.3 | 0.2 | 0.1 | 0.5 | -0.3 |
| (other 27 op types) | 440 | 2.6 |  | 1.9 |  | 2.8 |  | 2.5 |  |

### Per op type: PP-OCRv6 det

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 122 | 1164.3 | 92.5 | 1247.1 | -82.8 | 253.3 | 89.1 | 332.6 | -79.3 |
| Erf | 13 | 56.6 | 4.5 | 49.0 | 7.6 | 9.3 | 3.3 | 10.0 | -0.7 |
| ConvTranspose | 2 | 21.5 | 1.7 | 16.7 | 4.8 | 10.0 | 3.5 | 5.1 | 4.9 |
| MaxPool | 1 | 5.7 | 0.5 | 3.2 | 2.5 | 1.5 | 0.5 | 0.7 | 0.7 |
| Resize | 6 | 5.1 | 0.4 | 2.3 | 2.8 | 2.3 | 0.8 | 2.3 | 0.0 |
| Add | 9 | 2.4 | 0.2 | 3.0 | -0.6 | 1.3 | 0.5 | 1.4 | -0.0 |
| Concat | 2 | 1.7 | 0.1 | 2.1 | -0.4 | 2.1 | 0.8 | 1.1 | 1.0 |
| ReduceMean | 5 | 1.7 | 0.1 | 1.0 | 0.7 | 0.4 | 0.1 | 0.3 | 0.1 |
| Relu | 1 | 0.7 | 0.1 | 1.1 | -0.3 | 0.4 | 0.1 | 0.3 | 0.1 |
| Mul | 5 | 0.7 | 0.1 | 1.0 | -0.3 | 3.6 | 1.3 | 0.4 | 3.2 |
| (other 2 op types) | 1 | 0.5 |  | 0.2 |  | 0.5 |  | 0.1 |  |

### Per op type: PP-OCRv5 det

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 62 | 102.2 | 78.8 | 104.2 | -2.0 | 26.2 | 54.5 | 32.7 | -6.5 |
| Mul | 62 | 7.1 | 5.5 | 6.8 | 0.3 | 7.5 | 15.6 | 3.4 | 4.1 |
| Add | 65 | 5.8 | 4.5 | 5.3 | 0.5 | 5.7 | 12.0 | 2.7 | 3.1 |
| ConvTranspose | 2 | 5.5 | 4.3 | 3.3 | 2.2 | 3.7 | 7.7 | 1.4 | 2.3 |
| HardSwish | 24 | 3.6 | 2.8 | 0.0 | 3.6 | 2.5 | 5.2 | 0.0 | 2.5 |
| Resize | 6 | 1.9 | 1.4 | 0.8 | 1.0 | 1.2 | 2.4 | 0.9 | 0.3 |
| GlobalAveragePool | 10 | 1.2 | 0.9 | 1.3 | -0.1 | 0.5 | 1.0 | 0.4 | 0.1 |
| HardSigmoid | 0 | 0.0 | 0.0 | 1.8 | -1.8 | 0.0 | 0.0 | 0.8 | -0.8 |
| (other 5 op types) | 4 | 1.5 |  | 1.1 |  | 1.3 |  | 0.7 |  |

### Per op type: PP-OCRv5 rec deva

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 22.4 | 81.3 | 27.3 | -5.0 | 9.0 | 56.3 | 8.5 | 0.5 |
| HardSwish | 28 | 1.3 | 4.8 | 0.0 | 1.3 | 1.4 | 9.0 | 0.0 | 1.4 |
| Mul | 60 | 1.2 | 4.4 | 2.5 | -1.3 | 2.3 | 14.6 | 1.8 | 0.6 |
| Add | 72 | 1.1 | 4.0 | 1.5 | -0.4 | 1.4 | 8.5 | 1.5 | -0.1 |
| MatMul | 13 | 0.4 | 1.6 | 0.4 | 0.1 | 0.6 | 3.5 | 0.2 | 0.3 |
| HardSigmoid | 0 | 0.0 | 0.0 | 0.7 | -0.7 | 0.0 | 0.0 | 0.5 | -0.5 |
| (other 16 op types) | 58 | 0.8 |  | 0.4 |  | 1.0 |  | 0.5 |  |

### Per op type: STT int8

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 146 | 419.4 | 44.7 | 353.0 | 66.4 | 100.7 | 47.1 | 125.9 | -25.2 |
| Conv | 8 | 309.5 | 33.0 | 263.8 | 45.7 | 55.3 | 25.9 | 85.4 | -30.1 |
| Erf | 32 | 77.7 | 8.3 | 39.5 | 38.2 | 17.1 | 8.0 | 15.6 | 1.6 |
| MatMul | 48 | 35.9 | 3.8 | 32.3 | 3.6 | 10.5 | 4.9 | 12.7 | -2.2 |
| Softmax | 24 | 35.2 | 3.8 | 6.1 | 29.2 | 7.4 | 3.5 | 2.2 | 5.2 |
| LayerNormalization | 57 | 31.9 | 3.4 | 45.9 | -14.0 | 11.7 | 5.5 | 12.0 | -0.3 |
| Transpose | 113 | 18.4 | 2.0 | 4.3 | 14.2 | 9.0 | 4.2 | 5.7 | 3.3 |
| DynamicQuantizeLinear | 24 | 2.6 | 0.3 | 1.2 | 1.5 | 2.1 | 1.0 | 1.0 | 1.1 |
| Cast | 62 | 1.9 | 0.2 | 0.1 | 1.9 | 2.0 | 0.9 | 0.2 | 1.8 |
| _session_bookkeeping | 0 | 1.7 | 0.2 | 0.0 | 1.7 | 1.5 | 0.7 | 0.0 | 1.5 |
| Add | 49 | 1.3 | 0.1 | 2.9 | -1.6 | 1.3 | 0.6 | 2.4 | -1.1 |
| Mul | 48 | 0.8 | 0.1 | 2.5 | -1.7 | 0.8 | 0.4 | 2.4 | -1.6 |
| Slice | 193 | 0.2 | 0.0 | 0.5 | -0.3 | 0.2 | 0.1 | 2.5 | -2.3 |
| Concat | 96 | 0.1 | 0.0 | 0.3 | -0.1 | 0.1 | 0.0 | 0.9 | -0.8 |
| Reshape | 96 | 0.1 | 0.0 | 0.2 | -0.1 | 0.1 | 0.0 | 0.8 | -0.7 |
| Shape | 120 | 0.0 | 0.0 | 0.3 | -0.2 | 0.0 | 0.0 | 0.9 | -0.9 |
| Div | 24 | 0.0 | 0.0 | 1.7 | -1.6 | 0.0 | 0.0 | 1.1 | -1.1 |
| Sub | 0 | 0.0 | 0.0 | 2.0 | -2.0 | 0.0 | 0.0 | 1.0 | -1.0 |
| ReduceMean | 0 | 0.0 | 0.0 | 22.7 | -22.7 | 0.0 | 0.0 | 7.3 | -7.3 |
| Pow | 0 | 0.0 | 0.0 | 1.2 | -1.2 | 0.0 | 0.0 | 0.8 | -0.8 |
| (other 3 op types) | 73 | 0.0 |  | 0.2 |  | 0.0 |  | 0.7 |  |

Gate x <= 1.1: FAIL: yunet 1T x1.12, auraface 1T x1.13, auraface default x1.13, minifasnet default x2.15, rtmpose 1T x1.19, rtmpose default x2.26, rfdetr_nano 1T x1.14, rfdetr_nano default x1.42, rfdetr_nano_int8 1T x1.44, rfdetr_nano_int8 default x2.30, ppocr_v5_det default x1.22, ppocr_v5_rec_deva default x1.29, stt_int8 1T x1.18, stt_int8 default x1.40
