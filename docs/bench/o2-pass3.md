# turbonnx vs ORT (tools/o2_compare.py)

- Date: 2026-12-08T20:02
- turbonnx: HEAD a159b0c (plus any uncommitted changes), release build
- ORT: 1.32.0, CPUExecutionProvider
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Inputs: each fixture's test_data_set_0; method as in tools/o2_compare.py's docstring

## Summary (median ms; x = turbonnx / ORT)

| model | tnx 1T | ORT 1T | x | tnx default | ORT default | x | load avg (start / end) |
|---|---|---|---|---|---|---|---|
| YuNet | 20.9 | 19.5 | 1.07 | 9.8 | 10.3 | 0.95 | 3.0 / 2.8 |
| AuraFace | 451.2 | 407.0 | 1.11 | 125.7 | 131.9 | 0.95 | 2.8 / 3.6 (over) |
| MiniFASNet v2 | 2.2 | 2.6 | 0.86 | 2.4 | 1.8 | 1.37 | 2.9 / 2.9 |
| RTMPose-t | 20.9 | 17.4 | 1.20 | 13.1 | 6.9 | 1.88 | 2.9 / 2.9 |
| RF-DETR nano fp32 | 599.1 | 531.7 | 1.13 | 174.8 | 128.2 | 1.36 | 2.9 / 3.3 (over) |
| RF-DETR nano int8 | 344.1 | 243.4 | 1.41 | 131.9 | 67.4 | 1.96 | 3.0 / 2.8 |
| PP-OCRv6 det | 1256.6 | 1360.3 | 0.92 | 286.8 | 354.8 | 0.81 | 2.8 / 3.4 (over) |
| PP-OCRv5 det | 118.2 | 127.9 | 0.92 | 48.8 | 46.2 | 1.06 | 2.9 / 2.9 |
| PP-OCRv5 rec deva | 25.7 | 33.1 | 0.78 | 15.4 | 12.9 | 1.20 | 2.8 / 2.8 |
| STT int8 | 887.8 | 780.6 | 1.14 | 201.2 | 258.8 | 0.78 | 2.8 / 3.3 (over) |

## Against the 1.0x target (gap = turbonnx ms - ORT ms; negative is faster)

| model | x 1T | gap 1T ms | <= 1.10 1T | <= 1.0 1T | x default | gap default ms | <= 1.10 default | <= 1.0 default |
|---|---|---|---|---|---|---|---|---|
| YuNet | 1.07 | 1.4 | yes | no | 0.95 | -0.6 | yes | yes |
| AuraFace | 1.11 | 44.2 | **no** | no | 0.95 | -6.2 | yes | yes |
| MiniFASNet v2 | 0.86 | -0.4 | yes | yes | 1.37 | 0.7 | **no** | no |
| RTMPose-t | 1.20 | 3.5 | **no** | no | 1.88 | 6.1 | **no** | no |
| RF-DETR nano fp32 | 1.13 | 67.5 | **no** | no | 1.36 | 46.6 | **no** | no |
| RF-DETR nano int8 | 1.41 | 100.7 | **no** | no | 1.96 | 64.5 | **no** | no |
| PP-OCRv6 det | 0.92 | -103.7 | yes | yes | 0.81 | -68.0 | yes | yes |
| PP-OCRv5 det | 0.92 | -9.7 | yes | yes | 1.06 | 2.6 | yes | no |
| PP-OCRv5 rec deva | 0.78 | -7.3 | yes | yes | 1.20 | 2.5 | **no** | no |
| STT int8 | 1.14 | 107.2 | **no** | no | 0.78 | -57.6 | yes | yes |

## Peak RSS (MiB)

| model | model file | tnx after load | tnx load + 1 run | tnx after all runs | ORT raw | Python baseline | ORT net | 1 run / ORT net | <= 1.2x | <= 1.0x | load bar (1.3x file + 30) | load ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 0.2 | 5 | 45 | 52 | 96 | 72 | 24 | 1.87 | **no** | no | 30 | yes |
| AuraFace | 248.6 | 265 | 286 | 290 | 441 | 62 | 379 | 0.75 | yes | yes | 353 | yes |
| MiniFASNet v2 | 1.7 | 7 | 10 | 12 | 77 | 63 | 15 | 0.70 | yes | yes | 32 | yes |
| RTMPose-t | 12.7 | 19 | 33 | 36 | 94 | 64 | 30 | 1.10 | yes | no | 47 | yes |
| RF-DETR nano fp32 | 103.1 | 121 | 149 | 174 | 252 | 66 | 186 | 0.80 | yes | yes | 164 | yes |
| RF-DETR nano int8 | 27.5 | 41 | 75 | 80 | 151 | 68 | 84 | 0.89 | yes | yes | 66 | yes |
| PP-OCRv6 det | 59.2 | 68 | 276 | 283 | 328 | 72 | 256 | 1.08 | yes | no | 107 | yes |
| PP-OCRv5 det | 4.6 | 11 | 87 | 91 | 152 | 72 | 80 | 1.08 | yes | no | 36 | yes |
| PP-OCRv5 rec deva | 7.6 | 16 | 21 | 24 | 92 | 63 | 28 | 0.76 | yes | yes | 40 | yes |
| STT int8 | 348.4 | 388 | 509 | 508 | 717 | 63 | 655 | 0.78 | yes | yes | 483 | yes |

turbonnx after load and load + 1 run: median of 3 fresh `bench --warmup 0 --iters 1` processes at default threads. After all runs: the default-thread profiled bench process (warm-ups plus timed runs). The model file stands in for the weight bytes.

### Per op type: YuNet

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 53 | 18.7 | 89.6 | 18.1 | 0.7 | 8.3 | 84.7 | 9.2 | -1.0 |
| MaxPool | 4 | 1.8 | 8.4 | 1.0 | 0.8 | 0.7 | 7.2 | 0.3 | 0.4 |
| Add | 2 | 0.1 | 0.4 | 0.1 | -0.0 | 0.7 | 6.8 | 0.1 | 0.6 |
| (other 5 op types) | 32 | 0.4 |  | 0.2 |  | 0.5 |  | 0.4 |  |

### Per op type: AuraFace

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 103 | 446.5 | 98.9 | 402.5 | 44.0 | 120.7 | 96.1 | 128.4 | -7.7 |
| Gemm | 1 | 1.6 | 0.4 | 1.6 | 0.0 | 0.6 | 0.4 | 0.7 | -0.1 |
| BatchNormalization | 51 | 1.1 | 0.2 | 1.0 | 0.1 | 1.2 | 0.9 | 1.1 | 0.1 |
| PRelu | 50 | 0.7 | 0.2 | 1.2 | -0.5 | 3.0 | 2.4 | 1.0 | 1.9 |
| (other 2 op types) | 1 | 0.4 |  | 0.0 |  | 0.5 |  | 0.0 |  |

### Per op type: MiniFASNet v2

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 49 | 2.1 | 93.7 | 2.2 | -0.1 | 2.2 | 90.0 | 1.3 | 0.9 |
| (other 5 op types) | 37 | 0.1 |  | 0.2 |  | 0.3 |  | 0.3 |  |

### Per op type: RTMPose-t

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 18.3 | 87.2 | 14.8 | 3.4 | 10.1 | 77.2 | 5.2 | 4.9 |
| Sigmoid | 34 | 1.5 | 7.2 | 1.5 | 0.0 | 1.6 | 12.3 | 0.8 | 0.8 |
| (other 19 op types) | 58 | 1.2 |  | 0.8 |  | 1.3 |  | 0.6 |  |

### Per op type: RF-DETR nano fp32

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMul | 129 | 429.7 | 71.7 | 408.6 | 21.1 | 94.1 | 53.8 | 89.8 | 4.3 |
| Softmax | 16 | 48.0 | 8.0 | 8.2 | 39.8 | 7.6 | 4.4 | 1.9 | 5.7 |
| Erf | 12 | 42.2 | 7.1 | 19.8 | 22.5 | 7.6 | 4.4 | 4.1 | 3.5 |
| Conv | 9 | 32.4 | 5.4 | 29.7 | 2.7 | 8.6 | 4.9 | 7.4 | 1.2 |
| LayerNormalization | 36 | 15.4 | 2.6 | 42.5 | -27.1 | 8.8 | 5.0 | 8.9 | -0.1 |
| Add | 160 | 6.5 | 1.1 | 5.6 | 0.8 | 22.2 | 12.7 | 3.3 | 18.9 |
| Transpose | 84 | 4.7 | 0.8 | 4.2 | 0.5 | 5.5 | 3.2 | 2.8 | 2.7 |
| Tile | 4 | 3.4 | 0.6 | 0.0 | 3.3 | 3.2 | 1.8 | 0.0 | 3.2 |
| Concat | 90 | 2.8 | 0.5 | 0.6 | 2.1 | 2.8 | 1.6 | 0.6 | 2.3 |
| Where | 4 | 2.7 | 0.4 | 0.1 | 2.5 | 2.7 | 1.5 | 0.1 | 2.6 |
| GridSample | 2 | 1.6 | 0.3 | 0.7 | 0.9 | 0.6 | 0.4 | 0.5 | 0.1 |
| Mul | 93 | 1.5 | 0.3 | 2.2 | -0.6 | 2.3 | 1.3 | 1.5 | 0.8 |
| Reshape | 106 | 1.5 | 0.2 | 0.3 | 1.1 | 1.5 | 0.9 | 0.7 | 0.9 |
| _session_bookkeeping | 0 | 1.2 | 0.2 | 0.0 | 1.2 | 1.7 | 1.0 | 0.0 | 1.7 |
| Gemm | 2 | 1.2 | 0.2 | 1.1 | 0.1 | 0.4 | 0.2 | 0.3 | 0.1 |
| ReduceMean | 18 | 0.6 | 0.1 | 1.6 | -1.0 | 0.7 | 0.4 | 0.5 | 0.2 |
| Sigmoid | 8 | 0.6 | 0.1 | 0.5 | 0.0 | 0.8 | 0.5 | 0.2 | 0.6 |
| Slice | 37 | 0.3 | 0.0 | 0.8 | -0.5 | 0.3 | 0.2 | 0.9 | -0.5 |
| Div | 32 | 0.2 | 0.0 | 0.4 | -0.3 | 0.2 | 0.1 | 0.5 | -0.3 |
| (other 27 op types) | 431 | 2.5 |  | 1.8 |  | 2.6 |  | 2.2 |  |

### Per op type: RF-DETR nano int8

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 103 | 145.0 | 42.1 | 105.0 | 40.0 | 54.0 | 41.0 | 25.0 | 29.0 |
| Softmax | 16 | 47.6 | 13.8 | 8.3 | 39.3 | 7.9 | 6.0 | 1.9 | 6.0 |
| MatMul | 28 | 44.9 | 13.0 | 41.7 | 3.2 | 14.1 | 10.7 | 9.3 | 4.8 |
| Erf | 12 | 43.2 | 12.6 | 17.2 | 26.0 | 7.7 | 5.8 | 3.6 | 4.1 |
| ConvInteger | 9 | 17.4 | 5.1 | 9.5 | 7.9 | 6.1 | 4.6 | 3.8 | 2.3 |
| LayerNormalization | 36 | 15.1 | 4.4 | 42.4 | -27.3 | 8.9 | 6.7 | 8.9 | -0.0 |
| DynamicQuantizeLinear | 28 | 6.8 | 2.0 | 1.7 | 5.1 | 6.0 | 4.6 | 0.8 | 5.2 |
| Transpose | 84 | 4.7 | 1.4 | 4.1 | 0.6 | 5.8 | 4.4 | 2.9 | 2.9 |
| Tile | 4 | 3.2 | 0.9 | 0.0 | 3.2 | 3.2 | 2.4 | 0.0 | 3.2 |
| Concat | 90 | 2.7 | 0.8 | 0.7 | 2.1 | 3.0 | 2.3 | 0.6 | 2.5 |
| Where | 4 | 2.7 | 0.8 | 0.1 | 2.6 | 2.7 | 2.0 | 0.1 | 2.5 |
| Mul | 111 | 1.6 | 0.5 | 2.3 | -0.7 | 2.2 | 1.7 | 1.7 | 0.5 |
| GridSample | 2 | 1.5 | 0.4 | 0.7 | 0.7 | 0.6 | 0.5 | 0.5 | 0.1 |
| Reshape | 106 | 1.4 | 0.4 | 0.3 | 1.2 | 1.5 | 1.1 | 0.7 | 0.8 |
| Add | 60 | 1.3 | 0.4 | 1.6 | -0.3 | 1.6 | 1.2 | 1.2 | 0.4 |
| _session_bookkeeping | 0 | 1.2 | 0.4 | 0.0 | 1.2 | 1.7 | 1.3 | 0.0 | 1.7 |
| ReduceMean | 18 | 0.6 | 0.2 | 1.6 | -1.0 | 0.7 | 0.6 | 0.5 | 0.2 |
| Sigmoid | 8 | 0.6 | 0.2 | 0.5 | 0.0 | 0.8 | 0.6 | 0.2 | 0.6 |
| Slice | 37 | 0.3 | 0.1 | 0.8 | -0.5 | 0.3 | 0.2 | 0.9 | -0.5 |
| Div | 32 | 0.2 | 0.0 | 0.4 | -0.3 | 0.2 | 0.1 | 0.5 | -0.3 |
| (other 27 op types) | 440 | 2.6 |  | 2.0 |  | 2.7 |  | 2.4 |  |

### Per op type: PP-OCRv6 det

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 122 | 1161.5 | 92.4 | 1273.3 | -111.8 | 254.8 | 88.8 | 332.7 | -77.9 |
| Erf | 13 | 53.3 | 4.2 | 50.2 | 3.2 | 8.9 | 3.1 | 10.1 | -1.2 |
| ConvTranspose | 2 | 21.9 | 1.7 | 16.4 | 5.5 | 10.0 | 3.5 | 5.1 | 4.9 |
| MaxPool | 1 | 5.8 | 0.5 | 3.3 | 2.6 | 1.5 | 0.5 | 0.7 | 0.7 |
| Resize | 6 | 5.4 | 0.4 | 2.4 | 3.0 | 2.3 | 0.8 | 2.3 | 0.0 |
| Add | 9 | 2.4 | 0.2 | 3.3 | -0.8 | 1.5 | 0.5 | 1.4 | 0.1 |
| Concat | 2 | 1.7 | 0.1 | 2.8 | -1.1 | 2.2 | 0.8 | 1.1 | 1.1 |
| ReduceMean | 5 | 1.7 | 0.1 | 1.1 | 0.6 | 0.5 | 0.2 | 0.3 | 0.2 |
| Mul | 5 | 0.7 | 0.1 | 1.0 | -0.3 | 3.6 | 1.3 | 0.4 | 3.2 |
| Relu | 1 | 0.6 | 0.1 | 1.1 | -0.4 | 0.3 | 0.1 | 0.3 | 0.1 |
| (other 2 op types) | 1 | 0.6 |  | 0.2 |  | 0.6 |  | 0.1 |  |

### Per op type: PP-OCRv5 det

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 62 | 97.3 | 82.4 | 106.6 | -9.2 | 25.1 | 51.4 | 34.8 | -9.7 |
| ConvTranspose | 2 | 5.1 | 4.3 | 3.3 | 1.8 | 3.6 | 7.5 | 1.4 | 2.2 |
| Add | 65 | 4.3 | 3.6 | 5.3 | -1.0 | 6.1 | 12.5 | 2.8 | 3.3 |
| Mul | 62 | 3.7 | 3.1 | 7.0 | -3.3 | 7.8 | 15.9 | 3.5 | 4.2 |
| HardSwish | 24 | 3.4 | 2.9 | 0.0 | 3.4 | 2.6 | 5.3 | 0.0 | 2.6 |
| Resize | 6 | 1.8 | 1.5 | 0.9 | 0.9 | 1.2 | 2.4 | 0.9 | 0.3 |
| GlobalAveragePool | 10 | 1.1 | 0.9 | 1.3 | -0.2 | 0.5 | 0.9 | 0.4 | 0.1 |
| _session_bookkeeping | 0 | 0.2 | 0.2 | 0.0 | 0.2 | 0.5 | 1.0 | 0.0 | 0.5 |
| HardSigmoid | 0 | 0.0 | 0.0 | 1.8 | -1.8 | 0.0 | 0.0 | 0.8 | -0.8 |
| (other 4 op types) | 4 | 1.0 |  | 1.1 |  | 0.8 |  | 0.6 |  |

### Per op type: PP-OCRv5 rec deva

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 21.3 | 82.6 | 27.1 | -5.9 | 8.6 | 55.9 | 7.9 | 0.7 |
| HardSwish | 28 | 1.3 | 4.9 | 0.0 | 1.3 | 1.6 | 10.3 | 0.0 | 1.6 |
| Mul | 60 | 1.1 | 4.2 | 2.4 | -1.4 | 2.2 | 14.5 | 1.7 | 0.5 |
| Add | 72 | 1.1 | 4.2 | 1.4 | -0.4 | 1.2 | 7.7 | 1.4 | -0.2 |
| MatMul | 13 | 0.4 | 1.6 | 0.4 | 0.0 | 0.6 | 3.9 | 0.2 | 0.4 |
| HardSigmoid | 0 | 0.0 | 0.0 | 0.7 | -0.7 | 0.0 | 0.0 | 0.5 | -0.5 |
| (other 16 op types) | 58 | 0.6 |  | 0.4 |  | 0.9 |  | 0.5 |  |

### Per op type: STT int8

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 146 | 396.5 | 44.7 | 351.0 | 45.5 | 92.0 | 45.7 | 108.8 | -16.9 |
| Conv | 8 | 290.9 | 32.8 | 261.5 | 29.3 | 52.9 | 26.3 | 69.1 | -16.2 |
| Erf | 32 | 73.7 | 8.3 | 39.2 | 34.5 | 14.4 | 7.1 | 10.9 | 3.5 |
| MatMul | 48 | 34.2 | 3.8 | 32.1 | 2.0 | 9.8 | 4.9 | 10.2 | -0.4 |
| Softmax | 24 | 33.7 | 3.8 | 6.0 | 27.6 | 6.7 | 3.3 | 2.4 | 4.3 |
| LayerNormalization | 57 | 30.4 | 3.4 | 45.7 | -15.3 | 10.7 | 5.3 | 13.9 | -3.2 |
| Transpose | 113 | 16.6 | 1.9 | 4.2 | 12.4 | 8.6 | 4.3 | 3.6 | 4.9 |
| DynamicQuantizeLinear | 24 | 2.4 | 0.3 | 1.1 | 1.2 | 2.1 | 1.0 | 0.7 | 1.4 |
| Cast | 62 | 1.6 | 0.2 | 0.1 | 1.6 | 2.1 | 1.0 | 0.3 | 1.8 |
| _session_bookkeeping | 0 | 1.3 | 0.1 | 0.0 | 1.3 | 1.4 | 0.7 | 0.0 | 1.4 |
| Add | 49 | 1.2 | 0.1 | 2.9 | -1.7 | 1.3 | 0.6 | 2.7 | -1.4 |
| Mul | 48 | 0.7 | 0.1 | 2.5 | -1.8 | 0.8 | 0.4 | 2.6 | -1.8 |
| Slice | 193 | 0.2 | 0.0 | 0.5 | -0.3 | 0.2 | 0.1 | 1.7 | -1.5 |
| Concat | 96 | 0.1 | 0.0 | 0.2 | -0.2 | 0.1 | 0.0 | 0.7 | -0.6 |
| Reshape | 96 | 0.1 | 0.0 | 0.2 | -0.2 | 0.1 | 0.0 | 0.6 | -0.6 |
| Shape | 120 | 0.0 | 0.0 | 0.2 | -0.2 | 0.0 | 0.0 | 1.1 | -1.0 |
| Div | 24 | 0.0 | 0.0 | 1.6 | -1.6 | 0.0 | 0.0 | 0.8 | -0.8 |
| Pow | 0 | 0.0 | 0.0 | 1.2 | -1.2 | 0.0 | 0.0 | 0.6 | -0.6 |
| ReduceMean | 0 | 0.0 | 0.0 | 22.5 | -22.5 | 0.0 | 0.0 | 6.8 | -6.8 |
| Sub | 0 | 0.0 | 0.0 | 2.0 | -2.0 | 0.0 | 0.0 | 0.9 | -0.9 |
| (other 3 op types) | 73 | 0.0 |  | 0.2 |  | 0.0 |  | 0.7 |  |

Gate x <= 1.1: FAIL: auraface 1T x1.11, minifasnet default x1.37, rtmpose 1T x1.20, rtmpose default x1.88, rfdetr_nano 1T x1.13, rfdetr_nano default x1.36, rfdetr_nano_int8 1T x1.41, rfdetr_nano_int8 default x1.96, ppocr_v5_rec_deva default x1.20, stt_int8 1T x1.14
