# turbonnx vs ORT (tools/o2_compare.py)

- Date: 2026-12-09T00:57 (first 7 rows); 2026-12-09T02:08 (the 3 re-measured rows)
- turbonnx: release build of the code the Measured code line names
- turbonnx isa (TURBONNX_ISA=dotprod, turbonnx processes only): detected: i8mm (neon dotprod i8mm; unused: bf16 fp16); effective: dotprod
- Measured code: the first 7 rows at 86c1fc6 (measured from that tree before it was
  committed, uncommitted on HEAD fe11f16). PP-OCRv5 det, PP-OCRv5 rec deva and STT
  int8 (rows, load lines and per-op tables) re-measured 2026-12-09T02:08 at 812bcc8, after a
  25.5 min wait for load <= 3: each started at 2.8-3.0 and ended at 3.1-4.0 (flagged over).
  812bcc8 differs from 86c1fc6 only in reading the ISA level once per Sgemm block (no
  regression: interleaved A/B against fe11f16, 0.990-0.999x, task-1-report.md fix round 1).
- ORT: 1.32.0, CPUExecutionProvider
- Modes: 2T = RAYON_NUM_THREADS=2 / intra_op_num_threads=2
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Inputs: each fixture's test_data_set_0; method as in tools/o2_compare.py's docstring
- Int8 rows (ORT keeps SMMLA: pessimistic): ORT can't be masked, so it runs SMMLA while turbonnx runs at dotprod

## Summary (median ms; x = turbonnx / ORT)

Both totals unprofiled, interleaved in 7 rounds per model and thread mode.

| model | tnx 2T | ORT 2T | x | load avg (start / end) |
|---|---|---|---|---|
| YuNet | 12.9 | 11.3 | 1.14 | 3.0 / 3.0 |
| AuraFace | 255.2 | 228.9 | 1.11 | 3.0 / 3.6 (over) |
| MiniFASNet v2 | 1.7 | 1.4 | 1.23 | 3.0 / 3.0 |
| RTMPose-t | 16.1 | 10.0 | 1.62 | 3.0 / 3.0 |
| RF-DETR nano fp32 | 388.5 | 314.0 | 1.24 | 2.8 / 3.1 (over) |
| RF-DETR nano int8 (ORT keeps SMMLA: pessimistic) | 209.4 | 128.8 | 1.63 | 3.0 / 3.4 (over) |
| PP-OCRv6 det | 754.3 | 741.0 | 1.02 | 2.8 / 3.7 (over) |
| PP-OCRv5 det | 68.0 | 74.2 | 0.92 | 2.9 / 3.1 (over) |
| PP-OCRv5 rec deva | 18.3 | 17.7 | 1.04 | 3.0 / 3.1 (over) |
| STT int8 (ORT keeps SMMLA: pessimistic) | 511.2 | 406.0 | 1.26 | 2.8 / 4.0 (over) |

## Against the 1.0x target (gap = turbonnx ms - ORT ms; negative is faster)

| model | x 2T | gap 2T ms | <= 1.10 2T | <= 1.0 2T |
|---|---|---|---|---|
| YuNet | 1.14 | 1.5 | **no** | no |
| AuraFace | 1.11 | 26.3 | **no** | no |
| MiniFASNet v2 | 1.23 | 0.3 | **no** | no |
| RTMPose-t | 1.62 | 6.2 | **no** | no |
| RF-DETR nano fp32 | 1.24 | 74.6 | **no** | no |
| RF-DETR nano int8 (ORT keeps SMMLA: pessimistic) | 1.63 | 80.6 | **no** | no |
| PP-OCRv6 det | 1.02 | 13.4 | yes | no |
| PP-OCRv5 det | 0.92 | -6.2 | yes | yes |
| PP-OCRv5 rec deva | 1.04 | 0.7 | yes | no |
| STT int8 (ORT keeps SMMLA: pessimistic) | 1.26 | 105.2 | **no** | no |

## Peak RSS (MiB)

| model | model file | tnx after load | tnx load + 1 run | tnx after all runs | ORT raw | Python baseline | ORT net | 1 run / ORT net | <= 1.2x | <= 1.0x | load bar (1.3x file + 30) | load ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 0.2 | 5 | 46 | 43 | 97 | 72 | 25 | 1.89 | **no** | no | 30 | yes |
| AuraFace | 248.6 | 265 | 286 | 281 | 441 | 63 | 378 | 0.75 | yes | yes | 353 | yes |
| MiniFASNet v2 | 1.7 | 7 | 11 | 10 | 78 | 63 | 15 | 0.72 | yes | yes | 32 | yes |
| RTMPose-t | 12.7 | 20 | 34 | 35 | 95 | 64 | 31 | 1.12 | yes | no | 47 | yes |
| RF-DETR nano fp32 | 103.1 | 142 | 168 | 154 | 245 | 66 | 179 | 0.94 | yes | yes | 164 | yes |
| RF-DETR nano int8 | 27.5 | 41 | 76 | 79 | 171 | 68 | 103 | 0.73 | yes | yes | 66 | yes |
| PP-OCRv6 det | 59.2 | 68 | 276 | 267 | 329 | 72 | 257 | 1.07 | yes | no | 107 | yes |
| PP-OCRv5 det | 4.6 | 11 | 86 | 76 | 152 | 72 | 80 | 1.08 | yes | no | 36 | yes |
| PP-OCRv5 rec deva | 7.6 | 15 | 21 | 23 | 91 | 62 | 29 | 0.73 | yes | yes | 40 | yes |
| STT int8 | 348.4 | 387 | 522 | 479 | 682 | 63 | 619 | 0.84 | yes | yes | 483 | yes |

turbonnx after load and load + 1 run: median of 3 fresh `bench --warmup 0 --iters 1` processes at default threads. After all runs: the 2T-thread profiled bench process (warm-ups plus timed runs). The model file stands in for the weight bytes.

## Load per model (`uptime` before and after)

- YuNet: load averages: 2.97 5.47 7.17 → load averages: 2.97 5.47 7.17 (timed runs tnx/ORT: 2T 21/21)
- AuraFace: load averages: 2.97 5.47 7.17 → load averages: 3.55 5.37 7.08 (timed runs tnx/ORT: 2T 21/21)
- MiniFASNet v2: load averages: 2.99 4.86 6.75 → load averages: 2.99 4.86 6.75 (timed runs tnx/ORT: 2T 21/21)
- RTMPose-t: load averages: 2.99 4.86 6.75 → load averages: 2.99 4.86 6.75 (timed runs tnx/ORT: 2T 21/21)
- RF-DETR nano fp32: load averages: 2.83 4.80 6.71 → load averages: 3.10 4.76 6.67 (timed runs tnx/ORT: 2T 7/7)
- RF-DETR nano int8: load averages: 3.00 4.55 6.51 → load averages: 3.42 4.59 6.50 (timed runs tnx/ORT: 2T 7/7)
- PP-OCRv6 det: load averages: 2.79 4.28 6.29 → load averages: 3.66 4.32 6.22 (timed runs tnx/ORT: 2T 7/7)
- PP-OCRv5 det: load averages: 2.88 4.95 7.30 → load averages: 3.13 4.97 7.29 (timed runs tnx/ORT: 2T 21/21)
- PP-OCRv5 rec deva: load averages: 2.95 4.84 7.20 → load averages: 3.12 4.84 7.19 (timed runs tnx/ORT: 2T 21/21)
- STT int8: load averages: 2.83 4.61 7.02 → load averages: 3.97 4.71 6.98 (timed runs tnx/ORT: 2T 7/7)

Per-op tables: from the profiled runs (both sides), not the totals above.


### Per op type: YuNet

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 53 | 11.1 | 85.4 | 10.6 | 0.5 |
| MaxPool | 4 | 1.0 | 8.0 | 0.6 | 0.5 |
| (other 6 op types) | 34 | 0.5 |  | 0.4 |  |

### Per op type: AuraFace

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 103 | 241.7 | 98.8 | 225.0 | 16.7 |
| BatchNormalization | 51 | 1.0 | 0.4 | 1.0 | 0.0 |
| Gemm | 1 | 0.9 | 0.4 | 1.0 | -0.1 |
| PRelu | 50 | 0.6 | 0.3 | 1.0 | -0.4 |
| (other 2 op types) | 1 | 0.3 |  | 0.0 |  |

### Per op type: MiniFASNet v2

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 49 | 1.6 | 91.5 | 1.7 | -0.1 |
| (other 5 op types) | 37 | 0.1 |  | 0.3 |  |

### Per op type: RTMPose-t

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 38 | 11.9 | 82.6 | 8.5 | 3.4 |
| Sigmoid | 34 | 1.2 | 8.5 | 1.0 | 0.3 |
| (other 19 op types) | 58 | 1.1 |  | 0.7 |  |

### Per op type: RF-DETR nano fp32

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| MatMul | 129 | 331.8 | 68.2 | 260.8 | 70.9 |
| Softmax | 16 | 34.7 | 7.1 | 5.0 | 29.7 |
| Erf | 12 | 31.2 | 6.4 | 13.1 | 18.1 |
| Conv | 9 | 22.8 | 4.7 | 19.9 | 2.9 |
| LayerNormalization | 36 | 13.1 | 2.7 | 24.0 | -10.9 |
| Add | 160 | 10.5 | 2.2 | 5.9 | 4.6 |
| Transpose | 84 | 6.9 | 1.4 | 4.2 | 2.8 |
| Tile | 4 | 3.2 | 0.7 | 0.0 | 3.2 |
| Concat | 90 | 3.1 | 0.6 | 0.7 | 2.3 |
| Where | 4 | 2.8 | 0.6 | 0.1 | 2.6 |
| Mul | 93 | 1.9 | 0.4 | 1.9 | -0.0 |
| _session_bookkeeping | 0 | 1.7 | 0.3 | 0.0 | 1.7 |
| Reshape | 106 | 1.6 | 0.3 | 0.6 | 0.9 |
| GridSample | 2 | 1.1 | 0.2 | 0.6 | 0.6 |
| Gemm | 2 | 0.8 | 0.2 | 0.6 | 0.1 |
| ReduceMean | 18 | 0.7 | 0.2 | 1.1 | -0.3 |
| Sigmoid | 8 | 0.6 | 0.1 | 0.3 | 0.2 |
| Slice | 37 | 0.3 | 0.1 | 0.9 | -0.6 |
| Div | 32 | 0.2 | 0.0 | 0.5 | -0.3 |
| (other 27 op types) | 431 | 2.8 |  | 2.2 |  |

### Per op type: RF-DETR nano int8

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| MatMulInteger | 103 | 87.5 | 42.2 | 55.1 | 32.4 |
| Softmax | 16 | 24.2 | 11.7 | 4.3 | 19.9 |
| MatMul | 28 | 24.1 | 11.6 | 21.5 | 2.6 |
| Erf | 12 | 22.2 | 10.7 | 8.7 | 13.4 |
| LayerNormalization | 36 | 10.1 | 4.9 | 21.6 | -11.5 |
| ConvInteger | 9 | 10.0 | 4.8 | 5.9 | 4.1 |
| DynamicQuantizeLinear | 28 | 5.6 | 2.7 | 1.1 | 4.5 |
| Transpose | 84 | 4.7 | 2.3 | 3.0 | 1.7 |
| Tile | 4 | 3.1 | 1.5 | 0.0 | 3.1 |
| Concat | 90 | 2.8 | 1.3 | 0.5 | 2.3 |
| Where | 4 | 2.7 | 1.3 | 0.1 | 2.6 |
| Mul | 111 | 1.6 | 0.8 | 1.9 | -0.3 |
| Reshape | 106 | 1.4 | 0.7 | 0.5 | 0.9 |
| Add | 60 | 1.3 | 0.6 | 1.2 | 0.0 |
| _session_bookkeeping | 0 | 1.1 | 0.5 | 0.0 | 1.1 |
| GridSample | 2 | 0.8 | 0.4 | 0.5 | 0.3 |
| ReduceMean | 18 | 0.6 | 0.3 | 0.9 | -0.4 |
| Slice | 37 | 0.3 | 0.1 | 0.8 | -0.6 |
| (other 29 op types) | 480 | 3.0 |  | 2.9 |  |

### Per op type: PP-OCRv6 det

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 122 | 603.8 | 91.8 | 712.8 | -109.0 |
| Erf | 13 | 27.3 | 4.1 | 27.8 | -0.5 |
| ConvTranspose | 2 | 14.2 | 2.2 | 9.6 | 4.6 |
| MaxPool | 1 | 3.3 | 0.5 | 1.8 | 1.4 |
| Resize | 6 | 3.0 | 0.5 | 2.5 | 0.5 |
| Add | 9 | 1.8 | 0.3 | 2.3 | -0.5 |
| Concat | 2 | 1.7 | 0.3 | 1.7 | 0.0 |
| ReduceMean | 5 | 0.9 | 0.1 | 0.6 | 0.3 |
| Mul | 5 | 0.5 | 0.1 | 0.7 | -0.2 |
| Relu | 1 | 0.4 | 0.1 | 0.6 | -0.2 |
| (other 2 op types) | 1 | 0.5 |  | 0.1 |  |

### Per op type: PP-OCRv5 det

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 62 | 52.3 | 77.1 | 61.8 | -9.6 |
| ConvTranspose | 2 | 3.9 | 5.7 | 2.1 | 1.8 |
| Add | 65 | 3.2 | 4.8 | 3.4 | -0.1 |
| Mul | 62 | 3.0 | 4.4 | 4.3 | -1.3 |
| HardSwish | 24 | 2.5 | 3.7 | 0.0 | 2.5 |
| Resize | 6 | 1.2 | 1.7 | 0.9 | 0.3 |
| GlobalAveragePool | 10 | 0.6 | 0.9 | 0.7 | -0.1 |
| HardSigmoid | 0 | 0.0 | 0.0 | 1.1 | -1.1 |
| (other 5 op types) | 4 | 0.9 |  | 0.9 |  |

### Per op type: PP-OCRv5 rec deva

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 38 | 16.3 | 70.4 | 16.4 | -0.2 |
| Mul | 60 | 2.8 | 12.2 | 2.0 | 0.8 |
| HardSwish | 28 | 1.3 | 5.6 | 0.0 | 1.3 |
| Add | 72 | 1.1 | 5.0 | 1.3 | -0.1 |
| MatMul | 13 | 0.7 | 2.8 | 0.3 | 0.3 |
| HardSigmoid | 0 | 0.0 | 0.0 | 0.6 | -0.6 |
| (other 16 op types) | 58 | 0.9 |  | 0.5 |  |

### Per op type: STT int8

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| MatMulInteger | 146 | 253.9 | 49.3 | 181.8 | 72.1 |
| Conv | 8 | 148.8 | 28.9 | 142.5 | 6.3 |
| Erf | 32 | 38.8 | 7.5 | 20.3 | 18.5 |
| MatMul | 48 | 18.4 | 3.6 | 16.9 | 1.5 |
| Softmax | 24 | 17.0 | 3.3 | 3.2 | 13.8 |
| LayerNormalization | 57 | 16.8 | 3.3 | 23.4 | -6.6 |
| Transpose | 113 | 11.5 | 2.2 | 4.1 | 7.4 |
| Cast | 62 | 1.7 | 0.3 | 0.1 | 1.5 |
| DynamicQuantizeLinear | 24 | 1.4 | 0.3 | 0.9 | 0.6 |
| _session_bookkeeping | 0 | 1.4 | 0.3 | 0.0 | 1.4 |
| Add | 49 | 1.2 | 0.2 | 2.1 | -1.0 |
| Mul | 48 | 0.7 | 0.1 | 1.9 | -1.1 |
| Slice | 193 | 0.2 | 0.0 | 1.0 | -0.8 |
| Div | 24 | 0.0 | 0.0 | 1.1 | -1.1 |
| Pow | 0 | 0.0 | 0.0 | 0.7 | -0.7 |
| Sub | 0 | 0.0 | 0.0 | 1.2 | -1.2 |
| ReduceMean | 0 | 0.0 | 0.0 | 12.0 | -12.0 |
| (other 6 op types) | 385 | 0.2 |  | 1.9 |  |
