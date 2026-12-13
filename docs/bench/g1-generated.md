# G1 acceptance: generated tables (tools/o2_compare.py), verbatim

The output of every `tools/o2_compare.py` run behind [g1.md](g1.md), headings demoted one level and paths
shortened to `<repo>`. The "Measured code" lines name 05cc033 plus uncommitted changes: those were the
0.4.0 version bump, two version tests and docs. The library code is that of 2ce19d4.

## Full M2, pass 1


- Date: 2026-12-12T20:41
- turbonnx: release build
- Measured code: 05cc033 plus uncommitted changes to CONTRIBUTING.md, Cargo.lock, crates/turbonnx-cli/Cargo.toml, crates/turbonnx-cli/tests/cli.rs, crates/turbonnx-core/Cargo.toml, crates/turbonnx-cpu/Cargo.toml, crates/turbonnx-llm/Cargo.toml, crates/turbonnx-llm/tests/fetch.rs, crates/turbonnx-onnx/Cargo.toml, docs/superpowers/plans/2026-12-08-turbonnx-g1-arm-speed.md, docs/superpowers/specs/2026-12-08-g1-arm-speed-design.md
- turbonnx isa (TURBONNX_ISA unset, turbonnx processes only): detected: i8mm (neon dotprod i8mm; unused: bf16 fp16); effective: i8mm
- ORT: 1.32.0, CPUExecutionProvider
- Modes: 1T = RAYON_NUM_THREADS=1 / intra_op_num_threads=1; default = both runtimes' default threads
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Inputs: each fixture's test_data_set_0; method as in tools/o2_compare.py's docstring

### Summary (median ms; x = turbonnx / ORT)

Both totals unprofiled, interleaved in 7 rounds per model and thread mode.

| model | tnx 1T | ORT 1T | x | tnx default | ORT default | x | load avg (start / end) |
|---|---|---|---|---|---|---|---|
| YuNet | 19.2 | 18.6 | 1.03 | 7.4 | 10.5 | 0.70 | 2.7 / 2.7 |
| AuraFace | 326.9 | 385.7 | 0.85 | 88.4 | 116.5 | 0.76 | 2.7 / 4.5 (over) |
| MiniFASNet v2 | 2.1 | 2.2 | 0.95 | 2.1 | 1.1 | 1.88 | 3.0 / 3.0 |
| RTMPose-t | 19.3 | 17.0 | 1.13 | 9.8 | 5.2 | 1.90 | 3.0 / 3.1 (over) |
| RF-DETR nano fp32 | 520.8 | 537.5 | 0.97 | 130.9 | 128.4 | 1.02 | 3.0 / 4.9 (over) |
| RF-DETR nano int8 | 277.0 | 244.1 | 1.13 | 112.7 | 76.1 | 1.48 | 5.0 / 6.6 (over) |
| PP-OCRv6 det | 1170.2 | 1336.5 | 0.88 | 316.0 | 394.1 | 0.80 | 6.6 / 7.0 (over) |
| PP-OCRv5 det | 122.1 | 126.4 | 0.97 | 51.6 | 44.7 | 1.15 | 7.0 / 7.9 (over) |
| PP-OCRv5 rec deva | 26.1 | 33.2 | 0.79 | 18.3 | 14.0 | 1.31 | 7.6 / 8.2 (over) |
| STT int8 | 828.6 | 788.5 | 1.05 | 255.8 | 230.9 | 1.11 | 8.2 / 8.7 (over) |

### Against the 1.0x target (gap = turbonnx ms - ORT ms; negative is faster)

| model | x 1T | gap 1T ms | <= 1.10 1T | <= 1.0 1T | x default | gap default ms | <= 1.10 default | <= 1.0 default |
|---|---|---|---|---|---|---|---|---|
| YuNet | 1.03 | 0.6 | yes | no | 0.70 | -3.1 | yes | yes |
| AuraFace | 0.85 | -58.8 | yes | yes | 0.76 | -28.0 | yes | yes |
| MiniFASNet v2 | 0.95 | -0.1 | yes | yes | 1.88 | 1.0 | **no** | no |
| RTMPose-t | 1.13 | 2.3 | **no** | no | 1.90 | 4.6 | **no** | no |
| RF-DETR nano fp32 | 0.97 | -16.7 | yes | yes | 1.02 | 2.5 | yes | no |
| RF-DETR nano int8 | 1.13 | 32.9 | **no** | no | 1.48 | 36.6 | **no** | no |
| PP-OCRv6 det | 0.88 | -166.3 | yes | yes | 0.80 | -78.1 | yes | yes |
| PP-OCRv5 det | 0.97 | -4.2 | yes | yes | 1.15 | 6.9 | **no** | no |
| PP-OCRv5 rec deva | 0.79 | -7.1 | yes | yes | 1.31 | 4.3 | **no** | no |
| STT int8 | 1.05 | 40.2 | yes | no | 1.11 | 24.8 | **no** | no |

### Peak RSS (MiB)

| model | model file | tnx after load | tnx load + 1 run | tnx after all runs | ORT raw | Python baseline | ORT net | 1 run / ORT net | <= 1.2x | <= 1.0x | load bar (1.3x file + 30) | load ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 0.2 | 6 | 45 | 54 | 96 | 72 | 24 | 1.84 | **no** | no | 30 | yes |
| AuraFace | 248.6 | 332 | 355 | 357 | 441 | 63 | 378 | 0.94 | yes | yes | 353 | yes |
| MiniFASNet v2 | 1.7 | 8 | 11 | 12 | 76 | 63 | 14 | 0.81 | yes | yes | 32 | yes |
| RTMPose-t | 12.7 | 20 | 33 | 34 | 94 | 64 | 30 | 1.10 | yes | no | 47 | yes |
| RF-DETR nano fp32 | 103.1 | 123 | 148 | 153 | 251 | 66 | 185 | 0.80 | yes | yes | 164 | yes |
| RF-DETR nano int8 | 27.5 | 51 | 76 | 79 | 162 | 66 | 96 | 0.79 | yes | yes | 66 | yes |
| PP-OCRv6 det | 59.2 | 69 | 262 | 282 | 335 | 72 | 263 | 1.00 | yes | yes | 107 | yes |
| PP-OCRv5 det | 4.6 | 12 | 84 | 90 | 152 | 72 | 80 | 1.05 | yes | no | 36 | yes |
| PP-OCRv5 rec deva | 7.6 | 16 | 22 | 24 | 93 | 63 | 30 | 0.72 | yes | yes | 40 | yes |
| STT int8 | 348.4 | 394 | 477 | 534 | 695 | 63 | 632 | 0.75 | yes | yes | 483 | yes |

turbonnx after load and load + 1 run: median of 3 fresh `bench --warmup 0 --iters 1` processes at default threads. After all runs: the default-thread profiled bench process (warm-ups plus timed runs). The model file stands in for the weight bytes.

### Load per model (`uptime` before and after)

- YuNet: load averages: 2.70 5.74 6.50 → load averages: 2.70 5.74 6.50 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- AuraFace: load averages: 2.70 5.74 6.50 → load averages: 4.48 5.66 6.42 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- MiniFASNet v2: load averages: 2.97 4.54 5.78 → load averages: 2.97 4.54 5.78 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- RTMPose-t: load averages: 2.97 4.54 5.78 → load averages: 3.05 4.53 5.77 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- RF-DETR nano fp32: load averages: 2.95 4.44 5.71 → load averages: 4.92 4.88 5.83 (timed runs tnx/ORT: 1T 7/7, default 7/7)
- RF-DETR nano int8: load averages: 4.98 4.93 5.11 → load averages: 6.62 5.30 5.24 (timed runs tnx/ORT: 1T 7/7, default 7/7)
- PP-OCRv6 det: load averages: 6.62 5.30 5.24 → load averages: 6.99 5.63 5.36 (timed runs tnx/ORT: 1T 7/7, default 7/7)
- PP-OCRv5 det: load averages: 6.99 5.63 5.36 → load averages: 7.86 5.89 5.46 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- PP-OCRv5 rec deva: load averages: 7.63 5.88 5.46 → load averages: 8.22 6.03 5.51 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- STT int8: load averages: 8.22 6.03 5.51 → load averages: 8.71 6.44 5.69 (timed runs tnx/ORT: 1T 7/7, default 7/7)

Per-op tables: from the profiled runs (both sides), not the totals above.


#### Per op type: YuNet

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 53 | 17.4 | 91.1 | 18.2 | -0.9 | 6.2 | 82.2 | 10.7 | -4.5 |
| MaxPool | 4 | 1.3 | 6.6 | 1.0 | 0.3 | 0.6 | 7.8 | 0.3 | 0.3 |
| (other 6 op types) | 34 | 0.5 |  | 0.3 |  | 0.5 |  | 0.6 |  |

#### Per op type: AuraFace

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 103 | 326.4 | 99.0 | 379.5 | -53.2 | 79.6 | 96.3 | 114.5 | -34.8 |
| Gemm | 1 | 1.7 | 0.5 | 1.4 | 0.3 | 0.5 | 0.7 | 0.7 | -0.1 |
| BatchNormalization | 51 | 1.0 | 0.3 | 0.8 | 0.1 | 2.1 | 2.6 | 1.0 | 1.1 |
| PRelu | 0 | 0.0 | 0.0 | 1.0 | -1.0 | 0.0 | 0.0 | 1.0 | -1.0 |
| (other 2 op types) | 1 | 0.3 |  | 0.0 |  | 0.5 |  | 0.0 |  |

#### Per op type: MiniFASNet v2

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 49 | 2.1 | 98.1 | 2.2 | -0.1 | 2.2 | 98.8 | 1.3 | 0.9 |
| (other 5 op types) | 4 | 0.0 |  | 0.2 |  | 0.1 |  | 0.4 |  |

#### Per op type: RTMPose-t

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 18.1 | 95.5 | 14.5 | 3.6 | 8.6 | 86.7 | 4.7 | 4.0 |
| Sigmoid | 1 | 0.0 | 0.1 | 1.4 | -1.4 | 0.0 | 0.3 | 0.7 | -0.6 |
| (other 19 op types) | 58 | 0.8 |  | 0.8 |  | 0.9 |  | 0.7 |  |

#### Per op type: RF-DETR nano fp32

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMul | 129 | 433.6 | 82.9 | 417.1 | 16.6 | 97.4 | 71.0 | 99.6 | -2.2 |
| Erf | 12 | 29.6 | 5.7 | 19.9 | 9.7 | 7.1 | 5.2 | 4.7 | 2.4 |
| Conv | 9 | 23.6 | 4.5 | 30.4 | -6.8 | 6.4 | 4.7 | 7.9 | -1.5 |
| LayerNormalization | 36 | 12.2 | 2.3 | 42.6 | -30.4 | 4.9 | 3.6 | 9.6 | -4.7 |
| Softmax | 16 | 9.7 | 1.9 | 8.3 | 1.4 | 2.6 | 1.9 | 2.1 | 0.5 |
| Transpose | 84 | 2.8 | 0.5 | 4.2 | -1.4 | 4.1 | 3.0 | 3.2 | 0.9 |
| GridSample | 2 | 1.6 | 0.3 | 0.7 | 0.9 | 0.7 | 0.5 | 0.5 | 0.1 |
| Mul | 93 | 1.6 | 0.3 | 2.2 | -0.7 | 2.9 | 2.1 | 1.7 | 1.3 |
| _session_bookkeeping | 0 | 1.2 | 0.2 | 0.0 | 1.2 | 1.9 | 1.4 | 0.0 | 1.9 |
| Add | 59 | 1.2 | 0.2 | 5.9 | -4.7 | 1.9 | 1.4 | 3.8 | -1.8 |
| Gemm | 2 | 1.2 | 0.2 | 1.1 | 0.1 | 0.4 | 0.3 | 0.4 | 0.0 |
| Concat | 90 | 0.7 | 0.1 | 0.7 | 0.0 | 0.8 | 0.6 | 0.6 | 0.2 |
| Sigmoid | 8 | 0.6 | 0.1 | 0.6 | -0.0 | 0.5 | 0.4 | 0.2 | 0.3 |
| ReduceMean | 18 | 0.5 | 0.1 | 1.7 | -1.2 | 0.7 | 0.5 | 0.6 | 0.1 |
| Slice | 37 | 0.3 | 0.1 | 0.8 | -0.5 | 0.4 | 0.3 | 0.9 | -0.6 |
| Div | 32 | 0.2 | 0.0 | 0.5 | -0.3 | 0.6 | 0.5 | 0.6 | 0.1 |
| Reshape | 106 | 0.1 | 0.0 | 0.3 | -0.2 | 0.2 | 0.1 | 0.8 | -0.6 |
| (other 29 op types) | 439 | 2.2 |  | 2.1 |  | 3.0 |  | 2.6 |  |

#### Per op type: RF-DETR nano int8

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 103 | 112.9 | 40.8 | 105.1 | 7.8 | 45.2 | 38.5 | 33.2 | 12.0 |
| Softmax | 16 | 47.7 | 17.2 | 8.2 | 39.4 | 12.0 | 10.2 | 2.5 | 9.5 |
| MatMul | 28 | 44.9 | 16.2 | 42.3 | 2.6 | 15.5 | 13.2 | 11.5 | 4.1 |
| Erf | 12 | 30.0 | 10.8 | 17.1 | 12.9 | 9.9 | 8.4 | 5.2 | 4.7 |
| ConvInteger | 9 | 15.5 | 5.6 | 9.4 | 6.1 | 8.2 | 7.0 | 4.4 | 3.9 |
| LayerNormalization | 36 | 12.0 | 4.3 | 42.3 | -30.3 | 6.3 | 5.4 | 10.0 | -3.7 |
| Transpose | 84 | 2.9 | 1.0 | 4.2 | -1.3 | 5.5 | 4.7 | 3.7 | 1.8 |
| Mul | 111 | 1.8 | 0.6 | 2.4 | -0.6 | 3.7 | 3.1 | 2.2 | 1.5 |
| GridSample | 2 | 1.5 | 0.5 | 0.7 | 0.7 | 0.7 | 0.6 | 0.5 | 0.2 |
| _session_bookkeeping | 0 | 1.2 | 0.4 | 0.0 | 1.2 | 2.2 | 1.8 | 0.0 | 2.2 |
| Add | 60 | 1.2 | 0.4 | 1.6 | -0.4 | 2.5 | 2.2 | 1.5 | 1.1 |
| Concat | 90 | 0.7 | 0.3 | 0.7 | -0.0 | 0.9 | 0.7 | 0.7 | 0.1 |
| DynamicQuantizeLinear | 9 | 0.7 | 0.2 | 1.7 | -1.0 | 1.0 | 0.9 | 1.1 | -0.0 |
| Sigmoid | 8 | 0.6 | 0.2 | 0.6 | 0.0 | 0.6 | 0.5 | 0.2 | 0.4 |
| ReduceMean | 18 | 0.5 | 0.2 | 1.6 | -1.2 | 0.7 | 0.6 | 0.7 | -0.0 |
| Slice | 37 | 0.3 | 0.1 | 0.8 | -0.5 | 0.4 | 0.3 | 1.0 | -0.6 |
| Div | 32 | 0.2 | 0.1 | 0.5 | -0.3 | 0.6 | 0.5 | 0.6 | -0.1 |
| Reshape | 106 | 0.1 | 0.0 | 0.4 | -0.2 | 0.2 | 0.2 | 0.9 | -0.7 |
| (other 29 op types) | 448 | 2.3 |  | 2.2 |  | 3.0 |  | 3.3 |  |

#### Per op type: PP-OCRv6 det

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 122 | 1269.4 | 89.9 | 1260.7 | 8.7 | 295.6 | 91.7 | 360.3 | -64.6 |
| Erf | 13 | 38.8 | 2.7 | 49.9 | -11.1 | 10.0 | 3.1 | 14.3 | -4.3 |
| ConvTranspose | 2 | 30.1 | 2.1 | 16.8 | 13.3 | 8.8 | 2.7 | 6.5 | 2.3 |
| MaxPool | 1 | 5.9 | 0.4 | 3.2 | 2.7 | 2.1 | 0.6 | 0.8 | 1.2 |
| Resize | 6 | 5.0 | 0.4 | 2.3 | 2.7 | 2.6 | 0.8 | 2.5 | 0.1 |
| Add | 9 | 2.5 | 0.2 | 3.1 | -0.6 | 1.7 | 0.5 | 1.5 | 0.2 |
| Concat | 2 | 1.8 | 0.1 | 1.8 | -0.0 | 1.9 | 0.6 | 1.1 | 0.8 |
| ReduceMean | 5 | 1.8 | 0.1 | 1.0 | 0.8 | 0.6 | 0.2 | 0.3 | 0.3 |
| Relu | 1 | 0.8 | 0.1 | 1.1 | -0.3 | 0.4 | 0.1 | 0.3 | 0.1 |
| Mul | 5 | 0.7 | 0.0 | 1.0 | -0.3 | 0.8 | 0.2 | 0.4 | 0.3 |
| _session_bookkeeping | 0 | 0.5 | 0.0 | 0.0 | 0.5 | 0.7 | 0.2 | 0.0 | 0.7 |
| (other 1 op types) | 1 | 0.3 |  | 0.2 |  | 0.2 |  | 0.1 |  |

#### Per op type: PP-OCRv5 det

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 62 | 100.5 | 82.1 | 105.0 | -4.5 | 33.4 | 62.1 | 33.7 | -0.3 |
| Mul | 62 | 5.1 | 4.1 | 7.0 | -1.9 | 5.4 | 10.0 | 3.9 | 1.5 |
| ConvTranspose | 2 | 4.7 | 3.8 | 3.4 | 1.2 | 3.2 | 5.9 | 1.7 | 1.5 |
| Add | 65 | 4.4 | 3.6 | 5.5 | -1.2 | 5.3 | 9.8 | 3.0 | 2.3 |
| HardSwish | 24 | 2.7 | 2.2 | 0.0 | 2.7 | 2.2 | 4.1 | 0.0 | 2.2 |
| Resize | 6 | 1.8 | 1.5 | 0.9 | 1.0 | 1.2 | 2.3 | 0.9 | 0.3 |
| GlobalAveragePool | 10 | 1.1 | 0.9 | 1.3 | -0.2 | 0.8 | 1.4 | 0.4 | 0.3 |
| _session_bookkeeping | 0 | 0.3 | 0.3 | 0.0 | 0.3 | 0.7 | 1.3 | 0.0 | 0.7 |
| HardSigmoid | 0 | 0.0 | 0.0 | 1.8 | -1.8 | 0.0 | 0.0 | 1.0 | -1.0 |
| (other 4 op types) | 4 | 1.1 |  | 1.1 |  | 0.8 |  | 0.7 |  |

#### Per op type: PP-OCRv5 rec deva

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 21.9 | 82.0 | 28.0 | -6.1 | 10.6 | 53.3 | 10.1 | 0.5 |
| Mul | 60 | 1.5 | 5.5 | 2.6 | -1.1 | 2.9 | 14.6 | 2.3 | 0.6 |
| Add | 63 | 1.1 | 4.1 | 1.5 | -0.4 | 2.8 | 14.1 | 1.7 | 1.1 |
| HardSwish | 28 | 1.0 | 3.8 | 0.0 | 1.0 | 1.6 | 8.0 | 0.0 | 1.6 |
| MatMul | 13 | 0.4 | 1.6 | 0.4 | 0.0 | 0.6 | 3.0 | 0.3 | 0.3 |
| HardSigmoid | 0 | 0.0 | 0.0 | 0.7 | -0.7 | 0.0 | 0.0 | 0.6 | -0.6 |
| (other 16 op types) | 53 | 0.6 |  | 0.5 |  | 1.0 |  | 0.7 |  |

#### Per op type: STT int8

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 146 | 361.3 | 44.0 | 352.8 | 8.6 | 112.5 | 41.6 | 94.0 | 18.5 |
| Conv | 8 | 296.5 | 36.1 | 270.2 | 26.3 | 78.8 | 29.2 | 73.2 | 5.6 |
| Erf | 32 | 49.9 | 6.1 | 39.5 | 10.4 | 17.4 | 6.5 | 11.1 | 6.3 |
| MatMul | 48 | 34.0 | 4.1 | 32.4 | 1.7 | 15.6 | 5.8 | 9.0 | 6.6 |
| Softmax | 24 | 33.7 | 4.1 | 6.1 | 27.7 | 10.3 | 3.8 | 1.8 | 8.5 |
| LayerNormalization | 57 | 30.6 | 3.7 | 45.7 | -15.1 | 12.3 | 4.5 | 10.5 | 1.7 |
| Transpose | 113 | 9.3 | 1.1 | 4.5 | 4.8 | 10.8 | 4.0 | 3.6 | 7.1 |
| Cast | 62 | 1.7 | 0.2 | 0.1 | 1.6 | 2.3 | 0.8 | 0.2 | 2.1 |
| _session_bookkeeping | 0 | 1.6 | 0.2 | 0.0 | 1.6 | 3.0 | 1.1 | 0.0 | 3.0 |
| Add | 49 | 1.3 | 0.2 | 3.1 | -1.8 | 3.2 | 1.2 | 2.0 | 1.1 |
| Mul | 48 | 0.7 | 0.1 | 2.6 | -1.8 | 2.2 | 0.8 | 2.0 | 0.2 |
| Slice | 193 | 0.2 | 0.0 | 0.7 | -0.5 | 0.6 | 0.2 | 1.8 | -1.2 |
| Concat | 96 | 0.1 | 0.0 | 0.3 | -0.2 | 0.3 | 0.1 | 0.9 | -0.7 |
| Reshape | 96 | 0.1 | 0.0 | 0.3 | -0.2 | 0.1 | 0.0 | 0.8 | -0.7 |
| Shape | 120 | 0.0 | 0.0 | 0.3 | -0.3 | 0.1 | 0.0 | 1.0 | -0.9 |
| Div | 24 | 0.0 | 0.0 | 1.8 | -1.7 | 0.1 | 0.0 | 0.8 | -0.8 |
| Sub | 0 | 0.0 | 0.0 | 2.0 | -2.0 | 0.0 | 0.0 | 0.8 | -0.8 |
| DynamicQuantizeLinear | 0 | 0.0 | 0.0 | 1.2 | -1.2 | 0.0 | 0.0 | 0.8 | -0.8 |
| Pow | 0 | 0.0 | 0.0 | 1.2 | -1.2 | 0.0 | 0.0 | 0.7 | -0.7 |
| ReduceMean | 0 | 0.0 | 0.0 | 23.4 | -23.4 | 0.0 | 0.0 | 5.6 | -5.6 |
| (other 3 op types) | 73 | 0.0 |  | 0.3 |  | 0.1 |  | 0.9 |  |

Gate x <= 1.0: FAIL: yunet 1T x1.03, minifasnet default x1.88, rtmpose 1T x1.13, rtmpose default x1.90, rfdetr_nano default x1.02, rfdetr_nano_int8 1T x1.13, rfdetr_nano_int8 default x1.48, ppocr_v5_det default x1.15, ppocr_v5_rec_deva default x1.31, stt_int8 1T x1.05, stt_int8 default x1.11

## Full M2, pass 2 (repeat)


- Date: 2026-12-12T21:09
- turbonnx: release build
- Measured code: 05cc033 plus uncommitted changes to CONTRIBUTING.md, Cargo.lock, crates/turbonnx-cli/Cargo.toml, crates/turbonnx-cli/tests/cli.rs, crates/turbonnx-core/Cargo.toml, crates/turbonnx-cpu/Cargo.toml, crates/turbonnx-llm/Cargo.toml, crates/turbonnx-llm/tests/fetch.rs, crates/turbonnx-onnx/Cargo.toml, docs/superpowers/plans/2026-12-08-turbonnx-g1-arm-speed.md, docs/superpowers/specs/2026-12-08-g1-arm-speed-design.md
- turbonnx isa (TURBONNX_ISA unset, turbonnx processes only): detected: i8mm (neon dotprod i8mm; unused: bf16 fp16); effective: i8mm
- ORT: 1.32.0, CPUExecutionProvider
- Modes: 1T = RAYON_NUM_THREADS=1 / intra_op_num_threads=1; default = both runtimes' default threads
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Inputs: each fixture's test_data_set_0; method as in tools/o2_compare.py's docstring

### Summary (median ms; x = turbonnx / ORT)

Both totals unprofiled, interleaved in 7 rounds per model and thread mode.

| model | tnx 1T | ORT 1T | x | tnx default | ORT default | x | load avg (start / end) |
|---|---|---|---|---|---|---|---|
| YuNet | 19.0 | 18.8 | 1.01 | 7.3 | 10.6 | 0.69 | 2.6 / 2.8 |
| AuraFace | 322.6 | 388.3 | 0.83 | 82.7 | 115.9 | 0.71 | 2.8 / 3.7 (over) |
| MiniFASNet v2 | 2.1 | 2.3 | 0.94 | 2.3 | 1.0 | 2.16 | 2.9 / 2.9 |
| RTMPose-t | 19.1 | 16.9 | 1.13 | 10.0 | 5.8 | 1.73 | 2.9 / 2.9 |
| RF-DETR nano fp32 | 518.1 | 531.1 | 0.98 | 117.1 | 124.9 | 0.94 | 2.9 / 3.1 (over) |
| RF-DETR nano int8 | 282.3 | 243.5 | 1.16 | 74.3 | 63.1 | 1.18 | 2.7 / 3.3 (over) |
| PP-OCRv6 det | 1154.7 | 1325.6 | 0.87 | 244.0 | 359.1 | 0.68 | 2.8 / 3.6 (over) |
| PP-OCRv5 det | 116.7 | 125.1 | 0.93 | 38.9 | 42.8 | 0.91 | 2.9 / 2.8 |
| PP-OCRv5 rec deva | 25.4 | 33.2 | 0.76 | 12.1 | 11.0 | 1.10 | 2.9 / 3.4 (over) |
| STT int8 | 833.1 | 784.5 | 1.06 | 189.0 | 189.1 | 1.00 | 2.9 / 3.3 (over) |

### Against the 1.0x target (gap = turbonnx ms - ORT ms; negative is faster)

| model | x 1T | gap 1T ms | <= 1.10 1T | <= 1.0 1T | x default | gap default ms | <= 1.10 default | <= 1.0 default |
|---|---|---|---|---|---|---|---|---|
| YuNet | 1.01 | 0.2 | yes | no | 0.69 | -3.3 | yes | yes |
| AuraFace | 0.83 | -65.6 | yes | yes | 0.71 | -33.3 | yes | yes |
| MiniFASNet v2 | 0.94 | -0.1 | yes | yes | 2.16 | 1.2 | **no** | no |
| RTMPose-t | 1.13 | 2.2 | **no** | no | 1.73 | 4.2 | **no** | no |
| RF-DETR nano fp32 | 0.98 | -13.0 | yes | yes | 0.94 | -7.8 | yes | yes |
| RF-DETR nano int8 | 1.16 | 38.8 | **no** | no | 1.18 | 11.2 | **no** | no |
| PP-OCRv6 det | 0.87 | -170.9 | yes | yes | 0.68 | -115.0 | yes | yes |
| PP-OCRv5 det | 0.93 | -8.5 | yes | yes | 0.91 | -3.9 | yes | yes |
| PP-OCRv5 rec deva | 0.76 | -7.8 | yes | yes | 1.10 | 1.1 | yes | no |
| STT int8 | 1.06 | 48.6 | yes | no | 1.00 | -0.2 | yes | yes |

### Peak RSS (MiB)

| model | model file | tnx after load | tnx load + 1 run | tnx after all runs | ORT raw | Python baseline | ORT net | 1 run / ORT net | <= 1.2x | <= 1.0x | load bar (1.3x file + 30) | load ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 0.2 | 6 | 45 | 49 | 96 | 72 | 24 | 1.86 | **no** | no | 30 | yes |
| AuraFace | 248.6 | 334 | 356 | 357 | 442 | 62 | 379 | 0.94 | yes | yes | 353 | yes |
| MiniFASNet v2 | 1.7 | 8 | 11 | 12 | 77 | 62 | 14 | 0.76 | yes | yes | 32 | yes |
| RTMPose-t | 12.7 | 20 | 32 | 34 | 93 | 64 | 30 | 1.09 | yes | no | 47 | yes |
| RF-DETR nano fp32 | 103.1 | 125 | 148 | 152 | 267 | 66 | 201 | 0.74 | yes | yes | 164 | yes |
| RF-DETR nano int8 | 27.5 | 50 | 71 | 74 | 154 | 68 | 87 | 0.81 | yes | yes | 66 | yes |
| PP-OCRv6 det | 59.2 | 69 | 262 | 280 | 334 | 72 | 262 | 1.00 | yes | yes | 107 | yes |
| PP-OCRv5 det | 4.6 | 12 | 84 | 89 | 153 | 72 | 81 | 1.03 | yes | no | 36 | yes |
| PP-OCRv5 rec deva | 7.6 | 16 | 22 | 23 | 92 | 63 | 29 | 0.77 | yes | yes | 40 | yes |
| STT int8 | 348.4 | 394 | 479 | 483 | 680 | 63 | 618 | 0.78 | yes | yes | 483 | yes |

turbonnx after load and load + 1 run: median of 3 fresh `bench --warmup 0 --iters 1` processes at default threads. After all runs: the default-thread profiled bench process (warm-ups plus timed runs). The model file stands in for the weight bytes.

### Load per model (`uptime` before and after)

- YuNet: load averages: 2.65 3.64 4.44 → load averages: 2.75 3.64 4.43 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- AuraFace: load averages: 2.75 3.64 4.43 → load averages: 3.70 3.70 4.40 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- MiniFASNet v2: load averages: 2.88 3.64 4.24 → load averages: 2.88 3.64 4.24 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- RTMPose-t: load averages: 2.89 3.63 4.24 → load averages: 2.89 3.63 4.24 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- RF-DETR nano fp32: load averages: 2.89 3.63 4.24 → load averages: 3.10 3.58 4.19 (timed runs tnx/ORT: 1T 7/7, default 7/7)
- RF-DETR nano int8: load averages: 2.72 3.47 4.14 → load averages: 3.26 3.52 4.14 (timed runs tnx/ORT: 1T 7/7, default 7/7)
- PP-OCRv6 det: load averages: 2.84 3.42 4.09 → load averages: 3.59 3.45 4.05 (timed runs tnx/ORT: 1T 7/7, default 7/7)
- PP-OCRv5 det: load averages: 2.89 3.29 3.95 → load averages: 2.84 3.26 3.94 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- PP-OCRv5 rec deva: load averages: 2.85 3.26 3.93 → load averages: 3.43 3.37 3.96 (timed runs tnx/ORT: 1T 21/21, default 21/21)
- STT int8: load averages: 2.88 3.25 3.91 → load averages: 3.28 3.28 3.88 (timed runs tnx/ORT: 1T 7/7, default 7/7)

Per-op tables: from the profiled runs (both sides), not the totals above.


#### Per op type: YuNet

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 53 | 17.8 | 91.1 | 17.8 | -0.1 | 6.2 | 84.6 | 9.1 | -2.9 |
| MaxPool | 4 | 1.3 | 6.5 | 1.0 | 0.3 | 0.6 | 8.1 | 0.3 | 0.3 |
| (other 6 op types) | 34 | 0.5 |  | 0.3 |  | 0.5 |  | 0.5 |  |

#### Per op type: AuraFace

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 103 | 320.5 | 99.2 | 388.7 | -68.2 | 90.3 | 96.5 | 119.5 | -29.3 |
| Gemm | 1 | 1.6 | 0.5 | 1.6 | -0.1 | 0.5 | 0.6 | 0.7 | -0.2 |
| BatchNormalization | 51 | 0.9 | 0.3 | 0.8 | 0.1 | 2.3 | 2.4 | 1.1 | 1.2 |
| _session_bookkeeping | 0 | 0.3 | 0.1 | 0.0 | 0.3 | 0.6 | 0.6 | 0.0 | 0.6 |
| PRelu | 0 | 0.0 | 0.0 | 1.0 | -1.0 | 0.0 | 0.0 | 1.1 | -1.1 |
| (other 1 op types) | 1 | 0.0 |  | 0.0 |  | 0.0 |  | 0.0 |  |

#### Per op type: MiniFASNet v2

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 49 | 2.1 | 98.1 | 2.2 | -0.1 | 2.2 | 95.0 | 1.2 | 0.9 |
| (other 5 op types) | 4 | 0.0 |  | 0.2 |  | 0.1 |  | 0.4 |  |

#### Per op type: RTMPose-t

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 18.3 | 95.7 | 14.5 | 3.8 | 6.9 | 88.8 | 4.6 | 2.3 |
| Sigmoid | 1 | 0.0 | 0.1 | 1.5 | -1.5 | 0.0 | 0.5 | 0.7 | -0.7 |
| (other 19 op types) | 58 | 0.8 |  | 0.8 |  | 0.9 |  | 0.7 |  |

#### Per op type: RF-DETR nano fp32

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMul | 129 | 424.1 | 82.7 | 406.2 | 17.9 | 86.2 | 69.9 | 89.3 | -3.1 |
| Erf | 12 | 29.4 | 5.7 | 19.6 | 9.8 | 6.1 | 4.9 | 4.1 | 1.9 |
| Conv | 9 | 23.2 | 4.5 | 29.8 | -6.6 | 6.3 | 5.1 | 7.4 | -1.1 |
| LayerNormalization | 36 | 12.0 | 2.3 | 42.5 | -30.5 | 5.4 | 4.4 | 9.0 | -3.6 |
| Softmax | 16 | 9.8 | 1.9 | 8.2 | 1.5 | 2.2 | 1.8 | 1.9 | 0.2 |
| Transpose | 84 | 2.6 | 0.5 | 4.1 | -1.5 | 3.8 | 3.1 | 2.9 | 0.9 |
| GridSample | 2 | 1.6 | 0.3 | 0.7 | 0.9 | 0.7 | 0.5 | 0.5 | 0.2 |
| Mul | 93 | 1.5 | 0.3 | 2.2 | -0.7 | 2.3 | 1.9 | 1.6 | 0.7 |
| Add | 59 | 1.2 | 0.2 | 5.6 | -4.5 | 1.8 | 1.5 | 3.4 | -1.7 |
| Gemm | 2 | 1.2 | 0.2 | 1.1 | 0.1 | 0.5 | 0.4 | 0.3 | 0.2 |
| _session_bookkeeping | 0 | 1.0 | 0.2 | 0.0 | 1.0 | 1.9 | 1.5 | 0.0 | 1.9 |
| Concat | 90 | 0.7 | 0.1 | 0.6 | 0.1 | 0.8 | 0.7 | 0.6 | 0.2 |
| Sigmoid | 8 | 0.6 | 0.1 | 0.6 | -0.0 | 0.5 | 0.4 | 0.2 | 0.3 |
| ReduceMean | 18 | 0.5 | 0.1 | 1.6 | -1.2 | 0.6 | 0.5 | 0.6 | 0.0 |
| Slice | 37 | 0.3 | 0.1 | 0.8 | -0.5 | 0.4 | 0.3 | 0.9 | -0.5 |
| Div | 32 | 0.2 | 0.0 | 0.5 | -0.3 | 0.6 | 0.5 | 0.6 | 0.1 |
| Reshape | 106 | 0.1 | 0.0 | 0.3 | -0.2 | 0.2 | 0.2 | 0.8 | -0.6 |
| (other 29 op types) | 439 | 2.2 |  | 2.1 |  | 2.8 |  | 2.6 |  |

#### Per op type: RF-DETR nano int8

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 103 | 115.9 | 41.0 | 105.6 | 10.3 | 25.6 | 33.6 | 25.2 | 0.4 |
| Softmax | 16 | 48.3 | 17.1 | 8.3 | 40.0 | 7.6 | 9.9 | 1.9 | 5.7 |
| MatMul | 28 | 45.2 | 16.0 | 41.9 | 3.3 | 8.2 | 10.8 | 9.3 | -1.1 |
| Erf | 12 | 30.3 | 10.7 | 17.2 | 13.1 | 6.1 | 8.0 | 3.6 | 2.5 |
| ConvInteger | 9 | 15.7 | 5.5 | 9.6 | 6.1 | 6.3 | 8.3 | 3.8 | 2.5 |
| LayerNormalization | 36 | 12.2 | 4.3 | 42.6 | -30.4 | 5.1 | 6.7 | 9.1 | -3.9 |
| Transpose | 84 | 2.7 | 1.0 | 4.1 | -1.4 | 3.3 | 4.3 | 3.0 | 0.3 |
| Mul | 111 | 1.6 | 0.6 | 2.4 | -0.8 | 2.4 | 3.2 | 1.8 | 0.6 |
| GridSample | 2 | 1.5 | 0.5 | 0.7 | 0.8 | 0.6 | 0.8 | 0.5 | 0.1 |
| _session_bookkeeping | 0 | 1.3 | 0.5 | 0.0 | 1.3 | 1.7 | 2.3 | 0.0 | 1.7 |
| Add | 60 | 1.3 | 0.5 | 1.6 | -0.3 | 1.6 | 2.1 | 1.3 | 0.3 |
| Concat | 90 | 0.7 | 0.3 | 0.6 | 0.1 | 0.9 | 1.1 | 0.6 | 0.2 |
| DynamicQuantizeLinear | 9 | 0.7 | 0.2 | 1.7 | -1.0 | 0.8 | 1.1 | 0.8 | -0.0 |
| Sigmoid | 8 | 0.6 | 0.2 | 0.6 | 0.0 | 0.5 | 0.7 | 0.2 | 0.3 |
| ReduceMean | 18 | 0.5 | 0.2 | 1.7 | -1.2 | 0.6 | 0.8 | 0.6 | 0.0 |
| Slice | 37 | 0.3 | 0.1 | 0.8 | -0.5 | 0.3 | 0.4 | 0.9 | -0.6 |
| Div | 32 | 0.2 | 0.1 | 0.5 | -0.3 | 0.6 | 0.8 | 0.6 | 0.1 |
| Reshape | 106 | 0.1 | 0.0 | 0.3 | -0.2 | 0.2 | 0.2 | 0.8 | -0.6 |
| (other 29 op types) | 448 | 2.3 |  | 2.2 |  | 2.9 |  | 2.9 |  |

#### Per op type: PP-OCRv6 det

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 122 | 1066.4 | 93.3 | 1223.2 | -156.8 | 213.0 | 90.2 | 333.3 | -120.4 |
| Erf | 13 | 34.8 | 3.0 | 48.8 | -14.0 | 6.3 | 2.7 | 10.1 | -3.8 |
| ConvTranspose | 2 | 19.4 | 1.7 | 16.4 | 3.0 | 7.8 | 3.3 | 5.1 | 2.8 |
| MaxPool | 1 | 5.9 | 0.5 | 3.2 | 2.6 | 1.5 | 0.6 | 0.7 | 0.8 |
| Resize | 6 | 5.0 | 0.4 | 2.3 | 2.6 | 2.1 | 0.9 | 2.3 | -0.3 |
| Add | 9 | 2.5 | 0.2 | 3.0 | -0.5 | 1.3 | 0.5 | 1.4 | -0.1 |
| Concat | 2 | 1.8 | 0.2 | 2.1 | -0.3 | 2.3 | 1.0 | 1.1 | 1.2 |
| ReduceMean | 5 | 1.7 | 0.2 | 1.0 | 0.7 | 0.4 | 0.2 | 0.3 | 0.1 |
| Relu | 1 | 0.7 | 0.1 | 1.1 | -0.3 | 0.3 | 0.1 | 0.3 | 0.0 |
| Mul | 5 | 0.7 | 0.1 | 0.9 | -0.3 | 0.7 | 0.3 | 0.4 | 0.3 |
| (other 2 op types) | 1 | 0.6 |  | 0.2 |  | 0.4 |  | 0.1 |  |

#### Per op type: PP-OCRv5 det

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 62 | 97.2 | 83.5 | 104.1 | -6.9 | 24.9 | 63.0 | 33.0 | -8.2 |
| Add | 65 | 4.4 | 3.8 | 5.4 | -1.0 | 3.5 | 8.9 | 2.7 | 0.8 |
| ConvTranspose | 2 | 4.2 | 3.6 | 3.3 | 0.9 | 2.6 | 6.7 | 1.4 | 1.2 |
| Mul | 62 | 3.7 | 3.2 | 6.9 | -3.2 | 3.7 | 9.4 | 3.4 | 0.3 |
| HardSwish | 24 | 2.7 | 2.3 | 0.0 | 2.7 | 1.6 | 3.9 | 0.0 | 1.6 |
| Resize | 6 | 1.9 | 1.6 | 0.9 | 1.0 | 1.0 | 2.6 | 0.9 | 0.2 |
| GlobalAveragePool | 10 | 1.1 | 1.0 | 1.3 | -0.2 | 0.5 | 1.3 | 0.4 | 0.1 |
| HardSigmoid | 0 | 0.0 | 0.0 | 1.8 | -1.8 | 0.0 | 0.0 | 0.8 | -0.8 |
| (other 5 op types) | 4 | 1.3 |  | 1.1 |  | 1.2 |  | 0.7 |  |

#### Per op type: PP-OCRv5 rec deva

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 21.2 | 83.8 | 27.3 | -6.2 | 6.4 | 53.1 | 8.1 | -1.7 |
| Mul | 60 | 1.1 | 4.3 | 2.5 | -1.4 | 1.8 | 15.2 | 1.8 | 0.0 |
| Add | 63 | 1.1 | 4.2 | 1.5 | -0.4 | 1.5 | 12.1 | 1.5 | -0.0 |
| HardSwish | 28 | 1.0 | 4.0 | 0.0 | 1.0 | 0.9 | 7.5 | 0.0 | 0.9 |
| MatMul | 13 | 0.4 | 1.6 | 0.4 | 0.0 | 0.6 | 5.1 | 0.3 | 0.4 |
| HardSigmoid | 0 | 0.0 | 0.0 | 0.7 | -0.7 | 0.0 | 0.0 | 0.5 | -0.5 |
| (other 16 op types) | 53 | 0.5 |  | 0.5 |  | 0.7 |  | 0.6 |  |

#### Per op type: STT int8

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 146 | 362.4 | 44.3 | 352.4 | 10.0 | 72.2 | 39.0 | 82.3 | -10.1 |
| Conv | 8 | 291.0 | 35.6 | 263.6 | 27.3 | 58.1 | 31.4 | 62.3 | -4.2 |
| Erf | 32 | 50.2 | 6.1 | 39.5 | 10.7 | 11.5 | 6.2 | 8.5 | 3.0 |
| Softmax | 24 | 33.9 | 4.2 | 6.1 | 27.9 | 7.2 | 3.9 | 1.6 | 5.6 |
| MatMul | 48 | 33.8 | 4.1 | 32.3 | 1.4 | 8.5 | 4.6 | 8.3 | 0.2 |
| LayerNormalization | 57 | 30.7 | 3.8 | 45.9 | -15.2 | 10.8 | 5.9 | 10.0 | 0.8 |
| Transpose | 113 | 8.6 | 1.0 | 4.3 | 4.3 | 7.6 | 4.1 | 3.0 | 4.6 |
| Cast | 62 | 1.7 | 0.2 | 0.1 | 1.6 | 2.0 | 1.1 | 0.2 | 1.9 |
| _session_bookkeeping | 0 | 1.4 | 0.2 | 0.0 | 1.4 | 2.3 | 1.2 | 0.0 | 2.3 |
| Add | 49 | 1.2 | 0.1 | 3.0 | -1.8 | 1.9 | 1.0 | 1.7 | 0.2 |
| Mul | 48 | 0.7 | 0.1 | 2.5 | -1.8 | 1.6 | 0.9 | 1.9 | -0.3 |
| Slice | 193 | 0.2 | 0.0 | 0.6 | -0.4 | 0.4 | 0.2 | 1.5 | -1.1 |
| Concat | 96 | 0.1 | 0.0 | 0.3 | -0.2 | 0.2 | 0.1 | 0.7 | -0.5 |
| Reshape | 96 | 0.1 | 0.0 | 0.3 | -0.2 | 0.1 | 0.1 | 0.7 | -0.6 |
| Shape | 120 | 0.0 | 0.0 | 0.3 | -0.2 | 0.1 | 0.0 | 0.8 | -0.8 |
| Div | 24 | 0.0 | 0.0 | 1.7 | -1.6 | 0.0 | 0.0 | 0.8 | -0.7 |
| Pow | 0 | 0.0 | 0.0 | 1.2 | -1.2 | 0.0 | 0.0 | 0.6 | -0.6 |
| ReduceMean | 0 | 0.0 | 0.0 | 22.8 | -22.8 | 0.0 | 0.0 | 5.1 | -5.1 |
| Sub | 0 | 0.0 | 0.0 | 2.0 | -2.0 | 0.0 | 0.0 | 0.7 | -0.7 |
| DynamicQuantizeLinear | 0 | 0.0 | 0.0 | 1.2 | -1.2 | 0.0 | 0.0 | 0.7 | -0.7 |
| (other 3 op types) | 73 | 0.0 |  | 0.3 |  | 0.0 |  | 0.8 |  |

Gate x <= 1.0: FAIL: yunet 1T x1.01, minifasnet default x2.16, rtmpose 1T x1.13, rtmpose default x1.73, rfdetr_nano_int8 1T x1.16, rfdetr_nano_int8 default x1.18, ppocr_v5_rec_deva default x1.10, stt_int8 1T x1.06

## N1-2T, pass 1


- Date: 2026-12-12T20:59
- turbonnx: release build
- Measured code: 05cc033 plus uncommitted changes to CONTRIBUTING.md, Cargo.lock, crates/turbonnx-cli/Cargo.toml, crates/turbonnx-cli/tests/cli.rs, crates/turbonnx-core/Cargo.toml, crates/turbonnx-cpu/Cargo.toml, crates/turbonnx-llm/Cargo.toml, crates/turbonnx-llm/tests/fetch.rs, crates/turbonnx-onnx/Cargo.toml, docs/superpowers/plans/2026-12-08-turbonnx-g1-arm-speed.md, docs/superpowers/specs/2026-12-08-g1-arm-speed-design.md
- turbonnx isa (TURBONNX_ISA=dotprod, turbonnx processes only): detected: i8mm (neon dotprod i8mm; unused: bf16 fp16); effective: dotprod
- ORT: 1.32.0, CPUExecutionProvider
- Modes: 2T = RAYON_NUM_THREADS=2 / intra_op_num_threads=2
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Inputs: each fixture's test_data_set_0; method as in tools/o2_compare.py's docstring
- Int8 rows (ORT keeps SMMLA: pessimistic): ORT can't be masked, so it runs SMMLA while turbonnx runs at dotprod

### Summary (median ms; x = turbonnx / ORT)

Both totals unprofiled, interleaved in 7 rounds per model and thread mode.

| model | tnx 2T | ORT 2T | x | load avg (start / end) |
|---|---|---|---|---|
| YuNet | 10.4 | 11.2 | 0.94 | 3.0 / 3.0 |
| AuraFace | 170.9 | 221.6 | 0.77 | 3.0 / 3.1 (over) |
| MiniFASNet v2 | 1.4 | 1.6 | 0.84 | 2.8 / 2.8 |
| RTMPose-t | 10.7 | 9.9 | 1.09 | 2.8 / 2.9 |
| RF-DETR nano fp32 | 270.9 | 279.0 | 0.97 | 2.9 / 3.2 (over) |
| RF-DETR nano int8 (ORT keeps SMMLA: pessimistic) | 150.5 | 129.3 | 1.16 | 2.7 / 2.9 |
| PP-OCRv6 det | 598.4 | 713.6 | 0.84 | 2.9 / 3.7 (over) |
| PP-OCRv5 det | 63.2 | 74.5 | 0.85 | 2.9 / 2.9 |
| PP-OCRv5 rec deva | 13.9 | 18.4 | 0.76 | 2.8 / 2.8 |
| STT int8 (ORT keeps SMMLA: pessimistic) | 437.2 | 403.8 | 1.08 | 2.8 / 3.2 (over) |

### Against the 1.0x target (gap = turbonnx ms - ORT ms; negative is faster)

| model | x 2T | gap 2T ms | <= 1.10 2T | <= 1.0 2T |
|---|---|---|---|---|
| YuNet | 0.94 | -0.7 | yes | yes |
| AuraFace | 0.77 | -50.6 | yes | yes |
| MiniFASNet v2 | 0.84 | -0.3 | yes | yes |
| RTMPose-t | 1.09 | 0.9 | yes | no |
| RF-DETR nano fp32 | 0.97 | -8.1 | yes | yes |
| RF-DETR nano int8 (ORT keeps SMMLA: pessimistic) | 1.16 | 21.2 | **no** | no |
| PP-OCRv6 det | 0.84 | -115.1 | yes | yes |
| PP-OCRv5 det | 0.85 | -11.3 | yes | yes |
| PP-OCRv5 rec deva | 0.76 | -4.5 | yes | yes |
| STT int8 (ORT keeps SMMLA: pessimistic) | 1.08 | 33.4 | yes | no |

### Peak RSS (MiB)

| model | model file | tnx after load | tnx load + 1 run | tnx after all runs | ORT raw | Python baseline | ORT net | 1 run / ORT net | <= 1.2x | <= 1.0x | load bar (1.3x file + 30) | load ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 0.2 | 6 | 45 | 38 | 96 | 72 | 24 | 1.87 | **no** | no | 30 | yes |
| AuraFace | 248.6 | 332 | 355 | 352 | 441 | 63 | 378 | 0.94 | yes | yes | 353 | yes |
| MiniFASNet v2 | 1.7 | 8 | 11 | 11 | 76 | 63 | 14 | 0.81 | yes | yes | 32 | yes |
| RTMPose-t | 12.7 | 20 | 33 | 32 | 94 | 64 | 30 | 1.08 | yes | no | 47 | yes |
| RF-DETR nano fp32 | 103.1 | 122 | 148 | 147 | 233 | 68 | 165 | 0.90 | yes | yes | 164 | yes |
| RF-DETR nano int8 | 27.5 | 54 | 76 | 70 | 151 | 68 | 84 | 0.91 | yes | yes | 66 | yes |
| PP-OCRv6 det | 59.2 | 69 | 262 | 259 | 329 | 72 | 257 | 1.02 | yes | no | 107 | yes |
| PP-OCRv5 det | 4.6 | 12 | 85 | 74 | 152 | 72 | 80 | 1.06 | yes | no | 36 | yes |
| PP-OCRv5 rec deva | 7.6 | 16 | 22 | 21 | 96 | 63 | 33 | 0.66 | yes | yes | 40 | yes |
| STT int8 | 348.4 | 400 | 484 | 451 | 685 | 63 | 622 | 0.78 | yes | yes | 483 | yes |

turbonnx after load and load + 1 run: median of 3 fresh `bench --warmup 0 --iters 1` processes at default threads. After all runs: the 2T-thread profiled bench process (warm-ups plus timed runs). The model file stands in for the weight bytes.

### Load per model (`uptime` before and after)

- YuNet: load averages: 2.98 4.88 5.24 → load averages: 2.98 4.88 5.24 (timed runs tnx/ORT: 2T 21/21)
- AuraFace: load averages: 2.98 4.88 5.24 → load averages: 3.14 4.79 5.20 (timed runs tnx/ORT: 2T 21/21)
- MiniFASNet v2: load averages: 2.75 4.59 5.12 → load averages: 2.75 4.59 5.12 (timed runs tnx/ORT: 2T 21/21)
- RTMPose-t: load averages: 2.75 4.59 5.12 → load averages: 2.85 4.58 5.11 (timed runs tnx/ORT: 2T 21/21)
- RF-DETR nano fp32: load averages: 2.85 4.58 5.11 → load averages: 3.25 4.59 5.10 (timed runs tnx/ORT: 2T 7/7)
- RF-DETR nano int8: load averages: 2.74 4.34 5.00 → load averages: 2.93 4.32 4.98 (timed runs tnx/ORT: 2T 7/7)
- PP-OCRv6 det: load averages: 2.93 4.32 4.98 → load averages: 3.69 4.37 4.98 (timed runs tnx/ORT: 2T 7/7)
- PP-OCRv5 det: load averages: 2.91 4.05 4.68 → load averages: 2.91 4.03 4.67 (timed runs tnx/ORT: 2T 21/21)
- PP-OCRv5 rec deva: load averages: 2.85 3.85 4.57 → load averages: 2.85 3.85 4.57 (timed runs tnx/ORT: 2T 21/21)
- STT int8: load averages: 2.85 3.85 4.57 → load averages: 3.20 3.85 4.54 (timed runs tnx/ORT: 2T 7/7)

Per-op tables: from the profiled runs (both sides), not the totals above.


#### Per op type: YuNet

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 53 | 9.5 | 88.8 | 9.7 | -0.2 |
| MaxPool | 4 | 0.8 | 7.1 | 0.5 | 0.2 |
| (other 6 op types) | 34 | 0.4 |  | 0.4 |  |

#### Per op type: AuraFace

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 103 | 168.5 | 98.6 | 219.5 | -50.9 |
| Gemm | 1 | 1.0 | 0.6 | 0.9 | 0.1 |
| BatchNormalization | 51 | 0.9 | 0.6 | 1.0 | -0.0 |
| PRelu | 0 | 0.0 | 0.0 | 1.0 | -1.0 |
| (other 2 op types) | 1 | 0.3 |  | 0.0 |  |

#### Per op type: MiniFASNet v2

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 49 | 1.3 | 96.1 | 1.5 | -0.2 |
| (other 5 op types) | 4 | 0.0 |  | 0.3 |  |

#### Per op type: RTMPose-t

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 38 | 10.9 | 96.0 | 8.5 | 2.4 |
| Sigmoid | 1 | 0.0 | 0.3 | 1.0 | -1.0 |
| (other 19 op types) | 58 | 0.6 |  | 0.7 |  |

#### Per op type: RF-DETR nano fp32

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| MatMul | 129 | 219.7 | 81.1 | 219.5 | 0.2 |
| Erf | 12 | 14.9 | 5.5 | 10.6 | 4.3 |
| Conv | 9 | 12.9 | 4.8 | 17.1 | -4.3 |
| LayerNormalization | 36 | 7.3 | 2.7 | 22.4 | -15.1 |
| Softmax | 16 | 5.1 | 1.9 | 4.5 | 0.6 |
| Transpose | 84 | 2.2 | 0.8 | 3.7 | -1.5 |
| _session_bookkeeping | 0 | 1.2 | 0.4 | 0.0 | 1.2 |
| Mul | 93 | 1.2 | 0.4 | 1.9 | -0.7 |
| GridSample | 2 | 0.9 | 0.3 | 0.6 | 0.2 |
| Add | 59 | 0.8 | 0.3 | 4.4 | -3.6 |
| Concat | 90 | 0.7 | 0.3 | 0.6 | 0.1 |
| Gemm | 2 | 0.6 | 0.2 | 0.6 | 0.0 |
| ReduceMean | 18 | 0.5 | 0.2 | 1.0 | -0.6 |
| Slice | 37 | 0.3 | 0.1 | 0.9 | -0.6 |
| Div | 32 | 0.2 | 0.1 | 0.5 | -0.4 |
| Reshape | 106 | 0.1 | 0.0 | 0.7 | -0.5 |
| (other 30 op types) | 447 | 2.4 |  | 2.8 |  |

#### Per op type: RF-DETR nano int8

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| MatMulInteger | 103 | 62.6 | 41.6 | 54.8 | 7.8 |
| Softmax | 16 | 23.9 | 15.9 | 4.3 | 19.6 |
| MatMul | 28 | 22.1 | 14.7 | 21.6 | 0.6 |
| Erf | 12 | 15.1 | 10.0 | 8.6 | 6.5 |
| ConvInteger | 9 | 9.4 | 6.2 | 6.1 | 3.3 |
| LayerNormalization | 36 | 6.8 | 4.6 | 21.5 | -14.6 |
| Transpose | 84 | 1.8 | 1.2 | 3.5 | -1.7 |
| Mul | 111 | 1.2 | 0.8 | 2.0 | -0.7 |
| _session_bookkeeping | 0 | 1.1 | 0.7 | 0.0 | 1.1 |
| Add | 60 | 0.8 | 0.5 | 1.3 | -0.5 |
| GridSample | 2 | 0.8 | 0.5 | 0.6 | 0.2 |
| Concat | 90 | 0.7 | 0.5 | 0.6 | 0.1 |
| ReduceMean | 18 | 0.5 | 0.3 | 1.0 | -0.5 |
| DynamicQuantizeLinear | 9 | 0.4 | 0.3 | 1.2 | -0.8 |
| Slice | 37 | 0.3 | 0.2 | 0.8 | -0.6 |
| Div | 32 | 0.2 | 0.1 | 0.5 | -0.4 |
| Reshape | 106 | 0.1 | 0.1 | 0.6 | -0.5 |
| (other 30 op types) | 456 | 2.4 |  | 3.0 |  |

#### Per op type: PP-OCRv6 det

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 122 | 558.2 | 92.0 | 641.8 | -83.6 |
| Erf | 13 | 17.8 | 2.9 | 24.7 | -6.9 |
| ConvTranspose | 2 | 12.3 | 2.0 | 9.3 | 3.0 |
| MaxPool | 1 | 3.3 | 0.5 | 1.6 | 1.7 |
| Resize | 6 | 3.1 | 0.5 | 2.3 | 0.8 |
| Concat | 2 | 1.9 | 0.3 | 1.4 | 0.6 |
| Add | 9 | 1.8 | 0.3 | 2.0 | -0.1 |
| ReduceMean | 5 | 1.0 | 0.2 | 0.6 | 0.4 |
| Mul | 5 | 0.9 | 0.1 | 0.6 | 0.3 |
| Relu | 1 | 0.7 | 0.1 | 0.6 | 0.1 |
| (other 2 op types) | 1 | 0.6 |  | 0.1 |  |

#### Per op type: PP-OCRv5 det

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 62 | 50.7 | 80.7 | 59.9 | -9.2 |
| ConvTranspose | 2 | 3.1 | 5.0 | 2.2 | 1.0 |
| Add | 65 | 2.5 | 4.0 | 3.5 | -1.0 |
| Mul | 62 | 2.3 | 3.6 | 4.4 | -2.2 |
| HardSwish | 24 | 1.4 | 2.2 | 0.0 | 1.4 |
| Resize | 6 | 1.1 | 1.8 | 0.9 | 0.3 |
| GlobalAveragePool | 10 | 0.6 | 0.9 | 0.7 | -0.1 |
| HardSigmoid | 0 | 0.0 | 0.0 | 1.1 | -1.1 |
| (other 5 op types) | 4 | 0.9 |  | 0.9 |  |

#### Per op type: PP-OCRv5 rec deva

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 38 | 11.2 | 80.1 | 16.5 | -5.3 |
| Mul | 60 | 0.7 | 5.2 | 1.9 | -1.2 |
| Add | 63 | 0.7 | 4.7 | 1.3 | -0.6 |
| HardSwish | 28 | 0.6 | 4.1 | 0.0 | 0.6 |
| HardSigmoid | 0 | 0.0 | 0.0 | 0.6 | -0.6 |
| (other 17 op types) | 66 | 0.8 |  | 0.9 |  |

#### Per op type: STT int8

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| MatMulInteger | 146 | 194.1 | 44.1 | 180.1 | 14.1 |
| Conv | 8 | 154.9 | 35.2 | 134.2 | 20.8 |
| Erf | 32 | 26.2 | 6.0 | 20.0 | 6.2 |
| MatMul | 48 | 17.5 | 4.0 | 16.9 | 0.6 |
| LayerNormalization | 57 | 17.2 | 3.9 | 23.5 | -6.3 |
| Softmax | 24 | 17.1 | 3.9 | 3.2 | 13.9 |
| Transpose | 113 | 5.7 | 1.3 | 3.9 | 1.8 |
| Cast | 62 | 1.7 | 0.4 | 0.1 | 1.6 |
| _session_bookkeeping | 0 | 1.5 | 0.4 | 0.0 | 1.5 |
| Add | 49 | 1.0 | 0.2 | 2.1 | -1.1 |
| Mul | 48 | 0.7 | 0.2 | 1.9 | -1.2 |
| Slice | 193 | 0.2 | 0.0 | 1.2 | -1.0 |
| Concat | 96 | 0.1 | 0.0 | 0.6 | -0.5 |
| Reshape | 96 | 0.1 | 0.0 | 0.6 | -0.5 |
| Shape | 120 | 0.0 | 0.0 | 0.6 | -0.6 |
| Div | 24 | 0.0 | 0.0 | 1.1 | -1.1 |
| ReduceMean | 0 | 0.0 | 0.0 | 12.0 | -12.0 |
| Sub | 0 | 0.0 | 0.0 | 1.1 | -1.1 |
| Pow | 0 | 0.0 | 0.0 | 0.7 | -0.7 |
| DynamicQuantizeLinear | 0 | 0.0 | 0.0 | 0.9 | -0.9 |
| (other 3 op types) | 73 | 0.0 |  | 0.6 |  |

Gate x <= 1.0: FAIL: rtmpose 2T x1.09, rfdetr_nano_int8 2T x1.16, stt_int8 2T x1.08

## N1-2T, pass 2 (repeat)


- Date: 2026-12-12T21:14
- turbonnx: release build
- Measured code: 05cc033 plus uncommitted changes to CONTRIBUTING.md, Cargo.lock, crates/turbonnx-cli/Cargo.toml, crates/turbonnx-cli/tests/cli.rs, crates/turbonnx-core/Cargo.toml, crates/turbonnx-cpu/Cargo.toml, crates/turbonnx-llm/Cargo.toml, crates/turbonnx-llm/tests/fetch.rs, crates/turbonnx-onnx/Cargo.toml, docs/superpowers/plans/2026-12-08-turbonnx-g1-arm-speed.md, docs/superpowers/specs/2026-12-08-g1-arm-speed-design.md
- turbonnx isa (TURBONNX_ISA=dotprod, turbonnx processes only): detected: i8mm (neon dotprod i8mm; unused: bf16 fp16); effective: dotprod
- ORT: 1.32.0, CPUExecutionProvider
- Modes: 2T = RAYON_NUM_THREADS=2 / intra_op_num_threads=2
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Inputs: each fixture's test_data_set_0; method as in tools/o2_compare.py's docstring
- Int8 rows (ORT keeps SMMLA: pessimistic): ORT can't be masked, so it runs SMMLA while turbonnx runs at dotprod

### Summary (median ms; x = turbonnx / ORT)

Both totals unprofiled, interleaved in 7 rounds per model and thread mode.

| model | tnx 2T | ORT 2T | x | load avg (start / end) |
|---|---|---|---|---|
| YuNet | 10.5 | 11.0 | 0.96 | 2.7 / 2.7 |
| AuraFace | 173.0 | 222.9 | 0.78 | 2.6 / 2.7 |
| MiniFASNet v2 | 1.4 | 1.6 | 0.87 | 2.6 / 2.6 |
| RTMPose-t | 12.0 | 10.1 | 1.19 | 2.6 / 2.5 |
| RF-DETR nano fp32 | 271.6 | 275.4 | 0.99 | 2.5 / 2.7 |
| RF-DETR nano int8 (ORT keeps SMMLA: pessimistic) | 152.8 | 133.1 | 1.15 | 2.7 / 3.6 (over) |
| PP-OCRv6 det | 603.6 | 703.4 | 0.86 | 2.5 / 2.7 |
| PP-OCRv5 det | 65.1 | 73.8 | 0.88 | 2.7 / 2.7 |
| PP-OCRv5 rec deva | 14.4 | 18.4 | 0.78 | 2.7 / 2.7 |
| STT int8 (ORT keeps SMMLA: pessimistic) | 437.5 | 404.0 | 1.08 | 2.7 / 3.1 (over) |

### Against the 1.0x target (gap = turbonnx ms - ORT ms; negative is faster)

| model | x 2T | gap 2T ms | <= 1.10 2T | <= 1.0 2T |
|---|---|---|---|---|
| YuNet | 0.96 | -0.5 | yes | yes |
| AuraFace | 0.78 | -49.9 | yes | yes |
| MiniFASNet v2 | 0.87 | -0.2 | yes | yes |
| RTMPose-t | 1.19 | 1.9 | **no** | no |
| RF-DETR nano fp32 | 0.99 | -3.8 | yes | yes |
| RF-DETR nano int8 (ORT keeps SMMLA: pessimistic) | 1.15 | 19.7 | **no** | no |
| PP-OCRv6 det | 0.86 | -99.8 | yes | yes |
| PP-OCRv5 det | 0.88 | -8.7 | yes | yes |
| PP-OCRv5 rec deva | 0.78 | -4.0 | yes | yes |
| STT int8 (ORT keeps SMMLA: pessimistic) | 1.08 | 33.5 | yes | no |

### Peak RSS (MiB)

| model | model file | tnx after load | tnx load + 1 run | tnx after all runs | ORT raw | Python baseline | ORT net | 1 run / ORT net | <= 1.2x | <= 1.0x | load bar (1.3x file + 30) | load ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 0.2 | 6 | 45 | 38 | 96 | 72 | 24 | 1.87 | **no** | no | 30 | yes |
| AuraFace | 248.6 | 333 | 356 | 353 | 449 | 63 | 386 | 0.92 | yes | yes | 353 | yes |
| MiniFASNet v2 | 1.7 | 8 | 11 | 11 | 78 | 63 | 15 | 0.72 | yes | yes | 32 | yes |
| RTMPose-t | 12.7 | 20 | 33 | 32 | 100 | 63 | 36 | 0.90 | yes | yes | 47 | yes |
| RF-DETR nano fp32 | 103.1 | 126 | 148 | 147 | 249 | 66 | 183 | 0.81 | yes | yes | 164 | yes |
| RF-DETR nano int8 | 27.5 | 48 | 71 | 70 | 175 | 68 | 108 | 0.66 | yes | yes | 66 | yes |
| PP-OCRv6 det | 59.2 | 69 | 263 | 259 | 328 | 72 | 256 | 1.03 | yes | no | 107 | yes |
| PP-OCRv5 det | 4.6 | 12 | 85 | 76 | 154 | 72 | 82 | 1.03 | yes | no | 36 | yes |
| PP-OCRv5 rec deva | 7.6 | 16 | 22 | 22 | 92 | 63 | 29 | 0.75 | yes | yes | 40 | yes |
| STT int8 | 348.4 | 399 | 484 | 465 | 705 | 63 | 642 | 0.75 | yes | yes | 483 | yes |

turbonnx after load and load + 1 run: median of 3 fresh `bench --warmup 0 --iters 1` processes at default threads. After all runs: the 2T-thread profiled bench process (warm-ups plus timed runs). The model file stands in for the weight bytes.

### Load per model (`uptime` before and after)

- YuNet: load averages: 2.73 3.20 3.80 → load averages: 2.73 3.20 3.80 (timed runs tnx/ORT: 2T 21/21)
- AuraFace: load averages: 2.59 3.16 3.78 → load averages: 2.73 3.15 3.76 (timed runs tnx/ORT: 2T 21/21)
- MiniFASNet v2: load averages: 2.59 3.12 3.74 → load averages: 2.59 3.12 3.74 (timed runs tnx/ORT: 2T 21/21)
- RTMPose-t: load averages: 2.59 3.12 3.74 → load averages: 2.46 3.08 3.73 (timed runs tnx/ORT: 2T 21/21)
- RF-DETR nano fp32: load averages: 2.46 3.08 3.73 → load averages: 2.72 3.11 3.73 (timed runs tnx/ORT: 2T 7/7)
- RF-DETR nano int8: load averages: 2.72 3.11 3.73 → load averages: 3.55 3.27 3.77 (timed runs tnx/ORT: 2T 7/7)
- PP-OCRv6 det: load averages: 2.45 3.09 3.66 → load averages: 2.65 3.06 3.63 (timed runs tnx/ORT: 2T 7/7)
- PP-OCRv5 det: load averages: 2.65 3.06 3.63 → load averages: 2.71 3.06 3.62 (timed runs tnx/ORT: 2T 21/21)
- PP-OCRv5 rec deva: load averages: 2.71 3.06 3.62 → load averages: 2.71 3.06 3.62 (timed runs tnx/ORT: 2T 21/21)
- STT int8: load averages: 2.70 3.05 3.59 → load averages: 3.11 3.11 3.59 (timed runs tnx/ORT: 2T 7/7)

Per-op tables: from the profiled runs (both sides), not the totals above.


#### Per op type: YuNet

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 53 | 10.0 | 89.4 | 14.1 | -4.1 |
| MaxPool | 4 | 0.8 | 7.2 | 0.5 | 0.3 |
| (other 6 op types) | 34 | 0.4 |  | 0.5 |  |

#### Per op type: AuraFace

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 103 | 166.3 | 98.7 | 220.4 | -54.1 |
| Gemm | 1 | 1.0 | 0.6 | 0.9 | 0.1 |
| BatchNormalization | 51 | 0.9 | 0.6 | 1.0 | -0.0 |
| PRelu | 0 | 0.0 | 0.0 | 1.0 | -1.0 |
| (other 2 op types) | 1 | 0.3 |  | 0.0 |  |

#### Per op type: MiniFASNet v2

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 49 | 1.5 | 95.9 | 1.6 | -0.1 |
| (other 5 op types) | 4 | 0.1 |  | 0.3 |  |

#### Per op type: RTMPose-t

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 38 | 10.2 | 93.8 | 8.7 | 1.4 |
| Sigmoid | 1 | 0.0 | 0.2 | 1.1 | -1.0 |
| (other 19 op types) | 58 | 0.6 |  | 0.8 |  |

#### Per op type: RF-DETR nano fp32

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| MatMul | 129 | 221.8 | 81.2 | 209.9 | 11.8 |
| Erf | 12 | 15.0 | 5.5 | 10.0 | 5.0 |
| Conv | 9 | 12.7 | 4.6 | 16.6 | -3.9 |
| LayerNormalization | 36 | 7.0 | 2.6 | 21.7 | -14.7 |
| Softmax | 16 | 5.1 | 1.9 | 4.3 | 0.7 |
| Transpose | 84 | 2.2 | 0.8 | 3.6 | -1.4 |
| Mul | 93 | 1.2 | 0.4 | 1.8 | -0.6 |
| _session_bookkeeping | 0 | 1.1 | 0.4 | 0.0 | 1.1 |
| GridSample | 2 | 0.9 | 0.3 | 0.6 | 0.2 |
| Add | 59 | 0.8 | 0.3 | 4.2 | -3.4 |
| Concat | 90 | 0.7 | 0.3 | 0.6 | 0.1 |
| Gemm | 2 | 0.6 | 0.2 | 0.6 | 0.0 |
| ReduceMean | 18 | 0.5 | 0.2 | 1.0 | -0.5 |
| Slice | 37 | 0.3 | 0.1 | 0.9 | -0.6 |
| Div | 32 | 0.2 | 0.1 | 0.5 | -0.4 |
| Reshape | 106 | 0.1 | 0.0 | 0.6 | -0.5 |
| (other 30 op types) | 447 | 2.3 |  | 2.7 |  |

#### Per op type: RF-DETR nano int8

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| MatMulInteger | 103 | 63.6 | 41.8 | 56.5 | 7.2 |
| Softmax | 16 | 24.0 | 15.8 | 4.4 | 19.6 |
| MatMul | 28 | 22.7 | 14.9 | 21.7 | 1.0 |
| Erf | 12 | 15.1 | 10.0 | 8.9 | 6.2 |
| ConvInteger | 9 | 9.3 | 6.1 | 6.2 | 3.1 |
| LayerNormalization | 36 | 6.9 | 4.5 | 21.8 | -14.9 |
| Transpose | 84 | 1.8 | 1.2 | 3.5 | -1.6 |
| Mul | 111 | 1.2 | 0.8 | 2.0 | -0.8 |
| _session_bookkeeping | 0 | 1.2 | 0.8 | 0.0 | 1.2 |
| Add | 60 | 0.8 | 0.5 | 1.3 | -0.5 |
| GridSample | 2 | 0.8 | 0.5 | 0.6 | 0.2 |
| Concat | 90 | 0.7 | 0.5 | 0.6 | 0.1 |
| ReduceMean | 18 | 0.5 | 0.3 | 1.0 | -0.5 |
| DynamicQuantizeLinear | 9 | 0.4 | 0.3 | 1.2 | -0.8 |
| Slice | 37 | 0.3 | 0.2 | 0.9 | -0.6 |
| Div | 32 | 0.2 | 0.1 | 0.5 | -0.4 |
| Reshape | 106 | 0.1 | 0.1 | 0.6 | -0.5 |
| (other 30 op types) | 456 | 2.4 |  | 2.9 |  |

#### Per op type: PP-OCRv6 det

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 122 | 550.7 | 92.9 | 656.7 | -105.9 |
| Erf | 13 | 17.8 | 3.0 | 24.8 | -7.0 |
| ConvTranspose | 2 | 12.0 | 2.0 | 9.3 | 2.7 |
| MaxPool | 1 | 3.3 | 0.6 | 1.6 | 1.7 |
| Resize | 6 | 3.0 | 0.5 | 2.3 | 0.8 |
| Add | 9 | 2.1 | 0.4 | 1.7 | 0.4 |
| Concat | 2 | 1.8 | 0.3 | 1.2 | 0.6 |
| ReduceMean | 5 | 0.9 | 0.2 | 0.6 | 0.4 |
| Mul | 5 | 0.6 | 0.1 | 0.6 | 0.0 |
| Relu | 1 | 0.4 | 0.1 | 0.6 | -0.2 |
| (other 2 op types) | 1 | 0.5 |  | 0.1 |  |

#### Per op type: PP-OCRv5 det

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 62 | 51.7 | 75.6 | 61.0 | -9.3 |
| Add | 65 | 4.4 | 6.5 | 3.6 | 0.9 |
| Mul | 62 | 3.5 | 5.2 | 4.5 | -1.0 |
| ConvTranspose | 2 | 3.2 | 4.7 | 2.1 | 1.1 |
| HardSwish | 24 | 1.9 | 2.7 | 0.0 | 1.9 |
| Resize | 6 | 1.2 | 1.8 | 0.9 | 0.3 |
| GlobalAveragePool | 10 | 0.6 | 0.9 | 0.7 | -0.1 |
| HardSigmoid | 0 | 0.0 | 0.0 | 1.1 | -1.1 |
| (other 5 op types) | 4 | 1.0 |  | 0.9 |  |

#### Per op type: PP-OCRv5 rec deva

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| Conv | 38 | 11.2 | 80.2 | 15.8 | -4.6 |
| Mul | 60 | 0.8 | 5.4 | 2.0 | -1.2 |
| Add | 63 | 0.6 | 4.6 | 1.3 | -0.6 |
| HardSwish | 28 | 0.6 | 4.0 | 0.0 | 0.6 |
| HardSigmoid | 0 | 0.0 | 0.0 | 0.6 | -0.6 |
| (other 17 op types) | 66 | 0.8 |  | 0.9 |  |

#### Per op type: STT int8

| op | nodes | tnx 2T ms | % | ORT 2T ms | gap 2T |
|---|---|---|---|---|---|
| MatMulInteger | 146 | 194.5 | 44.3 | 181.2 | 13.3 |
| Conv | 8 | 155.6 | 35.4 | 136.4 | 19.3 |
| Erf | 32 | 26.3 | 6.0 | 20.2 | 6.1 |
| MatMul | 48 | 17.8 | 4.1 | 17.0 | 0.8 |
| LayerNormalization | 57 | 17.4 | 4.0 | 23.6 | -6.2 |
| Softmax | 24 | 17.2 | 3.9 | 3.3 | 13.9 |
| Transpose | 113 | 5.9 | 1.3 | 4.0 | 1.9 |
| Cast | 62 | 1.7 | 0.4 | 0.1 | 1.5 |
| _session_bookkeeping | 0 | 1.6 | 0.4 | 0.0 | 1.6 |
| Add | 49 | 1.0 | 0.2 | 2.2 | -1.1 |
| Mul | 48 | 0.6 | 0.1 | 1.9 | -1.2 |
| Slice | 193 | 0.2 | 0.0 | 1.2 | -0.9 |
| Concat | 96 | 0.1 | 0.0 | 0.6 | -0.4 |
| Reshape | 96 | 0.1 | 0.0 | 0.6 | -0.5 |
| Shape | 120 | 0.0 | 0.0 | 0.6 | -0.6 |
| Div | 24 | 0.0 | 0.0 | 1.1 | -1.1 |
| ReduceMean | 0 | 0.0 | 0.0 | 12.0 | -12.0 |
| Sub | 0 | 0.0 | 0.0 | 1.2 | -1.2 |
| Pow | 0 | 0.0 | 0.0 | 0.7 | -0.7 |
| DynamicQuantizeLinear | 0 | 0.0 | 0.0 | 0.9 | -0.9 |
| (other 3 op types) | 73 | 0.0 |  | 0.6 |  |

Gate x <= 1.0: FAIL: rtmpose 2T x1.19, rfdetr_nano_int8 2T x1.15, stt_int8 2T x1.08

## E8: default threads against 6 threads


- Date: 2026-12-12T21:22
- turbonnx: release build
- Measured code: 05cc033 plus uncommitted changes to CONTRIBUTING.md, Cargo.lock, crates/turbonnx-cli/Cargo.toml, crates/turbonnx-cli/tests/cli.rs, crates/turbonnx-core/Cargo.toml, crates/turbonnx-cpu/Cargo.toml, crates/turbonnx-llm/Cargo.toml, crates/turbonnx-llm/tests/fetch.rs, crates/turbonnx-onnx/Cargo.toml, docs/superpowers/plans/2026-12-08-turbonnx-g1-arm-speed.md, docs/superpowers/specs/2026-12-08-g1-arm-speed-design.md
- turbonnx isa (TURBONNX_ISA unset, turbonnx processes only): detected: i8mm (neon dotprod i8mm; unused: bf16 fp16); effective: i8mm
- ORT: 1.32.0, CPUExecutionProvider
- Modes: default = both runtimes' default threads; 6T = RAYON_NUM_THREADS=6 / intra_op_num_threads=6
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Inputs: each fixture's test_data_set_0; method as in tools/o2_compare.py's docstring

### Summary (median ms; x = turbonnx / ORT)

Both totals unprofiled, interleaved in 7 rounds per model and thread mode.

| model | tnx default | ORT default | x | tnx 6T | ORT 6T | x | load avg (start / end) |
|---|---|---|---|---|---|---|---|
| YuNet | 7.5 | 11.7 | 0.64 | 8.1 | 11.1 | 0.73 | 2.8 / 2.8 |
| AuraFace | 87.0 | 117.3 | 0.74 | 92.1 | 113.6 | 0.81 | 2.8 / 3.8 (over) |
| MiniFASNet v2 | 2.0 | 1.1 | 1.82 | 2.1 | 1.3 | 1.63 | 2.7 / 2.7 |
| RTMPose-t | 9.4 | 5.3 | 1.77 | 8.5 | 5.2 | 1.65 | 2.7 / 2.7 |
| RF-DETR nano fp32 | 129.0 | 125.4 | 1.03 | 153.1 | 120.7 | 1.27 | 2.9 / 4.0 (over) |
| RF-DETR nano int8 | 76.4 | 63.2 | 1.21 | 82.8 | 62.3 | 1.33 | 2.8 / 3.0 |
| PP-OCRv6 det | 249.4 | 354.6 | 0.70 | 268.4 | 328.9 | 0.82 | 2.9 / 4.7 (over) |
| PP-OCRv5 det | 38.6 | 43.4 | 0.89 | 42.3 | 38.0 | 1.11 | 2.8 / 3.3 (over) |
| PP-OCRv5 rec deva | 12.2 | 10.9 | 1.12 | 12.3 | 10.7 | 1.14 | 3.0 / 3.6 (over) |
| STT int8 | 185.7 | 187.2 | 0.99 | 205.1 | 167.2 | 1.23 | 2.7 / 4.1 (over) |

### Against the 1.0x target (gap = turbonnx ms - ORT ms; negative is faster)

| model | x default | gap default ms | <= 1.10 default | <= 1.0 default | x 6T | gap 6T ms | <= 1.10 6T | <= 1.0 6T |
|---|---|---|---|---|---|---|---|---|
| YuNet | 0.64 | -4.2 | yes | yes | 0.73 | -3.0 | yes | yes |
| AuraFace | 0.74 | -30.3 | yes | yes | 0.81 | -21.5 | yes | yes |
| MiniFASNet v2 | 1.82 | 0.9 | **no** | no | 1.63 | 0.8 | **no** | no |
| RTMPose-t | 1.77 | 4.1 | **no** | no | 1.65 | 3.4 | **no** | no |
| RF-DETR nano fp32 | 1.03 | 3.6 | yes | no | 1.27 | 32.4 | **no** | no |
| RF-DETR nano int8 | 1.21 | 13.2 | **no** | no | 1.33 | 20.5 | **no** | no |
| PP-OCRv6 det | 0.70 | -105.2 | yes | yes | 0.82 | -60.4 | yes | yes |
| PP-OCRv5 det | 0.89 | -4.8 | yes | yes | 1.11 | 4.3 | **no** | no |
| PP-OCRv5 rec deva | 1.12 | 1.3 | **no** | no | 1.14 | 1.6 | **no** | no |
| STT int8 | 0.99 | -1.6 | yes | yes | 1.23 | 37.9 | **no** | no |

### Peak RSS (MiB)

| model | model file | tnx after load | tnx load + 1 run | tnx after all runs | ORT raw | Python baseline | ORT net | 1 run / ORT net | <= 1.2x | <= 1.0x | load bar (1.3x file + 30) | load ok |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 0.2 | 6 | 45 | 50 | 96 | 72 | 24 | 1.87 | **no** | no | 30 | yes |
| AuraFace | 248.6 | 333 | 355 | 355 | 441 | 62 | 379 | 0.94 | yes | yes | 353 | yes |
| MiniFASNet v2 | 1.7 | 8 | 11 | 12 | 76 | 62 | 14 | 0.80 | yes | yes | 32 | yes |
| RTMPose-t | 12.7 | 20 | 32 | 34 | 98 | 64 | 34 | 0.94 | yes | yes | 47 | yes |
| RF-DETR nano fp32 | 103.1 | 122 | 149 | 150 | 233 | 68 | 165 | 0.90 | yes | yes | 164 | yes |
| RF-DETR nano int8 | 27.5 | 48 | 71 | 76 | 149 | 68 | 82 | 0.87 | yes | yes | 66 | yes |
| PP-OCRv6 det | 59.2 | 69 | 262 | 280 | 329 | 72 | 257 | 1.02 | yes | no | 107 | yes |
| PP-OCRv5 det | 4.6 | 12 | 85 | 90 | 152 | 72 | 80 | 1.07 | yes | no | 36 | yes |
| PP-OCRv5 rec deva | 7.6 | 16 | 22 | 23 | 91 | 63 | 29 | 0.76 | yes | yes | 40 | yes |
| STT int8 | 348.4 | 406 | 491 | 481 | 628 | 63 | 565 | 0.87 | yes | yes | 483 | yes |

turbonnx after load and load + 1 run: median of 3 fresh `bench --warmup 0 --iters 1` processes at default threads. After all runs: the default-thread profiled bench process (warm-ups plus timed runs). The model file stands in for the weight bytes.

### Load per model (`uptime` before and after)

- YuNet: load averages: 2.77 3.14 3.55 → load averages: 2.77 3.14 3.55 (timed runs tnx/ORT: default 21/21, 6T 21/21)
- AuraFace: load averages: 2.77 3.14 3.55 → load averages: 3.76 3.33 3.60 (timed runs tnx/ORT: default 21/21, 6T 21/21)
- MiniFASNet v2: load averages: 2.68 3.12 3.52 → load averages: 2.68 3.12 3.52 (timed runs tnx/ORT: default 21/21, 6T 21/21)
- RTMPose-t: load averages: 2.68 3.12 3.52 → load averages: 2.68 3.12 3.52 (timed runs tnx/ORT: default 21/21, 6T 21/21)
- RF-DETR nano fp32: load averages: 2.95 3.17 3.53 → load averages: 3.99 3.38 3.60 (timed runs tnx/ORT: default 7/7, 6T 7/7)
- RF-DETR nano int8: load averages: 2.77 3.15 3.51 → load averages: 2.95 3.18 3.51 (timed runs tnx/ORT: default 7/7, 6T 7/7)
- PP-OCRv6 det: load averages: 2.88 3.16 3.50 → load averages: 4.69 3.58 3.64 (timed runs tnx/ORT: default 7/7, 6T 7/7)
- PP-OCRv5 det: load averages: 2.85 3.30 3.54 → load averages: 3.34 3.39 3.57 (timed runs tnx/ORT: default 21/21, 6T 21/21)
- PP-OCRv5 rec deva: load averages: 2.97 3.31 3.53 → load averages: 3.61 3.43 3.58 (timed runs tnx/ORT: default 21/21, 6T 21/21)
- STT int8: load averages: 2.70 3.23 3.50 → load averages: 4.10 3.54 3.60 (timed runs tnx/ORT: default 7/7, 6T 7/7)

Per-op tables: from the profiled runs (both sides), not the totals above.


#### Per op type: YuNet

| op | nodes | tnx def ms | % | ORT def ms | gap def | tnx 6T ms | % | ORT 6T ms | gap 6T |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 53 | 6.3 | 85.6 | 12.1 | -5.8 | 6.8 | 86.6 | 12.1 | -5.3 |
| MaxPool | 4 | 0.6 | 7.7 | 0.3 | 0.3 | 0.6 | 7.2 | 0.3 | 0.3 |
| (other 6 op types) | 34 | 0.6 |  | 0.6 |  | 0.5 |  | 0.6 |  |

#### Per op type: AuraFace

| op | nodes | tnx def ms | % | ORT def ms | gap def | tnx 6T ms | % | ORT 6T ms | gap 6T |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 103 | 82.5 | 95.6 | 116.1 | -33.6 | 90.1 | 97.4 | 108.4 | -18.3 |
| BatchNormalization | 51 | 2.2 | 2.5 | 1.1 | 1.1 | 1.6 | 1.7 | 1.1 | 0.5 |
| Gemm | 1 | 0.6 | 0.6 | 0.7 | -0.1 | 0.5 | 0.6 | 0.7 | -0.2 |
| PRelu | 0 | 0.0 | 0.0 | 1.0 | -1.0 | 0.0 | 0.0 | 1.1 | -1.1 |
| (other 2 op types) | 1 | 0.5 |  | 0.0 |  | 0.3 |  | 0.0 |  |

#### Per op type: MiniFASNet v2

| op | nodes | tnx def ms | % | ORT def ms | gap def | tnx 6T ms | % | ORT 6T ms | gap 6T |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 49 | 1.9 | 92.7 | 1.3 | 0.7 | 2.0 | 98.6 | 1.5 | 0.5 |
| (other 5 op types) | 4 | 0.1 |  | 0.4 |  | 0.1 |  | 0.4 |  |

#### Per op type: RTMPose-t

| op | nodes | tnx def ms | % | ORT def ms | gap def | tnx 6T ms | % | ORT 6T ms | gap 6T |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 7.9 | 87.4 | 4.7 | 3.2 | 8.1 | 89.7 | 4.9 | 3.3 |
| Sigmoid | 1 | 0.0 | 0.4 | 0.7 | -0.7 | 0.0 | 0.3 | 0.8 | -0.8 |
| (other 19 op types) | 58 | 0.9 |  | 0.7 |  | 0.7 |  | 0.8 |  |

#### Per op type: RF-DETR nano fp32

| op | nodes | tnx def ms | % | ORT def ms | gap def | tnx 6T ms | % | ORT 6T ms | gap 6T |
|---|---|---|---|---|---|---|---|---|---|
| MatMul | 129 | 90.6 | 71.7 | 89.7 | 0.9 | 115.2 | 77.1 | 86.2 | 29.0 |
| Erf | 12 | 6.4 | 5.0 | 4.1 | 2.2 | 6.5 | 4.3 | 4.4 | 2.1 |
| Conv | 9 | 5.8 | 4.6 | 7.4 | -1.6 | 7.2 | 4.8 | 7.3 | -0.1 |
| LayerNormalization | 36 | 4.2 | 3.4 | 9.0 | -4.7 | 5.2 | 3.5 | 8.1 | -2.9 |
| Transpose | 84 | 3.5 | 2.8 | 2.9 | 0.7 | 2.7 | 1.8 | 3.0 | -0.3 |
| Mul | 93 | 2.5 | 2.0 | 1.6 | 0.9 | 1.7 | 1.1 | 1.7 | -0.0 |
| Softmax | 16 | 2.2 | 1.8 | 1.9 | 0.3 | 2.5 | 1.7 | 2.0 | 0.5 |
| _session_bookkeeping | 0 | 1.8 | 1.4 | 0.0 | 1.8 | 1.5 | 1.0 | 0.0 | 1.5 |
| Add | 59 | 1.7 | 1.3 | 3.5 | -1.8 | 1.2 | 0.8 | 3.8 | -2.5 |
| Concat | 90 | 0.8 | 0.6 | 0.6 | 0.2 | 0.8 | 0.5 | 0.7 | 0.0 |
| GridSample | 2 | 0.7 | 0.5 | 0.5 | 0.2 | 0.5 | 0.4 | 0.5 | 0.0 |
| ReduceMean | 18 | 0.6 | 0.5 | 0.6 | 0.1 | 0.5 | 0.3 | 0.6 | -0.1 |
| Div | 32 | 0.6 | 0.5 | 0.6 | 0.0 | 0.4 | 0.3 | 0.7 | -0.3 |
| Sigmoid | 8 | 0.5 | 0.4 | 0.2 | 0.3 | 0.5 | 0.3 | 0.2 | 0.2 |
| Slice | 37 | 0.4 | 0.3 | 0.9 | -0.5 | 0.3 | 0.2 | 0.9 | -0.6 |
| Reshape | 106 | 0.2 | 0.2 | 0.8 | -0.6 | 0.2 | 0.1 | 0.9 | -0.8 |
| (other 30 op types) | 441 | 3.0 |  | 2.9 |  | 3.0 |  | 3.3 |  |

#### Per op type: RF-DETR nano int8

| op | nodes | tnx def ms | % | ORT def ms | gap def | tnx 6T ms | % | ORT 6T ms | gap 6T |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 103 | 26.9 | 34.2 | 25.3 | 1.6 | 28.0 | 35.2 | 21.1 | 6.9 |
| MatMul | 28 | 9.1 | 11.6 | 9.4 | -0.3 | 10.8 | 13.6 | 7.6 | 3.1 |
| Softmax | 16 | 9.0 | 11.4 | 1.9 | 7.1 | 9.8 | 12.3 | 1.6 | 8.2 |
| ConvInteger | 9 | 7.3 | 9.3 | 3.8 | 3.5 | 5.9 | 7.5 | 3.6 | 2.4 |
| Erf | 12 | 6.3 | 8.0 | 3.6 | 2.8 | 6.6 | 8.3 | 3.1 | 3.5 |
| LayerNormalization | 36 | 4.3 | 5.4 | 9.0 | -4.7 | 5.2 | 6.5 | 7.7 | -2.5 |
| Transpose | 84 | 3.2 | 4.1 | 3.0 | 0.2 | 2.8 | 3.5 | 2.9 | -0.1 |
| Mul | 111 | 2.3 | 2.9 | 1.8 | 0.5 | 1.8 | 2.2 | 1.8 | -0.0 |
| _session_bookkeeping | 0 | 1.7 | 2.1 | 0.0 | 1.7 | 1.4 | 1.8 | 0.0 | 1.4 |
| Add | 60 | 1.6 | 2.0 | 1.3 | 0.3 | 1.2 | 1.5 | 1.3 | -0.1 |
| Concat | 90 | 0.8 | 1.0 | 0.6 | 0.2 | 0.7 | 0.9 | 0.6 | 0.1 |
| DynamicQuantizeLinear | 9 | 0.7 | 0.9 | 0.9 | -0.1 | 0.5 | 0.7 | 0.8 | -0.3 |
| GridSample | 2 | 0.6 | 0.8 | 0.5 | 0.1 | 0.5 | 0.6 | 0.5 | 0.0 |
| Div | 32 | 0.5 | 0.7 | 0.6 | -0.0 | 0.4 | 0.6 | 0.6 | -0.1 |
| ReduceMean | 18 | 0.5 | 0.7 | 0.6 | -0.0 | 0.5 | 0.7 | 0.5 | 0.0 |
| Slice | 37 | 0.3 | 0.4 | 0.9 | -0.6 | 0.3 | 0.4 | 0.9 | -0.6 |
| Reshape | 106 | 0.2 | 0.2 | 0.8 | -0.6 | 0.1 | 0.2 | 0.8 | -0.7 |
| (other 30 op types) | 456 | 3.0 |  | 3.1 |  | 2.9 |  | 3.1 |  |

#### Per op type: PP-OCRv6 det

| op | nodes | tnx def ms | % | ORT def ms | gap def | tnx 6T ms | % | ORT 6T ms | gap 6T |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 122 | 221.7 | 89.9 | 322.4 | -100.7 | 266.6 | 92.2 | 297.3 | -30.7 |
| ConvTranspose | 2 | 7.5 | 3.0 | 5.0 | 2.4 | 8.1 | 2.8 | 5.3 | 2.8 |
| Erf | 13 | 6.3 | 2.5 | 10.2 | -3.9 | 7.6 | 2.6 | 11.4 | -3.8 |
| Resize | 6 | 2.1 | 0.9 | 2.3 | -0.1 | 2.1 | 0.7 | 2.3 | -0.2 |
| Concat | 2 | 2.1 | 0.8 | 1.1 | 1.0 | 2.0 | 0.7 | 1.0 | 0.9 |
| MaxPool | 1 | 1.5 | 0.6 | 0.7 | 0.7 | 1.6 | 0.6 | 0.7 | 1.0 |
| Add | 9 | 1.2 | 0.5 | 1.4 | -0.1 | 1.2 | 0.4 | 1.4 | -0.2 |
| Mul | 5 | 0.6 | 0.2 | 0.4 | 0.2 | 0.7 | 0.2 | 0.4 | 0.4 |
| (other 4 op types) | 7 | 1.2 |  | 0.6 |  | 1.4 |  | 0.6 |  |

#### Per op type: PP-OCRv5 det

| op | nodes | tnx def ms | % | ORT def ms | gap def | tnx 6T ms | % | ORT 6T ms | gap 6T |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 62 | 24.8 | 63.0 | 33.3 | -8.4 | 26.4 | 65.8 | 30.5 | -4.1 |
| Mul | 62 | 3.6 | 9.2 | 3.4 | 0.2 | 3.3 | 8.3 | 3.7 | -0.3 |
| Add | 65 | 3.6 | 9.0 | 2.7 | 0.8 | 3.7 | 9.1 | 2.9 | 0.8 |
| ConvTranspose | 2 | 2.7 | 6.9 | 1.4 | 1.3 | 2.7 | 6.7 | 1.4 | 1.3 |
| HardSwish | 24 | 1.4 | 3.7 | 0.0 | 1.4 | 1.5 | 3.8 | 0.0 | 1.5 |
| Resize | 6 | 1.1 | 2.8 | 0.9 | 0.2 | 0.9 | 2.2 | 0.9 | 0.0 |
| HardSigmoid | 0 | 0.0 | 0.0 | 0.8 | -0.8 | 0.0 | 0.0 | 0.8 | -0.8 |
| (other 6 op types) | 14 | 1.6 |  | 1.0 |  | 1.6 |  | 1.0 |  |

#### Per op type: PP-OCRv5 rec deva

| op | nodes | tnx def ms | % | ORT def ms | gap def | tnx 6T ms | % | ORT 6T ms | gap 6T |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 6.5 | 54.9 | 8.1 | -1.6 | 8.0 | 62.6 | 8.3 | -0.2 |
| Mul | 60 | 1.8 | 15.1 | 1.9 | -0.1 | 1.6 | 12.3 | 2.2 | -0.6 |
| Add | 63 | 1.6 | 13.4 | 1.6 | 0.0 | 1.2 | 9.1 | 1.7 | -0.5 |
| HardSwish | 28 | 0.9 | 7.7 | 0.0 | 0.9 | 0.8 | 6.4 | 0.0 | 0.8 |
| MatMul | 13 | 0.3 | 2.8 | 0.3 | 0.1 | 0.5 | 3.9 | 0.3 | 0.2 |
| HardSigmoid | 0 | 0.0 | 0.0 | 0.5 | -0.5 | 0.0 | 0.0 | 0.6 | -0.6 |
| (other 16 op types) | 53 | 0.7 |  | 0.6 |  | 0.7 |  | 0.7 |  |

#### Per op type: STT int8

| op | nodes | tnx def ms | % | ORT def ms | gap def | tnx 6T ms | % | ORT 6T ms | gap 6T |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 146 | 68.6 | 38.2 | 81.6 | -13.1 | 78.4 | 39.0 | 84.5 | -6.1 |
| Conv | 8 | 58.0 | 32.3 | 62.3 | -4.4 | 71.2 | 35.4 | 61.2 | 10.0 |
| Erf | 32 | 10.3 | 5.7 | 8.3 | 1.9 | 11.7 | 5.8 | 10.3 | 1.4 |
| LayerNormalization | 57 | 10.2 | 5.7 | 9.9 | 0.3 | 11.1 | 5.5 | 9.2 | 1.9 |
| Softmax | 24 | 8.4 | 4.7 | 1.5 | 6.9 | 7.5 | 3.8 | 1.8 | 5.8 |
| MatMul | 48 | 8.3 | 4.6 | 8.1 | 0.2 | 8.5 | 4.2 | 7.8 | 0.7 |
| Transpose | 113 | 6.5 | 3.6 | 3.0 | 3.5 | 5.2 | 2.6 | 3.9 | 1.3 |
| _session_bookkeeping | 0 | 2.2 | 1.2 | 0.0 | 2.2 | 1.5 | 0.7 | 0.0 | 1.5 |
| Cast | 62 | 2.2 | 1.2 | 0.2 | 2.1 | 1.9 | 1.0 | 0.2 | 1.7 |
| Add | 49 | 1.6 | 0.9 | 1.7 | -0.1 | 1.6 | 0.8 | 2.0 | -0.4 |
| Mul | 48 | 1.4 | 0.8 | 1.9 | -0.5 | 0.9 | 0.4 | 2.0 | -1.1 |
| Slice | 193 | 0.4 | 0.2 | 1.5 | -1.1 | 0.2 | 0.1 | 1.8 | -1.5 |
| Concat | 96 | 0.2 | 0.1 | 0.7 | -0.6 | 0.1 | 0.1 | 0.9 | -0.8 |
| Reshape | 96 | 0.1 | 0.1 | 0.7 | -0.6 | 0.1 | 0.0 | 0.8 | -0.8 |
| Shape | 120 | 0.1 | 0.0 | 0.8 | -0.8 | 0.0 | 0.0 | 1.0 | -0.9 |
| Div | 24 | 0.0 | 0.0 | 0.7 | -0.7 | 0.0 | 0.0 | 0.8 | -0.7 |
| DynamicQuantizeLinear | 0 | 0.0 | 0.0 | 0.7 | -0.7 | 0.0 | 0.0 | 0.8 | -0.8 |
| ReduceMean | 0 | 0.0 | 0.0 | 5.0 | -5.0 | 0.0 | 0.0 | 4.8 | -4.8 |
| Pow | 0 | 0.0 | 0.0 | 0.6 | -0.6 | 0.0 | 0.0 | 0.6 | -0.6 |
| Sub | 0 | 0.0 | 0.0 | 0.7 | -0.7 | 0.0 | 0.0 | 0.7 | -0.7 |
| (other 3 op types) | 73 | 0.0 |  | 0.7 |  | 0.0 |  | 0.9 |  |

Gate x <= 1.0: FAIL: minifasnet default x1.82, minifasnet 6T x1.63, rtmpose default x1.77, rtmpose 6T x1.65, rfdetr_nano default x1.03, rfdetr_nano 6T x1.27, rfdetr_nano_int8 default x1.21, rfdetr_nano_int8 6T x1.33, ppocr_v5_det 6T x1.11, ppocr_v5_rec_deva default x1.12, ppocr_v5_rec_deva 6T x1.14, stt_int8 6T x1.23

## Memory: RSS variants, native ISA


- Date: 2026-12-12T21:45
- Measured code: 05cc033 plus uncommitted changes to CHANGELOG.md, CONTRIBUTING.md, Cargo.lock, crates/turbonnx-cli/Cargo.toml, crates/turbonnx-cli/tests/cli.rs, crates/turbonnx-core/Cargo.toml, crates/turbonnx-cpu/Cargo.toml, crates/turbonnx-llm/Cargo.toml, crates/turbonnx-llm/tests/fetch.rs, crates/turbonnx-onnx/Cargo.toml, docs/superpowers/plans/2026-12-08-turbonnx-g1-arm-speed.md, docs/superpowers/specs/2026-12-08-g1-arm-speed-design.md
- turbonnx isa (TURBONNX_ISA unset): detected: i8mm (neon dotprod i8mm; unused: bf16 fp16); effective: i8mm
- Variants: plain = the built binary, TURBONNX_ARENA_BYTES=0; base = <repo>/target/g1-10c/bin/base; head = the built binary (<repo>/target/release/turbonnx)
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Each cell: median of 5 fresh processes, variants interleaved per round; `1` = peak RSS after load + 1 run (`bench --warmup 0 --iters 1`), `10` = after 10 runs; ms = median of the 10-run processes' samples. ORT net as in the main report (default threads).

### 2T (MiB; ms)

| model | plain 1 | plain 10 | base 1 | base 10 | head 1 | head 10 | ORT net | head 1 / ORT net | head <= min(plain, base) + 1 | plain ms | base ms | head ms | head / base ms | load avg (start / end) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 37.7 | 39.8 | 37.2 | 40.7 | 36.1 | 37.2 | 24.1 | 1.50 | yes | 10.4 | 12.2 | 10.4 | 0.853 | 2.7 / 2.8 |
| AuraFace | 354.9 | 356.5 | 279.8 | 280.6 | 351.3 | 352.0 | 378.4 | 0.93 | **no** | 172.2 | 238.8 | 172.8 | 0.724 | 2.8 / 4.9 (over) |
| MiniFASNet v2 | 10.6 | 11.3 | 9.5 | 10.7 | 10.3 | 10.8 | 13.4 | 0.77 | yes | 1.5 | 1.9 | 1.5 | 0.814 | 2.7 / 2.7 |
| RTMPose-t | 32.7 | 34.6 | 31.6 | 33.7 | 31.4 | 31.9 | 38.8 | 0.81 | yes | 11.2 | 12.8 | 11.2 | 0.875 | 2.8 / 2.9 |
| RF-DETR nano fp32 | 152.9 | 155.8 | 147.5 | 153.8 | 151.4 | 161.7 | 172.2 | 0.88 | **no** | 275.8 | 333.4 | 275.3 | 0.826 | 2.9 / 9.3 (over) |
| RF-DETR nano int8 | 65.5 | 72.7 | 72.8 | 75.2 | 66.9 | 68.3 | 84.1 | 0.80 | **no** | 150.6 | 208.5 | 150.2 | 0.721 | 2.9 / 6.2 (over) |
| PP-OCRv6 det | 275.2 | 277.2 | 262.6 | 265.5 | 243.7 | 257.6 | 256.9 | 0.95 | yes | 596.0 | 658.0 | 593.1 | 0.901 | 2.9 / 6.5 (over) |
| PP-OCRv5 det | 76.1 | 78.4 | 74.5 | 77.5 | 71.3 | 75.9 | 79.9 | 0.89 | yes | 62.9 | 69.1 | 63.4 | 0.917 | 3.0 / 3.1 (over) |
| PP-OCRv5 rec deva | 20.0 | 22.5 | 19.4 | 21.2 | 20.2 | 20.5 | 29.2 | 0.69 | yes | 13.9 | 16.2 | 14.0 | 0.864 | 2.9 / 3.4 (over) |
| STT int8 | 485.3 | 483.3 | 502.4 | 501.9 | 469.3 | 469.4 | 622.6 | 0.75 | yes | 427.8 | 471.1 | 427.0 | 0.906 | 2.9 / 4.8 (over) |

### default (MiB; ms)

| model | plain 1 | plain 10 | base 1 | base 10 | head 1 | head 10 | ORT net | head 1 / ORT net | head <= min(plain, base) + 1 | plain ms | base ms | head ms | head / base ms | load avg (start / end) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 46.4 | 51.7 | 44.8 | 50.0 | 44.9 | 52.3 | 24.1 | 1.86 | **no** | 7.6 | 10.1 | 7.5 | 0.741 | 2.7 / 2.8 |
| AuraFace | 357.9 | 363.6 | 285.6 | 291.8 | 355.2 | 356.1 | 378.4 | 0.94 | **no** | 87.3 | 135.6 | 86.0 | 0.635 | 2.8 / 4.9 (over) |
| MiniFASNet v2 | 10.9 | 12.9 | 10.6 | 12.0 | 11.0 | 11.7 | 13.4 | 0.82 | yes | 2.3 | 2.5 | 2.2 | 0.868 | 2.7 / 2.7 |
| RTMPose-t | 35.3 | 37.6 | 34.4 | 36.8 | 32.4 | 33.7 | 38.8 | 0.83 | yes | 9.2 | 13.2 | 9.7 | 0.735 | 2.8 / 2.9 |
| RF-DETR nano fp32 | 153.8 | 162.8 | 151.2 | 156.1 | 158.0 | 154.1 | 172.2 | 0.92 | **no** | 135.9 | 185.1 | 131.0 | 0.708 | 2.9 / 9.3 (over) |
| RF-DETR nano int8 | 78.9 | 83.4 | 76.9 | 80.5 | 72.1 | 72.5 | 84.1 | 0.86 | yes | 74.3 | 132.4 | 74.5 | 0.563 | 2.9 / 6.2 (over) |
| PP-OCRv6 det | 296.6 | 305.4 | 280.7 | 289.0 | 263.4 | 279.1 | 256.9 | 1.03 | yes | 253.0 | 287.9 | 246.8 | 0.857 | 2.9 / 6.5 (over) |
| PP-OCRv5 det | 86.1 | 93.3 | 85.4 | 90.9 | 83.4 | 89.9 | 79.9 | 1.04 | yes | 40.1 | 51.7 | 38.5 | 0.745 | 3.0 / 3.1 (over) |
| PP-OCRv5 rec deva | 24.9 | 26.4 | 22.2 | 23.9 | 22.0 | 22.5 | 29.2 | 0.75 | yes | 12.0 | 15.7 | 12.0 | 0.764 | 2.9 / 3.4 (over) |
| STT int8 | 492.6 | 495.0 | 522.8 | 530.1 | 479.0 | 489.9 | 622.6 | 0.77 | yes | 172.9 | 208.8 | 171.9 | 0.823 | 2.9 / 4.8 (over) |

### Load per model (`uptime` before and after)

- YuNet: load averages: 2.74 3.27 3.49 → load averages: 2.76 3.27 3.49
- AuraFace: load averages: 2.76 3.27 3.49 → load averages: 4.91 3.71 3.62
- MiniFASNet v2: load averages: 2.68 3.31 3.48 → load averages: 2.68 3.31 3.48
- RTMPose-t: load averages: 2.79 3.32 3.48 → load averages: 2.88 3.33 3.49
- RF-DETR nano fp32: load averages: 2.88 3.33 3.49 → load averages: 9.30 5.19 4.17
- RF-DETR nano int8: load averages: 2.86 4.21 3.93 → load averages: 6.25 4.80 4.16
- PP-OCRv6 det: load averages: 2.93 3.66 3.81 → load averages: 6.50 4.60 4.15
- PP-OCRv5 det: load averages: 2.99 3.90 3.92 → load averages: 3.14 3.87 3.91
- PP-OCRv5 rec deva: load averages: 2.95 3.74 3.86 → load averages: 3.35 3.81 3.89
- STT int8: load averages: 2.88 3.65 3.82 → load averages: 4.80 3.92 3.89

## Memory: RSS variants, TURBONNX_ISA=dotprod


- Date: 2026-12-12T22:00
- Measured code: 05cc033 plus uncommitted changes to CHANGELOG.md, CONTRIBUTING.md, Cargo.lock, crates/turbonnx-cli/Cargo.toml, crates/turbonnx-cli/tests/cli.rs, crates/turbonnx-core/Cargo.toml, crates/turbonnx-cpu/Cargo.toml, crates/turbonnx-llm/Cargo.toml, crates/turbonnx-llm/tests/fetch.rs, crates/turbonnx-onnx/Cargo.toml, docs/superpowers/plans/2026-12-08-turbonnx-g1-arm-speed.md, docs/superpowers/specs/2026-12-08-g1-arm-speed-design.md
- turbonnx isa (TURBONNX_ISA=dotprod): detected: i8mm (neon dotprod i8mm; unused: bf16 fp16); effective: dotprod
- Variants: plain = the built binary, TURBONNX_ARENA_BYTES=0; base = <repo>/target/g1-10c/bin/base; head = the built binary (<repo>/target/release/turbonnx)
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Each cell: median of 5 fresh processes, variants interleaved per round; `1` = peak RSS after load + 1 run (`bench --warmup 0 --iters 1`), `10` = after 10 runs; ms = median of the 10-run processes' samples. ORT net as in the main report (default threads).

### 2T (MiB; ms)

| model | plain 1 | plain 10 | base 1 | base 10 | head 1 | head 10 | ORT net | head 1 / ORT net | head <= min(plain, base) + 1 | plain ms | base ms | head ms | head / base ms | load avg (start / end) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 37.7 | 38.0 | 37.1 | 37.3 | 36.1 | 37.2 | 23.9 | 1.51 | yes | 10.3 | 12.0 | 10.2 | 0.851 | 2.7 / 2.6 |
| AuraFace | 354.1 | 355.4 | 278.5 | 280.1 | 352.7 | 351.8 | 378.9 | 0.93 | **no** | 168.5 | 226.0 | 168.1 | 0.744 | 2.6 / 3.0 (over) |
| MiniFASNet v2 | 10.1 | 10.4 | 9.4 | 9.6 | 10.3 | 10.6 | 13.8 | 0.74 | **no** | 1.4 | 1.7 | 1.4 | 0.800 | 2.8 / 2.8 |
| RTMPose-t | 31.9 | 32.2 | 31.0 | 31.4 | 31.0 | 31.3 | 29.6 | 1.05 | yes | 10.3 | 11.9 | 10.3 | 0.864 | 2.8 / 2.9 |
| RF-DETR nano fp32 | 147.6 | 149.5 | 141.7 | 146.0 | 145.1 | 145.3 | 164.2 | 0.88 | **no** | 266.0 | 317.7 | 265.7 | 0.836 | 2.7 / 5.1 (over) |
| RF-DETR nano int8 | 63.6 | 69.0 | 70.6 | 74.9 | 66.7 | 67.7 | 97.2 | 0.69 | **no** | 148.5 | 205.6 | 148.2 | 0.721 | 2.9 / 4.3 (over) |
| PP-OCRv6 det | 275.8 | 276.8 | 264.1 | 269.5 | 243.4 | 258.2 | 256.4 | 0.95 | yes | 580.4 | 661.1 | 589.8 | 0.892 | 2.5 / 5.0 (over) |
| PP-OCRv5 det | 75.1 | 77.6 | 74.5 | 76.5 | 71.4 | 74.0 | 79.6 | 0.90 | yes | 61.0 | 67.1 | 60.9 | 0.909 | 2.8 / 3.8 (over) |
| PP-OCRv5 rec deva | 20.0 | 21.5 | 19.4 | 21.0 | 20.2 | 20.4 | 29.0 | 0.70 | yes | 13.6 | 16.0 | 13.7 | 0.857 | 2.7 / 2.4 |
| STT int8 | 457.2 | 458.7 | 475.3 | 476.4 | 442.7 | 444.0 | 581.8 | 0.76 | yes | 431.0 | 466.9 | 431.6 | 0.924 | 2.4 / 6.9 (over) |

### default (MiB; ms)

| model | plain 1 | plain 10 | base 1 | base 10 | head 1 | head 10 | ORT net | head 1 / ORT net | head <= min(plain, base) + 1 | plain ms | base ms | head ms | head / base ms | load avg (start / end) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| YuNet | 45.3 | 51.0 | 45.3 | 49.3 | 45.1 | 51.8 | 23.9 | 1.88 | **no** | 7.3 | 10.1 | 7.5 | 0.741 | 2.7 / 2.6 |
| AuraFace | 358.4 | 361.8 | 285.2 | 290.6 | 354.3 | 356.1 | 378.9 | 0.94 | **no** | 82.8 | 132.7 | 81.9 | 0.617 | 2.6 / 3.0 (over) |
| MiniFASNet v2 | 11.0 | 12.9 | 10.2 | 11.8 | 11.0 | 11.7 | 13.8 | 0.80 | yes | 2.4 | 2.5 | 2.4 | 0.949 | 2.8 / 2.8 |
| RTMPose-t | 35.4 | 38.2 | 34.1 | 36.6 | 33.0 | 34.1 | 29.6 | 1.11 | yes | 9.2 | 12.7 | 9.7 | 0.767 | 2.8 / 2.9 |
| RF-DETR nano fp32 | 155.1 | 164.0 | 146.9 | 155.0 | 147.1 | 150.6 | 164.2 | 0.90 | yes | 115.4 | 175.2 | 115.7 | 0.660 | 2.7 / 5.1 (over) |
| RF-DETR nano int8 | 77.5 | 81.6 | 75.4 | 80.2 | 70.5 | 73.4 | 97.2 | 0.72 | yes | 73.0 | 131.0 | 73.9 | 0.565 | 2.9 / 4.3 (over) |
| PP-OCRv6 det | 291.8 | 298.7 | 275.9 | 284.4 | 261.8 | 280.0 | 256.4 | 1.02 | yes | 227.9 | 269.6 | 233.7 | 0.867 | 2.5 / 5.0 (over) |
| PP-OCRv5 det | 86.8 | 91.7 | 85.4 | 89.9 | 82.9 | 89.2 | 79.6 | 1.04 | yes | 38.2 | 51.3 | 38.5 | 0.750 | 2.8 / 3.8 (over) |
| PP-OCRv5 rec deva | 23.8 | 26.4 | 21.9 | 23.9 | 21.8 | 22.3 | 29.0 | 0.75 | yes | 12.0 | 16.2 | 12.1 | 0.747 | 2.7 / 2.4 |
| STT int8 | 497.5 | 496.0 | 521.9 | 528.1 | 477.2 | 487.3 | 581.8 | 0.82 | yes | 178.7 | 213.5 | 188.2 | 0.882 | 2.4 / 6.9 (over) |

### Load per model (`uptime` before and after)

- YuNet: load averages: 2.66 3.48 3.73 → load averages: 2.61 3.46 3.72
- AuraFace: load averages: 2.56 3.43 3.71 → load averages: 3.00 3.33 3.63
- MiniFASNet v2: load averages: 2.84 3.29 3.62 → load averages: 2.84 3.29 3.62
- RTMPose-t: load averages: 2.84 3.29 3.62 → load averages: 2.86 3.28 3.61
- RF-DETR nano fp32: load averages: 2.71 3.25 3.60 → load averages: 5.14 3.70 3.72
- RF-DETR nano int8: load averages: 2.91 3.32 3.58 → load averages: 4.26 3.53 3.64
- PP-OCRv6 det: load averages: 2.51 3.21 3.51 → load averages: 5.05 3.54 3.56
- PP-OCRv5 det: load averages: 2.76 3.21 3.44 → load averages: 3.78 3.40 3.50
- PP-OCRv5 rec deva: load averages: 2.71 3.17 3.41 → load averages: 2.45 3.10 3.38
- STT int8: load averages: 2.45 3.10 3.38 → load averages: 6.92 4.16 3.72
