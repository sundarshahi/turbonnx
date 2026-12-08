# turbonnx vs ORT (tools/o2_compare.py)

- Date: 2026-12-07T21:06
- turbonnx: HEAD b41db6d (plus any uncommitted changes), release build
- ORT: 1.32.0, CPUExecutionProvider
- Machine: macOS-27.0.1-arm64-arm-64bit-Mach-O, 10 logical CPUs
- Inputs: each fixture's test_data_set_0; method as in tools/o2_compare.py's docstring

## Summary (median ms; x = turbonnx / ORT)

| model | tnx 1T | ORT 1T | x | tnx default | ORT default | x | load avg (start / end) |
|---|---|---|---|---|---|---|---|
| YuNet | 121.0 | 19.9 | 6.1 | 126.1 | 11.2 | 11.3 | 4.0 / 4.0 |
| AuraFace | 723.2 | 522.5 | 1.4 | 407.0 | 152.4 | 2.7 | 4.0 / 12.5 |
| MiniFASNet v2 | 15.0 | 2.6 | 5.7 | 16.3 | 1.9 | 8.8 | 11.7 / 11.7 |
| RTMPose-t | 46.7 | 16.9 | 2.8 | 46.1 | 6.4 | 7.2 | 11.7 / 11.7 |
| RF-DETR nano fp32 | 2112.1 | 603.3 | 3.5 | 1823.1 | 128.4 | 14.2 | 11.7 / 9.2 |
| RF-DETR nano int8 | 3585.9 | 242.6 | 14.8 | 3656.4 | 69.8 | 52.4 | 9.2 / 5.3 |
| PP-OCRv6 det | 6715.6 | 1365.8 | 4.9 | 5986.1 | 354.9 | 16.9 | 5.3 / 5.3 |
| PP-OCRv5 det | 1713.4 | 125.3 | 13.7 | 1659.1 | 42.8 | 38.8 | 5.3 / 6.3 |
| PP-OCRv5 rec deva | 482.1 | 33.3 | 14.5 | 478.6 | 13.6 | 35.1 | 6.3 / 5.9 |
| STT int8 | 9418.9 | 784.9 | 12.0 | 9186.6 | 195.8 | 46.9 | 5.9 / 5.8 |

## Peak RSS (MiB)

| model | model file | tnx after load | tnx after runs | ORT raw | Python baseline | ORT minus baseline |
|---|---|---|---|---|---|---|
| YuNet | 0.2 | 5 | 63 | 96 | 72 | 24 |
| AuraFace | 248.6 | 753 | 753 | 452 | 62 | 390 |
| MiniFASNet v2 | 1.7 | 9 | 13 | 77 | 63 | 14 |
| RTMPose-t | 12.7 | 44 | 59 | 104 | 64 | 40 |
| RF-DETR nano fp32 | 103.1 | 318 | 366 | 234 | 68 | 167 |
| RF-DETR nano int8 | 27.5 | 90 | 142 | 177 | 68 | 109 |
| PP-OCRv6 det | 59.2 | 185 | 755 | 329 | 72 | 257 |
| PP-OCRv5 det | 4.6 | 20 | 230 | 152 | 72 | 80 |
| PP-OCRv5 rec deva | 7.6 | 30 | 39 | 92 | 63 | 29 |
| STT int8 | 348.4 | 740 | 759 | 639 | 63 | 576 |

turbonnx RSS is from the default-thread bench process.

### Per op type: YuNet

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 53 | 84.6 | 69.9 | 18.3 | 66.2 | 88.7 | 70.3 | 10.0 | 78.6 |
| MaxPool | 4 | 32.7 | 27.0 | 1.0 | 31.7 | 33.1 | 26.3 | 0.3 | 32.8 |
| Add | 2 | 2.1 | 1.7 | 0.1 | 2.0 | 2.1 | 1.7 | 0.1 | 2.1 |
| Relu | 15 | 1.0 | 0.8 | 0.0 | 1.0 | 1.1 | 0.8 | 0.0 | 1.1 |
| Resize | 2 | 0.6 | 0.5 | 0.1 | 0.6 | 0.7 | 0.5 | 0.1 | 0.6 |
| (other 4 op types) | 30 | 0.2 |  | 0.1 |  | 0.2 |  | 0.4 |  |

### Per op type: AuraFace

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 103 | 563.3 | 77.9 | 517.2 | 46.0 | 252.6 | 62.1 | 148.3 | 104.3 |
| PRelu | 50 | 102.4 | 14.2 | 1.5 | 100.9 | 82.2 | 20.2 | 1.2 | 81.0 |
| Gemm | 1 | 41.9 | 5.8 | 1.5 | 40.3 | 40.1 | 9.8 | 0.7 | 39.4 |
| Add | 49 | 15.1 | 2.1 | 0.0 | 15.1 | 16.9 | 4.2 | 0.0 | 16.9 |
| BatchNormalization | 51 | 14.1 | 2.0 | 1.2 | 12.9 | 13.4 | 3.3 | 1.3 | 12.1 |
| (other 2 op types) | 1 | 0.4 |  | 0.0 |  | 0.4 |  | 0.0 |  |

### Per op type: MiniFASNet v2

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| PRelu | 33 | 9.3 | 62.0 | 0.2 | 9.1 | 9.4 | 57.5 | 0.3 | 9.0 |
| Conv | 49 | 4.6 | 30.6 | 2.2 | 2.3 | 5.8 | 35.5 | 1.4 | 4.4 |
| Add | 12 | 0.8 | 5.1 | 0.0 | 0.8 | 0.9 | 5.5 | 0.0 | 0.9 |
| (other 4 op types) | 4 | 0.3 |  | 0.0 |  | 0.3 |  | 0.0 |  |

### Per op type: RTMPose-t

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 38 | 24.9 | 53.3 | 14.4 | 10.4 | 22.1 | 47.9 | 4.7 | 17.4 |
| Mul | 48 | 12.1 | 25.9 | 0.1 | 12.0 | 13.5 | 29.3 | 0.1 | 13.4 |
| Sigmoid | 34 | 4.3 | 9.1 | 1.4 | 2.8 | 4.4 | 9.4 | 0.7 | 3.6 |
| MaxPool | 3 | 3.2 | 6.8 | 0.1 | 3.1 | 3.2 | 7.0 | 0.1 | 3.2 |
| Add | 5 | 0.6 | 1.3 | 0.0 | 0.6 | 0.7 | 1.5 | 0.1 | 0.6 |
| MatMul | 7 | 0.6 | 1.2 | 0.4 | 0.2 | 1.0 | 2.1 | 0.2 | 0.8 |
| GlobalAveragePool | 4 | 0.5 | 1.1 | 0.1 | 0.4 | 0.5 | 1.2 | 0.1 | 0.5 |
| (other 15 op types) | 29 | 0.6 |  | 0.1 |  | 0.7 |  | 0.2 |  |

### Per op type: RF-DETR nano fp32

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Add | 172 | 609.6 | 28.9 | 6.5 | 603.1 | 609.0 | 33.4 | 3.3 | 605.7 |
| MatMul | 129 | 486.5 | 23.0 | 468.0 | 18.6 | 214.7 | 11.8 | 89.7 | 125.0 |
| Mul | 133 | 414.5 | 19.6 | 2.4 | 412.1 | 414.7 | 22.7 | 1.5 | 413.2 |
| Erf | 12 | 179.4 | 8.5 | 22.6 | 156.9 | 175.9 | 9.6 | 4.1 | 171.8 |
| Div | 58 | 174.7 | 8.3 | 0.5 | 174.3 | 183.6 | 10.1 | 0.5 | 183.1 |
| LayerNormalization | 36 | 67.0 | 3.2 | 44.8 | 22.2 | 66.1 | 3.6 | 8.9 | 57.2 |
| Softmax | 16 | 64.2 | 3.0 | 9.0 | 55.2 | 63.5 | 3.5 | 1.9 | 61.6 |
| Conv | 9 | 35.2 | 1.7 | 33.1 | 2.1 | 13.5 | 0.7 | 7.4 | 6.1 |
| Pow | 10 | 21.5 | 1.0 | 0.1 | 21.3 | 22.1 | 1.2 | 0.2 | 21.9 |
| Sub | 13 | 14.8 | 0.7 | 0.4 | 14.4 | 14.6 | 0.8 | 0.4 | 14.3 |
| Slice | 39 | 10.4 | 0.5 | 0.9 | 9.5 | 10.2 | 0.6 | 0.9 | 9.3 |
| GridSample | 2 | 9.1 | 0.4 | 0.8 | 8.4 | 9.5 | 0.5 | 0.5 | 9.0 |
| Gemm | 2 | 4.6 | 0.2 | 1.2 | 3.4 | 4.1 | 0.2 | 0.3 | 3.8 |
| Reshape | 108 | 4.5 | 0.2 | 0.4 | 4.1 | 4.5 | 0.2 | 0.6 | 3.8 |
| Where | 10 | 3.4 | 0.2 | 0.1 | 3.3 | 3.4 | 0.2 | 0.1 | 3.3 |
| Tile | 4 | 3.1 | 0.1 | 0.0 | 3.1 | 3.1 | 0.2 | 0.0 | 3.0 |
| Concat | 94 | 2.1 | 0.1 | 0.8 | 1.3 | 2.1 | 0.1 | 0.6 | 1.5 |
| _session_bookkeeping | 0 | 1.9 | 0.1 | 0.0 | 1.9 | 2.2 | 0.1 | 0.0 | 2.2 |
| Sigmoid | 8 | 1.7 | 0.1 | 0.6 | 1.1 | 1.7 | 0.1 | 0.2 | 1.5 |
| Transpose | 85 | 1.5 | 0.1 | 4.5 | -3.1 | 1.4 | 0.1 | 2.8 | -1.5 |
| ReduceMean | 18 | 0.6 | 0.0 | 1.7 | -1.1 | 0.6 | 0.0 | 0.5 | 0.1 |
| (other 25 op types) | 498 | 2.5 |  | 1.6 |  | 2.5 |  | 1.6 |  |

### Per op type: RF-DETR nano int8

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 103 | 1306.1 | 36.4 | 105.2 | 1200.9 | 1313.7 | 35.9 | 26.1 | 1287.6 |
| Mul | 357 | 802.4 | 22.4 | 2.3 | 800.1 | 837.6 | 22.9 | 1.7 | 835.9 |
| Add | 175 | 606.8 | 16.9 | 1.6 | 605.2 | 619.8 | 17.0 | 1.2 | 618.6 |
| Erf | 12 | 179.3 | 5.0 | 17.2 | 162.1 | 179.7 | 4.9 | 4.0 | 175.7 |
| Div | 58 | 172.4 | 4.8 | 0.4 | 171.9 | 175.7 | 4.8 | 0.5 | 175.2 |
| DynamicQuantizeLinear | 81 | 170.6 | 4.8 | 1.7 | 168.9 | 171.3 | 4.7 | 0.8 | 170.5 |
| ConvInteger | 9 | 93.1 | 2.6 | 9.5 | 83.6 | 92.0 | 2.5 | 3.9 | 88.1 |
| LayerNormalization | 36 | 65.6 | 1.8 | 42.3 | 23.2 | 66.0 | 1.8 | 9.1 | 56.9 |
| Softmax | 16 | 62.1 | 1.7 | 8.3 | 53.8 | 62.9 | 1.7 | 2.0 | 60.9 |
| MatMul | 28 | 53.6 | 1.5 | 41.6 | 12.0 | 58.3 | 1.6 | 9.6 | 48.7 |
| Pow | 10 | 21.6 | 0.6 | 0.1 | 21.5 | 21.6 | 0.6 | 0.2 | 21.4 |
| Sub | 13 | 14.8 | 0.4 | 0.3 | 14.4 | 15.0 | 0.4 | 0.3 | 14.6 |
| Slice | 39 | 10.0 | 0.3 | 0.8 | 9.2 | 8.9 | 0.2 | 0.9 | 8.0 |
| GridSample | 2 | 8.7 | 0.2 | 0.7 | 8.0 | 8.8 | 0.2 | 0.5 | 8.3 |
| Reshape | 109 | 4.3 | 0.1 | 0.3 | 4.1 | 4.4 | 0.1 | 0.7 | 3.8 |
| Where | 10 | 3.4 | 0.1 | 0.1 | 3.3 | 3.6 | 0.1 | 0.1 | 3.5 |
| Cast | 133 | 3.4 | 0.1 | 0.1 | 3.2 | 3.3 | 0.1 | 0.2 | 3.1 |
| Tile | 4 | 3.1 | 0.1 | 0.0 | 3.0 | 3.1 | 0.1 | 0.0 | 3.1 |
| Concat | 94 | 2.1 | 0.1 | 0.6 | 1.6 | 2.1 | 0.1 | 0.7 | 1.5 |
| _session_bookkeeping | 0 | 2.0 | 0.1 | 0.0 | 2.0 | 2.2 | 0.1 | 0.0 | 2.2 |
| Sigmoid | 8 | 1.6 | 0.0 | 0.5 | 1.1 | 1.7 | 0.0 | 0.2 | 1.5 |
| Transpose | 85 | 1.3 | 0.0 | 4.0 | -2.7 | 1.4 | 0.0 | 2.9 | -1.5 |
| ReduceMean | 18 | 0.6 | 0.0 | 1.6 | -1.1 | 0.6 | 0.0 | 0.5 | 0.1 |
| (other 24 op types) | 477 | 2.4 |  | 1.3 |  | 2.4 |  | 1.6 |  |

### Per op type: PP-OCRv6 det

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Conv | 122 | 2692.6 | 40.1 | 1285.8 | 1406.8 | 1860.3 | 31.1 | 332.5 | 1527.9 |
| Add | 174 | 2349.6 | 35.0 | 3.1 | 2346.5 | 2417.2 | 40.4 | 1.4 | 2415.8 |
| Mul | 31 | 673.3 | 10.0 | 1.0 | 672.3 | 705.5 | 11.8 | 0.4 | 705.1 |
| Div | 13 | 441.5 | 6.6 | 0.0 | 441.5 | 467.6 | 7.8 | 0.0 | 467.6 |
| MaxPool | 1 | 216.0 | 3.2 | 3.3 | 212.7 | 220.1 | 3.7 | 0.8 | 219.3 |
| Erf | 13 | 193.8 | 2.9 | 49.2 | 144.6 | 196.3 | 3.3 | 11.5 | 184.8 |
| Identity | 202 | 36.2 | 0.5 | 0.0 | 36.2 | 38.0 | 0.6 | 0.0 | 38.0 |
| ConvTranspose | 2 | 22.3 | 0.3 | 16.8 | 5.5 | 11.1 | 0.2 | 5.1 | 6.0 |
| Resize | 6 | 18.9 | 0.3 | 2.4 | 16.6 | 17.7 | 0.3 | 2.3 | 15.4 |
| ReduceMean | 5 | 9.1 | 0.1 | 1.0 | 8.1 | 9.3 | 0.2 | 0.3 | 9.0 |
| BatchNormalization | 4 | 7.1 | 0.1 | 0.0 | 7.1 | 6.9 | 0.1 | 0.0 | 6.9 |
| Relu | 16 | 4.2 | 0.1 | 1.1 | 3.1 | 3.9 | 0.1 | 0.3 | 3.7 |
| Concat | 2 | 3.0 | 0.0 | 1.8 | 1.2 | 3.0 | 0.0 | 1.2 | 1.8 |
| _session_bookkeeping | 0 | 2.8 | 0.0 | 0.0 | 2.8 | 2.1 | 0.0 | 0.0 | 2.1 |
| Sigmoid | 1 | 0.9 | 0.0 | 0.2 | 0.7 | 0.9 | 0.0 | 0.1 | 0.9 |
| (other 1 op types) | 5 | 0.0 |  | 0.0 |  | 0.0 |  | 0.0 |  |

### Per op type: PP-OCRv5 det

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Add | 117 | 804.8 | 47.0 | 5.4 | 799.5 | 811.3 | 48.9 | 2.7 | 808.6 |
| Mul | 62 | 532.3 | 31.1 | 6.9 | 525.4 | 538.5 | 32.5 | 3.4 | 535.1 |
| Conv | 62 | 306.2 | 17.9 | 103.7 | 202.4 | 255.4 | 15.4 | 31.9 | 223.6 |
| BatchNormalization | 3 | 15.9 | 0.9 | 0.3 | 15.6 | 16.0 | 1.0 | 0.3 | 15.6 |
| Identity | 192 | 12.8 | 0.7 | 0.0 | 12.8 | 12.8 | 0.8 | 0.0 | 12.8 |
| Resize | 6 | 7.0 | 0.4 | 0.9 | 6.1 | 7.1 | 0.4 | 0.9 | 6.2 |
| GlobalAveragePool | 10 | 6.6 | 0.4 | 1.3 | 5.3 | 6.9 | 0.4 | 0.4 | 6.5 |
| ConvTranspose | 2 | 6.0 | 0.4 | 3.3 | 2.7 | 4.4 | 0.3 | 1.4 | 2.9 |
| HardSwish | 24 | 3.6 | 0.2 | 0.0 | 3.6 | 3.7 | 0.2 | 0.0 | 3.7 |
| Sigmoid | 1 | 1.0 | 0.1 | 0.2 | 0.8 | 0.9 | 0.1 | 0.1 | 0.9 |
| _session_bookkeeping | 0 | 0.7 | 0.0 | 0.0 | 0.7 | 0.9 | 0.1 | 0.0 | 0.9 |
| HardSigmoid | 10 | 0.0 | 0.0 | 1.8 | -1.8 | 0.0 | 0.0 | 0.8 | -0.8 |
| (other 2 op types) | 13 | 0.7 |  | 0.6 |  | 0.7 |  | 0.3 |  |

### Per op type: PP-OCRv5 rec deva

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| Add | 114 | 237.2 | 49.2 | 1.5 | 235.8 | 242.4 | 50.6 | 1.5 | 240.9 |
| Mul | 72 | 166.8 | 34.6 | 2.5 | 164.3 | 168.7 | 35.2 | 1.7 | 167.0 |
| Conv | 38 | 68.4 | 14.2 | 27.3 | 41.0 | 58.6 | 12.2 | 8.6 | 50.0 |
| Identity | 191 | 2.5 | 0.5 | 0.0 | 2.5 | 2.5 | 0.5 | 0.0 | 2.5 |
| HardSwish | 28 | 1.3 | 0.3 | 0.0 | 1.3 | 1.3 | 0.3 | 0.0 | 1.3 |
| MatMul | 13 | 0.6 | 0.1 | 0.4 | 0.2 | 1.6 | 0.3 | 0.2 | 1.4 |
| Pow | 5 | 0.6 | 0.1 | 0.0 | 0.6 | 0.6 | 0.1 | 0.0 | 0.6 |
| _session_bookkeeping | 0 | 0.6 | 0.1 | 0.0 | 0.6 | 0.6 | 0.1 | 0.0 | 0.6 |
| GlobalAveragePool | 2 | 0.6 | 0.1 | 0.1 | 0.5 | 0.6 | 0.1 | 0.0 | 0.5 |
| AveragePool | 1 | 0.5 | 0.1 | 0.0 | 0.5 | 0.5 | 0.1 | 0.0 | 0.5 |
| HardSigmoid | 2 | 0.0 | 0.0 | 0.7 | -0.7 | 0.0 | 0.0 | 0.5 | -0.5 |
| (other 17 op types) | 83 | 2.1 |  | 0.3 |  | 2.1 |  | 0.5 |  |

### Per op type: STT int8

| op | nodes | tnx 1T ms | % | ORT 1T ms | gap 1T | tnx def ms | % | ORT def ms | gap def |
|---|---|---|---|---|---|---|---|---|---|
| MatMulInteger | 146 | 4400.6 | 46.7 | 352.2 | 4048.4 | 4297.5 | 46.8 | 82.2 | 4215.3 |
| Mul | 461 | 1504.0 | 16.0 | 2.5 | 1501.5 | 1464.4 | 15.9 | 1.8 | 1462.6 |
| Add | 413 | 1197.8 | 12.7 | 3.0 | 1194.8 | 1185.2 | 12.9 | 1.6 | 1183.6 |
| Div | 113 | 651.0 | 6.9 | 1.7 | 649.4 | 666.5 | 7.3 | 0.7 | 665.8 |
| Pow | 57 | 465.3 | 4.9 | 1.2 | 464.1 | 462.3 | 5.0 | 0.6 | 461.7 |
| Conv | 8 | 299.5 | 3.2 | 264.6 | 35.0 | 149.3 | 1.6 | 63.6 | 85.7 |
| Sub | 57 | 297.7 | 3.2 | 2.0 | 295.7 | 314.2 | 3.4 | 0.7 | 313.4 |
| Erf | 32 | 266.1 | 2.8 | 39.5 | 226.5 | 265.4 | 2.9 | 8.4 | 257.0 |
| DynamicQuantizeLinear | 98 | 171.8 | 1.8 | 1.2 | 170.6 | 168.6 | 1.8 | 0.6 | 168.0 |
| ReduceMean | 114 | 56.9 | 0.6 | 22.9 | 34.0 | 58.0 | 0.6 | 5.0 | 53.0 |
| MatMul | 48 | 48.6 | 0.5 | 32.3 | 16.3 | 98.6 | 1.1 | 8.0 | 90.6 |
| Softmax | 24 | 45.9 | 0.5 | 6.1 | 39.8 | 46.9 | 0.5 | 1.5 | 45.5 |
| Cast | 208 | 9.3 | 0.1 | 0.1 | 9.3 | 10.1 | 0.1 | 0.1 | 10.0 |
| Transpose | 113 | 6.8 | 0.1 | 4.4 | 2.4 | 7.5 | 0.1 | 2.9 | 4.6 |
| _session_bookkeeping | 0 | 5.5 | 0.1 | 0.0 | 5.5 | 6.3 | 0.1 | 0.0 | 6.3 |
| Reshape | 240 | 2.8 | 0.0 | 0.2 | 2.6 | 3.0 | 0.0 | 0.6 | 2.4 |
| Slice | 193 | 0.6 | 0.0 | 0.5 | 0.0 | 0.6 | 0.0 | 1.2 | -0.6 |
| Concat | 96 | 0.3 | 0.0 | 0.3 | 0.1 | 0.4 | 0.0 | 0.6 | -0.2 |
| Shape | 120 | 0.1 | 0.0 | 0.3 | -0.2 | 0.1 | 0.0 | 0.6 | -0.6 |
| LayerNormalization | 0 | 0.0 | 0.0 | 46.0 | -46.0 | 0.0 | 0.0 | 9.9 | -9.9 |
| (other 5 op types) | 1161 | 0.6 |  | 0.2 |  | 0.6 |  | 0.6 |  |

## Run conditions and check against the recon

O2 Task 1 baseline. Run with `tools/.venv/bin/python -I tools/o2_compare.py --threads both --out docs/bench/o2-baseline.md`.

- **uptime:** 20:59, load averages 4.39 / 5.46 / 5.16 at the start; 21:06, 5.85 / 5.80 / 5.48 at the end.
- **What loaded the machine:** a Virtualization.framework VM that was not part of this run held about 2 cores
  throughout. Load peaked at 12.5 during AuraFace and stayed at 11.7 through MiniFASNet and RTMPose.
- **Check against the recon's Summary table (±20%):** 35 of the 40 totals are within the band.
  The five outside it:
  - AuraFace, all four totals, during the load spike: tnx 1T +22%, ORT 1T +35%, tnx default +25%, ORT default +31%.
  - RTMPose-t tnx default: +20.4%.
- **Second full run** (21:06–21:12, load 5.0 rising to 10.7): AuraFace 1T came back within the band (tnx +5%, ORT +9%).
  Its default-thread totals and several ORT default totals (STT +91%) drifted further, so this first run is the one kept.
- **Default-thread figures are the most load-sensitive.** Compare them only against runs made at a similar load.
- **turbonnx RSS:**
  - "after load" is read before the inputs are built.
  - "after runs" is the peak over 2–3 warm-ups plus 5–7 timed runs. The recon measured a single run.
  - So these differ from the recon's `/usr/bin/time` figures. Examples: YuNet 5 / 63 MiB here against 18 / 43 MiB in the recon;
    STT 740 / 759 MiB against 995 / 1145 MiB.
  - For a single-run peak to set beside the recon's, run `turbonnx bench --warmup 0 --iters 1`.
