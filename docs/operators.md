# Supported ONNX operators

turbonnx runs 63 operators from the default ONNX domain (`""` or `ai.onnx`). The list below is
the engine's own supported-op list (`SUPPORTED`, internal to the crate, in
[`crates/turbonnx-onnx/src/ops/mod.rs`](../crates/turbonnx-onnx/src/ops/mod.rs); `turbonnx info
<model>` lists any op this build can't run).
[`tools/m1_ops.txt`](../tools/m1_ops.txt) holds the same list, and a test keeps the two equal.

To see whether a model fits, run:

```sh
turbonnx info model.onnx              # lists every node this build cannot run
turbonnx info model.onnx --json | jq .unsupported
```

## How unsupported input is handled

- **Refused, never approximated.** `Session::from_path` checks every node before anything runs. An
  op outside the list, an op from another domain, or an attribute value turbonnx does not implement
  fails with `unsupported op <Op> (domain <d>, opset <n>)`. The CLI exits with code 3.
- **Some limits depend on input shapes.** They can only show up during `run`, with the same
  `Unsupported` error: cubic Resize on a channels-last layout, GridSample on 5-D input, and a
  LayerNormalization scale or bias that varies over the dims before `axis`.
- **The `turbonnx.internal` domain** holds the fused ops the optimiser creates (FusedConv, Gelu,
  QuickGelu, MatMulBias, MatMulIntegerToFloat, DynamicQuantizeMatMul). A model file that uses this
  domain itself is refused.

## Tensor types

f32, f64, i64, i32, i8, u8 and bool (ONNX type codes 1, 11, 7, 6, 3, 2, 9). Inputs, outputs,
initializers and `Cast` targets of any other type (f16, bf16, strings, f8, ...) are not
supported.

## Operator list

"Node tests" is the number of vendored ONNX backend node-test models that contain the operator,
and "Test opsets" lists the `opset_import` versions of those models. Both come from
`crates/turbonnx-onnx/tests/data/node/` (vendored from onnx 1.23.2). They show what is tested,
not a hard limit: turbonnx has no global opset ceiling, and refuses only the cases listed under
"Limits". The ten real models in [benchmarks.md](benchmarks.md) exercise most of these ops at
their own opsets.

### Elementwise math and activations

| Op | Node tests | Test opsets | Limits |
|---|---|---|---|
| Add | 24 | 13–26 | |
| Sub | 41 | 13–27 | |
| Mul | 45 | 14–28 | |
| Div | 52 | 13–28 | |
| Pow | 12 | 13, 15, 18 | |
| Mod | 12 | 28 | |
| Sqrt | 14 | 13–26 | |
| Exp | 16 | 13, 18 | |
| Erf | 1 | 13 | |
| Sin | 2 | 22 | |
| Cos | 8 | 17, 22 | |
| Relu | 1 | 14 | NaN stays NaN, as in ONNX Runtime |
| Sigmoid | 2 | 13 | |
| HardSigmoid | 4 | 22 | |
| HardSwish | 1 | 22 | |
| PRelu | 2 | 16 | |
| Clip | 12 | 13 | |

### Logic and selection

| Op | Node tests | Test opsets | Limits |
|---|---|---|---|
| Not | 3 | 1 | |
| And | 8 | 7 | |
| Equal | 4 | 19 | |
| Greater | 4 | 13 | |
| Less | 14 | 13 | |
| Where | 12 | 13, 16 | |

### Shape, indexing and data movement

| Op | Node tests | Test opsets | Limits |
|---|---|---|---|
| Identity | 20 | 13–27 | |
| Dropout | 0 | — | Inference only: Y is X. The mask output follows ONNX Runtime 1.32 per opset. `training_mode` true with a ratio other than 0 is refused. A `ratio` input must be one value in [0, 1) |
| Constant | 50 | 13–28 | Only `value`, `value_float(s)` and `value_int(s)`; no string or sparse values |
| Cast | 28 | 17–28 | Between the supported tensor types only |
| Shape | 38 | 21–28 | |
| Reshape | 34 | 21–28 | |
| Flatten | 9 | 25 | |
| Transpose | 28 | 23–28 | |
| Squeeze | 2 | 25 | |
| Unsqueeze | 23 | 23–26 | |
| Concat | 39 | 13–28 | |
| Split | 24 | 13, 18, 23 | |
| Slice | 25 | 13–28 | Below opset 10, `starts`, `ends` and `axes` come from attributes, with steps of 1 |
| Gather | 16 | 13, 23, 26 | |
| GatherElements | 3 | 13 | |
| Expand | 10 | 13, 26 | |
| Tile | 2 | 13 | |
| Range | 9 | 17–27 | |
| ConstantOfShape | 3 | 25 | |
| ScatterND | 7 | 18 | |
| TopK | 6 | 24 | |

### Reductions and normalization

| Op | Node tests | Test opsets | Limits |
|---|---|---|---|
| ReduceSum | 35 | 13, 18 | |
| ReduceMean | 12 | 13, 18, 21 | |
| ReduceMax | 25 | 13, 18, 20 | |
| Softmax | 15 | 13, 26 | |
| LayerNormalization | 19 | 17 | Scale and bias may not vary over the dims before `axis` (run time) |
| BatchNormalization | 4 | 15 | |
| InstanceNormalization | 0 | — | f32 only, rank 3 or more (ONNX Runtime registers float only) |
| GlobalAveragePool | 2 | 22 | |

### Matrix products, convolution and pooling

| Op | Node tests | Test opsets | Limits |
|---|---|---|---|
| MatMul | 15 | 13, 26 | |
| Gemm | 11 | 13 | |
| Conv | 9 | 22, 27 | |
| ConvTranspose | 11 | 22 | |
| MaxPool | 19 | 22 | With `storage_order` 0, a window holding NaN can give more NaN outputs than ONNX Runtime does (see [bench/o2.md](bench/o2.md)) |
| AveragePool | 20 | 22 | |

### Resampling

| Op | Node tests | Test opsets | Limits |
|---|---|---|---|
| Resize | 39 | 19 | Opset 10 and later. No `antialias`. No `keep_aspect_ratio_policy` together with `sizes`. Cubic mode needs a channels-first layout (run time). With `align_corners`, follows ONNX Runtime 1.32, which differs from the ONNX reference |
| GridSample | 18 | 22 | Opset 16 and later. No cubic mode. No 5-D (volumetric) input (run time) |

### Dynamic int8 quantization

| Op | Node tests | Test opsets | Limits |
|---|---|---|---|
| DynamicQuantizeLinear | 3 | 11 | |
| MatMulInteger | 1 | 10 | |
| ConvInteger | 2 | 10 | |

## Node test status

`cargo test -p turbonnx-onnx --test node_tests` runs every vendored case. The counts are pinned
in the test, so a case that silently stops running fails it:

- 485 active cases: 468 pass and 17 are known gaps. Dropout and InstanceNormalization have no
  vendored cases yet; the crate's own tests cover them.
- The known gaps are listed in
  [`crates/turbonnx-onnx/tests/node_known_gaps.txt`](../crates/turbonnx-onnx/tests/node_known_gaps.txt).
  15 are features turbonnx refuses (bicubic and volumetric GridSample, antialiased Resize,
  `keep_aspect_ratio_policy`). The other 2 are Resize `align_corners` cases where turbonnx matches
  ONNX Runtime 1.32 and both differ from the ONNX reference.
- The test also checks that every refused known gap fails with `unsupported op`, not with wrong
  numbers.
- Tolerances: `rtol 1e-3`, `atol 1e-5`; integer and bool outputs exact.

## Graph optimiser

At load, the optimiser rewrites some patterns into fused ops. It fires only where ONNX Runtime's
own rewrite would, and refuses where ORT refuses; `conv_prelu` and `conv_swish` are turbonnx's
own, since ORT's CPU fusions take neither. Passes, in order: `const_fold`, `identity` (which also
removes a Dropout whose mask nothing reads), `bn_into_conv`, `conv_bias_add`, `dq_matmul`,
`matmul_bias_add`, `conv_activation`, `conv_prelu`, `conv_swish`, `gelu`, `layer_norm`,
`quick_gelu`, `conv_residual_add`. A last name, `winograd`, is not a rewrite: it lets the session
hold eligible 3x3 Conv weights in Winograd's form (aarch64). `TURBONNX_DISABLE_OPT` turns any of
them off (see [configuration.md](configuration.md)).

## Adding an operator

See [CONTRIBUTING.md](../CONTRIBUTING.md#adding-an-onnx-operator).
