# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.1.0 — 2026-12-05

M1: a CPU-only pure-Rust ONNX runtime over a fixed 61-op set, plus the
`turbonnx` CLI.

### Added

- `turbonnx-onnx`: the inference engine library.
  - Generated ONNX protobuf types (`turbonnx_onnx::onnx`), built with
    `protox` + `prost-build` (no system `protoc`).
  - Path-safe `load_model`: inlines external-data tensors into `raw_data`,
    rejecting any external-data `location` that escapes the model's
    directory.
  - `Session`: validates a model's ops and value graph up front, computes
    an execution order and a per-node eviction plan, then runs it.
  - 61 ops: elementwise and broadcasting, shape/indexing, reductions,
    softmax, layer/batch normalization, matmul/Gemm (on the `gemm` crate),
    convolution/pooling, resize/GridSample, and dynamic int8
    quantization/MatMulInteger/ConvInteger. See `tools/m1_ops.txt`.
  - 485 active vendored ONNX node-level backend tests under
    `crates/turbonnx-onnx/tests/data/node/`.
  - Real-model parity with ONNX Runtime 1.32.0 on ten models: eight
    checked element-wise, two (the dynamic-int8 models) checked
    semantically. See `tools/oracle.py`/`tools/fixtures.toml` and
    `crates/turbonnx-onnx/tests/real_models.rs`.
- `turbonnx-cli`: the `turbonnx` binary.
  - `turbonnx info <model> [--json]`: IR version, opsets, inputs/outputs,
    op histogram, and any unsupported ops. Never fails on an unsupported
    op.
  - `turbonnx run <model> --input <name>=<file.pb>... [--out <dir>]`: runs
    a model against serialized tensor inputs and writes each output as a
    `.pb` file, with every output name mapped to a safe filename before
    writing.
  - `turbonnx bench <model> [--dims ...] [--iters] [--warmup] [--seed]
    [--json]`: times a model against seeded uniform inputs.
- `docs/bench/m1.md`: a measured (not targeted) `turbonnx` vs. ONNX
  Runtime 1.32.0 comparison on all ten real models, at their set-0 dims.
