# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.2.0 — unreleased

L1: decoder-only LLMs from Hugging Face safetensors checkpoints, on the CPU in f32, matching
transformers 5.26 layer by layer.

### Added

- `turbonnx-core`: dtypes and mmap-backed tensors.
- `turbonnx-cpu`: f32 kernels for RMS/layer norm, RoPE (default, linear, Llama 3, YaRN,
  partial, proportional; NeoX and interleaved layouts), activations and attention (GQA,
  sliding window, softcap, sinks), checked against transformers' own functions.
- `turbonnx-llm`:
  - safetensors weights, sharded or not; pickle checkpoints are refused;
  - hub fetch (`huggingface.co` over rustls only): resumable full downloads with LFS files
    sha256-checked and the small config and tokenizer files downloaded again on every fetch;
    layer slices cut from range requests over TLS only (not resumable, no hash to check); a
    fetch records each file it writes (`.turbonnx-fetch.json`: size and sha256), refuses a
    directory holding a model-file name it did not record, and replaces or removes only
    recorded files that still match, checked again right before each replace or remove; an
    OS lock per destination; a
    free-disk guard checked before every file (20 GiB, or `TURBONNX_MIN_FREE_GIB`);
  - tokenizers that reproduce transformers byte for byte for the classes transformers 5.26
    builds from `tokenizer.json` as written (`PreTrainedTokenizerFast`, `TokenizersBackend`)
    and for `Qwen2Tokenizer`, `GPT2Tokenizer` and `GemmaTokenizer` with the pipeline they were
    proven on; every other class (`LlamaTokenizer` included) is refused. The tiktoken loader
    has unit tests only;
  - chat templates that reproduce transformers byte for byte or refuse with `Unsupported`
    (templates run under fuel, size and live-memory budgets);
  - a config-driven decoder for the Llama, Mistral, Qwen3, Granite, Seed-OSS, Phi-3 and
    Gemma 4 (text) families, with a KV cache (reused across `chat` turns) and transformers'
    sampling processors; single-row matrix products, the output head and attention run on
    all cores with bit-identical results;
  - `verify`: per-token-row comparison with a `tools/llm_oracle.py dump` (cosine ≥ 0.9999,
    `max|a-b| / max|b_row|` ≤ 1e-3).
- CLI: `turbonnx fetch`, `generate`, `chat` and `verify`.
- Real-model parity (`crates/turbonnx-llm/tests/llm_models.rs`, models in
  `tools/llm_models.toml`): Qwen3-0.6B whole, with 64 greedy tokens identical to
  transformers; Granite-4.2-3B layers 0..4; Gemma-4-12B-it layers 0..6; Seed-OSS-36B-Instruct
  layers 0..2, including a prompt led by its BOS token.
- `tools/llm_oracle.py dump --low-memory`: embeddings and lm_head stay bf16 in memory, compute
  stays f32. Seed-OSS's plain f32 reference was paused by the Mac's memory governor under swap
  pressure from other processes; its reference is dumped this way.
- `docs/bench/l1.md`: measured decode speed at Qwen3-0.6B's shapes on an M2 Pro.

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
