# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.3.0 — 2026-12-08

O2: CPU speed and memory for the ONNX runtime, measured against ONNX Runtime 1.32
(`CPUExecutionProvider`) on the ten real models. The results, per model and per op, are in
`docs/bench/o2.md`; the README's "Speed and memory" section summarises them.

### Added

- `turbonnx bench --profile`: per-op-type time per run, peak RSS after load and after the runs
  (`--json`: `load_max_rss_bytes`, `max_rss_bytes`), and `--inputs <dir>` to time a fixture's
  own `.pb` inputs. `tools/o2_compare.py` runs the same model through turbonnx and ORT and
  writes the per-model and per-op comparison (`--gate` fails on a ratio over the bar). Both
  sides' totals come from fresh unprofiled processes, interleaved; `--json` lists every sample.
- `turbonnx-cpu` kernels:
  - an own NEON f32 SGEMM (MLAS-style blocking, constant B packed at load, fused conv
    epilogue), replacing the `gemm` crate for f32 Conv, MatMul and Gemm on aarch64, except
    weight layers that feed a DynamicQuantizeLinear and products with m ≥ 128 and n ≥ 4096,
    which stay on the `gemm` crate;
  - a packed int8 GEMM (SDOT / I8MM, with a scalar fallback that gives the same integers)
    for MatMulInteger, ConvInteger and the fused dynamic-int8 MatMul;
  - broadcast-pattern elementwise kernels, threaded and in place;
  - direct depthwise conv and 2-D pooling kernels;
  - MLAS's exp, logistic and tanh polynomials (vectorised), a vectorised
    DynamicQuantizeLinear, and a single-row f32 GEMV.
- A load-time graph optimiser (`TURBONNX_DISABLE_OPT=all` turns it off): constant folding,
  BatchNormalization folding, Conv epilogues (bias, Relu, Clip, HardSigmoid, HardSwish,
  Sigmoid, residual Add), GELU, QuickGelu, decomposed LayerNorm and the dynamic-int8 MatMul.
  Fused ops live in the `turbonnx.internal` domain; a model that names that domain itself is
  refused with `Unsupported`.
- A session activation arena that reuses large freed activation buffers across nodes and runs
  (`TURBONNX_ARENA_BYTES=0` disables it; `Session::trim()` frees them to the allocator, which
  may keep them resident rather than return them to the OS). A held block is reused only for a
  request of at least half its size, so a held block is never more than twice the value it
  serves (the effect on RSS is measured on macOS, not on glibc).
- `Session::from_path`: loads a model through a read-only memory map that is released once
  the session is built (the CLI and the tests use it). `load_model` still returns a
  heap-owned model.
- `real_models_thread_invariant`: every output of the ten real models is bit-identical at
  `RAYON_NUM_THREADS=1` and `=8`.
- The real-model gate is `cargo test -p turbonnx-onnx --release -- --ignored`: parity with the
  optimiser on and off (`real_models_match_ort_optimiser_off`), thread invariance, the load-peak
  RSS bar and the arena's repeat runs.

### Changed

- Every op that can be split over independent outputs is threaded (Softmax, LayerNorm,
  Reduce, Resize, GridSample, im2col, Transpose, Slice, the elementwise kernels); a run is
  handed to a pool worker so small nodes do not pay a thread wake-up each. Results are the
  same bits at any thread count.
- Ops take ownership of a value on its last use and reuse its buffer; Reshape, Flatten,
  Squeeze and Unsqueeze copy nothing. Constant int8 and f32 weights are packed at load and
  held once.
- Conv scratch is bounded (1 MiB tiles, freed per conv, never zero-filled).
- Output bits changed against 0.2.0 where a kernel's arithmetic order changed: MLAS's
  exp/tanh/sigmoid, the Gemm m = 1 GEMV, the direct depthwise conv and the own SGEMM. With the
  optimiser on (the default), its fusions also change bits against 0.2.0, as x86 STT shows.
  Every model still meets the M1 correctness bars. With the optimiser off, every other O2 change
  is byte-neutral, checked at 7 checkpoints, task by task (see `docs/bench/o2.md`).
- Relu (alone, fused into a Conv, or in FusedConv) keeps NaN, as ORT does; 0.2.0 gave 0. No
  fixture output changes: the fixtures hold no NaN.
- LayerNorm's multiply-adds are fused only where ORT's build fuses them (aarch64, or x86_64
  with `+fma`), so baseline x86_64 rounds like ORT. aarch64 bits are unchanged.
- The CPU kernels return an error, not a panic, for a wrong buffer length or an overflowing
  geometry. A graph output listed twice is returned twice.

### Known gaps

O2's bars are not loosened. These misses are measured, and each one's next kernel is named, in
`docs/bench/o2.md`.

- **Speed, over 1.10× ORT** (both sides timed unprofiled; two passes, gate / repeat):
  - At 1 thread, in both passes: YuNet 1.15× / 1.12×, AuraFace 1.16× / 1.13×, RTMPose 1.24× /
    1.19×, RF-DETR nano 1.17× / 1.14× and RF-DETR nano int8 1.48× / 1.44×. STT int8 (1.07× / 1.18×)
    is within the bar in one pass only.
  - At default threads, in both passes: MiniFASNet 1.93× / 2.15×, RTMPose 2.37× / 2.26×, RF-DETR
    nano 1.36× / 1.42×, RF-DETR nano int8 2.12× / 2.30×, PP-OCRv5 det 1.12× / 1.22× and PP-OCRv5
    rec 1.42× / 1.29×. AuraFace (1.08× / 1.13×) and STT int8 (1.07× / 1.40×) are within it in one
    pass only.
  - Ratios published earlier in this cycle timed ORT with its profiler on, which slowed ORT by up
    to 2× on small models at default threads; they are superseded.
- **Memory:** YuNet peaks at 1.94× ORT's net RSS (1.88× in the repeat pass). Its freed 6.25 MiB
  activations stay resident in libmalloc. The fix, a planned activation buffer, is for the next
  milestone.
- **x86_64, STT int8:** per-frame argmax 0.9933 against the aarch64 fixture with the optimiser on
  and off, the same as ORT x86 itself and as 0.2.0, so `real_models_match_ort` still misses that
  fixture's 1.0000 bar on x86. The earlier optimiser-on loss (0.9799) came from LayerNorm's fused
  multiply-add on baseline x86, not from the LayerNorms ORT leaves unfused, and is fixed.
- **MaxPool and NaN:** with `storage_order` 0, a NaN in a window gives more NaN outputs than ORT's
  MLAS kernels do; matching ORT needs a port of its per-ISA pooling kernels. Ruled: turbonnx
  keeps its rule; no port.
- **x86 speed** is untuned (0.6–19× ORT on a Kaggle Broadwell Xeon, measured at 8ac4b74); milestone
  X1.

## 0.2.0 — 2026-12-07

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

## 0.1.0 — 2026-12-06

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
