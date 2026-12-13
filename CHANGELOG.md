# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## 0.4.0 — unreleased

G1: ARM speed and memory for Graviton2-class CPUs, run-time ISA levels, hardening for untrusted
model files, and LLM decode work. Speed and memory results: `docs/bench/g1.md`.

### Changed (breaking)

- turbonnx-onnx: the generated ONNX protobuf types (`onnx`) and the kernels (`ops`) are no
  longer public API, so a prost upgrade is no longer a semver break. Load models with
  `Session::from_path` / `Session::from_path_with_options`, or from memory with the new
  `Session::from_bytes`; inspect one with the new `ModelInfo::from_path`; read and write `.pb`
  tensors with `Tensor::from_pb_bytes` / `Tensor::to_pb_bytes`. `Session::new`,
  `Session::with_options`, `Tensor::from_proto` and `Tensor::to_proto` still exist for the
  crate's own tests but are hidden and not covered by semver.
- turbonnx-onnx: `Session::graph_inputs()` returns `Vec<ValueInfo>` (name, ONNX element type
  code, declared dims as `Dim::Fixed` / `Dim::Symbolic` / `Dim::Unknown`).
- turbonnx-onnx: `check_tensor_bytes` and `MAX_TENSOR_BYTES_ENV` moved to the crate root (they
  were under `ops`); `MAX_SESSION_BYTES_ENV` is new there.
- `TurbonnxError` (turbonnx-onnx and turbonnx-core) is `#[non_exhaustive]`: a `match` on it
  needs a `_` arm.
- turbonnx-onnx: going over a memory limit is the new `TurbonnxError::Budget { what, needed, used,
  limit, kind }` instead of `Shape`: `kind` is `BudgetKind::Session` for the session budget
  (`SessionOptions::max_session_bytes` / `TURBONNX_MAX_SESSION_BYTES`) and `BudgetKind::Tensor` for
  the per-tensor cap (`TURBONNX_MAX_TENSOR_BYTES`). The messages are unchanged, except that a tensor
  whose byte count overflows `usize` is now reported in bytes, saturated at the `u64` maximum
  (18446744073709551615 on 64-bit hosts), instead of as an element count and element size. `Budget`
  is `#[non_exhaustive]` too, so a pattern on it needs `..`. A malformed `TURBONNX_MAX_TENSOR_BYTES`
  value is still `Shape`.
- turbonnx-onnx: on Unix, external data is opened one path component at a time without
  following symbolic links, so a symbolic link anywhere on an external-data path is refused,
  including one that points within the model directory. Copy the file into place instead of
  linking it. (Directories on the path need only search permission, as before.) An
  external-data file with another hard link is refused too.
- turbonnx-onnx: a model that declares more memory than the session budget (by default the
  host's memory limit) now fails to load or run where it used to allocate.
- turbonnx-cpu: `Epilogue` has two new variants, `PRelu(Arc<[f32]>)` and `Swish`, so it is no
  longer `Copy`, and neither are `GemmEpilogue` and `Sgemm`, which hold one. `Epilogue::apply`
  takes the output channel of the values (`apply(&self, x, channel)`), and
  `depthwise_conv2d_f32` takes the epilogue by reference (`&Epilogue`).
- turbonnx-cpu: `packed_bytes(rows, k)` drops its `a` argument: every packing of A or B now
  takes the same bytes.
- turbonnx-llm: `Stop` has a new variant, `String(String)` (the decoded text reached a stop
  string), so it is no longer `Copy`, and `Stop::as_str` takes `&self`.
- turbonnx-llm: `Generation` has a new public field, `lookup: Option<LookupStats>`, so a struct
  literal of it needs the field.
- turbonnx-cpu: `UnaryOp` (public since 0.3.0) has a new variant, `ErfFused` (MLAS's fused Erf
  body), so an exhaustive `match` on it written for 0.3.0 no longer compiles, and `Gelu` has a new
  field, `fused_erf`, so a 0.3.0 `Gelu` literal or pattern without `..` no longer compiles either.
- `#[non_exhaustive]`: turbonnx-cpu's `Epilogue`, `isa::Level`, `isa::Caps`, `Layout`, `par::Work`
  and `UnaryOp`, and turbonnx-llm's `Stop` and `Control`. A `match` on one of the enums needs a
  `_` arm, and a `Caps` is built from `Caps::default()` (or `isa::detected()`) with its fields set
  one by one, not with a struct literal. Later variants, and later `Caps` fields (X1's x86
  features), are then not a break. The attribute does not reach the fields of an existing variant:
  a new field on one (`UnaryOp::Gelu`, `HardSigmoid` or `Clip`, or a tuple variant such as
  `Epilogue::Clip`) is still a break.
- CLI: `generate` and `chat` sample as the model's `generation_config.json` asks when no
  sampling flag is given (Qwen3-0.6B: temperature 0.6, top-k 20, top-p 0.95). They were greedy
  by default. `--greedy` restores a plain argmax.

### Added

- Run-time ISA levels: kernels pick NEON, SDOT or I8MM by the CPU, `TURBONNX_ISA` caps the
  level (`scalar`, `neon`, `dotprod`, `i8mm`), and `turbonnx isa` prints the detected and
  effective levels. Whole models give the same bits at every level a CPU can run.
- turbonnx-onnx: `SessionOptions`, passed to `Session::from_path_with_options` or
  `Session::from_bytes`:
  - `max_session_bytes`: a per-session memory budget over the weights the session keeps and
    the values a run holds at once, checked before each weight and each op's buffers are
    allocated. The default is `TURBONNX_MAX_SESSION_BYTES`, else the host's memory limit
    (physical RAM, or the cgroup limit on Linux when lower).
  - `prefer_speed`: hold every eligible 3x3 convolution's weight in Winograd's form, for more
    resident memory (AuraFace on an M2 Pro: 1.16x faster at 1 thread, 1.20x at default threads,
    load peak 333 to 408 MiB). `turbonnx bench --prefer-speed` builds the session this way.
- turbonnx-onnx: `Session::from_bytes(bytes, options)` builds a session from a model held in
  memory; a model that stores tensors as external data is an error there (load it with
  `Session::from_path`).
- turbonnx-onnx: `ModelInfo` (IR version, opsets, declared inputs and outputs, an op histogram,
  and the ops this build can't run), `ValueInfo`, `Dim` and `BudgetKind`, all
  `#[non_exhaustive]`. `ModelInfo::from_path` maps the file, so describing a model does not
  read its weights into memory.
- ONNX operators: Dropout (inference only; the mask follows ONNX Runtime 1.32 per opset),
  InstanceNormalization (f32), and Slice at opsets 1-9. 63 operators in all.
- Optimiser passes `matmul_bias_add`, `conv_prelu` and `conv_swish`; the `identity` pass also
  removes a Dropout whose mask nothing reads; `TURBONNX_DISABLE_OPT=winograd` turns Winograd off.
- Fuzz targets under `fuzz/` (cargo-fuzz): `parse`, `load_and_run` and `kv_cache_load`. Their
  bodies also run as seeded mutation tests in `cargo test`.
- CLI, LLMs:
  - `--greedy`; `--temperature`, `--top-k` and `--top-p` override `generation_config.json` one
    by one.
  - `--template-arg NAME=VALUE` and `--tools FILE` pass chat-template variables and tool
    schemas, as `apply_chat_template` does.
  - `--think-budget N` forces the family's own end of thinking after N thinking tokens (Qwen3,
    Granite, Seed-OSS, Gemma 4).
  - `--stop TEXT` (repeatable) ends generation on a decoded string; `--json` gains
    `stop_reason` and the `stop` value `stop_string`.
  - `--prompt-cache FILE` keeps a prompt's keys and values on disk, checked against a
    fingerprint of the model's weights, config and tokenizer and a sha256 over the file;
    `--json` gains `reused` and `ttft_ms`.
  - `--lookup K` (1-15): prompt-lookup decoding, greedy only. On aarch64 the output is exactly
    the plain greedy run's. `--json` gains `lookup` and `decode_ms`.
  - `chat --json` prints each turn as `generate --json`'s object.
  - `turbonnx bench <model dir>` times one LLM forward per row count (`--rows`, `--context`,
    `--all-logits`) and prints each count's ratio to the first.
- turbonnx-llm: `Decoder::generate_controlled` (a control hook that can force tokens or stop),
  `Decoder::generate_lookup`, `Decoder::forward_rows`, `ChatTemplate::render_with`,
  `StopStrings`, `ThinkBudget`, `SamplerConfig::GREEDY`, `SamplerConfig::from_model_dir`,
  `KvCache::save` / `load`, and `ModelFingerprint`.
- turbonnx-cpu: `softmax_rows_guarded_f32` and `softmax_row_guarded_ref`, the Softmax run where a
  DynamicQuantizeLinear reads the output (each row's own left-to-right sum; four rows per NEON
  vector with the same bits as the one-row reference).
- turbonnx-cpu: `exp_cr_f32` and `exp_cr_in_place`, a correctly rounded f32 exp (checked on every
  input in [-112, 0] and (0, 89]), so its bits are the same on every host; the guarded Softmax
  takes its exponentials from it.
- `turbonnx bench --profile --json` gains `node_profile` (each node's median ms);
  `tools/transpose_census.py` finds Transpose pairs that cancel.
- Public docs (`docs/`), CONTRIBUTING, SECURITY and a code of conduct; a `cargo deny` CI job
  (licences, bans, sources; advisories reported without blocking), issue and pull request
  templates, and Dependabot.
- Every crate's manifest has a description and the repository URL, and every crate's package
  carries LICENSE-MIT, LICENSE-APACHE and the README (and NOTICE for turbonnx-cpu and
  turbonnx-onnx). The turbonnx-onnx and turbonnx-cpu packages no longer ship their test data.

### Changed

- `fetch` waits up to 1 s for its destination's lock before reporting another fetch: a
  process spawned by another thread can hold a copy of the lock until its exec.
- aarch64 kernels: an SDOT int8 GEMM on MLAS's N1 blocking; quantisation straight into packed
  A and shared DynamicQuantizeLinear inputs; NEON erf with unchanged bits; MLAS's softmax;
  Winograd F(2x2, 3x3) for 3x3 convolutions within a memory budget of about 3/10 of the f32
  weights; PRelu, Swish and Add-HardSwish conv epilogues; MaxPool windows; MatMul + bias fused
  into the SGEMM epilogue; Transpose, Tile, Where and Concat copy kernels; ConvTranspose
  transposes its weight once; DynamicQuantizeLinear-feeding convolutions run on the own SGEMM.
- Planned activation slots (ONNX Runtime's "memory pattern"): the first run of an input shape
  learns each buffer's size and lifetime, and later runs of that shape replay a packed plan.
- Every kernel split asks one calibrated work floor for its part count.
- `Session::trim()` also returns glibc's free memory to the OS (`malloc_trim`).
- LLM decode: the output head writes logits without a zero-fill, NEON q·k in attention, a
  partial top-k sampler, single-row products split across every thread, and, on aarch64, a
  kernel for 2 to 16 rows that reads each weight row once and keeps each row's single-row bits.
- Output bits change against 0.3.0 where an arithmetic order changed (the full audit is in
  `docs/bench/g1.md#bits`):
  - with the optimiser on or off: the MLAS softmax on Softmax nodes that don't feed a
    DynamicQuantizeLinear (RF-DETR fp32, PP-OCRv5 rec); HardSwish multiplying by 1/6, as ORT's
    HardSigmoid does (PP-OCRv5 det and rec); the DynamicQuantizeLinear-feeding convolutions on the
    own SGEMM (STT int8);
  - with the optimiser on only: Winograd convolutions, the PRelu, Swish and Add-HardSwish conv
    epilogues, and MatMul + bias in the SGEMM epilogue;
  - LLM products of 2 to 16 rows on aarch64.

  The reference models still meet their correctness bars.
- The int8 speech model's correctness bar is margin-based: every frame where ORT's margin over
  our token is at least 0.5 must take ORT's token, at least 0.99 of all frames must, and each
  row's greedy CTC sequence may differ from ORT's by at most one token edit per exempt frame. It
  was exact per-frame agreement. In int8 a near-tie frame is a rounding coin flip that ORT's own
  unfused and threaded runs disagree on, so an exact bar tracked last-bit noise, not
  correctness.

### Security

- A per-session memory budget (see Added); every initializer, dense or sparse, is charged from
  its declared shape before it is decoded.
- Constant folding folds only ops it can estimate and spends at most 2^28 multiply-adds per node
  and 2^30 per load; its temporaries count against the session budget. A load from a file or
  from bytes that folded constants and then went over the budget with its packed weights is
  loaded once more without folding.
- A panic inside turbonnx during an ONNX load or run is returned as `Err(Model)` (not with
  `panic = "abort"`).
- External data: checked on the opened file (a regular file inside the model directory; on Unix and
  Windows also one hard link and the same device and inode), never opened through a symbolic link on
  Unix, and a FIFO never blocks the load. Attribute tensors stored as external data are loaded too.
- A duplicate initializer name, and an `int32_data` value out of range for an 8-bit tensor, are
  errors; an empty output whose other dims overflow is an error, not a panic.
- `dql::quantize` and `gemm_checked` check their buffers with `assert!` in release builds.
- serde_json 1.0.157 and serde 1.0.230 (RUSTSEC-2026-0649, -0650, -0659 and the yanked serde
  1.0.229). A test feeds every JSON loader 100,000 levels of nesting.

### Known gaps

G1's bars are not loosened. Each miss is measured, with its per-op gaps and next lever, in
`docs/bench/g1.md` (Apple M2 Pro, two passes, ORT 1.32 unprofiled; pass 1 / pass 2).

- **Speed, over 1.00× ORT in both passes:**
  - Full M2 at 1 thread: YuNet 1.03× / 1.01×, RTMPose 1.13× / 1.13×, RF-DETR nano int8 1.13× / 1.16×,
    STT int8 1.05× / 1.06×.
  - Full M2 at default threads: MiniFASNet 1.88× / 2.16×, RTMPose 1.90× / 1.73×, RF-DETR nano int8
    1.48× / 1.18×, PP-OCRv5 rec 1.31× / 1.10×. Within it in one pass only: RF-DETR nano 1.02× / 0.94×,
    PP-OCRv5 det 1.15× / 0.91×, STT int8 1.11× / 1.00×. Pass 1 ran at a 1-minute load over 3 from RF-DETR
    nano int8 on.
  - N1-2T (`TURBONNX_ISA=dotprod`, 2 threads): RTMPose 1.09× / 1.19×, RF-DETR nano int8 1.16× / 1.15×,
    STT int8 1.08× / 1.08× (ORT keeps I8MM on the int8 rows, so they are pessimistic).
  - Default threads are slower than 6 threads on RTMPose (1.11×; bar 1.05×).
  - Levers: the Softmax and Erf of the int8 models keep their arithmetic for the int8 bars (Softmax up to
    +40 ms and Erf 1.76× ORT at 1 thread on RF-DETR int8); STT's 8 f32 convs on the own SGEMM (1.10× ORT);
    NCHWc direct conv for RTMPose; small-node threading for MiniFASNet and RTMPose.
  - AuraFace's Winograd reaches 1.35× / 1.46× over Winograd off (target 1.45× / 1.6×) within the load-peak
    bar; `prefer_speed` reaches 1.57× / 1.76× at a 408 MiB load peak.
  - RTMPose's multi-thread times move by up to 9% with code layout alone (a no-op change).
- **Memory:** YuNet's load + 1 run is 1.50× ORT's net RSS at 2 threads and 1.86× at default threads (bar
  1.2×); plain allocation measures the same. Peak RSS after 10 runs exceeds load + 1 run + 1 MiB on 10 of
  20 cells natively (up to 18 MiB, PP-OCRv6 det); 0.3.0 and plain allocation grow too, and runs 10 to 30
  stay flat.
- **UNVERIFIED:**
  - Real Graviton2 (t4g) speed and memory: nothing ran on one (milestone P1's real-host check).
  - Linux/glibc: the planned container check did not run (the local container engine was
    unavailable). The glibc bytes-in-use plateau guard, the page-size check, glibc-vs-macOS output
    md5s, the full-depth lookup row identity and VmHWM stay unverified; `docs/bench/g1.md` says how
    to run them.
  - LLM decode changes against real checkpoints (synthetic weights only).
  - FreeBSD and NetBSD path walks (compile-checked in CI only).
- **Coverage of the ISA arms** is a manual CI job that skips two qgemm tests too slow under
  instrumentation (they still run in normal CI). Its run covers 100 % of the i8mm and scalar qgemm arms'
  lines and 92.7 % of the dotprod arm's.
- **x86_64** speed is untuned (milestone X1).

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
