# Architecture

turbonnx is one Cargo workspace of five crates. Two front ends, ONNX and LLM, share one CPU
kernel crate. Nothing in the build is C or C++.

```
turbonnx-cli ──► turbonnx-onnx ──► turbonnx-cpu ──► turbonnx-core
      │                                ▲
      └────────► turbonnx-llm ─────────┘
```

## Crates

| Crate | Owns | Main public items |
|---|---|---|
| [`turbonnx-core`](../crates/turbonnx-core/src/lib.rs) | dtypes, the shared error type, mmap-backed tensors for the LLM path | `DType`, `Tensor`, `Storage`, `TurbonnxError` |
| [`turbonnx-cpu`](../crates/turbonnx-cpu/src/lib.rs) | CPU kernels and run-time ISA detection | `Sgemm`, the int8 GEMM in `qgemm`, `depthwise_conv2d_f32`, `max_pool2d_f32`, `avg_pool2d_f32`, elementwise kernels, `exp_f32`/`erf_f32`/`tanh_f32`/`sigmoid_f32`, `rms_norm`, `layer_norm`, `rope_apply`, `attention`, `isa` |
| [`turbonnx-onnx`](../crates/turbonnx-onnx/src/lib.rs) | ONNX protobuf types (internal), the loader, the optimiser, the 63 ops, the activation arena, the memory budget, `Session` | `Session`, `SessionOptions`, `Tensor`, `DType`, `ModelInfo`, `ValueInfo`, `Dim`, `TurbonnxError`, `BudgetKind`, `check_tensor_bytes`, `isa` |
| [`turbonnx-llm`](../crates/turbonnx-llm/src/lib.rs) | safetensors weights, hub fetch, tokenizers, chat templates, the decoder, sampling, prompt lookup, generation controls, parity checks | `Decoder`, `KvCache`, `Tokenizer`, `ChatTemplate`, `Message`, `Sampler`, `SamplerConfig`, `Control`, `Stop`, `StopStrings`, `ThinkBudget`, `ModelFingerprint`, `fetch`, `verify` |
| [`turbonnx-cli`](../crates/turbonnx-cli/src/main.rs) | the `turbonnx` binary | `info`, `run`, `bench`, `isa`, `fetch`, `generate`, `chat`, `verify` |

Outside the crates:

- [`tools/`](../tools/) is Python, used only for testing and measurement: `oracle.py` writes
  ONNX Runtime reference outputs, `llm_oracle.py` dumps transformers hidden states,
  `o2_compare.py` benchmarks against ORT, and `vendor_node_tests.py` vendors the ONNX node
  tests. Nothing in `tools/` ships.
- [`vendor/minijinja/`](../vendor/minijinja/) is MiniJinja 3.1.0 with patches that bound
  recursion, size and memory and match Python's Jinja2 (see its `PATCHES.md`).
- [`docs/superpowers/`](superpowers/) holds the design specs and step-by-step plans the project
  was built from, one pair per milestone (see [docs/README.md](README.md)).

## The ONNX path

### Load

`Session::from_path(path)` (or `from_path_with_options(path, SessionOptions)`):

1. **Map the file.** The model file (and any external-data file) is mapped read-only. Protobuf
   decoding is done by `prost`, with types generated at build time by `protox` + `prost-build`
   from [`proto/onnx.proto3`](../crates/turbonnx-onnx/proto/onnx.proto3), so no system `protoc`
   is needed.
2. **Resolve external data.** A tensor stored outside the model must name a relative path, with
   no `..` and no root, that stays inside the model's directory, and must be a regular file. On
   Unix it is opened one path component at a time without following symbolic links; on Unix and
   Windows it must have no other hard link (see [security.md](security.md#files-and-paths)).
3. **Validate.** Every node is checked before anything runs: each op is in the
   default domain and implemented, its attributes are supported, every input is produced by
   something, outputs are unique (the graph is SSA), and there is no cycle. The first failure is
   returned; `turbonnx info` lists them all.
4. **Decode initializers one at a time.** Each encoded weight is dropped, and its pages of the
   mapping released, right after it is decoded. Loading peaks near 1× the weight bytes.
   (`Session::from_bytes`, which builds a session from a model held in memory, copies what it
   keeps, so the caller's bytes and the session coexist until the caller drops them.) Every
   weight is charged to the session's memory budget before it is decoded.
5. **Optimise.** See below.
6. **Plan.** An execution order and, per position, the values to drop after it.
7. **Prepack.** Constant MatMul, Gemm and Conv weights are packed once into the layout their
   kernel reads, and held once however many nodes read them. On aarch64, eligible 3x3
   convolutions hold their weight in Winograd's form instead, within a memory budget of about
   3/10 of the model's f32 weights unless `SessionOptions::prefer_speed(true)` lifts it.

`ModelInfo::from_path` reads the same file without building a session (IR version, opsets,
inputs and outputs, an op histogram, the ops this build can't run); `turbonnx info` prints it.

### Optimise

[`optimize/`](../crates/turbonnx-onnx/src/optimize/) rewrites the graph at load, following ONNX
Runtime's own rewrite rules and levels:

- level 1, repeated until nothing changes (at most 10 rounds): constant folding, Identity
  removal, BatchNormalization folded into Conv, Conv + bias Add;
- level 2: the dynamic-int8 MatMul (DynamicQuantizeLinear → MatMulInteger → scale), MatMul + bias
  Add, Conv + activation (Relu, Clip, HardSigmoid, HardSwish, Sigmoid), Conv + PRelu, Conv + Swish
  (Sigmoid·Mul), GELU, decomposed LayerNorm, QuickGelu;
- level 3: Conv + residual Add + activation (HardSwish included).

Constant folding keeps a folded result only up to 64 MiB, folds only ops it can estimate, and
bounds its work: at most 2^28 multiply-adds per node and 2^30 per load. A fold that would go
over the session's memory budget is skipped, and the node runs with the graph. Conv + PRelu and
Conv + Swish are turbonnx's own; ORT's CPU fusions take neither. Fused nodes live in the
`turbonnx.internal` domain. `TURBONNX_DISABLE_OPT` turns passes off,
which is how the test suite proves the optimiser does not change correctness.

### Run

`Session::run(inputs)` walks the planned order and dispatches each node to its op in
[`ops/`](../crates/turbonnx-onnx/src/ops/).

- **Ownership.** At a value's last use, the op receives it owned and may reuse its buffer.
  Reshape, Flatten, Squeeze and Unsqueeze copy nothing.
- **Activation reuse.** The session keeps large activation buffers between runs instead of
  returning them to the allocator. In unreleased G1 work this is a planned scheme
  (ONNX Runtime's "memory pattern"): the first run of an input shape records each buffer's size
  and lifetime, a plan packs buffers whose lifetimes do not overlap into shared slots, and later
  runs of that shape replay the plan. A mismatch falls back to plain allocation, never to a
  wrong-sized buffer. `TURBONNX_ARENA_BYTES` caps it; `Session::trim()` frees it (on glibc it
  also hands glibc's free memory back to the OS).
- **Memory budget.** Each buffer an op allocates through the shared size check (its outputs
  among them) is charged to the session's budget before it is allocated, and released after its
  last reader; see
  [configuration.md](configuration.md#memory-limits).
- **Concurrency.** `Session` is `Sync`. Many threads may call `run` on one session at once. Only
  one run at a time uses the session's reused buffers; a run that overlaps it allocates plainly.
- **Profiling.** `Session::run_profiled` returns per-node kernel times; `turbonnx bench --profile`
  uses it.

## Kernels (`turbonnx-cpu`)

| Kernel | aarch64 | x86_64 |
|---|---|---|
| f32 MatMul, Gemm, Conv | Own SGEMM: MLAS blocking ported from ONNX Runtime, NEON micro-kernel, constant B packed at load, fused bias/activation/residual epilogue. Exceptions stay on the `gemm` crate: MatMul and Gemm weight layers that feed a DynamicQuantizeLinear (for int8 parity), and tall, wide products (m ≥ 128 and n ≥ 4096). | `gemm` crate (its own AVX2/FMA dispatch) |
| int8 MatMulInteger, ConvInteger, fused dynamic-int8 MatMul | Packed int8 GEMM: I8MM (SMMLA) or SDOT kernel by ISA level, MLAS work partition; a scalar kernel gives the same integers | scalar kernel |
| Depthwise conv, MaxPool, AveragePool | Direct NEON kernels | portable versions |
| Elementwise, Softmax, Erf, Sigmoid, Tanh | Broadcast-pattern kernels, in place; MLAS polynomials for exp, erf, logistic, tanh | portable versions |
| 3x3 Conv (eligible shapes) | Winograd F(2x2, 3x3), weight held in Winograd's form | im2col + `gemm` crate |
| LLM: matmul, norms, RoPE, attention | f32, threaded by output. 1 to 16 rows with more than 256 outputs run turbonnx's own kernel, where each row has a single-row product's bits; NEON q·k in attention | `gemm` crate for matmul; portable rest |

Every kernel that has a NEON version also has a portable one that computes the same bits. The
level is chosen at run time from `isa::caps()`, which is the detected level capped by
`TURBONNX_ISA`. One binary serves every CPU of an architecture; there is no cargo feature, no
`-C target-cpu` and no second build.

x86_64 kernels (AVX2, AVX-512, VNNI) are milestone X1. Today x86 runs correct but untuned code.

## Threading and determinism

- All parallel work runs on Rayon's current pool: the global one, which `RAYON_NUM_THREADS`
  sizes, or an application's own pool when it calls turbonnx inside `ThreadPool::install`.
  turbonnx never builds or resizes a pool itself.
- Matrix products, convolutions and every op that splits over independent outputs
  (elementwise, Softmax, LayerNorm, Reduce, Resize, GridSample, pooling, Transpose, Slice,
  DynamicQuantizeLinear) are threaded.
- No split divides one reduction, so results are the same bits at 1 thread and at N threads. A
  real-model test checks this on all ten models.
- A lone run is handed to a pool worker, so each kernel's parallel region starts inside the
  pool. Overlapping runs share the pool kernel by kernel.

## Errors

- Library code returns `Result`. turbonnx-onnx's `TurbonnxError` has `Io`, `Model`,
  `Unsupported`, `Shape`, `Type` and `Budget`; turbonnx-core's (which turbonnx-llm re-exports)
  has `Network` in place of `Budget`. Both enums are `#[non_exhaustive]`.
- Every size computed from a model goes through checked arithmetic, and every tensor-sized
  allocation through one gate (`check_tensor_bytes`) that enforces `TURBONNX_MAX_TENSOR_BYTES`
  per tensor and the session's memory budget. Going over either is `Budget`, whose `kind` says
  which.
- `Session::from_path`, `from_path_with_options`, `from_bytes` and `run` catch a panic inside
  turbonnx and return it as `Err(Model)`, unless the program is built with `panic = "abort"`.
  The LLM path has no such boundary.
- CPU kernels return an error, not a panic, for a wrong buffer length or an overflowing
  geometry.
- The CLI maps `Unsupported` to exit code 3 and everything else to 1.

## The LLM path

1. **Config.** `config.json` becomes a per-layer spec (`ModelSpec`, `LayerSpec`) that follows
   the transformers class of the architecture. Anything unknown is `Unsupported`.
2. **Weights.** safetensors files are memory-mapped. Layers are widened to f32 at load;
   embeddings and the output head stay in their stored dtype.
3. **Tokenizer.** `tokenizer.json` through the `tokenizers` crate (without its C dependencies),
   or `tiktoken.model`. Classes transformers rebuilds itself are accepted only with a proven
   pipeline ([`proven_tokenizers.json`](../crates/turbonnx-llm/src/proven_tokenizers.json)).
4. **Chat template.** Rendered by the patched MiniJinja plus a Python-compatibility layer
   (`pyjinja.rs`), on its own 64 MiB stack, under depth, size, memory and work limits.
5. **Decode.** Pre-norm attention and gated MLP blocks with each family's extras, an f32 KV cache,
   and transformers' sampling processors. A control hook can force tokens (the thinking budget)
   or stop (stop strings); prompt lookup verifies up to 15 drafted tokens in one forward; the
   KV cache can be saved to a file and reloaded (`--prompt-cache`).
6. **Verify.** `turbonnx verify` compares every layer's hidden states with a transformers dump
   from `tools/llm_oracle.py`.

Details: [llm.md](llm.md).
