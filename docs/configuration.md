# CLI and configuration

This page covers the `turbonnx` command line, the environment variables the engine reads, and
the variables only the test suite reads. Everything here is taken from
[`crates/turbonnx-cli/src/main.rs`](../crates/turbonnx-cli/src/main.rs) and the code that reads
each variable. `turbonnx <command> --help` prints the same flags.

## CLI

```
turbonnx info     <model> [--json]
turbonnx run      <model> --input <name>=<file.pb>... [--out <dir>]
turbonnx bench    <model.onnx> [--dims k=v,...] [--iters 20] [--warmup 3] [--seed 0]
                          [--inputs <dir>] [--profile] [--prefer-speed] [--json]
turbonnx bench    <model-dir> [--rows 1,2,4,8,16] [--context 512] [--all-logits]
                          [--iters 20] [--warmup 3] [--seed 0] [--json]
turbonnx isa
turbonnx fetch    <owner/name> [--revision main] [--layers 0..N | --no-weights] [--out <dir>]
turbonnx generate <model-dir> (--prompt <text> | --chat <text>) [--max-tokens 128]
                          [sampling flags] [control flags] [--prompt-cache <file>]
                          [--lookup <K>] [--json]
turbonnx chat     <model-dir> [--max-tokens 512] [sampling flags] [control flags]
                          [--prompt-cache <file>] [--lookup <K>] [--json]
turbonnx verify   <model-dir> --oracle <dump.safetensors> [--json]

sampling flags: [--temperature T] [--top-k K] [--top-p P] [--min-p 0] [--seed 0] [--greedy]
control flags:  [--template-arg NAME=VALUE]... [--tools <file>] [--think-budget N]
                [--stop TEXT]...
```

### Exit codes

| Code | Meaning |
|---|---|
| 0 | Success |
| 1 | A runtime or model error. Also: `info` on a file it cannot read or decode; any `fetch` error; `verify` when a layer misses the bar |
| 2 | A usage error, reported by clap: an unknown flag, or a malformed `--input`, `--dims` or `--layers` |
| 3 | An unsupported op or model feature (`run`, `bench`, `generate`, `chat`, `verify`) |

Every failure prints `error: <message>` to stderr.

### `turbonnx info`

Inspects a model without running it: IR version, opsets, every input and output (name, dtype,
dims, with `dim_param`s shown by name), an op histogram (ops outside the default domain show as
`domain::op`), and every node this build cannot run. That is an op it does not support, or a
supported op with an attribute it does not (shown as `Op (attribute)`, for example
`Resize (antialias)`).

An unsupported op never makes `info` fail; it is the place to look before `run` or `bench`
refuse the model. Limits that depend on input shapes (GridSample on 5-D input, cubic Resize on a
channels-last layout, a LayerNormalization scale or bias that varies over the dims before
`axis`) only show up when the model runs.

### `turbonnx run`

Feeds one serialized `TensorProto` per named graph input (a raw `.pb` file, as in the ONNX
backend test data), runs the model, and writes each output as `<out>/<mapped-name>.pb`
(default `--out .`).

- Every graph input must be fed exactly once. An unknown name, a name given twice or a missing
  input is an error naming it.
- The output's own name is stored inside the written `TensorProto`. The file name is that name
  with every character outside `[A-Za-z0-9._-]` mapped to `_`, so an output can never write
  outside `--out`.
- Two outputs that map to the same file name are an error, not a silent overwrite. Names that
  differ only in letter case count as the same, because `Y.pb` and `y.pb` are one file on a
  case-insensitive file system.

### `turbonnx bench`

Given an `.onnx` file, times the model and reports the median and p90 of the timed runs, plus
peak RSS.

- By default every input is filled with seeded uniform `[0, 1)` values. Integer and bool inputs
  come out zero: this is a timing tool, not a correctness check.
- `--dims` gives a value for every `dim_param` the model has. A dynamic model with a missing dim
  is an error naming it.
- `--inputs <dir>` feeds a `test_data_set_*` directory's `input_<i>.pb` to the i-th graph input
  instead of noise. It conflicts with `--dims`.
- `--profile` adds a per-op-type table (nodes, median total ms, % of the run). The run totals then
  include the profiler's own small per-node cost.
- `--prefer-speed` builds the session with `SessionOptions::prefer_speed(true)` (see
  [Memory limits](#memory-limits)).
- `--json` prints `median_ms`, `p90_ms`, `samples_ms`, `iters`, `warmup`, `inputs`,
  `load_max_rss_bytes`, `prefer_speed`, `max_rss_bytes`, and with `--profile` a `profile` array
  (per op type) and a `node_profile` array (each node's median ms).
- Peak RSS is the process's `ru_maxrss`. On Linux, a process started straight from a large parent
  starts from that parent's high-water mark; start `bench` from a small shell to measure its own.
  Where the OS gives no peak RSS (Windows), `max_rss_bytes` and `load_max_rss_bytes` are `null`
  and the text output says `unmeasured`.

Given a safetensors model directory instead, `bench` times one LLM forward of m tokens after
`--context` cached positions (default 512), for each m in `--rows` (default `1,2,4,8,16`),
interleaved, and prints each m's median, p90 and ratio to the first m's, and the one-minute load
average before and after (`load_before` and `load_after` in `--json`; `null`, and `unmeasured` in
the text output, where the OS has none). `--all-logits` times forwards that return every row's
logits, as a `--lookup` verify step does. The ONNX-only flags (`--dims`, `--inputs`, `--profile`,
`--prefer-speed`) are refused on a model directory, and the model-directory flags (`--rows`,
`--context`, `--all-logits`) on an `.onnx` file (exit 2).

### `turbonnx isa`

Prints the ISA level the CPU has, its features, the features present that no kernel uses, and
the level the kernels run at after `TURBONNX_ISA`. Exits 1 on a bad `TURBONNX_ISA` value.

### LLM commands

`fetch`, `generate`, `chat` and `verify`, with their sampling and control flags, prompt cache
and prompt lookup, are described in [llm.md](llm.md).

## Environment variables

### Engine

| Variable | Read by | Default | Effect |
|---|---|---|---|
| `RAYON_NUM_THREADS` | Rayon | one per logical CPU | Size of the global thread pool every kernel uses. `1` makes all of turbonnx single-threaded. Outputs are the same bits at any value. See [Threads](#threads). |
| `TURBONNX_ISA` | `turbonnx_cpu::isa` | the detected level | Caps the CPU features turbonnx's own kernels use. aarch64: `scalar`, `neon`, `dotprod`, `i8mm`. x86_64 names (`avx2`, `avxvnni`, `avx512`, `avx512vnni`, `amx`) are accepted but no x86 kernel reads them yet. A value above the CPU's level is capped at the CPU's level. An empty, unknown or other-arch value is an error when an ONNX session is built and from `turbonnx isa` (exit 1); the LLM commands do not check it, and such a value caps turbonnx's kernels at `scalar`. Read once per process. |
| `TURBONNX_MAX_TENSOR_BYTES` | `turbonnx_onnx` (`MAX_TENSOR_BYTES_ENV`) | `4294967296` (4 GiB) | Allocation limit for each tensor, checked before every tensor-sized allocation. Going over is `TurbonnxError::Budget` with `kind: BudgetKind::Tensor`. Must be a positive byte count; anything else is a `Shape` error. Read once per process. |
| `TURBONNX_MAX_SESSION_BYTES` | `turbonnx_onnx` (`MAX_SESSION_BYTES_ENV`) | the host's memory limit (4 GiB where it can't be read) | Default memory budget of each ONNX session (see [Memory limits](#memory-limits)). A byte count; `0` turns the budget off. A value that is not a number is ignored and the host's limit holds. `SessionOptions::max_session_bytes` overrides it per session. Read once per process. |
| `TURBONNX_ARENA_BYTES` | `turbonnx_onnx` activation arena | `1073741824` (1 GiB) | Cap on the bytes a session keeps between runs to reuse activation buffers. `0` turns reuse off (every allocation is plain). A value that is not a byte count is ignored and the default holds, since reuse never changes results. Read once per process. |
| `TURBONNX_DISABLE_OPT` | `turbonnx_onnx` optimiser | unset (all passes on) | `all`, or a comma list of passes to skip: `const_fold`, `identity`, `bn_into_conv`, `conv_bias_add`, `dq_matmul`, `matmul_bias_add`, `conv_activation`, `conv_prelu`, `conv_swish`, `gelu`, `layer_norm`, `quick_gelu`, `conv_residual_add`, and `winograd` (no Winograd weights). An unknown pass name is an error. Read each time a session is built. |

The x86_64 note above reflects the code today: on x86_64 turbonnx's own kernels run their
portable versions, and f32 MatMul, Gemm and Conv go through the `gemm` crate, which detects
AVX2/FMA itself. That crate also ignores `TURBONNX_ISA` on aarch64 for the products routed to it.

### Threads

turbonnx runs its kernels on Rayon's current pool and never builds or resizes the global pool
itself. `RAYON_NUM_THREADS` sizes it, and an application can also run turbonnx inside its own
pool (`ThreadPool::install`). By default Rayon starts one thread per core, efficiency cores
included: 10 on an M2 Pro (6 performance + 4 efficiency).

Measured on an M2 Pro with `RAYON_NUM_THREADS=6` (the performance-core count) against the
default 10, on the ten reference models: small models ran faster (PP-OCRv5 rec in 0.73x the
time, MiniFASNet 0.81x, YuNet 0.88x), while the larger ones ran slightly slower (STT int8 1.10x,
PP-OCRv6 det 1.07x, RF-DETR int8 1.04x, AuraFace 1.02x); the rest were within 5%. If your model
runs in under about 15 ms on all cores, or you care most about latency on a busy machine, try
`RAYON_NUM_THREADS` set to the performance-core count (`sysctl -n hw.perflevel0.physicalcpu`)
and measure; for larger models keep the default.

### Memory limits

turbonnx is meant to be safe to load untrusted model files, so an ONNX session limits memory in
two ways.

- **Per tensor.** Every tensor it allocates is checked against `TURBONNX_MAX_TENSOR_BYTES`
  (4 GiB by default), so one huge output fails with an error instead of exhausting memory.
- **Per session.** Each session has a memory budget, by default the host's memory limit
  (physical RAM, or on Linux the container's cgroup limit when that is lower; on a platform
  where neither can be read, a fixed 4 GiB, so the budget is never off by accident). The weights it
  keeps (as decoded, folded and packed), the constants folded at load, and, during a run, the
  run's inputs, every value still waiting for a reader and the buffers ops allocate count
  against it. Concurrent runs on one session share it. Weights, and each op's buffers allocated
  through the shared size check (its outputs among them), are checked before they are
  allocated; anything else an op makes is counted once the op has run. A constant that would go
  over when folded at load is not folded. Folding is charged before the packed weights are, so
  when a load from a file or from bytes folded constants and then went over, turbonnx drops that
  load and loads the model once more without folding. The activation slots a session keeps
  between runs (bounded by `TURBONNX_ARENA_BYTES`, freed by `Session::trim`) are not counted.

Going over either limit is `TurbonnxError::Budget { what, needed, used, limit, kind, .. }`,
naming the tensor or node, and the session stays usable. Set a tighter budget per session with
`SessionOptions::max_session_bytes(Some(bytes))` (`None` turns it off; the per-tensor cap still
applies), or for the process with `TURBONNX_MAX_SESSION_BYTES=2147483648` (`0` turns it off).
The count is exact per session when no other session runs on the same Rayon pool at once: a
worker waiting inside one session's op can pick up a piece of another's and count it against
the first until the op ends.

**Prefer speed.** By default a session keeps memory low: it holds a 3x3 convolution's weight in
Winograd's form (which runs those convolutions faster) only while the extra memory stays within
about 3/10 of the model's f32 weights. `SessionOptions::default().prefer_speed(true)`, passed to
`Session::from_path_with_options` or `Session::from_bytes`, lifts that limit: every eligible
convolution runs Winograd. Each one it adds costs about 7/9 of its weight in resident memory (the
Winograd form is about 16/9 of the weight). On an M2 Pro, AuraFace ran 1.16x faster at 1 thread
and 1.20x faster at default threads than with the default options, and its load peak rose from
333 MiB to 408 MiB ([g1.md](bench/g1.md)). Models whose eligible convolutions already fit the default budget do not change.
Outputs are the same bits at any thread count with the option on or off. Winograd runs on
aarch64 only; on other targets the option changes nothing.

**Linux (glibc).** turbonnx never changes the allocator settings of the process it runs in: it
calls no `mallopt` and sets no `MALLOC_ARENA_MAX`. On a 2-CPU arm64 Linux host (glibc 2.36)
`MALLOC_ARENA_MAX=2` made no measurable difference: every reference model's memory was flat from
run 10 to run 30 with or without it, and two callers sharing one face-recognition session on one
thread each peaked at 361-365 MiB either way. On a small Linux host the glibc defaults are fine.
Set `MALLOC_ARENA_MAX=2` only if your own program runs many threads that each allocate, and
measure before you keep it. `Session::trim()` frees the buffers a session keeps between runs; on
glibc it also hands glibc's free memory back to the OS, so memory drops at once (about 1 ms on 2
CPUs). macOS keeps freed memory resident and reuses it later.

### LLM and fetch

| Variable | Default | Effect |
|---|---|---|
| `TURBONNX_HOME` | `$HOME/.turbonnx/home` | Root for downloaded models (`models/<owner>/<name>`) and oracle dumps (`oracle/`). |
| `TURBONNX_MIN_FREE_GIB` | `20` | `fetch` refuses to download a file that would leave less than this much free disk. Must be a whole number. Checked on Unix and Windows; on other platforms the free space can't be read and the check is skipped. |
| `HF_TOKEN` | unset | Sent to the Hugging Face hub, for gated or private repositories. |

### Test suite only

These are read by tests and tools, never by the engine or the CLI.

| Variable | Used by | Meaning |
|---|---|---|
| `TURBONNX_FIXTURES` | `crates/turbonnx-onnx/tests/{real_models,ownership,arena,optimize_transformer}.rs`, `tools/o2_compare.py` | Directory that `tools/oracle.py` wrote (one subdirectory per real model). The tests that need it are `#[ignore]`d. `o2_compare.py` defaults to `~/.turbonnx/fixtures`. |
| `TURBONNX_MODELS` | `tools/oracle.py` | Directory of the real `.onnx` model files the oracle reads. |
| `TURBONNX_LLM_MODELS` | `crates/turbonnx-llm/tests/llm_models.rs` | Comma list of model keys from `tools/llm_models.toml` to check; unset means all. |
| `TURBONNX_TINY_DIR` | `crates/turbonnx-cli/tests/tiny_parity.rs` | Reuses tiny transformers models already built there (builds them when empty). |
| `TURBONNX_PRINT_DIFFS` | `crates/turbonnx-onnx/tests/kernels_fast.rs` | Prints the largest difference a kernel sweep saw. |
| `TURBONNX_ARENA_TARGETS` | `crates/turbonnx-onnx/tests/arena.rs` | Also runs the memory targets the activation slots do not meet yet (macOS only). |

Other `TURBONNX_*_CHILD` and `TURBONNX_TEST_*` names in the tests are internal: a test sets them
when it re-runs itself in a child process.
