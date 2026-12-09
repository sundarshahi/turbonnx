# CLI and configuration

This page covers the `turbonnx` command line, the environment variables the engine reads, and
the variables only the test suite reads. Everything here is taken from
[`crates/turbonnx-cli/src/main.rs`](../crates/turbonnx-cli/src/main.rs) and the code that reads
each variable. `turbonnx <command> --help` prints the same flags.

## CLI

```
turbonnx info     <model> [--json]
turbonnx run      <model> --input <name>=<file.pb>... [--out <dir>]
turbonnx bench    <model> [--dims k=v,...] [--iters 20] [--warmup 3] [--seed 0]
                          [--inputs <dir>] [--profile] [--json]
turbonnx isa
turbonnx fetch    <owner/name> [--revision main] [--layers 0..N | --no-weights] [--out <dir>]
turbonnx generate <model-dir> (--prompt <text> | --chat <text>) [--max-tokens 128]
                          [--temperature 0] [--top-k 0] [--top-p 1] [--min-p 0] [--seed 0] [--json]
turbonnx chat     <model-dir> [--max-tokens 512] [sampling flags as for generate]
turbonnx verify   <model-dir> --oracle <dump.safetensors> [--json]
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

Times the model and reports the median and p90 of the timed runs, plus peak RSS.

- By default every input is filled with seeded uniform `[0, 1)` values. Integer and bool inputs
  come out zero: this is a timing tool, not a correctness check.
- `--dims` gives a value for every `dim_param` the model has. A dynamic model with a missing dim
  is an error naming it.
- `--inputs <dir>` feeds a `test_data_set_*` directory's `input_<i>.pb` to the i-th graph input
  instead of noise. It conflicts with `--dims`.
- `--profile` adds a per-op-type table (nodes, median total ms, % of the run). The run totals then
  include the profiler's own small per-node cost.
- `--json` prints `median_ms`, `p90_ms`, `samples_ms`, `iters`, `warmup`, `inputs`,
  `load_max_rss_bytes`, `max_rss_bytes`, and with `--profile` a `profile` array.
- Peak RSS is the process's `ru_maxrss`. On Linux, a process started straight from a large parent
  starts from that parent's high-water mark; start `bench` from a small shell to measure its own.

### `turbonnx isa`

Prints the ISA level the CPU has, its features, the features present that no kernel uses, and
the level the kernels run at after `TURBONNX_ISA`. Exits 1 on a bad `TURBONNX_ISA` value.

### LLM commands

`fetch`, `generate`, `chat` and `verify` are described in [llm.md](llm.md).

## Environment variables

### Engine

| Variable | Read by | Default | Effect |
|---|---|---|---|
| `RAYON_NUM_THREADS` | Rayon | one per logical CPU | Size of the global thread pool every kernel uses. `1` makes all of turbonnx single-threaded. Outputs are the same bits at any value. |
| `TURBONNX_ISA` | `turbonnx_cpu::isa` | the detected level | Caps the CPU features turbonnx's own kernels use. aarch64: `scalar`, `neon`, `dotprod`, `i8mm`. x86_64 names (`avx2`, `avxvnni`, `avx512`, `avx512vnni`, `amx`) are accepted but no x86 kernel reads them yet. A value above the CPU's level is capped at the CPU's level. An empty, unknown or other-arch value is an error from `Session::new` and `turbonnx isa` (exit 1); the LLM commands do not check it, and such a value caps turbonnx's kernels at `scalar`. Read once per process. |
| `TURBONNX_MAX_TENSOR_BYTES` | `turbonnx_onnx::ops` | `4294967296` (4 GiB) | Allocation limit for each tensor, checked before every tensor-sized allocation. It is not a budget for the whole session: several tensors under the limit can be alive at once. Must be a positive byte count; anything else is an error. Read once per process. |
| `TURBONNX_ARENA_BYTES` | `turbonnx_onnx::ops::arena` | `1073741824` (1 GiB) | Cap on the bytes a session keeps between runs to reuse activation buffers. `0` turns reuse off (every allocation is plain). A value that is not a byte count is ignored and the default holds, since reuse never changes results. Read once per process. |
| `TURBONNX_DISABLE_OPT` | `turbonnx_onnx` optimiser | unset (all passes on) | `all`, or a comma list of passes to skip: `const_fold`, `identity`, `bn_into_conv`, `conv_bias_add`, `dq_matmul`, `conv_activation`, `gelu`, `layer_norm`, `quick_gelu`, `conv_residual_add`. An unknown pass name is an error. Read at every `Session::new`. |

The x86_64 note above reflects the code today: on x86_64 turbonnx's own kernels run their
portable versions, and f32 MatMul, Gemm and Conv go through the `gemm` crate, which detects
AVX2/FMA itself. That crate also ignores `TURBONNX_ISA` on aarch64 for the products routed to it.

### LLM and fetch

| Variable | Default | Effect |
|---|---|---|
| `TURBONNX_HOME` | `$HOME/.turbonnx/home` | Root for downloaded models (`models/<owner>/<name>`) and oracle dumps (`oracle/`). |
| `TURBONNX_MIN_FREE_GIB` | `20` | `fetch` refuses to download a file that would leave less than this much free disk. Must be a whole number. |
| `HF_TOKEN` | unset | Sent to the Hugging Face hub, for gated or private repositories. |

### Test suite only

These are read by tests and tools, never by the engine or the CLI.

| Variable | Used by | Meaning |
|---|---|---|
| `TURBONNX_FIXTURES` | `crates/turbonnx-onnx/tests/{real_models,ownership,arena}.rs`, `tools/o2_compare.py` | Directory that `tools/oracle.py` wrote (one subdirectory per real model). The tests that need it are `#[ignore]`d. `o2_compare.py` defaults to `~/.turbonnx/fixtures`. |
| `TURBONNX_MODELS` | `tools/oracle.py` | Directory of the real `.onnx` model files the oracle reads. |
| `TURBONNX_LLM_MODELS` | `crates/turbonnx-llm/tests/llm_models.rs` | Comma list of model keys from `tools/llm_models.toml` to check; unset means all. |
| `TURBONNX_TINY_DIR` | `crates/turbonnx-cli/tests/tiny_parity.rs` | Reuses tiny transformers models already built there (builds them when empty). |
| `TURBONNX_PRINT_DIFFS` | `crates/turbonnx-onnx/tests/kernels_fast.rs` | Prints the largest difference a kernel sweep saw. |
| `TURBONNX_ARENA_TARGETS` | `crates/turbonnx-onnx/tests/arena.rs` | Also runs the memory targets the activation slots do not meet yet (macOS only). |

Other `TURBONNX_*_CHILD` and `TURBONNX_TEST_*` names in the tests are internal: a test sets them
when it re-runs itself in a child process.
