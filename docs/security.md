# Threat model

This page describes what turbonnx defends against today, what it does not, and what is planned.
It describes the current code, not the goals. To report a vulnerability, follow
[SECURITY.md](../SECURITY.md).

## Who is the attacker

The main attacker is **whoever supplied the model**. turbonnx is meant to become safe to point
at a model file downloaded from the internet. The attacker controls every byte of:

- the `.onnx` file and any external-data files it names;
- a safetensors checkpoint: `config.json`, `generation_config.json`, the weight files and the
  shard index;
- `tokenizer.json`, `tokenizer_config.json`, `tiktoken.model` and the chat template;
- for `turbonnx fetch`, the responses of the hub server and every redirect.

The person running turbonnx is trusted: their command-line flags, environment variables and the
directories they choose are not attacker input. Input tensors and prompt text are treated as
untrusted data, but their size is the caller's responsibility.

## Goals

For attacker-controlled model files, the project's goals are that turbonnx:

1. returns an error, and never panics, aborts or hits undefined behaviour;
2. never lets a model use memory or time without a bound;
3. never reads or writes outside the places it was pointed at;
4. never executes code from the model.

**These are goals, not guarantees.** Goal 4 holds by design. Goals 1–3 are partly met; the gaps
are listed under [Known gaps](#known-gaps). A way to break any goal is still worth reporting
privately.

## What is in place today

### Shapes and memory

- Size calculations derived from a model (element counts, strides, conv and pool geometry,
  Resize outputs) use checked arithmetic and fail with a `Shape` error on overflow.
- Tensor-sized allocations go through one gate, `check_tensor_bytes`, which enforces a
  **per-tensor** limit before allocating (4 GiB by default, `TURBONNX_MAX_TENSOR_BYTES`).
- **Each ONNX session has a memory budget**, by default the host's memory limit (physical RAM,
  or on Linux the cgroup limit when that is lower; a fixed 4 GiB where neither can be read, so an
  unknown host never turns it off). Every initializer, dense or sparse, is
  charged from its declared shape before it is decoded, so a tiny file that declares a huge
  zero-filled tensor fails at load. At run time each op's buffers and outputs are charged before
  they are allocated, and the values alive at once count together. Going over is
  `TurbonnxError::Budget`. Set it with `SessionOptions::max_session_bytes` or
  `TURBONNX_MAX_SESSION_BYTES`; see [configuration.md](configuration.md#memory-limits).
- **Constant folding is bounded.** It folds only ops whose output it can estimate, keeps results
  up to 64 MiB per node, and spends at most 2^28 multiply-adds per node and 2^30 per load. Its
  temporaries and results are charged to the session budget; a fold that would go over is
  skipped and the node runs with the graph. A load that folded and then went over the budget
  with its packed weights is loaded once more without folding.
- The CPU kernels return an error for a wrong buffer length or an overflowing geometry.
- A session's reused activation buffers are capped (`TURBONNX_ARENA_BYTES`, 1 GiB by default).
- Two initializers with one name, and `int32_data` values out of range for an 8-bit tensor, are
  errors.

### Panics

`Session::from_path`, `from_path_with_options`, `from_bytes` and `run` catch a panic inside
turbonnx and return it as `Err(Model)` naming it. A run's state is released on the way out, so
the session stays usable and its budget count is unchanged. A program built with
`panic = "abort"` gets no such boundary. The LLM path has none.

### Fuzzing

`fuzz/` holds three cargo-fuzz targets: `parse` (ONNX bytes to a model and its initializers),
`load_and_run` (build a session under a 64 MiB budget and run it once on small zero inputs) and
`kv_cache_load` (a prompt-cache file). libFuzzer needs a nightly toolchain. CI runs each target for
60 s on Linux aarch64 on every push. Their bodies also run as seeded mutation tests in the normal
suite (`crates/turbonnx-onnx/tests/fuzz_smoke.rs`, `crates/turbonnx-llm/tests/fuzz_smoke.rs`), which
`cargo test` runs on stable.

### Files and paths

- **ONNX external data.** A tensor's external `location` must be a relative path, with no `..`, no
  root and no empty name, inside the model's directory. On Unix it is opened one path component at a
  time without following symbolic links, so a symbolic link anywhere on the path is refused, even
  one that points within the model directory. The opened file must be a regular file whose canonical
  path is inside the directory; on Unix and Windows it must also have no other hard link and the
  same device and inode (on Windows, volume serial number and the 128-bit file id, or the 64-bit
  file index on FAT and exFAT) as that path. A FIFO is never opened in a way that blocks. A model
  loaded with `Session::from_bytes` may not use external data at all.
- **safetensors shard index.** A shard name must be a single plain file name inside the model
  directory.
- **Prompt cache files** (`--prompt-cache`) are checked before use: a magic, a format and
  turbonnx version, the model's fingerprint, every size before it is allocated, and a sha256 over
  every byte, with no trailing bytes. Anything else is an error (exit 1), and the file is left
  as it was.
- **`turbonnx run` outputs.** Output names from the model are mapped to `[A-Za-z0-9._-]` before
  they become file names, so an output cannot write outside `--out`. Two outputs that map to the
  same name (case-insensitively) are an error, not an overwrite.
- **`turbonnx fetch`.**
  - File paths from the server are checked before use.
  - The tool records what it writes, with size and sha256, in `.turbonnx-fetch.json`. It replaces
    or removes only files it recorded that still match the record.
  - Partial downloads are created with `O_EXCL`, and a `.part` with another hard link is never
    appended to, so a planted symlink or hard link is not written through.
  - An OS lock stops two fetches into one directory.
  - Redirects are followed by turbonnx itself, one hop at a time, and checked. `HF_TOKEN` is sent
    only to the hub's own origin.
  - TLS uses rustls with the webpki root store. There is no OpenSSL.

  The full rules are in [llm.md](llm.md#fetch).
- **JSON.** Every JSON file a model or the hub supplies (config, tokenizer, index, safetensors
  headers, the hub listing) is parsed under serde_json's 128-level nesting limit. Tests feed each
  loader 100,000 levels of nesting on a small stack, and fail if any loader recurses without
  that bound.

### Code execution

- Pickle checkpoints (`.bin`, `.pt`) are refused. Only safetensors is read.
- ONNX models cannot name custom operators or load plugins. Any op outside the 63 supported is
  refused, and so is the `turbonnx.internal` domain the optimiser uses internally.
- Chat templates run in a patched MiniJinja with no file system access; `include`, `import` and
  `extends` are refused.

### Chat templates

Templates are small programs from an untrusted source. Each render runs on its own 64 MiB stack,
with bounds on recursion depth, macro depth, expression length, value size (256 MiB), output size,
total live memory (1 GiB, counted) and total work. Past a bound the render fails with
`Unsupported`. [llm.md](llm.md#chat-template-limits) lists every bound.

One limit is time, not memory: a template can build a value that shares items 2^40 times over,
and comparing or sorting it does not finish, exactly as in Python. Put a timeout around template
rendering if you render templates from many unknown sources.

## Known gaps

These are open today. Until they are closed, **run untrusted models in a process with an OS
memory limit and a timeout** (a container or cgroup memory limit, `ulimit -v`, a supervisor that
kills a stuck process).

- **The budget is per session, and approximate when sessions share a pool.** Memory the
  allocator keeps after a free, and the scratch a kernel takes on a pool worker (bounded by the
  per-tensor cap), are not counted. A worker waiting inside one session's op can pick up a piece
  of another session's op and count it against the first until the op ends. Several sessions
  each within budget can still add up past the host's memory.
- **Run time is not bounded.** A model within every memory limit can still take a long time to
  run.
- **Fuzzing is not continuous.** CI runs each target for only 60 s, and the safetensors,
  tokenizer and chat-template parsers have no target yet.
- **A memory-mapped model file must not change while it is in use.** `Session::from_path` and
  `ModelInfo::from_path` map the file read-only. If another process truncates it during the
  call, the process gets `SIGBUS`. The mapping is closed before `from_path` returns. If other
  processes can write your model files, read the file into memory yourself and use
  `Session::from_bytes` (for a model with no external data).
- **External data off Unix.** On other platforms the external-data file is opened by its
  canonical path without the component-by-component walk, so a directory swapped for a link
  after the check is not caught there. Windows still refuses a file with another hard link and a
  file swapped after the open; other non-Unix platforms have no hard-link or identity check.
- **LLM weights.** A shard named by the index is checked by canonicalizing its path; a directory
  swapped between that check and the open is not caught. That needs write access to the model
  directory, which can change the weights anyway. Do not load models from a directory an
  attacker can write to.
- **The LLM KV cache** is sized from the model's config and the requested token count, outside
  any session budget. A large `--max-tokens` on a large model can reserve a lot of memory, and so
  can a prompt cache file of a long prompt (about 219 MiB per 1,000 tokens for Qwen3-0.6B).
- **No panic boundary on the LLM path.** A panic in the decoder, tokenizer or template code
  would unwind into the caller.

## Planned hardening

In rough order of priority:

1. Continuous fuzzing, and a target per remaining parser (safetensors, tokenizers, chat
   templates).

## Out of scope

- Attacks that need control of the command line, environment variables or the process.
- Side channels (timing, cache) between models or tenants in one process.
- The Python tools in `tools/`. They run ONNX Runtime and transformers on trusted models to make
  test references, and never ship.
- Vulnerabilities in dependencies with no turbonnx-specific impact. Report those upstream;
  Dependabot and `cargo deny` track advisories here.
- Wrong numerical results on valid models. These are bugs; please open a normal issue.

## Unsafe code

turbonnx is not `#![forbid(unsafe_code)]`. `unsafe` is used for:

- **SIMD kernels** in `turbonnx-cpu` (NEON, SDOT and I8MM intrinsics, raw pointer tiles). This is
  most of it.
- **Memory maps** (`memmap2`) for model and weight files.
- **The external-data walk** on Unix (`openat` one component at a time, through `libc`).
- **A few hot paths** in `turbonnx-onnx`: writing into an uninitialized output buffer before
  `set_len`, and raw pointers to split one output buffer across threads in Conv and MatMul.
- **Small OS calls** through `libc`: `getrusage` in `bench`, page size and `mincore` for load
  measurement, and `malloc_trim` in `Session::trim` on glibc.

Most `unsafe` blocks carry a `SAFETY:` comment, but not every one does yet. The two safe
crate-private functions that relied on `debug_assert!` for the preconditions of their `unsafe`
bodies (`dql::quantize` and `gemm_checked` in `turbonnx-cpu`) now check with `assert!` in release
builds too. Adding the missing comments is a welcome contribution. The SIMD kernels are tested
against portable versions that must give the same bits at every ISA level.

## Hardening status

| Item | State |
|---|---|
| Checked shape arithmetic | Done |
| Per-tensor allocation cap | Done (4 GiB default) |
| Per-session memory budget (ONNX) | Done (`SessionOptions::max_session_bytes`, `TURBONNX_MAX_SESSION_BYTES`) |
| Bound on constant-folding work at load | Done (per-node and per-load multiply-add limits, output estimates, session budget) |
| Path confinement for external data, shards, CLI outputs and fetch | Done; external data refuses symbolic links on Unix, and hard links on Unix and Windows |
| Chat-template depth, size, memory and work bounds | Done |
| Hostile-input tests (oversized shapes, bad output names, colliding names, unsupported attributes) | Present in the test suite |
| Panic boundary (`catch_unwind`) | Done for ONNX load and run; **not** on the LLM path |
| Fuzzing | Targets for ONNX parse, ONNX load and run, and the prompt cache; smoke tests in `cargo test`; 60 s per target in CI; **not** run continuously |
| CI on the deployment target (Linux aarch64), release mode, ISA levels, minimum Rust version | Run in CI ([`ci.yml`](../.github/workflows/ci.yml)) |
| Dependency audit | `cargo deny` (advisories, licences, sources) and Dependabot |
| Reproducible, signed release binaries | Not yet (release milestone) |
