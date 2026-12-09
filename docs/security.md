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
- Tensor-sized allocations go through one gate, `ops::check_tensor_bytes`, which enforces a
  **per-tensor** limit before allocating (4 GiB by default, `TURBONNX_MAX_TENSOR_BYTES`).
- The CPU kernels return an error for a wrong buffer length or an overflowing geometry.
- Constant folding at load only keeps results up to 64 MiB per output.
- A session's reused activation buffers are capped (`TURBONNX_ARENA_BYTES`, 1 GiB by default).

### Files and paths

- **ONNX external data.** A tensor's external `location` must be a relative path, with no `..`
  and no root, and its canonicalized path must start with the model's directory.
- **safetensors shard index.** A shard name must be a single plain file name inside the model
  directory.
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

### Code execution

- Pickle checkpoints (`.bin`, `.pt`) are refused. Only safetensors is read.
- ONNX models cannot name custom operators or load plugins. Any op outside the 61 supported is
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

- **No per-session memory budget.** The 4 GiB cap applies to each tensor separately. A small
  hostile file can make turbonnx hold several tensors just under the cap at once: for example
  several sparse initializers with a huge declared shape and no values, which are zero-filled
  when the session is built and kept for its life, or `ConstantOfShape`, `Expand`, `Tile`,
  `Range` and `Gather` outputs at run time. On Linux with memory overcommit, the result can be
  the OOM killer, which may pick another process on the same host.
- **Constant folding is bounded by output size, not by work.** Folding happens inside
  `Session::new`. Its 64 MiB limit applies to the folded output, but a constant Conv or MatMul
  under that limit can still take a very long time to compute at load, and some ops are folded
  without an output estimate, so a large temporary can be built before the size check rejects
  it.
- **No panic boundary.** There is no `catch_unwind` around op execution. Every panic site found
  in review is guarded by an earlier check, and no reachable panic is known. But "never panics"
  rests on many separate checks; a missed one would unwind into the caller (or abort, in a build
  with `panic = "abort"`). Rayon re-raises a worker's panic in the caller.
- **No fuzzing.** No fuzz targets exist yet.
- **External data and links.** The external-data check compares canonicalized paths. A hard link
  inside the model directory that points to a file elsewhere passes it, and the file can change
  between the check and the read. Do not load models from a directory an attacker can write to.
- **A memory-mapped model file must not change while it loads.** `Session::from_path` maps the
  file read-only. If another process truncates it during that call, the process gets `SIGBUS`.
  The mapping is closed before `from_path` returns. If other processes can write your model
  files, use `onnx::load_model` (which reads the file into memory) and `Session::new` instead.
- **The LLM KV cache** is sized from the model's config and the requested token count. A large
  `--max-tokens` on a large model can reserve a lot of memory.

## Planned hardening

In rough order of priority:

1. A per-session memory budget, counted at load (dense initializers) and at run time (live
   tensors), with a setting to change it.
2. A work bound on constant folding (a multiply-add limit for Conv, ConvTranspose, MatMul and
   Gemm; a size estimate for every op it folds; no folding for ops it cannot estimate).
3. A `catch_unwind` boundary around op execution that turns a panic into an error.
4. A fuzz target for model loading and a tiny run, run regularly in CI, and later one per parser
   (ONNX protobuf, safetensors, tokenizers, chat templates).
5. CI on Linux aarch64, release-mode tests, runs at each `TURBONNX_ISA` level, and a job for the
   declared minimum Rust version.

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
- **A few hot paths** in `turbonnx-onnx`: writing into an uninitialized output buffer before
  `set_len`, and raw pointers to split one output buffer across threads in Conv and MatMul.
- **Small OS calls** through `libc`: `getrusage` in `bench`, page size and `mincore` for load
  measurement.

Most `unsafe` blocks carry a `SAFETY:` comment, but not every one does yet, and a few safe
crate-private functions rely on `debug_assert!` for the preconditions of their `unsafe` bodies
(every caller checks today). Adding the missing comments, or turning those checks into `assert!`,
is a welcome contribution. The SIMD kernels are tested against portable versions that must give
the same bits at every ISA level.

## Hardening status

| Item | State |
|---|---|
| Checked shape arithmetic | Done |
| Per-tensor allocation cap | Done (4 GiB default) |
| Per-session memory budget | **Not yet** (planned) |
| Bound on constant-folding work at load | **Not yet**; output size only (planned) |
| Path confinement for external data, shards, CLI outputs and fetch | Done, with the hard-link gap above |
| Chat-template depth, size, memory and work bounds | Done |
| Hostile-input tests (oversized shapes, bad output names, colliding names, unsupported attributes) | Present in the test suite |
| Panic boundary (`catch_unwind`) | **Not yet** (planned) |
| Fuzzing | **Not yet** (planned) |
| CI on the deployment target (Linux aarch64), release mode, ISA levels, minimum Rust version | **Not yet** (planned) |
| Dependency audit | `cargo deny` (advisories, licences, sources) and Dependabot |
| Reproducible, signed release binaries | Not yet (release milestone) |
