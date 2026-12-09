# Threat model

This page describes what turbonnx defends against, what it does not, and the state of its
hardening as of the current code. To report a vulnerability, follow [SECURITY.md](../SECURITY.md).

## Who is the attacker

The main attacker is **whoever supplied the model**. turbonnx is meant to be safe to point at a
model file you downloaded from the internet. The attacker controls every byte of:

- the `.onnx` file and any external-data files it names;
- a safetensors checkpoint: `config.json`, `generation_config.json`, the weight files and the
  shard index;
- `tokenizer.json`, `tokenizer_config.json`, `tiktoken.model` and the chat template;
- for `turbonnx fetch`, the responses of the hub server and every redirect.

The person running turbonnx is trusted: their command-line flags, environment variables and the
directories they choose are not attacker input. Input tensors and prompt text are treated as
untrusted data, but their size is the caller's responsibility.

## What turbonnx aims to guarantee

For attacker-controlled model files, the goal is that turbonnx:

1. **returns an error**, and never panics, aborts or hits undefined behaviour;
2. **never allocates without a bound**, whatever shapes, counts or sizes the file declares;
3. **never reads or writes outside the places it was pointed at**;
4. **never executes code from the model.**

A way to break any of these is a security bug. Please report it privately.

## What is in place

### Shapes and memory

- Every size calculation derived from a model (element counts, strides, conv and pool
  geometry, Resize outputs) uses checked arithmetic and fails with a `Shape` error on overflow.
- Every tensor-sized allocation goes through one gate, `ops::check_tensor_bytes`, which enforces
  a per-tensor limit before allocating (4 GiB by default, `TURBONNX_MAX_TENSOR_BYTES`). The check
  happens before the allocation because some allocators grant huge reservations that only fail
  later, as swap.
- The CPU kernels return an error, not a panic, for a wrong buffer length or an overflowing
  geometry.
- A session's activation reuse is capped (`TURBONNX_ARENA_BYTES`, 1 GiB by default).

### Files and paths

- **ONNX external data.** A tensor's external `location` must be a relative path, with no `..`
  and no root, that stays inside the model's directory after canonicalization.
- **safetensors shard index.** A shard path that would leave the model directory is refused.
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
- Chat templates run in a patched MiniJinja with no file system access and no `include`,
  `import` or `extends`.

### Chat templates

Templates are small programs from an untrusted source. Each render runs on its own 64 MiB stack,
with bounds on recursion depth, macro depth, expression length, value size (256 MiB), output size,
total live memory (1 GiB, counted) and total work. Past a bound the render fails with
`Unsupported`. [llm.md](llm.md#chat-template-limits) lists every bound.

One limit is time, not memory: a template can build a value that shares items 2^40 times over,
and comparing or sorting it does not finish, exactly as in Python. Treat template rendering as
something that needs a timeout if you render templates from many unknown sources in a server.

## Known limits

- **A memory-mapped model file must not change while it loads.** `Session::from_path` maps the
  file read-only. If another process truncates the file during that one call, the process gets
  `SIGBUS`. The mapping is closed before `from_path` returns, and the session never reads the
  file again. If other processes can write to your model files, use `onnx::load_model` (which
  reads the file into memory) and `Session::new` instead.
- **Large but legal models cost large memory.** The per-tensor limit stops one absurd tensor. It
  does not stop a model with many large tensors or a long chain of nodes from using a lot of
  memory or time. Run untrusted models under OS limits (memory cgroup, `ulimit`, a timeout).
- **The LLM KV cache** is sized from the model's config and the requested token count. A large
  `--max-tokens` on a large model can reserve a lot of memory.
- **Denial of service by CPU time** is out of scope beyond the chat-template work budget.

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

Most `unsafe` blocks carry a `SAFETY:` comment, but not every one does yet; adding the missing
ones is a welcome contribution. The SIMD kernels are tested against portable versions that must
give the same bits at every ISA level.

## Hardening status

| Item | State |
|---|---|
| Checked shape arithmetic and allocation cap | Done |
| Path confinement for external data, shards, CLI outputs and fetch | Done |
| Chat-template depth, size, memory and work bounds | Done |
| Hostile-input tests (oversized shapes, bad output names, colliding names, unsupported attributes) | Present in the test suite |
| Fuzzing | **Not yet.** No fuzz targets exist. The project plan requires a fuzz target for every parser (ONNX protobuf, safetensors, tokenizers, chat templates) before a public 1.0 release. |
| Panic-free on all input | A goal, not proven. Fuzzing is how it will be checked. |
| Dependency audit | `cargo deny` (advisories, licences, sources) and Dependabot |
| Reproducible, signed release binaries | Not yet (release milestone) |
