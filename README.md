# turbonnx

A pure-Rust inference engine for ONNX models and decoder-only LLMs, on the CPU (ARM and x86).

[![CI](https://github.com/sundarshahi/turbonnx/actions/workflows/ci.yml/badge.svg)](https://github.com/sundarshahi/turbonnx/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

turbonnx loads an `.onnx` file or a Hugging Face safetensors checkpoint and runs it with no C or
C++ anywhere in the build: no ONNX Runtime library, no BLAS, no system `protoc`, no OpenSSL. It
is checked against ONNX Runtime 1.32 for ONNX models and against Hugging Face transformers 5.26
for LLMs.

It is young (0.4.0) and not yet on crates.io. Read [Status](#status) before you depend on it.

## Contents

- [Why turbonnx](#why-turbonnx)
- [What it is, and what it is not](#what-it-is-and-what-it-is-not)
- [Status](#status)
- [Quick start](#quick-start)
- [Supported models and operators](#supported-models-and-operators)
- [Speed against ONNX Runtime](#speed-against-onnx-runtime)
- [Memory](#memory)
- [LLMs](#llms)
- [Architecture](#architecture)
- [Platforms and ISA levels](#platforms-and-isa-levels)
- [Configuration](#configuration)
- [Roadmap](#roadmap)
- [Documentation](#documentation)
- [Contributing](#contributing)
- [Security](#security)
- [License](#license)

## Why turbonnx

ONNX Runtime is the standard way to run ONNX models, and it is very good. It is also a large C++
code base that you ship as a native library. turbonnx exists for the cases where that is the
hard part.

- **Pure Rust, one build.** `cargo build` is the whole toolchain. There is no C/C++ compiler step,
  no native library to bundle per platform, and no ABI to match. CI fails if `cc`, `cmake`,
  `bindgen`, `openssl-sys`, `ring` or `aws-lc-sys` enters the dependency graph.
- **One executable.** The `turbonnx` CLI is a single binary. It needs no runtime library besides
  the system C library.
- **Measured memory.** `Session::from_path` reads the model through a memory map, so loading
  peaks near the weight size, not twice it. Peak RSS is measured against ONNX Runtime for each
  release (see [Memory](#memory)). Each tensor the ONNX runtime allocates is checked against a
  per-tensor cap (4 GiB by default), and each session against a memory budget.
- **Model files are treated as untrusted input.** The goal is that a malformed or hostile `.onnx`
  file, safetensors file, tokenizer or chat template produces an error, never a crash. Today sizes
  are checked arithmetic, each ONNX session has a memory budget, constant folding at load is
  bounded, a panic during an ONNX load or run is returned as an error, external-data paths cannot
  leave the model's directory or, on Unix, pass through a link, pickle checkpoints are refused, and
  fuzz targets cover ONNX loading and the prompt cache. [docs/security.md](docs/security.md) says
  what is defended today and what is not.
- **ARM first.** Apple Silicon and Graviton-class (Neoverse N1) CPUs are the primary targets. The
  NEON f32 SGEMM and the SDOT int8 GEMM are ports of ONNX Runtime's MLAS kernels, and an I8MM
  int8 kernel runs where the CPU has it. Kernels are picked at run time, so one binary runs on
  every aarch64 CPU.
- **Deterministic.** Outputs are the same bits at any thread count. No parallel split ever
  divides one reduction.

## What it is, and what it is not

turbonnx **is**:

- an ONNX runtime for a fixed set of 63 operators. That covers common face detection and
  recognition, anti-spoofing, pose, object detection, OCR and speech-to-text models;
- an f32 decoder for seven LLM families (Llama, Mistral, Qwen3, Granite, Seed-OSS, Phi-3,
  Gemma 4 text), with tokenizers and chat templates that match transformers byte for byte or
  refuse;
- a library (`turbonnx-onnx`, `turbonnx-llm`) and a CLI (`turbonnx`).

turbonnx **is not**, today:

- a GPU runtime. It runs on the CPU only.
- a full ONNX implementation. An operator outside the 63, or an attribute an operator does not
  handle, is refused with `unsupported op ...` when the session is built. It is never run
  approximately. `turbonnx info model.onnx` lists what a model needs that turbonnx lacks.
- a training framework or an ONNX exporter.
- faster than ONNX Runtime across the board. On the ten reference models it is at or under ORT's
  time in both passes on 6 at 1 thread and 7 in the Graviton2 setting, but on only 3 at default threads (see
  [Speed](#speed-against-onnx-runtime)).
- an LLM server. There is no HTTP API, no batching and no quantized LLM weights yet.

## Status

| Area | State |
|---|---|
| ONNX correctness | 63 ops. 485 vendored ONNX node tests are active: 468 pass, and 17 are known gaps that are refused, not answered wrongly. Ten real models match ONNX Runtime 1.32 (see [correctness bars](docs/benchmarks.md#correctness-bars)). |
| ONNX speed, aarch64 | Tuned in 0.4.0 (milestone G1). At or under ONNX Runtime's time on 6 of 10 models at 1 thread, 3 of 10 at default threads and 7 of 10 in the Graviton2 setting, in both measured passes. Not yet measured on real Graviton hardware. |
| ONNX speed, x86_64 | Not tuned. Correct, but 0.6–19× ONNX Runtime's time (see [CHANGELOG](CHANGELOG.md)). |
| LLMs | f32 only, seven families, verified layer by layer against transformers. Prompt cache, prompt lookup, stop strings and a thinking budget. No quantized weights, no server. |
| API stability | None yet. Public APIs may change in any 0.x release. |
| Packaging | Not on crates.io. Build from source. `turbonnx-llm` needs this workspace's patched MiniJinja (see [docs/llm.md](docs/llm.md#using-turbonnx-llm-as-a-library)). |
| Releases | Tags `v0.1.0`, `v0.2.0`, `v0.3.0`; 0.4.0 is not tagged yet. See [CHANGELOG.md](CHANGELOG.md). |
| CI | What [CI](.github/workflows/ci.yml) runs: `clippy` (also with `--all-features`) and release-mode `cargo test` on Linux x86_64, Linux aarch64 and macOS (Apple Silicon), plus the CLI's test-hook tests; `cargo fmt` on Linux x86_64; tests with overflow checks and debug assertions on Linux x86_64 and macOS; the tests again at `TURBONNX_ISA` `dotprod`, `neon` and `scalar` on both aarch64 runners. Also: tests on Windows, `cargo check` at Rust 1.89 and for FreeBSD and NetBSD, each fuzz target for 60 s, and `cargo deny`. |
| Real-model gate | CI can't run `cargo test -p turbonnx-onnx --release -- --ignored`, because the models aren't in the repository; it runs locally before every release. |
| Hardening | Per-session memory budget, bounded constant folding, a panic boundary around ONNX load and run, and fuzz targets (each run for 60 s in CI; not continuous fuzzing). No panic boundary on the LLM path. See [docs/security.md](docs/security.md#hardening-status). |

## Quick start

### Build

You need a Rust toolchain and nothing else. The workspace uses edition 2024 and declares
`rust-version = 1.89`; CI runs `cargo check` at 1.89 and the tests on the latest stable.

```sh
git clone https://github.com/sundarshahi/turbonnx
cd turbonnx
cargo install --path crates/turbonnx-cli    # installs the `turbonnx` binary
```

### Run an ONNX model

```sh
# What does the model need, and can turbonnx run it?
turbonnx info model.onnx
turbonnx info model.onnx --json

# Run it on serialized TensorProto inputs (.pb files); each output is written as <out>/<name>.pb
turbonnx run model.onnx --input images=input_0.pb --out ./out

# Time it on seeded random inputs; --dims gives every dynamic dimension a value
turbonnx bench model.onnx --dims batch=1,height=640,width=640
turbonnx bench model.onnx --dims batch=1,height=640,width=640 --profile --json
```

Exit codes: `0` ok, `1` a runtime or model error, `2` a usage error, `3` an unsupported op or
model feature. The full CLI reference is in [docs/configuration.md](docs/configuration.md#cli).

### Use the ONNX library

turbonnx is not on crates.io yet, so depend on the Git repository:

```toml
[dependencies]
turbonnx-onnx = { git = "https://github.com/sundarshahi/turbonnx" }
ndarray = "0.17"
```

```rust
use std::path::Path;

use ndarray::{ArrayD, IxDyn};
use turbonnx_onnx::{Session, Tensor};

fn main() -> turbonnx_onnx::Result<()> {
    // Checks every node up front: an unsupported op fails here, not mid-run.
    let session = Session::from_path(Path::new("model.onnx"))?;

    let input = session.input_names()[0].clone();
    let x = Tensor::F32(ArrayD::zeros(IxDyn(&[1, 3, 224, 224])));

    // `Session` is `Sync`: many threads may call `run` on one session.
    for (name, out) in session.run(vec![(input, x)])? {
        println!("{name}: {:?} {:?}", out.dtype(), out.shape());
    }
    Ok(())
}
```

`Tensor` is an enum over `ndarray::ArrayD` for f32, f64, i64, i32, i8, u8 and bool.
`Tensor::from_pb_bytes` and `to_pb_bytes` read and write serialized ONNX `TensorProto`s.
`Session::from_path_with_options` and `Session::from_bytes` take `SessionOptions` (a memory
budget, `prefer_speed`); `ModelInfo::from_path` describes a model without building a session.
The protobuf types and kernels are internal; see [docs/architecture.md](docs/architecture.md).

### Run an LLM

```sh
# Downloads into $TURBONNX_HOME/models/Qwen/Qwen3-0.6B (default ~/.turbonnx/home)
turbonnx fetch Qwen/Qwen3-0.6B

M=~/.turbonnx/home/models/Qwen/Qwen3-0.6B
turbonnx generate $M --chat "Write a haiku about rivers." --max-tokens 64
turbonnx chat $M        # one user turn per line; Ctrl-D quits
```

More in [LLMs](#llms) and [docs/llm.md](docs/llm.md).

## Supported models and operators

**Operators.** 63 ONNX operators in the default domain, on f32, f64, i64, i32, i8, u8 and bool
tensors: elementwise math and logic, shape and indexing, reductions, Softmax, LayerNormalization,
BatchNormalization and InstanceNormalization, Dropout (inference), MatMul and Gemm, Conv,
ConvTranspose and pooling, Resize and GridSample, TopK, and dynamic int8 quantization
(DynamicQuantizeLinear, MatMulInteger, ConvInteger). [docs/operators.md](docs/operators.md) has the
full list, the limits of each and the opsets the node tests cover.

**Reference models.** These ten public models are the correctness and speed gate. Their files
are not in this repository.

| Task | Model |
|---|---|
| Face detection | YuNet |
| Face recognition (embedding) | AuraFace / glintr100 |
| Face anti-spoofing | MiniFASNet v2 |
| Body pose | RTMPose-t |
| Object detection | RF-DETR nano (f32), and its dynamically quantized int8 variant |
| Text detection | PP-OCRv6 medium det, PP-OCRv5 mobile det |
| Text recognition | PP-OCRv5 Devanagari rec |
| Speech-to-text | an int8 streaming CTC model |

Eight are checked element by element against ONNX Runtime (`rtol 1e-3`, `atol 1e-4`). The two
int8 models are checked by meaning (same detections; for speech, the transcript within a
near-tie allowance), and every integer node in them is checked bit for bit.
[docs/benchmarks.md](docs/benchmarks.md#correctness-bars) explains why.

Other models work if they stay inside the operator set. Run `turbonnx info` first.

## Speed against ONNX Runtime

Measured on an Apple M2 Pro (10 cores, macOS 27.0.1) against ONNX Runtime 1.32.0 with
`CPUExecutionProvider`, at turbonnx 0.4.0, on 2026-12-12. Median latency, both runtimes
unprofiled, interleaved over 7 rounds, two passes. "×ORT" is turbonnx time divided by ONNX Runtime
time: **below 1.00 is faster, above 1.00 is slower.** Source: [docs/bench/g1.md](docs/bench/g1.md).

| Model | 1 thread ×ORT (pass 1 / 2) | default threads ×ORT (pass 1 / 2) | Graviton2 setting ×ORT (pass 1 / 2) |
|---|---|---|---|
| YuNet | 1.03 / 1.01 | 0.70 / 0.69 | 0.94 / 0.96 |
| AuraFace | 0.85 / 0.83 | 0.76 / 0.71 | 0.77 / 0.78 |
| MiniFASNet v2 | 0.95 / 0.94 | 1.88 / 2.16 | 0.84 / 0.87 |
| RTMPose-t | 1.13 / 1.13 | 1.90 / 1.73 | 1.09 / 1.19 |
| RF-DETR nano fp32 | 0.97 / 0.98 | 1.02 / 0.94 | 0.97 / 0.99 |
| RF-DETR nano int8 | 1.13 / 1.16 | 1.48 / 1.18 | 1.16 / 1.15 |
| PP-OCRv6 det | 0.88 / 0.87 | 0.80 / 0.68 | 0.84 / 0.86 |
| PP-OCRv5 det | 0.97 / 0.93 | 1.15 / 0.91 | 0.85 / 0.88 |
| PP-OCRv5 rec deva | 0.79 / 0.76 | 1.31 / 1.10 | 0.76 / 0.78 |
| STT int8 | 1.05 / 1.06 | 1.11 / 1.00 | 1.08 / 1.08 |

The "Graviton2 setting" runs turbonnx with Neoverse N1 features only (`TURBONNX_ISA=dotprod`) at 2
threads, against ONNX Runtime at 2 intra-op threads, on the same M2 Pro.

What this shows:

- **turbonnx is not yet faster than ONNX Runtime on every model.** The 0.4.0 bar is ≤ 1.00× on every
  model in every column. Counting only models within it in both passes: 6 of 10 at 1 thread, 3 of 10 at
  default threads and 7 of 10 in the Graviton2 setting.
- **Against 0.3.0 on the same machine,** 0.4.0 takes 0.56× to 1.00× of 0.3.0's time on every model at
  1 thread, 2 threads and default threads.
- **Small models still lose at default threads** (MiniFASNet 1.88× / 2.16×, RTMPose 1.90× / 1.73×).
- **The int8 models trail most at 1 thread and in the Graviton2 setting**, where their Softmax and Erf
  keep the arithmetic the int8 correctness bars need. In the Graviton2 setting ONNX Runtime keeps its I8MM
  kernels, which a real Graviton2 doesn't have, so those two rows are pessimistic for turbonnx.
- **Default-thread numbers are noisy.** Other work kept the machine's 1-minute load at 2.5–8.7; the first
  pass's default-thread rows from RF-DETR int8 on ran above 3. 1-thread ratios repeat within ±0.04.
- **Nothing has been measured on real Graviton hardware.** The Graviton2 setting runs the code an N1
  runs, not at an N1's speed.
- For each model that misses, [docs/bench/g1.md](docs/bench/g1.md) lists its largest per-op gaps and the
  lever that would close each one.

**x86_64.** Not tuned. On a 4-vCPU x86_64 VM, turbonnx 0.3.0 took 0.6–19× ONNX Runtime's time (see the
0.3.0 known gaps in [CHANGELOG.md](CHANGELOG.md)). There, f32 MatMul, Gemm and Conv run on the
`gemm` crate's AVX2/FMA kernels and other ops use portable code.

How the numbers are taken, and how to reproduce them: [docs/benchmarks.md](docs/benchmarks.md).

## Memory

Peak resident memory (RSS) for loading the model and running it once, in MiB, against ONNX
Runtime's net RSS (its process minus a Python process that only imports and reads the inputs), at 2
threads and at default threads. Same machine as the speed table; each figure is the median of 5 fresh
processes. Source: [docs/bench/g1.md](docs/bench/g1.md#memory).

| Model | Model file | turbonnx, 2 threads | ×ORT | turbonnx, default threads | ×ORT | ORT net |
|---|---|---|---|---|---|---|
| YuNet | 0.2 | 36.1 | 1.50 | 44.9 | 1.86 | 24.1 |
| AuraFace | 248.6 | 351.3 | 0.93 | 355.2 | 0.94 | 378.4 |
| MiniFASNet v2 | 1.7 | 10.3 | 0.77 | 11.0 | 0.82 | 13.4 |
| RTMPose-t | 12.7 | 31.4 | 0.81 | 32.4 | 0.83 | 38.8 |
| RF-DETR nano fp32 | 103.1 | 151.4 | 0.88 | 158.0 | 0.92 | 172.2 |
| RF-DETR nano int8 | 27.5 | 66.9 | 0.80 | 72.1 | 0.86 | 84.1 |
| PP-OCRv6 det | 59.2 | 243.7 | 0.95 | 263.4 | 1.03 | 256.9 |
| PP-OCRv5 det | 4.6 | 71.3 | 0.89 | 83.4 | 1.04 | 79.9 |
| PP-OCRv5 rec deva | 7.6 | 20.2 | 0.69 | 22.0 | 0.75 | 29.2 |
| STT int8 | 348.4 | 469.3 | 0.75 | 479.0 | 0.77 | 622.6 |

- turbonnx is at most 1.2× ONNX Runtime on 9 of 10 models, and uses less memory than it on 9 of 10 at 2
  threads and 7 of 10 at default threads.
- **YuNet is the exception at 1.50× / 1.86×.** Planned activation slots (ONNX Runtime's "memory
  pattern") did not close it: plain allocation measures the same. The rest is the process baseline, the
  run's inputs and outputs and the worker threads' own buffers, which ONNX Runtime's net figure has no
  counterpart for.
- AuraFace holds about 70 MiB more than in 0.3.0: Winograd keeps each sped-up convolution's weight in its
  transformed form (it runs 1.35× faster at 1 thread for it).
- Peak RSS after 10 runs grows past load + 1 run by up to 18 MiB on some models; 0.3.0 and plain
  allocation grow too, and the plateau over runs 10 to 30 is flat ([g1.md](docs/bench/g1.md#memory)).
- Every model's load peak is within 1.3× its file size + 30 MiB.
- These are macOS figures. Linux (glibc) and real Graviton hosts are not measured for 0.4.0.

How memory behaves:

- **Load.** `Session::from_path` maps the file read-only, decodes one weight at a time and closes
  the mapping before it returns. Constant weights are packed at load and held once.
- **Run.** A value's buffer is freed or reused at its last use. The session keeps large
  activation buffers between runs and reuses them (`TURBONNX_ARENA_BYTES=0` turns this off;
  `Session::trim()` frees them to the allocator, and on glibc back to the OS).
- **Limits.** Each tensor allocation is checked against `TURBONNX_MAX_TENSOR_BYTES` (default
  4 GiB) before it happens. Each session also has a memory budget, by default the host's memory
  limit (physical RAM, or the cgroup limit on Linux when lower; 4 GiB on a platform where neither
  can be read): its weights, folded constants and the values a run holds at once count against
  it. Going over either is an error naming the tensor, the bytes and the limit. Set a tighter
  budget with `SessionOptions::max_session_bytes` or `TURBONNX_MAX_SESSION_BYTES` (`0` turns it
  off).
- **Speed for memory.** `SessionOptions::prefer_speed(true)` holds every eligible 3x3
  convolution in Winograd's form (aarch64): AuraFace ran 1.16× faster at 1 thread and 1.20× at
  default threads, for a load peak of 408 MiB instead of 333 MiB ([g1.md](docs/bench/g1.md)). Details: [docs/configuration.md](docs/configuration.md#memory-limits).

## LLMs

`turbonnx-llm` runs decoder-only models from Hugging Face safetensors checkpoints, on the CPU, in
f32.

- **Families:** Llama, Mistral, Qwen3, Granite, Seed-OSS, Phi-3 and Gemma 4 (text). An
  architecture, layer type, RoPE scaling, activation or norm it does not know is refused with
  `unsupported: ...`, never approximated.
- **Weights:** safetensors, sharded or not. bf16/f16 weights are widened to f32 at load; the
  embeddings and output head stay in their stored dtype. Pickle checkpoints are refused.
- **Tokenizers and chat templates** reproduce transformers 5.26 byte for byte, or refuse. Chat
  templates run under depth, size, memory and work limits, because they come from untrusted model
  files.
- **Verified** layer by layer against transformers (cosine ≥ 0.9999 per token row): Qwen3-0.6B
  whole, with 64 greedy tokens identical; Granite-4.2-3B layers 0..4; Gemma-4-12B-it layers
  0..6; Seed-OSS-36B-Instruct layers 0..2. See
  [docs/llm-model-coverage.md](docs/llm-model-coverage.md).
- **Speed.** At Qwen3-0.6B's shapes on an M2 Pro, 0.3.0's decode measured 107 ms per token
  (median) on a shared, loaded machine ([docs/bench/l1.md](docs/bench/l1.md)). Unreleased decode
  work is not yet measured on real weights.
- **Sampling** follows the model's `generation_config.json` (greedy when it does not sample);
  `--greedy` forces a plain argmax.
- **Prompt lookup** (`--lookup K`, greedy only) checks tokens copied from the prompt in one
  forward; it helps when the reply copies its input, and on aarch64 the output is exactly the
  plain greedy run's.
- **Prompt cache** (`--prompt-cache FILE`) keeps a prompt's keys and values on disk, checked
  against the model's fingerprint.
- **Controls:** `--stop`, `--think-budget`, `--template-arg` and `--tools`.
- **KV cache** is f32 for every position: 224 KiB per token for Qwen3-0.6B, so long contexts need
  a lot of memory.

```sh
turbonnx fetch Qwen/Qwen3-0.6B                          # full checkpoint (HF_TOKEN for gated repos)
turbonnx fetch google/gemma-4-12B-it --layers 0..6      # only the first 6 decoder layers
turbonnx generate $M --prompt "The three primary colours are" --max-tokens 32   # model's sampling, else greedy
turbonnx generate $M --chat "Explain RoPE in one paragraph." --temperature 0.7 --top-p 0.9 --seed 1
turbonnx generate $M --chat "Fix the typo: teh cat sat" --greedy --lookup 8
turbonnx verify $M --oracle dump.safetensors            # per-layer parity with a transformers dump
```

Fetching, sampling, the prompt cache, lookup, tokenizers, chat-template limits and parity
testing: [docs/llm.md](docs/llm.md).

## Architecture

```
turbonnx-cli ──► turbonnx-onnx ──► turbonnx-cpu ──► turbonnx-core
      │                                ▲
      └────────► turbonnx-llm ─────────┘
```

| Crate | What it holds |
|---|---|
| `turbonnx-core` | dtypes, errors and mmap-backed tensors for the LLM path |
| `turbonnx-cpu` | CPU kernels: NEON f32 SGEMM, SDOT/I8MM int8 GEMM, depthwise conv, pooling, elementwise, MLAS math, norms, RoPE, attention; run-time ISA levels |
| `turbonnx-onnx` | the path-safe loader, the graph optimiser, the 63 ops, the activation arena, the memory budget and `Session` |
| `turbonnx-llm` | safetensors weights, Hugging Face hub fetch, tokenizers, chat templates, the decoder, sampling and parity checks |
| `turbonnx-cli` | the `turbonnx` binary |

`tools/` holds the Python oracles (ONNX Runtime and transformers) that write reference outputs,
and the benchmark driver. `vendor/minijinja` is a patched MiniJinja 3.1.0.

More in [docs/architecture.md](docs/architecture.md).

## Platforms and ISA levels

| Platform | State |
|---|---|
| macOS, Apple Silicon | Primary development and benchmark platform. CI runs the test suite on `macos-latest`, also at `TURBONNX_ISA` `dotprod`, `neon` and `scalar`. |
| Linux aarch64 (for example AWS Graviton2, Neoverse N1) | Same kernels as Apple Silicon, at the `dotprod` level. CI runs the test suite on `ubuntu-24.04-arm`, also at `TURBONNX_ISA` `dotprod`, `neon` and `scalar`. The real-model gate runs on a Mac with the higher features turned off (`TURBONNX_ISA=dotprod`). No speed measurements on real hardware yet. |
| Linux x86_64 | The unit suite passes (checked on a 4-vCPU x86_64 VM); CI runs it on `ubuntu-latest`. Speed is not tuned. The int8 speech model has not been measured on x86 under its current, margin-based bar (0.3.0 missed the earlier, exact bar there, as ONNX Runtime x86 itself does). |
| Windows | CI builds it and runs the test suite on `windows-latest`. Tests that need Unix (symlinks, FIFOs) do not run there; the hard-link refusals do. Speed not measured. |

turbonnx detects CPU features at run time, so one binary serves every CPU of an architecture. On
aarch64 the levels are `scalar < neon < dotprod < i8mm`. `TURBONNX_ISA` caps the level the
kernels use. It can lower the level, never raise it above what the CPU has.

```sh
turbonnx isa
# detected: i8mm (neon dotprod i8mm; unused: bf16 fp16)
# effective: i8mm

TURBONNX_ISA=dotprod turbonnx isa
# detected: i8mm (neon dotprod i8mm; unused: bf16 fp16)
# effective: dotprod
```

Whole models give byte-identical outputs at every level a CPU can run; a test guards this. The
x86_64 level names (`avx2`, `avxvnni`, `avx512`, `avx512vnni`, `amx`) are accepted, but no x86
kernel reads them yet. The third-party `gemm` crate, used for some matrix products, does its own
detection and ignores the cap.

## Configuration

| Variable | Default | Effect |
|---|---|---|
| `RAYON_NUM_THREADS` | one per logical CPU | Thread pool size. `1` makes everything single-threaded. On Apple silicon, small models can run faster at the performance-core count ([details](docs/configuration.md#threads)). |
| `TURBONNX_ISA` | detected level | Caps the ISA level (`scalar`, `neon`, `dotprod`, `i8mm` on aarch64). An unknown value is an error when an ONNX session is built or an LLM decoder is loaded. |
| `TURBONNX_MAX_TENSOR_BYTES` | 4 GiB | Allocation limit for each tensor. |
| `TURBONNX_MAX_SESSION_BYTES` | the host's memory limit (4 GiB where it can't be read) | Memory budget of each ONNX session. `0` turns it off. |
| `TURBONNX_ARENA_BYTES` | 1 GiB | Cap on the bytes a session keeps to reuse activations. `0` turns reuse off. |
| `TURBONNX_DISABLE_OPT` | unset | Turns optimiser passes off: `all`, or a comma list of pass names. |
| `TURBONNX_HOME` | `~/.turbonnx/home` | Where `fetch` stores models. |
| `TURBONNX_MIN_FREE_GIB` | 20 | `fetch` refuses a file that would leave less free disk (checked on Unix and Windows). |
| `HF_TOKEN` | unset | Hugging Face token for gated repositories. |

Details, the optimiser pass names and the test-only variables:
[docs/configuration.md](docs/configuration.md).

## Roadmap

The long-term goal is one pure-Rust engine for classic ONNX models and open-weight LLMs, on CPUs
first and GPUs later. A high-level view of the
[program plan](docs/superpowers/plans/2026-12-04-turbonnx-program-plan.md):

| Milestone | Scope | State |
|---|---|---|
| M1 (O1) | CPU ONNX runtime, 61 ops, parity with ONNX Runtime | Done in 0.1.0 |
| L1 | f32 LLM decoder, seven families, parity with transformers | Done in 0.2.0 |
| O2 | ONNX CPU speed and memory: own kernels, optimiser, arena | Done in 0.3.0 |
| G1 | ARM speed and memory for Graviton2-class CPUs; run-time ISA levels; hardening; LLM decode | Delivered in 0.4.0 (not tagged yet): faster than 0.3.0 on all 30 measured cells; some bars unmet (speed ≤ 1.0× ONNX Runtime on several models, YuNet's memory, RSS after 10 runs); see [docs/bench/g1.md](docs/bench/g1.md) |
| X1 | x86_64 speed: AVX2 and AVX-512 kernels | Planned |
| K1 | CPU kernel library: quantized GEMV/GEMM, attention, MoE | Planned |
| L2–L4 | Quantized weight formats (GGUF, FP8, MXFP4, INT4), MoE and MLA, newer attention families | Planned |
| L5 | An HTTP server | Planned |
| O3 | Wider ONNX operator coverage | Planned |
| K2, O4, L6 | GPU backends (CUDA, Metal, ROCm, Vulkan) | Planned |
| R | Release work: a fuzz target for every parser, crates.io, signed binaries, SBOM | Planned |

Each milestone's plan is written when it starts, from what the one before it measured. No dates
are promised.

## Documentation

- [docs/README.md](docs/README.md): index of all docs
- [docs/architecture.md](docs/architecture.md): crates, the load and run path, the optimiser,
  kernels, threading
- [docs/operators.md](docs/operators.md): supported operators and their limits
- [docs/benchmarks.md](docs/benchmarks.md): methodology and how to reproduce
- [docs/configuration.md](docs/configuration.md): CLI reference and environment variables
- [docs/llm.md](docs/llm.md): the LLM path
- [docs/security.md](docs/security.md): threat model
- [CHANGELOG.md](CHANGELOG.md)

## Contributing

Contributions are welcome: bug reports, new operators, kernels, models that fail, and benchmark
results on hardware we lack (Graviton, x86). [CONTRIBUTING.md](CONTRIBUTING.md) covers the build,
the test tiers, the CI gates, how to add an operator and how to report a performance change. This
project follows the [Contributor Covenant](CODE_OF_CONDUCT.md).

## Security

turbonnx treats model files, tokenizers and chat templates as untrusted input. If you find a way
to make it crash, hang, use unbounded memory, or read or write files outside the model directory,
please report it privately. See [SECURITY.md](SECURITY.md).

## License

Licensed under either of

- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE) or
  <http://www.apache.org/licenses/LICENSE-2.0>)
- MIT license ([LICENSE-MIT](LICENSE-MIT) or <http://opensource.org/licenses/MIT>)

at your option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.

Parts of turbonnx are ported from ONNX Runtime (MIT) and Hugging Face transformers (Apache-2.0).
It vendors a patched MiniJinja (Apache-2.0) and ONNX's node test data (Apache-2.0).
[NOTICE](NOTICE) lists every third-party attribution.
