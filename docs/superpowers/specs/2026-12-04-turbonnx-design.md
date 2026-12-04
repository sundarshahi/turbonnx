# turbonnx — a pure-Rust inference engine (design)

Date: 2026-12-04 · Research page: `<notes>/RUST-INFERENCE-ENGINE-2026-12-04.html`

## Why

ONNX Runtime (ORT) runs the user's vision, OCR and speech models. It is about 550k lines of C++ for the CPU
core and 3.7M lines in total. Microsoft made its GitHub repo private on 2026-11-17, during a supply-chain
investigation, and has given no date for restoring it. Binaries are still on PyPI and NuGet, but the
official source can no longer be downloaded.

No Rust project both runs ONNX models and serves LLMs. The user wants a fully open-source,
cross-platform Rust engine that:

- replaces ORT,
- adds an LLM server,
- runs the 4-bit formats that today's 1T+ parameter models ship in.

## Requirements added by the user (2026-12-04, later)

- **"For LLM, must run frontier OSS models, the best, and all."** The LLM side must run every
  frontier open-weight model, plus the best of the rest.
  - The coverage list lives in `docs/llm-model-coverage.md` and is refreshed for each new model
    release.
  - Closed models (GPT, Claude, Gemini) are out of scope because their weights are not public.
- **"Plan for complete build, not just a part."** The program plan
  (`docs/superpowers/plans/2026-12-04-turbonnx-program-plan.md`) covers every milestone through to
  release. Each milestone gets a step-level plan when it starts, because each one depends on what
  the previous milestone measured.

## Hard constraints found 2026-12-04

- **The dev machine** is an Apple M2 Pro with 16 GB RAM, 10 cores and 42 GB free disk. Frontier models
  (245 GB–1.5 TB even at low bits) cannot be downloaded or run on it, so correctness is proven three
  ways:
  1. Layer-slice parity. Fetch only a few layers' tensors through HTTP range requests on the
     safetensors files, and compare hidden states against the reference implementation.
  2. The smallest member of each architecture family, run end to end on the Mac or on free
     Kaggle GPUs.
  3. Full-size runs on rented or owned big hardware. Which hardware is the user's call.
- **Vendor GPU libraries.** "No C/C++ dependency" means nothing C/C++ at build time or bundled.
  The hardware's own interfaces loaded at run time (CUDA driver, cuBLAS/cuBLASLt, NCCL, the Metal
  framework, ROCm/HIP) are allowed. They have no pure-Rust equivalent at peak speed.

## Goals (whole program, in milestones)

The program plan renames these milestones into tracks:

| Here | Program plan |
|---|---|
| M1 | O1 |
| M2 | O2 + K1 |
| M3 | K2 + O4 |
| M4 | L1–L6 |
| M5 | L7 + L8 |

The program plan also adds O3 (full ONNX coverage), L9 (multimodal), P (product switch-over) and R
(release).

1. **M1 (this plan):** a CPU ONNX runtime in pure Rust. It runs the user's 10 real models with the same
   outputs as ORT 1.32.0.
2. **M2:** CPU performance within 10% of ORT on those models. This means porting the hot MLAS kernels,
   graph fusions and a memory planner.
3. **M3:** GPU support through CubeCL (CUDA, ROCm, Metal, Vulkan, WebGPU), plus ORT's LLM contrib ops
   (MatMulNBits, GroupQueryAttention, QMoE).
4. **M4:** an LLM server: OpenAI/Anthropic API, continuous batching, paged KV, prefix cache, FP8 KV,
   native FP8/INT4/MXFP4/NVFP4/GGUF, speculative decoding.
5. **M5:** trillion scale: MoE experts in CPU RAM, expert/pipeline parallel, authenticated multi-machine,
   and an offline compressor.

## Non-goals (for now)

- Training.
- ORT's classic-ML ops.
- The long tail of ORT execution providers (DirectML, NNAPI, CANN, RKNPU…).
- NPUs.
- Browser builds.
- A line-by-line port of all of ORT.

## Anti-goals

These would make it a failure even if it "works":

- Outputs that silently differ from ORT.
- A C/C++ dependency in the library.
- Reading files outside the model directory.
- A panic on a malformed model.
- GPL/AGPL code, because the binary ships to end-user PCs.

## Approaches considered

- **A. Port ORT line by line.** Rejected: 3.7M lines and monthly releases to chase.
- **B. New engine, porting ORT's semantics op by op.** Chosen. The verified ORT source is the reference
  and ORT 1.32.0 is the test oracle; existing Rust crates are reused where they fit.
- **C. Only contribute upstream (tract/Burn/mistral.rs).** Rejected: the user wants their own engine.
- **D. Keep ORT binaries from PyPI/NuGet as a bridge.** This is separate work on the face-helper build.

## Decisions (made by Claude after the user said "start work"; open to correction)

- **Name and location.** The name is `turbonnx`, used for the crate, the binary and the folder.
  - The user rejected `dhara` as confusing and asked for a name that contains "ONNX" plus a catchy word.
  - On 2026-12-04 the name was free on crates.io, and GitHub had no repo with that exact name.
  - ONNX is a Linux Foundation trademark. Use it descriptively ("runs ONNX models"), and never imply the
    project is official ONNX or Microsoft software.
  - It lives at `<repo>`, never under `the editor's open projects folder`.
- **Licence.** `MIT OR Apache-2.0`. Ported ORT code keeps Microsoft's MIT notice. ONNX proto files and
  test data keep Apache-2.0. Both are credited in `NOTICE`.
- **Reference source.** ORT v1.32.0 = commit `fab30a46491a40f5e4c968b80e8a59acbbb91b53`. Three
  sources agree on this commit:
  - mirror `vantt/onnxruntime`,
  - mirror `brianmacy/onnxruntime`,
  - the Software Heritage git snapshot of 2026-11-14 (`bb4b98ed…`), taken before the incident.

  The clone is at `<onnxruntime-src>/v1.32.0`. It is read-only: never build it or run its
  scripts.
- **M1 scope.** The 61 standard `ai.onnx` op types used by the user's 10 models (opsets 11–20), plus
  the official ONNX node conformance tests for those ops.
- **M1 simplicity.** Contiguous row-major tensors on `ndarray`. GEMM through the pure-Rust `gemm` crate.
  No fusions and no constant folding; those belong to M2.

## Left to the builder

Internal helper structure inside each op file; error message wording; the exact crate versions
(take the latest that resolve).
