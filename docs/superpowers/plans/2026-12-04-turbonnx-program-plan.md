# turbonnx — complete build Program Plan

> **For agentic workers:** this is the program-level plan. Each milestone below gets its own step-level plan in
> `docs/superpowers/plans/` when it starts. Execute those with superpowers:subagent-driven-development
> (recommended) or superpowers:executing-plans. M1 = O1 already has one:
> `2026-12-04-turbonnx-m1-cpu-onnx.md`. Step-level detail for later milestones is written just before each
> starts, because each depends on what the one before it measured. That includes the kernel-language
> choice and which ORT/llama.cpp kernels are worth porting.

**Goal:** One open-source, pure-Rust engine (`turbonnx`). It replaces ONNX Runtime for classic models and serves
every frontier open-weight LLM, up to the 2.8T-parameter Kimi K3.1-Pro. It works across CPU, NVIDIA, AMD,
Apple and Vulkan GPUs, and across several machines.

**Architecture:**
- One Cargo workspace with shared core and kernel crates.
- Two front ends:
  - `turbonnx-onnx` for ONNX graphs.
  - `turbonnx-llm` for safetensors + GGUF models, implemented per architecture family.
- Built on top of those: a server (`turbonnx-serve`), multi-device/multi-machine execution (`turbonnx-dist`) and an
  offline compressor (`turbonnx-quant`).
- Correctness is always proven against a reference:
  - ONNX: ORT 1.32.0.
  - LLMs: HF transformers or the model's official code.
  - Serving: vLLM outputs.
  - GGUF: llama.cpp/gguf-py.

**Tech Stack:**
- Rust 2024 (stable 1.98 installed).
- Building blocks: prost/protox, ndarray (M1 only), gemm, safetensors, tokenizers, tiktoken-rs, minijinja,
  llguidance, axum/tokio, cudarc, objc2-metal, CubeCL or cutile-rs (the K2 spike decides), PyO3, cbindgen.
- Python is used for the oracles only.

**Spec:** `docs/superpowers/specs/2026-12-04-turbonnx-design.md` · model list: `docs/llm-model-coverage.md`

## Global Constraints

- **Location.** Home is `<repo>`. Model weights and fixtures go in `$TURBONNX_HOME`, never in the
  repo, and never under `the editor's open projects folder`.
- **Licence.** `MIT OR Apache-2.0`. Ported code keeps its origin notice: ORT (MIT), ggml/llama.cpp (MIT), MLAS
  (MIT). Do not port GPL/AGPL or non-commercial code. Do not run CUDA kernels whose licence forbids
  redistribution.
- **Dependencies.** No C/C++ at build time or bundled. Allowed only when loaded at run time: the CUDA driver,
  cuBLAS/cuBLASLt, cuDNN, NCCL, the Metal framework, ROCm/HIP/rocBLAS/RCCL, and the Vulkan loader.
- **No pickle.** Untrusted model files never execute code. `.bin`/`.pt` pickle checkpoints are refused.
  Formats are safetensors, GGUF and ONNX only.
- **Path safety.** Every external path in a model file stays inside the model directory.
- **Bad input never panics.** Every parser returns `Err` on bad input and has a fuzz target before its
  milestone is released.
- **Correctness bars:**
  - ONNX: as in the M1 plan.
  - LLM, fp32 compute against an fp32 reference:
    - per-layer cosine ≥ 0.9999 and max relative error ≤ 1e-3;
    - 64-token greedy output identical on the smallest family model.
  - Quantized or low precision: every turbonnx token is in the reference's top-5 logprobs (the vLLM rule),
    and the eval suite score is within 1 point of the reference at the same precision.
- **Server security.** The server requires an API key by default. Multi-machine transport is authenticated
  and encrypted.
- **Commits.** Plain conventional commits with no AI attribution lines. Nothing is pushed, published or
  released publicly without the user's go.
- **End of each milestone.** It leaves:
  - a tag;
  - a CHANGELOG entry;
  - a bench report in `docs/bench/`;
  - a review by someone who did not write it, who tries to break every stated guarantee by running it.

## Review Focus

These are the five failure modes most likely to bite a user and not covered by any single milestone's
happy path.

1. **A new model uses a block turbonnx lacks.** turbonnx must refuse with `unsupported: <block> in layer <n>`,
   never run it wrongly. The test lives in L1: a config with an unknown `layer_types` entry gives that
   error.
2. **The context is longer than memory can hold** (e.g. 1M tokens). turbonnx must reject with a clear 4xx or
   offload, and must never be OOM-killed. The test lives in L5: a request over the KV budget returns 400
   naming the limit.
3. **Mixed-length concurrent requests, and clients that disconnect mid-stream.** KV pages and recurrent
   states must be freed. The test lives in L5: a 1-hour soak that ends with page count = 0.
4. **FP4/FP8 weights on hardware without FP4/FP8 units** (M2, T4). The dequant fallback must give the
   reference value exactly. The test lives in L2: CPU dequant is bit-exact against the reference for
   every format.
5. **Tool calls, reasoning tags and chat templates differ per family.** API output must equal what vLLM
   returns for the same model. The test lives in L5: recorded vLLM responses are compared per family.

---

## Workspace map (the contracts between crates)

| Crate | Owns | Key interface other crates use |
|---|---|---|
| `turbonnx-core` | dtypes, tensor, buffers, devices, threads | `DType` (f32/f16/bf16/f8e4m3/f8e5m2/i64/i32/i8/u8/bool + `Quant(QuantFormat)`); `QuantFormat` (Ggml(type), Mxfp4, Mxfp8, Nvfp4, Fp8Block{rows, cols, scale}, Int4Group{group, zero_point}); `Device` (Cpu, Cuda(n), Metal(n), Rocm(n), Vulkan(n)); `Tensor { dtype, shape, strides, buffer, offset }` with mmap-backed buffers |
| `turbonnx-cpu` | CPU kernels with runtime ISA dispatch | `matmul`, `gemv_quant(QuantFormat, …)`, `moe_grouped_gemm`, `attention_{prefill,decode}`, `rms_norm`, `rope(kind)`, `ssm_scan`, `delta_rule_{chunk,step}`, `conv2d` / `im2col` (ONNX) |
| `turbonnx-gpu` | GPU backends | `trait Backend` (one impl each for CUDA, Metal, ROCm, Vulkan) with the same op set as `turbonnx-cpu`, plus `paged_attention` and `sampling` |
| `turbonnx-onnx` | ONNX load, optimize, execute | `load_model`, `Session::{new, run}`. This is M1, and it is moved onto `turbonnx-core` kernels in O2 |
| `turbonnx-llm` | weights, tokenizers, templates, families, caches, generation | `Model::load(source, &LoadOptions)`; `Model::forward(&Batch, &mut CacheView) -> Logits`; `enum LayerCache { PagedKv, Recurrent, CompressedKv, IndexerKv }`; `Tokenizer`; `ChatTemplate` |
| `turbonnx-serve` | HTTP APIs, scheduler, paged cache manager, spec-decoding, parsers | `Engine::submit(Request) -> Stream<Event>` |
| `turbonnx-dist` | placement and parallelism | `Placement::plan(model, &Cluster) -> Plan`; `Transport` (NCCL, RCCL, encrypted TCP, RDMA) |
| `turbonnx-quant` | the offline compressor | `quantize(model, &QuantRecipe) -> Artifact`; `eval(model, &Suite) -> Scores` |
| `turbonnx-ffi` | C API + Python module | `turbonnx.h`, `import turbonnx` |
| `turbonnx-cli` | the `turbonnx` binary | `info`, `run`, `bench`, `fetch`, `verify`, `generate`, `chat`, `serve`, `quantize` |

## Test tiers and hardware

| Tier | Where | What it proves |
|---|---|---|
| 1 | This Mac (M2 Pro, 16 GB RAM, 42 GB free disk) + public CI | Unit tests, ONNX node tests, ORT parity on the 10 real models, smallest model per family end to end, and **layer-slice parity for every frontier model**: `turbonnx fetch --layers 0..N` pulls only those tensors over HTTP range requests and is compared with the HF transformers reference on the same N layers |
| 2 | Free: Kaggle (2×T4 / TPU), Lightning credits, public-repo CI runners (x86 AVX-512) | CUDA correctness on small models; x86 kernel speed |
| 3 | Big hardware (**user's call**): 1 GPU + 768 GB–1.5 TB RAM server, 4× Mac Studio 512 GB, or 8×H200/B200 hours | Full-size frontier runs, GPU speed against vLLM, multi-machine |

## Phases (what runs in parallel)

```
Phase 1  O1 ONNX CPU correctness ─┐      L1 LLM core + families A/B (CPU)      R continuous (CI, fuzz)
Phase 2  O2 ONNX CPU speed ◄── K1 CPU kernel library ──► L2 weight formats ──► L3 MoE + MLA
Phase 3  O3 ONNX full coverage      K2 GPU kernel layer      L4 new attention families      L5 server
Phase 4  O4 ONNX on GPU ◄────────── K2 ──────────► L6 GPU LLM serving ──► L7 trillion scale   L8 compressor
Phase 5  P product switch-over (C/Python API)       L9 multimodal                            R public release
```

---

## Milestones

Size: M ≈ one 10–15-task plan · L ≈ 15–25 tasks · XL ≈ 25+ tasks, and may split into two plans.

### O1 — ONNX CPU correctness (M) · plan written
The user's 10 models give the same outputs as ORT 1.32.0, and the ONNX node tests pass for the 61 ops.
See `2026-12-04-turbonnx-m1-cpu-onnx.md` (13 tasks).

### L1 — LLM core + families A/B on CPU (L) · Phase 1, parallel with O1
1. `turbonnx-core` v0: dtypes, mmap tensors.
2. safetensors loader (sharded index, dtype map). `turbonnx fetch` from HF with resume and sha256 checks.
   `turbonnx fetch --layers 0..N` builds a truncated checkpoint and config from range requests.
3. Tokenizers:
   - HF `tokenizer.json`, tiktoken (Kimi, gpt-oss) and SentencePiece.
   - minijinja chat templates (HF filters) and Harmony.
   - Parity: token ids equal HF on a 2,000-string corpus (Devanagari, CJK, emoji, code, special tokens).
4. `turbonnx-cpu` v0:
   - matmul f32/bf16 (gemm crate), RMS/LayerNorm, all RoPE variants, SwiGLU/GELU.
   - Attention: GQA/MQA, SWA, sinks, softcap, gate, qk-norm.
5. LLM oracle:
   - `tools/llm_oracle.py` (transformers, fp32, CPU) dumps per-layer hidden states and logits.
   - `turbonnx verify` reports cosine, max abs and max rel per layer.
6. Generic decoder for families A/B from `config.json`:
   - contiguous KV;
   - seeded sampler (greedy, temperature, top-k/p, min-p, repetition);
   - `turbonnx generate` and `turbonnx chat`;
   - an unknown block gives an `unsupported` error (Review Focus 1).

**Done when:**
- Qwen3-0.6B passes per-layer parity and gives identical 64-token greedy output against transformers.
- Slice parity passes for granite-4.2-3b (first 4 layers), gemma-4-12B-it (first 6 layers, which
  include the first global layer), and Seed-OSS-36B (first 2 layers).
- Full fp32 runs of 3B+ models don't fit in 16 GB, and gpt-oss needs MoE, so gpt-oss moves to L3.
- Step-level plan: `2026-12-04-turbonnx-l1-llm-core.md`.

### O2 — ONNX CPU speed (L) · Phase 2
1. Graph optimizer: constant folding; Conv+BN/activation, Gemm+activation, LayerNorm, GELU and Attention
   fusions.
2. Arena memory planner.
3. Intra- and inter-op threads.
4. Move `turbonnx-onnx` onto `turbonnx-core` tensors and K1 kernels.

**Done when:** median latency ≤ 1.10× ORT on all 10 models, on the M2 Pro and on an x86 AVX-512 runner.

### K1 — CPU kernel library (XL) · Phase 2
1. ISA dispatch: AVX2, AVX-512 (F/VNNI/BF16), AMX (BF16/INT8), NEON (dotprod/i8mm/bf16), SME2.
2. MLAS ports: SGEMM, BF16/F16 GEMM, QGEMM, NCHWc and depthwise conv.
3. Quantized GEMV/GEMM for every ggml type, MXFP4, NVFP4, FP8 block and INT4 g32 (ggml-style dot
   products, ported).
4. Grouped MoE GEMM.
5. Attention prefill/decode.
6. SSM scan and delta-rule kernels.

**Done when:**
- each kernel is ≤ 1.10× MLAS/ggml on the same ISA;
- integer kernels are bit-exact against a scalar reference;
- float kernels are within the reference's rounding.

### L2 — Weight formats (L) · Phase 2
1. GGUF reader covering all ggml types.
2. FP8 blocks of 128² and 32² with ue8m0 scales.
3. compressed-tensors INT4 g32.
4. GPTQ and AWQ.
5. MXFP4 and MXFP8.
6. NVFP4.
7. Dequant fallback on hardware with no native units (Review Focus 4).

**Done when:**
- dequant is bit-exact against gguf-py, compressed-tensors and transformers for every format;
- gpt-oss-20b (MXFP4) passes top-5 containment;
- Qwen3-0.6B Q4_K_M passes against llama.cpp logits.

### L3 — MoE + MLA (L) · Phase 2
1. Routing: softmax top-k, sigmoid + bias (noaux_tc, group-limited), sqrtsoftplus, hash.
2. Shared experts, first-k dense layers, routed scaling.
3. MLA with and without q-LoRA, with an absorbed decode path.
4. Clamped SwiGLU.
5. CPU grouped expert GEMM.

**Done when:**
- Moonlight-16B-A3B and gpt-oss-20b give identical greedy output;
- slice parity passes for the first dense layer plus 2 MoE layers of: Kimi K2.6, Mistral-Large-4,
  DeepSeek-V3.x, Ergo, Step-5, Beam, Inkling, MiMo-V2.6-Pro, K-EXAONE-2.0.

### L4 — New attention and recurrent families D–I (XL) · Phase 3
1. `LayerCache` holding paged KV, recurrent state, compressed KV and the indexer cache.
2. Family D: DSA lightning indexer (top-1024/2048) and IndexCache.
3. Family E (DeepSeek-V4): CSA/HCA/SWA, mHC, hash routing, Engram, cross-layer KV.
4. Family F1: KDA.
5. Family F2: Gated DeltaNet (chunked prefill, recurrent decode) and QSA.
6. Family F3: GLM gated linear.
7. Family G: Mamba-2 SSD and LatentMoE.
8. Family H: MSA block-sparse.
9. Family I: short conv.

**Done when:**
- the smallest members run end to end: Ling-3.0-tiny, Qwen3.5-0.8B, Granite-4.0-H-1B, LFM3-1.7B;
- slice parity passes for: GLM-5.3, Hy4, ERNIE-5.5-Flash, DeepSeek-V4-Pro, V4.1-Flash, Kimi K3.1-Pro,
  Qwen3.8-2.4T, Qwen3.8-Flash-Next, GLM-5.3-Flash, MiniMax-M3, Nemotron-3-Ultra.

### L5 — Server `turbonnx serve` (XL) · Phase 3, CPU/Metal first
1. APIs: OpenAI chat, completions and responses; Anthropic messages; SSE.
2. Continuous-batching scheduler and paged KV with a radix prefix cache.
3. Chunked prefill and FP8 KV.
4. Structured output through llguidance.
5. Tool-call and reasoning parsers per family (Review Focus 5).
6. n-gram and MTP speculative decoding.
7. API keys and rate limits, on by default.
8. Prometheus metrics.
9. Cancel on disconnect, and context-budget rejection (Review Focus 2 and 3).

**Done when:**
- the OpenAI and Anthropic SDK test suites pass against it;
- a 1-hour 16-client soak with cancellations leaks nothing;
- it beats llama.cpp server at 8 concurrent users on the Mac.

### K2 — GPU kernel layer (XL) · Phase 3
1. Spike: compare CubeCL, cutile-rs, and cudarc+NVRTC / objc2-metal direct, on three kernels:
   - bf16 GEMM;
   - paged decode attention;
   - MXFP4 grouped-MoE GEMM.

   Pick a winner per backend by measurement.
2. Full kernel set:
   - CUDA: sm80, sm90 (FP8), sm100 (FP4).
   - Metal: M-series, Metal 4 tensor ops.
   - ROCm: MI300/MI355 MXFP4.
   - Vulkan.

**Done when:**
- each kernel is within 15% of cuBLASLt / FlashInfer / MLX on its own hardware;
- correctness passes on the Kaggle T4 and on the Mac's Metal.

### O3 — ONNX full coverage (XL) · Phase 3
1. All standard ops for opsets 1–28.
2. f16, bf16, fp8 and int4.
3. Sequence and optional types.
4. If, Loop and Scan.
5. ORT contrib ops: MatMulNBits, GroupQueryAttention, SkipSimplifiedLayerNorm, RotaryEmbedding, QMoE and
   others.

**Done when:**
- it passes ≥ 1,705 of the 2,033 ONNX backend tests, which is ORT 1.32's score;
- the top-100 Hugging Face ONNX models match ORT.

### L6 — GPU LLM serving (XL) · Phase 4
1. L1–L5 running on K2.
2. Captured decode graphs.
3. In-node tensor parallel (NCCL/RCCL).
4. Flash prefill.
5. FP8 and FP4 tensor-core paths.
6. EAGLE-3 and DSpark drafters.

**Done when:**
- on 1× H100, a 30B-class FP8 model at 16 and 64 concurrent users reaches ≥ 80% of vLLM's throughput;
- on 8× H200/B200, DeepSeek-V4.1-Flash and GLM-5.3 pass top-5 containment against vLLM (Tier 3).

### O4 — ONNX on GPU (L) · Phase 4
The 10 models run through K2 on CUDA and Metal first.

**Done when:** outputs match ORT CUDA / CoreML, at ≤ ORT latency.

### L7 — Trillion scale `turbonnx-dist` (XL) · Phase 4
1. A placement planner that puts layers and experts on GPU, CPU RAM, SSD or another machine.
2. Experts in CPU RAM on K1 AMX/AVX-512/NEON kernels.
3. Expert and tensor parallel across GPUs.
4. Pipeline parallel across machines over encrypted, authenticated TCP.
5. RDMA over Thunderbolt 5 for Macs.
6. Streaming cold experts from SSD.

**Done when (Tier 3):**
- Kimi K2.6 runs on 1 GPU + 768 GB RAM at ≥ 10 tok/s;
- it runs on 4× Mac Studio at ≥ 25 tok/s;
- Kimi K3.1-Pro and DeepSeek-V4-Pro run at native 4-bit on an 8×B200 node and pass top-5 containment
  against vLLM.

### L8 — Compressor `turbonnx quantize` (L) · Phase 4
1. imatrix.
2. Dynamic per-layer bit allocation.
3. GGUF and native export.
4. REAP expert pruning.
5. A fixed eval suite: MMLU-Pro 200, GSM8K 100, code 100, long-context needle, tool calling 50.

**Done when:**
- our ~2.7-bit Kimi K2.6 scores ≥ Unsloth's UD-Q2_K_XL on the suite;
- Qwen3.8-2.4T fits in ~1.3 TB at about 4 bits, within 1 point of FP8.

### L9 — Multimodal (L) · Phase 5
1. Encoders: MoonViT-V2, Qwen ViT, Gemma 4 vision/audio, Pixtral, C-RADIO, Meta PE, MiMo, MiniMax 3D-RoPE.
2. Image, video and audio input in the API.

**Done when:** each family's smallest VLM matches reference logits on fixed prompts.

### P — Product switch-over (M) · Phase 5, user's go per product
1. A C API (cbindgen) and Python bindings (PyO3/maturin).
2. The face helper, OCR and speech on turbonnx behind a flag, with a 2-week A/B against ORT on real cameras
   and bills.
3. A self-hosted LLM behind the existing vendor-neutral, OpenAI-compatible AI gateway.

### R — Release (M, continuous)
1. Fuzz every parser.
2. Signed, reproducible binaries: macOS arm64, Linux x86_64/arm64 with and without CUDA, Windows.
3. An SBOM.
4. crates.io.
5. A docs site.
6. The model coverage table generated by CI.
7. Licence warnings in `turbonnx info` (from `docs/llm-model-coverage.md`).
8. A break-it review before every public release.

---

## New frontier model playbook (target: about 1 week per model)
1. Map its `config.json` to a family, or add the missing block. Until then turbonnx refuses with
   `unsupported` (Review Focus 1).
2. Slice parity on the Mac.
3. The family's smallest member end to end.
4. Its weight format against the reference (L2).
5. Tool-call and reasoning parser against recorded vLLM output (L5).
6. A full-size Tier-3 run when hardware is booked.
7. A row in `docs/llm-model-coverage.md`.

## Risks
1. **GPU speed vs vLLM/FlashInfer.** The K2 spike measures first. Runtime-loaded vendor libraries are allowed.
2. **New architectures every quarter.** There are 11 families today. Block-based families plus the
   playbook keep this manageable.
3. **No Tier-3 hardware.** Full-size claims stay unproven until the user picks hardware. Slice parity
   proves the math, but not memory or speed at scale.
4. **42 GB of free disk.** From L3 on, model slices and caches need an external SSD (≥ 2 TB).
5. **Scope.** This is about the size of ORT, vLLM and llama.cpp together. O1 (the user's products) and
   L1/L5 (small LLMs on the Mac) are ordered so useful releases arrive early.
