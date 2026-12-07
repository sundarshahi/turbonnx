# LLM model coverage: what turbonnx must run

**Snapshot:** 2026-12-04. Research came from Hugging Face model cards, `config.json` files, LICENSE files and leaderboards (BenchLeader, Artificial Analysis open weights). Eight repos were spot-checked against the HF API on the same day: Kimi-K3.1-Pro, DeepSeek-V4-Pro, GLM-5.3, Qwen4-35B-A3B, Ergo, gpt-oss-20b, Ling-3.1-flash and Moonlight-16B-A3B.

**Refresh rule:** refresh this file for every new frontier release. CI will generate the "status" column once the L-milestones land.

**Requirement (user, 2026-12-04):** run every frontier open-weight LLM, the best ones and all of them. Closed models (GPT, Claude, Gemini) are out of scope because their weights are not public.

## Families (code is shared inside a family)

| Family | What's special | Members (frontier, Dec 2026) | Smallest test model (16 GB Mac) | Milestone |
|---|---|---|---|---|
| **A** Dense / MoE GQA (Llama/Qwen3 style) | GQA, RoPE, SwiGLU, qk-norm | Seed-OSS-36B, Granite 4.x, Phi-4, Olmo, Command A+, Muse-Spark-Open? (layer mix not public) | Qwen3-0.6B, Granite-4.2-3B | L1 |
| **B** Sliding-window : global hybrid | SWA windows 128–4096, attention sinks, softcap, output gate, k=v sharing, per-layer embeddings | gpt-oss-120b/20b, Gemma 4 (all sizes), Ergo 1.1T, Step-5, Beam-1.0, Inkling, K-EXAONE-2.0, MiMo-V2.6-Pro | gemma-4-E2B / 12B Q4; gpt-oss-20b (~13 GB, tight) | L1 + L3 (MoE) |
| **C** DeepSeek-V3 MLA + MoE | MLA (q-LoRA or none, absorbed decode), sigmoid/noaux routing, shared experts, first-k dense | Kimi K2.6 (INT4), Mistral-Large-4-1T, DeepSeek V3.x | Moonlight-16B-A3B Q4 (~9 GB) | L3 |
| **D** MLA + DSA sparse indexer | lightning indexer top-1024/2048, IndexCache | GLM-5.3, Hy4, ERNIE-5.5-Flash, Kimi K3.1-Pro (full-attention layers) | none under 280B → truncated layers | L4 |
| **E** DeepSeek-V4 | CSA + HCA compressed KV, SWA branch, mHC, hash routing, Engram, cross-layer KV sharing | DeepSeek-V4-Pro 1.6T, V4.1-Flash | none → truncated layers | L4 |
| **F1** KDA linear + gated MLA | Kimi Delta Attention recurrent state, MLA without RoPE | Kimi K3 / K3.1-Pro 2.8T, Kimi-Linear, Ling-3.1-flash | Ling-3.0-tiny 7.9B (8-bit ~8.5 GB) | L4 |
| **F2** Gated DeltaNet hybrid (Qwen3-Next line) | 3 DeltaNet : 1 gated attention, QSA sparse, n-gram embedding | Qwen3.8-2.4T, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.8-27B | Qwen3.5-0.8B / 2B | L4 |
| **F3** Gated linear + DSA + mHC | — | GLM-5.3-Flash | none → truncated layers | L4 |
| **G** Mamba-2 hybrid (LatentMoE) | SSD state 128, chunked scan | Nemotron-3-Ultra-550B, Granite-H | Granite-4.0-H-1B | L4 |
| **H** Block-sparse MSA | block top-k + local window | MiniMax-M3 / M3.1 | none → truncated layers | L4 |
| **I** Short-conv hybrid | — | LFM3 | LFM3-1.7B | L4 |

## Verified against transformers (L1)

Real checkpoints, f32 against transformers 5.26 (f32, CPU, eager attention), every token row of
every layer at cosine ≥ 0.9999 and `max|a-b| / max|b_row|` ≤ 1e-3. Models and prompts are in
`tools/llm_models.toml`; the test is `crates/turbonnx-llm/tests/llm_models.rs`. Measured
2026-12-07; worst values over the model's prompts.

| Model | Family | Checked | Prompts | 1 − min cosine | max `norm_max_abs` | Status |
|---|---|---|---|---|---|---|
| Qwen/Qwen3-0.6B | A | whole model + 64 greedy tokens identical | en, ne, code | 2.4e-10 | 1.8e-5 | verified |
| ibm-granite/granite-4.2-3b | A | layers 0..4 | en, ne, code | 1.0e-11 | 8.4e-6 | verified |
| google/gemma-4-12B-it | B | layers 0..6 (5 sliding + the first full-attention layer) | en, ne, code, long (1,112 tokens > 1,024 window) | 7.8e-10 | 4.8e-5 | verified |
| ByteDance-Seed/Seed-OSS-36B-Instruct | A | layers 0..2; reference dumped with `--low-memory` (embeddings and head kept bf16, compute f32) | en, ne, code, seed_bos (led by `<seed:bos>`) | 5.1e-12 | 5.5e-6 | verified |

The Seed-OSS reference was first dumped in plain f32 (~10.7 GB in transformers); the Mac's
memory governor paused that run under swap pressure from other processes, so it is dumped with
`llm_oracle.py dump --low-memory`, whose activations equal the plain dump's bit for bit (checked
on tiny bf16 models in `tools/test_llm_oracle.py`).

Limits of this evidence:

- The real Gemma-4-12B-it slice was compared only on prompts without `<bos>` (its tokenizer
  adds none to a raw prompt), while its real chat input always starts with `<bos>`. A
  `<bos>`-led row is to be added at the next Gemma fetch; the tiny Gemma model covers the
  code path meanwhile.
- The 64-token greedy check covers Qwen3-0.6B and the tiny models of `tiny_parity` only; the
  sliced checkpoints are compared layer by layer, not by generated tokens.
- Tokenizers are compared with transformers on the five models above (2,400 samples each)
  through `tokenizer.json`. The `tiktoken.model` loader has unit tests only: no real
  checkpoint has been compared through it.

## Building blocks needed across all families

- **Attention:**
  - Types: MHA, GQA, MQA.
  - Head dims 64–512, varying per layer.
  - qk-norm, sigmoid gate, sinks, softcap, SWA.
  - MLA (with or without q-LoRA, with or without RoPE).
  - Sparse: DSA indexer, CSA/HCA, MSA/QSA.
- **Recurrent state:**
  - Gated DeltaNet and KDA: conv1d k=4, chunked prefill plus recurrent decode, fp32 state.
  - GLM gated linear attention.
  - Mamba-2 SSD.
  - Short conv.
- **MoE:**
  - Routing: softmax top-k, sigmoid + bias (noaux_tc, group-limited), sqrtsoftplus, hash routing.
  - 0–2 shared experts, up to 896 experts, top-22.
  - LatentMoE, multi-router.
  - Clamped SwiGLU (gpt-oss).
- **Residual and embeddings:** mHC (×4, Sinkhorn 20), per-layer embeddings, Engram / n-gram tables.
- **Positions:**
  - RoPE: full and partial (0.25 / 0.5).
  - Scaling: YaRN (×16 / 32 / 64 / 2048), Llama-3 scaling.
  - Interleaved MRoPE, θ per layer type, NoPE layers, V4 compress_theta.
  - 2D/3D RoPE in ViTs.
- **Weight formats:**
  - BF16.
  - FP8 e4m3 blocks of 128² and 32² with ue8m0 scales.
  - MXFP4, MXFP8, NVFP4.
  - INT4 g32 (compressed-tensors), GPTQ, AWQ.
  - GGUF (all ggml types).
  - FP8 KV cache.
- **Speculative decoding:** MTP (1–7 heads), DSpark, EAGLE-3, DFlash, ECHO, n-gram.
- **Tokenizers:**
  - HF `tokenizer.json` BPE.
  - tiktoken BPE (Kimi, gpt-oss).
  - SentencePiece (Gemma), Tekken (Mistral).
  - Jinja chat templates, plus Harmony (gpt-oss, Beam).
- **Encoders (L9):** MoonViT-V2, Qwen ViT, Gemma 4 vision + audio, Pixtral, C-RADIO, Meta PE, MiMo ViT + audio, MiniMax 3D-RoPE ViT.

## Licence flags (for serving commercially; turbonnx runs all of them)

- **No conditions:**
  - DeepSeek (MIT), MiMo (MIT), Ling (MIT), GLM-5.3-Flash (MIT), Phi (MIT).
  - Apache-2.0: Qwen 27B/35B lines, Gemma 4, gpt-oss, Inkling, Beam, K-EXAONE-2.0, ERNIE-5.5-Flash, Granite, Mistral Small 4, Seed-OSS.
  - Nemotron (OpenMDW).
- **Fine until a threshold:**
  - Kimi K2.6 / K3.1: attribution above 100M MAU or $20M monthly revenue; MaaS above $20M per 12 months.
  - Hy4: 100M MAU.
  - GLM-5.3: $10B.
  - Qwen3.8-2.4T: $50M.
  - Muse: $20M (gated download).
  - Ergo: $20M.
  - MiniMax: notice below $20M per year, authorisation above.
  - LFM: companies under $10M revenue only.
- **Agreement needed to serve as an API:** Mistral-Large-4, Qwen3.8-Flash-Next, Step-5 (terms unclear).
- **Non-commercial:** Command A (03-2025), Command A Reasoning, EXAONE 4.5.

`turbonnx info` will print the model's licence and the restriction known for it (milestone R).
