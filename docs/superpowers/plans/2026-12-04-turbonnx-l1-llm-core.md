# turbonnx L1 — LLM core + families A/B on CPU Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** turbonnx loads Hugging Face safetensors LLMs and tokenizes and chat-formats exactly like HF. It runs dense family A/B decoders on CPU, with per-layer outputs matching HF transformers, and `turbonnx fetch --layers` makes frontier-size models testable on a 16 GB Mac.

**Architecture:**
- Three new crates: `turbonnx-core` (dtypes, mmap tensors), `turbonnx-cpu` (v0 kernels) and `turbonnx-llm` (weights, fetch, tokenizer, chat template, config → per-layer spec, decoder, sampler).
- New subcommands in `turbonnx-cli`.
- Correctness comes from a Python oracle (transformers, fp32, CPU) that dumps per-layer hidden states. `turbonnx verify` compares against them.

**Tech Stack:**
- Rust 2024.
- Crates: `safetensors`, `memmap2`, `half`, `gemm`, `tokenizers` (`default-features = false`, `features = ["fancy-regex"]`, so no C oniguruma), `tiktoken-rs`, `minijinja` + `minijinja-contrib` (pycompat), `ureq` (rustls), `serde`/`serde_json`, `rand` + `rand_chacha`, `sha2`.
- Oracle: `tools/.venv` (Python 3.13) plus `torch` (CPU) and the latest `transformers`.

**Spec:** `docs/superpowers/specs/2026-12-04-turbonnx-design.md` · program plan L1 · `docs/llm-model-coverage.md`

## Global Constraints

- Every constraint from the M1 plan applies: location, licence, no C/C++, no panics, no AI attribution, no push.
- **Weights:** safetensors only. Refuse any `.bin`/`.pt`/`.pth` file with `TurbonnxError::Model("pickle checkpoints are not supported")`.
- **Model cache:** `$TURBONNX_HOME`, default `~/.turbonnx/home`. Never in the repo.
- **Disk:** only about 42 GB is free. Fetch only the test models listed in Task 8, and slices where the task says so.
- **L1 compute:** f32. bf16 and f16 weights are widened to f32 at load. Leave a `ponytail:` comment naming the ceiling: 4× memory; K1 adds bf16/quant kernels.
- **Correctness bars, fp32 against the fp32 reference:**
  - per layer: cosine ≥ `0.9999`, and `max_abs_diff / max_abs(reference) ≤ 1e-3`;
  - full model: 64-token greedy output identical.
- **Unknown pieces are refused, never approximated.** An unknown architecture, `layer_types` value, `rope_scaling` type, activation or norm gives `TurbonnxError::Unsupported` with the message `unsupported: <what> in layer <n>`, or `in config` when no layer applies.
- **Network:**
  - Only `huggingface.co` and its CDN redirects.
  - Send `HF_TOKEN` when it is set; never log it.
  - Send the User-Agent `turbonnx/<version>`.

## Review Focus

1. **A config with a field we don't model** (e.g. a new `rope_scaling.type`) must be refused, not silently ignored. Test: Task 7 `unknown_rope_scaling_is_refused`.
2. **Long prompts beyond the sliding window** (Gemma 4 window 1024). Masking must drop old keys only on SWA layers. Test: Task 8 slice parity uses a 1,100-token prompt for gemma-4-12B.
3. **Tied embeddings and HF multipliers.** These are tied `lm_head`, Granite's `embedding_multiplier`/`residual_multiplier`/`attention_multiplier`/`logits_scaling`, and Gemma's embedding scale √hidden. Missing any of them passes shape checks but gives wrong numbers. Test: Task 8 parity for Granite and Gemma.
4. **Special tokens and template edge cases:** BOS doubling, `add_generation_prompt`, tool messages, system-less conversations. Test: Task 4 template parity across 20 conversations per model.
5. **Interrupted or partial downloads, and HTTP servers that ignore Range.** A resumed fetch must yield byte-identical files. If a server answers a range request with 200, abort with `Err`; never write a wrong slice. Test: Task 3 local server tests.

---

## File structure

```
crates/turbonnx-core/src/{lib.rs,dtype.rs,tensor.rs}
crates/turbonnx-cpu/src/{lib.rs,matmul.rs,norm.rs,rope.rs,act.rs,attention.rs}
crates/turbonnx-llm/src/{lib.rs,error.rs,weights.rs,fetch.rs,tokenizer.rs,template.rs,config.rs,decoder.rs,cache.rs,sampler.rs,verify.rs}
crates/turbonnx-llm/tests/{weights.rs,fetch.rs,tokenizer.rs,template.rs,kernels.rs,config.rs,decoder.rs,llm_models.rs}
crates/turbonnx-cli/src/main.rs   (adds: fetch, verify, generate, chat)
tools/requirements-llm.txt  tools/llm_oracle.py  tools/llm_models.toml  tools/tokenizer_corpus.txt
```

### Task 1: `turbonnx-core` dtypes and mmap tensors

**Interfaces — Produces:**
- `pub enum DType { F32, F16, BF16, F64, I64, I32, I8, U8, Bool }` with `size_of()` and `from_safetensors(safetensors::Dtype) -> Result<DType>`.
- `pub struct Tensor { dtype: DType, shape: Vec<usize>, storage: Storage }`, where `enum Storage { Owned(Vec<u8>), Mapped { map: Arc<memmap2::Mmap>, start: usize, len: usize } }`.
- `impl Tensor`:
  - `shape(&self) -> &[usize]`, `dtype(&self) -> DType`, `bytes(&self) -> &[u8]`;
  - `to_f32_vec(&self) -> Result<Vec<f32>>` (widens F16/BF16 through `half`);
  - `from_f32(shape, Vec<f32>) -> Tensor`.

- [ ] **Step 1: Failing tests** in `crates/turbonnx-core` unit tests:
  - `bf16_widen_exact`: the bf16 bit patterns of [1.0, -2.5, 65504.0] widen to exactly those f32 values.
  - `mapped_tensor_reads_slice`: mmap a temp file and read the byte range 4..12 as two f32 values.
  - `shape_len_mismatch_is_error`: `Tensor::new(F32, [3], 8 bytes)` gives `Err`.
- [ ] **Step 2:** `cargo test -p turbonnx-core`. Expected: FAIL.
- [ ] **Step 3:** Implement per Interfaces.
- [ ] **Step 4:** `cargo test -p turbonnx-core`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(core): dtypes and mmap-backed tensors`.

### Task 2: safetensors weights (single + sharded), pickle refusal

**Interfaces:**
- Consumes: Task 1.
- Produces, in `turbonnx-llm`:
  - `pub struct Weights`, with `Weights::open(dir: &Path) -> Result<Weights>`. It reads `model.safetensors.index.json` when present, otherwise every `*.safetensors` file. Files are mmapped.
  - `Weights::get(&self, name: &str) -> Result<Tensor>`: a missing name gives `Err(Model("missing tensor <name>"))`.
  - `Weights::names(&self) -> Vec<&str>`.
  - `TurbonnxError` and `Result` in `turbonnx-llm/src/error.rs`, with the same variants as `turbonnx-onnx`.

- [ ] **Step 1: Failing tests** in `tests/weights.rs`. Build fixtures with `safetensors::serialize` into a temp dir.
  - `single_file_roundtrip`
  - `sharded_index_resolves_each_tensor`: two shards plus an index JSON.
  - `pickle_only_dir_is_refused`: a dir that has only `pytorch_model.bin` gives `Err` whose message contains `"pickle checkpoints are not supported"`.
  - `missing_tensor_error_names_it`
- [ ] **Step 2:** `cargo test -p turbonnx-llm --test weights`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `cargo test -p turbonnx-llm --test weights`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(llm): safetensors weights with sharded index and pickle refusal`.

### Task 3: `turbonnx fetch` (full and `--layers` slices) with range requests

**Interfaces — Produces:**
- `pub fn fetch(repo: &str, revision: &str, dest: &Path, layers: Option<Range<usize>>, client: &HubClient) -> Result<FetchSummary>`.
- `HubClient::new(base_url: &str)`. Tests pass a local server URL; the real default is `https://huggingface.co`.
- **Full fetch:**
  - Downloads every `*.safetensors`, the index, `config.json`, `generation_config.json`, `tokenizer.json`/`tokenizer.model`/`tiktoken.model`, `tokenizer_config.json`, `chat_template.jinja` and `special_tokens_map.json` (whichever exist).
  - Downloads resume through Range.
  - Every LFS file is checked against its sha256 (the `X-Linked-Etag` header or the API's `lfs.sha256`).
- **Slice fetch `layers = Some(0..N)`:**
  1. For each shard, fetch bytes `0..8` and then the header JSON through Range.
  2. Select the tensors whose name has no `.layers.<i>.` or `.h.<i>.` index, plus those with `i < N`.
  3. Fetch each selected byte range.
  4. Write one `model.safetensors` and a `config.json`. Set `num_hidden_layers = N` and truncate any per-layer list (`layer_types`, `sliding_window_pattern`-derived lists, `mlp_only_layers`, etc.) to N entries.
- CLI: `turbonnx fetch <repo> [--revision main] [--layers 0..N] [--out <dir>]`. The default out is `$TURBONNX_HOME/models/<repo>[-L<N>]`.

- [ ] **Step 1: Failing tests** in `tests/fetch.rs`. They use a std `TcpListener` test server serving fixture files and honouring `Range`. No new crates.
  - `slice_keeps_only_first_n_layers_and_globals`: a fixture with `model.layers.{0,1,2}.w` plus `model.embed_tokens.weight` and N = 2 gives exactly 3 tensors, byte-equal to the source.
  - `slice_rewrites_config_layers`: `num_hidden_layers` becomes 2, and `layer_types` is truncated to 2.
  - `server_ignoring_range_is_error`: the server answers 200 with the full body to a Range request, so fetch gives `Err`.
  - `resume_after_interrupt_is_byte_identical`: the server drops the connection halfway on the first try. The second fetch completes, and the sha256 matches.
  - `sha_mismatch_is_error`
  - `#[ignore]` `real_hub_slice_qwen3_0_6b`: a network test at N = 1.
- [ ] **Step 2:** `cargo test -p turbonnx-llm --test fetch`. Expected: FAIL.
- [ ] **Step 3:** Implement with `ureq` (rustls). Partial downloads write to `*.part` and are renamed only after the sha256 matches.
- [ ] **Step 4:** `cargo test -p turbonnx-llm --test fetch`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(llm): hub fetch with resumable downloads and layer slices`.

### Task 4: Tokenizer and chat template parity with HF

**Interfaces — Produces:**
- `pub struct Tokenizer`, with `Tokenizer::from_dir(dir) -> Result<Tokenizer>`. It prefers `tokenizer.json`; otherwise it uses `tiktoken.model` (base64 ranks) with the pre-tokenizer pattern and specials taken from `tokenizer_config.json`.
- `Tokenizer::encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>>`, `Tokenizer::decode(&self, ids: &[u32], skip_special: bool) -> Result<String>`, and the token id fields `bos_id`, `eos_ids: Vec<u32>`.
- `pub struct ChatTemplate`, with `ChatTemplate::from_dir(dir) -> Result<ChatTemplate>`. It uses `chat_template.jinja`, otherwise `tokenizer_config.json`'s `chat_template`.
- `ChatTemplate::render(&self, messages: &[Message], add_generation_prompt: bool, tools: Option<&serde_json::Value>) -> Result<String>`.
- The template environment has `raise_exception`, `strftime_now`, the `tojson` filter and minijinja-contrib pycompat.
- `tools/tokenizer_corpus.txt`: 2,000 lines covering Devanagari, CJK, emoji (ZWJ sequences), code, runs of whitespace, mixed scripts, and literal special-token strings.

- [ ] **Step 1: Failing tests** in `tests/tokenizer.rs` and `tests/template.rs`. Expected values come from `tools/llm_oracle.py tokenize|template`, which writes `$TURBONNX_HOME/oracle/<model>/{tokens.json,templates.json}`.
  - `encode_matches_hf` (`#[ignore]`, needs fixtures): for Qwen3-0.6B, gemma-4-12B-it, granite-4.2-3b, Seed-OSS-36B-Instruct and gpt-oss-20b (tokenizer files only), the ids equal HF's on every corpus line, both with and without specials.
  - `decode_roundtrips`: for the same models, `decode(encode(s)) == s` on every line, where HF agrees.
  - `template_matches_hf` (`#[ignore]`): 20 conversations (system/user/assistant/tool, with and without system, tool schemas) render to exactly HF `apply_chat_template(tokenize=False)`.
  - `tiktoken_loader_unit`: a tiny base64 rank file plus a pattern encodes `"ab ab"` to the expected ids. No network.
- [ ] **Step 2:** `cargo test -p turbonnx-llm --test tokenizer --test template -- --include-ignored`, after fetching the tokenizer files only. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** The same command. Expected: PASS.
- [ ] **Step 5:** Commit `feat(llm): tokenizers and chat templates matching HF`.

### Task 5: CPU kernels v0 (`turbonnx-cpu`)

**Interfaces — Produces:**
- `matmul_f32(a, b_t, m, k, n, out)`: weights are stored transposed as `[n, k]`, as in HF Linear.
- `rms_norm(x, w, eps, plus_one: bool, out)`.
- `layer_norm`.
- `rope_apply(q_or_k, positions, &RopeTable)`, where `RopeTable::new(kind: RopeKind, head_dim, rotary_dim, theta, max_pos)`. The variants are `RopeKind::{Default, Linear{f}, Llama3{..}, Yarn{..}, Partial}`, with rotate-half (NeoX) or interleaved layout.
- `silu`, `gelu_tanh`, `gelu_erf`.
- `attention(q, k_cache, v_cache, pos, &AttnOpts) -> out`, where `AttnOpts { n_heads, n_kv_heads, head_dim, scale, window: Option<usize>, softcap: Option<f32>, sinks: Option<&[f32]> }`. It is causal, and GQA repeats kv heads.
- Port the formulas from HF transformers' `modeling_rope_utils.py`. Read it from the installed venv; don't run it. Header comment: `// Formulas follow transformers modeling_rope_utils (Apache-2.0)`.

- [ ] **Step 1: Failing tests** in `tests/kernels.rs`. Expected values come from small numpy/torch computations in `tools/llm_oracle.py kernels`, saved as a safetensors fixture **committed in the repo**: it is tiny, under 200 KB, and its license is ours.
  - `rope_variants_match_transformers`: each RopeKind, for positions [0, 1, 2047, 8191].
  - `attention_gqa_window_softcap_match`
  - `rms_norm_plus_one_match`
  - `matmul_matches_naive`
- [ ] **Step 2:** `cargo test -p turbonnx-cpu`. Expected: FAIL.
- [ ] **Step 3:** Implement. Matmul uses the `gemm` crate.
- [ ] **Step 4:** `cargo test -p turbonnx-cpu`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(cpu): v0 kernels for norms, rope variants, activations, attention`.

### Task 6: LLM oracle + `turbonnx verify`

**Interfaces — Produces:**
- `tools/llm_oracle.py dump --model <dir> --prompt-file <txt> --out <file.safetensors> [--generate 64]`:
  - transformers, `torch_dtype=float32`, CPU, eager attention;
  - forward hooks save `ids`, `embed`, `layer.<i>` (decoder-layer outputs), `final_norm`, and `logits` for the last position;
  - with `--generate`, it also saves `greedy_ids` (`do_sample=False`).
- `turbonnx_llm::verify::compare(model: &Decoder, oracle: &Path) -> Result<VerifyReport>`, where `VerifyReport { layers: Vec<LayerDiff { name, cosine, max_abs, norm_max_abs }>, pass: bool }`.
- CLI: `turbonnx verify <model_dir> --oracle <file> [--json]`. It exits 1 when any layer misses the bar.

- [ ] **Step 1: Failing tests:**
  - `report_flags_bad_layer`: two synthetic tensors that differ by 1% in one layer give `pass == false`, naming that layer.
  - `identical_passes`
- [ ] **Step 2:** `cargo test -p turbonnx-llm verify`. Expected: FAIL.
- [ ] **Step 3:** Implement. `norm_max_abs = max|a-b| / max|b|`.
- [ ] **Step 4:** `cargo test -p turbonnx-llm verify`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(llm): oracle dump and per-layer verify`.

### Task 7: Config → per-layer spec; generic family A/B decoder; sampler; generate/chat

**Interfaces — Produces:**
- `pub struct LayerSpec { attn: AttnKind, window: Option<usize>, rope: RopeKind + theta, qk_norm: bool, kv_shared_with: Option<usize> }`, plus the model-level fields: `embed_scale`, Granite multipliers, `tie_word_embeddings`, `final_logit_softcap`, `norm kind`.
- `pub fn spec_from_config(config: &serde_json::Value) -> Result<ModelSpec>`. It dispatches on `architectures[0]`.
  - **L1 table:** `LlamaForCausalLM`, `MistralForCausalLM`, `Qwen3ForCausalLM`, `GraniteForCausalLM`, `SeedOssForCausalLM`, `Phi3ForCausalLM` (fused qkv / gate_up), and Gemma 4's text architecture.
  - Read the exact Gemma 4 name from `google/gemma-4-12B-it`'s config. Implement its SWA/global pattern, k=v sharing on global layers and per-type θ. Per-layer embeddings (E-models only) are out of L1 and must be refused if present.
- `pub struct Decoder`:
  - `Decoder::load(dir) -> Result<Decoder>` builds `Weights`, `ModelSpec`, `Tokenizer` and `ChatTemplate`.
  - `Decoder::forward(&self, ids: &[u32], cache: &mut KvCache, hooks: Option<&mut dyn FnMut(&str, &[f32])>) -> Result<Vec<f32>>`: logits for the last position. `hooks` lets verify capture layers.
- `pub struct KvCache`: contiguous per layer. SWA masking happens at attention time.
- `pub struct Sampler`: `Sampler::new(SamplerConfig { temperature, top_k, top_p, min_p, repetition_penalty, seed })`, `Sampler::sample(&mut self, logits: &[f32], history: &[u32]) -> u32`. Greedy when `temperature == 0`. The RNG is ChaCha8, seeded.
- CLI:
  - `turbonnx generate <dir> (--prompt <s> | --chat <s>) [--max-tokens 128] [--temperature 0] [--top-k] [--top-p] [--min-p] [--seed 0] [--json]`. It stops on any `eos_ids` token.
  - `turbonnx chat <dir>`: a REPL using the chat template.

- [ ] **Step 1: Failing tests** in `tests/config.rs` and `tests/decoder.rs`:
  - `unknown_architecture_is_refused`: `architectures: ["NovelForCausalLM"]` gives `Err(Unsupported)`, with a message containing `unsupported: architecture NovelForCausalLM in config`.
  - `unknown_layer_type_is_refused`: `layer_types: ["full_attention", "mystery"]` gives a message containing `unsupported: layer type mystery in layer 1`.
  - `unknown_rope_scaling_is_refused` (Review Focus 1).
  - `granite_multipliers_parsed`
  - `gemma_pattern_parsed`: the 12B config gives the expected window/global per layer.
  - `greedy_sampler_is_argmax`
  - `seeded_sampler_reproducible`: the same seed gives the same 100 samples.
  - `top_p_excludes_tail`
- [ ] **Step 2:** `cargo test -p turbonnx-llm --test config --test decoder`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** `cargo test -p turbonnx-llm --test config --test decoder`. Expected: PASS.
- [ ] **Step 5:** Commit `feat(llm): config-driven family A/B decoder, sampler, generate and chat`.

### Task 8: Real-model acceptance (parity + greedy)

**Files:** `tools/llm_models.toml`; `crates/turbonnx-llm/tests/llm_models.rs` (`#[ignore]`, needs `$TURBONNX_HOME`).

**Model set** (all Apache-2.0, ungated, checked 2026-12-04):

| name | repo | fetch | prompt | checks |
|---|---|---|---|---|
| qwen3-0.6b | Qwen/Qwen3-0.6B | full | 3 prompts (en, ne Devanagari, code) | per-layer parity + 64-token greedy identical |
| granite-4.2-3b | ibm-granite/granite-4.2-3b | `--layers 0..4` | 3 prompts | per-layer parity |
| gemma-4-12b | google/gemma-4-12B-it | `--layers 0..6` (includes the first global layer) | 3 prompts + one 1,100-token prompt (SWA) | per-layer parity |
| seed-oss-36b | ByteDance-Seed/Seed-OSS-36B-Instruct | `--layers 0..2` | 3 prompts | per-layer parity |

Total disk is about 12 GB. Check `df` before fetching. If less than 20 GB would remain free, stop and report BLOCKED.

- [ ] **Step 1:** Fetch the four models into `$TURBONNX_HOME/models/`. Run `tools/llm_oracle.py dump` for each, with `--generate 64` for qwen3 only.
- [ ] **Step 2: Failing test** `llm_models_match_hf`: for each row, `verify::compare` passes. For qwen3, the `generate --temperature 0 --max-tokens 64` ids equal `greedy_ids`. The test prints one line per model: `name layers min_cosine max_norm_abs`.
- [ ] **Step 3:** `cargo test --release -p turbonnx-llm --test llm_models -- --ignored --nocapture`. Fix every mismatch in its owning module. Add a unit test reproducing each mismatch to that module's test file. Never loosen a bar.
- [ ] **Step 4:** The same command. Expected: PASS for all four.
- [ ] **Step 5:**
  - README section "Running LLMs"; CHANGELOG `0.2.0`; `docs/bench/l1.md` (tok/s for qwen3-0.6b f32 on the M2 Pro: measurement only).
  - Add rows to `docs/llm-model-coverage.md`, marking these four as verified.
  - Commit `test(llm): HF parity on qwen3, granite, gemma 4 and seed-oss slices`.
