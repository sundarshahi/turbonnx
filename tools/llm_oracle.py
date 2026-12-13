"""Hugging Face reference outputs for the turbonnx tokenizer, chat-template and kernel parity tests.

    tools/.venv/bin/python -I tools/llm_oracle.py tokenize [repo ...]
    tools/.venv/bin/python -I tools/llm_oracle.py template [repo ...]
    tools/.venv/bin/python -I tools/llm_oracle.py template-args
    tools/.venv/bin/python -I tools/llm_oracle.py kernels
    tools/.venv/bin/python -I tools/llm_oracle.py dump --model <dir> --prompt-file <txt> --out <file> [--generate 64] [--low-memory]

`dump` runs one local model (Gemma 4 unified: its text decoder only) and writes per-layer
activations for `turbonnx verify`; see dump(). Reads tokenizer files from $TURBONNX_HOME/models/<repo> (fetch them with
`turbonnx fetch <repo> --no-weights`) and writes $TURBONNX_HOME/oracle/<repo>/tokens.json
or templates.json. `kernels` needs only gemma-4's config.json (no weights): it runs transformers' own
RoPE, norm, activation and eager-attention code on small seeded inputs and writes the committed fixture
crates/turbonnx-cpu/tests/fixtures/kernels.safetensors. `template-args` renders the cases in
tools/template_args_cases.json (a conversation plus extra template variables such as
`enable_thinking`) and writes the committed crates/turbonnx-llm/tests/data/template_args.json.
Never contacts the hub.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import argparse  # noqa: E402
import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import jinja2  # noqa: E402
import tokenizers  # noqa: E402
import transformers  # noqa: E402
import transformers.utils.chat_template_utils as chat_template_utils  # noqa: E402
from transformers import AutoTokenizer, GenerationConfig  # noqa: E402

MODELS = [
    "Qwen/Qwen3-0.6B",
    "google/gemma-4-12B-it",
    "ibm-granite/granite-4.2-3b",
    "ByteDance-Seed/Seed-OSS-36B-Instruct",
    "openai/gpt-oss-20b",
]
TOOLS = Path(__file__).resolve().parent
CORPUS = TOOLS / "tokenizer_corpus.txt"
CONVERSATIONS = TOOLS / "template_conversations.json"
# strftime_now() in templates sees this instant, so renders are reproducible.
FIXED_NOW = dt.datetime(2026, 3, 14, 9, 26, 53)
HOME = Path(os.environ.get("TURBONNX_HOME") or Path.home() / ".turbonnx/home")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def meta(source):
    return {
        "python": platform.python_version(),
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "jinja2": jinja2.__version__,
        "source": source.name,
        "source_sha256": sha256(source),
    }


def samples():
    """Every corpus line, then blocks of five lines joined by LF (every fourth block by CRLF)."""
    lines = CORPUS.read_text(encoding="utf-8").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    out = list(lines)
    for block, start in enumerate(range(0, len(lines), 5)):
        out.append(("\r\n" if block % 4 == 3 else "\n").join(lines[start : start + 5]))
    return out


def load(repo):
    model_dir = HOME / "models" / repo
    if not (model_dir / "tokenizer_config.json").is_file():
        sys.exit(f"missing {model_dir}; run: turbonnx fetch {repo} --no-weights")
    return model_dir, AutoTokenizer.from_pretrained(model_dir, local_files_only=True)


def write(repo, name, data):
    out = HOME / "oracle" / repo / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {out}")


def stop_ids(model_dir, tok):
    """The ids HF's generate stops on: generation_config.json's eos_token_id, else config.json's
    (or its text_config's), as GenerationConfig.from_model_config takes it, else the tokenizer's."""
    eos = None
    if (model_dir / "generation_config.json").is_file():
        eos = GenerationConfig.from_pretrained(model_dir, local_files_only=True).eos_token_id
    config_path = model_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    for found in (config.get("eos_token_id"), (config.get("text_config") or {}).get("eos_token_id"),
                  tok.eos_token_id):
        if eos is None:
            eos = found
    return eos if isinstance(eos, list) else [eos]


def tokenize(repo):
    model_dir, tok = load(repo)
    eos = stop_ids(model_dir, tok)
    rows = []
    for text in samples():
        ids = tok.encode(text, add_special_tokens=False)
        ids_special = tok.encode(text, add_special_tokens=True)
        decoded = tok.decode(ids, skip_special_tokens=False)
        rows.append({
            "text": text,
            "ids": ids,
            "ids_special": ids_special,
            "decoded": decoded,
            "decoded_skip_special": tok.decode(ids_special, skip_special_tokens=True),
            "roundtrip": decoded == text,
        })
    write(repo, "tokens.json", {
        "meta": meta(CORPUS),
        "bos_id": tok.bos_token_id,
        "eos_ids": eos,
        "samples": rows,
    })


class FixedDatetime(dt.datetime):
    @classmethod
    def now(cls, tz=None):
        return FIXED_NOW


def template(repo):
    _, tok = load(repo)
    chat_template_utils.datetime = FixedDatetime
    spec = json.loads(CONVERSATIONS.read_text(encoding="utf-8"))
    rows = []
    for conv in spec["conversations"]:
        row = {"name": conv["name"]}
        try:
            row["text"] = tok.apply_chat_template(
                conv["messages"],
                tools=spec["tools"] if conv.get("tools") else None,
                add_generation_prompt=conv["add_generation_prompt"],
                tokenize=False,
            )
        except jinja2.exceptions.TemplateError as e:
            row["error"] = str(e)
        rows.append(row)
    write(repo, "templates.json", {
        "meta": meta(CONVERSATIONS),
        "now": FIXED_NOW.isoformat(),
        "renders": rows,
    })


ARG_CASES = TOOLS / "template_args_cases.json"
ARG_RENDERS = TOOLS.parent / "crates/turbonnx-llm/tests/data/template_args.json"


def template_args():
    """apply_chat_template(..., **args) for each case: what ChatTemplate::render_with must match."""
    chat_template_utils.datetime = FixedDatetime
    spec = json.loads(CONVERSATIONS.read_text(encoding="utf-8"))
    conversations = {c["name"]: c for c in spec["conversations"]}
    tokenizers_by_repo = {}
    rows = []
    for case in json.loads(ARG_CASES.read_text(encoding="utf-8"))["cases"]:
        repo = case["repo"]
        if repo not in tokenizers_by_repo:
            tokenizers_by_repo[repo] = load(repo)[1]
        conv = conversations[case["conversation"]]
        text = tokenizers_by_repo[repo].apply_chat_template(
            conv["messages"],
            tools=spec["tools"] if conv.get("tools") else None,
            add_generation_prompt=conv["add_generation_prompt"],
            tokenize=False,
            **case["args"],
        )
        rows.append({**case, "text": text})
    ARG_RENDERS.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": meta(ARG_CASES), "conversations_sha256": sha256(CONVERSATIONS), "renders": rows}
    ARG_RENDERS.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {ARG_RENDERS}")


GEMMA = "google/gemma-4-12B-it"
KERNEL_FIXTURE = TOOLS.parent / "crates/turbonnx-cpu/tests/fixtures/kernels.safetensors"
ROPE_POSITIONS = [0, 1, 2047, 8191]


def kernels():
    """Every expected value comes from transformers' own code: ROPE_INIT_FUNCTIONS (or the model's
    compute_default_rope_parameters), the model's RotaryEmbedding.forward and apply_rotary_pos_emb,
    its RMSNorm module, ACT2FN, and the eager attention functions with masks from masking_utils."""
    from types import SimpleNamespace

    import safetensors.torch
    import torch
    from transformers.activations import ACT2FN
    from transformers.masking_utils import and_masks, causal_mask_function, sliding_window_overlay
    from transformers.models.gemma3 import modeling_gemma3 as gemma3
    from transformers import AutoConfig
    from transformers.models.gemma4 import modeling_gemma4 as gemma4
    from transformers.models.gemma4_unified import modeling_gemma4_unified as gemma4_unified
    from transformers.models.glm import modeling_glm as glm
    from transformers.models.glm.configuration_glm import GlmConfig
    from transformers.models.gpt_oss import modeling_gpt_oss as gpt_oss
    from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
    from transformers.models.llama import modeling_llama as llama
    from transformers.models.llama.configuration_llama import LlamaConfig
    from transformers.models.phi import modeling_phi as phi
    from transformers.models.phi.configuration_phi import PhiConfig
    from transformers.models.qwen3 import modeling_qwen3 as qwen3
    from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

    torch.manual_seed(20261207)
    out = {}
    positions = torch.tensor([ROPE_POSITIONS])
    out["rope.positions"] = positions[0].clone()

    def rope_case(name, rotary, apply, head_dim, heads, rotary_dim=None, **forward_kwargs):
        # x is [tokens, heads, head_dim]; the models rotate [batch, heads, tokens, head_dim].
        x = torch.randn(len(ROPE_POSITIONS), heads, head_dim)
        cos, sin = rotary(x, positions, **forward_kwargs)
        hf_x = x.transpose(0, 1)[None]
        if rotary_dim is None:
            y = apply(hf_x, cos, sin)
        else:  # phi slices the rotary part in its attention forward, then concatenates the rest back
            y = torch.cat((apply(hf_x[..., :rotary_dim], cos, sin), hf_x[..., rotary_dim:]), dim=-1)
        layer_type = forward_kwargs.get("layer_type")
        prefix = f"{layer_type}_" if layer_type else ""
        out[f"rope.{name}.x"] = x
        out[f"rope.{name}.out"] = y[0].transpose(0, 1).contiguous()
        out[f"rope.{name}.inv_freq"] = getattr(rotary, f"{prefix}inv_freq").clone()
        scaling = getattr(rotary, f"{prefix}attention_scaling")
        out[f"rope.{name}.attention_scaling"] = torch.tensor([scaling], dtype=torch.float64)

    def q_only(apply):
        return lambda x, cos, sin: apply(x, x, cos, sin)[0]

    qwen = Qwen3Config(head_dim=128, rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0})
    rope_case("default", qwen3.Qwen3RotaryEmbedding(qwen), q_only(qwen3.apply_rotary_pos_emb), 128, 2)

    # The target checkpoint's own config and classes (gemma4_unified), not gemma4 defaults.
    gemma_dir = HOME / "models" / GEMMA
    if not (gemma_dir / "config.json").is_file():
        sys.exit(f"missing {gemma_dir}/config.json; run: turbonnx fetch {GEMMA} --no-weights")
    gemma = AutoConfig.from_pretrained(gemma_dir, local_files_only=True).get_text_config()
    gemma_rotary = gemma4_unified.Gemma4UnifiedTextRotaryEmbedding(gemma)
    rope_case("default_gemma_sliding", gemma_rotary, gemma4_unified.apply_rotary_pos_emb, 256, 1,
              layer_type="sliding_attention")
    rope_case("proportional_gemma_full", gemma_rotary, gemma4_unified.apply_rotary_pos_emb, 512, 1,
              layer_type="full_attention")

    linear = Qwen3Config(head_dim=64, rope_parameters={"rope_type": "linear", "rope_theta": 10_000.0, "factor": 4.0})
    rope_case("linear", qwen3.Qwen3RotaryEmbedding(linear), q_only(qwen3.apply_rotary_pos_emb), 64, 2)

    llama3 = LlamaConfig(head_dim=128, max_position_embeddings=131_072, rope_parameters={
        "rope_type": "llama3", "rope_theta": 500_000.0, "factor": 8.0, "low_freq_factor": 1.0,
        "high_freq_factor": 4.0, "original_max_position_embeddings": 8192})
    rope_case("llama3", llama.LlamaRotaryEmbedding(llama3), q_only(llama.apply_rotary_pos_emb), 128, 2)

    gpt_oss_yarn = {"rope_type": "yarn", "rope_theta": 150_000.0, "factor": 32.0, "beta_fast": 32.0,
                    "beta_slow": 1.0, "original_max_position_embeddings": 4096}
    for name, extra in [("yarn_gpt_oss", {"truncate": False}), ("yarn_truncate", {})]:
        cfg = GptOssConfig(head_dim=64, max_position_embeddings=131_072,
                           rope_parameters={**gpt_oss_yarn, **extra})
        rope_case(name, gpt_oss.GptOssRotaryEmbedding(cfg), q_only(gpt_oss.apply_rotary_pos_emb), 64, 2)

    mscale = Qwen3Config(head_dim=64, max_position_embeddings=8192, rope_parameters={
        "rope_type": "yarn", "rope_theta": 10_000.0, "factor": 4.0, "original_max_position_embeddings": 2048,
        "mscale": 1.0, "mscale_all_dim": 0.707})
    rope_case("yarn_mscale", qwen3.Qwen3RotaryEmbedding(mscale), q_only(qwen3.apply_rotary_pos_emb), 64, 2)

    # factor from max_position_embeddings / original, an explicit attention_factor, and betas that
    # push the correction range past both clamps (low below 0, high above dim - 1). Config
    # validation warns about `factor: None` on purpose here; silence it for this one config.
    verbosity = transformers.logging.get_verbosity()
    transformers.logging.set_verbosity_error()
    try:
        explicit = Qwen3Config(head_dim=64, max_position_embeddings=16384, rope_parameters={
            "rope_type": "yarn", "rope_theta": 10_000.0, "factor": None, "original_max_position_embeddings": 4096,
            "attention_factor": 1.25, "beta_fast": 1000.0, "beta_slow": 1e-6, "truncate": False})
        explicit_rotary = qwen3.Qwen3RotaryEmbedding(explicit)
    finally:
        transformers.logging.set_verbosity(verbosity)
    rope_case("yarn_explicit", explicit_rotary, q_only(qwen3.apply_rotary_pos_emb), 64, 2)

    partial = PhiConfig(hidden_size=128, num_attention_heads=2, rope_parameters={
        "rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.5})
    rope_case("partial", phi.PhiRotaryEmbedding(partial), q_only(phi.apply_rotary_pos_emb), 64, 2, rotary_dim=32)

    for name, factor in [("interleaved", 1.0), ("interleaved_partial", 0.5)]:
        cfg = GlmConfig(head_dim=64, rope_parameters={
            "rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": factor})
        rope_case(name, glm.GlmRotaryEmbedding(cfg), q_only(glm.apply_rotary_pos_emb), 64, 2)

    # Rows of ordinary size, one where mean(x^2) is near eps (so eps shows), and one of zeros.
    rms_x = torch.cat((torch.randn(3, 64) * 3.0, torch.randn(1, 64) * 1e-3, torch.zeros(1, 64)))
    out["norm.x"] = rms_x
    for name, norm, weight in [
        ("rms_norm", qwen3.Qwen3RMSNorm(64, eps=1e-6), 1.0 + 0.1 * torch.randn(64)),
        ("rms_norm_plus_one", gemma3.Gemma3RMSNorm(64, eps=1e-6), 0.1 * torch.randn(64)),
    ]:
        with torch.no_grad():
            norm.weight.copy_(weight)
            out[f"{name}.w"] = weight
            out[f"{name}.out"] = norm(rms_x)

    ln_w, ln_b = 1.0 + 0.1 * torch.randn(64), 0.1 * torch.randn(64)
    out["layer_norm.w"] = ln_w
    out["layer_norm.b"] = ln_b
    out["layer_norm.out"] = torch.nn.functional.layer_norm(rms_x, (64,), ln_w, ln_b, eps=1e-5)

    act_x = torch.cat((torch.linspace(-12.0, 12.0, 241), 4.0 * torch.randn(64)))
    out["act.x"] = act_x
    for name, hf in [("silu", "silu"), ("gelu_tanh", "gelu_pytorch_tanh"), ("gelu_erf", "gelu")]:
        out[f"act.{name}"] = ACT2FN[hf](act_x)

    def attention_case(name, eager, n_q, n_heads, n_kv_heads, kv_len, pos, window=None, softcap=None,
                       sinks=False, scale=0.25, head_dim=16, q_gain=1.0):
        q = torch.randn(n_q, n_heads, head_dim) * q_gain
        k = torch.randn(kv_len, n_kv_heads, head_dim)
        v = torch.randn(kv_len, n_kv_heads, head_dim)
        module = SimpleNamespace(num_key_value_groups=n_heads // n_kv_heads, training=False, head_dim=head_dim)
        mask_fn = causal_mask_function if window is None else and_masks(
            causal_mask_function, sliding_window_overlay(window))
        q_idx = torch.arange(pos, pos + n_q)[:, None]
        kv_idx = torch.arange(kv_len)[None, :]
        allowed = mask_fn(0, 0, q_idx, kv_idx)
        mask = torch.zeros(n_q, kv_len).masked_fill(~allowed, torch.finfo(torch.float32).min)[None, None]
        kwargs = {"scaling": scale}
        if softcap is not None:
            kwargs["softcap"] = softcap
        if sinks:
            module.sinks = torch.randn(n_heads)
            out[f"attn.{name}.sinks"] = module.sinks
        y, _ = eager(module, q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                     mask, **kwargs)
        out[f"attn.{name}.q"] = q
        out[f"attn.{name}.k"] = k
        out[f"attn.{name}.v"] = v
        out[f"attn.{name}.out"] = y[0].contiguous()

    attention_case("gqa_prefill", qwen3.eager_attention_forward, 6, 4, 2, 6, 0)
    attention_case("window_offset", qwen3.eager_attention_forward, 4, 4, 2, 12, 6, window=3)
    attention_case("softcap_window", gemma4.eager_attention_forward, 5, 2, 1, 5, 0, window=2, softcap=5.0,
                   scale=0.25, q_gain=4.0)
    attention_case("sinks_window", gpt_oss.eager_attention_forward, 4, 4, 2, 12, 8, window=4, sinks=True)
    attention_case("sinks_full", gpt_oss.eager_attention_forward, 3, 4, 1, 3, 0, sinks=True)
    attention_case("decode_one", qwen3.eager_attention_forward, 1, 8, 2, 9, 8, head_dim=32, scale=32 ** -0.5)

    tensors = {k: v.contiguous() for k, v in out.items()}
    KERNEL_FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    # One metadata key: safetensors writes a multi-key map in hash order, so the bytes would vary.
    provenance = (f"tools/llm_oracle.py kernels; python {platform.python_version()}; "
                  f"torch {torch.__version__}; transformers {transformers.__version__}")
    safetensors.torch.save_file(tensors, KERNEL_FIXTURE, metadata={"generator": provenance})
    print(f"wrote {KERNEL_FIXTURE} ({KERNEL_FIXTURE.stat().st_size} bytes)")


# Gemma 4 unified checkpoints keep the text decoder under model.language_model.* beside these
# multimodal globals, which the text-only model does not use.
MULTIMODAL_PREFIXES = ("model.vision_embedder.", "model.embed_vision.", "model.embed_audio.")
DUMP_SEED = 0
GREEDY = ("plain argmax of the last position, stopping at EOS; generation_config extras "
          "(suppress_tokens, begin_suppress_tokens, bad_words_ids, repetition_penalty, "
          "no_repeat_ngram_size, min_new_tokens, sampling) are not applied")


def first_hidden(output):
    """Decoder layers return the hidden state, or a tuple led by it."""
    return output[0] if isinstance(output, tuple) else output


def read_prompt(path):
    """The prompt file's exact text: decoded bytes, no newline translation, so CRLF survives."""
    try:
        return Path(path).read_bytes().decode("utf-8")
    except UnicodeDecodeError as e:
        sys.exit(f"{path}: prompt is not UTF-8: {e}")


def require_safetensors(model_dir):
    suffixes = {f.suffix for f in Path(model_dir).iterdir()}
    if ".safetensors" in suffixes:
        return
    if suffixes & {".bin", ".pt", ".pth"}:
        sys.exit(f"{model_dir}: pickle checkpoints are not supported")
    sys.exit(f"{model_dir}: no safetensors weights")


def capture(model, ids):
    """One forward pass over ids [1, T]: embed (the hidden state entering layer 0), layer.<i>,
    final_norm (each [T, H]) and the last position's logits [V]."""
    import torch

    decoder = model.get_decoder()
    layers, norm = getattr(decoder, "layers", None), getattr(decoder, "norm", None)
    if layers is None or norm is None:
        sys.exit(f"{type(decoder).__name__} has no .layers or .norm to hook")
    captured = {}

    def keep(name, hidden):
        if name in captured:
            sys.exit(f"{name} ran twice in one forward pass")
        captured[name] = hidden[0].detach().clone()

    hooks = [layers[0].register_forward_pre_hook(
        lambda m, args, kwargs: keep("embed", args[0] if args else kwargs["hidden_states"]), with_kwargs=True)]
    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(lambda m, a, o, i=i: keep(f"layer.{i}", first_hidden(o))))
    hooks.append(norm.register_forward_hook(lambda m, a, o: keep("final_norm", first_hidden(o))))
    try:
        with torch.no_grad():
            logits = model(input_ids=ids, use_cache=False).logits[0, -1]
    finally:
        for hook in hooks:
            hook.remove()
    want = ["embed", *(f"layer.{i}" for i in range(len(layers))), "final_norm"]
    if list(captured) != want:
        sys.exit(f"hooks captured {list(captured)}, expected {want}")
    return {**captured, "logits": logits.clone()}


LM_HEAD_CHUNK = 4096


def require_bf16_checkpoint(model_dir):
    """A bf16 load is exact only for weights stored as bf16."""
    from safetensors import safe_open

    for path in sorted(Path(model_dir).glob("*.safetensors")):
        with safe_open(path, "pt") as f:
            for name in f.keys():
                dtype = f.get_slice(name).get_dtype()
                if dtype in ("F16", "F32", "F64"):
                    sys.exit(f"--low-memory needs a checkpoint stored in bfloat16: {name} in {path.name} is {dtype}")


def keep_embeddings_bf16(model):
    """Turns a model loaded in bf16 into the f32 model except for embed_tokens and lm_head, which
    stay bf16 in memory: the embedding gather is widened to f32 (exact), and lm_head is an f32
    matmul over widened row chunks. Every other weight is widened to f32 (exact for a bf16
    checkpoint), so all compute stays f32."""
    import torch

    embed, head = model.get_input_embeddings(), model.get_output_embeddings()
    if type(embed) is not torch.nn.Embedding:
        sys.exit(f"--low-memory needs a plain nn.Embedding, not {type(embed).__name__}")
    if type(head) is not torch.nn.Linear:
        sys.exit(f"--low-memory needs a plain nn.Linear lm_head, not {type(head).__name__}")
    keep = {id(p) for p in (*embed.parameters(), *head.parameters())}
    with torch.no_grad():
        for module in model.modules():
            for name, p in module.named_parameters(recurse=False):
                if id(p) not in keep:
                    p.data = p.data.float()
            for name, b in module.named_buffers(recurse=False):
                # A float buffer built in bf16 at init would need recomputing, not widening.
                if b.is_floating_point() and b.dtype != torch.float32:
                    sys.exit(f"--low-memory: buffer {name} of {type(module).__name__} is {b.dtype}")
    embed.register_forward_hook(lambda module, args, output: output.float())

    def head_forward(hidden):
        rows = head.weight.shape[0]
        out = hidden.new_empty((*hidden.shape[:-1], rows))
        for start in range(0, rows, LM_HEAD_CHUNK):
            w = head.weight[start:start + LM_HEAD_CHUNK].float()
            b = None if head.bias is None else head.bias[start:start + LM_HEAD_CHUNK].float()
            out[..., start:start + w.shape[0]] = torch.nn.functional.linear(hidden, w, b)
        return out

    head.forward = head_forward


def dump(model_dir, prompt_file, out, generate, low_memory=False):
    """Per-layer reference activations for one prompt: f32, CPU, eager attention.

    Tensors (batch dimension dropped): ids [T] int64; embed [T, H], the hidden state entering
    layer 0, so it includes any embedding scale (Gemma's sqrt(hidden_size), Granite's
    embedding_multiplier); layer.<i> [T, H], decoder layer i's output; final_norm [T, H];
    logits [V] for the last position, after any final softcapping or logits scaling; and with
    --generate N, greedy_ids [T + n], the prompt plus n <= N plain argmax tokens (stops at EOS).

    low_memory (bf16 checkpoints only): embed_tokens and lm_head stay bf16 in memory and are
    widened per use (see keep_embeddings_bf16). That saves about 30% for Seed-OSS's 2-layer slice,
    up to half when embeddings and head dominate; activations are bit-identical, logits within
    ~1e-6 relative.
    """
    import safetensors.torch
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(DUMP_SEED)
    torch.use_deterministic_algorithms(True)
    require_safetensors(model_dir)
    if low_memory:
        require_bf16_checkpoint(model_dir)
    config = AutoConfig.from_pretrained(model_dir, local_files_only=True)
    extra = {}
    if config.model_type == "gemma4_unified":
        config = config.get_text_config()
        extra["key_mapping"] = {r"^model\.language_model\.": "model."}
    verbosity = transformers.logging.get_verbosity()
    transformers.logging.set_verbosity_error()  # the load report; checked below instead
    transformers.utils.logging.disable_progress_bar()
    try:
        model, info = AutoModelForCausalLM.from_pretrained(
            model_dir, config=config, dtype=torch.bfloat16 if low_memory else torch.float32,
            attn_implementation="eager",
            local_files_only=True, use_safetensors=True, output_loading_info=True, **extra)
    finally:
        transformers.logging.set_verbosity(verbosity)
        transformers.utils.logging.enable_progress_bar()
    # A missing weight would be randomly initialised and give a plausible but wrong reference.
    unexpected = sorted(k for k in info["unexpected_keys"] if not ("key_mapping" in extra
                                                                    and k.startswith(MULTIMODAL_PREFIXES)))
    problems = {"missing": sorted(info["missing_keys"]), "unexpected": unexpected,
                "mismatched": sorted(map(str, info["mismatched_keys"])), "errors": info["error_msgs"]}
    if any(problems.values()):
        sys.exit(f"{model_dir}: weights do not match {type(model).__name__}: {problems}")
    if low_memory:
        keep_embeddings_bf16(model)
    model.eval()

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    ids = tok(read_prompt(prompt_file), return_tensors="pt").input_ids
    if ids.shape[1] == 0:
        sys.exit(f"{prompt_file}: prompt has no tokens")

    tensors = {"ids": ids[0].clone(), **capture(model, ids)}
    gen = model.generation_config
    eos = stop_ids(Path(model_dir), tok)
    meta = {
        "tool": "tools/llm_oracle.py dump",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "model_class": type(model).__name__,
        "model_type": model.config.model_type,
        "config_sha256": sha256(Path(model_dir) / "config.json"),
        "dtype": "float32",
        "low_memory": low_memory,
        "attn_implementation": "eager",
        "embed": "hidden state entering layer 0, after any embedding scale",
        "add_special_tokens": True,
        "prompt_file": Path(prompt_file).name,
        "prompt_sha256": sha256(Path(prompt_file)),
        "prompt_tokens": ids.shape[1],
        "seed": DUMP_SEED,
        "greedy": GREEDY,
    }
    if generate:
        # Replaces the checkpoint's generation_config, whose settings generate() would otherwise
        # merge in. Greedy is plain argmax stopping at EOS: none of the checkpoint's
        # generation_config extras (suppress_tokens, begin_suppress_tokens, bad_words_ids,
        # repetition_penalty, no_repeat_ngram_size, min_new_tokens, sampling) are applied.
        pad = gen.pad_token_id if gen.pad_token_id is not None else eos[0]
        model.generation_config = GenerationConfig(
            do_sample=False, num_beams=1, max_new_tokens=generate, eos_token_id=eos, pad_token_id=pad)
        with torch.no_grad():
            greedy = model.generate(ids, attention_mask=torch.ones_like(ids))[0]
        tensors["greedy_ids"] = greedy.clone()
        meta.update(generate=generate, generated=greedy.shape[0] - ids.shape[1], eos_token_id=eos)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tensors = {k: v.contiguous() for k, v in tensors.items()}
    # One metadata key: safetensors writes a multi-key map in hash order, so the bytes would vary.
    safetensors.torch.save_file(tensors, out, metadata={"oracle": json.dumps(meta, sort_keys=True)})
    print(f"wrote {out} ({len(tensors)} tensors, {ids.shape[1]} prompt tokens)")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["tokenize", "template", "template-args", "kernels", "dump"])
    parser.add_argument("repos", nargs="*", default=MODELS)
    parser.add_argument("--model", help="dump: model directory (config, safetensors, tokenizer)")
    parser.add_argument("--prompt-file", help="dump: UTF-8 prompt text, encoded as is")
    parser.add_argument("--out", help="dump: output .safetensors file")
    parser.add_argument("--generate", type=int, default=0, metavar="N", help="dump: also save N greedy tokens")
    parser.add_argument("--low-memory", action="store_true",
                        help="dump: keep embed_tokens and lm_head bf16 in memory (bf16 checkpoints only)")
    args = parser.parse_args()
    if args.what == "dump":
        if not (args.model and args.prompt_file and args.out) or args.repos != MODELS or args.generate < 0:
            parser.error("dump takes --model, --prompt-file, --out and an optional --generate N >= 0")
        dump(args.model, args.prompt_file, args.out, args.generate, args.low_memory)
        return
    if args.what == "kernels":
        kernels()
        return
    if args.what == "template-args":
        template_args()
        return
    for repo in args.repos:
        (tokenize if args.what == "tokenize" else template)(repo)


if __name__ == "__main__":
    main()
