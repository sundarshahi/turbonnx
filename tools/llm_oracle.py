"""Hugging Face reference outputs for the turbonnx tokenizer, chat-template and kernel parity tests.

    tools/.venv/bin/python -I tools/llm_oracle.py tokenize [repo ...]
    tools/.venv/bin/python -I tools/llm_oracle.py template [repo ...]
    tools/.venv/bin/python -I tools/llm_oracle.py kernels

Reads tokenizer files from $TURBONNX_HOME/models/<repo> (fetch them with
`turbonnx fetch <repo> --no-weights`) and writes $TURBONNX_HOME/oracle/<repo>/tokens.json
or templates.json. `kernels` needs only gemma-4's config.json (no weights): it runs transformers' own
RoPE, norm, activation and eager-attention code on small seeded inputs and writes the committed fixture
crates/turbonnx-cpu/tests/fixtures/kernels.safetensors. Never contacts the hub.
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


def tokenize(repo):
    model_dir, tok = load(repo)
    eos = None
    if (model_dir / "generation_config.json").is_file():
        eos = GenerationConfig.from_pretrained(model_dir, local_files_only=True).eos_token_id
    if eos is None:
        eos = tok.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["tokenize", "template", "kernels"])
    parser.add_argument("repos", nargs="*", default=MODELS)
    args = parser.parse_args()
    if args.what == "kernels":
        kernels()
        return
    for repo in args.repos:
        (tokenize if args.what == "tokenize" else template)(repo)


if __name__ == "__main__":
    main()
