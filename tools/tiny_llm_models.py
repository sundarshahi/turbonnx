"""Tiny randomly initialised L1 decoders, one per family, with oracle dumps for `turbonnx verify`.

    tools/.venv/bin/python -I tools/tiny_llm_models.py <out_dir>

Writes <out_dir>/<family>/ (config, model.safetensors, a word-level tokenizer) and
<out_dir>/<family>.oracle.safetensors from `tools/llm_oracle.py dump --generate GENERATE` for
Llama, Mistral, Qwen3, Granite, Seed-OSS, Phi-3 and Gemma 4 unified, plus <out_dir>/prompt.txt.
Every family-specific branch is set away from its neutral value so a decoder that skips it
misses the per-row bar: multipliers != 1, softcap small enough to bend the logits, sliding windows
shorter than the prompt, random norm weights and biases, sharp attention. Never downloads.

Three variants take the paths every real checkpoint takes: `qwen3_bf16` (tied, no lm_head.weight
in the file) and `granite_bf16` (untied) are saved in bf16 with a vocabulary past two 4096-row
head chunks, and `gemma4_unified_12b_form` writes its config the way google/gemma-4-12B-it's is
written (global_head_dim and num_global_key_value_heads, no per_layer_config).
"""

import json
import subprocess
import sys
from pathlib import Path

import torch
import transformers
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast
from transformers.models.gemma4_unified import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration
from transformers.models.granite import GraniteConfig, GraniteForCausalLM
from transformers.models.llama import LlamaConfig, LlamaForCausalLM
from transformers.models.mistral import MistralConfig, MistralForCausalLM
from transformers.models.phi3 import Phi3Config, Phi3ForCausalLM
from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from transformers.models.seed_oss import SeedOssConfig, SeedOssForCausalLM

TOOLS = Path(__file__).resolve().parent
ORACLE = TOOLS / "llm_oracle.py"
VOCAB, HIDDEN, EOS, GENERATE = 128, 64, 1, 16
PROMPT = " ".join(f"w{i}" for i in range(1, 12))  # 11 tokens, longer than every sliding window
SPECIAL = dict(vocab_size=VOCAB, pad_token_id=0, eos_token_id=EOS, bos_token_id=2)
BIG_VOCAB = 9001  # two full 4096-row head chunks and a ragged third
DECODER = dict(hidden_size=HIDDEN, intermediate_size=96, num_hidden_layers=3, num_attention_heads=4,
               num_key_value_heads=2, head_dim=16, max_position_embeddings=512, **SPECIAL)


def gemma():
    """google/gemma-4-12B-it's text features at toy size: sliding and full layers with their own
    head dim and kv heads, k = v on full layers, proportional rope, layer_scalar, softcapping."""
    cfg = Gemma4UnifiedConfig(
        text_config=dict(
            hidden_size=48, intermediate_size=96, num_hidden_layers=4, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, global_head_dim=32, num_global_key_value_heads=1,
            attention_k_eq_v=True, vocab_size_per_layer_input=VOCAB, sliding_window=4,
            layer_types=["sliding_attention", "sliding_attention", "full_attention", "full_attention"],
            final_logit_softcapping=2.0, max_position_embeddings=512,
            rope_parameters={
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}},
            hidden_size_per_layer_input=0, num_kv_shared_layers=0, tie_word_embeddings=True, **SPECIAL),
        vision_config=dict(mm_embed_dim=48, output_proj_dims=48, mm_posemb_size=8, model_patch_size=8,
                           patch_size=4, pooling_kernel_size=2, num_soft_tokens=4),
        audio_config=dict(hidden_size=16, audio_embed_dim=16, output_proj_dims=16, audio_samples_per_token=16),
        tie_word_embeddings=True, eos_token_id=[EOS], image_token_id=120, audio_token_id=121, video_token_id=122,
        boi_token_id=123, eoi_token_id=124, boa_token_id=125, eoa_token_index=126)
    model = Gemma4UnifiedForConditionalGeneration(cfg)
    with torch.no_grad():
        for i, layer in enumerate(model.model.language_model.layers):
            layer.layer_scalar.fill_(0.5 + 0.25 * i)
    return model


FAMILIES = {
    "llama": lambda: LlamaForCausalLM(LlamaConfig(
        **DECODER, attention_bias=True, mlp_bias=True, rope_parameters={
            "rope_type": "llama3", "rope_theta": 500_000.0, "factor": 8.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0, "original_max_position_embeddings": 64})),
    "mistral": lambda: MistralForCausalLM(MistralConfig(
        **DECODER, sliding_window=5, rope_parameters={"rope_type": "linear", "rope_theta": 10_000.0, "factor": 2.0})),
    "qwen3": lambda: Qwen3ForCausalLM(Qwen3Config(**DECODER, tie_word_embeddings=True)),
    "granite": lambda: GraniteForCausalLM(GraniteConfig(
        **DECODER, embedding_multiplier=12.0, residual_multiplier=0.22, attention_multiplier=0.0625,
        logits_scaling=8.0)),
    "seed_oss": lambda: SeedOssForCausalLM(SeedOssConfig(
        **DECODER, attention_bias=True, rope_parameters={
            "rope_type": "yarn", "rope_theta": 10_000.0, "factor": 4.0, "original_max_position_embeddings": 128})),
    "phi3": lambda: Phi3ForCausalLM(Phi3Config(
        **{k: v for k, v in DECODER.items() if k != "head_dim"}, sliding_window=6,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.5})),
    "gemma4_unified": gemma,
    "qwen3_bf16": lambda: Qwen3ForCausalLM(Qwen3Config(
        **{**DECODER, "vocab_size": BIG_VOCAB}, tie_word_embeddings=True)),
    "granite_bf16": lambda: GraniteForCausalLM(GraniteConfig(
        **{**DECODER, "vocab_size": BIG_VOCAB}, embedding_multiplier=12.0, residual_multiplier=0.22,
        attention_multiplier=0.0625, logits_scaling=8.0)),
    "gemma4_unified_12b_form": gemma,
}
BF16 = {"qwen3_bf16", "granite_bf16"}


def gemma_12b_form(model_dir):
    """transformers saves Gemma 4's full-layer shapes as per_layer_config; the 12B checkpoint
    states them as global_head_dim and num_global_key_value_heads instead."""
    path = model_dir / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    text = config["text_config"]
    del text["per_layer_config"]
    text.update(global_head_dim=32, num_global_key_value_heads=1, attention_k_eq_v=True)
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")


def sharpen(model):
    """transformers initialises norm weights to 1, biases to 0 and projections small enough that
    attention is nearly uniform. Random norms and biases make a swapped norm, a dropped bias or a
    wrong norm formula show; 10x query/key projections make the score scale, rope and window
    matter."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.2 * torch.randn_like(p))
            elif name.endswith(".bias"):
                p.copy_(0.1 * torch.randn_like(p))
            elif name.endswith(("q_proj.weight", "k_proj.weight", "qkv_proj.weight")):
                p.mul_(10.0)


def save_tokenizer(model_dir, size):
    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, **{f"w{i}": i + 4 for i in range(size - 4)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>",
                            unk_token="<unk>").save_pretrained(model_dir)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    transformers.utils.logging.disable_progress_bar()
    prompt = out / "prompt.txt"
    prompt.write_text(PROMPT, encoding="utf-8")
    for family, build in FAMILIES.items():
        torch.manual_seed(7)
        model = build().eval()
        sharpen(model)
        model_dir = out / family
        if family in BF16:
            # Larger embeddings (and head) make every head chunk move the logits.
            with torch.no_grad():
                for table in {id(t): t for t in (model.get_input_embeddings().weight,
                                                 model.get_output_embeddings().weight)}.values():
                    table.mul_(20.0)
            model.to(torch.bfloat16)
        model.save_pretrained(model_dir)
        if family == "gemma4_unified_12b_form":
            gemma_12b_form(model_dir)
        save_tokenizer(model_dir, model.config.get_text_config().vocab_size)
        dump = out / f"{family}.oracle.safetensors"
        run = subprocess.run(
            [sys.executable, "-I", str(ORACLE), "dump", "--model", str(model_dir), "--prompt-file", str(prompt),
             "--out", str(dump), "--generate", str(GENERATE)],
            capture_output=True, text=True)
        if run.returncode != 0:
            sys.exit(f"{family}: dump failed\n{run.stderr}")
        print(f"{family}: {dump}")


if __name__ == "__main__":
    main()
