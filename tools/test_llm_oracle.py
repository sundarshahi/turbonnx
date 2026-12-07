"""Test for `tools/llm_oracle.py dump` on tiny randomly initialised models that transformers
builds into a scratch dir, one per L1 family (Qwen3, Granite, Seed-OSS, gpt-oss, Gemma 4
unified), each with a small word-level tokenizer. Never downloads.

Run: tools/.venv/bin/python -I tools/test_llm_oracle.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models, pre_tokenizers
import transformers
from transformers import AutoModelForCausalLM, GenerationConfig, PreTrainedTokenizerFast
from transformers.models.gemma4_unified import Gemma4UnifiedConfig, Gemma4UnifiedForConditionalGeneration
from transformers.models.gpt_oss import GptOssConfig, GptOssForCausalLM
from transformers.models.granite import GraniteConfig, GraniteForCausalLM
from transformers.models.qwen3 import Qwen3Config, Qwen3ForCausalLM
from transformers.models.seed_oss import SeedOssConfig, SeedOssForCausalLM

TOOLS = Path(__file__).resolve().parent
ORACLE = TOOLS / "llm_oracle.py"
sys.path.insert(0, str(TOOLS))
import llm_oracle  # noqa: E402

VOCAB, HIDDEN, EOS, GENERATE = 128, 64, 1, 64
# sqrt(48) is not exact in f32, so the embed check pins how Gemma's scale is rounded.
GEMMA_HIDDEN = 48
# Text-only vs full multimodal Gemma, both eager: the same ops on the same weights.
GEMMA_FULL_TOL = 0.0
GEMMA_FULL_DIFF = []
PROMPT = " ".join(f"w{i}" for i in range(1, 12))  # 11 tokens, longer than the sliding windows
SPECIAL = dict(vocab_size=VOCAB, pad_token_id=0, eos_token_id=EOS, bos_token_id=2)
DECODER = dict(hidden_size=HIDDEN, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
               num_key_value_heads=2, head_dim=16, **SPECIAL)


def tiny_gemma():
    """The google/gemma-4-12B-it text features at toy size: 5:1-style sliding/full layers,
    k = v on full layers with their own head dim and kv heads, proportional rope, softcapping."""
    cfg = Gemma4UnifiedConfig(
        text_config=dict(
            hidden_size=GEMMA_HIDDEN, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, global_head_dim=32, num_global_key_value_heads=1,
            attention_k_eq_v=True, vocab_size_per_layer_input=VOCAB, sliding_window=4,
            layer_types=["sliding_attention", "full_attention"], final_logit_softcapping=30.0,
            rope_parameters={
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1e6, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 1e4, "rope_type": "default"}},
            hidden_size_per_layer_input=0, num_kv_shared_layers=0, tie_word_embeddings=True, **SPECIAL),
        vision_config=dict(mm_embed_dim=GEMMA_HIDDEN, output_proj_dims=GEMMA_HIDDEN, mm_posemb_size=8, model_patch_size=8,
                           patch_size=4, pooling_kernel_size=2, num_soft_tokens=4),
        audio_config=dict(hidden_size=16, audio_embed_dim=16, output_proj_dims=16, audio_samples_per_token=16),
        tie_word_embeddings=True, eos_token_id=[EOS], image_token_id=120, audio_token_id=121, video_token_id=122,
        boi_token_id=123, eoi_token_id=124, boa_token_id=125, eoa_token_index=126)
    model = Gemma4UnifiedForConditionalGeneration(cfg)
    with torch.no_grad():  # not 1.0, so a layer_scalar that failed to load would show
        for i, layer in enumerate(model.model.language_model.layers):
            layer.layer_scalar.fill_(0.5 + 0.25 * i)
    return model


FAMILIES = {
    "qwen3": lambda: Qwen3ForCausalLM(Qwen3Config(**DECODER)),
    "granite": lambda: GraniteForCausalLM(GraniteConfig(
        **DECODER, embedding_multiplier=12.0, residual_multiplier=0.22, attention_multiplier=0.0625,
        logits_scaling=8.0)),
    "seed_oss": lambda: SeedOssForCausalLM(SeedOssConfig(**DECODER, attention_bias=True)),
    "gpt_oss": lambda: GptOssForCausalLM(GptOssConfig(
        **{**DECODER, "intermediate_size": 64}, num_local_experts=4, num_experts_per_tok=2, sliding_window=4,
        layer_types=["sliding_attention", "full_attention"])),
    "gemma4_unified": tiny_gemma,
}
TEXT_CLASS = {"qwen3": "Qwen3ForCausalLM", "granite": "GraniteForCausalLM", "seed_oss": "SeedOssForCausalLM",
              "gpt_oss": "GptOssForCausalLM", "gemma4_unified": "Gemma4UnifiedForCausalLM"}


def save_tokenizer(model_dir):
    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, **{f"w{i}": i + 4 for i in range(VOCAB - 4)}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>",
                            unk_token="<unk>").save_pretrained(model_dir)


def run_dump(model_dir, prompt, out, *extra, generate=GENERATE):
    return subprocess.run(
        [sys.executable, "-I", str(ORACLE), "dump", "--model", str(model_dir), "--prompt-file", str(prompt),
         "--out", str(out), "--generate", str(generate), *extra],
        capture_output=True, text=True)


def check_family(family, tmp, prompt):
    torch.manual_seed(7)
    model = FAMILIES[family]().eval()
    model_dir = tmp / family
    model.save_pretrained(model_dir)
    save_tokenizer(model_dir)
    if family == "qwen3":  # sampling and penalty settings that a plain greedy dump must ignore
        GenerationConfig(do_sample=True, temperature=0.6, top_k=20, repetition_penalty=5.0,
                         eos_token_id=EOS).save_pretrained(model_dir)

    out = tmp / f"{family}.safetensors"
    run = run_dump(model_dir, prompt, out)
    assert run.returncode == 0, (family, run.stderr)
    assert run.stderr == "", (family, run.stderr)
    t = load_file(out)
    with safe_open(out, "pt") as f:
        meta = json.loads(f.metadata()["oracle"])

    n_layers, hidden = 2, GEMMA_HIDDEN if family == "gemma4_unified" else HIDDEN
    ids = t["ids"]
    n = ids.shape[0]
    assert ids.dtype == torch.int64 and ids.tolist() == list(range(5, 16)), ids
    names = ["ids", "embed", "layer.0", "layer.1", "final_norm", "logits", "greedy_ids"]
    assert sorted(t) == sorted(names), (family, sorted(t))
    for name in ["embed", *(f"layer.{i}" for i in range(n_layers)), "final_norm"]:
        assert t[name].dtype == torch.float32 and t[name].shape == (n, hidden), (family, name, t[name].shape)
    assert t["logits"].dtype == torch.float32 and t["logits"].shape == (VOCAB,), (family, t["logits"].shape)

    greedy = t["greedy_ids"]
    assert greedy.dtype == torch.int64 and greedy[:n].tolist() == ids.tolist(), family
    generated = greedy.shape[0] - n
    assert generated == GENERATE or (0 < generated < GENERATE and greedy[-1] == EOS), (family, generated)
    assert greedy[n] == t["logits"].argmax(), family  # first generated token is the dumped logits' argmax

    assert meta["model_class"] == TEXT_CLASS[family], meta
    assert meta["prompt_tokens"] == n and meta["dtype"] == "float32" and meta["generated"] == generated, meta
    assert meta["transformers"] and meta["torch"] and meta["attn_implementation"] == "eager", meta
    assert "plain argmax" in meta["greedy"] and "not applied" in meta["greedy"], meta
    assert meta["prompt_file"] == prompt.name and meta["prompt_sha256"] == llm_oracle.sha256(prompt), meta

    # embed is the hidden state entering layer 0: the embedding rows times any scale.
    weights = load_file(model_dir / "model.safetensors")
    table = weights["model.language_model.embed_tokens.weight" if family == "gemma4_unified"
                    else "model.embed_tokens.weight"]
    scale = {"granite": 12.0, "gemma4_unified": torch.tensor(GEMMA_HIDDEN ** 0.5, dtype=torch.float32)}.get(family, 1.0)
    assert torch.equal(t["embed"], table[ids] * scale), family

    if family == "qwen3":  # untied head: logits are the last position's final_norm through lm_head
        assert torch.allclose(t["logits"], weights["lm_head.weight"] @ t["final_norm"][-1], atol=1e-6)
        assert greedy.tolist() == argmax_decode(model_dir, ids), "greedy_ids is not plain argmax"
        again = tmp / "qwen3-again.safetensors"
        assert run_dump(model_dir, prompt, again).returncode == 0
        assert out.read_bytes() == again.read_bytes(), "dump is not deterministic"
    if family == "gemma4_unified":
        # The text-only model matches the full multimodal model, both eager, layer by layer, so
        # every text weight (layer_scalar included) loaded under the remapped prefix.
        full = Gemma4UnifiedForConditionalGeneration.from_pretrained(
            model_dir, dtype=torch.float32, attn_implementation="eager").eval()
        assert full.config.get_text_config()._attn_implementation == "eager"
        ref = llm_oracle.capture(full, ids[None])
        assert sorted(ref) == sorted(k for k in t if k not in ("ids", "greedy_ids")), list(ref)
        diff = max((t[k] - v).abs().max().item() for k, v in ref.items())
        assert diff <= GEMMA_FULL_TOL, diff
        GEMMA_FULL_DIFF.append(diff)
        assert not any(k.startswith(("vision", "audio")) for k in t)
        again = tmp / "gemma-again.safetensors"
        assert run_dump(model_dir, prompt, again).returncode == 0
        assert out.read_bytes() == again.read_bytes(), "dump is not deterministic"
    return model_dir, {k: list(v.shape) for k, v in t.items()}


def argmax_decode(model_dir, ids):
    """Greedy by hand: a full forward per step, argmax of the last position, stop at EOS."""
    ref = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager").eval()
    seq = ids.tolist()
    with torch.no_grad():
        for _ in range(GENERATE):
            seq.append(int(ref(input_ids=torch.tensor([seq])).logits[0, -1].argmax()))
            if seq[-1] == EOS:
                break
    return seq


# More rows than llm_oracle.LM_HEAD_CHUNK, not a multiple of it, so lm_head runs in several
# chunks plus a short last one.
BIG_VOCAB = {**DECODER, "vocab_size": 2 * llm_oracle.LM_HEAD_CHUNK + 809}
LOW_MEMORY_FAMILIES = {
    "seed_oss_bf16": lambda: SeedOssForCausalLM(SeedOssConfig(**BIG_VOCAB, attention_bias=True)),
    "qwen3_tied_bf16": lambda: Qwen3ForCausalLM(Qwen3Config(**BIG_VOCAB, tie_word_embeddings=True)),
    "granite_bf16": lambda: GraniteForCausalLM(GraniteConfig(
        **BIG_VOCAB, embedding_multiplier=12.0, residual_multiplier=0.22, attention_multiplier=0.0625,
        logits_scaling=8.0)),
}
# lm_head through row chunks is a different f32 matmul from one Linear: allowed this far apart,
# relative to the largest logit.
LOW_MEMORY_LOGITS_TOL = 1e-6
LOW_MEMORY_DIFF = []


def check_low_memory(name, tmp, prompt):
    """--low-memory keeps embed_tokens and lm_head in bf16 and widens them per use; every other
    weight is f32, so the hidden states are bit-identical to the plain dump of the same bf16
    checkpoint and only the chunked lm_head matmul may differ in the last bits."""
    torch.manual_seed(11)
    model = LOW_MEMORY_FAMILIES[name]().eval().to(torch.bfloat16)
    model_dir = tmp / name
    model.save_pretrained(model_dir)
    save_tokenizer(model_dir)
    plain, low = tmp / f"{name}.plain.safetensors", tmp / f"{name}.low.safetensors"
    assert run_dump(model_dir, prompt, plain).returncode == 0
    run = run_dump(model_dir, prompt, low, "--low-memory")
    assert run.returncode == 0 and run.stderr == "", (name, run.stderr)
    a, b = load_file(plain), load_file(low)
    assert sorted(a) == sorted(b), (name, sorted(b))
    for k in a:
        if k != "logits":
            assert torch.equal(a[k], b[k]), (name, k, (a[k] - b[k]).abs().max())
    diff = ((a["logits"] - b["logits"]).abs().max() / a["logits"].abs().max()).item()
    assert diff <= LOW_MEMORY_LOGITS_TOL, (name, diff)
    LOW_MEMORY_DIFF.append(diff)
    with safe_open(plain, "pt") as f:
        assert json.loads(f.metadata()["oracle"])["low_memory"] is False
    with safe_open(low, "pt") as f:
        meta = json.loads(f.metadata()["oracle"])
    assert meta["low_memory"] is True and meta["dtype"] == "float32", meta
    return model_dir


def check_low_memory_refused(tmp, prompt):
    """A checkpoint stored in f32 would lose precision in a bf16 load, and Gemma's scaled
    embedding multiplies inside the embedding module: both are refused."""
    torch.manual_seed(11)
    f32_dir = tmp / "qwen3_f32_low"
    Qwen3ForCausalLM(Qwen3Config(**DECODER)).save_pretrained(f32_dir)
    save_tokenizer(f32_dir)
    run = run_dump(f32_dir, prompt, tmp / "f32_low.safetensors", "--low-memory")
    assert run.returncode != 0 and "--low-memory needs a checkpoint stored in bfloat16" in run.stderr, run.stderr
    gemma_dir = tmp / "gemma_bf16_low"
    tiny_gemma().to(torch.bfloat16).save_pretrained(gemma_dir)
    save_tokenizer(gemma_dir)
    run = run_dump(gemma_dir, prompt, tmp / "gemma_low.safetensors", "--low-memory")
    assert run.returncode != 0 and "--low-memory needs a plain nn.Embedding" in run.stderr, run.stderr


def check_f16_low_memory_refused(tmp, prompt):
    """f16 holds values bf16 cannot, so an f16 checkpoint is refused too."""
    torch.manual_seed(11)
    f16_dir = tmp / "qwen3_f16_low"
    Qwen3ForCausalLM(Qwen3Config(**DECODER)).to(torch.float16).save_pretrained(f16_dir)
    save_tokenizer(f16_dir)
    run = run_dump(f16_dir, prompt, tmp / "f16_low.safetensors", "--low-memory")
    assert run.returncode != 0 and "is F16" in run.stderr, run.stderr


class BiasedHead(torch.nn.Module):
    """A bf16 model whose lm_head has a bias, more rows than one chunk."""

    def __init__(self):
        super().__init__()
        rows = llm_oracle.LM_HEAD_CHUNK + 3
        self.embed = torch.nn.Embedding(rows, 8)
        self.mid = torch.nn.Linear(8, 8)
        self.head = torch.nn.Linear(8, rows, bias=True)

    def get_input_embeddings(self):
        return self.embed

    def get_output_embeddings(self):
        return self.head

    def forward(self, ids):
        return self.head(self.mid(self.embed(ids)))


def check_keep_embeddings_bf16():
    """embed_tokens and lm_head (its bias included) stay bf16 in memory, every other weight is
    widened to f32, and the chunked head matches one f32 Linear over the widened weights."""
    torch.manual_seed(5)
    model = BiasedHead().to(torch.bfloat16)
    ids = torch.tensor([0, 7, llm_oracle.LM_HEAD_CHUNK + 2])
    want = torch.nn.functional.linear(model.mid.float()(model.embed.weight[ids].float()),
                                      model.head.weight.float(), model.head.bias.float())
    llm_oracle.keep_embeddings_bf16(model)
    assert model.head.weight.dtype == torch.bfloat16 and model.head.bias.dtype == torch.bfloat16
    assert model.embed.weight.dtype == torch.bfloat16 and model.mid.weight.dtype == torch.float32
    got = model(ids)
    diff = ((got - want).abs().max() / want.abs().max()).item()
    assert got.dtype == torch.float32 and diff <= LOW_MEMORY_LOGITS_TOL, diff


def check_stop_ids(tmp):
    """Both oracle commands stop where HF's generate does: generation_config.json, then
    config.json or its text_config, then the tokenizer's eos_token."""
    from types import SimpleNamespace

    d, tok = tmp / "stop_ids", SimpleNamespace(eos_token_id=9)
    d.mkdir()
    assert llm_oracle.stop_ids(d, tok) == [9]
    (d / "config.json").write_text('{"text_config": {"eos_token_id": 4}}')
    assert llm_oracle.stop_ids(d, tok) == [4]
    (d / "config.json").write_text('{"eos_token_id": [3, 5], "text_config": {"eos_token_id": 4}}')
    assert llm_oracle.stop_ids(d, tok) == [3, 5]
    GenerationConfig(eos_token_id=6).save_pretrained(d)
    assert llm_oracle.stop_ids(d, tok) == [6]


def check_pickle_refused(tmp, model_dir, prompt):
    pickled = tmp / "qwen3-pickle"
    pickled.mkdir()
    for f in model_dir.iterdir():
        if f.name != "model.safetensors":
            (pickled / f.name).write_bytes(f.read_bytes())
    torch.save(load_file(model_dir / "model.safetensors"), pickled / "pytorch_model.bin")
    run = run_dump(pickled, prompt, tmp / "pickled.safetensors", generate=0)
    assert run.returncode != 0 and "pickle checkpoints are not supported" in run.stderr, run.stderr
    assert not (tmp / "pickled.safetensors").exists()


def check_missing_weight_refused(tmp, model_dir, prompt):
    broken = tmp / "qwen3-missing"
    broken.mkdir()
    for f in model_dir.iterdir():
        if f.name != "model.safetensors":
            (broken / f.name).write_bytes(f.read_bytes())
    weights = load_file(model_dir / "model.safetensors")
    del weights["model.layers.1.mlp.down_proj.weight"]
    save_file(weights, broken / "model.safetensors", metadata={"format": "pt"})
    run = run_dump(broken, prompt, tmp / "broken.safetensors", generate=0)
    assert run.returncode != 0 and "model.layers.1.mlp.down_proj.weight" in run.stderr, run.stderr
    assert not (tmp / "broken.safetensors").exists()


def main():
    transformers.utils.logging.disable_progress_bar()
    assert llm_oracle.first_hidden(torch.ones(2)).shape == (2,)
    assert llm_oracle.first_hidden((torch.ones(3), None)).shape == (3,)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        crlf = tmp / "crlf.txt"
        crlf.write_bytes(b"w1 w2\r\nw3\r")
        assert llm_oracle.read_prompt(crlf) == "w1 w2\r\nw3\r", repr(llm_oracle.read_prompt(crlf))
        prompt = tmp / "prompt.txt"
        prompt.write_text(PROMPT, encoding="utf-8")
        check_stop_ids(tmp)
        check_keep_embeddings_bf16()
        shapes = {}
        for family in FAMILIES:
            model_dir, shapes[family] = check_family(family, tmp, prompt)
            if family == "qwen3":
                check_missing_weight_refused(tmp, model_dir, prompt)
                check_pickle_refused(tmp, model_dir, prompt)
        for name in LOW_MEMORY_FAMILIES:
            check_low_memory(name, tmp, prompt)
        check_low_memory_refused(tmp, prompt)
        check_f16_low_memory_refused(tmp, prompt)
    for family, s in shapes.items():
        print(f"{family}: {s}")
    print("--low-memory vs plain dump, logits max |diff| / max |logit|: "
          + ", ".join(f"{n} {d:.3g}" for n, d in zip(LOW_MEMORY_FAMILIES, LOW_MEMORY_DIFF)))
    print(f"gemma4_unified text-only vs full model, both eager: max |diff| {GEMMA_FULL_DIFF[0]:.3g}")
    print("llm oracle dump test: ok")


if __name__ == "__main__":
    main()
