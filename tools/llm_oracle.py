"""Hugging Face reference outputs for the turbonnx tokenizer and chat-template parity tests.

    tools/.venv/bin/python -I tools/llm_oracle.py tokenize [repo ...]
    tools/.venv/bin/python -I tools/llm_oracle.py template [repo ...]

Reads tokenizer files from $TURBONNX_HOME/models/<repo> (fetch them with
`turbonnx fetch <repo> --no-weights`) and writes $TURBONNX_HOME/oracle/<repo>/tokens.json
or templates.json. Never contacts the hub.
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


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("what", choices=["tokenize", "template"])
    parser.add_argument("repos", nargs="*", default=MODELS)
    args = parser.parse_args()
    for repo in args.repos:
        (tokenize if args.what == "tokenize" else template)(repo)


if __name__ == "__main__":
    main()
