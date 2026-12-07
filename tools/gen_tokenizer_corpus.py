"""Writes tools/tokenizer_corpus.txt: 2,000 deterministic lines for tokenizer parity tests.

Run: tools/.venv/bin/python -I tools/gen_tokenizer_corpus.py
Every word list below is written for this file. Lines never contain "\n"; the parity
tests split the file on "\n" only, so other separators (CR excluded) stay inside a line.
"""

import random
from pathlib import Path

LINES = 2000
OUT = Path(__file__).resolve().parent / "tokenizer_corpus.txt"

ENGLISH = (
    "the quick river carries seven paper boats past a sleepy mill while lanterns "
    "flicker over wet cobbles and a baker counts warm loaves for the morning market "
    "engineers measure latency budgets before shipping a tokenizer that never drops bytes "
    "gardens need patience compost and a stubborn sense of humour about slugs "
    "Monday Tuesday Wednesday Thursday Friday Saturday Sunday January February March"
).split()

DEVANAGARI = (
    "नमस्ते धन्यवाद पानी घर किताब विद्यालय बिहान साँझ हिमाल नदी बजार चिया "
    "काठमाडौं पोखरा मौसम राम्रो छ हुनुहुन्छ भाषा सिक्नु कम्प्युटर संख्या "
    "हम आप पुस्तक पढ़ना लिखना दोस्त परिवार खुशी त्योहार ज्ञान विज्ञान क्षमा "
    "०१२३४५६७८९ श्री ॐ ऋषि ज्ञ त्र द्ध ह्र"
).split()

CJK = (
    "你好 世界 学习 电脑 今天 天气 很好 我们 一起 去 图书馆 读书 春夏秋冬 "
    "東京 大阪 ありがとう こんにちは カタカナ ひらがな 漢字 日本語 寿司 桜 "
    "안녕하세요 감사합니다 서울 한국어 사랑 바다 하늘 "
    "，。！？「」『』（）：；、 ０１２３ ＡＢＣ"
).split()

EMOJI = [
    "😀", "🙂", "🚀", "🔥", "✨", "❤️", "👍🏽", "👋🏿", "🤖", "🧪",
    "👨‍👩‍👧‍👦", "👩‍💻", "🧑🏽‍🚀", "🏳️‍🌈", "👁️‍🗨️",
    "🧔‍♂️", "👩🏻‍🤝‍👨🏾", "🐻‍❄️", "❤️‍🔥", "🫱🏼‍🫲🏿",
    "🇳🇵", "🇯🇵", "🇺🇳", "1️⃣", "#️⃣", "©️", "☕", "🏔️", "🌏", "🎉",
]

CODE = [
    "def add(a, b):    return a + b  # sum",
    "fn main() { let v: Vec<u32> = (0..10).map(|x| x * 2).collect(); }",
    "const greet = (name) => `Hello, ${name}!`;",
    '{"id": 42, "tags": ["a", "b"], "ok": true, "ratio": 0.75, "none": null}',
    "SELECT id, name FROM users WHERE age >= 18 ORDER BY name DESC LIMIT 10;",
    "for (int i = 0; i < n; ++i) { total += arr[i]; }",
    "if [ -f \"$HOME/.profile\" ]; then . \"$HOME/.profile\"; fi",
    "<div class=\"card\"><span>&amp; &lt;tag&gt;</span></div>",
    "x = {k: v for k, v in pairs if v is not None}",
    "printf(\"%d %s\\n\", count, label);",
    "    return Err(Error::new(\"bad input\"))?;",
    "\t\tmatch token { Some(t) => t.len(), None => 0 }",
    "#include <stdio.h> // header",
    "a_b_c = snake_case + camelCase - PascalCase * SCREAMING_CASE",
    "regex = r'^(?P<year>\\d{4})-(?P<month>\\d{2})$'",
]

SPECIALS = [
    # Qwen3
    "<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|box_end|>",
    "<|vision_start|>", "<|image_pad|>", "<tool_call>", "</tool_call>", "<|fim_prefix|>",
    "<|fim_middle|>", "<|fim_suffix|>", "<|repo_name|>", "<|file_sep|>", "<tool_response>",
    "</tool_response>", "<think>", "</think>", "<|object_ref_end|>", "<|box_start|>",
    "<|quad_start|>", "<|quad_end|>", "<|vision_end|>", "<|vision_pad|>", "<|video_pad|>",
    # Qwen3 and granite-4.2 added token that is not special
    "<|fim_pad|>",
    # gemma-4
    "<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<|tool>", "<tool|>", "<|tool_call>",
    "<tool_call|>", "<|tool_response>", "<tool_response|>", "<|\"|>", "<|think|>",
    "<|channel>", "<channel|>", "<|turn>", "<turn|>", "<|image>", "<|audio>", "<|image|>",
    "<|audio|>", "<image|>", "<audio|>", "<|video|>",
    # granite-4.2
    "<|filename|>", "<|reponame|>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]", "<s>", "</s>",
    # Seed-OSS
    "<seed:bos>", "<seed:pad>", "<seed:eos>", "<seed:think>", "</seed:think>",
    "<seed:cot_budget_reflect>", "</seed:cot_budget_reflect>", "<seed:tool_call>",
    "</seed:tool_call>",
    # gpt-oss
    "<|startoftext|>", "<|return|>", "<|constrain|>", "<|channel|>", "<|start|>", "<|end|>",
    "<|message|>", "<|call|>", "<|endofprompt|>",
]

SPACES = [" ", "  ", "   ", "\t", "\t\t", " \t ", " ", "　", " ", "​", "        ", "\f", "\v"]
# SPACES also holds U+00A0, U+3000, U+2003 and U+200B as literal characters.
MIXED = ["Привет", "мир", "Γειά", "κόσμε", "مرحبا", "שלום", "สวัสดี", "ሰላም", "Ünïcödé", "naïve", "café", "Straße"]
NFD = ["é", "ä", "ñ", "ô", "ų", "i̇́"]
PUNCT = ["it's", "I'll", "we've", "they'd", "DON'T", "You're", "o'clock", "rock'n'roll",
         "3.14159", "1,000,000", "2026-03-14", "12:30:45", "-42", "+7", "1e-9", "50%", "$19.99",
         "https://example.org/path?q=1&r=two#frag", "user@example.com", "∑", "√2", "≠", "→", "…",
         "!!", "??", "--", "...", "''", "\"\"", "(", ")", "[", "]", "{}", "/*", "*/", "\\", "~~~"]


def words(rng, pool, lo, hi):
    return [rng.choice(pool) for _ in range(rng.randint(lo, hi))]


def line(rng, kind):
    if kind == 0:
        w = words(rng, ENGLISH, 4, 18)
        w[0] = w[0].capitalize()
        return " ".join(w) + rng.choice([".", "!", "?", ",", ";", ""])
    if kind == 1:
        w = words(rng, DEVANAGARI, 2, 12)
        return " ".join(w) + rng.choice(["।", "॥", "", " ?", "!"])
    if kind == 2:
        w = words(rng, CJK, 2, 12)
        return rng.choice(["", " "]).join(w)
    if kind == 3:
        parts = words(rng, EMOJI + ENGLISH[:20], 2, 10)
        return rng.choice(["", " ", "  "]).join(parts)
    if kind == 4:
        return rng.choice(CODE) + rng.choice(["", " ", "\t", "  // ok"])
    if kind == 5:
        w = words(rng, ENGLISH + ["", ""], 1, 6)
        out = rng.choice(SPACES + [""])
        for x in w:
            out += x + rng.choice(SPACES)
        return out
    if kind == 6:
        pool = ENGLISH[:30] + DEVANAGARI[:15] + CJK[:15] + MIXED + EMOJI[:10]
        return rng.choice([" ", "", "-", "_"]).join(words(rng, pool, 3, 12))
    if kind == 7:
        out = []
        for _ in range(rng.randint(1, 6)):
            out.append(rng.choice(SPECIALS))
            out.append(rng.choice(["", " ", "\t", "user", " hi there", "x", "नमस्ते", "你好", "🙂", ":", "assistant"]))
        return "".join(out)
    if kind == 8:
        return rng.choice([" ", "", ", "]).join(words(rng, PUNCT + ENGLISH[:10], 3, 12))
    combining = [rng.choice(MIXED + NFD + ENGLISH[:10]) for _ in range(rng.randint(2, 8))]
    return " ".join(combining)


def main():
    rng = random.Random(20261204)
    lines = [line(rng, i % 10) for i in range(LINES)]
    assert all("\n" not in x and "\r" not in x for x in lines)
    missing = [s for s in SPECIALS if not any(s in x for x in lines)]
    assert not missing, f"no corpus line holds {missing}"
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
