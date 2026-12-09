# LLMs

`turbonnx-llm` runs decoder-only LLMs from Hugging Face safetensors checkpoints, on the CPU, in
f32. It is checked layer by layer against Hugging Face transformers 5.26. This page covers the
CLI, fetching, the library API, tokenizers, chat templates and parity testing.

## What runs

- **Architectures** (`config.json` `architectures`): `LlamaForCausalLM`, `MistralForCausalLM`,
  `Qwen3ForCausalLM`, `GraniteForCausalLM`, `SeedOssForCausalLM`, `Phi3ForCausalLM` and
  `Gemma4UnifiedForConditionalGeneration` (text only). An architecture, layer type, RoPE scaling,
  activation or norm it does not know is refused (`unsupported: ...`, exit 3), never
  approximated.
- **Weights.** safetensors, sharded or not. bf16/f16 weights are widened to f32 at load, except
  the embeddings and the output head, which stay in their stored dtype and are widened a row at
  a time. Pickle checkpoints are refused.
- **Compute.** f32. RoPE (default, linear, Llama 3, YaRN, partial, proportional; NeoX and
  interleaved layouts), GQA attention with sliding windows, logit softcap and sinks.
  Single-row matrix products, the output head and attention run on all cores, with
  bit-identical results at any thread count.
- **Sampling.** transformers' processors in their order: repetition penalty (library only; the
  CLI leaves it at 1.0), temperature, top-k, top-p, min-p, then a seeded draw. Temperature 0
  (the default) is a plain argmax.
- **Not yet:** quantized weights (GGUF, FP8, INT4), MoE, MLA, a server, batching. These are later
  milestones (see the README's roadmap).

Which models were checked, and how closely, is in
[llm-model-coverage.md](llm-model-coverage.md). Decode speed is in [bench/l1.md](bench/l1.md);
it is not tuned.

## CLI

Models live under `$TURBONNX_HOME` (default `~/.turbonnx/home`), never in the repository.

```sh
# Download into $TURBONNX_HOME/models/Qwen/Qwen3-0.6B (HF_TOKEN is read for gated repos).
# Refuses to download a file that would leave under 20 GiB free (TURBONNX_MIN_FREE_GIB=5 sets 5).
turbonnx fetch Qwen/Qwen3-0.6B
# Another revision goes into its own directory, here .../Qwen/Qwen3-0.6B@v1.0:
turbonnx fetch Qwen/Qwen3-0.6B --revision v1.0
# Only the first N decoder layers (plus embeddings, final norm and head), into <repo>-L<N>:
turbonnx fetch google/gemma-4-12B-it --layers 0..6
# Config and tokenizer files only:
turbonnx fetch ByteDance-Seed/Seed-OSS-36B-Instruct --no-weights

M=$TURBONNX_HOME/models/Qwen/Qwen3-0.6B
turbonnx generate $M --prompt "The three primary colours are" --max-tokens 32   # greedy by default
turbonnx generate $M --chat "Write a haiku about rivers." --temperature 0.7 --top-p 0.9 --seed 1
turbonnx generate $M --prompt "..." --json   # {prompt_ids, ids, text, stop}
turbonnx chat $M                              # one user turn per line; Ctrl-D quits
turbonnx verify $M --oracle dump.safetensors  # per-layer parity against a transformers dump
```

`--prompt` is encoded with the tokenizer's special tokens, as `tokenizer(prompt)` does in
transformers; `--chat` renders one user message through the chat template.


`generate` stops at an end-of-sequence token, after `--max-tokens`, or at the model's
`max_position_embeddings` (`"stop": "max_position"` in `--json`). `chat` keeps one KV cache
across turns and runs only the tokens a turn adds.

## Fetch

`turbonnx fetch` talks only to `huggingface.co`, over rustls (no OpenSSL). Full downloads resume,
and LFS files are checked against their sha256. A layer slice (`--layers 0..N`) is cut from
range requests and has no hash to check.

Fetch records each file it writes, with its size and sha256, in `.turbonnx-fetch.json` in the
directory, saving the record before it moves the file into place. The model-file names are the
config, generation, tokenizer and chat-template files, the index and root `*.safetensors` files.
Fetch writes into a directory only when no file there has a model-file name (in any ASCII
letter case) that the record does not hold; the one exception is a weight or index file a
`--no-weights` fetch's listing names, which that fetch leaves alone. Otherwise it refuses and
names the files. It replaces or removes a recorded file only while the file still has its
recorded size and sha256, and, checked again right before each replace or remove through the
disk's own name lookup, the same inode (on unix), size and modification time. That later check also
catches a name the disk folds onto a model-file name (a Kelvin sign for `K` on APFS) and a file
another program writes there during the fetch; only a write in the moment between that check
and the rename or unlink can still be lost. A record naming anything other than a model-file
name is refused. A `.part` is created fresh (`O_EXCL`), or appended to for a resume only when it
is a plain file with no other hard link (on unix), and then renamed into place, so a symlink or
hard link at a `.part` name is never written through. Otherwise a re-fetch downloads the
config, tokenizer and index files again, keeps a weight file only when its sha256 matches the
listing, and removes the recorded files the new fetch does not write, so a directory never
mixes two models. Full downloads resume and LFS files are sha256-checked; a layer slice is cut
from range requests over TLS and has no hash to check. An OS lock on `.turbonnx-fetch.lock`
refuses a second fetch into the same directory while one runs; the system releases it when a
fetch ends or is killed, and the empty file stays.


## KV cache and memory

The KV cache keeps keys and values in f32 for every position: per token, 224 KiB for
Qwen3-0.6B, 160 KiB for Granite-4.2-3B, 512 KiB for Seed-OSS-36B and 672 KiB for
Gemma-4-12B-it. That is 8.8 GiB at Qwen3-0.6B's 40,960 positions, and more than a laptop holds
at the larger models' limits. `generate` reserves the cache once for the prompt plus
`--max-tokens` (capped at `max_position_embeddings`) and stops with `"stop": "max_position"`
when it reaches that limit; `chat` keeps one cache across turns and feeds only the tokens a
turn adds.

## Using turbonnx-llm as a library

`turbonnx-llm` is not on crates.io, and it needs this workspace's patched MiniJinja 3.1.0
(`vendor/minijinja`, see [its patch list](../vendor/minijinja/PATCHES.md)). It builds inside
this workspace, or in a project that adds the same `[patch.crates-io]` entry for `minijinja`.
Packaging it for outside use is part of the release milestone. Until then the CLI is the
supported way to run LLMs.

Inside the workspace, the API the CLI uses looks like this (from
[`crates/turbonnx-cli/src/llm.rs`](../crates/turbonnx-cli/src/llm.rs)):

```rust
use std::path::Path;

use turbonnx_llm::{Decoder, Message, Sampler, SamplerConfig};

fn main() -> turbonnx_llm::Result<()> {
    let model = Decoder::load(Path::new("/path/to/Qwen3-0.6B"))?;
    let tok = model.tokenizer()?;
    let template = model.chat_template().expect("the model has a chat template");

    let text = template.render(&[Message::new("user", "Write a haiku about rivers.")], true, None)?;
    let prompt = tok.encode(&text, false)?; // the rendered template already holds special tokens

    let mut sampler = Sampler::new(SamplerConfig {
        temperature: 0.0, // greedy
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        seed: 0,
    })?;
    let out = model.generate(&prompt, 64, &mut sampler, |_id| Ok(()))?;
    println!("{}", tok.decode(&out.ids, true)?);
    Ok(())
}
```

`generate_with_cache` takes a `KvCache` you keep across calls, as `chat` does.

## Tokenizers

transformers 5.26 builds a `PreTrainedTokenizerFast` or `TokenizersBackend` from
`tokenizer.json` exactly as written, and so does turbonnx. Other classes rebuild the pipeline
from the vocabulary and merges; turbonnx accepts `Qwen2Tokenizer`, `GPT2Tokenizer` and
`GemmaTokenizer` only with the pipeline of the model whose ids were compared with transformers
(Qwen3-0.6B, Granite-4.2-3B, Gemma-4-12B-it), and refuses every other class with
`unsupported: tokenizer class <X> in config` (exit 3). That includes `LlamaTokenizer`, which
Llama 2, Mistral and Phi-3 checkpoints often declare: `generate` and `chat` refuse such a
checkpoint until the Llama rebuild is ported, while `verify`, which runs on the dump's ids,
still works. Also refused: added tokens listed only in
`tokenizer_config.json`, a `Precompiled` normalizer, `sanitize_control_tokens: true`, and text
whose split regex gives up on backtracking (a run of about a million similar characters),
which tokenizers would otherwise split differently. The stop ids are `eos_token_id` from
`generation_config.json`, else from `config.json` (or its `text_config`), else the
tokenizer's `eos_token`, as transformers' `generate` takes them.

The `tiktoken.model` loader (with `pat_str` from `tokenizer_config.json`) has unit tests only:
no real checkpoint has been compared with transformers through it, and transformers 5.26's own
tiktoken conversion ignores `pat_str`.

## Parity with transformers

`tools/llm_oracle.py dump` runs the same checkpoint in transformers 5.26 (f32, CPU, eager
attention; versions pinned in `tools/requirements-llm.txt`) and saves the hidden state entering
layer 0, every layer's output, the final norm and the last position's logits, plus optionally
`--generate N` plain-argmax tokens. `turbonnx verify` holds every token row of every layer to
cosine ≥ 0.9999 and `max|a-b| / max|b_row|` ≤ 1e-3.

```sh
python3.13 -m venv tools/.venv && tools/.venv/bin/pip install -r tools/requirements-llm.txt
tools/.venv/bin/python -I tools/llm_oracle.py dump --model $M \
    --prompt-file tools/llm_prompts/en.txt --out /tmp/en.safetensors --generate 64

# Every L1 family on tiny random models transformers builds itself (no downloads):
cargo test --release -p turbonnx-cli --test tiny_parity -- --ignored --nocapture
# Real checkpoints listed in tools/llm_models.toml, whose dumps are under $TURBONNX_HOME/oracle:
TURBONNX_LLM_MODELS=qwen3-0.6b cargo test --release -p turbonnx-llm --test llm_models -- --ignored --nocapture
```

Verified on real checkpoints (see [llm-model-coverage.md](llm-model-coverage.md)): Qwen3-0.6B whole (and 64
greedy tokens identical on three prompts), Granite-4.2-3B layers 0..4, Gemma-4-12B-it layers
0..6 (including a prompt longer than its 1,024-token sliding window) and Seed-OSS-36B-Instruct
layers 0..2. Decode speed is in [bench/l1.md](bench/l1.md).

For a bf16 checkpoint whose embeddings and head dominate a slice, `llm_oracle.py dump
--low-memory` keeps those two bf16 in memory and widens them per use (all compute stays f32;
activations equal the plain dump bit for bit). That saves about 30% for Seed-OSS's 2-layer
slice, up to half when the embeddings and head dominate.

## Chat template limits

`turbonnx_llm::ChatTemplate` renders Hugging Face chat templates byte for byte or fails with
`Unsupported`. Templates come from untrusted model files, so no template can crash the
process: parsing and rendering run on their own 64 MiB thread stack, and every recursive
engine path is bounded. Past a bound the render fails with `Unsupported`: values printed,
compared, hashed or serialised past 10,000 levels of nesting (Python 3.13 stops near 9,995;
nested namespaces print to about 1,000 levels, as in Python), lazy iterables that read from
one another past 10,000 levels, macro calls past 195 levels, expression chains past 1,000, a
namespace that holds itself, a single value or the output past 256 MiB, a list or dict past
16 MiB as text (printed, or through `string`, `tojson`, `join`, `~` or `format`), more than
1 GiB held at once, or more work than a fixed ceiling (each `+` of a `sum` counts the size of
its result). Python itself fails on most of these, and the rest are far beyond any real prompt.

The 1 GiB is counted, not measured: every string, list, dict, loop and macro a render keeps
adds its size, the messages passed in included, until its last reference goes (a few kinds of
object, and values that hold themselves, until the render ends), and the output counts until
the render ends. A namespace that holds itself through a loop or cycler stored in it is emptied
when its render ends, so nothing a render makes outlives it. So a template cannot use up the
memory of the process, in one render or over many, and one
that rebuilds a growing prompt on every message (`ns.s = ns.s + m.content`) counts what it
holds, not every copy it has made: 2,000 messages of 4 KB render as under `transformers`. The
five model templates this crate is tested with hold at most 9 MB for a 10,000 message
conversation of 20-byte messages, and 44 MB for 1 KB messages.

One limit is time, not a crash. A value can share its items many times over: after
`{% set ns.v = [ns.v, ns.v] %}` 40 times, `ns.v` is a small value that stands for 2^40 items.
Comparing two such values, or sorting, hashing or searching for one, walks every item and
does not finish, exactly as in Python; the work ceiling does not count it. Printing one stops
at the size limit.

Every error from the template engine is `Unsupported`, because `transformers` may render
where the engine fails. The one `Model` error a template can cause is the one it raises itself
with `raise_exception`.

A template can name only the filters, tests and functions Jinja2 and `transformers` have.
MiniJinja's own (`split`, `lines`, `bool`, `chain`, `zip`, `is startingwith`, `is endingwith`,
`is int`, `is safe`, `debug()`) are removed, and an unknown filter or test fails where Jinja2
refuses to compile it, so a template that does not load in `transformers` does not render
here. Syntax `transformers` refuses or renders differently is refused when the template
loads: the `do`, `include`, `import`, `from`, `extends` and `autoescape` tags, `self`, and
`varargs`, `kwargs` or a `caller` argument in a macro. The `e` and `escape` filters are
refused when used: their result is markup, which escapes whatever is joined to it.

A loop object and a macro answer what Jinja2's do (`loop.index`, `loop.last`, `m.name`,
`caller()`), and `{{ m }}` prints `<Macro 'm'>`. Anything else that would print or iterate one
is refused (`loop ~ ''`, `loop | list`, `1 in loop`, `m ~ ''`, `m | lower`): Jinja2 prints a
loop as `<LoopContext 1/2>` and iterates it as the items still to come. Adding a list and a
generator (`[1] + (x | select)`) is refused too, as is sorting (or `min`, `max`, `groupby`,
`dictsort`) macros, cyclers, joiners, loops or namespaces, and `sum` over strings; Python raises
`TypeError` there. A namespace equals only itself.

`trim` and the string methods `strip`, `lstrip`, `rstrip`, `split`, `rsplit`, `splitlines`,
`isspace`, `title` and `capitalize` follow Python's rules: its whitespace (U+001C–U+001F
included), its line breaks, and `title()` starting a word after any character that is not a
letter (`get_weather` becomes `Get_Weather`). `title` and `capitalize` of non-ASCII text are
refused, since they need Unicode's title-case tables.

A safe string (`x | safe`) works as Jinja2's `Markup`: `+` HTML-escapes the other side, while
`~` gives a plain string. Its methods, and filters that would keep it `Markup`, are refused.

The known deviations (recursive loops nest deeper than in Python, namespace key order, `~` on
floats, namespaces, generators and cyclers, `sort`/`min`/`max`/`groupby` across types, range
and generator identity, caller input nested thousands of levels deep) are listed at the top of
`crates/turbonnx-llm/src/template.rs`.

The template engine is a patched copy of MiniJinja 3.1.0 in `vendor/minijinja/`; every patch is listed in
[`vendor/minijinja/PATCHES.md`](../vendor/minijinja/PATCHES.md).
