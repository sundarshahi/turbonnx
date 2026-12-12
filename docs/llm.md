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
  bit-identical results at any thread count. On aarch64, products of 2 to 16 rows with more than
  256 outputs run on a kernel that reads each weight row once for all rows and gives each row
  the bits a single-row product would.
- **Sampling.** transformers' processors in their order: repetition penalty (library only; the
  CLI leaves it at 1.0), temperature, top-k, top-p, min-p, then a seeded draw. Temperature 0 is
  a plain argmax. The CLI samples as the model's `generation_config.json` asks (see
  [Sampling defaults](#sampling-defaults)).
- **Not yet:** quantized weights (GGUF, FP8, INT4), MoE, MLA, a server, batching. These are later
  milestones (see the README's roadmap).

Which models were checked, and how closely, is in
[llm-model-coverage.md](llm-model-coverage.md). Decode speed is in [bench/l1.md](bench/l1.md),
measured before the unreleased decode work (an output head without per-job zero-fill, NEON q·k
in attention, a partial top-k sampler, single-row products split across every thread, and
prompt lookup); that work is not yet measured on real weights.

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
# the model's generation_config.json sampling, or greedy when it does not sample:
turbonnx generate $M --prompt "The three primary colours are" --max-tokens 32
turbonnx generate $M --prompt "The three primary colours are" --greedy   # always a plain argmax
turbonnx generate $M --chat "Write a haiku about rivers." --temperature 0.7 --top-p 0.9 --seed 1
turbonnx generate $M --prompt "..." --json   # {prompt_ids, ids, text, stop, stop_reason, ...}
turbonnx chat $M                              # one user turn per line; Ctrl-D quits
turbonnx verify $M --oracle dump.safetensors  # per-layer parity against a transformers dump
```

`--prompt` is encoded with the tokenizer's special tokens, as `tokenizer(prompt)` does in
transformers; `--chat` renders one user message through the chat template.

`generate` stops at an end-of-sequence token, after `--max-tokens`, at the model's
`max_position_embeddings` (`"stop": "max_position"` in `--json`), or at a `--stop` string.
`chat` keeps one KV cache across turns and runs only the tokens a turn adds.

`generate --json` prints `{prompt_ids, ids, text, stop, stop_reason, reused, ttft_ms,
decode_ms, lookup}`. `stop` is `eos`, `max_tokens`, `max_position` or `stop_string`;
`stop_reason` is the stop string that ended generation, else null; `reused` counts the prompt
tokens a prompt cache already held; `ttft_ms` runs from the loaded model to the first token and
`decode_ms` from the first token to the last; `lookup` is null without `--lookup`. `chat --json`
prints each turn as that object, one per line, with no `> ` prompt.

### Sampling defaults

`generate` and `chat` sample the way the model's own `generation_config.json` asks.

- When the file says `"do_sample": true`, its `temperature`, `top_k` and `top_p` become the
  defaults. For Qwen3-0.6B these are 0.6, 20 and 0.95.
- A value the file leaves out (or sets to null) takes transformers' default: temperature 1,
  top-k 50, top-p 1.
- Without the file, or when it does not sample, the default is greedy (a plain argmax).
- `--temperature`, `--top-k` and `--top-p` override the file one by one.
- `--greedy` forces a plain argmax whatever the file says, and cannot be combined with those
  three (exit 2).
- `--temperature 0` is still greedy.
- `--min-p` (default 0) and `--seed` (default 0) do not come from the file.

### Reasoning and agent-loop controls

`generate --chat` and `chat` pass chat-template variables with `--template-arg NAME=VALUE`
(repeatable). The value is read as JSON (`false`, `512`, `["a"]`), Python's `True`, `False`
and `None` mean `true`, `false` and `null`, and anything else is a string. The template
receives what `apply_chat_template(..., NAME=VALUE)` would; a name that is one of
`apply_chat_template`'s own parameters (`messages`, `tools`, `add_generation_prompt`, ...) is an
error. `--tools tools.json` gives the template a JSON array of tool schemas, as transformers'
`tools`. Both are an error with `--prompt`, which is not rendered through the template.

`--think-budget N` lets a thinking model think for at most N tokens, then forces the family's
own end of thinking so that it answers. The count covers every token inside think segments.
Generation starts inside one only when the rendered prompt ends with the open marker. Qwen3
gets the text from Qwen's own budget recipe (`QWEN3_EARLY_STOP`):

```text
\n\nConsidering the limited time by the user, I have to give the solution based on the
thinking directly now.\n</think>\n\n
```

(one line in the code; wrapped here). Granite, Seed-OSS and Gemma 4 get the close their
templates write. Other families are refused (exit 3), and `--think-budget 0` is a usage error.

`--stop TEXT` (repeatable) ends generation on the token that completes TEXT; the output ends
with TEXT and nothing after it is printed.

```sh
# Qwen3 with thinking off (renders <think>\n\n</think>\n\n, as transformers does)
turbonnx generate ~/.turbonnx/home/models/Qwen/Qwen3-0.6B --chat "What is 17 * 23?" \
  --template-arg enable_thinking=false

# think for at most 256 tokens, then answer; stop after a tool call
turbonnx generate ~/.turbonnx/home/models/Qwen/Qwen3-0.6B --chat "Weather in Paris?" \
  --tools tools.json --think-budget 256 --stop "</tool_call>" --json
```

### Prompt cache

`generate` and `chat` take `--prompt-cache FILE`, which keeps a prompt's computed keys and
values on disk between runs. A run reads FILE if it exists. Only the part of the new prompt that
differs from the cached ids is computed again; the rest is reused. The cache is written back
after the run, through a temp file in the same directory that is renamed into place, so FILE
always holds a whole cache or none. `generate` writes it after printing its output; `chat`
writes it once, at the end of input (Ctrl-D), so a chat that is killed keeps the previous file.

**What invalidates it.** The file records a fingerprint of the model's weight files, index,
`config.json` and tokenizer files. A fine-tune with the same shapes still invalidates it. If any
of them changed, or the file is damaged (every byte is covered by a sha256), the run exits 1,
names the file and leaves it as it was; delete it to start over. A cache written by another
turbonnx version, or in another file format, is refused the same way. The fingerprint is taken
once, before the model loads, so a model replaced during a run can never have another model's
keys saved under its fingerprint; at worst the new keys get the old fingerprint, which the next
run refuses. Changing `generation_config.json` or the sampling flags does not invalidate it.
Neither does editing `chat_template.jinja` or `additional_chat_templates/*.jinja`. A chat template
stored in `tokenizer_config.json` is different: that file is fingerprinted whole, so any edit
to it, the template included, invalidates the cache.

**Fetched models are cheap to check.** For a model downloaded with `turbonnx fetch`, the
fingerprint reuses the sha256s the fetch recorded, as long as each weight file keeps the size,
device, inode and ctime recorded with it. A file copied or moved over it, or edited in place, is
hashed again, even if its timestamp was set back. Any other model has every weight file hashed
once per run, at about 1 s per GB. A model fetched by an older turbonnx is hashed once, and then
its record is updated.

**Size and disk.** Keys and values are stored as f32, so a load is bit-exact: about 219 MiB per
1,000 tokens for Qwen3-0.6B. Writing a cache needs free space for about twice the file, because
the new file is written next to the old one before it replaces it. A run killed while writing
can leave a `FILE.tmp…` file next to FILE; it is safe to delete.

**Reuse depends on the template.** Templates that rewrite history break prefix reuse. Qwen3's,
for example, drops earlier turns' reasoning, so the conversation's beginning no longer matches
the cached ids. `reused` shows how much was kept.

### Prompt lookup

`turbonnx generate --greedy --lookup 8` (and `turbonnx chat --greedy --lookup 8`) guesses the
next few tokens by finding the text's last few tokens (3, else 2, else 1) earlier in the prompt
or reply and proposing what followed them there. The model checks up to K guesses (1 to 15) in
one forward pass, and every accepted guess is a token you did not wait a full step for. It helps
most when the answer copies from the prompt or the conversation: editing or refactoring code,
rewriting a document, extracting fields, quoting. It does little for free-form reasoning or
creative text. There, once at least 16 guesses have been checked and fewer than 40% were
accepted, it pauses for 64 tokens and then tries again, so a reply that turns to copying late
still gains and one that never copies loses at most a few percent.

Lookup needs greedy decoding: temperature 0 and no top-k, top-p, min-p or repetition penalty.
Sampling, from flags or from a `generation_config.json` that samples, is an error (exit 1): add
`--greedy`, or drop the sampling flags. The output is the same token-for-token as the plain greedy
run, including stop strings, thinking budgets and saved prompt caches. That identity is guaranteed
on aarch64 (Apple silicon, Arm Linux) only. On other CPUs the result matches the reference within
the usual tolerance, but a near-tie can resolve differently than in a plain run. `--json` reports
`lookup` as `{k, drafted, accepted, acceptance, verifies, cool_downs}`, so you can see whether it
pays for your prompts.

## Fetch

`turbonnx fetch` talks only to `huggingface.co`, over rustls (no OpenSSL). Full downloads resume,
and LFS files are checked against their sha256. A layer slice (`--layers 0..N`) is cut from
range requests and has no hash to check.

Fetch records each file it writes, with its size and sha256 (and, for a weight file, the device,
inode and ctime the [prompt cache](#prompt-cache) fingerprint checks), in `.turbonnx-fetch.json` in
the directory, saving the record before it moves the file into place. The model-file names are the
config, generation, tokenizer and chat-template files, the index and root `*.safetensors` files.
Fetch writes into a directory only when no file there has a model-file name (in any ASCII letter
case) that the record does not hold; the one exception is a weight or index file a `--no-weights`
fetch's listing names, which that fetch leaves alone. Otherwise it refuses and names the files. It
replaces or removes a recorded file only while the file still has its recorded size and sha256, and,
checked again right before each replace or remove through the disk's own name lookup, the same inode
(on Unix and Windows), size and modification time. That later check also catches a name the disk
folds onto a model-file name (a Kelvin sign for `K` on APFS) and a file another program writes there
during the fetch; only a write in the moment between that check and the rename or unlink can still
be lost. A record naming anything other than a model-file name is refused. A `.part` is created
fresh (`O_EXCL`), or appended to for a resume only when it is a plain file with no other hard link
(on Unix and Windows), and then renamed into place, so a symlink or hard link at a `.part` name is
never written through. Otherwise a re-fetch downloads the config, tokenizer and index files again,
keeps a weight file only when its sha256 matches the listing, and removes the recorded files the new
fetch does not write, so a directory never mixes two models. Full downloads resume and LFS files are
sha256-checked; a layer slice is cut from range requests over TLS and has no hash to check. An OS
lock on `.turbonnx-fetch.lock` refuses a second fetch into the same directory while one runs (after
waiting up to 1 s, which covers a lock briefly shared with a process spawned during a fetch); the
system releases it when a fetch ends or is killed, and the empty file stays.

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

    // SamplerConfig::from_model_dir(dir) gives generation_config.json's sampling instead.
    let mut sampler = Sampler::new(SamplerConfig::GREEDY)?;
    let out = model.generate(&prompt, 64, &mut sampler, |_id| Ok(()))?;
    println!("{}", tok.decode(&out.ids, true)?);
    Ok(())
}
```

`generate_with_cache` takes a `KvCache` you keep across calls, as `chat` does.
`generate_controlled` adds a control hook, called with the generated ids after each sampled
token, which returns `Control::Continue`, `Control::Force(ids)` or `Control::Stop(stop)`;
`StopStrings` and `ThinkBudget` build the CLI's `--stop` and `--think-budget` on it.
`generate_lookup` adds prompt lookup (greedy samplers only). `KvCache::save` and
`KvCache::load` write and read a prompt cache under a `ModelFingerprint::of_dir`.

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

Verified on real checkpoints (see [llm-model-coverage.md](llm-model-coverage.md)): Qwen3-0.6B whole
(and 64 greedy tokens identical on three prompts), Granite-4.2-3B layers 0..4, Gemma-4-12B-it layers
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

The template engine is a patched copy of MiniJinja 3.1.0 in `vendor/minijinja/`; every patch is
listed in [`vendor/minijinja/PATCHES.md`](../vendor/minijinja/PATCHES.md).
