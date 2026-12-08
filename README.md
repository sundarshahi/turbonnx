# turbonnx

A pure-Rust ONNX inference engine. No C/C++ dependency: no ONNX Runtime
linking, no BLAS, no system `protoc`.

Milestone 1 (M1) is a CPU runtime that runs a fixed set of 61 ONNX
operators and matches ONNX Runtime 1.32.0 (`CPUExecutionProvider`) on ten
real models. O2 made it faster and leaner on the CPU: see
[Speed and memory](#speed-and-memory) and `docs/bench/o2.md`.

## Workspace layout

- `crates/turbonnx-onnx/` — the inference engine library: generated ONNX
  protobuf types, the path-safe model loader, `Tensor`, and `Session`.
- `crates/turbonnx-cli/` — the `turbonnx` command-line binary.
- `tools/` — the Python oracle environment (ONNX Runtime 1.32.0) used to
  generate reference outputs and vendor node-level test fixtures.

## Install

```sh
cargo install --path crates/turbonnx-cli
```

This builds the `turbonnx` binary from this checkout.

## CLI

### `turbonnx info <model> [--json]`

Inspects a model without running it: IR version, opsets, every input and
output (name, dtype, dims, with `dim_param`s shown by name), an op
histogram (ops outside the default ONNX domain are shown as `domain::op`),
and every node this build of turbonnx can't run: an op it doesn't support,
or a supported op with an attribute it doesn't (shown as `Op (attribute)`,
e.g. `Resize (antialias)`). An unsupported op never fails `info` — it is
where to look *before* `run` or `bench` reject them — but a model that
can't be read or decoded exits 1. Limits that depend on input shapes
(GridSample on 5-D input, cubic Resize on a channels-last layout, a
LayerNormalization scale or bias that varies over the dims before `axis`)
only show up when the model runs.

```sh
turbonnx info model.onnx
turbonnx info model.onnx --json | jq .unsupported
```

### `turbonnx run <model> --input <name>=<file.pb>... [--out <dir>]`

Feeds one serialized `TensorProto` (a raw `.pb` file, not wrapped in
anything else) per named graph input, runs the model, and writes each
output as `<out>/<mapped-name>.pb` (default `--out .`). The output's own
name is embedded in the written `TensorProto`; the file name on disk is
that name with every character outside `[A-Za-z0-9._-]` mapped to `_`, so
an output can never write outside `--out`. Two outputs that map to the
same file name is an error, not a silent overwrite; names that differ only
in letter case count as the same, since `Y.pb` and `y.pb` are one file on a
case-insensitive filesystem such as macOS's default APFS. Every graph input
must be fed exactly once: an unknown name, a name given twice or a missing
input is an error naming it.

```sh
turbonnx run model.onnx --input x=input_0.pb --input y=input_1.pb --out /tmp/out
```

### `turbonnx bench <model> [--dims k=v,...] [--iters 20] [--warmup 3] [--seed 0] [--json]`

Times the model against seeded inputs: every input is filled with
uniform-[0,1) values (integer/bool inputs come out zero — this is a timing
tool, not a correctness check). `--dims` supplies a value for every
`dim_param` the model has; a dynamic model with no matching `--dims` entry
is an error (exit 1) naming the missing dim. Prints the median and p90 of the
timed runs; `--json` includes at least `median_ms`, `p90_ms`, `iters`, and
`warmup`.

```sh
turbonnx bench model.onnx --dims batch=1,height=640,width=640 --json
```

### Exit codes

0 ok · 1 a runtime or model error (including a model `info` can't read) ·
2 a usage error, reported by clap: an unknown flag, or an `--input` or
`--dims` value that isn't `NAME=...` · 3 an unsupported op or model feature
(`run`, `bench`, `generate`, `chat` and `verify`; `info` lists ops instead, and
`fetch` reports every error as 1).

### Memory limit

Every tensor turbonnx allocates is checked against a per-tensor limit of
4 GiB first, so a small model that asks for a huge output fails with an
error instead of exhausting memory. A real model that needs a bigger
tensor can raise it: `TURBONNX_MAX_TENSOR_BYTES=8589934592 turbonnx run ...`.

### Threads

turbonnx runs on Rayon's global pool, one worker per logical CPU by default:
the matrix products, convs and every op that splits over independent outputs
(elementwise, Softmax, LayerNorm, Reduce, Resize, pooling, Transpose, Slice,
DynamicQuantizeLinear) are threaded. No split ever divides one reduction, so
the outputs are the same bits at any thread count. `RAYON_NUM_THREADS=1` makes
all of turbonnx single-threaded; any other value sets the pool size.

## Speed and memory

Measured against ONNX Runtime 1.32 (`CPUExecutionProvider`) on the ten real models, on an Apple M2 Pro.
Every figure below comes from [`docs/bench/o2.md`](docs/bench/o2.md), which has the method, the
per-op tables and a repeat pass. Both sides are timed unprofiled; ratios published before the final
review timed ORT with its profiler on and are superseded.

| | 1 thread each | default threads |
|---|---|---|
| time, ×ORT (lower is faster), gate pass | 0.83 – 1.48 | 0.94 – 2.37 |
| models within 1.10× ORT in both passes | 4 / 10 | 2 / 10 |
| models faster than ORT in both passes | 3 / 10 | 2 / 10 |

- **Faster than ORT at 1 thread:** PP-OCRv5 rec (0.83× / 0.85×), MiniFASNet (0.96× / 0.96×) and
  PP-OCRv6 det (0.98× / 0.98×). PP-OCRv5 det is within 1.10× (0.93× / 1.06×). At default threads,
  YuNet (0.94× / 0.95×) and PP-OCRv6 det (0.96× / 0.81×) are faster.
- **Slowest:** RF-DETR nano int8 (1.48× at 1 thread, 2.12× at default) and RTMPose (1.24× / 2.37×).
  Small models lose most at default threads, where each node's threaded split costs more than it
  saves. `o2.md` names the per-op gaps and the kernel that would close each one.
- **Memory:** peak RSS for load plus one run is at most 1.2× ORT's net on 9 of 10 models, and below
  ORT's on 6. Those six use 0.70–0.89× of ORT's memory, including AuraFace at 284 vs 382 MiB and STT
  int8 at 522 vs 589 MiB. YuNet is the exception at 1.94× (47 vs 24 MiB); `o2.md` explains where the
  bytes go.
- **Load:** every model loads within 1.3× its weight bytes + 30 MiB.
- **Correctness:** outputs match ORT at the M1 tolerances, and they are the same bits at any thread count.
- **Default threads:** these figures were measured at load 2.3–6.7 and vary between passes more than
  the 1-thread ones (STT int8 1.07× / 1.40×); `o2.md` shows both.

O2's bar was ≤ 1.10× ORT on every model in both modes. In both passes it is met on 4 of 10 models at
1 thread and on 2 of 10 at default threads, so turbonnx is not yet at parity with ORT. The remaining
gaps, and the kernel for each, are in `o2.md`. x86 is untuned (milestone X1). On a Kaggle x86_64 VM
(at fc5c537) 9 of 10 models pass the parity test; STT int8 reaches argmax 0.9933 against the aarch64
fixture, the same as ORT x86 itself, and misses that fixture's 1.0000 bar as 0.2.0 did (`o2.md`).

## The M1 op set

61 ops: see `tools/m1_ops.txt` for the exact list, which is kept equal to
the engine's own supported-op list (`turbonnx_onnx::ops::SUPPORTED`).
`turbonnx info <model>` reports which, if any, a given model needs beyond
that set.

## Testing

```sh
# Vendored ONNX node-level backend tests (485 active cases) and the
# engine's own unit tests:
cargo test

# Real-model gate against ONNX Runtime 1.32.0: parity with the optimiser
# on and off, thread invariance, the load-peak RSS bar and the arena's
# repeat runs. Needs a fixtures directory (see below); point
# TURBONNX_FIXTURES at it:
TURBONNX_FIXTURES=/path/to/turbonnx-fixtures cargo test -p turbonnx-onnx --release -- --ignored

# No C at build time: no C build tool anywhere in the graph, build-deps of
# normal dependencies and every target included (prints nothing when clean):
cargo tree -e normal,build,dev --target all --prefix none | grep -E '^(cc|cmake|bindgen|openssl-sys|ring|aws-lc-sys) '
```

Eight of the ten real models are checked element-wise (every output
element within `rtol 1e-3` / `atol 1e-4` of ORT's default-session output).
The two int8 models — RF-DETR nano int8 and the int8 streaming STT model —
are checked semantically instead (same detections, or the same greedy CTC
transcript), because their `DynamicQuantizeLinear` nodes turn sub-ulp
float differences into flipped quantization levels: ORT's own default and
unfused graphs disagree with each other by far more than the element-wise
tolerance on these two models, so element-wise parity against ORT isn't a
meaningful bar for them in the first place. Their integer ops are still
held to exact parity: every ConvInteger and MatMulInteger node is re-run
alone on the inputs ORT's unfused graph fed it and must reproduce ORT's
outputs bit for bit.

### The oracle

`tools/oracle.py` drives ONNX Runtime 1.32.0 to write the fixtures
`real_models.rs` checks against, from the manifest in `tools/fixtures.toml`
(one `[[model]]` entry per model, with its input-filling recipe and
per-set dims). Setup, once (Python 3.13):

```sh
python3.13 -m venv tools/.venv
tools/.venv/bin/pip install -r tools/requirements.txt
```

The model files are not part of this repository: put them in one
directory as `<name>.onnx` (the names in `tools/fixtures.toml`), with the
photo the int8 detector uses as `street.jpg`, and point `TURBONNX_MODELS`
at it. A gitignored `tools/fixtures.local.toml` with your own paths is used
instead of `tools/fixtures.toml` when it exists. The int8 fixtures need
macOS: the photo is resized with `sips` and the speech input is spoken by
`say` with the `Daniel` voice (install it under System Settings >
Accessibility > Spoken Content if it's missing).

```sh
TURBONNX_MODELS=/path/to/models tools/.venv/bin/python -I tools/oracle.py --out /path/to/turbonnx-fixtures
tools/.venv/bin/python -I tools/test_oracle.py   # oracle smoke test, no models needed
```

`--only name,name` rewrites just those models. Each `<fixtures>/<name>/`
gets `model.onnx`, one `test_data_set_<k>/` per manifest set
(`input_<i>.pb`, `output_<i>.pb`), and `meta.json` (ORT version,
tolerances, and the ORT timings used in `docs/bench/m1.md`); the two int8
models also get `int_nodes/`, the recorded integer-node inputs and
outputs. The ten models covered: YuNet (face detection),
AuraFace / glintr100 (face embedding), MiniFASNet v2 (anti-spoofing),
RTMPose-t (body pose), RF-DETR nano and its dynamically-quantized int8
variant (object detection), PP-OCRv6 medium det and PP-OCRv5 mobile det
(text detection), PP-OCRv5 Devanagari rec (text recognition), and an int8
streaming speech-to-text model (CTC).

## Running LLMs

`turbonnx-llm` runs decoder-only LLMs from Hugging Face safetensors checkpoints on the CPU in
f32: the Llama, Mistral, Qwen3, Granite, Seed-OSS, Phi-3 and Gemma 4 (text) families, with
the checkpoint's own chat template and, where transformers 5.26 is known to build it the same
way, its own tokenizer (see [Tokenizers](#tokenizers)). Weights stored as bf16/f16 are widened to
f32 at load, except the embeddings and the output head, which stay in their stored dtype and
are widened a row at a time. An architecture, layer type, rope scaling, activation or norm it
does not know is refused (`unsupported: ...`, exit 3), never approximated.

Models live under `$TURBONNX_HOME` (default `~/.turbonnx/home`), never in the
repository.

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
turbonnx generate $M --prompt "The capital of Nepal is" --max-tokens 32   # greedy by default
turbonnx generate $M --chat "Write a haiku about rivers." --temperature 0.7 --top-p 0.9 --seed 1
turbonnx generate $M --prompt "..." --json   # {prompt_ids, ids, text, stop}
turbonnx chat $M                              # one user turn per line; Ctrl-D quits
turbonnx verify $M --oracle dump.safetensors  # per-layer parity against a transformers dump
```

`--prompt` is encoded with the tokenizer's special tokens, as `tokenizer(prompt)` does in
transformers; `--chat` renders one user message through the chat template.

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

The KV cache keeps keys and values in f32 for every position: per token, 224 KiB for
Qwen3-0.6B, 160 KiB for Granite-4.2-3B, 512 KiB for Seed-OSS-36B and 672 KiB for
Gemma-4-12B-it. That is 8.8 GiB at Qwen3-0.6B's 40,960 positions, and more than a laptop holds
at the larger models' limits. `generate` reserves the cache once for the prompt plus
`--max-tokens` (capped at `max_position_embeddings`) and stops with `"stop": "max_position"`
when it reaches that limit; `chat` keeps one cache across turns and feeds only the tokens a
turn adds.

### Tokenizers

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

### Parity with transformers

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

Verified on real checkpoints (see `docs/llm-model-coverage.md`): Qwen3-0.6B whole (and 64
greedy tokens identical on three prompts), Granite-4.2-3B layers 0..4, Gemma-4-12B-it layers
0..6 (including a prompt longer than its 1,024-token sliding window) and Seed-OSS-36B-Instruct
layers 0..2. Decode speed is in `docs/bench/l1.md`.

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

It uses a patched copy of MiniJinja 3.1.0 in `vendor/minijinja/`, listed in
`vendor/minijinja/PATCHES.md`. `turbonnx-llm` needs that copy: it builds only inside this
workspace, or in a project that adds the same `[patch.crates-io]` entry.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. See [NOTICE](NOTICE) for
third-party attributions, including operator implementations ported from
ONNX Runtime (MIT).
