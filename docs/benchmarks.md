# Benchmarks and correctness

This page explains how turbonnx is measured against ONNX Runtime (ORT), how to reproduce the
numbers, and what each report in [`docs/bench/`](bench/) holds. The README's tables are copied
from these reports and nothing else.

## Rules every published number follows

- **Measured, not targeted.** A report states what one machine measured, with the machine, OS,
  thread count, ORT version, commit and the load on the machine.
- **Both sides unprofiled.** ORT's profiler slows ORT by up to 2× on small models at default
  threads. Totals never come from a profiled run. Ratios published before this was fixed are
  marked superseded in [bench/o2.md](bench/o2.md).
- **Interleaved.** turbonnx and ORT alternate within each round, so both see the same background
  load.
- **Misses are shown.** A model that misses a bar stays in the table, with its per-op gaps.
- **Repeated.** A release's figures come from two passes. A model counts as within a bar only if
  it is within it in both.

## Reports

| Report | What it measures |
|---|---|
| [bench/m1.md](bench/m1.md) | 0.1.0 (M1): the first comparison on the ten models. Superseded by o2.md. |
| [bench/l1.md](bench/l1.md) | 0.2.0 (L1): LLM decode time at Qwen3-0.6B's shapes. |
| [bench/o2-baseline.md](bench/o2-baseline.md) | The starting point of O2, before the 0.3.0 kernels. |
| [bench/o2.md](bench/o2.md) | 0.3.0 (O2): speed, per-op tables, peak RSS, the misses and their next kernels, the bit-change audit and the x86 run. |
| [bench/o2-repeat.md](bench/o2-repeat.md) | The second O2 pass. |
| [bench/g1-baseline.md](bench/g1-baseline.md) | The starting point of G1: N1 features at 2 threads (`TURBONNX_ISA=dotprod`, `RAYON_NUM_THREADS=2`) against ORT at 2 intra-op threads. |
| [bench/g1.md](bench/g1.md) | 0.4.0 (G1): full M2 at 1 thread and default threads, and N1-2T, two passes each; per-op gaps and levers; memory in both modes, the 1 GB fit table; the bit changes; what is UNVERIFIED (real Graviton2, glibc). **The current release numbers.** |
| [bench/g1-generated.md](bench/g1-generated.md) | Every `o2_compare.py` table behind g1.md, verbatim. |

## The reference machine

All current numbers come from one Apple M2 Pro (10 cores: 6 performance, 4 efficiency) on
macOS 27.0.1, with ORT 1.32.0 (`CPUExecutionProvider`) from Python. The machine was shared, so
each report records the 1-minute load average before and after each model, and flags rows
measured above the threshold.

No numbers from real Graviton hardware are published. The x86_64 figures in
[CHANGELOG.md](../CHANGELOG.md) come from a 4-vCPU cloud VM and are not tuned.

## Method: `tools/o2_compare.py`

[`tools/o2_compare.py`](../tools/o2_compare.py) runs the same model through turbonnx and ORT
and writes the per-model and per-op comparison. Its docstring is the authoritative description.
In short:

1. **Inputs.** Each fixture's `test_data_set_0/input_<i>.pb`, fed to both runtimes.
2. **Build.** `cargo build --release -p turbonnx-cli`. The script uses the binary cargo reports,
   so cargo decides whether it is current.
3. **Thread modes.** `--threads both` means 1 thread and default threads. A count `n` sets
   `RAYON_NUM_THREADS=n` for turbonnx and `intra_op_num_threads=n` for ORT.
4. **Totals.** 7 rounds per model and thread mode. Each round runs one fresh, unprofiled
   `turbonnx bench --inputs <set> --json` process (2 warm-ups + 3 timed runs; 1 + 1 for the four
   big models), then the same number of timed runs on one warmed, unprofiled ORT session. Each
   side's figure is the median of all its timed runs (21, or 7 for the big models).
5. **Per-op tables.** Separate profiled runs on both sides (`turbonnx bench --profile` and ORT's
   profiler). Fused ops count under the op they replace. These tables explain gaps; they never
   feed the totals.
6. **Memory.** turbonnx's "load + 1 run" is the median of 3 fresh
   `bench --warmup 0 --iters 1` processes at default threads. ORT's net figure is the median of 3
   `/usr/bin/time -l` readings of a Python process that loads and runs the model, minus the
   median of 3 readings of a Python process that only imports and reads the inputs. This part
   needs macOS (`time -l`).
7. **Load.** `--max-load` waits until the 1-minute load average is at or below a threshold before
   each model, and flags rows that ended above it.
8. **Gate.** `--gate 1.10` exits 1 when any ratio is above 1.10.

Other flags: `--models a,b` limits the run, `--isa dotprod` sets `TURBONNX_ISA` for turbonnx
only (ORT cannot be masked, so int8 rows are flagged pessimistic), and `--rss-variants` compares
memory between turbonnx builds or settings without timing ORT.

## Correctness bars

| What | Bar |
|---|---|
| ONNX node tests | `rtol 1e-3`, `atol 1e-5`; integer and bool outputs exact |
| Eight f32 real models | every output element within `rtol 1e-3`, `atol 1e-4` of ORT's default-session output |
| RF-DETR nano int8 | same detections as ORT (matched boxes, IoU) |
| Int8 speech model | per-frame argmax against ORT's logits (the aarch64 fixture): every frame where ORT's margin over our token is at least 0.5 takes ORT's token, at least 0.99 of all frames do, and each row's greedy CTC sequence differs from ORT's by at most one token edit per exempt (near-tie) frame |
| Integer nodes in the two int8 models | every ConvInteger and MatMulInteger node, re-run alone on the inputs ORT's unfused graph fed it, reproduces ORT's output bit for bit |
| Threads | every output of the ten models is bit-identical at 1 and 8 threads |
| Optimiser | the real-model checks pass with the optimiser on and off |

Why the int8 models are checked by meaning: their DynamicQuantizeLinear nodes turn sub-ulp float
differences into different quantization levels. ORT's own default and unfused graphs disagree
with each other by more than the element-wise tolerance on these two models, so element-wise
parity with ORT is not a meaningful bar for them.

The speech model's bar is margin-based because, in int8, a frame where ORT scores our token
nearly as high as its own is a rounding coin flip: a last-bit difference before a
DynamicQuantizeLinear moves a whole quantization level, and ORT's own unfused and threaded runs
disagree on such frames. A frame ORT ranks clearly differently is never exempt.

On x86_64, 0.3.0 reached argmax 0.9933 against the aarch64 fixture, the same figure ORT x86
itself reaches, and missed the 1.0000 bar 0.3.0 used. Whether x86 meets the current
margin-based bar has not been measured. An x86 fixture set is planned for milestone X1.

## Reproducing the numbers

The real models are not in this repository. You need the ten model files and a fixtures
directory written by the oracle.

### 1. Python environment (once)

```sh
python3.13 -m venv tools/.venv
tools/.venv/bin/pip install -r tools/requirements.txt     # ONNX Runtime 1.32.0 and helpers
```

### 2. Fixtures

Put the model files in one directory as `<name>.onnx`, using the names in
[`tools/fixtures.toml`](../tools/fixtures.toml), with the photo the int8 detector uses as
`street.jpg`. A git-ignored `tools/fixtures.local.toml` with your own paths is used instead of
`tools/fixtures.toml` when it exists.

```sh
TURBONNX_MODELS=/path/to/models tools/.venv/bin/python -I tools/oracle.py --out /path/to/fixtures
tools/.venv/bin/python -I tools/test_oracle.py      # oracle smoke test, needs no models
```

`--only name,name` rewrites just those models. Each `<fixtures>/<name>/` gets `model.onnx`, one
`test_data_set_<k>/` per manifest set (`input_<i>.pb`, `output_<i>.pb`) and `meta.json` (ORT
version, tolerances, timings). The int8 models also get `int_nodes/`, the recorded integer-node
inputs and outputs.

The int8 fixtures need macOS: the photo is resized with `sips`, and the speech input is spoken by
`say` with the `Daniel` voice (install it under System Settings > Accessibility > Spoken Content
if it is missing).

### 3. Correctness gate

```sh
TURBONNX_FIXTURES=/path/to/fixtures cargo test -p turbonnx-onnx --release -- --ignored
```

This runs parity with the optimiser on and off, thread invariance, the load-peak RSS bar and the
arena's repeat runs.

### 4. Speed and memory

```sh
TURBONNX_FIXTURES=/path/to/fixtures \
  tools/.venv/bin/python -I tools/o2_compare.py --threads both --gate 1.10 --max-load 3 \
  --out docs/bench/my-run.md
```

On a shared machine, use `--max-load` and expect default-thread ratios to move between passes.
Run it twice before drawing conclusions.

## Reporting a performance change

See [CONTRIBUTING.md](../CONTRIBUTING.md#performance-changes).
