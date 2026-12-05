# turbonnx

A pure-Rust ONNX inference engine. No C/C++ dependency: no ONNX Runtime
linking, no BLAS, no system `protoc`.

Milestone 1 (M1) is a CPU runtime that runs a fixed set of 61 ONNX
operators and matches ONNX Runtime 1.32.0 (`CPUExecutionProvider`) on ten
real models. See `docs/superpowers/specs/2026-12-04-turbonnx-design.md` and
`docs/superpowers/plans/2026-12-04-turbonnx-m1-cpu-onnx.md` for the design
and plan, and `docs/bench/m1.md` for a measured (not targeted) comparison
against ORT on this op set.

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
histogram, and any op the model uses that this build of turbonnx doesn't
support. Always exits 0 — `info` is where to look for unsupported ops
*before* `run` or `bench` reject them.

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
same file name is an error, not a silent overwrite.

```sh
turbonnx run model.onnx --input x=input_0.pb --input y=input_1.pb --out /tmp/out
```

### `turbonnx bench <model> [--dims k=v,...] [--iters 20] [--warmup 3] [--seed 0] [--json]`

Times the model against seeded inputs: every input is filled with
uniform-[0,1) values (integer/bool inputs come out zero — this is a timing
tool, not a correctness check). `--dims` supplies a value for every
`dim_param` the model has; a dynamic model with no matching `--dims` entry
is a usage error naming the missing dim. Prints the median and p90 of the
timed runs; `--json` includes at least `median_ms`, `p90_ms`, `iters`, and
`warmup`.

```sh
turbonnx bench model.onnx --dims batch=1,height=640,width=640 --json
```

### Exit codes

0 ok · 1 a runtime or model error · 2 a usage error (clap) · 3 an
unsupported op (`run`/`bench` only — `info` never fails on one).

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

# Real-model parity against ONNX Runtime 1.32.0. Needs a fixtures
# directory (see below) in TURBONNX_FIXTURES; set it to wherever you
# generated or copied one, e.g.:
TURBONNX_FIXTURES=$TURBONNX_FIXTURES cargo test --release --test real_models -- --ignored
```

Eight of the ten real models are checked element-wise (every output
element within `rtol 1e-3` / `atol 1e-4` of ORT's default-session output).
The two int8 models — RF-DETR nano int8 and the int8 streaming STT model —
are checked semantically instead (same detections, or the same greedy CTC
transcript), because their `DynamicQuantizeLinear` nodes turn sub-ulp
float differences into flipped quantization levels: ORT's own default and
unfused graphs disagree with each other by far more than the element-wise
tolerance on these two models, so element-wise parity against ORT isn't a
meaningful bar for them in the first place.

### The oracle

`tools/oracle.py` drives ONNX Runtime 1.32.0 to write the fixtures
`real_models.rs` checks against, from the manifest in `tools/fixtures.toml`
(one `[[model]]` entry per model, with its input-filling recipe and
per-set dims):

```sh
tools/.venv/bin/python tools/oracle.py --manifest tools/fixtures.toml --out $TURBONNX_FIXTURES
```

Each `$TURBONNX_FIXTURES/<name>/` gets `model.onnx`, one
`test_data_set_<k>/` per manifest set (`input_<i>.pb`, `output_<i>.pb`),
and `meta.json` (ORT version, tolerances, and the timings used in
`docs/bench/m1.md`). The ten models covered: YuNet (face detection),
AuraFace / glintr100 (face embedding), MiniFASNet v2 (anti-spoofing),
RTMPose-t (body pose), RF-DETR nano and its dynamically-quantized int8
variant (object detection), PP-OCRv6 medium det and PP-OCRv5 mobile det
(text detection), PP-OCRv5 Devanagari rec (text recognition), and an int8
streaming speech-to-text model (CTC).

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. See [NOTICE](NOTICE) for
third-party attributions, including operator implementations ported from
ONNX Runtime (MIT).
