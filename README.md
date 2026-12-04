# turbonnx

A pure-Rust ONNX inference engine. No C/C++ dependency: no ONNX Runtime
linking, no BLAS, no system `protoc`.

Milestone 1 targets a CPU runtime that runs a fixed set of real models with
outputs matching ONNX Runtime 1.32.0 (`CPUExecutionProvider`). See
`docs/superpowers/specs/2026-12-04-turbonnx-design.md` and
`docs/superpowers/plans/2026-12-04-turbonnx-m1-cpu-onnx.md` for the design
and plan.

## Status

Early scaffolding. The `turbonnx-onnx` crate currently provides generated
ONNX protobuf types and a path-safe model loader (`load_model`). The `turbonnx`
CLI is a stub.

## Workspace layout

- `crates/turbonnx-onnx/` — the inference engine library.
- `crates/turbonnx-cli/` — the `turbonnx` command-line binary.
- `tools/` — the Python oracle environment (ONNX Runtime 1.32.0) used to
  generate reference outputs and vendor node-level test fixtures.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT) at your option. See [NOTICE](NOTICE) for
third-party attributions.
