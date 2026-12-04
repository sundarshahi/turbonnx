# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added

- Workspace scaffolding: `turbonnx-onnx` library crate and `turbonnx-cli`
  stub binary crate.
- Generated ONNX protobuf types (`turbonnx_onnx::onnx`), built with
  `protox` + `prost-build` (no system `protoc`).
- Path-safe `load_model`: inlines external-data tensors into `raw_data`,
  rejecting any external-data `location` that escapes the model's
  directory.
- Vendored ONNX node-level backend tests for the M1 op set under
  `crates/turbonnx-onnx/tests/data/node/`.
