# Contributing to turbonnx

Thank you for helping. This guide covers how to build and test turbonnx, what CI checks, how to
add an operator, how to report a performance change, and what a good pull request looks like.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md). Security problems
go through [SECURITY.md](SECURITY.md), not public issues.

## Ways to help

- **Report a model that fails.** Run `turbonnx info model.onnx` and include its output. If the
  model is public, link it.
- **Fix a bug or add an operator.** See [Adding an ONNX operator](#adding-an-onnx-operator).
- **Measure on hardware we lack.** Graviton (Neoverse N1 or later) and x86_64 results are
  especially useful. See [Performance changes](#performance-changes).
- **Improve the docs.** If something here was wrong or unclear for you, fix it.

### Good first issues

Look for issues labelled
[`good first issue`](https://github.com/sundarshahi/turbonnx/labels/good%20first%20issue). If
none are open, these are well-scoped starting points:

- add a missing `SAFETY:` comment to an `unsafe` block (see [docs/security.md](docs/security.md#unsafe-code));
- close one of the refused node-test gaps in
  [`node_known_gaps.txt`](crates/turbonnx-onnx/tests/node_known_gaps.txt), such as cubic
  GridSample;
- make an error message clearer for a model that `turbonnx info` rejects.

Open an issue first for anything large (a new kernel, a new LLM family, an API change), so we can
agree on the approach before you spend time on it.

## Licensing of contributions

turbonnx is dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at the
user's option.

Unless you explicitly state otherwise, any contribution intentionally submitted for inclusion in
the work by you, as defined in the Apache-2.0 license, shall be dual licensed as above, without
any additional terms or conditions.

There is no CLA, and no `Signed-off-by` (DCO) line is required.

**Code from other projects.** Porting is welcome when the source is MIT, Apache-2.0, BSD or
similarly permissive. Then:

- start the file with a header naming the project, version and source path, as the existing
  ports do, for example
  `// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/sgemm.cpp. Copyright (c) Microsoft Corporation. Licensed under the MIT License.`;
- add or extend the project's entry in [NOTICE](NOTICE).

Do not port GPL, AGPL, or non-commercial code, and do not add C or C++ code or build steps.

## Development setup

You need:

- **Rust**, latest stable, with `rustfmt` and `clippy`
  (`rustup component add rustfmt clippy`). The workspace uses edition 2024 and declares
  `rust-version = 1.89`.
- **Nothing else for the default test suite.** There is no C toolchain, `protoc` or system
  library to install.
- **Optional: Python 3.13**, for the reference oracles and benchmarks in `tools/`:

  ```sh
  python3.13 -m venv tools/.venv
  tools/.venv/bin/pip install -r tools/requirements.txt       # ONNX Runtime 1.32.0 oracle and benchmarks
  tools/.venv/bin/pip install -r tools/requirements-llm.txt   # transformers 5.26 oracle for LLM tests
  ```

- **Optional: macOS**, to regenerate the two int8 real-model fixtures (they use `sips` and `say`)
  and to measure memory with `tools/o2_compare.py`.

Build:

```sh
cargo build --release
cargo run --release -p turbonnx-cli -- info model.onnx
```

## Tests

There are three tiers. Tier 1 is what CI runs and what every pull request must pass.

### Tier 1: unit and node tests (no downloads)

```sh
cargo test
```

This runs every crate's unit tests and the 485 vendored ONNX node tests (468 pass, 17 known gaps
that must stay refused). The node-test counts are pinned in
[`node_tests.rs`](crates/turbonnx-onnx/tests/node_tests.rs), so adding or removing a case means
updating the pin.

### Tier 2: real ONNX models against ONNX Runtime

These tests are `#[ignore]`d because they need the fixtures directory that `tools/oracle.py`
writes from the real model files (not in the repository). How to build it is in
[docs/benchmarks.md](docs/benchmarks.md#reproducing-the-numbers).

```sh
TURBONNX_FIXTURES=/path/to/fixtures cargo test -p turbonnx-onnx --release -- --ignored
```

This checks parity with ORT with the optimiser on and off, bit-identical outputs at 1 and 8
threads, the load-peak memory bar and the arena's repeat runs. Run it for any change to an op,
a kernel, the optimiser or the session.

### Tier 3: LLM parity against transformers

```sh
# Every LLM family on tiny random models transformers builds itself (no downloads; needs tools/.venv):
cargo test --release -p turbonnx-cli --test tiny_parity -- --ignored --nocapture

# Real checkpoints from tools/llm_models.toml, with dumps under $TURBONNX_HOME/oracle:
TURBONNX_LLM_MODELS=qwen3-0.6b cargo test --release -p turbonnx-llm --test llm_models -- --ignored --nocapture
```

Run these for any change under `crates/turbonnx-llm` or the LLM kernels in `turbonnx-cpu`.
[docs/llm.md](docs/llm.md#parity-with-transformers) explains the oracle dumps.

## CI gates

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the tests on Linux x86_64
(`ubuntu-latest`), Linux aarch64 (`ubuntu-24.04-arm`), macOS (`macos-latest`) and Windows
(`windows-latest`); on the aarch64 runners it runs them again at `TURBONNX_ISA` `dotprod`, `neon`
and `scalar`. It also runs `cargo check` at Rust 1.89 and for FreeBSD and NetBSD, and each fuzz
target for 60 s. Run the main commands locally before you push:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --all-features -- -D warnings
cargo test --workspace --profile ci-checked   # release code with overflow checks and debug_assert!
cargo test --workspace --release
cargo test --release -p turbonnx-cli --features test-hooks
TURBONNX_ISA=scalar cargo test --workspace --release   # on aarch64; also dotprod and neon

# No C build tool anywhere in the dependency graph (prints nothing when clean):
cargo tree -e normal,build,dev --target all --prefix none | grep -E '^(cc|cmake|bindgen|openssl-sys|ring|aws-lc-sys) '
```

A separate job runs [`cargo deny check`](deny.toml) for licences, banned crates, sources and
security advisories. To run it locally: `cargo install cargo-deny --locked`, then
`cargo deny check`.

## Engineering rules

These hold across the code base. A pull request that breaks one needs a strong reason.

- **No C or C++.** Not as a dependency, a build script or a bundled library.
- **Errors, not panics.** Model files are untrusted. Return `Err` for bad input; never `unwrap`
  on model data. Size computations use checked arithmetic, and tensor-sized allocations go
  through the helpers in `crates/turbonnx-onnx/src/ops/mod.rs` (`checked_alloc`,
  `try_filled_vec`, `try_reserved_vec`, `check_tensor_bytes`), which enforce the per-tensor limit
  and charge the session's memory budget.
- **Refuse, never approximate.** An unsupported op, attribute or model feature is
  `Unsupported`. Never run something close to it.
- **Same bits at any thread count.** Split work over independent outputs. Never split one
  reduction across threads.
- **Same bits at every ISA level.** A NEON (or other SIMD) kernel needs a portable version that
  computes the same per-output operations, and a test that compares them.
- **Measured claims only.** Comments, docs and commit messages state what was measured, on what,
  and how. No targets presented as results.

## Adding an ONNX operator

1. **Implement it** in the matching module under
   [`crates/turbonnx-onnx/src/ops/`](crates/turbonnx-onnx/src/ops/) (elementwise, shape,
   reduce, conv, resize, ...). Follow ONNX Runtime's CPU kernel for semantics, since ORT is the
   reference the tests compare with. If you port its code, add the attribution header (see
   [Licensing](#licensing-of-contributions)).
2. **Register it** in `crates/turbonnx-onnx/src/ops/mod.rs`:
   - add the name to `SUPPORTED`;
   - dispatch it in `run_op` (if it can reuse an owned input) or `run_lent` (if it only reads);
   - if some attribute values or opsets are not implemented, refuse them in `check_node`, so
     session loading and `turbonnx info` report them before anything runs.
3. **Add the name to [`tools/m1_ops.txt`](tools/m1_ops.txt).** A test keeps it equal to
   `SUPPORTED`.
4. **Vendor its ONNX node tests** with
   [`tools/vendor_node_tests.py`](tools/vendor_node_tests.py), which copies every onnx 1.23.2
   node test whose ops and dtypes turbonnx supports:

   ```sh
   tools/.venv/bin/python -I tools/vendor_node_tests.py \
       --onnx-pkg tools/.venv/lib/python3.13/site-packages/onnx \
       --ops tools/m1_ops.txt --out crates/turbonnx-onnx/tests/data/node
   ```

   Then update the pinned counts in `all_active_node_tests_pass`. A case that turbonnx refuses on
   purpose goes in `node_known_gaps.txt` with a reason.
5. **Add focused tests** in the matching `crates/turbonnx-onnx/tests/ops_*.rs`: edge cases the
   node tests miss (broadcasting, negative axes, empty tensors, overflowing shapes, the refused
   attributes).
6. **Thread it** if it splits over independent outputs, and check that the result is the same
   bits at 1 and N threads.
7. **Document it** in [docs/operators.md](docs/operators.md): its row, and any limits.
8. **Note it** in the `Unreleased` section of [CHANGELOG.md](CHANGELOG.md) (add the section if it
   is missing).

## Performance changes

A change that claims to be faster or leaner must show it.

- **Measure with [`tools/o2_compare.py`](tools/o2_compare.py)** against ONNX Runtime, or with
  interleaved `turbonnx bench` runs of the base and the head binaries. The method is in
  [docs/benchmarks.md](docs/benchmarks.md).
- **Interleave.** Alternate base and head (or turbonnx and ORT) round by round, so both see the
  same background load. Never compare a number from today with one from last week.
- **Never time with a profiler on.** Profiled runs explain where time goes. Totals come from
  unprofiled runs.
- **Report the conditions:** CPU model, core count, OS, thread mode (`RAYON_NUM_THREADS` and ORT's
  `intra_op_num_threads`), `TURBONNX_ISA` if set, ORT version, the commit of each binary, the
  load average before and after, and how many rounds and runs each median covers.
- **Show losses too.** If one model gets faster and another slower, say both.
- **Check bits.** If the change should not alter results, show that outputs are byte-identical
  (for example with `turbonnx run` before and after). If it does alter them, say why and show the
  real-model gate still passes.
- **Check memory** if the change touches allocation: `turbonnx bench --json` reports
  `load_max_rss_bytes` and `max_rss_bytes` (`null` where the OS gives none);
  `o2_compare.py --rss-variants` compares builds.

A new bench report goes in `docs/bench/`, with the tool's generated tables kept verbatim.

## Commit messages

The history uses short [Conventional Commits](https://www.conventionalcommits.org/) subjects:

```
<type>(<scope>): <what changed, lower case, no trailing period>
```

- **Types** used: `feat`, `fix`, `perf`, `refactor`, `test`, `docs`, `style`, `chore`, `ci`.
- **Scopes** name the area, usually a crate or tool: `onnx`, `cpu`, `llm`, `core`, `cli`,
  `fetch`, `tokenizer`, `template`, `tools`, `bench`. The scope is optional.
- **The body** says why, and for `perf` and `fix` what was measured or which guard test now
  covers it.

Examples from the log:

```
perf(cpu): SDOT int8 GEMM on MLAS's N1 blocking with its own packed-B
fix(tools): o2_compare names the measured commit once
test(onnx): guard A's int8 packing against the tensor cap on its own
```

## Pull requests

- Branch from `main` (or from the milestone branch you build on) and keep one logical change
  per pull request.
- Fill in the [pull request template](.github/pull_request_template.md). In short:
  - [ ] `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test` pass;
  - [ ] a test covers the change, and fails without it;
  - [ ] tier 2 or tier 3 tests were run if the change touches ops, kernels, the session or the
    LLM path (say which);
  - [ ] performance claims follow [Performance changes](#performance-changes);
  - [ ] docs and CHANGELOG are updated;
  - [ ] ported code has its header and a NOTICE entry.
- CI must be green before review.

## Releases

- Each crate's `LICENSE-MIT` and `LICENSE-APACHE` is a git symlink to the file at the repository
  root. A checkout on Windows without symlink support turns them into small text files holding
  the target path, and `cargo publish` from there would ship those stubs as the licence. Package
  and publish from a Linux or macOS checkout, and check that the licence files inside the
  packaged `.crate` hold the full text.
