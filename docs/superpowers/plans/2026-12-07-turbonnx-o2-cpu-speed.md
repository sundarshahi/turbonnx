# turbonnx O2: ONNX CPU speed and memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for
> tracking.

**Goal:** Bring the user's 10 ONNX models to at most 1.10× ONNX Runtime 1.32's median latency, at 1 thread and
at default threads, on the M2 Pro. Peak memory must be at most 1.2× ORT's net RSS. Every M1 correctness bar
still holds.

**Architecture:**
- The general ndarray op code stays as the fallback. Hot ops get fast paths over contiguous slices, and those
  kernels live in `turbonnx-cpu`.
- The executor hands an op an owned input when the op is that value's last use. That enables in-place work.
- An optimiser runs at session load and fuses the patterns ORT fuses.
- The int8 GEMM and the depthwise conv are new NEON kernels with run-time ISA dispatch.

**Tech Stack:** Rust 2024 (1.98, MSRV 1.89), `core::arch::aarch64` intrinsics, rayon, the `gemm` crate (f32),
prost (with `bytes`), rustix (mmap/madvise/getrusage). Oracle: `tools/.venv` with onnxruntime 1.32.0.

**Spec:** `docs/superpowers/specs/2026-12-07-o2-cpu-speed-design.md`. Baseline measurements:
`docs/superpowers/specs/2026-12-07-o2-recon.md`. The recon has the per-op tables and ORT's fusion list, and
each task's targets come from it.

## Global Constraints

- **Location.** Home is `<repo>`, on branch `o2-cpu-speed`. Never create anything under
  `the editor's open projects folder`.
- **Fixtures.** They live in `$TURBONNX_FIXTURES`, which defaults to `~/.turbonnx/fixtures`. They are
  read-only. Never download models.
- **Build.** No C/C++ at build time. Check with `cargo tree -e normal,build,dev --target all`, which must show no
  cc, cmake or bindgen.
- **Licence.** `MIT OR Apache-2.0`.
  - A file that ports ORT/MLAS logic starts with:
    `// Ported from onnxruntime v1.32.0 <path>. Copyright (c) Microsoft Corporation. Licensed under the MIT License.`
  - NOTICE stays accurate.
- **Reference source.** `<onnxruntime-src>/v1.32.0` is read-only: read it, never build it.
- **Oracle.** `tools/.venv/bin/python -I` with onnxruntime 1.32.0, CPUExecutionProvider.
- **Correctness bars (unchanged from M1):**

  | check | bar |
  |---|---|
  | node tests | rtol 1e-3, atol 1e-5 |
  | f32 real models | rtol 1e-3, atol 1e-4 |
  | `rfdetr_nano_int8`, `stt_int8` | rtol 1e-2, atol 1e-2 |
  | integer and bool outputs | exact |

  `cargo test -p turbonnx-onnx --release --test real_models -- --ignored` (`real_models_match_ort`) and the node
  tests stay green after EVERY task.
- **Thread invariance.** Every parallel split is over independent outputs, never inside one reduction. A
  result is bit-identical at `RAYON_NUM_THREADS=1` and `=8`.
- **Fast-path safety.** Every fast path accepts a subset of shapes and layouts and falls back to the existing
  general code for everything else. Bad input never panics: it is `Err` or the fallback.
- **SIMD.** Use `core::arch` intrinsics behind `std::arch::is_aarch64_feature_detected!`, and keep a portable
  scalar path that compiles and is tested on every target.
- **Speed targets** come from `turbonnx bench --profile` (Task 1). Each task reports before/after for the models
  it targets, from that harness, in its report.
- **Commits.** Plain conventional commits. No `Co-Authored-By` or any AI-attribution trailer. Never push, tag or
  add a remote.
- **Commands.** Use absolute paths, `git -C` and `cargo --manifest-path`. Never `cd X &&`. Do not run heavy torch
  or ORT jobs at the same time as a timed turbonnx run.

## Review Focus

1. **A near-miss fusion pattern.** Examples: a Conv whose output also feeds another node; an Add whose other
   operand is not the conv's shape; a GELU whose constants differ; a fused value that is a graph output. These
   must not fuse, and the output must be unchanged. Tests go in Task 5 and Task 6.
2. **Thread count changes an answer.** The same model at 1 thread and 8 threads must give bit-identical
   outputs. Each kernel task tests its own kernel, and Task 9 checks all 10 models.
3. **Odd shapes reach a fast path.** Zero-size tensors, rank-0 tensors, size-1 dims in the middle of a
   broadcast, k not a multiple of the tile, and huge k for int8 must use the fallback or give a correct
   result, never a panic. Tests go in Task 3, Task 4 and Task 7.
4. **A model file that names turbonnx's internal fused ops** (domain `turbonnx.internal`) must be refused with
   `Unsupported`. A model must never be able to call internal kernels directly. The test goes in Task 5.
5. **A CPU without dotprod or i8mm.** The forced-scalar path must give the same integers. The test goes in
   Task 4.

---

### Task 1: Per-op profiler, ORT comparison and peak-memory measurement

**Files:**
- Modify: `crates/turbonnx-onnx/src/session.rs` (add `run_profiled`)
- Modify: `crates/turbonnx-cli/src/bench.rs`, `crates/turbonnx-cli/src/main.rs` (`--profile`, `--inputs`, RSS)
- Create: `tools/o2_compare.py`
- Test: `crates/turbonnx-onnx/tests/profile.rs`, `crates/turbonnx-cli/tests/cli.rs`

**Interfaces:**
- Produces:
  - `pub struct NodeTiming { pub op_type: String, pub node_name: String, pub nanos: u64 }`
  - `Session::run_profiled(&self, inputs: Vec<(String, Tensor)>) -> Result<(Vec<(String, Tensor)>, Vec<NodeTiming>)>`.
    It gives the same outputs as `run`, with one timing per executed node in execution order.
  - CLI: `turbonnx bench <model> [--dims …] [--inputs <test_data_set dir>] [--profile] [--json]`.
    - `--inputs` feeds the fixture's `input_*.pb` instead of noise.
    - `--profile` adds the per-op-type table: op, nodes, median total ms, % of the run.
    - `--json` includes `max_rss_bytes` (getrusage via rustix) and `load_max_rss_bytes` (sampled right after
      `Session::new`).
  - `tools/o2_compare.py [--models a,b] [--threads 1|default|both] [--gate 1.10] [--out docs/bench/o2-compare.md]`:
    - Runs `turbonnx bench --profile --json --inputs` and ORT with `enable_profiling` on the same input.
    - Writes the per-model and per-op tables. Map ORT's fused ops back to the original op names exactly as the
      recon's Method section does.
    - Writes the RSS table: ORT RSS minus a Python baseline, measured in the same way.
    - Exits 1 when any model's median ratio exceeds `--gate`.

- [ ] **Step 1: Failing tests.**
  - `profile_has_one_timing_per_node`: build a 3-node model (Add, Relu, Mul), run `run_profiled`, and assert 3
    timings with op types `["Add","Relu","Mul"]` and outputs equal to `run`'s.
  - In cli.rs, `bench_profile_json_has_op_table_and_rss`: run `turbonnx bench <tiny model> --profile --json`.
    The JSON must have a `profile` array of `{op_type, nodes, median_ms, percent}`, and `max_rss_bytes > 0`.
  - `bench_inputs_dir_feeds_fixture_tensors`: given a dir holding one `input_0.pb`, the bench uses it. Assert
    the JSON echoes `"inputs": "fixture"`.
- [ ] **Step 2:** Run `cargo test --release -p turbonnx-onnx --test profile` and
  `cargo test --release -p turbonnx-cli --test cli bench_`. Expected: FAIL.
- [ ] **Step 3:** Implement. `run` and `run_profiled` share one loop; timing is an `Option<&mut Vec<NodeTiming>>`
  so `run` pays nothing.
- [ ] **Step 4:** Run the tests. Expected: PASS.
- [ ] **Step 5:**
  - Run `tools/.venv/bin/python -I tools/o2_compare.py --threads both --out docs/bench/o2-baseline.md` on all 10
    models.
  - Check that its totals are within ±20% of the recon's table, and note the machine load.
  - Commit `feat(bench): per-op profile, fixture inputs, peak RSS and an ORT comparison script`.

### Task 2: Ownership-aware executor, zero-copy shape ops, and load memory

**Files:**
- Modify: `crates/turbonnx-onnx/src/session.rs`, `src/ops/mod.rs`, `src/ops/shape.rs`, `src/ops/matmul.rs`,
  `src/onnx.rs`, `src/tensor.rs`, `build.rs` (prost `bytes`), `Cargo.toml` (rustix `mm`)
- Test: `crates/turbonnx-onnx/tests/ownership.rs`

**Interfaces:**
- Consumes: Task 1's profiler and the `--json` RSS fields.
- Produces:
  - `pub fn run_op(node: &Node, inputs: Vec<Option<Cow<'_, Tensor>>>) -> Result<Vec<Tensor>>` replaces the `&[Option<&Tensor>]` form.
    - `Cow::Owned` means this node is the value's last consumer and the value is neither an initializer nor
      a graph output. The executor passes it owned only when the node lists that input name exactly once.
    - Every existing op keeps working through `.as_ref()`. Ops that can reuse a buffer take it with
      `into_owned()`.
  - `pub(crate) struct NodeCache` is per-node data prepared once in `Session::new`. It starts empty here, and
    Tasks 4 and 8 add fields. `Node` gains `cache: &'a NodeCache`.
  - Identity, Reshape, Flatten, Squeeze and Unsqueeze on an owned, standard-layout input do no element copy.
  - Transpose returns a standard-layout array; its consumer never copies it again.
  - MatMul and Gemm never copy an initializer operand per call.
  - Load:
    - `load_model` maps the file with rustix mmap, and prost decodes with `bytes` fields that borrow from the
      mapping.
    - `Session::new` decodes initializers one at a time and releases each decoded range's pages from RSS with
      `madvise(DONTNEED)`.
    - Load-time peak must be ≤ 1.3× the weight bytes + 30 MiB, measured with `turbonnx bench --json`
      `load_max_rss_bytes`.
    - External-data models keep working, with the M1 path-safety checks unchanged.

- [ ] **Step 1: Failing tests.**
  - `identity_and_reshape_reuse_the_buffer`: run a model `X → Identity → Reshape → Relu → Y` and check, with a
    test-only counter `ops::copied_elements()`, that the Identity and Reshape nodes copied 0 elements.
  - `shared_value_is_not_moved`: a value consumed by two nodes is passed borrowed to the first and owned only
    to the last. Both outputs must be correct.
  - `initializer_and_graph_output_never_owned`.
  - `same_input_twice_is_borrowed`: `Add(X, X)` must give 2·X.
  - `load_peak_rss_is_near_weight_size`: `#[ignore]`, needs fixtures. Load AuraFace and STT in a child process.
    `load_max_rss_bytes` must be ≤ 1.3 × weights + 30 MiB.
- [ ] **Step 2:** Run `cargo test --release -p turbonnx-onnx --test ownership -- --include-ignored`. Expected:
  FAIL.
- [ ] **Step 3:** Implement. Extend `compute_drop_plan` into a last-use plan: for each node position, which
  input names it may take owned.
- [ ] **Step 4:** Run the tests above, plus `real_models_match_ort` and the node tests. Expected: PASS.
- [ ] **Step 5:**
  - Run `tools/o2_compare.py --threads 1` on PP-OCRv6 det, PP-OCRv5 det, AuraFace and STT.
  - Report Identity/Reshape ms and the load and run RSS before and after.
  - Commit `perf(onnx): move last-use values into ops; zero-copy shape ops; load without extra weight copies`.

### Task 3: Elementwise kernels (binary with broadcast patterns, unary), threaded and in place

**Files:**
- Create: `crates/turbonnx-cpu/src/elementwise.rs`
- Modify: `crates/turbonnx-cpu/src/lib.rs`, `crates/turbonnx-onnx/src/ops/elementwise.rs`,
  `crates/turbonnx-onnx/Cargo.toml` (depends on turbonnx-cpu and rayon)
- Test: `crates/turbonnx-cpu/tests/elementwise.rs`, `crates/turbonnx-onnx/tests/elementwise_fast.rs`

**Interfaces:**
- Consumes: Task 2's owned inputs. A binary op writes into the owned operand's buffer when that operand's
  shape equals the output shape.
- Produces:
  - `pub enum BinOp { Add, Sub, Mul, Div, Pow, Max, Min, PRelu }`
  - `pub enum Broadcast { Same, ScalarA, ScalarB, Runs { outer: usize, mid: usize, inner: usize, a_on: [bool; 3], b_on: [bool; 3] } }`
  - `pub fn classify_broadcast(a: &[usize], b: &[usize], out: &[usize]) -> Option<Broadcast>`.
    - `Runs` covers every case where each operand's shape, after the dims are merged, is one of (outer, mid,
      inner) with each dim either full or 1. This includes per-channel NCHW and per-row cases.
    - `None` means use the general path.
  - `pub fn binary_f32(op: BinOp, a: &[f32], b: &[f32], bc: &Broadcast, out: &mut [f32])`
  - `pub fn binary_f32_in_place(op: BinOp, a_out: &mut [f32], b: &[f32], bc: &Broadcast, a_is_lhs: bool)`
  - `pub enum UnaryOp { Relu, Sigmoid, HardSigmoid { alpha: f32, beta: f32 }, HardSwish, Clip { min: f32, max: f32 }, Sqrt, Exp, Neg, Abs, Erf, Tanh }`
  - `pub fn unary_f32_in_place(op: UnaryOp, x: &mut [f32])`
  - Results are **bit-identical** to the existing ndarray path for every op, including Pow's current semantics
    and PRelu's slope broadcast. The kernel applies the same f32 operation per element. Use rayon chunks at
    ≥ 64 Ki elements.

- [ ] **Step 1: Failing tests.**
  - `fast_binary_is_bit_identical_to_general`:
    - Use a seeded random sweep: 2,000 cases over ranks 0–5, dims 0–7, every `BinOp`, and both operand orders.
      Include size-1 dims in the middle, a rank-0 scalar, and a zero-size output.
    - Compare the ONNX op's output, by `to_bits`, with the current general implementation, kept as
      `general_binary` in a `#[cfg(test)]` or test-helper module.
    - NaN and inf inputs must be included.
  - `fast_unary_is_bit_identical`: the same comparison for each `UnaryOp`, on 10,000 values including NaN, ±inf,
    ±0 and subnormals.
  - `threads_do_not_change_bits`: a 1 Mi-element per-channel Mul at a 1-thread rayon pool vs an 8-thread pool.
  - `classify_falls_back_on_unmergeable`: shapes `[2,3,4]` and `[2,1,4]` with a `[1,3,1]`-style interleave that
    needs more than 3 runs give `None`, and the op still works.
- [ ] **Step 2:** Run `cargo test --release -p turbonnx-cpu --test elementwise` and
  `cargo test --release -p turbonnx-onnx --test elementwise_fast`. Expected: FAIL.
- [ ] **Step 3:** Implement. Ops whose output dtype is not f32 keep the general path. Per-channel runs loop
  `inner` contiguously with the other operand's value hoisted.
- [ ] **Step 4:** Run those tests, plus `real_models_match_ort` and the node tests. Expected: PASS.
- [ ] **Step 5:**
  - Run `tools/o2_compare.py --threads both` on all 10 models.
  - Target: Add, Mul, Div, Sub, Pow, PRelu and Sigmoid each ≤ 1.5× ORT's per-op ms on every model.
  - Report the per-op table.
  - Commit `perf(cpu): broadcast-pattern elementwise kernels, threaded and in place`.

### Task 4: Int8 GEMM (NEON SDOT / I8MM, threaded) for MatMulInteger and ConvInteger

**Files:**
- Create: `crates/turbonnx-cpu/src/qgemm.rs`, `crates/turbonnx-cpu/src/qgemm/{scalar,dotprod,i8mm}.rs`
- Modify: `crates/turbonnx-onnx/src/ops/quant.rs`, `src/ops/conv/conv_integer.rs`, `src/session.rs` (`NodeCache`)
- Test: `crates/turbonnx-cpu/tests/qgemm.rs`

**Interfaces:**
- Consumes: `NodeCache` (Task 2).
- Produces:
  - `pub enum QA<'a> { U8(&'a [u8]), I8(&'a [i8]) }`
  - `pub enum Isa { Scalar, Dotprod, I8mm }`
  - `pub fn best_isa() -> Isa`
  - `pub struct PackedB` (opaque; `k`, `n`, signedness)
  - `pub fn pack_b(b: QA, k: usize, n: usize) -> PackedB`
  - `pub fn qgemm(isa: Isa, m: usize, a: QA, a_zero: i32, b: &PackedB, b_zero: &[i32] /* len 1 or n */, out: &mut [i32])`
  - Semantics: `out[i][j] = Σ_k (a[i][k] − a_zero)·(b[k][j] − b_zero[j])` in wrapping i32. Wrapping addition is
    associative, so every ISA path and every thread split must equal the scalar reference **exactly**.
  - `NodeCache.packed_b: Option<PackedB>`: built in `Session::new` when MatMulInteger's B or ConvInteger's W is
    an initializer.
  - ConvInteger uses the reused `im2col_into` buffer instead of allocating per group.

- [ ] **Step 1: Failing tests.**
  - `qgemm_matches_reference_on_every_isa`:
    - A seeded sweep over m ∈ {1,2,7,16,149}, k ∈ {1,3,17,64,384,1023,4096}, n ∈ {1,5,16,33,1024}, every
      (A, B) signedness pair, scalar and per-column `b_zero`, and zero points at their extremes.
    - Every ISA the host supports must equal the in-test naive triple loop exactly.
    - Skip an ISA only when it is not detected, and print which ones were skipped.
  - `qgemm_threads_do_not_change_result`: 1-thread vs 8-thread rayon pools.
  - `qgemm_extreme_k_does_not_panic`: k = 2^20 with all-255 inputs. The result must equal the wrapping
    reference.
  - Existing MatMulInteger and ConvInteger node tests, plus the int8 `check_int_nodes` per-node exact check in
    `real_models.rs`.
- [ ] **Step 2:** Run `cargo test --release -p turbonnx-cpu --test qgemm`. Expected: FAIL.
- [ ] **Step 3:** Implement.
  - Tile and pack B once, and pack A per call.
  - Run time picks I8MM `usmmla`/`smmla`/`ummla` when available, else `udot`/`sdot`, else scalar. Mixed signs
    are handled by sign-offset with an exact correction term.
  - Thread over the (m-tile, n-tile) grid.
  - Port from MLAS `qgemm_kernel_*` with the header, or write it fresh.
- [ ] **Step 4:** Run the tests, plus `real_models_match_ort` including the per-node int8 check. Expected: PASS.
- [ ] **Step 5:**
  - Run `tools/o2_compare.py --threads both --models rfdetr_nano_int8,stt_int8`.
  - Target: MatMulInteger ≥ 200 GOP/s at 1 thread on the STT shapes `[149,1024]×[1024,4096]`.
  - Report GOP/s per ISA.
  - Commit `perf(cpu): packed int8 GEMM with SDOT/I8MM for MatMulInteger and ConvInteger`.

### Task 5: Graph optimiser framework; constant folding, Identity removal, BatchNorm folding, FusedConv

**Files:**
- Create: `crates/turbonnx-onnx/src/optimize/{mod.rs,fold.rs,conv.rs}`, `crates/turbonnx-onnx/src/ops/fused_conv.rs`
- Modify: `src/session.rs` (call the optimiser before `topological_order`), `src/ops/mod.rs` (internal domain
  dispatch), `src/ops/conv/conv.rs` (epilogue hook)
- Test: `crates/turbonnx-onnx/tests/optimize.rs`

**Interfaces:**
- Produces:
  - `pub(crate) fn optimize(graph: &mut GraphProto, init: &mut HashMap<String, Tensor>, opset: i64) -> Result<OptStats>`.
    `OptStats` holds a count of rewrites per pass name.
  - `pub fn Session::opt_stats(&self) -> &OptStats` (`pub struct OptStats(pub BTreeMap<&'static str, usize>)`).
  - The internal domain is `"turbonnx.internal"`.
    - A node in that domain that comes from the model file is refused as
      `Unsupported("turbonnx.internal::<op> is internal")`. This check runs on the loaded file, before
      optimising.
  - `FusedConv` (internal op):
    - Its inputs are Conv's X, W and optional B, plus an optional residual `Z`.
    - Attributes: Conv's, plus `activation` ∈ {`Relu`, `Clip`, `HardSigmoid`, `HardSwish`, `Sigmoid`,
      `LeakyRelu`} with that activation's params.
    - Order: y = act(conv(x) + b + z), matching ORT's FusedConv.
  - Passes, each of which can be switched off by `TURBONNX_DISABLE_OPT=<pass>[,<pass>]|all`:
    - `const_fold`: a node with all-constant inputs runs once at load if its output is ≤ 64 MiB, and is skipped
      if it would be larger.
    - `identity`
    - `bn_into_conv`: only when the BN input is a Conv output with no other consumer, and the BN is in
      inference mode.
    - `conv_bias_add`: an Add whose other operand broadcasts as per-channel [C] / [1,C,1,1].
    - `conv_activation`
    - `conv_residual_add`: Z has exactly the conv output's shape.
  - A rewrite never fires when the intermediate value has another consumer or is a graph output.

- [ ] **Step 1: Failing tests.**
  - `fused_graph_matches_unfused`: for each pass, a small model (Conv, then BN, then Relu, then Add with a
    residual) at `TURBONNX_DISABLE_OPT=all` vs the default. The f32 bar is rtol 1e-5 / atol 1e-6, and the
    expected rewrite counts are asserted.
  - `near_miss_patterns_do_not_fuse`: the conv output has a second consumer; the Add operand is `[C,1]`, which
    is not per-channel; BN is in training mode; the Relu output is a graph output. Each gives a rewrite count
    of 0 and the same outputs.
  - `internal_domain_in_file_is_refused`
  - `const_fold_respects_size_cap`
- [ ] **Step 2:** Run `cargo test --release -p turbonnx-onnx --test optimize`. Expected: FAIL.
- [ ] **Step 3:** Implement. FusedConv runs the existing conv path and applies the epilogue per output tile
  while the tile is still in cache.
- [ ] **Step 4:** Run the tests, plus `real_models_match_ort` and the node tests. Expected: PASS.
- [ ] **Step 5:**
  - Run `tools/o2_compare.py --threads both`.
  - Report each model's node count before and after, next to the recon's "ORT graph rewrites" table, and the
    Conv ms.
  - Commit `perf(onnx): load-time optimiser with constant folding, BN folding and fused conv epilogues`.

### Task 6: Transformer and dynamic-int8 fusions: GELU, QuickGelu, LayerNorm, DynamicQuantizeMatMul

**Files:**
- Create: `crates/turbonnx-onnx/src/optimize/{gelu.rs,layer_norm.rs,dq_matmul.rs}`, `src/ops/fused.rs`
- Modify: `crates/turbonnx-cpu/src/lib.rs` (reuse `gelu_erf` and `layer_norm`; add `dynamic_quantize_u8`)
- Test: `crates/turbonnx-onnx/tests/optimize_transformer.rs`

**Interfaces:**
- Consumes:
  - `optimize`'s pass registry and the internal domain (Task 5).
  - `qgemm` and `PackedB` (Task 4).
  - `unary_f32_in_place` (Task 3).
- Produces these internal ops and passes. Every pass name can be switched off as in Task 5.
  - **`Gelu` (pass `gelu`).** It matches ORT's `GeluFusion` patterns: `x·0.5·(1+erf(x/√2))` in its operand
    orders, with constants checked to f32 equality against 0.5, 1.0 and √2 (or 1/√2 via Mul).
  - **`QuickGelu` (pass `quick_gelu`).** It matches `x·sigmoid(x)` where both uses are the same value.
  - **`LayerNormalization` (pass `layer_norm`).** It matches the decomposed form
    ReduceMean → Sub → Pow(2) → ReduceMean → Add(eps) → Sqrt → Div → Mul(γ) → Add(β) over the last axis. This
    is ORT's `LayerNormFusion`. It is emitted as a standard ONNX `LayerNormalization` node.
  - **`DynamicQuantizeMatMul` (pass `dq_matmul`).**
    - It matches DynamicQuantizeLinear(x) → MatMulInteger(q, B_init, zp_x, zp_B?) → Cast(to f32) →
      Mul(·, scale_x·scale_B), with an optional bias Add.
    - The fused op quantises x exactly as today's DynamicQuantizeLinear does, so it is bit-identical to the
      unfused DQL output. It runs `qgemm` on the cached `PackedB`, then scales in f32.
    - The scale multiply must equal the unfused graph's rounding. If the unfused graph computes
      `(scale_x*scale_B)` in a separate Mul node, the fused op computes that product first.

- [ ] **Step 1: Failing tests.**
  - `fusion_matches_unfused` for each of the 4 passes, on small models. GELU, QuickGelu and DQ-MatMul are
    bit-identical, or within 1 ulp if the fused path reorders a single multiply. LayerNorm is within rtol 1e-5.
  - `near_miss_gelu_constant_does_not_fuse`: a GELU built with 0.5001.
  - `layer_norm_wrong_axis_does_not_fuse`
  - `dq_matmul_with_non_initializer_b_does_not_fuse`
- [ ] **Step 2:** Run `cargo test --release -p turbonnx-onnx --test optimize_transformer`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests, plus `real_models_match_ort` including the int8 per-node check, with the
  per-node check run with the fusions disabled. Expected: PASS.
- [ ] **Step 5:**
  - Run `tools/o2_compare.py --threads both` on RF-DETR ×2, PP-OCRv6 det, PP-OCRv5 rec and STT.
  - Report node counts against ORT's, and the time per op.
  - Commit `perf(onnx): fuse GELU, QuickGelu, decomposed LayerNorm and dynamic-int8 MatMul`.

### Task 7: Direct depthwise conv and 2-D pooling kernels

**Files:**
- Create: `crates/turbonnx-cpu/src/conv2d.rs`, `crates/turbonnx-cpu/src/pool2d.rs`
- Modify: `crates/turbonnx-onnx/src/ops/conv/conv.rs`, `src/ops/fused_conv.rs`, `src/ops/conv/pool.rs`
- Test: `crates/turbonnx-cpu/tests/conv2d.rs`, `crates/turbonnx-onnx/tests/conv_fast.rs`

**Interfaces:**
- Consumes: the FusedConv epilogue description (Task 5).
- Produces:
  - `pub struct Conv2dGeom { pub n: usize, pub c: usize, pub h: usize, pub w: usize, pub kh: usize, pub kw: usize, pub sh: usize, pub sw: usize, pub dh: usize, pub dw: usize, pub pad_top: isize, pub pad_left: isize, pub oh: usize, pub ow: usize }`
  - `pub enum Epilogue { None, Relu, Clip(f32, f32), HardSigmoid(f32, f32), HardSwish, Sigmoid, LeakyRelu(f32) }`
  - `pub fn depthwise_conv2d_f32(x: &[f32], w: &[f32], bias: Option<&[f32]>, z: Option<&[f32]>, g: &Conv2dGeom, ep: Epilogue, out: &mut [f32])`.
    It is used when group == C_in == C_out (multiplier 1), the conv is 2-D, and the layout is NCHW. It is
    threaded over (n, c).
  - `pub fn max_pool2d_f32(x: &[f32], g: &Conv2dGeom, out: &mut [f32])` keeps M1's NaN rule exactly.
  - `pub fn avg_pool2d_f32(x: &[f32], g: &Conv2dGeom, count_include_pad: bool, out: &mut [f32])`
  - Each accumulates in a fixed per-output order, so it is thread-invariant.
  - `max_pool2d_f32` is bit-identical to the general pool. Depthwise and avg-pool results stay within the
    node-test bar against the general path.

- [ ] **Step 1: Failing tests.**
  - `depthwise_matches_general_conv`: a seeded sweep over k ∈ {1,3,5,9}, stride {1,2}, dilation {1,2}, explicit
    pads and SAME_UPPER/LOWER, C ∈ {1,4,17,256}, and spatial sizes {1,7,33}, against the existing im2col conv,
    at rtol 1e-5 / atol 1e-6. Cover every `Epilogue` and a residual `z`.
  - `max_pool_bit_identical_with_nan`
  - `avg_pool_matches_general`
  - `depthwise_multiplier_2_falls_back`
  - `threads_do_not_change_bits`
- [ ] **Step 2:** Run `cargo test --release -p turbonnx-cpu --test conv2d` and
  `cargo test --release -p turbonnx-onnx --test conv_fast`. Expected: FAIL.
- [ ] **Step 3:** Implement. Use row-wise NEON over `ow` with the kernel taps unrolled for 3×3 and 5×5, and a
  general tap loop otherwise. Pad handling clamps the kernel window per row, so there are no per-tap bounds
  branches in the interior.
- [ ] **Step 4:** Run the tests, plus `real_models_match_ort` and the node tests. Expected: PASS.
- [ ] **Step 5:**
  - Run `tools/o2_compare.py --threads both` on YuNet, PP-OCRv6 det, PP-OCRv5 det/rec and MiniFASNet.
  - Target: the depthwise ms is ≤ 1.2× ORT's depthwise split from the recon, and MaxPool is ≤ 1.5× ORT.
  - Commit `perf(cpu): direct depthwise conv and 2-D pooling kernels`.

### Task 8: Remaining kernels and f32 GEMM path: Softmax, LayerNorm, Erf, Resize, GridSample, ReduceMean, MatMul/Gemm

**Files:**
- Modify: `crates/turbonnx-onnx/src/ops/{softmax.rs,layer_norm.rs,erf.rs,reduce.rs,matmul.rs}`,
  `src/ops/resize/{mod.rs,linear.rs,nearest.rs,grid_sample.rs}`, `src/ops/conv/conv.rs` (grouped-conv threading),
  `crates/turbonnx-cpu/src/lib.rs`
- Test: `crates/turbonnx-onnx/tests/kernels_fast.rs`

**Interfaces:**
- Consumes:
  - `turbonnx_cpu::matmul_f32`. It is L1's routine, which already has a bit-identical parallel m=1 path.
  - `NodeCache` (Task 2).
  - The owned inputs.
- Produces:
  - Softmax, LayerNormalization, ReduceMean, Resize (2-D NCHW linear and nearest) and GridSample are threaded
    over independent rows, channels or output pixels, with no input copy.
    - Each keeps its per-output arithmetic order, so it stays bit-identical to the current implementation.
    - A vectorised reduction that changes the order is allowed only if the node tests and real models still
      pass. The report must name which ops changed bits.
  - Erf and Gelu: a vectorised polynomial, the same MLAS polynomial evaluated per lane. Any bit change is
    stated in the report.
  - MatMul and Gemm:
    - Gemm with m = 1 and a constant B goes through `matmul_f32`'s GEMV path with no operand copy. Target: the
      AuraFace Gemm is ≤ 2 ms.
    - A batched MatMul is threaded over the batch when the batch ≥ the thread count.
    - `NodeCache` keeps a contiguous, already-transposed B for Gemm `transB=1` with a constant B, so no
      per-call transpose or copy happens.
  - A grouped Conv with group > 1 that is not depthwise is threaded over groups.

- [ ] **Step 1: Failing tests.**
  - `fast_kernels_match_previous`: for each op, a seeded shape sweep. Compare with the previous
    implementation, kept as a test helper, by `to_bits` where the order is unchanged, else at rtol 1e-6.
  - `threads_do_not_change_bits` for each op.
  - `gemm_m1_has_no_operand_copy`: Task 2's copied-elements counter reads 0 for a Gemm with m = 1 and a constant
    B.
- [ ] **Step 2:** Run `cargo test --release -p turbonnx-onnx --test kernels_fast`. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run the tests, plus `real_models_match_ort` and the node tests. Expected: PASS.
- [ ] **Step 5:**
  - Run `tools/o2_compare.py --threads both` on all 10 models.
  - Commit `perf(onnx): threaded softmax, layer norm, reduce, resize, grid sample; copy-free f32 matmul and gemm`.

### Task 9: Acceptance: speed and memory gates, thread invariance, docs, 0.3.0

**Files:**
- Create: `docs/bench/o2.md`
- Modify: `README.md`, `CHANGELOG.md`, all crate `Cargo.toml` (version `0.3.0`), `docs/bench/m1.md` (a note
  pointing to o2.md), `NOTICE` (if any MLAS port)
- Test: `crates/turbonnx-onnx/tests/real_models.rs` (adds `real_models_thread_invariant`)

**Interfaces:**
- Consumes: everything above.

- [ ] **Step 1: Failing test.**
  - `real_models_thread_invariant` (`#[ignore]`, needs fixtures): run each of the 10 models in child processes
    at `RAYON_NUM_THREADS=1` and `=8`.
  - Assert every output is bit-identical.
- [ ] **Step 2:** Run `cargo test --release -p turbonnx-onnx --test real_models -- --ignored`. Expected:
  PASS for parity. The new test may fail; if it does, fix the op that differs in its owning module and add a
  unit test there.
- [ ] **Step 3: Measure.**
  - Run `tools/.venv/bin/python -I tools/o2_compare.py --threads both --gate 1.10 --out docs/bench/o2.md` with
    the machine as idle as possible. Record uptime, and take the median of ≥ 7 runs each side.
  - Add the RSS table: turbonnx load and run vs ORT net, with the bar ≤ 1.2×.
  - For any model over a bar, `docs/bench/o2.md` names it, gives its top-3 remaining per-op gaps, and names the
    kernel that would close each one. The bar is never loosened.
- [ ] **Step 4:**
  - README: a "Speed and memory" section. Its numbers come from o2.md only.
  - CHANGELOG `0.3.0`, and the version bump everywhere: crates, `--version`, User-Agent.
  - Run `cargo fmt --all --check`, `cargo clippy --workspace --all-targets --release -- -D warnings` and
    `cargo test --workspace --release`. All must be green.
  - Run the no-C `cargo tree` check.
- [ ] **Step 5:** Commit `docs: O2 speed and memory results against ONNX Runtime 1.32; 0.3.0`. Do not tag; tagging
  is the user's call.
