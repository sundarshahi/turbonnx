# turbonnx G2: ORT parity on ARM, then faster: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for
> tracking.

**Goal:** Every G1 acceptance miss closes: all 10 models at ≤ 1.00× ONNX Runtime 1.32 in both passes in the
M2 1T, M2 default and N1-2T columns, E8 10/10, YuNet's load + 1 run ≤ 1.2× ORT net, and RSS after 10 runs
≤ load + 1 run + 1 MiB; then toward the 0.8× stretch. Correctness and invariance stay as they are; every
bit change is ledgered.

**Architecture:**
- Attack the measured gaps in gain-per-effort order (spec G2-R12): the DQL-guarded Softmax, run-scoped warm
  workers for small-node models, the conv column build, Erf, a correctly rounded exp, the int8 GEMM and
  ConvInteger, then memory and the small ops.
- Uncertain levers are measured attempts with a keep/revert bar written before the A/B.
- One harness (`tools/o2_compare.py`), extended once with a per-node table.

**Tech Stack:** Rust 2024 (MSRV 1.89), `core::arch::aarch64` intrinsics and `asm!`, rayon 1.12 / rayon-core
1.13, the `gemm` crate (unchanged role), Python oracle in `tools/.venv` (onnxruntime 1.32.0, onnx 1.23.2).

**Spec:** `docs/superpowers/specs/2026-12-13-g2-ort-parity-design.md` (rulings G2-R1…G2-R14). Evidence:
`docs/superpowers/specs/2026-12-13-g2-recon.md`. Baseline: `docs/bench/g1.md` and the recon's re-measure of
1fbf3b0.

## Global Constraints

- **Location.** Home is `<repo>` on branch `g2-ort-parity`, cut from main 1fbf3b0 (G1 merged, 0.4.0
  unreleased). Worktrees, if any, go in a worktrees folder outside the repo and outside the editor's open
  projects folder.
- **Fixtures.** `$TURBONNX_FIXTURES` (default `~/.turbonnx/fixtures`) is read-only. Never download models or
  anything else. The gate needs `TURBONNX_FIXTURES` exported explicitly.
- **Reference.** ONNX Runtime v1.32.0 source, read-only. **Oracle:** `tools/.venv/bin/python -I`,
  onnxruntime 1.32.0, `CPUExecutionProvider`.
- **Build.** Pure Rust: `cargo tree -e normal,build,dev --target all` shows no `cc`, `cmake` or `bindgen`. No
  `-C target-cpu`, no global `-C target-feature`, no rustflags; forced modes are `TURBONNX_ISA` on the same
  binary (G-R1). No new dependency.
- **Licence.** `MIT OR Apache-2.0`. A file that ports MLAS starts with
  `// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/<path>. Copyright (c) Microsoft Corporation. Licensed under the MIT License.`
  NOTICE stays accurate.
- **Correctness bars (unchanged, G1):**

  | check | bar |
  |---|---|
  | node tests | rtol 1e-3, atol 1e-5 |
  | f32 real models | rtol 1e-3, atol 1e-4 |
  | `rfdetr_nano_int8`, `stt_int8` | rtol 1e-2, atol 1e-2; every `int_nodes` output exact; RF-DETR int8 IoU floor as in `real_models.rs` |
  | `stt_int8` on aarch64 | every frame takes ORT's argmax except ORT's own thread-unstable frames (`STT_ORT_THREAD_UNSTABLE_FRAMES`: 47, 58), those only as near-ties; optimiser on and off (G2-R13 restated; Task 0 makes it a gate assertion) |
  | `stt_int8` elsewhere | G1's amended rule (≥ 0.99 overall, near-ties < 0.5 exempt, CTC edits ≤ exempt frames) |
  | integer and bool outputs | exact |

- **Bits.**
  - Every parallel split is over outputs: bit-identical at `RAYON_NUM_THREADS=1` and `=8`.
  - All 37 fixture outputs byte-identical under `TURBONNX_ISA` = `i8mm`, `dotprod`, `neon` and `scalar`.
  - int8 is exact wrapping i32.
  - **Any bit change is a ledger row** in `docs/bench/g2-bits.md` (spec "Bit-change tracking"), in the commit
    that makes it. A task marked **bits: same** proves it with the 37-output byte compare and a `to_bits`
    kernel test; a task marked **bits: may change** writes the row or states "bits unchanged".
- **DQL rule.** An f32 change upstream of a DynamicQuantizeLinear (`feeds_dynamic_quantize`) needs the STT
  and RF-DETR int8 bars with the optimiser on and off before it is kept.
- **Fast-path safety.** Every fast path takes a subset of inputs and falls back to the general code. Bad input
  gives `Err` or the fallback, never a panic. Buffers over 1 MiB use `try_reserve` (E7).
- **SIMD.** Only `isa.rs` detects features; every arm reads `turbonnx_cpu::isa::caps()`; every
  `#[target_feature]` names a feature in the level chain (the source-scan test enforces both).
- **Measurement (spec "Measurement protocol").**
  - Speed only from `tools/o2_compare.py` (totals unprofiled, interleaved) or the R-O6 A/B (BASE and HEAD
    binaries copied out, `cargo clean --release -p turbonnx-core -p turbonnx-cpu -p turbonnx-onnx -p
    turbonnx-llm -p turbonnx-cli` between builds, md5s recorded and different), 8 interleaved rounds.
  - **Load ≤ 3** (`--max-load 3 --max-wait 1800`); quote the 1-minute load beside every number; a figure
    over 3 does not count and is re-measured. Never run a timed measurement beside a build, a test suite or
    another heavy job. Runs over 10 minutes are detached: `nohup … ; echo exit=$? > <status file>`.
  - A measured attempt writes its keep/revert bar in its report **before** the A/B. Revert = restore the
    files from a copy taken before the attempt (md5-checked), not `git checkout`.
  - **No-op control** (B10) on every A/B that includes RTMPose or PP-OCRv5 det at ≥ 2 threads.
  - Each kept speed task ends with one full M2 column (`--threads 1,default`) to show no other model slowed by
    > 2% (or the no-op swing, if larger).
- **R-O5.** One shared `CARGO_TARGET_DIR=<repo>/target`. Disk floor: stop below 7 GiB free (`df -g /`). No
  extra target directories beyond `target/` (BASE binaries are copied out into `target/g2/`).
- **Abbreviations:**
  - `$M` = `--manifest-path <repo>/Cargo.toml`
  - `$PY` = `<repo>/tools/.venv/bin/python -I`
  - `$T` = `<repo>/tools`
  - `$TNX` = `<repo>/target/release/turbonnx`
  - `$BASE` = the BASE binary of the task's A/B, copied to `<repo>/target/g2/<task>/base`
- **Task gate (green after every task):**
  - `cargo fmt $M --all --check`
  - `cargo clippy $M --workspace --all-targets --release -- -D warnings`
  - `cargo clippy $M --workspace --all-targets --release --target x86_64-unknown-linux-gnu -- -D warnings`
  - `cargo clippy $M --workspace --all-targets --release --target aarch64-unknown-linux-gnu -- -D warnings`
    (both Linux clippies with the pinned toolchain that carries those std libraries first on `PATH`)
  - `cargo test $M --workspace --release --no-fail-fast`
  - `TURBONNX_ISA=dotprod cargo test $M --workspace --release --no-fail-fast`
  - `cargo test $M --release -p turbonnx-cli --features test-hooks`
  - `TURBONNX_FIXTURES=~/.turbonnx/fixtures cargo test $M --release -p turbonnx-onnx -- --ignored` (the gate:
    `real_models_match_ort`, `_optimiser_off`, `_prefer_speed`, `_thread_invariant`, `_isa_invariant`, the
    load-peak, arena, plateau and YuNet-pin guards)
  - `$PY $T/o2_compare.py --self-check`
- **Commits.** Plain conventional commits. No co-author or AI-attribution trailer of any kind. Never push, tag,
  merge or add a remote. Commands use absolute paths, `git -C` and `cargo --manifest-path`; never `cd X &&`.
  In zsh, cargo flags are written out in full.
- **Public repo.** In committed text use `<repo>`, `~/.turbonnx/home` and `~/.turbonnx/fixtures`; never a user
  name, an absolute home-directory path, a company or product name, or a private file.

## Review Focus

1. **A warm worker that outlives its run, or spins when it should not.** After `Session::run` returns (also
   on `Err` and on a panicking op), no warm job is alive. A run that overlaps another run, a run called from
   a pool worker, and any run at `RAYON_NUM_THREADS=1` start no warm jobs. A nested session run inside a
   kernel does not deadlock. Tests: Task 2 Step 1.
2. **A DQL-reaching node that silently takes the new arithmetic.** An Erf or Softmax whose output reaches a
   DynamicQuantizeLinear (or the optimiser's DynamicQuantizeMatMul) through any chain, including through a
   node constant folding removed, keeps the guarded arithmetic. An Erf with one DQL reader and one plain
   reader counts as DQL-reaching. Tests: Task 4 Step 1 (and Task 1 Step 1 for the guarded Softmax's bits).
3. **Rows-in-lanes and the CR exponential at the edges.** Covers:
   - row lengths 1, 2, 3, 4, 5 and 4097, and row counts not a multiple of 4;
   - a row of all `-inf`, and NaN and `+inf` in a row;
   - inputs at −104, −87.33 (the f32 subnormal edge), −0 and +0, and the largest `x - max` that rounds to 1.

   Each gives the reference row's bits (Task 1) or the CR reference's (Task 5). Tests: Task 1 Step 1,
   Task 5 Step 1.
4. **The column build at the edges.** Covers:
   - negative head pads (SAME_LOWER), and pads larger than the kernel's reach;
   - a tile that starts or ends inside an output row;
   - stride 2 with an odd input width, and dilation 2;
   - `u8` columns with a non-zero pad value (ConvInteger).

   Each gives the generic walk's values exactly. Tests: Task 3 Step 1.
5. **The arena under change** (G1's Review Focus 3, re-armed for the learn heap, the plan in place and the
   workers' shared slots). Covers:
   - a new input shape, and a data-dependent size under the same input shape;
   - a run that fails mid-way;
   - a graph output that would stay in a carved range;
   - a feed whose buffer joins the free ranges while the caller still holds a clone of it;
   - concurrent and nested runs;
   - `TURBONNX_ARENA_BYTES=0`, and `Session::trim()` between runs;
   - a worker pool smaller than the plan's.

   Each gives plain allocation's bits and never a wrong-sized or shared buffer. Tests: Task 8 Step 1,
   Task 9 Step 1.
6. **Tile edges for the int8 write-back:** m from 1 to 17, n of 7, 8, 9, 15, 16 and 17, and k of 8, 9, 255,
   256 and 257. Each gives identical bits at 1 and 8 threads and at every level. Tests: Task 6 Step 1.

## File map

| file | change | task |
|---|---|---|
| `tools/o2_compare.py` | `--nodes N` per-node gap table | 0 |
| `crates/turbonnx-onnx/tests/real_models.rs` | STT bar on ORT-stable frames on aarch64 | 0 |
| `docs/bench/g2-bits.md` | new: the bits ledger | 0 (rows: any task) |
| `crates/turbonnx-cpu/src/softmax.rs` | rows-in-lanes guarded softmax; then the CR exp inside it | 1, 5 |
| `crates/turbonnx-onnx/src/ops/softmax.rs` | calls the new guarded kernel | 1 |
| `crates/turbonnx-onnx/src/session.rs` | warm workers in `run_unguarded`; `reaches_quantize` for Erf; feeds to the arena; shared slots for workers | 2, 4, 8, 9 |
| `crates/turbonnx-onnx/src/ops/conv/im2col.rs` | rank-1/2 column build | 3 |
| `crates/turbonnx-cpu/src/gather.rs` | new: stride-2 f32 gather (NEON, portable) | 3 |
| `crates/turbonnx-cpu/src/mlas_math.rs` | fused Erf (MLAS vector body), ILP for the guarded Erf | 4 |
| `crates/turbonnx-onnx/src/ops/elementwise.rs` | Erf picks its kernel by `reaches_quantize` | 4 |
| `crates/turbonnx-cpu/src/exp_cr.rs` | new: correctly rounded f32 exp, scalar and NEON f64×2 | 5 |
| `crates/turbonnx-cpu/src/qgemm/i8mm.rs`, `qgemm.rs` | register de-interleave, no scalar scatter | 6 |
| `crates/turbonnx-onnx/src/ops/conv/conv_integer.rs`, `optimize/` | ConvInteger on the int8 node path | 7 |
| `crates/turbonnx-cli/src/bench.rs` | the last run consumes the feed | 8 |
| `crates/turbonnx-onnx/src/ops/arena.rs` | learn heap with split and coalesce; feeds join the free ranges; plan in place; shared mode for workers | 8, 9 |
| `crates/turbonnx-onnx/src/ops/conv/conv.rs` | worker column buffers from the slots (fallback: budget per thread count) | 9 |
| `crates/turbonnx-cpu/src/pool2d.rs`, `elementwise.rs`, `ops/shape.rs`, LayerNorm kernel | MaxPool, HardSwish, Transpose, LayerNorm | 10 |
| `docs/bench/g2.md` | new: acceptance report | 11 |

---

### Task 0: Harness and guards: per-node table, STT bar on ORT-stable frames, bits ledger, BASE binary

**bits: same** (no product code).

**Files:**
- Modify: `tools/o2_compare.py` (`run_turbonnx`, `run_ort`, the report writer, `self_check`)
- Modify: `crates/turbonnx-onnx/tests/real_models.rs` (`check_ctc`, new test)
- Create: `docs/bench/g2-bits.md`
- Create: `tools/stt_ort_stability.py` (ORT's own thread-unstable STT frames)

**Interfaces:**
- Produces: `o2_compare.py --nodes N` (default 0 = off); `ops_per_run`'s sibling
  `nodes_per_run(events, warmup) -> list[dict[str, float]]` (node name → ms per timed run);
  `docs/bench/g2-bits.md` with its table header; `<repo>/target/g2/base-1fbf3b0/turbonnx` (md5 recorded in
  the commit body).

- [ ] **Step 1: Write the failing self-check and test.**
  - In `self_check()`: events with two timed runs where node `conv_a` has kernel events in both ORT runs,
    `conv_b` only in ORT and `conv_c` only in turbonnx's `node_profile`. Assert
    `nodes_per_run(events, 1) == [{"conv_a": …, "conv_b": …}, …]` and that the join lists `conv_b` under
    "unmatched ORT" and `conv_c` under "unmatched turbonnx" with their ms, and gap = tnx − ORT on `conv_a`.
  - In `real_models.rs`, a non-ignored test `ctc_excuses_only_ort_unstable_near_ties_on_aarch64`: `[1, 100, 3]`
    logits (one flip of 100 frames keeps the generic 0.99 floor) where frame 2 is a near-tie (ORT margin 0.2
    over our token) and the rest agree. Assert the flip is an `Err` when frame 2 is not listed (through
    `check_ctc` only on aarch64), `Ok` when it is listed, and that a flip by margin 2.0 is an `Err` either way.
- [ ] **Step 2: Run them, expect failures.** `$PY $T/o2_compare.py --self-check` fails on the missing
  function; `cargo test $M --release -p turbonnx-onnx --test real_models ctc_` fails on aarch64.
- [ ] **Step 3: Implement.**
  - `--nodes N`: the profiled turbonnx run already returns `node_profile`; `run_ort` keeps per-node medians
    beside the per-op ones (event name minus `_kernel_time`). The report adds, per model and mode,
    "#### Per node: <model>" with the N largest positive gaps: `| gap ms | node | op | tnx ms | ORT ms | weight
    shape, kernel, stride, group |` (shapes from the model's initializers and attributes, via `onnx`), plus
    two lines summing the unmatched nodes on each side.
  - `check_ctc`: on aarch64 (`cfg!(target_arch = "aarch64")`), a frame may differ from ORT only if it is in
    the data set's `STT_ORT_THREAD_UNSTABLE_FRAMES` (from `tools/stt_ort_stability.py`) and a near-tie; any
    other differing frame is an `Err` naming it, with no 0.99 floor. The report line names each excused
    frame. Other arches keep G1's rule (G2-R13, restated).
- [ ] **Step 4: Run them, expect PASS**, then the gate (STT must pass the restated G2-R13 bar: today it reads
  0.9933 on the Mac, frame 58 being one of ORT's own thread-unstable frames).
- [ ] **Step 5: The ledger.** Create `docs/bench/g2-bits.md`: a one-paragraph method (spec "Bit-change
  tracking"), then the table `| # | change | task, commit | fixture outputs moved (optimiser off / on) |
  correctness margin after |` with G1's six changes as rows G1-1 … G1-6, copied from `docs/bench/g1.md`
  "Bits", then an empty G2 section.
- [ ] **Step 6: The BASE binary.** Build HEAD (1fbf3b0 + this task's non-product changes), copy
  `target/release/turbonnx` to `<repo>/target/g2/base-1fbf3b0/turbonnx`, record its md5. This is every
  later task's G1 reference and the acceptance `base:` variant.
- [ ] **Step 7: Commit** `test: per-node ORT table, STT bar on ORT-stable frames, G2 bits ledger`.

---

### Task 1: The DQL-guarded Softmax, four rows per vector (G2-R5, step 1)

**bits: same** (each row's maximum, exponentials, left-to-right sum and divides are today's; proved by a
`to_bits` test and the 37-output compare).

**Files:**
- Modify: `crates/turbonnx-cpu/src/softmax.rs` (new guarded kernel), `crates/turbonnx-cpu/src/lib.rs` (export)
- Modify: `crates/turbonnx-onnx/src/ops/softmax.rs` (`softmax_rows_libm` calls the new kernel; today's row
  function moves to `turbonnx_cpu` as the reference)
- Test: `crates/turbonnx-cpu/tests/kernels.rs`

**Interfaces:**
- Produces: `turbonnx_cpu::softmax_rows_guarded_f32(x: &mut [f32], row_len: usize) -> Result<()>` and the
  reference `turbonnx_cpu::softmax_row_guarded_ref(row: &mut [f32])` (today's `softmax_row_f32`, moved).
  Task 5 swaps the exponential inside the first.

- [ ] **Step 1: Write the failing test** `guarded_softmax_rows_in_lanes_keep_bits`:
  - rows of lengths 1, 2, 3, 4, 5, 7, 8, 31, 300, 580, 1500 and 4097, row counts 1..=9;
  - seeded values in [−20, 20], plus a row of all `-inf`, a row with a NaN, a row with `+inf`, a row of
    huge negatives (−1e30) and a row with −0 and +0;
  - `softmax_rows_guarded_f32` equals `softmax_row_guarded_ref` applied row by row, by `to_bits`, at 1 and 4
    threads and at every available `TURBONNX_ISA` level.
- [ ] **Step 2: Run, expect FAIL** (`softmax_rows_guarded_f32` does not exist):
  `cargo test $M --release -p turbonnx-cpu --test kernels guarded_softmax_rows_in_lanes_keep_bits`.
- [ ] **Step 3: Implement.**
  - Rows are split across threads whole, never cut (the `par::rows` pattern the file already uses).
  - Groups of four whole rows: four columns at a time are loaded and transposed in registers (4×4), so lane
    `i` holds row `i`. Lane-wise maximum; `expf(x - max)` per value, libm as today; lane `i` adds
    row `i`'s exponentials left to right; then one vector divide per four outputs, transposed back.
  - Leftover rows (row count not a multiple of 4) run the reference row function.
  - NEON arm under `isa::caps()`, the portable arm is the reference loop.
- [ ] **Step 4: Run the test, the task gate and the 37-output byte compare against `$BASE`** (expect 0
  differing files; the STT bar, G2-R13).
- [ ] **Step 5: Keep bar (written in the report before measuring):** guarded Softmax node time at least 25%
  lower on RF-DETR int8 and STT at M2 1T (per-node table, against `$BASE`), and no model slower in the M2
  column. Recon §5 predicts about −45%.
- [ ] **Step 6: Measure.** `$PY $T/o2_compare.py --models rfdetr_nano_int8,stt_int8 --threads 1,default
  --nodes 10 --max-load 3 --max-wait 1800`, then `--isa dotprod --threads 2` on the same models, then the full
  M2 column.
- [ ] **Step 7: Commit** `perf(cpu): the guarded Softmax runs four rows per vector, same bits`.

---

### Task 2: Warm workers for the length of a lone run (G2-R3) — measured attempt

**bits: same** (no split changes; proved by the thread and ISA invariance guards and the 37-output compare).

**Files:**
- Modify: `crates/turbonnx-onnx/src/session.rs` (`run_unguarded`, near the hand-off at the `lone` check)
- Test: `crates/turbonnx-onnx/tests/threading.rs`

**Interfaces:**
- Produces: `#[doc(hidden)] pub fn warm_runs() -> u64` (runs that started warm workers) and
  `#[doc(hidden)] pub fn warm_jobs_live() -> usize` (warm jobs not yet returned), both in
  `turbonnx_onnx::__private` beside the existing hand-off counter.

- [ ] **Step 1: Write the failing tests** in `threading.rs`, each on a dedicated `ThreadPoolBuilder` pool of
  4 threads (`pool.install`) and on the global pool:
  - `warm_jobs_end_with_the_run`: run a small fixture-free model (the existing synthetic conv model the file
    uses) 20 times; after each `run` returns, `warm_jobs_live() == 0`, and `warm_runs()` grew by 20.
  - `warm_jobs_end_on_error_and_panic`: a run that returns `Err` (a missing input) and a run whose op panics
    (the existing panic-hook test model) both leave `warm_jobs_live() == 0`.
  - `no_warm_jobs_for_overlapping_or_single_thread_runs`: two threads calling `run` on one session in a
    barrier-synchronised loop add 0 to `warm_runs()` for the overlapping calls; a 1-thread pool adds 0; a run
    called from inside `pool.install(|| …)` adds 0.
  - `warm_runs_keep_bits`: outputs at 1 thread and 4 threads with warm workers, byte-equal.
- [ ] **Step 2: Run, expect FAIL** (`warm_runs` does not exist).
- [ ] **Step 3: Implement** in `session.rs`, inside the `lone && threads > 1 && not on a worker` branch:
  - an `Arc` holding `done: AtomicBool` and `finished: AtomicUsize`;
  - before `rayon::scope`, `rayon::spawn_broadcast` a job that, unless `done` is already set, loops
    `match rayon::yield_now() { Some(rayon::Yield::Executed) => {}, _ => std::hint::spin_loop() }` until
    `done`, then increments `finished`;
  - after the nodes finish (on every path out, via a drop guard), set `done`, then wait until
    `finished == rayon::current_num_threads()` by looping `rayon::yield_now()` (the run's own worker must
    execute its own broadcast job, or the wait never ends).
- [ ] **Step 4: Run the tests, expect PASS**; run the task gate.
- [ ] **Step 5: Keep bar, written in the report before the A/B:** MiniFASNet M2 default ≤ 1.00× ORT; RTMPose
  M2 default ≥ 15% faster than BASE beyond the no-op swing; E8 (default ≤ 1.05× 6T) on MiniFASNet, RTMPose,
  PP-OCRv5 det and rec; no model > 2% slower in M2 1T, N1-2T or M2 default.
- [ ] **Step 6: A/B.** R-O6 BASE/HEAD/no-op, 8 rounds, MiniFASNet, RTMPose, PP-OCRv5 det, PP-OCRv5 rec,
  RF-DETR int8, STT int8 at `RAYON_NUM_THREADS=2` and default, load ≤ 3; then `$PY $T/o2_compare.py --models
  minifasnet,rtmpose,ppocr_v5_det,ppocr_v5_rec_deva --threads default,6 --max-load 3 --max-wait 1800` and
  the full M2 column. Keep or revert by Step 5's bar. If reverted, record the figures and the per-node
  default-thread table (`--nodes 15`) for the fallback (spec G2-R3, approach 2), which becomes a new task
  written from those numbers.
- [ ] **Step 7: Commit** `perf(onnx): keep pool workers warm for the length of a lone run` (or, if reverted,
  commit only the report under `docs/bench/g2-attempts.md`: `docs: G2 warm-worker attempt, measured and
  reverted`).

---

### Task 3: Rank-1/2 im2col: one bounds pass per kernel offset (G2-R6) — measured attempt

**bits: same** (the column matrix holds the same values in the same places; proved by a test against the
generic walk and the 37-output compare).

**Files:**
- Modify: `crates/turbonnx-onnx/src/ops/conv/im2col.rs` (`im2col_cols` dispatches to a new rank-1/2 path;
  the N-d walk stays for rank ≥ 3 and is kept as the test reference)
- Modify: `crates/turbonnx-cpu/src/lib.rs` and a new `crates/turbonnx-cpu/src/gather.rs` (the stride-2
  gather: NEON `vld2q_f32` arm and portable arm, under `isa::caps()`)
- Test: `im2col.rs` unit tests; `crates/turbonnx-cpu/tests/kernels.rs`

**Interfaces:**
- Produces: `turbonnx_cpu::gather_stride2_f32(src: &[f32], dst: &mut [MaybeUninit<f32>])` (`dst[i] =
  src[2 i]`, `src.len() >= 2 * dst.len() - 1`); `im2col_cols` keeps its signature. The f32 stride-2 path
  calls the gather; other element types (ConvInteger's `u8`) take the plain strided copy.

- [ ] **Step 1: Write the failing tests.**
  - `im2col_rank12_matches_generic` (im2col.rs): about 2,000 seeded cases: rank 1 and 2; channels 1..=5;
    input sizes 1..=13; kernels 1..=7; strides 1..=3; dilations 1..=2; head and tail pads 0..=3 plus a
    negative head pad; column ranges whole, `0..1`, `cols-1..cols` and random cuts; `threaded` true and
    false; `T` = f32 (compare by `to_bits`, NaN and −0 in the input) and `u8` with a non-zero `pad_value`. The
    new path's output equals the generic walk's, element for element. Include RTMPose's 7×7 pad-3 case on
    8×6 and STT's k 3 s 2 1-D case.
  - `gather_stride2_matches_scalar` (kernels.rs): lengths 0..=33 and 4097, every available level.
- [ ] **Step 2: Run, expect FAIL** (the rank-1/2 path and the gather do not exist).
- [ ] **Step 3: Implement.**
  - For each `(channel, ky, kx)` row of the column matrix, the in-bounds range of output x is computed
    once per `kx` (`inner_dim_range`); for each output row, `iy` is computed once, and a row whose `iy` is
    out of bounds is one pad fill.
  - Otherwise each output row is a pad fill `[start, lo)`, a copy of `[lo, hi)` (plain copy at stride 1,
    `gather_stride2_f32` at stride 2 for f32, a strided loop otherwise), then a pad fill `[hi, end)`, all
    clipped to the tile's `cols`.
  - Rank 1 is rank 2 with height 1. Threading is unchanged: `(channel, ky, kx)` rows are split across
    rayon when `threaded`.
- [ ] **Step 4: Run the tests, the task gate and the 37-output byte compare** (expect 0 differing files).
- [ ] **Step 5: Keep bar (in the report before the A/B):**
  - Conv_126 at least 40% faster at M2 1T (per-node table);
  - RTMPose's Conv total at least 10% lower at 1T and at default threads, beyond the no-op swing;
  - YuNet Conv_0 faster at 1T;
  - STT's four 1-D convs no slower at 1T;
  - no model more than 2% slower in the M2 column.
- [ ] **Step 6: A/B.**
  - R-O6 BASE/HEAD/no-op, 8 rounds: RTMPose, YuNet, PP-OCRv5 det and STT int8 at `RAYON_NUM_THREADS=1` and
    default, load ≤ 3.
  - `$PY $T/o2_compare.py --models rtmpose,yunet,stt_int8 --threads 1,default --nodes 15 --max-load 3
    --max-wait 1800`, then `--isa dotprod --threads 2` on RTMPose and STT, then the full M2 column.
  - Keep or revert by Step 5's bar. If it is reverted: restore from the copy, record the per-node figures in
    `docs/bench/g2-attempts.md`, and write the per-tap 7×7 form (spec G2-R6, approach 2, a ledgered bit
    change) as a new task from those numbers.
- [ ] **Step 7: Commit** `perf(onnx): im2col builds 1-D and 2-D columns with one bounds pass per kernel offset`.

---

### Task 4: Erf: MLAS's fused body off the DQL paths, interleaved groups on them (G2-R4)

**bits: may change** (RF-DETR fp32 and PP-OCRv6 det outputs; ledger row). The DQL-reaching Erf: **same**.

**Files:**
- Create: `tools/erf_oracle.py` (as `tools/softmax_oracle.py`), data
  `crates/turbonnx-cpu/tests/data/erf_ort132_aarch64.bin` (< 1 MiB)
- Modify: `crates/turbonnx-cpu/src/mlas_math.rs`, `crates/turbonnx-cpu/src/lib.rs` (export)
- Modify: `crates/turbonnx-onnx/src/session.rs` (`reaches_quantize` also for `Erf`),
  `crates/turbonnx-onnx/src/ops/elementwise.rs` (Erf dispatch)
- Test: `crates/turbonnx-cpu/tests/kernels.rs`, `crates/turbonnx-onnx/tests/optimize.rs`

**Interfaces:**
- Produces: `turbonnx_cpu::erf_fused_in_place(x: &mut [f32])` (MLAS's vector body: `vfmaq_f32` throughout,
  bit-equal to ORT 1.32 on aarch64; on targets without FMA the `fmadd` helper's documented fallback);
  `erf_in_place` keeps its signature and bits.

- [ ] **Step 1: Write the failing tests.**
  - `erf_fused_matches_ort_1_32_bits` (kernels.rs): every value of the oracle file, `to_bits` equal, at every
    available level, aarch64 only (x86 asserts within 1 ulp).
  - `erf_interleaved_keeps_bits` (kernels.rs): 100,003 seeded values in [−5, 5] plus ±0, ±inf, NaN, ±3.925,
    ±0.921875 and their neighbours, every slice length 0..=40 and offsets 0..4: `erf_in_place` equals
    `erf_f32` per value by `to_bits`.
  - `erf_on_a_dql_path_keeps_the_guarded_body` (optimize.rs): a graph `X → Erf → Mul → DynamicQuantizeLinear`
    and a graph `X → Erf → {Mul → DQL, Add → output}`: the Erf output equals `erf_f32`'s bits; a graph
    `X → Erf → output` gives `erf_fused`'s bits.
- [ ] **Step 2: Generate the oracle data** (`$PY $T/erf_oracle.py --out …`: 200,000 values, seeded, the
  specials above), run the tests, expect FAIL.
- [ ] **Step 3: Implement.**
  - `erf_fused_in_place`: port `MlasErfKernel`'s NEON vector body from `erf.cpp` lane for lane (port header).
  - `neon::erf_in_place`: four `float32x4_t` groups per iteration, each group's operations exactly today's;
    the large half computed for the 16 values only if any lane passes the split; tail groups as today.
  - Erf dispatch: `node.cache.reaches_quantize` → `erf_in_place`, else `erf_fused_in_place`.
- [ ] **Step 4: Run tests and the gate, expect PASS.** STT must pass its aarch64 bar (G2-R13, Task 0).
- [ ] **Step 5: Keep bar (before the A/B):** the guarded Erf nodes ≥ 10% faster (RF-DETR int8, STT, M2 1T,
  per-node table) or that part reverts; the fused Erf on RF-DETR fp32 ≤ 1.05× ORT's Erf time at M2 1T.
- [ ] **Step 6: Measure.** `$PY $T/o2_compare.py --models rfdetr_nano,rfdetr_nano_int8,ppocr_v6_det,stt_int8
  --threads 1,default --nodes 10 --max-load 3 --max-wait 1800`, then `--isa dotprod --threads 2` on the same
  models. 37-output byte compare against `$BASE`; write the ledger row (RF-DETR fp32 and PP-OCRv6 det moved;
  margins).
- [ ] **Step 7: Commit** `perf(cpu): MLAS's fused Erf where no DynamicQuantizeLinear reads it; 4-group
  guarded Erf`.

---

### Task 5: A correctly rounded exp for the guarded Softmax (G2-R5, step 2) — measured attempt

**bits: may change** (STT and RF-DETR int8 only: the 0.106% of exponentials where the platform `expf` is not
correctly rounded, recon §5). Ledger row if kept.

**Files:**
- Create: `crates/turbonnx-cpu/src/exp_cr.rs`; modify `crates/turbonnx-cpu/src/lib.rs`,
  `crates/turbonnx-cpu/src/softmax.rs` (Task 1's kernel calls it)
- Test: `crates/turbonnx-cpu/tests/exp_cr.rs` (new; the exhaustive check is `#[ignore]`d and runs in the
  gate's `--ignored` pass), `crates/turbonnx-cpu/tests/kernels.rs`

**Interfaces:**
- Produces: `turbonnx_cpu::exp_cr_f32(x: f32) -> f32` and `turbonnx_cpu::exp_cr_in_place(x: &mut [f32])`.
- Consumes: Task 1's `softmax_rows_guarded_f32` (its exponential is the one call that changes).

- [ ] **Step 1: Write the failing tests.**
  - `exp_cr_is_correctly_rounded_everywhere` (`exp_cr.rs`, `#[ignore]`): every f32 in [−104, 0] (bits
    0x8000_0000 to `(-104.0f32).to_bits()`) and every f32 in (0, 88.73]: `exp_cr_f32(x)` equals
    `((x as f64).exp() as f32)`, except where the f64 value lies within 2⁻⁴⁸ relative of an f32 rounding
    midpoint; those inputs are re-checked against a double-double evaluation in the test and must match it.
    It prints the count of platform-`expf` disagreements (the recon measured 1,193,250 on [−104, −0]).
  - `exp_cr_lanes_equal_scalar` (kernels.rs): `exp_cr_in_place` equals `exp_cr_f32` by `to_bits` on 10⁶
    seeded values and every tail length 0..=9, plus −inf (→ +0), NaN (→ NaN), x < −103.97 (→ +0 or the
    subnormal the reference gives), −0 and +0 (→ 1).
  - The table test: the 64 constants equal `(j as f64 / 64.0).exp2()` to the last bit.
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement `exp_cr.rs`.**
  - f64 evaluation: `k = round(x · 64 / ln2)`; `r = x − (k/64) · ln2`, with `ln2/64` split into hi and lo
    parts; `2^(j/64)` from a 64-entry f64 table (`j = k mod 64`) times `2^(k div 64)` by an exponent add; a
    degree-5 polynomial in `r` (|r| ≤ ln2/128); one rounding to f32 at the end.
  - The NEON path runs two f64 lanes (`float64x2_t`, the table entries by two scalar loads). The portable
    path is the scalar function.
  - The guarded Softmax calls `exp_cr_in_place` on each group where it called libm `expf`.
- [ ] **Step 4: Keep bar (written before measuring):**
  - the STT bar (G2-R13) and RF-DETR int8 IoU at or above its floor, each with the optimiser on and off;
  - every other `real_models_match_ort` check passes;
  - guarded Softmax nodes at least 1.5× faster than after Task 1 (M2 1T, per-node table).
- [ ] **Step 5: Gate, 37-output compare, measure** as in Task 1 Step 6. Kept: a ledger row (the outputs
  moved, the STT and IoU margins), then commit `perf(cpu): a correctly rounded exp for the guarded Softmax`.
  Not kept: restore from the copy, record the margins and times in `docs/bench/g2-attempts.md`, and commit
  that file only.

---

### Task 6: i8mm tile write-back in registers (G2-R7) — measured attempt

**bits: same** (integer results exact).

**Files:** Modify `crates/turbonnx-cpu/src/qgemm/i8mm.rs`, `crates/turbonnx-cpu/src/qgemm.rs` (the `store`
closure and `Tile`); Test `crates/turbonnx-cpu/tests/qgemm.rs`.

**Interfaces:** `i8mm::tile` writes rows of the `[i32; TILE]` accumulator with whole-vector stores (the four
2×2 SMMLA blocks of a row pair de-interleaved by `vzip1q_s64`/`vzip2q_s64` on their `s64` views); no
signature change.

- [ ] **Step 1: Write the guard** `i8mm_tile_edges_match_scalar`: for m in 1..=17, n in {7, 8, 9, 15, 16,
  17}, k in {8, 9, 255, 256, 257}, all four sign pairs, `qgemm` at `Isa::I8mm` equals the scalar reference
  exactly, at 1 and 8 threads. It passes on today's scatter; it is the guard the rewrite must keep green.
- [ ] **Step 2: Prove the guard bites:** swap the two `vzip` halves in the new code once, see the guard fail,
  restore from the copy.
- [ ] **Step 3: Implement** the register de-interleave and vector row stores (the epilogue reads the same
  `acc` layout); guard and gate, expect PASS.
- [ ] **Step 4: Keep bar (before the A/B):** MatMulInteger node time on RF-DETR int8 and STT ≥ 5% lower at M2
  1T (per-node table), no model slower. A/B by R-O6, 8 rounds, RF-DETR int8 and STT at 1T and default, then
  `--nodes 10` tables. Kept: commit `perf(cpu): i8mm tiles store rows in registers`. Not kept: record and
  restore; the hand-scheduled `asm!` inner loop is then written up in `docs/bench/g2-attempts.md` with these
  numbers as the next attempt.

---

### Task 7: ConvInteger on the int8 node path (G2-R8)

**bits: same** (G-R5's argument: same quantisation, same f32 operations in the same order).

**Files:** Modify `crates/turbonnx-onnx/src/ops/conv/conv_integer.rs`, `crates/turbonnx-onnx/src/optimize/`
(the pass that builds `DynamicQuantizeMatMul` / `MatMulIntegerToFloat`; add the ConvInteger pattern beside
it), `crates/turbonnx-onnx/src/ops/fused.rs`; Test `crates/turbonnx-onnx/tests/optimize.rs`,
`tests/ops_quant.rs`.

**Interfaces:** an internal op `ConvIntegerToFloat` (domain `ops::INTERNAL_DOMAIN`), built from
`ConvInteger → Cast(to float) → Mul(scale) [→ Add(bias)]` when every intermediate has one reader; it runs
im2col of the u8 input straight into `PackedA` (`qgemm::pack_a`'s layout) and `qgemm_f32` with the scale and
bias epilogue.

- [ ] **Step 1: Write the failing tests:** `conv_integer_to_float_fuses_and_keeps_bits` (a 128→128 3×3 and a
  1×1 case, u8 × i8 and u8 × u8, with and without bias, group 1): the fused graph's output is byte-equal to
  the unfused graph's; near-misses do not fuse: a Cast with a second reader, a Mul by a non-scalar non-per-
  channel tensor, group > 1.
- [ ] **Step 2: Run, expect FAIL.** **Step 3: Implement.** **Step 4: Tests, gate, 37-output compare (0
  files differ).**
- [ ] **Step 5: Keep bar:** RF-DETR int8 ConvInteger(+Cast+Mul) node time ≥ 20% lower at M2 1T. Measure with
  `--models rfdetr_nano_int8 --threads 1,default --nodes 10` and `--isa dotprod --threads 2`. Commit
  `perf(onnx): ConvInteger, Cast and scale in one int8 GEMM`.

---

### Task 8: Memory: one feed copy, a best-fit learn heap, feeds reused, the plan in place (G2-R9)

**bits: same** (allocation only; the arena guards prove plain allocation's bits).

**Files:** Modify `crates/turbonnx-cli/src/bench.rs`, `crates/turbonnx-onnx/src/ops/arena.rs`,
`crates/turbonnx-onnx/src/session.rs` (feeds handed to the arena after their last reader); Test
`crates/turbonnx-onnx/tests/arena.rs`, `crates/turbonnx-cli/tests/cli.rs`.

**Interfaces:**
- `bench`: the last iteration takes `base_inputs` by value; earlier ones clone.
- arena: the learn phase keeps, per element type, its slots as ranges; a request takes the best-fitting free
  range (smallest that fits), split if larger by ≥ `SLOT_MIN_BYTES`; freed ranges coalesce with free
  neighbours; a new slot only when no free range fits. Plan and replay are unchanged; `planned_bytes ≤
  learned_bytes` stays an assertion. `ArenaStats` gains `learn_peak_bytes: usize`.
- `arena::adopt_feed(t: Tensor)`: a graph input's buffer, after its last reader, becomes a free range of
  the current run (never handed out while any clone of it is alive: only an owned, unique buffer is adopted).
- plan: packs the key's values into the learn heap's blocks as offsets and frees nothing; a value that fits
  no free interval keeps its learned range. `ArenaStats` gains `blocks_after_plan: usize` (blocks allocated
  by the key's runs after its plan), which this task makes 0 on the run's thread.

- [ ] **Step 1: Write the failing tests** (arena.rs):
  - `learn_run_reuses_freed_ranges`: a synthetic chain whose live values are 5 MiB, 5 MiB, then (after the
    first 5 MiB value dies) two 1 MiB values alive together: on the first run, `learn_peak_bytes ≤ live peak
    + SLOT_MIN_BYTES` (10 MiB + 64 KiB). RED today: a 1 MiB request may not take a 5 MiB free slot (over
    `LEARN_FIT = 4`), so the learn run makes two new slots and peaks at 12 MiB.
  - Every G1 Review Focus 3 case re-run under the learn heap (the existing tests stay; add the feed-adoption
    cases from this plan's Review Focus 4, including a caller that keeps a clone of the feed).
  - `yunet_load_plus_one_run_within_bar` moves from the targets list into the gate (drop the
    `TURBONNX_ARENA_TARGETS` condition) once Step 5 meets it.
  - `plan_allocates_no_new_block`: a synthetic graph whose plan packs differently from its learn run; after
    runs 2..=10, `blocks_after_plan == 0` and `planned_bytes ≤ learned_bytes`. RED today: the plan frees
    learned slots and makes new ones.
  - `rss_plateaus_after_one_run_at_one_thread` (ignored, macOS): PP-OCRv6 det, PP-OCRv5 det and YuNet at
    `RAYON_NUM_THREADS=1`, after 3 runs and after 10 runs ≤ after 1 run + 1 MiB. RED today: PP-OCRv6 det
    +14 MiB by run 3 (recon §9).
  - cli.rs: `bench_feeds_the_last_run_without_a_copy` (`--iters 1` and `--iters 3` give the same output
    bits; the run count is right).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement** bench first (measure alone), then the learn heap, then feed adoption, then the plan
  in place; run the arena tests after each.
- [ ] **Step 4: Gate.**
- [ ] **Step 5: Keep bar:** YuNet load + 1 run ≤ 1.2× ORT net at 2 threads and default threads, native and
  `dotprod`; at 1 thread, after 10 runs ≤ load + 1 run + 1 MiB on every model; no model above min(plain, `$BASE`) + 1 MiB in any cell; time within +2% (interleaved).
  Measure each of the three parts with `$PY $T/o2_compare.py --rss-variants plain,base:$BASE,head
  --runs-rss 10 --threads 1,2,default --max-load 3 --max-wait 1800` (all 10 models), and report YuNet with
  the G1 bench and the G2 bench side by side. Lower `YUNET_PINNED_MIB` to the new figure + 2 MiB.
- [ ] **Step 6: Commit** in four commits: `fix(cli): bench feeds the last run without a copy`,
  `perf(onnx): the learn run carves values from freed ranges`, `perf(onnx): a feed's buffer is reused after
  its last reader`, `perf(onnx): the plan packs into the learned blocks and allocates nothing`.

---

### Task 9: Pool workers' scratch from the run's slots; RSS after 10 runs at ≥ 2 threads (G2-R10) — measured attempt

**bits: same** (allocation only; the thread-invariance guard and the 37-output compare prove it).

**Files:**
- Modify: `crates/turbonnx-onnx/src/ops/arena.rs` (a run-scoped shared mode: the slots behind one lock,
  reachable from pool threads during a lone run), `crates/turbonnx-onnx/src/session.rs` (install and remove
  it around a lone run at ≥ 2 threads), `crates/turbonnx-onnx/src/ops/conv/conv.rs` (the `tasks > 1` column
  buffers ask the slots)
- Test: `crates/turbonnx-onnx/tests/arena.rs`; `conv.rs` unit tests (fallback only)

**Interfaces:**
- `ops::try_reserved_vec` and `arena::give_back` serve a pool thread from the shared slots while a lone run
  has them installed. A worker request of at least `SLOT_MIN_BYTES` takes a free slot by best fit, else a new
  slot. Worker requests are planned as one pool per size class, sized by their peak concurrent count. A
  replay that finds the pool short takes the learn path for that request.
- `ArenaStats` gains `worker_requests: usize`; Task 8's `blocks_after_plan` now counts the workers' blocks
  too.

- [ ] **Step 1: Write the failing tests.**
  - `worker_buffers_come_from_the_run_slots` (arena.rs): a synthetic conv model large enough to take the
    `tasks > 1` path, on a 4-thread pool. After run 1, `worker_requests > 0`; after runs 2..=10,
    `blocks_after_plan == 0`; outputs are byte-equal to `TURBONNX_ARENA_BYTES=0` and to 1 thread.
  - Edge cases: overlapping runs on one session (the second run gets no shared slots, plain allocation); a
    nested session run from inside a kernel; a panicking op; `Session::trim()` between runs. None gives a
    wrong-sized or shared buffer.
  - `rss_after_ten_runs_within_one_mib` (ignored, macOS): YuNet, PP-OCRv6 det and PP-OCRv5 det at default
    threads, after 10 runs ≤ after 1 run + 1 MiB. RED at `$BASE` (recon §9).
- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement**, then run the arena tests and the task gate.
- [ ] **Step 4: Keep bar (in the report before measuring):**
  - after 10 runs ≤ load + 1 run + 1 MiB on every 2T and default cell that misses it at `$BASE` (all 10
    models, native and `dotprod`);
  - load + 1 run not up by more than 0.5 MiB on any cell;
  - time within +2% interleaved (R-O6, 8 rounds, MiniFASNet, RTMPose, YuNet and PP-OCRv5 det at default
    threads, with the no-op control).
- [ ] **Step 5: Measure** with `$PY $T/o2_compare.py --rss-variants plain,base:$BASE,head --runs-rss 10
  --threads 2,default --max-load 3 --max-wait 1800`, then with `--isa dotprod`.
  - If the bar is missed, try the fallback: `fn conv_col_budget(threads) -> usize` = 1 MiB at 1 thread, else
    `max(128 KiB, 1 MiB / threads)`. Write `tiled_conv_matches_untiled` for budgets of 128 KiB, 256 KiB
    and 1 MiB first (bits equal), then measure the same way.
  - If both miss, revert by restoring from the copy and record each cell's growth in
    `docs/bench/g2-attempts.md`.
- [ ] **Step 6: Commit** `perf(onnx): pool workers' scratch comes from the run's slots` (and, if the fallback
  is kept, `perf(onnx): conv column tiles shrink with the thread count`).

---

### Task 10: Small ops: MaxPool, HardSwish, STT Transpose and LayerNorm (G2-R11)

**bits: same** for all three (proved per op by a `to_bits` test against today's path).

**Files:** `crates/turbonnx-cpu/src/pool2d.rs` (`window`), `crates/turbonnx-cpu/src/elementwise.rs` and
`crates/turbonnx-onnx/src/optimize/conv.rs` (HardSwish after Add/Mul), `crates/turbonnx-onnx/src/ops/shape.rs`
(Transpose inner 2-D permutation); tests in `crates/turbonnx-cpu/tests/elementwise.rs`, `tests/conv2d.rs`,
`crates/turbonnx-onnx/tests/ops_shape.rs`.

- [ ] **Step 1: MaxPool.** Test `max_pool_window_two_vectors_keep_bits` (2×2 and 3×3 stride 2, widths 1..=33,
  NaN in random lanes, -0/+0 pairs): equal to today's by `to_bits`. Implement two output vectors per
  iteration and one NaN test per row. Keep bar: YuNet MaxPool ≥ 15% faster at M2 1T.
- [ ] **Step 2: HardSwish.** Test `add_hardswish_and_mul_hardswish_fold_keep_bits` (shapes from PP-OCRv5 det
  and rec, broadcast and not); the fold where the Add/Mul has one reader; near-miss (a second reader) does
  not fold. Keep bar: PP-OCRv5 det and rec HardSwish time (with its producer) ≥ 30% lower at M2 default.
- [ ] **Step 3: Transpose.** From Task 0's STT `--nodes` table, the Transposes with a 2-D inner permutation
  get a blocked 4×4 NEON path; test `transpose_blocked_keeps_values` over shapes with each inner dim 1..=9
  and 4096. Keep bar: STT Transpose ≥ 25% faster at M2 1T.
- [ ] **Step 4: STT's feature-extractor LayerNorm** (8.9 against 5.6 ms at 1T, recon §6). Profile it first:
  the normalised axis's stride and length, and where the time goes (the mean and variance passes or the
  scale pass). A lever is written only if it keeps the bits (the node feeds the DQL path): a `to_bits` test
  against today's kernel on the node's shape, then a keep bar of at least 25% on the node at M2 1T. If no
  same-bits lever exists, the profile is recorded in `docs/bench/g2-attempts.md`.
- [ ] **Step 5:** Each kept part is its own commit (`perf(cpu): …`); each reverted one is recorded in
  `docs/bench/g2-attempts.md`.

---

### Task 11: Acceptance: every bar, the G1 way (G2-R14)

**Files:** Create `docs/bench/g2.md`; modify `docs/bench/g2-bits.md` (final check), `CHANGELOG.md`
(`## Unreleased`: G2's changes and known gaps), `README.md` "Speed and memory" (numbers from g2.md only).

- [ ] **Step 1: Invariance.** The gate; `TURBONNX_ISA=<l> cargo test $M --workspace --release --no-fail-fast`
  for `l` in `scalar`, `neon`, `dotprod`. Expect green, the STT bar (G2-R13) included.
- [ ] **Step 2: Speed, two passes each** (detached, status files, load ≤ 3):
  - M2: `$PY $T/o2_compare.py --threads 1,default --gate 1.0 --nodes 10 --max-load 3 --max-wait 1800`;
  - N1-2T: `$PY $T/o2_compare.py --isa dotprod --threads 2 --gate 1.0 --nodes 10 --max-load 3 --max-wait
    1800`;
  - E8: `$PY $T/o2_compare.py --threads default,6 --gate 1.0 --max-load 3 --max-wait 1800`, every model's
    default ≤ 1.05× its 6T time.
- [ ] **Step 3: Memory.** `$PY $T/o2_compare.py --rss-variants plain,base:<repo>/target/g2/base-1fbf3b0/turbonnx,head
  --runs-rss 10 --threads 2,default --max-load 3 --max-wait 1800`, then with `--isa dotprod`. Bars: load + 1
  run ≤ 1.2× ORT net on all 10 (YuNet included), after 10 runs ≤ load + 1 run + 1 MiB, load peak ≤ 1.3×
  weights + 30 MiB.
- [ ] **Step 4: Bits.** The 37-output byte compare 1fbf3b0 → HEAD, optimiser off and on, 1T and default
  threads; every differing file explained by a `g2-bits.md` row.
- [ ] **Step 5: Write `docs/bench/g2.md`** in g1.md's shape: result in one screen (the three columns against
  1.0× and 0.8×, E8, the memory bars), machine and conditions with every load, the generated tables
  verbatim, the repeat pass, misses with their measured cause and next lever, BASE (1fbf3b0) against HEAD,
  memory, bits, and the UNVERIFIED sections carried from g1.md (real Graviton2, glibc).
- [ ] **Step 6: Gates and commit.** The task gate and the no-C `cargo tree` check; commit
  `docs: G2 ORT-parity results`. No version bump, tag or publish.
