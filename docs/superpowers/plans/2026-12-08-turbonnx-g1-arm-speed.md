# turbonnx G1: ARM speed and memory (Apple M2 and AWS Graviton2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: use superpowers:subagent-driven-development (recommended) or
> superpowers:executing-plans to implement this plan task by task. Steps use checkbox (`- [ ]`) syntax for
> tracking.

**Goal:** Every one of the 10 target models runs at ≤ 1.00× ONNX Runtime 1.32's median time, with a stretch of
0.80×, in three columns:
- full M2 at 1 thread;
- full M2 at default threads;
- N1-2T: the Graviton2 (Neoverse N1) feature set, forced with `TURBONNX_ISA=dotprod`, at 2 threads.

YuNet's memory comes under 1.2× ORT net. Every O2 correctness bar still holds. Outputs are bit-identical
across thread counts and across forced ISA levels. Real t4g speed and memory stay UNVERIFIED, and are labelled
so.

**Architecture:**
- One run-time capability module, `turbonnx_cpu::isa`, shared with X1, caps every kernel family.
  `TURBONNX_ISA=dotprod` gives the N1 set in the binary that ships.
- The int8 GEMM gets a port of MLAS's N1 SDOT blocking, with its own B layout. The int8 node path quantises
  straight into packed A and writes f32 once.
- Session slots, which learn, plan and replay, replace the size-class arena, so a run never frees a block
  mid-run.
- One calibrated work floor decides every kernel's thread split.
- The remaining per-model levers follow in measured-gap order: Erf/Softmax, Winograd and conv epilogues,
  attention MatMul and data movement, and the LN matcher plus a measurement-gated Transpose cancel.

**Tech Stack:**
- Rust 2024 (1.98, MSRV 1.89), `core::arch::aarch64` intrinsics plus `asm!` for SDOT.
- rayon, the `gemm` crate (only under the DQL rule), rustix.
- Oracle: `tools/.venv` with onnxruntime 1.32.0.
- Tooling: `cargo-llvm-cov` (G-R19).

**Spec:** `docs/superpowers/specs/2026-12-08-g1-arm-speed-design.md`. Rulings are cited as G-R1…G-R19, and X1's
as X-R*. The baseline is `docs/bench/o2.md` (gate pass). Task 1 adds the N1-2T baseline.

## Global Constraints

- **Location.** Home is `<repo>`, on branch `g1-arm-speed`, cut from main 727266c (v0.3.0).
  Worktrees go under `a separate worktrees folder/`, never under `the editor's open projects folder`.
- **Fixtures.** `$TURBONNX_FIXTURES` (default `~/.turbonnx/fixtures`) is read-only. Never download
  models.
- **Build.**
  - No C/C++ at build time: `cargo tree -e normal,build,dev --target all` shows no `cc`, `cmake` or `bindgen`.
  - No `-C target-cpu`, no global `-C target-feature`, no rustflags. Forced modes are `TURBONNX_ISA` on the
    same binary, never a cargo feature (G-R1).
- **Licence.** `MIT OR Apache-2.0`. A file that ports MLAS starts with:
  `// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/<path>. Copyright (c) Microsoft Corporation. Licensed under the MIT License.`
  NOTICE stays accurate.
- **Reference.** `<onnxruntime-src>/v1.32.0` is read-only.
- **Oracle.** `tools/.venv/bin/python -I`, onnxruntime 1.32.0, CPUExecutionProvider.
- **Correctness bars (unchanged from O2):**

  | check | bar |
  |---|---|
  | node tests | rtol 1e-3, atol 1e-5 |
  | f32 real models | rtol 1e-3, atol 1e-4 |
  | `rfdetr_nano_int8`, `stt_int8` | rtol 1e-2, atol 1e-2; every `int_nodes` output exact |
  | `stt_int8` | per-frame argmax 1.000 against the fixture, with the optimiser on and off |
  | integer and bool outputs | exact |

- **Bits.**
  - Every parallel split is over outputs, so results are bit-identical at `RAYON_NUM_THREADS=1` and `=8`.
  - All 37 outputs are byte-identical under `TURBONNX_ISA` = `i8mm`, `dotprod`, `neon` and `scalar` (G-R3).
  - int8 is exact wrapping i32.
- **Fast-path safety.** Every fast path takes a subset of inputs and falls back to the general code for the
  rest. Bad input gives `Err` or the fallback, never a panic. Buffers over 1 MiB use `try_reserve` (E7).
- **SIMD.** Only `isa.rs` detects features. Every arm reads `turbonnx_cpu::isa::caps()`, and every
  `#[target_feature]` names a feature in the level chain (G-R2; a source-scan test enforces both).
- **Lessons carried from O2. Each one cost a fix round.**
  - **Timing.** ORT is timed **unprofiled**. Totals come only from fresh unprofiled processes, interleaved,
    and the profiled runs feed only the per-op tables. `o2_compare.py --self-check` asserts this.
  - **STT argmax is fragile.** Any f32 change upstream of a DynamicQuantizeLinear in `stt_int8` is checked
    with the optimiser on **and** off. Both are in the gate.
  - **DQL rule.** Weight layers whose output a DQL reads stay on the `gemm` crate (`session.rs`
    `feeds_dynamic_quantize`, G-R12). New f32 kernels respect the same mask.
  - **The arena's 2× bound.** A value never takes a held block more than twice its size. *(Amended
    2026-12-09, Task 4 I2: the bound is 4×, `LEARN_FIT = 4`.)*
    `arena_peak_never_exceeds_plain_allocation` stays in the gate.
  - **libmalloc keeps freed blocks under 8 MiB resident.** RSS is measured in fresh processes. Memory bars
    are macOS figures, and glibc stays UNVERIFIED (G-R10).
  - **R-O6.** For BASE-vs-HEAD compares in the shared target dir: copy each binary out right after its build,
    run `cargo clean --release -p turbonnx-core -p turbonnx-cpu -p turbonnx-onnx -p turbonnx-llm -p
    turbonnx-cli` between builds, and check the md5s differ. ISA comparisons use **one** binary and the env
    var, never two builds.
  - **The gate.** Every real-model guard that needs fixtures is `#[ignore]` inside `turbonnx-onnx`'s tests, so
    `cargo test -p turbonnx-onnx --release -- --ignored` runs it.
  - **R-O5.** One shared `CARGO_TARGET_DIR=<repo>/target` and a 10 GiB
    disk floor.
- **Abbreviations used in commands:**
  - `$M` = `--manifest-path <repo>/Cargo.toml`
  - `$PY` = `<repo>/tools/.venv/bin/python -I`
  - `$T` = `<repo>/tools`
  - `$TNX` = `<repo>/target/release/turbonnx`
- **Green after every task** (the "task gate"):
  - `cargo fmt $M --all --check`
  - `cargo clippy $M --workspace --all-targets --release -- -D warnings`
  - `cargo clippy $M --workspace --all-targets --release --target x86_64-unknown-linux-gnu -- -D warnings`
  - `cargo clippy $M --workspace --all-targets --release --target aarch64-unknown-linux-gnu -- -D warnings`
  - `cargo test $M --workspace --release`
  - `TURBONNX_ISA=dotprod cargo test $M --workspace --release`
  - `cargo test $M --release -p turbonnx-onnx -- --ignored`, the gate, which includes
    `real_models_match_ort`, `_optimiser_off`, `_thread_invariant`, `_isa_invariant` (from Task 1), the
    load-peak and arena guards.

  The Mac numbers must not regress beyond noise against `docs/bench/o2.md` on any model a task did not
  target.
- **Commits.** Plain conventional commits. No `Co-Authored-By` or any AI-attribution trailer. Never push, tag
  or add a remote.
- **Commands.** Absolute paths, `git -C` and `cargo --manifest-path`. Never `cd X &&`. No heavy ORT or torch
  job may run at the same time as a timed run. Timed runs use `--max-load 3`.

## Review Focus

1. **A forced level that is unknown, empty, padded, upper-case, above the hardware or of the other arch**
   (`avx2` on aarch64).
   - It is capped at what was detected, or `Session::new` returns `Err` naming this arch's levels.
   - A kernel that detects a feature itself, or a `#[target_feature]` outside the chain, fails the source
     scan.
   - Tests are in Task 1.
2. **A `PackedB` read by an ISA that can't read its layout.** This happens when an SMMLA-layout pack is run with
   `Isa::Dotprod`, an SDOT-layout pack with `Isa::I8mm`, or a pack made before `override_level` changed. The
   result must be the exact integers through the scalar reader, never a panic. Tests are in Task 2.
3. **The planned buffer under change:**
   - a new input shape;
   - a data-dependent size under the same input shape;
   - a run that fails mid-way;
   - a graph output that would stay slot-backed;
   - concurrent runs;
   - `TURBONNX_ARENA_BYTES=0`;
   - `Session::trim()` between runs.

   Each gives the same bits as plain allocation, and never a wrong-sized or shared buffer. Tests are in
   Task 4.
4. **Thread and level invariance at the edges:**
   - a node just below, at, and just above the work floor;
   - m from 1 to 25 and n of 7, 8, 9, 127, 128 or 129 on the SDOT row tails;
   - k of 0, 1, 3, 4, 5, 255, 256 or 257.

   Each gives identical bits at 1 thread and 8 threads and at every level. Tests are in Tasks 2, 3 and 5.
5. **A near-miss fusion for the new epilogues and the LN matcher:**
   - a PRelu whose slope isn't per-channel;
   - a Swish whose two uses are different values;
   - a HardSwish whose Add has a second consumer;
   - an LN over a non-last axis.

   Each must not fuse, and the outputs must not change. Tests are in Tasks 7 and 9.

---

### Task 0: Carry-in: O2 doc fixes (N2, N3, N4) and minors N1, N7, N8

**Files:**
- Modify:
  - `docs/bench/o2.md`
  - `CHANGELOG.md` (the 0.3.0 entry only)
  - `crates/turbonnx-cpu/src/conv2d.rs`
  - `crates/turbonnx-onnx/src/optimize/fold.rs`
- Test:
  - `crates/turbonnx-cpu/tests/conv2d.rs`
  - `fold.rs`'s unit tests

**Interfaces:** none change. `depthwise_conv2d_f32` keeps its signature and now returns `Err` where it used to
overflow.

- [ ] **Step 1: Docs (N2, N3, N7 in o2.md; N4 and the N3 counterpart in CHANGELOG).**
  - **N2, o2.md:331.** Replace "The repeat's higher RSS on RTMPose, PP-OCRv6 det and PP-OCRv5 det is its 1/8
    arena bound" with two statements:
    - PP-OCRv6 det (280 → 290 MiB) and PP-OCRv5 det (85 → 94 MiB) are higher in the repeat because of its 1/8
      bound;
    - RTMPose's ratio rose because ORT's net fell from 33 to 30 MiB, while turbonnx read 35 and 34.
  - **N3, o2.md:390 and :513.** "MaxPool NaN (open, needs a ruling)" becomes "MaxPool NaN (ruled 12-08)",
    with the ruling: turbonnx keeps its rule, the fast path and the fallback agree, and MLAS's per-ISA pooling
    is not ported. ":513 (open; see Scope choices)" becomes "(ruled; see Scope choices)". The CHANGELOG
    "MaxPool and NaN" known gap gains "Ruled: turbonnx keeps its rule; no port."
  - **N4, CHANGELOG:37-40.** "so a small value never strands a large block that a later value of that size
    then allocates beside" becomes "so a value under half a block's size never takes it (unmeasured on
    glibc)".
  - **N7, o2.md:**
    - :68: "Rows whose end load" becomes "Rows whose start or end load".
    - :528: "950330c fixed both" becomes "ef90d49 fixed the arena guard and 950330c the LayerNorm tests".
    - :42: "The big models moved by a few percent" becomes "The big models moved by up to 9% (PP-OCRv6 det
      default 0.88 → 0.96, RF-DETR int8 default 1.94 → 2.12)".
    - Re-wrap :443, :448, :450 and :530 to the file's width.
- [ ] **Step 2: Failing tests.**
  - `conv2d.rs::depthwise_kernel_area_overflow_is_err`: a `Conv2dGeom` with `kh = kw = 1 << 33` and `oh = 0`,
    with `x`, `w` and `out` empty. `depthwise_conv2d_f32` must return `Err`.
    - It is written to fail before the fix in **both** profiles: debug panics on the multiply, and release
      wraps and returns `Ok`.
    - It is `#[cfg(target_pointer_width = "64")]`.
  - `fold.rs::conv_transpose_same_estimate_bounds_the_output`: ConvTranspose with `auto_pad = SAME_UPPER`,
    `kernel_shape [1,1]`, `strides [2,2]` and input `[1,1,5,5]`. The ONNX output is `[1,1,10,10]`.
    `estimate_bytes` must be ≥ 400 bytes (100 f32).
- [ ] **Step 3: Run and watch them fail.**
  - Run `cargo test $M -p turbonnx-cpu --test conv2d depthwise_kernel_area_overflow_is_err`.
  - Run `cargo test $M --release -p turbonnx-onnx --lib conv_transpose_same_estimate`.
  - Expected: FAIL. Debug gives "attempt to multiply with overflow". The estimate gives 324 < 400.
- [ ] **Step 4: Implement.**
  - **N1.** `let taps_per_channel = g.kh.checked_mul(g.kw).ok_or_else(|| geometry_err("kh·kw overflows"))?;`
    goes ahead of every use. Use the file's existing error helper.
  - **N8.** When `auto_pad` is `SAME_UPPER` or `SAME_LOWER`, each spatial dim's estimate is
    `max(formula, stride·in)`, and the comment says why.
- [ ] **Step 5: Run and watch them pass.**
  - Run the same commands in debug and in `--release`. Expected: PASS.
  - Revert-check: restore each fix from a copy of the old file, watch the guard fail, then restore.
- [ ] **Step 6: X1 spec notes (outside the repo, not committed).** Append to
  `<notes>/2026-12-08-x1-x86-speed-design.md`:
  - **N5:** LN rounding follows the ORT wheel actually used, which is unfused on x86 even for x86-64-v3
    builds.
  - **N6:** define the same-host STT gate as frame-for-frame agreement with ORT on the same host (0.9866
    today) plus an equal transcript.
  - **Hand-over:** `turbonnx_cpu::isa`, the planned buffer and Winograd land in G1 Tasks 1, 4 and 7. X1 Task 2
    extends `isa`, and X1 re-measures X-R21 against G1's result.
- [ ] **Step 7:** Run the task gate, then commit
  `fix: G1 carry-in: O2 doc corrections, depthwise kernel-area overflow, ConvTranspose SAME estimate`.

### Task 1: ISA levels, `TURBONNX_ISA`, N1 mode, harness modes and the N1-2T baseline

**Files:**
- Create:
  - `crates/turbonnx-cpu/src/isa.rs`
  - `crates/turbonnx-cpu/tests/isa.rs`
  - `crates/turbonnx-onnx/tests/isa_levels.rs`
  - `docs/bench/g1-baseline.md` (generated)
- Modify:
  - `crates/turbonnx-cpu/src/lib.rs` (`pub mod isa`)
  - `crates/turbonnx-cpu/src/qgemm.rs` (`Isa::is_supported` reads `caps()`)
  - `crates/turbonnx-cpu/src/sgemm.rs`, `conv2d.rs`, `pool2d.rs` and `elementwise.rs` (each NEON leaf
    dispatch reads `caps().neon`, with the portable leaf otherwise)
  - `crates/turbonnx-onnx/src/session.rs` (`Session::new` calls `isa::check_env()`)
  - `crates/turbonnx-cli/src/main.rs` (`turbonnx isa`)
  - `crates/turbonnx-onnx/tests/real_models.rs` (`real_models_isa_invariant`)
  - `tools/o2_compare.py` (`--isa`, the `--threads` list)

**Interfaces:**
- Produces, in `turbonnx_cpu::isa` (X1 Task 2's interface, aarch64 part, G-R1):

  ```rust
  #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
  pub enum Level { Scalar, Neon, Dotprod, I8mm, Avx2, AvxVnni, Avx512, Avx512Vnni, Amx }
  impl Level {
      pub fn parse(s: &str) -> Option<Level>; // trims, ASCII-lowercases; all nine names
      pub fn name(self) -> &'static str;
      pub fn arch(self) -> &'static str;      // "aarch64" | "x86_64"
  }
  #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
  pub struct Caps { pub neon: bool, pub dotprod: bool, pub i8mm: bool } // X1 adds the x86 fields
  impl Caps { pub fn capped(self, level: Level) -> Caps; pub fn level(self) -> Level; }
  pub fn detected() -> Caps;                    // cached; the only is_aarch64_feature_detected! calls
  pub fn caps() -> Caps;                        // detected() ∩ override, else ∩ TURBONNX_ISA; cached
  pub fn check_env() -> turbonnx_core::Result<Option<Level>>;
  pub fn levels_available() -> Vec<Level>;      // this arch's levels ≤ detected().level(), ascending
  pub fn unused_detected() -> Vec<&'static str>; // e.g. ["bf16", "fp16"]: detected, used by no kernel
  #[doc(hidden)] pub fn override_level(level: Option<Level>); // tests; process-wide; capped by detected()
  ```

  - `check_env` errors are `Unsupported("TURBONNX_ISA=<v>: levels on aarch64 are scalar, neon, dotprod, i8mm")`
    for an unknown or empty value, and `"… avx2 is an x86_64 level …"` for the other arch.
  - `caps()` treats an unknown or other-arch value as `scalar` (X-R13). `check_env` is what refuses it, at
    `Session::new`.
  - `turbonnx isa` prints:

    ```
    detected: i8mm (neon dotprod i8mm; unused: bf16 fp16)
    effective: <level>
    ```

- Produces, in the harness:
  - `o2_compare.py --isa <level>` sets `TURBONNX_ISA` for turbonnx processes only.
  - `--threads` takes a comma list: positive ints and `default`. A number `n` sets `RAYON_NUM_THREADS=n` and
    `intra_op_num_threads=n`. `both` = `1,default`.
  - The output header records `turbonnx isa` and each column's mode.
- Consumed by Tasks 2–10: `caps()`, `Level`, `levels_available()` and `override_level()`.

- [ ] **Step 1: Failing tests.**
  - `isa.rs::level_parse_round_trips_and_rejects_unknown`:
    - every `name()` parses back;
    - `parse(" DOTPROD ") == Some(Dotprod)`;
    - `parse("neon-dotprod")`, `parse("avx3")` and `parse("")` are `None`.
  - `isa.rs::cap_masks_features_above_level`, from an all-true `Caps`:
    - `capped(Dotprod)` has `dotprod` and not `i8mm`;
    - `capped(Neon)` has neither;
    - `capped(Scalar)` is all false.
  - `isa.rs::cap_never_exceeds_detected`: with `override_level(Some(I8mm))`, `caps() == detected()`.
  - `isa.rs::detected_agrees_with_std_macro` (aarch64): each field equals `is_aarch64_feature_detected!` for
    `neon`, `dotprod` and `i8mm`.
  - `isa.rs::only_isa_detects_and_every_arm_is_in_the_chain`, a source scan over `crates/turbonnx-cpu/src` and
    `crates/turbonnx-onnx/src`:
    - every `target_feature(enable = "…")` value is in {neon, dotprod, i8mm};
    - `is_aarch64_feature_detected!` appears only in `isa.rs`.
    - `turbonnx-llm/src/fetch/hub.rs` is outside the scanned dirs.
  - `isa_levels.rs::unknown_turbonnx_isa_is_refused`: children with `TURBONNX_ISA=avx3`, `=` and `=avx2`.
    `Session::new` on a 1-node model is `Err`, and its text contains the value and the word `aarch64`.
  - `isa_levels.rs::forced_dotprod_reaches_qgemm`: a child with `TURBONNX_ISA=dotprod` sees
    `qgemm::best_isa() == Isa::Dotprod` and `caps().i8mm == false`. With `scalar`, it sees `Isa::Scalar` and
    `caps().neon == false`.
  - `isa_levels.rs::kernel_battery_bits_equal_across_levels`:
    - For each `levels_available()` level, a child runs a battery and prints a sha256 of its output bits.
    - The battery is:
      - a qgemm sweep, 200 cases;
      - Sgemm with a constant and a per-call B;
      - depthwise 3×3 and 5×5 with every `Epilogue`;
      - max and average pooling;
      - every `UnaryOp` and `BinOp`;
      - Exp, Sigmoid, Tanh and Erf on 10,000 values including NaN, ±Inf, ±0 and subnormals.
    - All hashes are equal.
  - `real_models.rs::real_models_isa_invariant`, `#[ignore]`, in the gate: for each level, a child runs all
    10 models, and every one of the 37 outputs is byte-identical to the native level's.
  - `$PY $T/o2_compare.py --self-check` gains:
    - `--threads 2` gives `RAYON_NUM_THREADS=2` and `intra_op_num_threads == 2`;
    - `--isa dotprod` reaches only the turbonnx env;
    - both totals are still unprofiled.
- [ ] **Step 2: Run and watch them fail.**
  - Run `cargo test $M --release -p turbonnx-cpu --test isa`.
  - Run `cargo test $M --release -p turbonnx-onnx --test isa_levels`.
  - Run `$PY $T/o2_compare.py --self-check`.
  - Expected: FAIL (there is no `isa` module and no `--isa` flag).
- [ ] **Step 3: Implement.**
  - Each NEON leaf branches once per leaf call on `caps().neon`, which is a cached value.
  - Routing between own Sgemm and the `gemm` crate is untouched (G-R3).
  - If a portable leaf's bits differ from NEON's, fix the leaf. If it can't be fixed, name it in the report
    with its measured difference.
- [ ] **Step 4: Run and watch them pass.**
  - Run the Step 2 commands, plus `cargo test $M --release -p turbonnx-onnx --test real_models
    real_models_isa_invariant -- --ignored`. Expected: PASS.
  - `$TNX isa` prints `detected: i8mm (…)` and `effective: i8mm`.
  - `TURBONNX_ISA=dotprod $TNX isa` prints `effective: dotprod`.
- [ ] **Step 5: E1 suite under every level.**
  - Run `TURBONNX_ISA=<l> cargo test $M --workspace --release` for `l` in `scalar`, `neon` and `dotprod`.
    Expected: all green. A qgemm sweep prints the ISAs it skipped.
  - Install the coverage tools (G-R19): `rustup component add llvm-tools-preview` and
    `cargo install cargo-llvm-cov --locked`.
  - Run `cargo llvm-cov $M --release -p turbonnx-cpu --test isa --test qgemm --test kernels` under each level,
    and union the results.
  - Expected: every arm in `isa.rs`, `qgemm.rs` and the NEON/portable leaf dispatch is hit by at least one
    level. Record the per-file line coverage in the report.
- [ ] **Step 6: N1-2T baseline.**
  - Run `$PY $T/o2_compare.py --isa dotprod --threads 2 --max-load 3 --max-wait 1800 --out
    docs/bench/g1-baseline.md`.
  - Expected:
    - the 10 models;
    - the header shows `effective: dotprod` and `RAYON_NUM_THREADS=2 / intra_op_num_threads=2`;
    - the int8 rows carry the "ORT keeps SMMLA: pessimistic" note.
  - The full-M2 columns are o2.md's (same code). Write the per-op top-3 gaps for N1-2T into the report. Tasks
    2–9 use them as their before-figures.
- [ ] **Step 7:** Run the task gate, then commit
  `feat(cpu): run-time ISA levels with TURBONNX_ISA, N1 mode on the Mac, ISA-invariance guard; G1 baseline`.

### Task 2: SDOT int8 GEMM on MLAS's N1 blocking

**Files:**
- Modify:
  - `crates/turbonnx-cpu/src/qgemm.rs` (layouts, packing, blocking, dispatch)
  - `crates/turbonnx-cpu/src/qgemm/dotprod.rs` (rewritten; header "Ported from … `aarch64/QgemmU8X8KernelUdot.S`
    and `qgemm_kernel_udot.cpp`")
  - `crates/turbonnx-cpu/src/qgemm/scalar.rs` (reads both layouts)
  - `NOTICE`
- Create: `crates/turbonnx-cpu/examples/qgemm_speed.rs`
- Test: `crates/turbonnx-cpu/tests/qgemm.rs`

**Interfaces:**
- Consumes: `isa::caps()` (Task 1).
- Produces:

  ```rust
  #[derive(Clone, Copy, Debug, PartialEq, Eq)]
  pub enum Layout {
      /// [k/8][8 columns][8 bytes]: SMMLA's operand layout (today's).
      Mmla8,
      /// [k/4][8 columns][4 bytes]: by-element SDOT (MLAS N1).
      Dot4,
  }
  impl PackedB { pub fn layout(&self) -> Layout; }
  pub fn pack_b(b: QA, k: usize, n: usize) -> Result<PackedB>;            // layout from caps(): i8mm → Mmla8, else Dot4
  pub fn pack_b_transposed(b_t: QA, k: usize, n: usize) -> Result<PackedB>; // same rule
  #[doc(hidden)] pub fn pack_b_with(b: QA, k: usize, n: usize, layout: Layout) -> Result<PackedB>;
  // unchanged signatures; an `isa` that cannot read `b.layout()` runs the scalar reader of that layout:
  pub fn qgemm(isa: Isa, m: usize, a: QA, a_zero: i32, b: &PackedB, b_zero: &[i32], out: &mut [i32]) -> Result<()>;
  pub fn qgemm_transposed(/* unchanged */) -> Result<()>;
  ```

- The kernel:
  - an 8×8 tile with 16 `int32x4_t` accumulators;
  - per 4-k step, 2 B registers and 2 A registers, 16 by-element `sdot` via `asm!`;
  - k is unrolled by 8;
  - row tails for m = 1, 2 and 4;
  - the cache strides are M 24, N 128, K 256 (MLAS `Strides`), with the K-block partial sums accumulated in
    i32, which is exact.
- Unchanged: `PackedB`'s byte size, the sign shift, the correction terms, and `Isa`.

- [ ] **Step 1: Before-figures (BASE, before any edit).** Write `examples/qgemm_speed.rs`. It is new, so it
  changes no kernel.
  - **Shapes:** STT's `[149,1024]×[1024,4096]` and `[149,4096]×[4096,1024]`, plus RF-DETR int8's 3 most
    frequent MatMulInteger shapes. Read them once from the fixture graph with `onnx` in `tools/.venv`, and
    keep them as constants with a comment naming their source.
  - **Output:** per ISA, GMAC/s at 1T and at 2T.
  - **Peak:** a register-only `sdot` loop (32 independent accumulators, no loads) gives the SDOT peak per core.
  - Run `cargo run $M --release -p turbonnx-cpu --example qgemm_speed` and record the BASE dotprod and i8mm
    figures in the report.
- [ ] **Step 2: Failing tests.**
  - `qgemm_matches_reference_on_every_isa_and_layout`:
    - It extends today's sweep to every (ISA, layout) pair the host runs: m ∈ {1,2,3,4,5,7,8,9,23,24,25,149},
      k ∈ {0,1,3,4,5,7,8,9,255,256,257,1023}, n ∈ {1,7,8,9,127,128,129,1024}.
    - It covers all four sign pairs, scalar and per-column `b_zero`, and zero points of 0, 128 and 255 and at
      the extremes.
    - The result must equal the naive triple loop exactly.
    - It asserts ≥ 10,000 cases per arm (E4).
  - `foreign_layout_never_panics`:
    - `pack_b_with(.., Dot4)` run with `Isa::I8mm`, and `Mmla8` run with `Isa::Dotprod`, give the exact
      integers.
    - A pack made under `override_level(Some(Dotprod))` and run after `override_level(None)` is exact too.
  - `pack_layout_follows_caps`: under `override_level(Some(Dotprod))`, `pack_b(..).layout() == Dot4`. Under
    `Some(I8mm)` on an i8mm host, it is `Mmla8`.
  - Kept: `qgemm_threads_do_not_change_result` and `qgemm_extreme_k_does_not_panic` (k = 2^20, all 255) for
    each layout.
- [ ] **Step 3: Run and watch them fail.** Run `cargo test $M --release -p turbonnx-cpu --test qgemm`.
  Expected: FAIL (no `Layout`, no `pack_b_with`).
- [ ] **Step 4: Implement** per the Interfaces above.
- [ ] **Step 5: Run and watch them pass.** Run the Step 3 command, and the same under
  `TURBONNX_ISA=dotprod` and `=scalar`, plus the int8 `int_nodes` check in the gate. Expected: PASS, with
  `real_models_isa_invariant` byte-identical.
- [ ] **Step 6: Measure.**
  - Run `cargo run $M --release -p turbonnx-cpu --example qgemm_speed`.
  - Bars:
    - dotprod ≥ 1.25× the BASE dotprod figure on each gated shape;
    - efficiency (GMAC/s ÷ the SDOT peak) ≥ 0.75 on STT's first shape at 1T, reported;
    - i8mm unchanged within ±3%.
  - Then run `$PY $T/o2_compare.py --models rfdetr_nano_int8,stt_int8 --threads 1,default` and
    `$PY $T/o2_compare.py --models rfdetr_nano_int8,stt_int8 --isa dotprod --threads 2`.
  - Report the MatMulInteger ms before and after in each mode.
  - If a gated shape loses, keep today's kernel for that shape class, and ledger it (G-R4).
- [ ] **Step 7:** Run the task gate, then commit
  `perf(cpu): SDOT int8 GEMM on MLAS's N1 blocking with its own packed-B layout`.

### Task 3: int8 node path: DQL into packed A, f32 epilogue, small-M split

**Files:**
- Modify:
  - `crates/turbonnx-cpu/src/qgemm.rs`
  - `crates/turbonnx-onnx/src/ops/fused.rs` (`dynamic_quantize_matmul`, `matmul_integer_to_float`, `to_float`)
  - `crates/turbonnx-onnx/src/ops/quant.rs` (the DQL kernel)
- Test:
  - `crates/turbonnx-cpu/tests/qgemm.rs`
  - `crates/turbonnx-onnx/tests/optimize_transformer.rs`

**Interfaces:**
- Consumes: `Layout` and `PackedB` (Task 2).
- Produces:

  ```rust
  pub struct PackedA { /* opaque: m, k, layout, panels, rowsum */ }
  /// DynamicQuantizeLinear's exact u8 quantisation of `x` ([m, k] f32), written straight into packed panels.
  pub fn quantize_pack_a(x: &[f32], m: usize, k: usize, layout: Layout) -> Result<(PackedA, f32 /*scale*/, u8 /*zp*/)>;
  pub fn pack_a(a: QA, m: usize, k: usize, layout: Layout) -> Result<PackedA>;
  /// `out[i][j] = (Σ(a−za)(b−zb[j]) as f32) * scale[j or 0] + bias[j]`, written once; `scale` is the
  /// already-multiplied `a_scale * b_scale` the unfused graph's Mul uses.
  pub fn qgemm_f32(isa: Isa, a: &PackedA, a_zero: i32, b: &PackedB, b_zero: &[i32],
                   scale: &[f32], bias: Option<&[f32]>, out: &mut [f32]) -> Result<()>;
  ```

- `#[doc(hidden)] pub fn fused::i32_intermediates() -> u64` counts i32 result tensors built by the two fused
  int8 ops. It must stay 0 after this task.
- Bits: identical to the pre-task outputs (to_bits) for every model. The DQL rounding (`round_ties_even`) and
  the Cast → Mul → Add order are unchanged.

- [ ] **Step 1: Census (into the report).** For RF-DETR int8 and STT, list each DQL's consumers.
  - Decision rule (G-R5): if shared DQLs feed > 50% of RF-DETR int8's MatMulInteger nodes, add a packed-A
    value shared by those consumers in this task. Otherwise ledger it.
  - Record the m distribution of the int8 nodes.
- [ ] **Step 2: Failing tests.**
  - `quantize_pack_a_matches_dql_then_pack`:
    - Seeded x of m ∈ {1,7,8,9,149,300} and k ∈ {1,4,17,1024}, including constant rows, ±Inf and NaN-free
      extremes.
    - The packed bytes, rowsums, scale and zp equal `dynamic_quantize_linear` followed by `pack_a`, for both
      layouts.
  - `qgemm_f32_equals_cast_mul_add`: to_bits equality with `qgemm` → `as f32` → `* scale` → `+ bias`, for
    scalar and per-column scale, with and without bias.
  - `fused_int8_ops_build_no_i32_tensor`: running a DynamicQuantizeMatMul and a MatMulIntegerToFloat model
    leaves `i32_intermediates() == 0`, and the outputs equal `TURBONNX_DISABLE_OPT=dq_matmul` by to_bits.
  - `small_m_split_threads_do_not_change_result`: m from 1 to 300 in steps of 13, at 1 thread vs 8 threads,
    exact.
- [ ] **Step 3: Run and watch them fail.**
  - Run `cargo test $M --release -p turbonnx-cpu --test qgemm quantize_pack`.
  - Run `cargo test $M --release -p turbonnx-onnx --test optimize_transformer fused_int8`.
  - Expected: FAIL.
- [ ] **Step 4: Implement.**
  - The qgemm part grid targets ≥ 2 parts per thread when m ≤ 300.
  - DQL's min/max and quantise passes are NEON on `caps().neon`, with the same bits.
- [ ] **Step 5: Run and watch them pass.** Run the Step 3 commands and the gate. Expected: PASS, with
  `real_models_isa_invariant` and `_thread_invariant` byte-identical.
- [ ] **Step 6: Measure.**
  - Run `o2_compare.py --models rfdetr_nano_int8,stt_int8` in the three columns (`--threads 1,default`, then
    `--isa dotprod --threads 2`).
  - Targets: DynamicQuantizeLinear plus MatMulInteger time ≤ ORT's at 1T on both models, and the
    default-thread MatMulInteger gap on RF-DETR int8 halved.
- [ ] **Step 7:** Run the task gate, then commit
  `perf(onnx): quantise straight into packed A, write int8 results as f32 once, split small-m int8 GEMMs`.

### Task 4: Planned activation buffer (session slots)

**Files:**
- Modify:
  - `crates/turbonnx-onnx/src/ops/arena.rs` (it becomes the slot pool and planner; the module name stays)
  - `crates/turbonnx-onnx/src/session.rs`
  - `crates/turbonnx-onnx/src/ops/mod.rs` (`try_reserved_vec` and `try_filled_vec` route)
  - the large-output sites found by the Step 1 census
  - `crates/turbonnx-cpu/src/lib.rs` (`scratch`) *(not delivered: measured and rejected in Task 4, and the
    Task 9d3 sgemm scratch was rejected too; conv column tiles stay per call. G1 ships no
    `turbonnx_cpu::scratch`.)*
  - `crates/turbonnx-onnx/src/ops/conv/conv.rs` (column tiles)
  - `tools/o2_compare.py` (`--rss-variants`, `--runs-rss`)
- Test: `crates/turbonnx-onnx/tests/arena.rs`

**Interfaces:**
- Consumes: `compute_drop_plan`'s death positions and the topological order.
- Produces:

  ```rust
  // turbonnx-onnx, crate-private: slots per dtype; learn / plan / replay per input-shape key (G-R6)
  pub(crate) const SLOT_MIN_BYTES: usize = 64 << 10;   // calibrated in Step 6, within G-R6's rule
  pub(crate) const MAX_KEYS: usize = 4;                // LRU
  pub struct ArenaStats {                              // existing fields kept, plus:
      pub slots: usize, pub slot_bytes: usize, pub keys: usize,
      pub learned_bytes: usize, pub planned_bytes: usize, pub replays: u64, pub replans: u64,
  }
  // turbonnx-cpu
  pub mod scratch {
      /// A per-thread f32 tile, grown to the largest request and kept for the thread's life;
      /// its contents are unspecified (the caller writes before it reads).
      pub fn with_f32<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> turbonnx_core::Result<R>;
      #[doc(hidden)] pub fn grows() -> u64;
  }
  ```

- Behaviour, as G-R6:
  - Learn uses bounded best fit (2×; amended to 4× in Task 4 I2) and never frees a slot mid-run. The plan is first-fit-decreasing on the
    learned slots, so `planned_bytes ≤ learned_bytes`.
  - Replay checks each size, and a mismatch makes that value learn and the key re-plan.
  - A graph output leaves with its block.
  - A run that finds the slots checked out allocates plainly.
  - `TURBONNX_ARENA_BYTES` caps `slot_bytes`, and `0` means plain allocation.
  - `trim()` frees the slots.
- Harness:
  - `o2_compare.py --rss-variants plain,base:<binary>,head --runs-rss 10 --threads 2,default [--isa dotprod]`.
  - Each cell is the median of 5 fresh, interleaved processes: `bench --warmup 0 --iters 1` (load + 1) and
    `--iters 10` (after 10).

- [ ] **Step 1: Census and before-figures.**
  - Build BASE (HEAD before this task), copy the binary out, and record its md5 (R-O6).
  - Record which node outputs ≥ 64 KiB, and which kernel scratch buffers, are not served through
    `try_reserved_vec` on the 10 models, by op type.
  - Run the RSS variants with BASE as `head` to get the before-figures.
- [ ] **Step 2: Failing tests** (in `arena.rs`).
  - `planned_bytes_never_exceed_learned_bytes`: a synthetic 40-node chain with seeded sizes from 64 KiB to
    16 MiB and branches.
  - `replay_serves_every_value_from_its_slot`: runs 2–5 have `replays == 4`, and `slots` and `slot_bytes` are
    unchanged after run 2.
  - `data_dependent_size_relearns_never_misallocates`: a NonZero → Gather graph fed the same shape with
    different contents. The outputs equal a plain-allocation run, and `replans == 1`.
  - `new_input_shape_learns_a_second_key` and `fifth_key_evicts_least_recent`.
  - `graph_output_never_stays_slot_backed`: run 1's outputs, held by the caller, are unchanged by bits after
    runs 2 and 3 and after `trim()`.
  - `failed_run_returns_its_slots`: a run whose third node returns `Err`, then a good run: same bits, and
    `slot_bytes` no larger than a clean run's.
  - `concurrent_runs_get_plain_allocation_and_same_bits`: 4 threads × 20 runs.
  - `arena_off_is_plain`: `TURBONNX_ARENA_BYTES=0` means `arena_stats()` is `None`.
  - *(dropped with `scratch`)* `conv_scratch_is_one_tile_per_worker`: 10 convs at 8 threads leave `scratch::grows() ≤ 8 + 8`, which is
    one tile per worker plus one growth each.
  - Kept: `arena_peak_never_exceeds_plain_allocation` (the 64 + 9 MiB pattern).
  - Fixture guards, `#[ignore]` and in the gate, macOS only, each in a fresh child:
    - `yunet_load_plus_one_run_within_bar`: ≤ 29 MiB, which is 1.2 × o2.md's ORT net of 24 MiB, cited in the
      test's doc comment;
    - `rss_after_ten_runs_does_not_grow`: on all 10 models, ≤ load + 1 run + 1 MiB.
- [ ] **Step 3: Run and watch them fail.**
  - Run `cargo test $M --release -p turbonnx-onnx --test arena`.
  - Run `cargo test $M --release -p turbonnx-onnx --test arena -- --ignored yunet rss_after`.
  - Expected: FAIL. The new stats fields don't exist, and YuNet reads about 47 MiB.
- [ ] **Step 4: Implement.**
  - Route the census's large outputs and scratch.
  - Move conv column tiles to `scratch::with_f32`. *(Not delivered: rejected on measurement, see Files.)*
  - The foreign-output eviction stays for anything still unrouted.
- [ ] **Step 5: Run and watch them pass.** Run the Step 3 commands and the gate. Expected: PASS. Every
  output is byte-identical to BASE (the slots move no bits).
- [ ] **Step 6: Measure (G-R6's ship rule).**
  - Run `$PY $T/o2_compare.py --rss-variants plain,base:<BASE binary>,head --runs-rss 10 --threads
    2,default`, and the same with `--isa dotprod`.
  - Ship bar:
    - YuNet ≤ 1.2× ORT net;
    - every model and cell ≤ min(plain, BASE) + 1 MiB;
    - times within +2%.
  - If another model rises, raise `SLOT_MIN_BYTES` to the smallest value that holds every model, record the
    values tried, and ledger YuNet if it then misses.
- [ ] **Step 7:** Run the task gate, then commit
  `perf(onnx): planned activation slots (learn, plan, replay per input shape) and per-worker conv scratch`.

### Task 5: Thread budget: one calibrated work floor and the 2-thread policy

**Files:**
- Create: `crates/turbonnx-cpu/src/par.rs`
- Modify:
  - `crates/turbonnx-cpu/src/{lib.rs,qgemm.rs,sgemm.rs,conv2d.rs,pool2d.rs,elementwise.rs}`
  - `crates/turbonnx-onnx/src/ops/{softmax.rs,layer_norm.rs,reduce.rs,shape.rs,elementwise.rs}`
  - `crates/turbonnx-onnx/src/ops/resize/*.rs`
  - every site that holds its own split floor today
- Test: `crates/turbonnx-cpu/tests/par.rs`, `crates/turbonnx-onnx/tests/threading.rs`

**Interfaces:**
- Produces:

  ```rust
  #[derive(Clone, Copy, Debug, PartialEq, Eq)]
  pub enum Work { Macs, Elements, Bytes }
  /// 1 below `floor(kind)`; else min(max_parts, work / floor(kind), current_num_threads() * PARTS_PER_THREAD).
  pub fn parts(work: usize, kind: Work, max_parts: usize) -> usize;
  pub fn floor(kind: Work) -> usize;
  ```

- It replaces `PAR_MIN_MACS`, `THREAD_MACS`, `SERIAL_MACS`, `PAR_WORK`, `WELFORD_PAR_MIN`, `GEMV_PAR_MIN`,
  softmax `PAR_MIN`, `MIN_COLUMNS_PER_THREAD` and the elementwise floor.
- Default threads stay rayon's (`available_parallelism`). The lone-run hand-off stays unless Step 5 measures
  a loss at 2T (G-R7).

- [ ] **Step 1: Failing tests.**
  - `par.rs::parts_is_one_below_floor_and_grows_above`: for each `Work`, `parts(floor−1) == 1`,
    `parts(floor) ≥ 1`, and `parts(64·floor, _, usize::MAX)` is capped by threads × `PARTS_PER_THREAD`.
  - `par.rs::one_thread_means_one_part`: inside a 1-thread pool, every `parts(...) == 1`.
  - `threading.rs::floor_boundary_bits_identical`: for Sgemm, qgemm, depthwise, the elementwise binary,
    softmax rows and LayerNorm rows, at work = floor − 1, floor and floor + 1, outputs are equal by to_bits
    at 1 thread and 8 threads.
  - `threading.rs::no_split_constant_outside_par`: a source scan finds no `const` named `*PAR_MIN*`,
    `*SERIAL_*`, `*THREAD_MACS*` or `PAR_WORK` outside `par.rs`.
- [ ] **Step 2: Run and watch them fail.** Run `cargo test $M --release -p turbonnx-cpu --test par` and
  `cargo test $M --release -p turbonnx-onnx --test threading floor_ no_split`. Expected: FAIL.
- [ ] **Step 3: Implement** by routing every split through `par::parts`.
- [ ] **Step 4: Calibrate.**
  - Per `Work` kind, sweep the floor over {16 Ki, 64 Ki, 256 Ki, 1 Mi, 4 Mi} units.
  - Use MiniFASNet, RTMPose, PP-OCRv5 det/rec and RF-DETR fp32: `bench --profile`, 7 interleaved rounds, at
    `RAYON_NUM_THREADS=2` and at default.
  - Pick the floor that minimises the summed default + 2T time of those 5 models without any of the 10 models
    slowing by > 2% at 1T, 2T or default.
  - Record the sweep in the report.
- [ ] **Step 5: Hand-off at 2T.**
  - Make a scratch build with the hand-off disabled, copy the binary out (R-O6), and compare it interleaved
    against HEAD on the 5 models at `RAYON_NUM_THREADS=2`.
  - Keep the hand-off unless it loses on ≥ 3 models by > 2%.
  - The scratch patch is not committed.
- [ ] **Step 6: Run and watch them pass, and run the gate.** Run the Step 2 commands. Expected: PASS, with
  `real_models_thread_invariant` and `_isa_invariant` byte-identical.
- [ ] **Step 7: Measure.**
  - Run `o2_compare.py --threads 1,default` and `--isa dotprod --threads 2` on all 10 models.
  - Targets: MiniFASNet, RTMPose, PP-OCRv5 det and rec at ≤ 1.0× default.
  - E8: `--threads default,6` with every model's default ≤ 1.05× its 6-thread time. Record the table.
- [ ] **Step 8:** Run the task gate, then commit
  `perf(cpu): one calibrated work floor for every kernel split; 2-thread budget policy`.

### Task 6: Erf (NEON, same bits) and Softmax (MLAS port, gated on ORT bit-equality)

**Files:**
- Create:
  - `crates/turbonnx-cpu/src/softmax.rs` (header "Ported from … `compute.cpp`")
  - `tools/softmax_oracle.py`
  - `crates/turbonnx-cpu/tests/data/softmax_ort132_aarch64.bin` (generated, < 1 MiB)
- Modify:
  - `crates/turbonnx-cpu/src/mlas_math.rs` (`erf_in_place` NEON body)
  - `crates/turbonnx-onnx/src/ops/softmax.rs`
  - `NOTICE`
- Test: `crates/turbonnx-cpu/tests/kernels.rs`

**Interfaces:**
- Produces:
  - `pub fn erf_in_place(x: &mut [f32])`: unchanged signature, NEON on `caps().neon`, same bits as
    `erf_f32` per element.
  - `pub fn softmax_rows_f32(x: &mut [f32], row_len: usize, log: bool) -> Result<()>`: rows in parallel via
    `par::parts`, each row computed by MLAS's single-row sequence:
    - `MlasReduceMaximumF32Kernel`;
    - `MlasComputeSumExpF32Kernel`, with its accumulator layout;
    - scale by `1/sum`, or subtract `log(sum)` for log-softmax.
  - `tools/softmax_oracle.py --out <bin>` writes, from ORT 1.32 on this Mac:
    - seeded rows of length {1,2,3,4,5,7,8,15,16,17,64,100,1000,4096}, 32 rows each, including large
      negatives, ties and −Inf entries;
    - Softmax and LogSoftmax, axis −1, opset 13;
    - the inputs and the outputs.

- [ ] **Step 1: Failing tests.**
  - `erf_neon_bits_equal_scalar`: 100,000 seeded values plus NaN, ±Inf, ±0, subnormals and ±0.921875 ± 1 ulp.
    `erf_in_place` equals `erf_f32` per element by to_bits.
  - `softmax_matches_ort_1_32_bits`: on the oracle file, every output equals ORT's by to_bits.
  - `softmax_threads_do_not_change_bits`.
- [ ] **Step 2: Run and watch them fail.**
  - Run `$PY $T/softmax_oracle.py --out crates/turbonnx-cpu/tests/data/softmax_ort132_aarch64.bin`, then
    `cargo test $M --release -p turbonnx-cpu --test kernels erf_neon softmax_`.
  - Expected: FAIL, because `softmax_rows_f32` doesn't exist and the scalar Erf is not yet vectorised.
- [ ] **Step 3: Implement.** Erf first, as its own commit inside the task. Softmax second.
- [ ] **Step 4: Run and watch them pass, and run the gate.** Expected: PASS, with STT argmax 1.000 with the
  optimiser on and off.
  - **G-R11's ship rule.** If `softmax_matches_ort_1_32_bits` can't pass, or STT's argmax moves, remove the
    Softmax kernel, its oracle file and its test (no dead code). Erf ships alone, and the gap is ledgered in
    the report.
- [ ] **Step 5: Measure.** Run `o2_compare.py` in the three columns on RF-DETR ×2 and STT. Targets: Erf ≤ 1.2×
  ORT and Softmax ≤ 1.2× ORT, per op, at 1T.
- [ ] **Step 6:** Run the task gate, then commit `perf(cpu): NEON erf with unchanged bits` and
  `perf(cpu): MLAS softmax, bit-equal to ORT 1.32 on aarch64`.

### Task 7: Conv: Winograd F(2×2,3×3), PRelu / Swish / Add→HardSwish epilogues, MaxPool windows

**Files:**
- Create: `crates/turbonnx-cpu/src/winograd.rs`
- Modify:
  - `crates/turbonnx-cpu/src/{epilogue.rs,pool2d.rs,lib.rs}`
  - `crates/turbonnx-onnx/src/ops/conv/conv.rs`
  - `crates/turbonnx-onnx/src/ops/fused_conv.rs`
  - `crates/turbonnx-onnx/src/optimize/conv.rs`
  - `crates/turbonnx-onnx/src/session.rs` (`NodeCache.winograd`)
- Test:
  - `crates/turbonnx-cpu/tests/conv2d.rs`
  - `crates/turbonnx-onnx/tests/optimize.rs`
  - `crates/turbonnx-onnx/tests/conv_fast.rs`

**Interfaces:**
- Produces:

  ```rust
  pub struct WinogradWeights { /* the 16 transformed [c_out, c_in] matrices as PackedF32 */ }
  pub fn winograd_applies(g: &Conv2dGeom, c_out: usize, group: usize) -> bool; // G-R13 conditions
  pub fn winograd_pack(w: &[f32], c_out: usize, c_in: usize) -> Result<WinogradWeights>;
  pub fn winograd_3x3_f32(x: &[f32], w: &WinogradWeights, bias: Option<&[f32]>, z: Option<&[f32]>,
                          g: &Conv2dGeom, ep: &Epilogue, out: &mut [f32]) -> Result<()>;
  // epilogue.rs: Epilogue gains
  //   PRelu(std::sync::Arc<[f32]>)   per-channel slope, len == C_out
  //   Swish                          y = x · sigmoid(x), MLAS logistic
  ```

  - Add → HardSwish uses the existing FusedConv residual `z` with `activation = HardSwish`. Step 1's census
    finds which O2 condition refuses it today.
  - `NodeCache.winograd: Option<WinogradWeights>` is built at load only when `winograd_applies` and the node
    is not in `feeds_dynamic_quantize`.
  - Passes: `conv_prelu` and `conv_swish`, each with a `TURBONNX_DISABLE_OPT` name, plus `winograd`.

- [ ] **Step 1: Census (into the report).**
  - Per model: the number of 3×3 dense convs that meet G-R13, and their share of Conv ms.
  - Each PRelu, Sigmoid·Mul pair and HardSwish after a conv's Add, with the condition that blocks fusion
    today.
  - MaxPool window shapes per model.
- [ ] **Step 2: Failing tests.**
  - `winograd_matches_direct_conv`:
    - seeded C_in and C_out ∈ {32,33,64,128}, H and W ∈ {8,9,15,16,57}, explicit and SAME pads;
    - every `Epilogue` and a residual `z`;
    - checked against the im2col + Sgemm conv at rtol 1e-5 / atol 1e-6.
  - `winograd_refuses_outside_its_class`: stride 2, dilation 2, group 2, C_in 31 and output 7×7 each make
    `winograd_applies` false, and the conv still works.
  - `winograd_threads_do_not_change_bits`.
  - `fused_prelu_swish_hardswish_match_unfused`: per pass, with rtol 1e-5 against `TURBONNX_DISABLE_OPT=<pass>`
    and the expected rewrite counts.
  - `near_miss_epilogues_do_not_fuse`:
    - a PRelu slope of shape `[1]` broadcast over H;
    - a Swish whose Mul reads a different value;
    - an Add with a second consumer.

    Each gives 0 rewrites and the same outputs.
  - `max_pool_windows_bit_identical_with_nan`: the new 2×2 and 3×3 stride-2 paths against the general path,
    with NaN inputs, so the ruled NaN rule holds.
- [ ] **Step 3: Run and watch them fail.**
  - Run `cargo test $M --release -p turbonnx-cpu --test conv2d winograd_ max_pool_windows`.
  - Run `cargo test $M --release -p turbonnx-onnx --test optimize fused_prelu near_miss_epilogues`.
  - Expected: FAIL.
- [ ] **Step 4: Implement.** The input and output transforms are NEON on `caps().neon`, with a portable
  version for `scalar`. The 16 products run on Sgemm. The tile working set is ≤ 32 KiB per thread (G-R8).
- [ ] **Step 5: Run and watch them pass, and run the gate.** Expected: PASS. Real models meet the f32 bars.
  `real_models_isa_invariant` and `_thread_invariant` hold, because Winograd's bits are the same at every
  level by X-R4.
- [ ] **Step 6: Gate Winograd (G-R13).**
  - Measure Winograd against im2col + Sgemm on the census's shape classes, in both Mac modes.
  - Keep it only where it is ≥ 1.15× faster and every model bar holds. Otherwise remove the `winograd` wiring,
    keep the kernel out of the tree, and ledger the result for X1.
  - Then run `o2_compare.py` in the three columns on AuraFace, RTMPose, YuNet and PP-OCR ×3.
- [ ] **Step 7:** Run the task gate, then commit
  `perf(cpu): Winograd F(2x2,3x3) for dense 3x3 convs; PRelu, Swish and Add-HardSwish conv epilogues; MaxPool windows`.

### Task 8: Attention MatMul on own Sgemm, and data movement

**Files:**
- Modify:
  - `crates/turbonnx-onnx/src/ops/matmul.rs`
  - `crates/turbonnx-onnx/src/ops/shape.rs` (Tile, Concat)
  - `crates/turbonnx-onnx/src/ops/elementwise.rs` (Where)
  - `crates/turbonnx-onnx/src/session.rs` (bookkeeping, if the profile names it)
- Test: `crates/turbonnx-onnx/tests/kernels_fast.rs`

**Interfaces:**
- Produces:
  - A MatMul whose B is not a constant runs on `turbonnx_cpu::Sgemm` with B packed per call
    (`PackedF32::new`) when `m·n·k ≥ par::floor(Work::Macs)` and the node is not in the DQL mask. Batched
    MatMuls are split over the batch through `par::parts`.
  - Tile, Where and Concat get contiguous-run fast paths, for runs of the innermost block ≥ 64 elements, with
    the general path for the rest.
  - Results:
    - Tile, Where and Concat are bit-identical to today;
    - the MatMul changes bits only on the nodes it newly routes, within the f32 bars.

- [ ] **Step 1: Failing tests.**
  - `activation_matmul_routes_to_own_sgemm`: `turbonnx_cpu::sgemm_calls()` (`sgemm.rs:64`) rises for a MatMul with two
    non-constant inputs. Its outputs match the `gemm` crate's at rtol 1e-6.
  - `activation_matmul_feeding_dql_stays_on_gemm_crate`: `sgemm_calls()` is unchanged.
  - `tile_where_concat_fast_paths_bit_identical`: a seeded shape sweep against the general path kept as a test
    helper, including zero-size dims and broadcast `Where` conditions.
  - `threads_do_not_change_bits` for each of the four.
- [ ] **Step 2: Run and watch them fail.** Run `cargo test $M --release -p turbonnx-onnx --test kernels_fast
  activation_matmul tile_where`. Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run and watch them pass, and run the gate.** Expected: PASS, with STT argmax 1.000 with the
  optimiser on and off.
- [ ] **Step 5: Measure.** Run `o2_compare.py` in the three columns on RF-DETR ×2 and STT. Targets: MatMul
  ≤ 1.05× ORT, and Tile, Where and Concat ≤ 1.5× ORT, per op.
- [ ] **Step 6:** Run the task gate, then commit
  `perf(onnx): own Sgemm for activation MatMuls; contiguous Tile, Where and Concat`.

### Task 9: Transpose cancel (measurement-gated) and the widened LayerNorm matcher

**Files:**
- Create:
  - `tools/transpose_census.py`
  - `crates/turbonnx-onnx/src/optimize/transpose.rs` (only if Step 1 says go)
- Modify: `crates/turbonnx-onnx/src/optimize/{mod.rs,layer_norm.rs}`
- Test: `crates/turbonnx-onnx/tests/optimize_transformer.rs`

**Interfaces:**
- Produces:
  - `tools/transpose_census.py --model <onnx> --profile <bench json>`. It lists inverse Transpose pairs that
    have only pushable ops between them (Cast, unary, broadcast binary, keepdims ReduceMean), with their
    turbonnx ms.
  - The pass `transpose_cancel` (go only), with `TURBONNX_DISABLE_OPT=transpose_cancel`. It pushes a
    Transpose through the pushable ops, rewriting broadcast operands and reduce axes, and removes the inverse
    pair. It is ORT `TransposeOptimizer`'s core.
  - The pass `layer_norm` is widened to the patterns ORT 1.32 fuses in PP-OCRv5 rec, with
    `layer_norm_fusion.cc`'s conditions mirrored. It emits a standard LayerNormalization, and any residual Add
    stays separate (G-R15).

- [ ] **Step 1: The G-R14 gate.**
  - Run the census on STT and RF-DETR (fp32 and int8) at default threads and at N1-2T.
  - Go only if the removable Transpose ms is ≥ 25% of that model's remaining gap to 1.0× in some column.
  - Write the numbers and the decision in the report. **No go: skip Steps 2–5 for `transpose_cancel`**, and
    ledger it.
- [ ] **Step 2: Failing tests.**
  - `ppocr_rec_layer_norms_fuse`: the rewrite count on `ppocr_v5_rec_deva` is 5, matching ORT's pattern count,
    and the outputs meet the f32 bars.
    - It is `#[ignore]` and in the gate.
    - The test's doc comment lists ORT's 3 LayerNormalization + 1 SkipLayerNormalization.
  - `layer_norm_non_last_axis_does_not_fuse`.
  - Go only:
    - `transpose_pair_cancels_through_cast_and_reduce`: a small model `X → Transpose[0,2,1] → Cast → ReduceMean
      (axis −1, keepdims) → Sub → Transpose[0,2,1]` has 0 Transposes after the pass, and its outputs are
      bit-identical. The arithmetic is unchanged; only the axes are renamed.
    - `transpose_near_miss_does_not_cancel`: a non-inverse permutation, or a middle value with a second
      consumer, gives 0 rewrites.
- [ ] **Step 3: Run and watch them fail.** Run `cargo test $M --release -p turbonnx-onnx --test
  optimize_transformer layer_norm transpose_ -- --include-ignored`. Expected: FAIL.
- [ ] **Step 4: Implement.**
- [ ] **Step 5: Run and watch them pass, and run the gate.** Expected: PASS, with STT argmax 1.000 with the
  optimiser on and off. Under go, run the gate twice: once with `transpose_cancel` on and once with it off.
- [ ] **Step 6: Measure.** Run `o2_compare.py` in the three columns on PP-OCRv5 rec, STT and RF-DETR ×2.
- [ ] **Step 7:** Run the task gate, then commit
  `perf(onnx): fuse the LayerNorm forms ORT fuses in PP-OCRv5 rec` and, under go,
  `perf(onnx): cancel inverse Transpose pairs (TransposeOptimizer core)`.

### Task 10: Acceptance: three speed columns, memory, invariance, docs, 0.4.0

**Files:**
- Create: `docs/bench/g1.md`
- Modify:
  - `README.md` ("Speed and memory", numbers from g1.md only)
  - `CHANGELOG.md` (`0.4.0 — unreleased`)
  - every crate `Cargo.toml` (`version = "0.4.0"`) and `Cargo.lock`
  - `docs/bench/o2.md` (a pointer line to g1.md)
  - `NOTICE`

**Interfaces:** consumes everything above.

- [ ] **Step 1: Invariance and E1.**
  - Run `cargo test $M --release -p turbonnx-onnx -- --ignored` (the gate). Expected: all pass, including
    `real_models_isa_invariant` over `scalar`, `neon`, `dotprod` and `i8mm`, and `_thread_invariant`.
  - Run `TURBONNX_ISA=<l> cargo test $M --workspace --release` for `l` in `scalar`, `neon` and `dotprod`.
    Expected: green.
  - Run the `cargo llvm-cov` union from Task 1 Step 5 again. Expected: every arm hit. Record the table.
- [ ] **Step 2: Speed** (machine as idle as possible, uptime recorded per model, 7 interleaved rounds).
  - Full M2: `$PY $T/o2_compare.py --threads 1,default --gate 1.0 --max-load 3 --max-wait 1800`.
  - N1-2T: `$PY $T/o2_compare.py --isa dotprod --threads 2 --gate 1.0 --max-load 3 --max-wait 1800`.
  - Repeat both once (a second pass), as O2 did. A model counts as within a bar only if it is within it in
    both passes.
  - E8: `--threads default,6`, with every model's default ≤ 1.05× its 6-thread time.
- [ ] **Step 3: Memory.**
  - Run `$PY $T/o2_compare.py --rss-variants plain,base:<727266c binary>,head --runs-rss 10 --threads
    2,default`, and again with `--isa dotprod`.
  - The 727266c binary is built and copied out by R-O6, and its md5 is recorded.
  - Bars: load + 1 run ≤ 1.2× ORT net on all 10 models in both modes (stretch ≤ 1.0×); after 10 runs ≤ load +
    1 run + 1 MiB; load peak ≤ 1.3× weights + 30 MiB.
  - Build the 1 GB fit table (G-R10).
  - Only if the user approved a container (spec, Needs the user, item 1): in a `--cpus 2 --memory 4g` Linux arm64
    container, run `turbonnx isa`, the gate suite and the RSS variants, and record VmHWM. Otherwise g1.md
    says that run was not made.
- [ ] **Step 4: Write `docs/bench/g1.md`**, in o2.md's shape:
  - **Result in one screen:**
    - the three speed columns against 1.0× and 0.8×;
    - the RSS bars in both modes;
    - invariance and E1/E8.
  - **Machine and conditions.**
  - **The generated tables**, verbatim.
  - **The repeat pass.**
  - **Misses and their next kernels:** the top-3 gaps and a lever each.
  - **The dotprod efficiency** (Task 2) and the Winograd and Softmax gate outcomes.
  - **The memory three-way table** and the fit table.
  - **"Real Graviton2 (t4g): UNVERIFIED".** What the Mac modes can and cannot stand for (G-R9), and P1's
    mandatory real-host checklist, items 1–5.
  - **"Linux/glibc: UNVERIFIED"** (G-R10).
  - **Bits:** the complete list of G1's bit changes against 0.3.0 with the optimiser off, each with its task
    and commit:
    - Winograd convs;
    - the newly routed MatMuls;
    - the LN matcher;
    - Softmax, if shipped;
    - Transpose cancel, if go.

    Checked by the R-O6 method at the task checkpoints that change bits, against 727266c: binaries copied out,
    `cargo clean -p` between them, md5s differ.
- [ ] **Step 5: README, CHANGELOG and version.**
  - **CHANGELOG `0.4.0 — unreleased`:**
    - Added: `TURBONNX_ISA`, `turbonnx isa`, the SDOT kernel, the slots, `par`, Winograd, the epilogues, the
      Softmax port if shipped, and the harness flags.
    - Changed: the bits list from Step 4, and the arena replaced by slots.
    - Known gaps: every remaining miss, with its lever. Real t4g and glibc are UNVERIFIED.
  - **Version:** 0.4.0 in every crate. `turbonnx --version` and the User-Agent follow `CARGO_PKG_VERSION`.
  - **Gates:** run the task gate, and `cargo tree -e normal,build,dev --target all | grep -E "cc |cmake|bindgen"`
    with expected empty output.
- [ ] **Step 6:** Commit `docs: G1 ARM speed and memory results; 0.4.0`. Do not tag: tagging is the user's
  call.

---

## Spec coverage (self-review)

| Spec item | Where |
|---|---|
| G-R1 forcing via `TURBONNX_ISA`, shared `isa` module, refusals | Task 1 |
| G-R2 N1 masks i8mm; source scan | Task 1 |
| G-R3 byte-identical across levels | Task 1 (`real_models_isa_invariant`), gate in every task, Task 10 Step 1 |
| G-R4 MLAS N1 SDOT port, two layouts, efficiency and ≥ 1.25× bar | Task 2 |
| G-R5 DQL → packed A, f32 epilogue, small-M split, shared-DQL census | Task 3 |
| G-R6 slots: learn, plan, replay; scratch; three-way measurement and ship rule | Task 4, Task 10 Step 3 |
| G-R7 2-thread policy, one floor, hand-off check, E8 | Task 5, Task 10 Step 2 |
| G-R8 N1-sized blocking | Task 2 (strides), Task 7 (Winograd tile) |
| G-R9 speed modes, pessimistic int8 label, UNVERIFIED t4g, P1 checklist | Task 1 Step 6, Task 10 Steps 2 and 4 |
| G-R10 macOS memory, glibc UNVERIFIED, fit table | Task 4, Task 10 Steps 3 and 4 |
| G-R11 Erf same bits; Softmax gated on ORT bits | Task 6 |
| G-R12 DQL rule kept; STT conv gap ledgered | Global Constraints, Task 8 test, Task 10 Step 4 |
| G-R13 Winograd gated, epilogues, MaxPool, NCHWc rejected | Task 7 |
| G-R14 Transpose cancel gated at 25% of the remaining gap; Kaggle isolation check dropped | Task 9 Step 1 |
| G-R15 LN matcher for PP-OCRv5 rec | Task 9 |
| G-R16 invariance and fallbacks unchanged | Global Constraints, every task's threads test |
| G-R17 order | Tasks 0–10 |
| G-R18 harness flags, unprofiled totals, guards in the gate | Task 1, Task 4, Global Constraints |
| G-R19 cargo-llvm-cov | Task 1 Step 5, Task 10 Step 1 |
| Carry-in N1–N4, N7, N8; N5/N6 to X1 | Task 0 |
| 0.4.0, CHANGELOG, g1.md, no tag | Task 10 |
