# G1: ARM speed and memory (Apple M2 and AWS Graviton2): design (2026-12-08)

> Inputs:
> - `docs/bench/o2.md` (the misses, the top-3 per-op gaps per model, the levers, the x86 section),
>   `docs/bench/o2-repeat.md` and CHANGELOG 0.3.0 "Known gaps";
> - the O2 spec and plan, the O2 ledger (`.superpowers/sdd/2026-12-07-turbonnx-o2-cpu-speed/`
>   `progress.md`, `global-constraints.md`, `final-rereview.md`) and
>   `<notes>/RULINGS-O2-2026-12-08.md`;
> - `<notes>/turbonnx-roadmap-v2-2026-12-08.md` (the G1 carry-in sections and E1–E10);
> - the X1 spec and plan (`<notes>/2026-12-08-x1-x86-speed-design.md`,
>   `2026-12-08-turbonnx-x1-x86-speed.md`), cited as X-R1…X-R24;
> - the code at 727266c (v0.3.0), read-only;
> - MLAS v1.32.0 `qgemm_kernel_udot.cpp`, `qgemm_kernel_sdot.cpp`, `aarch64/QgemmU8X8KernelUdot.S`,
>   `aarch64/QgemmS8S8KernelSdot.S` and `platform.cpp:930-1090`.

## Intent

A primary deployment target is AWS Graviton2 `t4g.medium` hosts: 2 vCPU, 4 GB, about 1 GB free. These are
the OCR and face/vision worker hosts.
Graviton2 is a Neoverse N1: NEON and dotprod, with **no** i8mm, bf16, SVE or SME. The dev Mac (M2 Pro) has
i8mm, bf16 and dotprod.

The user asked to "make fastest". From X1 on the speed bar is to **beat** ORT (≤ 1.0×, stretch ≤ 0.8×), and
G1 adopts that bar on aarch64. G1 also inherits O2's documented misses: 11 speed misses at 1.10×, and YuNet's
memory at 1.94× ORT net.

The user chose to "skip real hardware". G1 proves correctness on the Mac with every M2-only feature forced off,
so the Mac runs the N1 feature set. It measures speed on the Mac in two modes: full M2, and N1 features with a
2-thread budget. **Real t4g speed and memory stay UNVERIFIED** and are labelled so in every G1 doc. A real-host
check is mandatory before any product switches over (milestone P1).

## What O2 left on aarch64

Gate pass (`docs/bench/o2.md`, ORT unprofiled), gap = turbonnx ms − ORT ms from the profiled per-op tables.

| Model | ×ORT 1T | ×ORT default | RSS ×ORT net | Largest gaps (1T; default) | G1 task |
|---|---|---|---|---|---|
| YuNet | 1.15 | 0.94 | **1.94** | Conv +2.3, MaxPool +0.9 | 4, 7 |
| AuraFace | 1.16 | 1.08 | 0.74 | Conv +66.8; PRelu +1.7 | 7 |
| MiniFASNet v2 | 0.96 | **1.93** | 0.70 | ; Conv +1.2 (49 convs < 0.1 ms each) | 5 |
| RTMPose-t | 1.24 | **2.37** | 1.07 | Conv +4.5; Conv +7.8, Sigmoid +0.9 | 5, 7 |
| RF-DETR nano fp32 | 1.17 | 1.36 | 0.83 | Softmax +41.0, MatMul +32.2, Erf +24.9; Add +15.4 | 5, 6, 8 |
| RF-DETR nano int8 | **1.48** | **2.12** | 0.79 | MatMulInteger +50.2, Softmax +40.6, Erf +27.5; MatMulInteger +30.0, DQL +5.4 | 2, 3, 6, 8 |
| PP-OCRv6 det | 0.98 | 0.96 | 1.09 | ; ConvTranspose +5.0, Mul +2.8 | 4, 5 |
| PP-OCRv5 det | 0.93 | 1.12 | 1.06 | ; Conv +3.4, HardSwish +2.7, Mul +2.2 | 4, 5, 7 |
| PP-OCRv5 rec deva | 0.83 | 1.42 | 0.70 | ; Conv +5.5, HardSwish +1.8, Mul +1.4 | 5, 7, 9 |
| STT int8 | 1.07 | 1.07 | 0.89 | MatMulInteger +59.1, Erf +36.8, Conv +29.8, Softmax +28.6, Transpose +12.5 | 2, 3, 6, 9 |

Two facts from the code decide most of G1:

1. **Only the int8 GEMM looks at CPU features today.** `qgemm.rs:83-102` calls `is_aarch64_feature_detected!`
   for `dotprod` and `i8mm`. Every f32 NEON path (`sgemm/neon.rs`, `conv2d.rs`, `pool2d.rs`, `mlas_math.rs`) is
   compiled in under `cfg(target_arch = "aarch64")` with no run-time switch. No kernel uses bf16, fp16, SVE or
   SME. So on aarch64, "N1 features" means: the int8 GEMM runs SDOT, never SMMLA.
2. **Today's SDOT kernel is a reader of the SMMLA layout** (`qgemm/dotprod.rs`). It packs each A row's 8 k bytes
   twice, reloads B for each half-tile, and folds pairs with `ADDP`. That is twice the loads per multiply-add of
   MLAS's N1 kernel, `MlasGemmU8X8KernelUdot` (`QgemmU8X8KernelUdot.S`: by-element `udot`, A packed 8 rows × 4 k,
   B packed 4 k × 8 columns, 16 accumulators, no fold; strides M 24, N 128, K 256). ORT on a Graviton2 runs
   exactly that kernel (`platform.cpp:938-943`). On the Mac, ORT runs UMMLA/SMMLA instead.

## Goals (bars)

- **Speed: beat ORT.** Each of the 10 models, median ≤ **1.00×** ORT 1.32 (CPUExecutionProvider), with a
  stretch target of ≤ **0.80×**. Both sides are timed unprofiled and interleaved, as in O2's fixed tool. Three
  columns are gated:
  - full M2: native ISA, 1 thread;
  - full M2: native ISA, default threads;
  - N1-2T: `TURBONNX_ISA=dotprod` and `RAYON_NUM_THREADS=2`, against ORT with `intra_op_num_threads=2`
    (G-R9).

  A model that misses is ledgered with its top-3 gaps and the lever that would close each one. The bar is
  never loosened (the O2 rule).
- **Memory.** The O2 bars hold in both modes:
  - load + 1 run ≤ 1.2× ORT net, with a stretch of ≤ 1.0×;
  - load peak ≤ 1.3× the weight bytes + 30 MiB.

  New: RSS after 10 runs ≤ RSS after load + 1 run + 1 MiB (no growth). YuNet must meet 1.2×.
- **Correctness.** The O2 bars are unchanged:
  - node tests: rtol 1e-3 / atol 1e-5;
  - f32 models: rtol 1e-3 / atol 1e-4;
  - int8 models: rtol 1e-2 / atol 1e-2, with `int_nodes` exact;
  - integer and bool outputs: exact;
  - STT: per-frame argmax 1.000 against the fixture.
- **Bits.**
  - Results are bit-identical at 1 thread and at N threads (unchanged).
  - New: they are bit-identical under every forced ISA level the Mac can run (G-R3).
- **Reported, not gated:**
  - the dotprod int8 kernel's efficiency against a measured SDOT peak (G-R4);
  - the 1 GB fit table for the product sets (G-R10);
  - the list of what P1's real-host check must measure.

## Non-goals

- Real Graviton hardware, cloud time and any t4g measurement (the user's call, 12-08).
- x86 (X1). X1 inherits `turbonnx_cpu::isa`, Winograd and the planned buffer from G1 (G-R1, G-R13, G-R6).
  - **Deferred to X1: the indirect (im2col-free) conv (G1 Task 7, item C).** Not built, and its 1.15× gate
    was **not run**: no prototype was measured. G1 judged it on a ceiling only, the whole conv node against
    the GEMM alone on the same product (what any im2col-free method could at most remove):
    - RTMPose 7×7 s1 (384→17, 8×6 output, K = 18,816): 6.61× at 1T, **10.9×** at default threads.
    - Tiny-Cin first layers and small 3×3 convs: YuNet 3×3 s2 (C_in 3) 2.20× / 3.70×; RTMPose 3×3 s1
      C_in, C_out < 32 1.66× / 3.41×; RTMPose 3×3 s2 1.59× / 3.20×; PP-OCRv5 det 3×3 s2 2.13× / 3.00×.
    - Others: AuraFace 3×3 s2 1.34× / 1.79×, PP-OCRv6 det 3×3 s2 1.18× / 1.35×; PP-OCRv6 det 7×7, 5×5 and
      2×2 s1 and PP-OCRv5 det 3×3 C_out < 32 at 1T are below 1×, where the tiled im2col beats one GEMM.
    - It needs NHWC (or NCHWc): an indirect conv points each `(pixel, ky, kx)` at C contiguous channels.
      In NCHW the only im2col-free form packs Sgemm's B panels straight from X, which G1 Task 8e measured
      8–15% slower at 1T and up to 2.5× slower at 10 threads than im2col into a row-major tile.
- SVE/SVE2, SME/SME2, bf16 and fp16 arms: Graviton2 lacks them, and Graviton3+ and M4 belong to X2.
- An ARMv8.0 int8 kernel without dotprod, for old phones (X2). Below dotprod the int8 GEMM runs scalar.
- The LLM paths (L2b).
- Changing the STT aarch64 bar or the DQL rule (G-R12).

## Anti-goals (a failure even if it gets faster)

- A forced level that runs an instruction above itself. This includes a kernel that detects a feature on its
  own and bypasses the cap.
- An int8 result that differs from exact wrapping i32 arithmetic.
- A result that changes with the thread count or the ISA level, except as named under G-R3.
- A memory change that leaves any model above plain allocation, at load + 1 run or after 10 runs.
- A cargo feature or a second build to reach a forced mode (G-R1).
- Any C or C++ at build time, a global `-C target-cpu`, or rustflags.

## Constraints

- O2's Global Constraints hold:
  - pure Rust, `MIT OR Apache-2.0`;
  - port headers and NOTICE;
  - read-only fixtures and ORT source;
  - R-O5: one shared `CARGO_TARGET_DIR` and a 10 GiB disk floor;
  - R-O6: copy each BASE and HEAD binary out right after its build, and `cargo clean -p` the workspace crates
    between them.
- E1–E10 are exit criteria for everything G1 adds. E3 adds nothing, because G1 adds no parser.
- Allowed tooling, all official components or pinned crates, as O2 allowed `rustup target add`:
  - `rustup target add aarch64-unknown-linux-gnu`, for clippy only, so Linux-only `cfg` breakage shows without
    hardware;
  - `rustup component add llvm-tools-preview` and `cargo install cargo-llvm-cov --locked`, for E1's coverage
    proof.

## Approaches considered

1. **Run-time levels in one binary, with the N1 set as a forced level, kernels ported from MLAS's N1 path, and
   the remaining per-model levers in gap order. (Chosen.)**
   - Uses X1's dispatch design (X-R1, X-R13), so one mechanism serves both arches.
   - Correctness reaches every level on the Mac, and speed modes are env settings on one binary.
2. **A cargo feature `n1` that compiles out i8mm.** Rejected:
   - it is a second binary in the shared target dir (the R-O6 trap);
   - the forced mode would not be the code that ships;
   - it cannot test `TURBONNX_ISA` refusals.
3. **QEMU or a Linux arm64 container as the N1 stand-in.**
   - QEMU's `-cpu neoverse-n1` would give real feature masking, but no speed figure and a heavy setup.
   - A Linux arm64 container (Kiri) would add glibc and cgroup behaviour, but it is not installed (see Needs the
     user).
   - Neither is needed for correctness, because levels mask in-process. Not chosen.
4. **NCHWc conv layout for AuraFace**, ORT 1.32's ARM64 `SconvNchwcKernelNeon`. Rejected, for the same reasons
   as X1's approach 3: a layout pass, reorder nodes and a second conv family. Winograd (G-R13) is the shared
   lever instead.

## Rulings

Format: `Ruling: <what> — <why> — <cost if wrong>`.

### Feature forcing and bits

- **G-R1. Ruling:** Feature forcing is `TURBONNX_ISA` at run time only, through one module,
  `turbonnx_cpu::isa`. G1 creates it with X1 Task 2's interface (X-R1, X-R13).
  - Interface:
    - `Level { Scalar, Neon, Dotprod, I8mm, Avx2, AvxVnni, Avx512, Avx512Vnni, Amx }` with `parse` (trims,
      lower-cases), `name` and `arch`;
    - `Caps`;
    - `detected()`, `caps()`, `check_env()`, `levels_available()`, and `#[doc(hidden)] override_level()` for
      in-process tests.
  - Levels:
    - The aarch64 chain is `scalar < neon < dotprod < i8mm`. **The N1 set is `dotprod`**: no alias, one name
      per level.
    - The effective level is `min(forced, detected)`.
  - Refusals: an unknown or empty value, or a level of the other arch (`avx2` on aarch64), makes
    `Session::new` return `Err(Unsupported("TURBONNX_ISA=<v>: …"))`, naming this arch's levels. Direct
    `turbonnx-cpu` callers get the scalar level for an unknown value, as X-R13 says.
  - No cargo feature or test-only build flag.
  - G1 builds only the aarch64 `Caps` fields (`neon`, `dotprod`, `i8mm`). X1 Task 2 adds the x86 fields,
    their detection and `multiversion!`, and keeps the rest unchanged.

  — Why:
  - One binary means the forced mode is the code that ships, and an ISA A/B needs no rebuild, so the R-O6
    trap cannot occur.
  - X1 extends the module rather than writing a second one.
  - A typo fails at once instead of running a silent slowdown.

  — Cost if wrong: if a site escaped the cap, "N1 mode" would run SMMLA unnoticed. G-R2's source scan, the
  `turbonnx isa` report and E1's coverage run guard against that.
- **G-R2. Ruling:** In N1 mode (`dotprod`), i8mm is masked, together with every feature above it. `Caps` has
  fields only for features a kernel uses: neon, dotprod and i8mm.
  - bf16, fp16, SVE and SME are used by no kernel, so there is nothing to mask. `turbonnx isa` lists them
    under "detected, unused".
  - A source-scan test guards it:
    - every `#[target_feature(enable = …)]` in `turbonnx-cpu` and `turbonnx-onnx` names a feature in the
      level chain;
    - `is_aarch64_feature_detected!` appears only in `isa.rs`. `turbonnx-llm`'s TLS crypto check in
      `fetch/hub.rs` is allow-listed by path, because it is not a kernel.

  — Why: forcing off a feature no kernel uses proves nothing, and the scan stops a future bf16 or SVE arm from
  escaping the cap — Cost if wrong: none for the N1 set. N1 has fp16 arithmetic, which M2 also has and no
  kernel uses.
- **G-R3. Ruling:** Bits under forced levels.
  - Integer paths are exact at every level.
  - Whole models are **byte-identical** across `i8mm`, `dotprod`, `neon` and `scalar`, on all 37 outputs of
    the 10 models, f32 included. This holds because:
    - the int8 GEMM is exact;
    - `neon` and `scalar` switch only the leaf kernels (Sgemm tile, depthwise, pooling, elementwise) between
      NEON and their portable versions, which compute the same per-output FMA chain (X-R4);
    - whether a node runs on own Sgemm or the `gemm` crate stays a per-arch routing decision, not a per-level
      one.
  - A new gate guard, `real_models_isa_invariant`, checks it.
  - A portable leaf that differs is a bug, and Task 1 fixes it. If the fix is out of reach, the leaf is named
    in `docs/bench/g1.md` with its measured difference, which must sit within the f32 bars, and ledgered for
    X1.

  — Why:
  - The user asked for integer bit-identity and f32 within the bars. Bit-identity is free here, and it is
    stronger.
  - It makes the Mac the local oracle for the portable code x86 runs today.

  — Cost if wrong: Task 1 grows by one leaf fix per difference.

### The int8 engine for Graviton2

- **G-R4. Ruling:** The dotprod int8 path is a port of MLAS's N1 blocking.
  - **Kernel.**
    - It uses by-element `sdot vacc.4s, vb.16b, va.4b[i]`, written as `asm!` as today, because `vdotq_laneq`
      is not stable at MSRV 1.89.
    - The tile is 8 rows × 8 columns, with 16 accumulators and no fold.
    - k is consumed 8 per step, as two 4-deep sub-steps.
    - There are row tails for m = 1, 2 and 4, as `QgemmU8X8KernelUdot.S`.
  - **Packing.**
    - A is packed per call as `[k/4][8 rows][4 bytes]`.
    - B is packed at load as `[k/4][8 columns][4 bytes]`.
    - Cache blocking follows MLAS's `Strides { M 24, N 128, K 256 }`.
  - **Signedness.** The all-i8 sign shift (u8 → `x − 128`) and the correction terms stay, so one SDOT kernel
    serves all four sign pairs. MLAS uses UDOT for u8. The sums are equal because both are exact.
  - **Layout choice.**
    - `pack_b` picks the layout from `caps()` at pack time: `i8mm` keeps today's SMMLA layout; anything lower
      packs the SDOT layout.
    - `PackedB` records its layout.
    - `qgemm(isa, …)` with an ISA that can't read the layout runs the scalar kernel, which reads both layouts.
      It never panics (X1 Review Focus 5).
  - **Bars.**
    - Exact against the scalar reference over E4's sweep, ≥ 10,000 cases per arm.
    - Reported: efficiency = kernel multiply-adds per second ÷ a register-only SDOT loop's rate on the same
      core. Target ≥ 0.75 on STT's `[149,1024]×[1024,4096]` at 1T.
    - Gated: ≥ 1.25× today's dotprod path on the STT and RF-DETR int8 MatMulInteger shapes.

  — Why:
  - Graviton2 runs only this path, and Q1 will make every target model int8 there.
  - ORT on N1 runs MLAS's Udot kernel, so matching its instruction mix (8 loads per 32 SDOT, against 16 plus
    the folds today) is the way to beat it.
  - MLAS's N1 kernel cannot run on the Mac, because ORT has no feature override. Efficiency against the
    core's own SDOT peak is the measure that carries over to N1.

  — Cost if wrong: if the port loses to today's kernel on any gated shape, today's kernel stays for that
  shape class, and the miss is ledgered.
- **G-R5. Ruling:** The int8 node path stops materialising its intermediates. This applies on both ISAs.
  - **DynamicQuantizeMatMul quantises straight into packed A.** One min/max pass, then one quantise-and-pack
    pass. There is no u8 tensor and no separate pack.
  - **The i32 result is never stored.** Cast → Mul(scale) → Add(bias) becomes a qgemm f32 epilogue:
    `(acc as f32) * s + bias`, with `s` computed first as the unfused graph does (the O2 rule).
  - **The qgemm work split is re-tuned for m ≤ 300** at 2T and at default threads.
  - **DQL's own kernel is tuned** (7.1 ms for 28 nodes against ORT's 1.7).
  - **A DQL shared by several MatMulIntegerToFloat nodes** gets a packed-A value only if Task 3's census shows
    shared DQLs feed most of RF-DETR int8's 103 MatMulInteger nodes. Otherwise it is ledgered.

  — Why: the outputs are bit-identical, because the quantisation rounding is unchanged and the epilogue is the
  same f32 operations in the same order. It removes the per-call packing that O2 measured on 103 small-M
  nodes — Cost if wrong: none for bits. If the census is low, RF-DETR int8 keeps some of its pack cost.

### Memory

- **G-R6. Ruling:** YuNet's memory is fixed with a planned activation buffer, ORT's "memory pattern", built as
  session **slots** that replace the O2 size-class arena. It has three phases.
  - **Learn**, on the first run of an input-shape key:
    - Every value and every routed kernel scratch buffer of ≥ 64 KiB takes a free slot of its dtype by bounded
      best fit. The bound is O2's 2× rule: a slot of at least the request and at most twice it. *(Amended 2026-12-09,
      Task 4 I2: 4×, `LEARN_FIT = 4`.)* If none fits,
      it takes a new slot.
    - A slot is never freed during a run, so no freed block goes back to libmalloc mid-run.
    - Size, birth node and death node (from `compute_drop_plan`) are recorded per value.
  - **Plan**, at the end of that run:
    - First-fit-decreasing interval packing of the recorded values, with the learned slots as the bins.
    - Slots left empty are freed.
    - The learned assignment is itself a feasible plan, so the plan's bytes ≤ the learned bytes, by
      construction.
  - **Replay**, on later runs with that key:
    - Each value goes straight to its planned slot.
    - Each request's size is checked against the plan. A mismatch can happen, because data-dependent ops can
      change sizes under the same input shapes. That value then falls back to learn-mode allocation, and the
      key is re-planned after the run. A wrong-sized buffer is never handed out.
  - **Rules around it:**
    - Keys are the input shapes and dtypes, at most 4 per session (LRU).
    - A new key learns with the existing slots as its first free pool.
    - Graph outputs never stay slot-backed: an output leaves with its block, and the slot is re-made.
    - A run that finds the slots checked out by another run allocates plainly (concurrent callers).
    - `TURBONNX_ARENA_BYTES` caps the slot bytes, and `0` means plain allocation, as today.
    - `Session::trim()` frees the slots.
    - Per-worker conv column tiles become one thread-local tile per worker, reused across convs and grown to
      the largest. This is o2.md's RTMPose lever.
    - The O2 foreign-output eviction stays for any large output that still bypasses the slots. Task 4's
      census routes the ones found on the 10 models.
  - **Measured three ways on all 10 models**: plain (`TURBONNX_ARENA_BYTES=0`), O2 arena (the BASE binary,
    by R-O6) and planned. Each at load + 1 run and after 10 runs, at default threads and 2T, with time.
  - **It ships when all of these hold:**
    - YuNet ≤ 1.2× ORT net;
    - no model is above min(plain, O2 arena) + 1 MiB in any cell;
    - time is within +2%, interleaved;
    - `arena_peak_never_exceeds_plain_allocation` (the 64 + 9 MiB pattern) still passes.

  — Why:
  - ORT's memory pattern alone covers run 2 onwards, but the O2 bar is load + 1 run, where libmalloc's
    retained blocks are the excess (o2.md, YuNet memory). Only a first run that never frees mid-run fixes
    that.
  - The 6 MiB floor that O2 tried failed because kernel scratch bypassed it. Hence the 64 KiB floor and the
    routed scratch.
  - Expected, not measured: YuNet at about the live heap peak, 14–22 MiB plus load, which is 0.6–0.9× ORT net.

  — Cost if wrong: if the 64 KiB floor raises another model, the floor rises to the smallest value that holds
  every model, and YuNet is ledgered with what it reached.
- **G-R10. Ruling:** Memory figures stay macOS-measured, in fresh processes, as in O2.
  - glibc RSS (the production allocator) is **UNVERIFIED** in G1. X1 Task 1's VmHWM run on Kaggle measures the
    same arch-neutral slot code under glibc, and P1 measures the real t4g.
  - g1.md adds a reported 1 GB fit table: load + 1 run summed per product set at N1-2T, next to ORT's net
    figure:
    - OCR: PP-OCRv5 det or v6 det, plus rec;
    - face: YuNet, AuraFace and MiniFASNet.

  — Why: no Linux arm64 host or container is available (see Needs the user), and the user skipped hardware —
  Cost if wrong: a glibc-specific surprise at P1, which the real-host check catches before rollout.

### Threads on a 2-vCPU host

- **G-R7. Ruling:** The 2-thread budget policy.
  - **Default threads** stay `available_parallelism`, through rayon's default, which honours cgroup quota and
    affinity (E8). That is 2 on a t4g.medium, because Graviton has no SMT. No new thread knob:
    `RAYON_NUM_THREADS` stays the operator's lever.
  - **The lone-run hand-off** (`session.rs:643-651`) stays at ≥ 2 threads. The caller sleeps while 2 workers
    compute, so 2 busy threads match 2 vCPUs. Task 5 measures hand-off on and off at 2T and keeps it unless it
    loses.
  - **One shared work floor.** The per-kernel split thresholds get one home, `turbonnx_cpu::par`. Today they
    include `PAR_MIN_MACS` 256 Ki, Sgemm `SERIAL_MACS` 1 Mi, conv `PAR_WORK` 64 Ki, `WELFORD_PAR_MIN` 16 Ki,
    `GEMV_PAR_MIN` 256 Ki, softmax `PAR_MIN` 16 Ki and the elementwise floor.
    - `par::parts(work, kind, max_parts) -> usize` returns 1 below a calibrated floor per work kind
      (multiply-adds, elements, bytes moved).
    - The floors are calibrated on the Mac at 2T and default threads, against MiniFASNet, RTMPose, PP-OCRv5
      det/rec and RF-DETR's broadcast Add.
    - Splits stay over outputs, so bits never change.
  - **E8 bar:** on the Mac, default threads are not slower than P-cores only (`RAYON_NUM_THREADS=6`), within
    5%, on every model.

  — Why:
  - Every default-thread miss in O2 is a small node paying a worker wake-up. 2 threads can win back at most
    2×, so the floor matters most on the t4g.
  - Constants set one at a time in different O2 tasks can't be calibrated together.

  — Cost if wrong: a t4g shared with Rails jobs oversubscribes. P1's real-host check measures under the
  host's real load, and `RAYON_NUM_THREADS=1` is the fallback.
- **G-R8. Ruling:** One set of cache-blocking constants for all aarch64, sized for N1: 64 KiB L1D and 1 MiB
  private L2, against the M2 P-core's 128 KiB and 16 MiB shared.
  - The qgemm strides are MLAS's (G-R4).
  - Sgemm's K 256 / N 128 already equal MLAS's and stay.
  - New kernels (Winograd tiles, softmax rows) keep a working set of ≤ 32 KiB per thread.
  - An N1-sized constant that costs the M2 more than 2% is reported, and kept unless an M2 bar then fails.

  — Why: the product runs on N1, the M2's larger caches absorb N1 blocking, and a per-microarchitecture switch
  could not be tested here — Cost if wrong: a few percent on the Mac.

### Speed modes

- **G-R9. Ruling:** The speed modes and how each is read.
  - **Full M2:** native ISA, at 1T and at default threads, against ORT at the same thread settings, as in O2.
  - **N1-2T:** `TURBONNX_ISA=dotprod`, `RAYON_NUM_THREADS=2`, against ORT with `intra_op_num_threads=2`.
    - ORT can't be masked, so it keeps SMMLA. For the two int8 models the column is therefore **pessimistic**,
      and it is labelled so.
    - On the f32 models both sides run the same NEON paths as on N1.
  - **What the Mac can't show:** N1 has 2 SIMD pipes against the M2's 4, and a lower clock. N1-2T ratios carry
    over only as far as both runtimes are equally bound. The t4g figure stays **UNVERIFIED**.
  - **P1's real-host check is mandatory before switch-over.** It covers:
    1. `turbonnx isa` prints `detected: dotprod`;
    2. the gate suite passes on the host;
    3. the 10-model ×ORT at 1T and 2T;
    4. VmHWM RSS against ORT;
    5. a run alongside the host's own jobs.

  — Why: the user skipped real hardware, and ORT is the only runtime with a known N1 kernel — Cost if wrong:
  t4g speed surprises at P1, which is gated there.

### Per-model levers

- **G-R11. Ruling:** Erf and Softmax.
  - **Erf** becomes a NEON MLAS polynomial with the same per-lane operations as today's scalar `erf_f32`, so
    its bits are unchanged (checked with `to_bits`).
  - **Softmax** becomes a port of MLAS's NEON softmax: vector max, then sum-exp with its accumulator layout,
    then scale.
    - It ships only if it is **bit-equal to ORT 1.32 aarch64's Softmax** on a seeded sweep (the oracle in
      `tools/.venv`), **and** STT keeps argmax 1.000 with the optimiser on and off.
    - Otherwise today's Softmax stays and the gap is ledgered.

  — Why: Softmax is bit-locked by STT's per-frame argmax bar (O2 8c). Matching the oracle's own bits is the
  only change that can't move STT away from the oracle. O2 8a did the same for exp, tanh and sigmoid —
  Cost if wrong: RF-DETR keeps about 41 ms and STT about 29 ms of Softmax gap at 1T.
- **G-R12. Ruling:** The DQL rule and the STT bar are unchanged.
  - STT's 8 f32 convs feeding a DynamicQuantizeLinear stay on the `gemm` crate.
  - Their +29.8 ms at 1T is ledgered with its lever: own Sgemm on those convs, which needs STT's aarch64 bar
    redefined the X-R8 way, the user's call (Needs the user, item 2).

  — Why: O2 8e measured that every narrower set fails argmax with the optimiser on or off. ORT itself gets
  0.9866 at 2 threads — Cost if wrong: STT keeps a 3% gap at 1T.
- **G-R13. Ruling:** Conv.
  - **Winograd F(2×2, 3×3)** for dense 3×3 convs with stride 1, dilation 1 and group 1, C_in and C_out ≥ 32,
    an output ≥ 8×8, and not feeding a DQL.
    - It is X-R21's lever, built first here: portable transforms plus a NEON arm, with the 16 batched
      products on Sgemm. X1 adds the x86 arms.
    - It ships only if it is ≥ 1.15× faster than im2col + Sgemm on its shape class in both Mac modes and
      every model bar holds. Otherwise it is dropped and ledgered, and X1 re-measures X-R21.
  - **New FusedConv epilogues:**
    - per-channel PRelu (AuraFace);
    - the Swish gate `x·sigmoid(x)`, 34 pairs in RTMPose;
    - Add-then-HardSwish (PP-OCRv5 det and rec).

    Each one is matched as exactly as O2's passes, with near-miss tests.
  - **MaxPool** gets NEON specialisations for the 2×2 and 3×3 stride-2 windows. They keep turbonnx's ruled
    NaN rule (B-M1).
  - **NCHWc** is rejected (approach 4).

  — Why:
  - AuraFace's 66.8 ms gap at 1T is its 3×3 convs, where ORT 1.32 runs NCHWc.
  - F(2,3) cuts the multiplies 2.25× with a small error growth. X-R21 rejected F(4,3) for its error.
  - The epilogues remove whole passes over activations.

  — Cost if wrong: Winograd changes bits on those convs, within the f32 bars. AuraFace embeddings move by
  about 1e-6 relative. Its O2 gap stays if the gate drops it.
- **G-R14. Ruling:** The TransposeOptimizer port is a **speed lever only**, gated by measurement.
  - Task 9 first measures, on STT and RF-DETR, the Transpose time that cancelling inverse pairs would remove.
    The pairs are pushed through Cast, unary ops, broadcast binary ops and keepdims ReduceMean, which is the
    core of ORT's `TransposeOptimizer`.
  - The port proceeds only if that time is ≥ 25% of the model's remaining gap to 1.0× in some mode. Otherwise
    it is ledgered.
  - The roadmap's Kaggle isolation check is dropped: the accuracy cause it tested was refuted on 12-08 (A-I1).

  — Why: STT's Transposes are 6.1 ms of its 13.5 ms default-thread gap, while RF-DETR's are 0.8–3.0 ms; and
  any graph change moves STT's bits — Cost if wrong: a few ms on STT left on the table, or a port that buys
  nothing.
- **G-R15. Ruling:** The LayerNorm matcher is widened to the patterns ORT fuses in PP-OCRv5 rec. There are 5
  Pow-form patterns, which ORT turns into 3 LayerNormalization and 1 SkipLayerNormalization (O2 Task 9). The
  matcher mirrors `layer_norm_fusion.cc`'s conditions exactly. turbonnx emits a standard LayerNormalization
  each time, and the residual Add of ORT's SkipLayerNormalization stays a separate Add, which is the same
  arithmetic, so no new internal op is needed. — Why: ORT fuses them and turbonnx fused none before G1 (the widened matcher now fuses all 5), and the
  decomposed chain is 9 nodes per LN — Cost if wrong: rec bits change within the f32 bars, for a gain under
  1 ms.
- **G-R16. Ruling:** Thread invariance, fast-path fallbacks and error-not-panic carry over from O2 unchanged.
  - Every new kernel splits over outputs.
  - Every fast path accepts a subset of shapes and falls back to the general code for the rest.
  - Buffers over 1 MiB use `try_reserve` (E7).

  — Why: these rules held through O2's ~200 thread probes — Cost if wrong: none.

### Order

- **G-R17. Ruling:** Tasks are ordered by measured gap × product impact. The Graviton int8 engine and memory
  come first, after the dispatch layer every task needs.

  | Task | Content | Gap it closes (gate pass) | Product impact on Graviton |
  |---|---|---|---|
  | 0 | Carry-in: O2 doc fixes, N1/N7/N8 | — | — |
  | 1 | ISA levels, N1 mode, tooling, baseline | correctness reach | all: the N1 mode itself |
  | 2 | SDOT kernel, MLAS N1 port | MatMulInteger 109 ms 1T / 52 ms default | the int8 engine for every Q1 model |
  | 3 | int8 node path: DQL→pack, f32 epilogue, small-M split | DQL +5.4, per-call packing | RF-DETR int8, STT |
  | 4 | Planned activation buffer | YuNet 1.94× RSS; 3 stretch misses | face detection on a 1 GB-free host |
  | 5 | Thread budget: shared floor, 2T policy | MiniFAS 1.93×, RTMPose 2.37×, v5 rec 1.42×, v5 det 1.12× default | OCR and face at 2 vCPU |
  | 6 | Erf and Softmax | ~66 ms per RF-DETR model, ~65 ms STT at 1T | detection, speech |
  | 7 | Conv: Winograd, epilogues, MaxPool | AuraFace +66.8, RTMPose, YuNet | face recognition, pose |
  | 8 | Attention MatMul, data movement | RF-DETR MatMul +32, Tile/Where/Concat ~8 | detection |
  | 9 | Transpose cancel (gated), LN matcher | STT Transpose +6.1 default; rec LNs | speech, OCR |
  | 10 | Acceptance, g1.md, 0.4.0 | — | — |

  — Why: Graviton2 has no i8mm, so its int8 speed rests on Task 2, and the 1 GB host needs Task 4. Task 5's
  misses are the largest ratios — Cost if wrong: an f32 model waits for a later task.

### Process

- **G-R18. Ruling:** One harness, extended.
  - `tools/o2_compare.py` gains:
    - `--isa <level>`, which sets `TURBONNX_ISA` for turbonnx processes only;
    - `--threads` as a comma list of thread counts and `default`. A number `n` sets both sides to `n`
      (`RAYON_NUM_THREADS` and `intra_op_num_threads`), and `both` stays an alias for `1,default`;
    - `--rss-variants plain,base:<binary>,head`;
    - `--runs-rss N`, for the after-N-runs column.
  - Both totals stay unprofiled (`--self-check` asserts this).
  - Every gate-relevant real-model guard is `#[ignore]` inside `turbonnx-onnx`'s tests, so
    `cargo test -p turbonnx-onnx --release -- --ignored` runs it. This is O2's C-I1 lesson.

  — Why: O2's two measurement errors were a profiled ORT and guards left outside the gate — Cost if wrong:
  none.
- **G-R19. Ruling:** E1's coverage proof is `cargo llvm-cov` over the gated dispatch sites. These are `isa.rs`,
  the qgemm arms, and Sgemm, depthwise, pooling and elementwise leaf dispatch, run with the suite under each
  level. Installing it is allowed (Constraints). — Why: E1 asks for llvm-cov by name, and the tools are an
  official component plus a pinned crate — Cost if wrong: about 200 MB of disk, against the 10 GiB floor.

## Design (the parts decided)

1. **`turbonnx_cpu::isa`** (Task 1):
   - detection, cached in a `OnceLock`;
   - the cap, with `TURBONNX_ISA` read once;
   - `check_env` for `Session::new`;
   - `turbonnx isa` in the CLI, which prints `detected: <level> (<features>; unused: …)` and
     `effective: <level>`;
   - `qgemm::Isa::is_supported` and every NEON leaf read `caps()`.
2. **SDOT qgemm** (Task 2): `qgemm/dotprod.rs` is rewritten on MLAS's blocking. There are two B layouts, and
   `PackedB::layout()` reports which one a pack used.
3. **int8 node path** (Task 3):
   - `qgemm::quantize_pack_a` (into a `PackedA`) and `qgemm`'s f32 epilogue variant `qgemm_f32`;
   - `fused::dynamic_quantize_matmul` and `matmul_integer_to_float` call them.
4. **Slots** (Task 4): `ops/arena.rs` becomes the slot pool and plan, with thread-local per-worker scratch in
   `turbonnx-cpu`. *(The per-worker scratch was measured and rejected in Task 4, as was Task 9d3's sgemm
   scratch: G1 ships no `turbonnx_cpu::scratch`.)*
5. **`turbonnx_cpu::par`** (Task 5): one floor function. `session.rs`'s hand-off is unchanged unless measured.
6. **Kernels** (Tasks 6–8):
   - `mlas_math::erf_in_place` in NEON;
   - `turbonnx_cpu::softmax` (MLAS port, gated);
   - `winograd::winograd_3x3_f32`, with weights transformed at load;
   - new `Epilogue` variants;
   - MaxPool specialisations;
   - own Sgemm for activation × activation MatMul, with B packed per call;
   - contiguous-run Tile, Where and Concat.
7. **Optimiser** (Task 9): a `transpose_cancel` pass (gated) and a widened `layer_norm` pass. Both can be
   switched off by `TURBONNX_DISABLE_OPT`.
8. **Acceptance** (Task 10):
   - `docs/bench/g1.md`, with three speed columns, RSS (three variants, two thread modes), the fit table, the
     dotprod efficiency, E1/E2/E8 evidence and the UNVERIFIED-t4g section;
   - README, CHANGELOG 0.4.0 and the version bump, with no tag.

## Expected per model after G1 (arithmetic from the gap table, not promises)

| Model | Full M2 1T / default now | Main levers | Estimate | Risk |
|---|---|---|---|---|
| YuNet | 1.15 / 0.94, RSS 1.94 | MaxPool, slots | ~1.0–1.1 / ~0.9; RSS ~0.6–0.9 | 1T Conv is pointwise/depthwise; Winograd rarely applies |
| AuraFace | 1.16 / 1.08 | Winograd, PRelu epilogue | ~0.8 / ~0.9 | Winograd gate |
| MiniFASNet | 0.96 / 1.93 | shared floor | ~0.95 / ~1.0 | per-node overhead floor |
| RTMPose | 1.24 / 2.37 | floor, Swish epilogue, Winograd | ~1.05 / ~1.1 | the default-thread gap is large |
| RF-DETR fp32 | 1.17 / 1.36 | Softmax, Erf, MatMul, Add floor | ~0.95 / ~1.0 | Softmax bit gate |
| RF-DETR int8 | 1.48 / 2.12 | qgemm, DQL→pack, Softmax, Erf | ~1.0 / ~1.1 | small-M int8; Softmax gate |
| PP-OCRv6 det | 0.98 / 0.96 | floor, slots | ~0.9 / ~0.9 | low |
| PP-OCRv5 det | 0.93 / 1.12 | floor, HardSwish epilogue | ~0.9 / ~1.0 | low |
| PP-OCRv5 rec | 0.83 / 1.42 | floor, epilogue, LN | ~0.8 / ~1.0 | small convs |
| STT int8 | 1.07 / 1.07 | qgemm, DQL→pack, Erf, Softmax, Transpose | ~0.95 / ~0.95 | gemm-crate convs (G-R12) |

The honest reading:
- ≤ 1.0× in full M2 mode is within reach on most models. RTMPose and RF-DETR int8 are at the line.
- The N1-2T column has no baseline yet; Task 1 measures it.
- ≤ 0.8× is realistic only for AuraFace, if Winograd ships.

## Left to the builder

- Unroll depth and prefetch inside an arm, and the exact Winograd tile loop.
- The calibrated floor values (G-R7) and the scratch floor (G-R6), within the stated rules.
- The internal shape of the slot planner.
- Whether a kernel hand-ports MLAS assembly or is written fresh. A port carries the header.

## Needs the user

1. **Optional: a Linux arm64 container for glibc and cgroup behaviour.** Kiri is not installed on this Mac.
   - With it (and the user's go to download it), Task 10 adds one run in a `--cpus 2 --memory 4g` arm64
     container: available_parallelism under a quota, glibc RSS, and the gate suite on Linux aarch64.
   - Default: no. Those stay UNVERIFIED until X1 (glibc on x86) and P1 (the real t4g).
2. **STT's aarch64 bar (G-R12).** Moving STT's 8 f32 convs onto own Sgemm needs the X-R8 definition
   (≥ same-host ORT agreement + equal transcript) on aarch64 too. ORT itself scores 0.9866 at 2 threads.
   Default: the bar stays, and the 30 ms gap is ledgered.
