# G2: ORT parity on ARM, then faster: design (2026-12-13)

> Inputs:
> - `docs/bench/g1.md` and `docs/bench/g1-generated.md` (every G1 number, the misses and their levers);
> - the G1 spec `docs/superpowers/specs/2026-12-08-g1-arm-speed-design.md` (cited as G-R1…G-R19) and plan;
> - the G2 recon `docs/superpowers/specs/2026-12-13-g2-recon.md` (cited as "recon §N"), measured on
>   1fbf3b0 at a 1-minute load of 3 or less;
> - ONNX Runtime v1.32.0 source, read-only.

## Intent

G1 left turbonnx 0.4.0 within ORT 1.32 on 6/10 models at 1 thread, 3/10 at default threads and 7/10 at
N1-2T, with YuNet's memory at 1.5–1.9× ORT net and RSS still growing after the first run on half the cells
(`docs/bench/g1.md`). G2 closes every one of those misses, on the same bars measured the same way, and then
keeps going toward the 0.8× stretch. "Optimize till reached goal and faster": the bars are the floor, not
the finish line.

G2 is an aarch64 milestone. Every kernel and op task is measured on the M2 (full M2 and N1-2T); x86_64 keeps
its CI correctness (the portable arms and the x86 clippy and test cells) and gets no speed work (X1).

## Goals (bars)

The bars are G1's, unchanged (G1 spec "Goals (bars)", `docs/bench/g1.md` lines 3–18):

- **Speed.** Each of the 10 models, median ≤ **1.00×** ORT 1.32 (`CPUExecutionProvider`), stretch
  ≤ **0.80×**. Both sides are timed unprofiled and interleaved (`tools/o2_compare.py`, 7 rounds). A model
  is within a bar only if it is within it in **both passes**. Three gated columns:
  - **M2 1T:** full M2, native ISA, `RAYON_NUM_THREADS=1` against `intra_op_num_threads=1`;
  - **M2 default:** full M2, native ISA, both runtimes at their default threads;
  - **N1-2T:** `TURBONNX_ISA=dotprod` and `RAYON_NUM_THREADS=2`, against ORT at `intra_op_num_threads=2`
    (ORT keeps SMMLA there; the int8 rows are labelled pessimistic, G-R9, and are still gated).
- **E8 (threads never slower):** on every model, default threads ≤ **1.05×** the 6-performance-core time
  (`RAYON_NUM_THREADS=6`): **10/10**.
- **Memory**, native and `dotprod`, at 2 threads and default threads:
  - load + 1 run ≤ **1.2×** ORT's net RSS, **YuNet included**; stretch ≤ 1.0×;
  - RSS after 10 runs ≤ RSS after load + 1 run + **1 MiB**;
  - load peak ≤ 1.3× the weight bytes + 30 MiB (met 10/10 in G1; must stay met).
- **Correctness**, not negotiable:
  - `real_models_match_ort` passes with the optimiser on and off, with G1's tolerances (node tests rtol 1e-3 /
    atol 1e-5; f32 models rtol 1e-3 / atol 1e-4; int8 models rtol 1e-2 / atol 1e-2 with `int_nodes` exact;
    integer and bool outputs exact);
  - **STT on aarch64: every frame takes ORT's argmax except ORT's own thread-unstable frames (G2-R13)**, with
    the optimiser on and off. (The gate's generic `check_ctc` floor is 0.99 with exemptions; Task 0 makes the
    aarch64 bar a gate assertion.)
  - `real_models_thread_invariant` and `real_models_isa_invariant` (`i8mm`, `dotprod`, `neon`, `scalar`)
    pass: outputs bit-identical across thread counts and forced ISA levels;
  - int8 is exact wrapping i32 arithmetic.
- **Bits:** every change to any fixture output's bits is listed in the G2 bits ledger with its task, commit,
  the outputs it moves and the correctness margin after it (see "Bit-change tracking").

## Non-goals

- New bars, or loosening any bar. A miss stays a miss and is ledgered with its measured cause.
- x86_64 speed (X1), SVE/SME/bf16/fp16 kernels (X2), real Graviton2 or glibc measurements (P1; they stay
  UNVERIFIED as in G1), the LLM paths (L2b).
- A second build, a cargo feature, rustflags or C/C++ to reach any speed (G1 anti-goals stand).
- Changing the DQL rule's purpose: an f32 change upstream of a DynamicQuantizeLinear stays allowed only if the
  STT and RF-DETR int8 bars hold with the optimiser on and off.
- Replacing rayon wholesale. G2 may add a run-scoped worker policy (G2-R3) but keeps rayon as the pool.
- Real-checkpoint LLM work (no downloads).

## Anti-goals (a failure even if it gets faster)

G1's list holds unchanged (G1 spec "Anti-goals"), plus:
- A speed change kept on one pass's evidence, or on a pass measured above load 3.
- A kept change whose keep/revert bar was set after seeing the numbers.
- A spinning worker that keeps a core busy after `Session::run` returns.
- A bit change that is not in the bits ledger.

## Where G2 starts (recon §1–§2)

The recon re-measured the G1 release (1fbf3b0) at calm load (1-minute load 2.3–3.0, one row ending at 3.5)
and reproduced every G1 miss within the G1 noise:

| miss | G1 ×ORT p1 / p2 | recon ×ORT (load) | top measured causes (recon) |
|---|---|---|---|
| YuNet M2 1T | 1.03 / 1.01 | 1.03 (2.5) | MaxPool +0.3 ms; Conv level |
| RTMPose M2 1T | 1.13 / 1.13 | 1.12 (2.3) | Conv +3.6 ms (§4) |
| RF-DETR int8 M2 1T | 1.13 / 1.16 | 1.14 (2.8) | Softmax +39.4, Erf +12.9, MatMulInteger +8.0, ConvInteger +6.0 ms |
| STT int8 M2 1T | 1.05 / 1.06 | 1.04 (2.7) | Conv +39.3, Softmax +27.9, MatMulInteger +14.8, Erf +11.2, Transpose +4.6 ms |
| MiniFASNet M2 default | 1.88 / 2.16 | 2.17 (2.4) | no thread speed-up at all: 2.1 ms at 1T, 2.3 at default; ORT 2.2 → 1.1 (§3) |
| RTMPose M2 default | 1.90 / 1.73 | 1.90 (2.3) | Conv +3.2 ms; threads scale 1.9× against ORT's 3.2× (§3, §4) |
| RF-DETR int8 M2 default | 1.48 / 1.18 | 1.20 (2.8) | Softmax +5.1, ConvInteger +3.0, Erf +2.3 ms |
| PP-OCRv5 rec M2 default | 1.31 / 1.10 | 1.06 (2.9–3.2) | HardSwish +0.9 ms, small-node threading |
| RTMPose N1-2T | 1.09 / 1.19 | 1.17 (2.8) | Conv +1.5 ms |
| RF-DETR int8 N1-2T | 1.16 / 1.15 | 1.19 (2.7) | Softmax +20.6, MatMulInteger +11.1, Erf +8.2, ConvInteger +3.8 ms |
| STT int8 N1-2T | 1.08 / 1.08 | 1.09 (2.6) | Conv +21.2, Softmax +13.7, MatMulInteger +9.0, Erf +6.0 ms |
| RTMPose E8 | 1.11 | 1.17 (2.9–3.5) | default 9.7 ms against 6T 8.3 |
| MiniFASNet E8 | (met) | 1.15 (2.8) | default 2.3 ms against 6T 2.0: a new near-miss |
| YuNet memory | 1.50× / 1.86× | 1.49× 1T, 1.48× 2T, 1.62–1.84× default (2.4–3.4) | two feed copies 9.4 MiB, live peak 12.5 MiB, ~8.5 MiB learn sizing; +3–8 MiB off-thread at default (recon §8) |
| RSS after 10 runs | 10/20 cells over | YuNet default +3.3 to +8.5, PP-OCRv6 det +15.9 (1T) / +17.2 (default) MiB | 1T: the plan's new blocks beside freed learned ones; ≥ 2T: workers' plain buffers (recon §9) |

The rows within the bar in one G1 pass only (RF-DETR fp32 default, PP-OCRv5 det default, STT default)
measured 0.96, 0.94 and 0.99 at calm load: inside, with little margin. G2 must keep them inside in both
passes, so the default-thread work (G2-R3) counts them as targets too.

## Rulings

Each ruling reads `Ruling: <what> — <why> — <cost if wrong>`, the user's standing rule ("make a best
effective decision") applied: every design question below is decided here, none is left open.

### Process

- **G2-R1. Ruling:** the G1 bars, tools and timing method unchanged; per-task A/B by R-O6 with a pre-written
  keep/revert bar, a no-op control on the B10 models, and a full-column regression check at each task's end
  (Measurement protocol). — Why: G1's ±10% code-layout swing on RTMPose and PP-OCRv5 det (B10, no-op/HEAD
  0.907 at default threads) can fake a win or a loss of the size most G2 levers buy. — Cost if wrong: about
  20 minutes of calm-load machine time per task.
- **G2-R2. Ruling:** `tools/o2_compare.py --nodes N` adds, per model and thread mode, the N largest per-node
  gaps (turbonnx ms − ORT ms), joined by node name from the profiled runs it already makes, with each conv's
  weight shape, kernel, stride and group; ORT nodes that it fused or renamed are listed as unmatched with
  their summed time. No extra runs. — Why: the per-op table cannot say which of RTMPose's 38 convs or STT's
  8 lose; the recon needed this join for §3–§6 and every conv task needs it again. — Cost if wrong: ~80
  lines of Python and a `--self-check` case.
- **G2-R13. Ruling (restated after Task 0):** the STT aarch64 bar is a gate assertion on ORT's stable
  frames: on aarch64 `check_ctc` fails unless every frame takes ORT's token, except the frames ORT 1.32
  itself flips between intra_op_num_threads 1, 2, 4 and its default (`STT_ORT_THREAD_UNSTABLE_FRAMES`, from
  `tools/stt_ort_stability.py`; today frames 47 and 58 of set 0), which may differ only as near-ties and are
  named in the report. No 0.99 floor. Optimiser on and off. Other arches keep the 0.99 + exemption rule. —
  Why: a literal 1.0000 is not a property ORT holds: frame 58 flips inside ORT between 1 and 2 threads, and
  G1's 1.000 on the Mac came from the gemm crate's host-dependent bits (54f444b's parent; 0.9799 on a glibc
  VM). Every other frame is held exactly. — Cost if wrong: a bit-exact port of ORT's STT f32 path (both
  graphs) becomes its own task.

### Threads

- **G2-R3. Ruling:** during a lone run at ≥ 2 threads (the run already handed to a pool worker by
  `session.rs`'s hand-off), the other pool workers stay warm: the run posts one `rayon::spawn_broadcast` job
  that loops `rayon::yield_now()` (which executes any pending job, stolen or injected) with a
  `std::hint::spin_loop()` back-off, until the run sets its done flag; the run returns only after every
  warm job has exited. Not for overlapping runs, nested runs or 1 thread. Measured attempt (Task 2); keep
  bar: MiniFASNet M2 default ≤ 1.0× ORT, RTMPose M2 default improves by ≥ 15% against BASE beyond the no-op
  swing, E8 holds on every model, and no model slows by > 2% at 1T, 2T (N1-2T) or default.
  - Approaches considered:
    1. *Raise the work floors.* Rejected: MiniFASNet's 1T time (2.1 ms) is already 1.9× ORT's default time
       (1.1 ms); a floor can at best give back the 1T time, never ORT's 2× speed-up.
    2. *Own spinning thread pool replacing rayon for kernel splits* (ORT's `EigenNonBlockingThreadPool`
       spins its workers by default). Strongest, but every kernel's split moves to a new pool, and nested
       parallelism, panics and the concurrent-caller rules (`session.rs` run docs) must be re-proved: L.
    3. *Run-scoped warm workers on rayon* (this ruling): ~60 lines in `session.rs`, no kernel changes, the
       splits and therefore the bits untouched.
    4. *P-cores-only default threads.* Rejected as the lever: the recon's 6T column is still 1.67× (RTMPose)
       and 1.63× (MiniFASNet) ORT at 6T, so the E-cores are not the main cost.
  - Why: rayon puts an idle worker to sleep after 32 yield rounds (`rayon-core` 1.13 `sleep/mod.rs`,
    `ROUNDS_UNTIL_SLEEPY`), and a sleeping worker costs a wake-up per parallel region (10–30 µs, the
    hand-off comment in `session.rs`), on nodes that take 20–110 µs and get slower with threads (recon
    §3). ORT spins. 3 tests the cause for S effort; 2 stays the fallback (Task 2 Step 6 records its numbers if 3 misses its bar).
  - Cost if wrong: 1–2 days; the fallback (approach 2) is then planned as its own task from the measured
    remainder.
  - Guard rails: a spinning job never outlives its run (anti-goal); CPU burn is confined to the run's
    duration, as ORT's; `RAYON_NUM_THREADS=1` and overlapping runs are untouched.

### Elementwise

- **G2-R4. Ruling:** Erf splits by DQL reach, as Softmax does since G1.
  - An Erf no DynamicQuantizeLinear reads (`feeds_dynamic_quantize` false: RF-DETR fp32's 12 and
    PP-OCRv6 det's 13) runs MLAS's fused vector body, ported lane for lane, **bit-equal to ORT 1.32 on
    aarch64** (G1 Task 6 measured the port bit-equal on 2 M inputs). Bits change on those two models; one
    ledger row.
  - An Erf a DQL reads (RF-DETR int8 12, STT 32) keeps today's per-lane arithmetic and bits, and gets
    instruction-level parallelism: four independent `float32x4_t` groups per loop iteration, the large half
    computed only for groups with a lane past the split. Same bits, proved by `to_bits` against
    `erf_f32` on a seeded sweep with every tail length 0–15.
  - Why: the fused body is what ORT runs, so the f32 models move *toward* the oracle; the DQL rule exists
    because last-bit moves flip quantisation levels (G1: fused Erf took STT to 0.987), so the int8 models
    keep their bits. Recon §5: today's NEON Erf is one 4-lane group per iteration with ~38 dependent
    unfused operations.
  - Cost if wrong: if the ILP form gains < 10% on the int8 Erf nodes (keep bar), it is reverted, and the
    int8 Erf gap (+12.9 ms RF-DETR int8, +11.2 ms STT at 1T) is left to the other levers on those models.
- **G2-R5. Ruling:** the DQL-guarded Softmax is rebuilt in two steps, the first bit-identical, the second a
  measured bit change.
  1. **Rows in lanes (same bits).** Four rows at a time in the four lanes of a NEON register: the maximum
     (exact in any order), `expf` per value as today, each row's sum still left to right (lane `i` adds
     row `i`'s values in order, so every row's sum is bit-identical), then the divides vectorised. Rows
     left over run today's row function.
  2. **Own correctly rounded `expf`** (attempt). The recon found the platform `expf` is *not* correctly
     rounded and is not the same function on glibc: over all 1,120,927,745 f32 inputs in [−104, −0], macOS's
     `expf` differs from the correctly rounded result on 1,193,250 (0.106%), each by one unit in the last
     place (§5). A port of CORE-MATH's `cr_expf` (MIT) evaluated in f64 on two NEON lanes replaces it on
     the guarded rows only. Its bits differ from today's on exactly those 0.106% of exponentials, one ulp
     each, and they become the same on every host (closing the Softmax part of the host dependence G1 left open).
     Keep bar: the STT bar (G2-R13) and RF-DETR int8's IoU at or above its floor, each with
     the optimiser on and off; all other `real_models_match_ort` checks pass; ≥ 1.5× on the guarded
     Softmax nodes over step 1. Otherwise reverted, with the margins recorded.
  - Approaches rejected: MLAS's softmax on the guarded nodes (G1 measured it below both int8 bars);
    a hand-written NEON `expf` polynomial that is not correctly rounded (changes bits on far more inputs
    than CR does, for the same speed); Accelerate's `vvexpf` (not pure Rust, and its bits are Apple's).
  - Why: the guarded path is 4.9× the MLAS path on the same 16 RF-DETR nodes (47.7 ms against 9.7 ms at 1T,
    recon §2); recon §5 splits that cost between libm `expf`, the serial sum and the divides.
  - Cost if wrong: step 2's port is ~150 lines plus an exhaustive test that runs in the ignored gate.

### Convolution

- **G2-R6. Ruling:** the f32 conv's column matrix is built by a rank-1/rank-2 specialisation of `im2col_cols`
  in place of the generic N-d walk wherever it applies (a 1-D conv is the 2-D case with height 1).
  - Per kernel offset `(ky, kx)`, the in-bounds output columns of every output row are computed once, not
    once per `(channel, output row)` through `window_step`. Each run of a row is then a pad fill plus a copy:
    a plain copy at stride 1, a NEON de-interleaving load (`vld2q_f32`) at stride 2, and the generic strided
    copy otherwise. Rank ≥ 3, and anything the specialisation does not cover, keep today's path.
  - It writes the same values to the same places, so the conv's bits are unchanged. That is proved by a test
    against the generic walk over seeded shapes: every stride, padding including negative head pads,
    dilation 1–2, column tiles cut anywhere, ranks 1 and 2.
  - Measured attempt. Keep bar: at M2 1T, Conv_126 at least 40% faster on the per-node table; RTMPose's
    Conv total at least 10% faster at 1T and at default threads, beyond the no-op swing; YuNet Conv_0 faster;
    STT's 1-D convs no slower.
  - Approaches considered:
    1. *An im2col-free (indirect) conv.* It needs NHWC or NCHWc to point at contiguous channels. G1 deferred
       it to X1, and G1 Task 8e measured the NCHW form (packing SGEMM panels straight from X) 8–15% slower at
       1T. Not reopened.
    2. *Per-tap accumulation for the 7×7 head* (49 GEMMs of 17×384 by 384×48, summed). It changes the
       summation order, so it is a bit change and M effort.
    3. *A cheaper column build, same bits* (this ruling): S–M effort, no ledger row, and it touches every
       im2col conv on the 10 models.
  - Why: recon §4. Conv_126 (384→17, 7×7 on an 8×6 map, K = 18,816) is +1.82 ms, 91% of RTMPose's 1T wall
    gap. G1 measured that node at 6.61× its own GEMM at 1T and 10.9× at default threads, so about 85% of it
    lies outside the GEMM. Its 150,528 six-value runs each pay the N-d walk that `im2col.rs`'s own note
    names as left on the table. The same walk serves YuNet's Conv_0 (G1 ceiling 2.20×, the larger part of
    YuNet's 1T miss), RTMPose's small-C 3×3 convs (1.59–1.66×) and STT's stride-2 1-D convs (+25.6 ms over
    four nodes, recon §6). On ARM, ORT runs the same im2col + SGEMM family (recon §7).
  - Cost if wrong: if the A/B misses the bar, the column build was not the cost. Approach 2 is then
    written as the next attempt from the measured remainder, with a ledger row.
- **G2-R6b. Ruling:** STT's convs get nothing beyond G2-R6 in G2's first pass. The pos_encoder conv
  (group 16, K = 8,192, ~150 columns cut into two tiles of ~75, so W is read twice; +6.2 ms) is recorded as
  the next conv lever, not planned. — Why: STT's 1T miss is 34 ms over ORT's 784 (4%). Its Softmax, Erf and MatMulInteger gaps
  alone are +53.9 ms (recon §2), and the tasks aimed at them come before any further conv work (G2-R12).
  The pos_encoder's gap is GEMM-side, where a change would move the tile rule and risk the bits. — Cost if
  wrong: STT's 1T or N1-2T stays just over 1.00× after G2-R12's tasks. The pos_encoder lever is then the
  first addition, with its own A/B.

### int8 GEMM and ConvInteger

- **G2-R7. Ruling:** the i8mm tile stores its result without the scalar scatter. Today `qgemm/i8mm.rs`
  finishes each 8×8 tile by storing each SMMLA 2×2 block to a stack array and scattering 64 `i32`s one by
  one into the `acc` tile, which the epilogue then reads again. The tile instead de-interleaves the 2×2
  blocks in registers (`vzip1q_s64` / `vzip2q_s64` on the `int32x4_t` pairs) and hands rows straight to the
  `i32` or f32 epilogue. The SDOT tile already stores whole vectors (`qgemm/dotprod.rs`), so N1-2T, which
  runs SDOT, is not touched: its MatMulInteger gap (+11.1 / +9.0 ms) stays with a hand-scheduled `asm!`
  inner loop as the next attempt. Measured attempt; keep bar: MatMulInteger node time −5% on RF-DETR int8
  and STT at M2 1T and default, beyond noise. — Why: integer results are exact, so this cannot move a bit;
  MatMulInteger is the largest int8 gap left after Softmax and Erf (+8.0 ms RF-DETR int8, +14.8 ms STT at
  1T, recon §2), and RF-DETR's MatMulInteger nodes mostly have K = 384 or 256 (recon §6), where a 64-value
  scalar scatter per tile after 32–48 SMMLA steps is a sizeable share. — Cost if wrong: one day; the
  hand-scheduled `asm!` inner loop is then the next attempt, recorded with this attempt's numbers, not
  planned blind.
- **G2-R8. Ruling:** ConvInteger joins the int8 node path: im2col of the u8 input straight into qgemm's
  packed-A layout (no separate u8 column matrix, then pack), and ConvInteger → Cast → Mul(scale)
  [→ Add(bias)] folded into one `qgemm_f32` epilogue by the optimiser, as G1 did for MatMulInteger (G-R5).
  Same arithmetic in the same order, so same bits (the G-R5 argument); checked by the 37-output byte
  compare. Keep bar: ConvInteger node time −20% on RF-DETR int8 at M2 1T. — Why: ConvInteger is 1.6× ORT on
  RF-DETR int8 (15.5 against 9.5 ms at 1T, +3.0 ms at default, +3.8 at N1-2T; recon §2) and is the one int8
  op G1 did not touch. — Cost if wrong: an optimiser pattern plus a pack path, ~1 day.

### Memory

- **G2-R9. Ruling:** YuNet's load + 1 run is closed by three changes, in this order, each measured on all
  10 models in both thread settings (`--rss-variants plain,base:<G1 binary>,head`):
  1. **The bench holds the feed once.** `turbonnx bench` clones its inputs for every run, so the process
     holds two copies during the last run; it now moves them into the last run. 4.7 MiB on YuNet's
     640×640 input. g2.md reports YuNet's figure with the G1 bench and the G2 bench side by side, so the
     harness change can't pass for an engine change.
  2. **The learn run reuses like a best-fit heap.** On the first run of an input-shape key (the one the
     bar measures) a value may take a free slot only within 4× its size (`LEARN_FIT`), and no slot shrinks
     or splits, so the learned bytes sit far above the live peak: recon §8 measured YuNet's live tensor
     peak at 12.5 MiB (shape inference and liveness over the 106 nodes) against a run increment of ~30 MiB.
     The learn phase instead carves values out of the slots it holds by best fit **with splitting and
     coalescing of free ranges** (ORT's BFC arena, which is what ORT's own first run uses); the plan and
     replay phases are unchanged, and `planned_bytes ≤ learned_bytes` still holds.
  3. **The feed's buffer is reused.** After a graph input's last reader, its block joins the run's free
     ranges like a slot, instead of going back to libmalloc (which keeps it resident, G1 lesson).
  4. **The plan allocates nothing new.** The plan made after a learn run packs its values into the learn
     heap's blocks, as offsets (ORT's memory pattern is one block with offsets), and frees nothing. A value
     that fits no free interval of those blocks keeps its learned range. Recon §9: PP-OCRv6 det at 1T grows
     +15.9 MiB in runs 2–3 and then stops. Those are the runs after a plan, whose new planned blocks sit
     beside the freed learned ones that libmalloc keeps resident.
  - Keep bar for the set: YuNet ≤ 1.2× ORT net at 2T and at default threads, native and `dotprod`; at
    1 thread, after 10 runs ≤ load + 1 run + 1 MiB on every model; no model above min(plain, G1) + 1 MiB in
    any cell (G-R6's rule); time within +2% interleaved.
  - Approaches rejected: a static plan from shape inference before run 1 (turbonnx has no general shape
    inference, and data-dependent shapes would still need the learn path); `TURBONNX_ARENA_BYTES` defaults
    (the cap does not change what one run needs).
  - Why: recon §8 measured YuNet at 36.2 MiB at 1T, 36.0 at 2T and 39.3–44.5 at default, against 24.2 for
    ORT. Most of the gap exists at 1 thread, unchanged by libmalloc's switches, so it is not the rayon
    workers' and not the allocator's. It is two feed copies (9.4 MiB with the bench's spare), live values
    (12.5 MiB peak) and ~8.5 MiB of learn-run sizing and first-touch pages. Parts 1 and 3 alone take
    ~9 MiB off the 1T figure (36.2 → ~27 MiB, about 1.1× ORT net), if the peaks add as the breakdown
    says. The default-thread rest is G2-R10's.
  - Cost if wrong: if 1–3 leave YuNet over the bar, the remaining MiB are named per cause in g2.md (process
    baseline, feeds, slots, worker scratch) and the gate pin is lowered to the new figure + 2 MiB.
- **G2-R10. Ruling:** during a run, the pool workers' large scratch comes from the run's slots, not from
  plain allocation. Today the slots are installed on the run's thread only, so every buffer a worker
  allocates is plain by design: conv's per-task column buffers on the `tasks > 1` path, and SGEMM's B-packing
  buffers. Instead, a lone run at ≥ 2 threads shares its slots with the pool for the run's length, behind one
  lock taken once per buffer (once per conv task, not per unit). A worker's request of at least
  `SLOT_MIN_BYTES` takes a free slot by best fit and returns it at drop. Those requests are learned like any
  other. Because their order across threads is not fixed, the plan treats them as one pool per size class,
  sized by the run's peak concurrent count, not as intervals; a replay that finds the pool short takes the
  learn path for that request (the arena's existing mismatch rule).
  - Measured attempt. Keep bar: RSS after 10 runs ≤ load + 1 run + 1 MiB on every 2T and default cell that
    misses it at BASE; load + 1 run not up by more than 0.5 MiB on any cell; time within +2% interleaved.
    Allocation only, so bits are unchanged.
  - Fallback inside the task, measured only if the bar is missed: `CONV_COL_BUDGET` becomes
    `max(128 KiB, 1 MiB / threads)` at ≥ 2 threads (MLAS's working buffer is 32,768 floats per thread). Every
    tile stays wider than `MIN_TILE_COLS / 2`, so SGEMM's k slicing, and with it every bit, is unchanged
    (`tiled_conv_matches_untiled` extended to the new budgets).
  - Approaches rejected: G1's kept-per-worker tile (G-R6's per-worker scratch), which measured 2–13 MiB *more*
    at default threads (G1 Task 4); libmalloc tuning, which recon §9 shows does not touch the growth.
  - Why: recon §9. YuNet's growth over 10 runs rises with the thread count (+0.3, +2.1, then +3.3 to
    +8.5 MiB at default) and varies between samples. It stays with the arena off (+3.5) and under every
    libmalloc switch (+3.9 with one magazine, +4.2 with the medium or nano zone off). So its source is
    allocations whose owner thread and size change with the schedule: the workers' plain buffers.
  - Cost if wrong: one to two days. A lock on the slots could cost speed on small-node models; the time
    bar catches that, and the growth is then recorded with its per-cell figures.

### Small ops and bookkeeping

- **G2-R11. Ruling:** the remaining per-op gaps, each a small task of its own, in recon order:
  - **MaxPool** (YuNet 1T +0.3 ms, 1.3 against 1.0 ms over its four 2×2 stride-2 pools; PP-OCRv6 det
    +2.6): YuNet's pools already run the in-place NEON window kernel (`pool2d.rs` `window`), four outputs
    per iteration, each followed by a NaN-canonicalising compare and select that MLAS does not do. Lever:
    two independent output vectors per iteration and the canonicalising select hoisted to one test per
    row (a row with no NaN lane skips it). Same bits on every input, NaN included.
  - **HardSwish not after a conv** (PP-OCRv5 det 24 nodes +2.7 ms 1T / +1.4 default; rec 28 nodes +1.0 /
    +0.9): fold into the producing Add or Mul's loop where it has one reader; otherwise one fused
    `x * clamp(x/6 + 0.5, 0, 1)` NEON pass. Same operations per element, same bits.
  - **STT Transpose and Cast** (+4.6 and +1.7 ms at 1T, recon §2): no single Transpose is in the top 20
    per-node gaps (recon §6), so they are many small ones. Task 0's `--nodes` table lists them; the lever is
    a blocked 4×4 NEON transpose for the 2-D inner permutations, same bits.
  - **STT's feature-extractor LayerNorm** (layers.0, 8.9 against 5.6 ms at 1T, recon §6): profiled first,
    to see whether it is the strided channel axis or the row length. A lever is kept only if it gives the
    same bits, because this node feeds the DQL path.
  - **Session bookkeeping** (+1.0 to +1.9 ms on RF-DETR and STT at default threads): measured, not
    planned, unless a model is still within 2% of a bar after G2-R3 to G2-R8.
  - Why: each is under 3 ms but YuNet's 1T miss is 0.6 ms in total, and PP-OCRv5 rec's default margin is
    0.7 ms. — Cost if wrong: hours each.

### Order

- **G2-R12. Ruling:** tasks run in expected gain per effort, each measured attempt before the next:

| # | task | ruling | effort | bits | bars it targets | expected gain (recon) |
|---|---|---|---|---|---|---|
| 1 | Guarded Softmax, rows in lanes | R5.1 | S | same | RF-DETR int8 1T, default, N1-2T; STT 1T, N1-2T | the sum's chain 0.97 → 0.24 ns/value, max and divides vectorised: about −45% of the guarded row (§5); about −20 ms of RF-DETR int8's +33 ms 1T gap, −15 ms of STT's +34 |
| 2 | Warm workers in a lone run | R3 | S | same | MiniFASNet default + E8, RTMPose default + E8, PP-OCRv5 rec default | MiniFASNet's nodes get slower with threads (§3): up to −1.2 ms of its 2.3; RTMPose's thread scaling, 2.1× against ORT's 2.8× |
| 3 | Rank-1/2 im2col | R6 | S–M | same | RTMPose 1T, default, N1-2T; YuNet 1T; STT 1T, N1-2T | Conv_126: ~85% of 3.27 ms is outside the GEMM (§4), up to −1.8 ms; YuNet Conv_0 +0.46 ms; STT convs +25.6 ms |
| 4 | Erf: fused off DQL, 4-group on DQL | R4 | S | f32 models change | RF-DETR int8, STT all columns; RF-DETR fp32 | +12.9, +11.2, +9.7 ms at 1T (§2); keep bar ≥ 10% on the DQL nodes |
| 5 | Correctly rounded exp (attempt) | R5.2 | M | int8 models change | RF-DETR int8, STT | libm `expf` is 2.23 of 5.25 ns/value today, about three quarters after task 1 (§5) |
| 6 | i8mm write-back in registers (attempt) | R7 | S | same | RF-DETR int8, STT at 1T and default | MatMulInteger +8.0 / +14.8 ms at 1T (§2); the scatter is one pass per 32–48 SMMLA steps (§6) |
| 7 | ConvInteger on the int8 path | R8 | M | same | RF-DETR int8 all columns | ConvInteger 1.6× ORT, +6.0 / +3.0 / +3.8 ms (§2) |
| 8 | Memory: feed once, learn heap, feed reuse, plan in place | R9 | M–L | same | YuNet ≤ 1.2×; after-10 growth at 1T | ~9 MiB off YuNet's 36.2 (§8); PP-OCRv6 det's +15.9 MiB plan growth (§9) |
| 9 | Workers' scratch from the run's slots (attempt) | R10 | M | same | after-10 growth at ≥ 2 threads | YuNet +3.3 to +8.5 MiB at default; detectors (§9) |
| 10 | Small ops: MaxPool, HardSwish, STT Transpose and LayerNorm | R11 | S each | same | YuNet 1T; PP-OCRv5 rec default; STT 1T | +0.3, +0.9, +4.6, +3.3 ms (§2, §4, §6) |
| 11 | Acceptance | R14 | M | — | all | — |

  Task 0 (the per-node harness, the strict STT check, the ledger and the BASE binary) comes first. On each
  model, the same-bits work (tasks 1 and 3) comes before the work that changes bits (tasks 4 and 5), so
  each ledger row is measured on a settled base. Tasks 1 and 2 come first because each is small and closes or halves a miss on its own: the
  guarded Softmax is the largest single gap on both int8 models, and the warm workers are the main lever
  for the two default-thread misses and both E8 misses. The memory tasks come last of the product tasks
  because they cannot move a time bar and their keep bars need the time-side changes settled. — Why: gain
  per effort from the recon's measured gaps, with "S" (under a day) ahead of "M" at similar gain. — Cost if
  wrong: an order that delays a bigger win by a task. Each task is independent of the ones before it,
  apart from task 5, which builds on task 1's kernel.

### Acceptance

- **G2-R14. Ruling:** acceptance re-measures every bar exactly as G1 Task 10 did (both passes, M2 1T and
  default, N1-2T, E8, memory native and `dotprod`, the gate, the ISA-level workspace suites, the 37-output
  byte compare against 1fbf3b0), writes `docs/bench/g2.md` in g1.md's shape, and lists every miss with its
  measured cause and next lever. No version bump, tag or publish: those are the user's call. — Why: the
  same method makes G1 and G2 comparable line for line. — Cost if wrong: none.

## Measurement protocol

Unchanged from G1 (`docs/bench/g1.md` "Machine and conditions"), with three additions marked **new**.

- **Tool.** `tools/o2_compare.py` only. Totals are unprofiled and interleaved, 7 rounds per model and thread
  mode (2 warm-ups + 3 timed runs per round, 1 + 1 for the four big models); per-op (and, **new**,
  per-node: `--nodes`, G2-R2) tables come from separate profiled runs. ORT 1.32.0 from `tools/.venv`.
- **Load.** `--max-load 3 --max-wait 1800`. Every figure is quoted with the 1-minute load at its model's
  start and end. A model measured over 3 is flagged "(over)" and **does not count** toward a keep decision or
  a bar: it is re-measured. The Mac is shared, so a task waits for calm load rather than measuring through
  it. Long runs are detached (`nohup … ; echo exit=$? > status`).
- **Commands** (`$PY` = `<repo>/tools/.venv/bin/python -I`, `$T` = `<repo>/tools`):
  - M2: `$PY $T/o2_compare.py --threads 1,default --gate 1.0 --max-load 3 --max-wait 1800`;
  - N1-2T: `$PY $T/o2_compare.py --isa dotprod --threads 2 --gate 1.0 --max-load 3 --max-wait 1800`;
  - E8: `$PY $T/o2_compare.py --threads default,6 --gate 1.0 --max-load 3 --max-wait 1800`;
  - memory: `$PY $T/o2_compare.py --rss-variants plain,base:<G1 binary>,head --runs-rss 10 --threads
    2,default --max-load 3 --max-wait 1800`, then again with `--isa dotprod`.
- **Two passes.** Each acceptance column runs twice, back to back, same binary. Within a bar = within it in
  both passes.
- **Per-task A/B (new).** A speed task is judged on its target models only, BASE against HEAD, by R-O6:
  - both binaries built in the shared target dir, each copied out right after its build, `cargo clean
    --release -p turbonnx-core -p turbonnx-cpu -p turbonnx-onnx -p turbonnx-llm -p turbonnx-cli` between,
    md5s recorded and different;
  - interleaved, 8 rounds, `turbonnx bench --inputs test_data_set_0` per round, order rotated, at each thread
    mode the task targets, load ≤ 3;
  - **the no-op control (B10):** any A/B on RTMPose or PP-OCRv5 det at ≥ 2 threads also builds a no-op
    binary (HEAD's source plus one cold function an unset environment variable reaches) and runs it in the
    same rounds. A HEAD/BASE change counts only where it exceeds the no-op/BASE swing;
  - the keep/revert bar is written in the task **before** the A/B runs (Anti-goals). A kept change also may
    not slow any non-target model by more than 2% (or the no-op swing, if larger) in any column; the task
    runs the full M2 column once at its end to check that.
- **RSS.** Fresh processes, `ru_maxrss`, the median of 5 per cell (`--rss-variants`). ORT's figure is its
  net RSS (a cold Python child that loads and runs once, minus one that only imports and reads the input),
  the median of 3 (G1's definition, unchanged). macOS figures only (G-R10); glibc stays UNVERIFIED.

## Bit-change tracking

- **The ledger** is a table in `docs/bench/g2-bits.md`, created in Task 0 with G1's six rows as its
  history, then one row per G2 change that moves any bit:
  `| # | change | task, commit | fixture outputs moved (optimiser off / on) | correctness margin after |`.
  The margin column names the tightest bar it touched: STT argmax (the G2-R13 bar),
  RF-DETR int8 IoU against its floor, and the worst f32 rtol/atol ratio from `real_models_match_ort`.
- **Who writes a row.** Every task that may change bits (each one says so in its header) runs, before its
  commit: the R-O6 byte compare of all 37 fixture outputs (10 models, 12 data sets, `turbonnx run` with
  `TURBONNX_DISABLE_OPT=all` and again with the optimiser on, at `RAYON_NUM_THREADS=1` and default threads)
  between BASE and HEAD. Zero differing files: the task says "bits unchanged" in its commit body and writes
  no row. Any difference: one ledger row, in the same commit.
- **Bit-identical claims are proved, not argued.** A task whose design says "same bits" (G2-R4's Erf
  interleave, G2-R5's Softmax lanes, G2-R6's column build) also has a kernel-level test comparing the new
  path's `to_bits()` with the old path's on a seeded sweep that includes every tail length.
- **Acceptance** repeats the byte compare from the G1 release (1fbf3b0) to HEAD, and the ledger must
  explain every differing file (G1 `docs/bench/g1.md` "Bits" method).
