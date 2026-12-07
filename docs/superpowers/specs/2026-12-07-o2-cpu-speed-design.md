# O2: ONNX CPU speed and memory: design (2026-12-07)

## Intent

The user's product runs 10 ONNX models: face, anti-spoof, pose, detection, OCR and speech. turbonnx gives the
same answers as ONNX Runtime 1.32 on all 10. However, it is 1.5–15× slower single-threaded and 2.8–53× slower
with default threads. It also peaks at about 3× the weight size in memory at load. The user asked for it to be
"fast, optimized, performant, less memory consuming". The goal is that turbonnx can replace ORT in the product
without a speed or memory penalty.

The measured baseline is in `2026-12-07-o2-recon.md` (same folder). Per-op tables, ORT's fusions and the six
ranked changes come from there.

## Goals
- **Speed.** Median latency ≤ 1.10× ORT 1.32 (CPUExecutionProvider) on each of the 10 models. This holds both
  single-threaded (1 thread each side) and at default threads, on the M2 Pro. It is the O2 "done when" bar in
  the program plan.
- **Memory.**
  - Peak RSS for load plus one run ≤ 1.2× ORT's net RSS (ORT process RSS minus the Python baseline) on each
    model.
  - Load-time peak ≤ 1.3× the weight bytes plus 30 MiB.
- **Correctness unchanged.** The M1 bars still hold on every model:
  - f32: rtol 1e-3 / atol 1e-4;
  - int8 models: rtol 1e-2 / atol 1e-2;
  - integer and bool outputs exact;
  - node tests at rtol 1e-3 / atol 1e-5.
- **Permanent tooling.** A per-op profiler stays in the product: `turbonnx bench --profile`, and a script that
  compares per op with ORT. Speed work after this needs it.

## Non-goals
- GPU (K2 and O4), new ONNX ops (O3), the LLM decode speed and quantised LLM weights (K1 quant and L2).
- x86 tuning. x86 must stay correct, with its portable paths auto-vectorised. The x86 AVX-512 speed bar
  moves to Tier 2.
- Replacing the `gemm` crate for f32. The recon shows turbonnx's dense and pointwise convs are already
  within about 5% of MLAS single-threaded. The f32 gap is threading plus fusions, not the inner kernel.

## Anti-goals (a failure even if it gets faster)
- **A fusion that changes the answer beyond the M1 bars.** Also any rewrite of an integer path that is not
  bit-exact against the scalar reference.
- **A speed path that can panic on a model the slow path accepted.** Every fast path has a fall-back to
  the existing general code for shapes or layouts it does not cover.
- **Thread-count-dependent results.** Every parallel split is over independent outputs, never inside one
  reduction, so a result is bit-identical at 1 and N threads. The same rule held in L1.
- **New C dependencies.** SIMD uses `core::arch` intrinsics with runtime feature detection.

## Constraints
- Pure Rust, edition 2024, no C at build time. `MIT OR Apache-2.0`.
- Ported ORT/MLAS code keeps its header line: `// Ported from onnxruntime v1.32.0 <path>. Copyright (c)
  Microsoft Corporation. Licensed under the MIT License.` NOTICE is updated.
- Reference source: `<onnxruntime-src>/v1.32.0`, read-only. The oracle is `tools/.venv`
  (onnxruntime 1.32.0). Fixtures are in `~/.turbonnx/fixtures`.
- The machine is a 16 GB M2 Pro. NEON is always present; SDOT (`dotprod`) and I8MM are present but must be
  detected at run time.

## Approaches considered
1. **Targeted fast paths inside `turbonnx-onnx`, plus a graph optimiser at session load. (Chosen.)**
   - Keep the ndarray-based op code as the general fallback.
   - Add contiguous, broadcast-pattern, SIMD and threaded fast paths for the hot ops.
   - Put the new kernels (int8 GEMM, depthwise conv, elementwise, pooling) in `turbonnx-cpu`, as plain
     slice functions that both front ends can share.
   - Add an ownership-aware executor and a fusion pass.

   This covers the whole measured gap: the recon's six changes add up to it within a few ms. Every step is
   measurable on its own.
2. **Move `turbonnx-onnx` off ndarray onto `turbonnx-core` tensors first (program plan O2 step 4), then
   optimise.** This is cleaner long-term. However, it is a large refactor of 11k lines that saves no time by
   itself, and it delays every gain. Rejected for now. The new kernels take slices, so the move can happen
   later without rewriting them.
3. **A JIT or code-generation backend.** This is far more than the gap needs: ORT reaches its numbers with
   hand-written kernels plus fusions. Rejected.

## Design (the parts decided)
1. **Profiler and bench harness, first.**
   - `turbonnx bench --profile` gives per-op-type time and node count, plus peak RSS.
   - `tools/o2_compare.py` runs ORT's profiler on the same inputs and writes the side-by-side table.
   - Every later task reports its before/after from this harness.
2. **Zero-copy data flow and load memory.**
   - The executor knows each value's last use, and hands an owned input to an op when this is its last use.
   - Identity, Reshape, Flatten, Squeeze and Unsqueeze become moves or metadata-only changes. Transpose is
     materialised once.
   - MatMul and Gemm stop copying weights on every call.
   - Load stops keeping three copies: decode the initialisers straight from the file bytes, drop the protos
     as you go, and never hold the whole file plus a decoded copy plus tensors.
3. **Elementwise kernels.**
   - Classify the broadcast into same-shape, scalar, per-channel (outer × inner runs) or general.
   - The first three get tight slice loops (NEON where the compiler does not vectorise), threaded with rayon
     above a size threshold. The general case keeps the current code.
   - Results are bit-identical to today, because the same f32 operation is applied per element.
4. **Int8 GEMM.**
   - Packed u8/s8 GEMM with i32 accumulation in `turbonnx-cpu`. NEON paths are scalar, SDOT and I8MM,
     chosen at run time; it is threaded over output tiles.
   - It is bit-exact against the scalar reference, because i32 arithmetic is exact. Pack B once at load
     when it is an initialiser.
   - MatMulInteger and ConvInteger use it.
5. **Graph optimiser at session load.** These rewrites run on the loaded graph before execution:
   - constant folding;
   - Identity removal;
   - BatchNorm folding into Conv;
   - Conv epilogues: bias, Relu, Clip, HardSigmoid, HardSwish, Sigmoid-gate, and residual Add, as in ORT's
     FusedConv;
   - GELU from the Erf pattern;
   - x·sigmoid(x), as in ORT's QuickGelu;
   - decomposed LayerNorm;
   - DynamicQuantizeLinear + MatMulInteger + Cast + Mul, as in ORT's DynamicQuantizeMatMul and
     MatMulIntegerToFloat.

   Each rewrite matches a pattern exactly, checks every attribute and shape condition ORT checks, and leaves
   the graph alone otherwise. Each one can be switched off with an env var for bisecting.
6. **Direct depthwise conv and a 2-D pooling fast path.**
   - Per-channel sliding window, threaded over channels, with the epilogue fused.
   - MaxPool and AveragePool get a 2-D NCHW fast path.
7. **Remaining kernels: Softmax, LayerNorm, GELU/Erf, Resize, GridSample, ReduceMean.** Each is vectorised and
   threaded over independent rows or channels.
8. **f32 GEMM path.**
   - Pre-pack constant B.
   - Add a GEMV path for m=1 with no operand copy; AuraFace's Gemm takes 38 ms against ORT's 1.6 ms.
   - Make MatMul threading scale better.
9. **Acceptance.**
   - All 10 models: parity at the M1 bars.
   - The speed and memory tables against ORT, at 1 thread and at default threads.
   - `docs/bench/o2.md`, CHANGELOG 0.3.0 and the README section.

## Left to the builder
- Exact thresholds for when to thread.
- Tile sizes.
- Whether a kernel hand-ports an MLAS routine or is written fresh. The licence header is required if ported.
- The internal shape of the optimiser passes.

## Calls I made (the user asked me to decide)
- Order: tooling first, then the biggest measured gains first.
- ndarray stays for now (approach 1 over 2).
- x86 speed is deferred to Tier 2.
- The f32 inner kernel stays on the `gemm` crate.
- The speed bar is the program plan's 1.10×.
- If a model still misses the bar after every task, the miss is measured and ledgered with the next kernel
  that would close it. It is not hidden, and the bar is not loosened.
