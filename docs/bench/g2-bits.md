# G2 bits ledger

**Method** (G2 spec, "Bit-change tracking"). Every G2 task that may change bits says so in its header and,
before its commit, compares BASE and HEAD byte for byte on all 37 fixture outputs (10 models, 12 data sets,
`turbonnx run` with `TURBONNX_DISABLE_OPT=all` and again with the optimiser on, at `RAYON_NUM_THREADS=1` and
at default threads; R-O6). Zero differing files: the commit body says "bits unchanged" and no row is written.
Any difference: one row below, in the same commit. The margin column names the tightest bar the change
touched: STT argmax (on aarch64, exact on every frame but ORT's own thread-unstable ones, which are excused
only as near-ties; G2-R13), RF-DETR int8 IoU against its floor, and the worst f32 rtol/atol ratio from
`real_models_match_ort`. A change whose design says "same bits" also proves it with a kernel-level `to_bits()`
test over a seeded sweep that includes every tail length. Acceptance repeats the byte compare from the G1
release (1fbf3b0) to HEAD, and this ledger must explain every differing file.

| # | change | task, commit | fixture outputs moved (optimiser off / on) | correctness margin after |
|---|---|---|---|---|
| G1-1 | MLAS softmax (bit-equal to ORT 1.32) on Softmax nodes that do not feed a DynamicQuantizeLinear | Task 6, d623073 | optimiser off: RF-DETR fp32, PP-OCRv5 rec | not recorded per change |
| G1-2 | HardSwish multiplies by 1/6, as ORT's HardSigmoid does | Task 7, a2bfb3e | optimiser off: PP-OCRv5 det and rec | not recorded per change |
| G1-3 | Winograd F(2×2, 3×3) for the kept 3×3 convs (an optimiser pass) | Tasks 7, 7b, 2c852eb … c935d76 | optimiser on only: AuraFace, PP-OCRv6 det, RTMPose | not recorded per change |
| G1-4 | The PRelu, Swish and Add-HardSwish conv epilogues, and MatMul + bias into the SGEMM epilogue (optimiser passes) | Tasks 7, 8, 2c852eb, 3f2917f | optimiser on only | not recorded per change |
| G1-5 | The 8 DQL-feeding f32 convs run on turbonnx's own SGEMM, so their bits no longer follow the host's cache sizes | Task 9c, 54f444b | STT int8 | not recorded per change |
| G1-6 | LLM products of 2 to 16 rows on aarch64 (one weight read per row, each row's single-row bits kept) | Task 9i, 8a082de | none (no LLM fixture) | not recorded per change |

G1's rows are copied from `docs/bench/g1.md` "Bits". G1 recorded no margin per change: at its release
(1fbf3b0, 0.4.0) 5 of 37 outputs differ from v0.3.0 with the optimiser off and 10 of 37 with it on, and
`real_models_match_ort` passes with the optimiser on and off.

## G2

| # | change | task, commit | fixture outputs moved (optimiser off / on) | correctness margin after |
|---|---|---|---|---|
| G2-1 | MLAS's fused Erf vector body (`erf_fused_in_place`, bit-equal to ORT 1.32 on aarch64, the last one to three values of a slice whose length is not a multiple of 4 included: checked against ORT's own scalar tail) on every Erf, and the erf inside every optimiser-fused Gelu, that no DynamicQuantizeLinear reads; the DQL-reaching ones keep their bits (G2-R4) | Task 4 | both: RF-DETR fp32 (pred_boxes, logits), PP-OCRv6 det (sets 0 and 1); 16 of 148 files over the 4 configs. RF-DETR int8 and STT: none | worst \|Δ\| / (1e-4 + 1e-3 \|ORT\|), passing at ≤ 1: RF-DETR fp32 0.113 off (BASE 0.125), 0.101 on (BASE 0.067); PP-OCRv6 det 0.0024 off and on (BASE 0.0024). STT G2-R13 and RF-DETR int8 IoU: unmoved (0 differing files) |
| G2-2 | turbonnx's own correctly rounded exp (`exp_cr_f32` / `exp_cr_in_place`, checked on every f32 input in [−104, 0] and (0, 88.73]) for the exponentials of the guarded Softmax, the one a DynamicQuantizeLinear reads (G2-R5 step 2). The exponentials move by one ulp on the 0.106% of inputs where the platform `expf` is not correctly rounded (1,193,250 of 1,120,927,745 on [−104, −0] with macOS's libm), and no longer depend on the host's libm | Task 5 | none: 0 of 148 files over the 4 configs differ (STT int8 and RF-DETR int8 included): no moved exponential reaches a fixture output | STT G2-R13: every frame takes ORT's token except frame 58 (ORT thread-unstable, near-tie, ORT margin 0.058), CTC edit distance 1, optimiser on and off; RF-DETR int8 min IoU 0.9791 against its floor 0.969, optimiser on and off; f32 margins unmoved (no f32 model runs the guarded Softmax) |
