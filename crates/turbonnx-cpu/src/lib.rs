// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/nn/layer_norm_impl.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.
// (Only `layer_norm_welford` is ported; the rest of this file is turbonnx's own.)

//! f32 CPU kernels for the LLM decoder: matmul, norms, activations, RoPE and attention.
//! Each mirrors the transformers op it replaces, so the decoder matches it numerically.
//! `elementwise` holds the ONNX runtime's broadcast and unary kernels, `qgemm` its int8 GEMM
//! (`dql` the DynamicQuantizeLinear that feeds it), `sgemm` its f32 GEMM.

mod attention;
mod conv2d;
mod dql;
mod elementwise;
mod epilogue;
mod exp_cr;
mod gather;
pub mod isa;
mod mlas_math;
pub mod par;
mod pool2d;
mod qgemm;
mod rope;
mod sgemm;
mod softmax;
mod winograd;

pub use attention::{AttnOpts, attention};
pub use conv2d::{Conv2dGeom, depthwise_conv2d_f32, depthwise_conv2d_f32_uninit};
pub use dql::dynamic_quantize_linear;
pub use elementwise::{
    BinOp, Broadcast, UnaryOp, binary_f32, binary_f32_in_place, classify_broadcast,
    unary_f32_in_place,
};
pub use epilogue::Epilogue;
pub use exp_cr::{exp_cr_f32, exp_cr_in_place};
pub use gather::gather_stride2_f32;
pub use mlas_math::{erf_f32, erf_fused_in_place, erf_in_place, exp_f32, sigmoid_f32, tanh_f32};
pub use pool2d::{avg_pool2d_f32, in_place_max_pools, max_pool_window_kernels, max_pool2d_f32};
pub use qgemm::{
    Isa, Layout, PackedA, PackedB, QA, best_isa, pack_a, pack_a_t_tiles, pack_b, pack_b_transposed,
    pack_b_with, packed_bytes, qgemm, qgemm_f32, qgemm_f32_transposed, qgemm_f32_uninit,
    qgemm_transposed, quantize_pack_a,
};
use rayon::prelude::*;
pub use rope::{RopeKind, RopeLayout, RopeTable, rope_apply};
pub use sgemm::{GemmEpilogue, MatA, MatB, PackedF32, Sgemm, sgemm_calls};
pub use softmax::{softmax_row_guarded_ref, softmax_rows_f32, softmax_rows_guarded_f32};
use turbonnx_core::{Result, TurbonnxError};
pub use winograd::{
    WinogradWeights, winograd_3x3_f32, winograd_3x3_f32_uninit, winograd_applies, winograd_pack,
    winograd_pack_owned, winograd_working_set,
};

fn len_of(what: &str, a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| TurbonnxError::Shape(format!("{what}: {a} x {b} overflows")))
}

fn expect_len(what: &str, got: usize, want: usize) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(TurbonnxError::Shape(format!(
            "{what} has {got} values, expected {want}"
        )))
    }
}

/// Fewest output columns per block of a split row, for the bits: gemm sends a product of at
/// most 256 outputs to a small-matrix kernel that sums in another order, so every block stays
/// well above that and takes the same matrix-vector path as the whole row would.
const MIN_BLOCK_COLUMNS: usize = 512;

/// gemm's single-row product runs its matrix-vector path, where each output is
/// `dot_gemm_order` on aarch64, above this many outputs and with `k` over 2. At or below it a
/// single-row product sums in another order, so `matmul_f32` / `matvec_f32` callers that split
/// one product into several keep every part above it to keep the bits.
// Shared with turbonnx-llm's output head; a gemm detail, not a stable API.
#[doc(hidden)]
pub const GEMM_SMALL_OUTPUTS: usize = 256;

/// Whether a single-row product runs on `gemv_rows`: on aarch64, where it gives gemm's bits.
fn gemv_takes(n: usize, k: usize) -> bool {
    cfg!(target_arch = "aarch64") && n > GEMM_SMALL_OUTPUTS && k > 2
}

/// Most rows of `a` a product runs on `gemm_rows`; more (prefill) go to gemm. A cap, not a
/// measured crossover: a speculative verify step is at most 16 rows (G1 Task 9i, 9j). At 16
/// rows on Qwen3-0.6B's projection shapes, one pass of `gemm_rows` took 9.8 ms against gemm's
/// 17.3 ms (Apple M2 Pro, every core). On 2 threads a 16-row forward ran 2.8% slower than on
/// gemm: compute-bound there, and gemm fuses its multiply-adds, which this order cannot.
// Shared with turbonnx-llm's verify width; not a stable API.
#[doc(hidden)]
pub const GEMM_ROWS_MAX: usize = 16;

/// Whether `matmul_f32` runs a product of `m` rows (`k` inputs, `n` outputs) on `gemm_rows`,
/// where row r has the bits a single-row product of row r gives: 2 to `GEMM_ROWS_MAX` rows on
/// aarch64, on the single-row path's own condition. A caller that needs those bits for a
/// product this rejects runs its rows one at a time (turbonnx-llm's verify steps).
// Shared with turbonnx-llm; the routing rule itself, not a stable API.
#[doc(hidden)]
pub fn multi_row_kernel_takes(m: usize, n: usize, k: usize) -> bool {
    (2..=GEMM_ROWS_MAX).contains(&m) && gemv_takes(n, k)
}

/// `out[j] = dot_gemm_order(a, b_t[j])` for each row of `b_t` (rows of `a.len()`), on the
/// calling thread.
fn gemv_rows(a: &[f32], b_t: &[f32], out: &mut [f32], neon: bool) {
    for (o, row) in out.iter_mut().zip(b_t.chunks_exact(a.len())) {
        *o = dot_gemm_order(a, row, neon);
    }
}

/// `out[m, n] = a[m, k] . b_t[n, k]^T`: weights stay in HF Linear's `[out, in]` layout.
///
/// gemm threads products of several rows itself, but runs a single row (every decode step)
/// on one core. On aarch64 that row runs here instead, rows of `b_t` split over the whole pool
/// by `par::parts`, each output summed whole in gemm's own order (`dot_gemm_order`); elsewhere
/// it is split into column blocks, one gemm call per block. Either way each output keeps the
/// reduction order of the unsplit gemm call, so the result is bit-identical.
///
/// On aarch64, 2 to `GEMM_ROWS_MAX` rows (a short prompt, a verify step) with more than
/// `GEMM_SMALL_OUTPUTS` outputs and `k` above 2 (the single-row path's own condition) run on
/// `gemm_rows`, which reads each weight row once for all of them, blocks of `b_t` split over
/// the pool the same way. Row r of the result has the bits a single-row product of row r gives.
/// That holds on aarch64 only: on x86_64 every `m` goes to gemm, whose multi-row order is not
/// its single-row one.
pub fn matmul_f32(
    a: &[f32],
    b_t: &[f32],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) -> Result<()> {
    expect_len("matmul a", a.len(), len_of("matmul a", m, k)?)?;
    expect_len("matmul b_t", b_t.len(), len_of("matmul b_t", n, k)?)?;
    expect_len("matmul out", out.len(), len_of("matmul out", m, n)?)?;
    if k == 0 {
        out.fill(0.0);
        return Ok(());
    }
    if out.is_empty() {
        return Ok(());
    }
    if m == 1 && gemv_takes(n, k) {
        let neon = isa::caps().neon;
        let parts = par::parts(n.saturating_mul(k), par::Work::Macs, n);
        if parts > 1 {
            let rows = n.div_ceil(parts);
            out.par_chunks_mut(rows)
                .zip(b_t.par_chunks(rows * k))
                .for_each(|(o, b)| gemv_rows(a, b, o, neon));
        } else {
            gemv_rows(a, b_t, out, neon);
        }
        return Ok(());
    }
    if multi_row_kernel_takes(m, n, k) {
        let neon = isa::caps().neon;
        let parts = par::parts(
            m.saturating_mul(n).saturating_mul(k),
            par::Work::Macs,
            n / 2,
        );
        // Even, so only the last block has a lone weight row.
        let cols = n.div_ceil(parts).next_multiple_of(2);
        let mut blocks: Vec<Vec<&mut [f32]>> = (0..n.div_ceil(cols))
            .map(|_| Vec::with_capacity(m))
            .collect();
        for row in out.chunks_exact_mut(n) {
            for (block, o) in blocks.iter_mut().zip(row.chunks_mut(cols)) {
                block.push(o);
            }
        }
        blocks
            .into_par_iter()
            .zip(b_t.par_chunks(cols * k))
            .for_each(|(mut o, b)| gemm_rows(a, k, b, &mut o, neon));
        return Ok(());
    }
    let blocks = if m == 1 {
        par::parts(n.saturating_mul(k), par::Work::Macs, n / MIN_BLOCK_COLUMNS)
    } else {
        1
    };
    if blocks <= 1 {
        gemm_checked(a, b_t, m, k, out, gemm::Parallelism::Rayon(0));
        return Ok(());
    }
    let mut parts = Vec::with_capacity(blocks);
    let (mut out_rest, mut b_rest) = (out, b_t);
    for i in 0..blocks {
        let cols = n / blocks + usize::from(i < n % blocks);
        let (o, o_next) = out_rest.split_at_mut(cols);
        let (b, b_next) = b_rest.split_at(cols * k);
        parts.push((o, b));
        (out_rest, b_rest) = (o_next, b_next);
    }
    parts.into_par_iter().for_each(|(o, b)| {
        gemm_checked(a, b, 1, k, o, gemm::Parallelism::None);
    });
    Ok(())
}

/// `out[n] = a[k] . b_t[n, k]^T` on the calling thread alone: `matmul_f32` with `m = 1`, the
/// same bits, for a caller that already runs one of these per rayon task.
pub fn matvec_f32(a: &[f32], b_t: &[f32], out: &mut [f32]) -> Result<()> {
    let k = a.len();
    expect_len("matvec b_t", b_t.len(), len_of("matvec b_t", out.len(), k)?)?;
    if k == 0 {
        out.fill(0.0);
        return Ok(());
    }
    if gemv_takes(out.len(), k) {
        gemv_rows(a, b_t, out, isa::caps().neon);
    } else if !out.is_empty() {
        gemm_checked(a, b_t, 1, k, out, gemm::Parallelism::None);
    }
    Ok(())
}

/// `a . b_t[j]` in sixteen multiply-add lanes (fused where the target can, `fmadd`), folded
/// in halves (8, 4, 2, 1), then the tail in order: a fixed order the compiler vectorises.
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let (a16, a_tail) = a.as_chunks::<16>();
    let (b16, b_tail) = b.as_chunks::<16>();
    let mut acc = [0.0f32; 16];
    for (x, y) in a16.iter().zip(b16) {
        for ((s, &x), &y) in acc.iter_mut().zip(x).zip(y) {
            *s = mlas_math::fmadd(x, y, *s);
        }
    }
    let mut width = acc.len();
    while width > 1 {
        width /= 2;
        for i in 0..width {
            acc[i] += acc[i + width];
        }
    }
    a_tail
        .iter()
        .zip(b_tail)
        .fold(acc[0], |s, (&x, &y)| mlas_math::fmadd(x, y, s))
}

/// `out[n] = a[k] . b_t[n, k]^T`, a matrix-vector product with the weights in `[out, in]`
/// layout: one dot product per output, threaded over blocks of outputs. Each output is
/// summed whole on one thread in `dot_f32`'s order, so the split never changes a value.
/// Unlike `matmul_f32`, it splits any `n`, so a few hundred long rows still use every core.
pub fn gemv_f32(a: &[f32], b_t: &[f32], out: &mut [f32]) -> Result<()> {
    let k = a.len();
    expect_len("gemv b_t", b_t.len(), len_of("gemv b_t", out.len(), k)?)?;
    if k == 0 {
        out.fill(0.0);
        return Ok(());
    }
    let n = out.len();
    let parts = par::parts(b_t.len(), par::Work::Macs, n);
    if parts > 1 {
        out.par_iter_mut()
            .zip(b_t.par_chunks(k))
            .with_min_len(n.div_ceil(parts))
            .for_each(|(o, row)| *o = dot_f32(a, row));
    } else {
        out.iter_mut()
            .zip(b_t.chunks(k))
            .for_each(|(o, row)| *o = dot_f32(a, row));
    }
    Ok(())
}

/// `a . b` (equal lengths) summed the way gemm 0.19 sums one output of its single-row product
/// on aarch64 (`mixed_gemv_rowmajor` over its `Scalar` SIMD type): eight running sums, sum `j`
/// taking `a[i] * b[i]` (rounded, then added: no fused multiply-add) for every `i % 8 == j`
/// below the last whole eight, folded as `((0 + 1) + (2 + 3)) + ((4 + 5) + (6 + 7))`, then the
/// rest added in order. The NEON arm (two four-lane sums) and the portable one give the same
/// bits; `neon` is the caller's `isa::caps()` read.
pub(crate) fn dot_gemm_order(a: &[f32], b: &[f32], neon: bool) -> f32 {
    let whole = a.len().min(b.len()) / 8 * 8;
    fold_tail(sums8(&a[..whole], &b[..whole], neon), a, b)
}

/// `dot_gemm_order`'s last steps, given the eight running sums `s` of `a . b`'s whole eights:
/// the sums folded, then the rest added in order.
fn fold_tail(s: [f32; 8], a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut acc = ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
    for (&x, &y) in a[n / 8 * 8..n].iter().zip(&b[n / 8 * 8..n]) {
        acc += x * y;
    }
    acc
}

/// `out[r][j] = dot_gemm_order(a_r, b_t[j])` for each row `a_r` of `a` (`out.len()` rows of
/// `k`, `k > 0`) and each row of `b_t`, on the calling thread. The NEON arm reads each weight
/// row from memory once for every row of `a`, a tile of four rows of `a` by two weight rows at
/// a time, and sums each pair in `dot_gemm_order`'s own order, so row r gets the bits the
/// single-row product gives it. The portable arm is `dot_gemm_order` per pair.
fn gemm_rows(a: &[f32], k: usize, b_t: &[f32], out: &mut [&mut [f32]], neon: bool) {
    assert!(
        k > 0
            && out.len().checked_mul(k) == Some(a.len())
            && out
                .iter()
                .all(|o| o.len().checked_mul(k) == Some(b_t.len())),
        "gemm_rows: buffers do not match k = {k}"
    );
    #[cfg(target_arch = "aarch64")]
    if neon {
        // SAFETY: NEON is part of the aarch64 base ISA; `neon` is the caller's `caps()` read;
        // the assert above checked the lengths `neon::gemm_rows` needs.
        unsafe { neon::gemm_rows(a, k, b_t, out) };
        return;
    }
    let _ = neon;
    for (j, w) in b_t.chunks_exact(k).enumerate() {
        for (o, x) in out.iter_mut().zip(a.chunks_exact(k)) {
            o[j] = dot_gemm_order(x, w, false);
        }
    }
}

/// The eight running sums of `dot_gemm_order` over blocks of eight.
fn sums8(a: &[f32], b: &[f32], neon: bool) -> [f32; 8] {
    #[cfg(target_arch = "aarch64")]
    if neon {
        // SAFETY: NEON is part of the aarch64 base ISA; `neon` is the caller's `caps()` read.
        return unsafe { neon::sums8(a, b) };
    }
    let _ = neon;
    let mut s = [0f32; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for j in 0..8 {
            s[j] += x[j] * y[j];
        }
    }
    s
}

#[cfg(target_arch = "aarch64")]
mod neon {
    //! NEON is part of the aarch64 base ISA, so no feature check is needed.

    use core::arch::aarch64::*;

    /// `sums8` in two four-lane sums.
    ///
    /// # Safety
    /// None beyond NEON, which aarch64 always has.
    pub(super) unsafe fn sums8(a: &[f32], b: &[f32]) -> [f32; 8] {
        let mut s = [0f32; 8];
        // SAFETY: each load reads four values inside one eight-value block.
        unsafe {
            let (mut lo, mut hi) = (vdupq_n_f32(0.0), vdupq_n_f32(0.0));
            for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
                let (x, y) = (x.as_ptr(), y.as_ptr());
                lo = vaddq_f32(vmulq_f32(vld1q_f32(x), vld1q_f32(y)), lo);
                hi = vaddq_f32(vmulq_f32(vld1q_f32(x.add(4)), vld1q_f32(y.add(4))), hi);
            }
            vst1q_f32(s.as_mut_ptr(), lo);
            vst1q_f32(s.as_mut_ptr().add(4), hi);
        }
        s
    }

    /// `super::gemm_rows`'s NEON arm, in tiles of up to four rows of `a` by two weight rows.
    ///
    /// # Safety
    /// `k > 0`, `a` holds `out.len()` rows of `k` and `b_t` holds whole rows of `k`, one per
    /// value of each `out[r]`.
    pub(super) unsafe fn gemm_rows(a: &[f32], k: usize, b_t: &[f32], out: &mut [&mut [f32]]) {
        let m = out.len();
        for (jc, w) in b_t.chunks(2 * k).enumerate() {
            for r0 in (0..m).step_by(4) {
                let x = &a[r0 * k..(r0 + (m - r0).min(4)) * k];
                let at = (r0, 2 * jc);
                // SAFETY: `x` is whole rows of `k`, `w` one or two of them.
                unsafe {
                    match (x.len() / k, w.len() / k) {
                        (4, 2) => put::<4, 2>(x, w, k, out, at),
                        (3, 2) => put::<3, 2>(x, w, k, out, at),
                        (2, 2) => put::<2, 2>(x, w, k, out, at),
                        (1, 2) => put::<1, 2>(x, w, k, out, at),
                        (4, _) => put::<4, 1>(x, w, k, out, at),
                        (3, _) => put::<3, 1>(x, w, k, out, at),
                        (2, _) => put::<2, 1>(x, w, k, out, at),
                        _ => put::<1, 1>(x, w, k, out, at),
                    }
                }
            }
        }
    }

    /// `out[r0 + r][j0 + c] = dot_gemm_order(x_r, w_c)` for the `R` rows of `x` and `C` of `w`:
    /// every pair keeps its own two four-lane sums, as `sums8` does, then `fold_tail`.
    ///
    /// # Safety
    /// `x` holds `R` rows of `k` and `w` holds `C`; `out[r0 + r]` exists and holds `j0 + c`.
    #[inline(always)]
    unsafe fn put<const R: usize, const C: usize>(
        x: &[f32],
        w: &[f32],
        k: usize,
        out: &mut [&mut [f32]],
        (r0, j0): (usize, usize),
    ) {
        let whole = k / 8 * 8;
        let mut s = [[[0f32; 8]; C]; R];
        // SAFETY: every load reads four values at `r * k + i` or `+ 4` with `i + 8 <= whole
        // <= k`, inside row r of `x` (or c of `w`).
        unsafe {
            let (xp, wp) = (x.as_ptr(), w.as_ptr());
            let mut lo = [[vdupq_n_f32(0.0); C]; R];
            let mut hi = [[vdupq_n_f32(0.0); C]; R];
            let mut i = 0;
            while i < whole {
                let mut wl = [vdupq_n_f32(0.0); C];
                let mut wh = [vdupq_n_f32(0.0); C];
                for c in 0..C {
                    wl[c] = vld1q_f32(wp.add(c * k + i));
                    wh[c] = vld1q_f32(wp.add(c * k + i + 4));
                }
                for r in 0..R {
                    let xl = vld1q_f32(xp.add(r * k + i));
                    let xh = vld1q_f32(xp.add(r * k + i + 4));
                    for c in 0..C {
                        lo[r][c] = vaddq_f32(vmulq_f32(xl, wl[c]), lo[r][c]);
                        hi[r][c] = vaddq_f32(vmulq_f32(xh, wh[c]), hi[r][c]);
                    }
                }
                i += 8;
            }
            for r in 0..R {
                for c in 0..C {
                    vst1q_f32(s[r][c].as_mut_ptr(), lo[r][c]);
                    vst1q_f32(s[r][c].as_mut_ptr().add(4), hi[r][c]);
                }
            }
        }
        for (r, sr) in s.iter().enumerate() {
            for (c, &sc) in sr.iter().enumerate() {
                let (xr, wc) = (&x[r * k..(r + 1) * k], &w[c * k..(c + 1) * k]);
                out[r0 + r][j0 + c] = super::fold_tail(sc, xr, wc);
            }
        }
    }
}

/// gemm over `a: [m, k]`, `b_t: [out.len() / m, k]` and `out: [m, out.len() / m]`, with
/// `m > 0` and `k > 0`. It checks that itself with a real `assert!`, not a debug one, its
/// products checked so none can wrap to match a short buffer: the gemm crate gets raw
/// pointers, and a safe fn must not lean on its callers alone. It is a few compares per GEMM,
/// or per block of a GEMV.
fn gemm_checked(
    a: &[f32],
    b_t: &[f32],
    m: usize,
    k: usize,
    out: &mut [f32],
    parallelism: gemm::Parallelism,
) {
    let n = out.len() / m.max(1);
    assert!(
        m > 0
            && k > 0
            && m.checked_mul(k) == Some(a.len())
            && n.checked_mul(k) == Some(b_t.len())
            && m.checked_mul(n) == Some(out.len()),
        "gemm_checked: buffers do not match m = {m}, k = {k}"
    );
    // gemm takes isize strides; every length above fits in a slice, so these fit in isize.
    let (k_s, n_s) = (k as isize, n as isize);
    // SAFETY: the assert above checked the three buffers to hold exactly m*k, n*k and m*n f32s,
    // and the strides below address only those elements: a as row-major [m, k]; b_t read as
    // the [k, n] matrix b (row stride 1, column stride k); out as row-major [m, n].
    // gemm's convention is dst = alpha * dst + beta * (lhs . rhs); read_dst = false ignores
    // alpha and the old contents of out.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            out.as_mut_ptr(),
            1,
            n_s,
            false,
            a.as_ptr(),
            1,
            k_s,
            b_t.as_ptr(),
            k_s,
            1,
            0.0,
            1.0,
            false,
            false,
            false,
            parallelism,
        );
    }
}

fn rows_of(what: &str, x: usize, out: usize, dim: usize) -> Result<()> {
    if dim == 0 || !x.is_multiple_of(dim) {
        return Err(TurbonnxError::Shape(format!(
            "{what} input of {x} values is not rows of {dim}"
        )));
    }
    expect_len(&format!("{what} out"), out, x)
}

/// RMSNorm over rows of `w.len()`: `x * rsqrt(mean(x^2) + eps) * w`, or `* (1 + w)` with
/// `plus_one` (Gemma 1-3 store the weight offset by one).
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, plus_one: bool, out: &mut [f32]) -> Result<()> {
    rows_of("rms_norm", x.len(), out.len(), w.len())?;
    let dim = w.len();
    for (xr, or) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mean_sq =
            (xr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / dim as f64) as f32;
        let r = 1.0 / (mean_sq + eps).sqrt();
        for ((o, &v), &g) in or.iter_mut().zip(xr).zip(w) {
            let g = if plus_one { 1.0 + g } else { g };
            *o = v * r * g;
        }
    }
    Ok(())
}

/// LayerNorm over rows of `w.len()` with biased variance, as `torch.nn.functional.layer_norm`.
pub fn layer_norm(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<()> {
    rows_of("layer_norm", x.len(), out.len(), w.len())?;
    let dim = w.len();
    if let Some(b) = b {
        expect_len("layer_norm bias", b.len(), dim)?;
    }
    for (xr, or) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mean = xr.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
        let var = xr
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / dim as f64;
        let r = 1.0 / (var as f32 + eps).sqrt();
        let mean = mean as f32;
        for (i, (o, &v)) in or.iter_mut().zip(xr).enumerate() {
            *o = (v - mean) * r * w[i] + b.map_or(0.0, |b| b[i]);
        }
    }
    Ok(())
}

/// ONNX LayerNormalization over rows of `scale.len()`, as ORT's `ComputeJob`
/// (`layer_norm_impl.cc`): Welford's single pass, `std_dev = sqrt(M2 / n + eps)`, then
/// `(x - mean) / std_dev * scale + bias`, with the multiply-adds fused where ORT's build
/// contracts them: on aarch64 and with `+fma`, but not on baseline x86_64, which has no FMA
/// instruction (`mlas_math::fmadd`). Writes each row's mean and `1 / std_dev`. Rows run on
/// rayon threads, each whole on one, so the split never changes a value.
pub fn layer_norm_welford(
    x: &[f32],
    scale: &[f32],
    bias: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
    mean: &mut [f32],
    inv_std: &mut [f32],
) -> Result<()> {
    rows_of("layer_norm_welford", x.len(), out.len(), scale.len())?;
    let n = scale.len();
    if let Some(b) = bias {
        expect_len("layer_norm_welford bias", b.len(), n)?;
    }
    expect_len("layer_norm_welford mean", mean.len(), x.len() / n)?;
    expect_len("layer_norm_welford inv_std", inv_std.len(), x.len() / n)?;
    // Up to four rows at a time: their Welford chains are independent, so the core runs them
    // side by side, and each row still takes exactly its own steps.
    let group = |xg: &[f32], og: &mut [f32], mg: &mut [f32], rg: &mut [f32]| {
        let mut stats = [(0.0f32, 0.0f32); 4];
        if xg.len() == 4 * n {
            let (r0, r1, r2, r3) = (&xg[..n], &xg[n..2 * n], &xg[2 * n..3 * n], &xg[3 * n..]);
            let (mut mu, mut m2) = ([0.0f32; 4], [0.0f32; 4]);
            for (h, (((&a, &b), &c), &d)) in r0.iter().zip(r1).zip(r2).zip(r3).enumerate() {
                for (k, v) in [a, b, c, d].into_iter().enumerate() {
                    let delta = v - mu[k];
                    mu[k] += delta / (h + 1) as f32;
                    m2[k] = mlas_math::fmadd(delta, v - mu[k], m2[k]);
                }
            }
            for k in 0..4 {
                stats[k] = (mu[k], m2[k]);
            }
        } else {
            for (xr, st) in xg.chunks_exact(n).zip(&mut stats) {
                for (h, &v) in xr.iter().enumerate() {
                    let delta = v - st.0;
                    st.0 += delta / (h + 1) as f32;
                    st.1 = mlas_math::fmadd(delta, v - st.0, st.1);
                }
            }
        }
        for ((((xr, or), m), r), &(mu, m2)) in xg
            .chunks_exact(n)
            .zip(og.chunks_exact_mut(n))
            .zip(mg)
            .zip(rg)
            .zip(&stats)
        {
            let std_dev = (m2 / n as f32 + eps).sqrt();
            match bias {
                Some(b) => {
                    for (((o, &v), &s), &b) in or.iter_mut().zip(xr).zip(scale).zip(b) {
                        *o = mlas_math::fmadd((v - mu) / std_dev, s, b);
                    }
                }
                None => {
                    for ((o, &v), &s) in or.iter_mut().zip(xr).zip(scale) {
                        *o = (v - mu) / std_dev * s;
                    }
                }
            }
            (*m, *r) = (mu, 1.0 / std_dev);
        }
    };
    // ~16 cycles a value: Welford's divide sits on its carried chain.
    let groups = mean.len().div_ceil(4);
    let parts = par::parts(x.len(), par::Work::Elements, groups);
    if parts > 1 {
        x.par_chunks(4 * n)
            .zip(out.par_chunks_mut(4 * n))
            .zip(mean.par_chunks_mut(4).zip(inv_std.par_chunks_mut(4)))
            .with_min_len(groups.div_ceil(parts))
            .for_each(|((xg, og), (mg, rg))| group(xg, og, mg, rg));
    } else {
        x.chunks(4 * n)
            .zip(out.chunks_mut(4 * n))
            .zip(mean.chunks_mut(4).zip(inv_std.chunks_mut(4)))
            .for_each(|((xg, og), (mg, rg))| group(xg, og, mg, rg));
    }
    Ok(())
}

/// `x * sigmoid(x)` in place (transformers `silu`).
pub fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

/// Tanh-approximated GELU in place (transformers `gelu_pytorch_tanh`), in torch's op order:
/// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
pub fn gelu_tanh(x: &mut [f32]) {
    let beta = (2.0 / std::f64::consts::PI).sqrt() as f32;
    for v in x {
        let cube = *v * *v * *v;
        let inner = beta * (*v + 0.044_715 * cube);
        *v = 0.5 * *v * (1.0 + inner.tanh());
    }
}

/// Exact GELU in place (transformers `gelu`): `x / 2 * (1 + erf(x / sqrt 2))`.
pub fn gelu_erf(x: &mut [f32]) {
    for v in x {
        *v = 0.5 * *v * (1.0 + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2));
    }
}

#[cfg(test)]
mod tests {
    /// `gemm_checked` hands raw pointers to the gemm crate, so buffers that do not match
    /// `m` and `k` must stop it in every build (`a` here is longer than `m * k`: no read leaves
    /// it either way).
    #[test]
    #[should_panic(expected = "gemm_checked")]
    fn gemm_checked_refuses_mismatched_buffers() {
        let mut out = [0.0f32; 2];
        super::gemm_checked(
            &[1.0; 5],
            &[1.0; 4],
            1,
            2,
            &mut out,
            gemm::Parallelism::None,
        );
    }

    /// `dot_gemm_order` gives the same bits in its NEON and portable arms, and on aarch64 the
    /// bits gemm gives each output of a single-row product on its matrix-vector path (over 256
    /// outputs, `k` over 2), for lengths around the blocks of eight and values of mixed
    /// magnitude and both zeros.
    #[test]
    fn dot_gemm_order_is_gemms_single_row_sum() {
        let mut s = 7u32;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let m = (s >> 8) as f32 / (1 << 24) as f32 - 0.5;
            m * [1.0, 1e-3, 1e3, 0.0, -0.0][(s % 5) as usize]
        };
        let neon = super::isa::caps().neon;
        for k in [1, 3, 7, 8, 9, 15, 16, 17, 64, 99, 128, 1000] {
            let n = 300;
            let a: Vec<f32> = (0..k).map(|_| next()).collect();
            let b: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let mut gemm_out = vec![0f32; n];
            super::gemm_checked(&a, &b, 1, k, &mut gemm_out, gemm::Parallelism::None);
            for (row, &g) in b.chunks(k).zip(&gemm_out) {
                let portable = super::dot_gemm_order(&a, row, false);
                let fast = super::dot_gemm_order(&a, row, neon);
                assert_eq!(portable.to_bits(), fast.to_bits(), "k {k}");
                if cfg!(target_arch = "aarch64") && k > 2 {
                    assert_eq!(
                        portable.to_bits(),
                        g.to_bits(),
                        "k {k}: gemm {g}, ours {portable}"
                    );
                }
            }
        }
    }

    /// A single row split over the pool, and `matvec_f32` on one thread, give each output the
    /// bits of one unsplit gemm call, at 1, 2 and 8 threads, around gemm's own path switches
    /// (256 outputs, `k` of 2).
    #[test]
    fn single_row_products_keep_gemms_bits_at_any_split() {
        let mut s = 3u32;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1 << 24) as f32 - 0.5
        };
        for (n, k) in [
            (256, 64),
            (257, 64),
            (1000, 2),
            (1000, 3),
            (4096, 99),
            (513, 1027),
        ] {
            let a: Vec<f32> = (0..k).map(|_| next()).collect();
            let b: Vec<f32> = (0..n * k).map(|_| next()).collect();
            let mut want = vec![0f32; n];
            super::gemm_checked(&a, &b, 1, k, &mut want, gemm::Parallelism::None);
            for threads in [1, 2, 8] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let (mut split, mut one) = (vec![0f32; n], vec![0f32; n]);
                pool.install(|| super::matmul_f32(&a, &b, 1, k, n, &mut split))
                    .unwrap();
                pool.install(|| super::matvec_f32(&a, &b, &mut one))
                    .unwrap();
                for got in [&split, &one] {
                    let same = got
                        .iter()
                        .zip(&want)
                        .all(|(x, y)| x.to_bits() == y.to_bits());
                    assert!(same, "n {n}, k {k}, {threads} threads");
                }
            }
        }
    }

    /// `m * k` here wraps to 0 in a release build, so an unchecked product would match the
    /// empty buffers; the checked one does not.
    #[cfg(target_pointer_width = "64")]
    #[test]
    #[should_panic(expected = "gemm_checked")]
    fn gemm_checked_refuses_products_that_wrap() {
        super::gemm_checked(&[], &[], 1 << 33, 1 << 31, &mut [], gemm::Parallelism::None);
    }
}
