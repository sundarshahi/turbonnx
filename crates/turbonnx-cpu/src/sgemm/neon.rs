// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/aarch64/SgemmKernelNeon.S. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! The NEON kernel (`MlasSgemmKernelZero` / `MlasSgemmKernelAdd`): 1, 2 or 4 rows of C by 8 or
//! 16 columns in registers (`ComputeBlockLoop`). Each k step broadcasts one A value per row
//! against the panel's row of B (`fmla v.4s, b.4s, a.s[lane]`): four k at a time with each
//! row's four A values in one register (`BlockBy4Loop`), then one at a time (`BlockBy1Loop`).
//! So every output is one fused multiply-add chain over k in order, as `tile_portable`'s.
//!
//! NEON is part of the aarch64 base ISA, so no feature check is needed.

use core::arch::aarch64::*;

use super::{MR, NR, finish_one};

/// `acc[row][v] = Σ_kk a[row][kk] · b[kk][4v..4v + 4]` over `k`: `R` rows of A from `a` (row
/// stride `lda`), B's rows from `b` (stride `ldb`: 16 in a panel), `V` vectors of 4 columns.
///
/// # Safety
/// `a.add(row * lda + kk)` for `row < R`, `kk < k`, and `b.add(kk * ldb + j)` for `kk < k`,
/// `j < 4 * V <= 16`, are initialised and readable.
#[inline(always)]
unsafe fn block<const R: usize, const V: usize>(
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
) -> [[float32x4_t; V]; R] {
    // SAFETY: every load below is inside the bounds the caller guarantees: A loads read
    // `kk..kk + 4` with `kk + 4 <= k` (by 4) or `kk < k` (by 1) of a row `< R`; B loads read
    // 4 values at `kk * ldb + 4v` with `kk < k`, `v < V`, so `4v + 4 <= 4V`.
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); V]; R];
        let load_b = |kk: usize| -> [float32x4_t; V] {
            core::array::from_fn(|v| vld1q_f32(b.add(kk * ldb + 4 * v)))
        };
        let mut kk = 0;
        while kk + 4 <= k {
            let av: [float32x4_t; R] = core::array::from_fn(|row| vld1q_f32(a.add(row * lda + kk)));
            let b0 = load_b(kk);
            for (acc, &ar) in acc.iter_mut().zip(&av) {
                for (s, &bv) in acc.iter_mut().zip(&b0) {
                    *s = vfmaq_laneq_f32::<0>(*s, bv, ar);
                }
            }
            let b1 = load_b(kk + 1);
            for (acc, &ar) in acc.iter_mut().zip(&av) {
                for (s, &bv) in acc.iter_mut().zip(&b1) {
                    *s = vfmaq_laneq_f32::<1>(*s, bv, ar);
                }
            }
            let b2 = load_b(kk + 2);
            for (acc, &ar) in acc.iter_mut().zip(&av) {
                for (s, &bv) in acc.iter_mut().zip(&b2) {
                    *s = vfmaq_laneq_f32::<2>(*s, bv, ar);
                }
            }
            let b3 = load_b(kk + 3);
            for (acc, &ar) in acc.iter_mut().zip(&av) {
                for (s, &bv) in acc.iter_mut().zip(&b3) {
                    *s = vfmaq_laneq_f32::<3>(*s, bv, ar);
                }
            }
            kk += 4;
        }
        while kk < k {
            let bk = load_b(kk);
            for (row, acc) in acc.iter_mut().enumerate() {
                let x = *a.add(row * lda + kk);
                for (s, &bv) in acc.iter_mut().zip(&bk) {
                    *s = vfmaq_n_f32(*s, bv, x);
                }
            }
            kk += 1;
        }
        acc
    }
}

/// Finishes `acc` into the `R x cw` block of C at `c` (`OutputBlock`): whole vectors with
/// vector stores, a partial tile through a stack copy, one value at a time.
///
/// # Safety
/// `c.add(row * ldc + j)` for `row < R`, `j < cw <= 4 * V` is this thread's to read and write.
#[inline(always)]
unsafe fn store<const R: usize, const V: usize>(
    acc: [[float32x4_t; V]; R],
    cw: usize,
    c: *mut f32,
    ldc: usize,
    alpha: f32,
    beta: f32,
) {
    for (row, acc) in acc.iter().enumerate() {
        // SAFETY: row `row < R` of the caller's block.
        let cr = unsafe { c.add(row * ldc) };
        if cw == 4 * V {
            for (v, &s) in acc.iter().enumerate() {
                // SAFETY: columns `4v..4v + 4 <= cw` of row `row`: inside the block.
                unsafe {
                    let p = cr.add(4 * v);
                    let res = if beta == 0.0 {
                        vmulq_n_f32(s, alpha)
                    } else {
                        let old = vld1q_f32(p);
                        let old = if beta == 1.0 {
                            old
                        } else {
                            vmulq_n_f32(old, beta)
                        };
                        vfmaq_n_f32(old, s, alpha)
                    };
                    vst1q_f32(p, res);
                }
            }
        } else {
            let mut tmp = [0.0f32; NR];
            for (v, &s) in acc.iter().enumerate() {
                // SAFETY: 4 values at `4v`, `v < V <= 4`: inside `tmp`.
                unsafe { vst1q_f32(tmp.as_mut_ptr().add(4 * v), s) };
            }
            for (j, &t) in tmp.iter().enumerate().take(cw) {
                // SAFETY: column `j < cw` of row `row`: inside the block.
                finish_one(t, unsafe { &mut *cr.add(j) }, alpha, beta);
            }
        }
    }
}

/// `block` then `store` for `R` rows and `V` vectors.
///
/// # Safety
/// As `tile`, with `r = R` and `cw <= 4 * V`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn run<const R: usize, const V: usize>(
    cw: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    alpha: f32,
    beta: f32,
) {
    // SAFETY: the caller's contract.
    unsafe { store::<R, V>(block::<R, V>(k, a, lda, b, ldb), cw, c, ldc, alpha, beta) }
}

/// `super::tile` on NEON: the 8-column kernel for a panel of at most 8 live columns, else 16.
///
/// # Safety
/// As `super::tile`: `r` is 1, 2 or 4 and `cw` is 1 to 16.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn tile(
    r: usize,
    cw: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    alpha: f32,
    beta: f32,
) {
    // SAFETY: the caller's contract; each arm's `R` is `r` and `cw <= 4 * V`.
    unsafe {
        match (r, cw <= 8) {
            (MR, false) => run::<4, 4>(cw, k, a, lda, b, ldb, c, ldc, alpha, beta),
            (MR, true) => run::<4, 2>(cw, k, a, lda, b, ldb, c, ldc, alpha, beta),
            (2, false) => run::<2, 4>(cw, k, a, lda, b, ldb, c, ldc, alpha, beta),
            (2, true) => run::<2, 2>(cw, k, a, lda, b, ldb, c, ldc, alpha, beta),
            (_, false) => run::<1, 4>(cw, k, a, lda, b, ldb, c, ldc, alpha, beta),
            (_, true) => run::<1, 2>(cw, k, a, lda, b, ldb, c, ldc, alpha, beta),
        }
    }
}
