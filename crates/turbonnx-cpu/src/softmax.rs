// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/compute.cpp. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! MLAS's f32 Softmax and LogSoftmax (`MlasComputeSoftmaxThreaded`), one row at a time:
//! `MlasReduceMaximumF32Kernel`, then `MlasComputeSumExpF32Kernel` (its narrow-range exp,
//! two four-lane accumulators' worth of unrolling into one, the pairwise reduce, then the tail
//! one by one), then a scale by `1 / sum`, or `x - max - ln(sum)` for LogSoftmax. On aarch64
//! this is ORT 1.32's own sequence, so the bits are ORT's (`softmax_matches_ort_1_32_bits`).
//!
//! The NEON body runs at the `neon` ISA level and above; the portable body below it does the
//! same operations lane by lane (`fmax` is NEON's `FMAX`, NaN and the sign of zero included), so
//! every level gives the same bits. Rows split across threads only whole.

// The constants are MLAS's own literals, digit for digit.
#![allow(clippy::excessive_precision, clippy::approx_constant)]

use turbonnx_core::{Result, TurbonnxError};

use crate::mlas_math::fmadd;
use crate::par;

// `MlasExpConstants` (compute.cpp), the fields the sum-exp reads.
const LOWER_RANGE_SUM_EXP: f32 = -88.3762626647949;
const ROUNDING_BIAS: f32 = 12582912.0;
const LOG2_RECIPROCAL: f32 = 1.44269504088896341;
const LOG2_HIGH: f32 = -6.93145752e-1;
const LOG2_LOW: f32 = -1.42860677e-6;
const POLY: [f32; 5] = [
    f32::from_bits(0x3ab4_a000), // 0x1.694000p-10
    f32::from_bits(0x3c09_2f6e), // 0x1.125edcp-7
    f32::from_bits(0x3d2a_adad), // 0x1.555b5ap-5
    f32::from_bits(0x3e2a_aa28), // 0x1.555450p-3
    f32::from_bits(0x3eff_fffb), // 0x1.fffff6p-2
];
const POLY_56: f32 = 1.0;
const MAXIMUM_EXPONENT: i32 = 0x3F80_0000;

/// Softmax (or, with `log`, LogSoftmax) of each contiguous row of `row_len` in `x`, in place,
/// rows on rayon threads (`par::rows`). `Err(Shape)` when `x` is not whole rows.
pub fn softmax_rows_f32(x: &mut [f32], row_len: usize, log: bool) -> Result<()> {
    if x.is_empty() {
        return Ok(());
    }
    if row_len == 0 || !x.len().is_multiple_of(row_len) {
        return Err(TurbonnxError::Shape(format!(
            "softmax: {} values are not rows of {row_len}",
            x.len()
        )));
    }
    par::rows(x, row_len, |r| row_f32(r, log));
    Ok(())
}

/// One row, on NEON where the level allows it.
fn row_f32(x: &mut [f32], log: bool) {
    #[cfg(target_arch = "aarch64")]
    if crate::isa::caps().neon {
        // SAFETY: the CPU has NEON (`caps`).
        unsafe { neon::row(x, log) };
        return;
    }
    portable::row(x, log);
}

/// NEON's `FMAX`: a NaN operand gives a NaN, and `+0` beats `-0`.
#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if a > b {
        a
    } else if b > a {
        b
    } else {
        f32::from_bits(a.to_bits() & b.to_bits())
    }
}

/// A NaN anywhere in a row (or a `+inf`, whose `inf - inf` is one) makes the sum NaN, and every
/// output NaN. Which NaN MLAS's arithmetic carries depends on the order the compiler puts each
/// operation's operands in, so both bodies write `f32::NAN` over such a row instead: one NaN,
/// at every level (and the one ORT gives for a row of `-inf` or with a `+inf`). Returns whether
/// it did. One known difference from ORT: on aarch64 ORT passes an input NaN through, so a row
/// whose input NaN carries a payload or the sign bit (a `Neg`'d NaN, `0xffc00000`) gives that
/// NaN in ORT and `0x7fc00000` here. Both are NaN; only a `to_bits` compare sees it, and
/// "bit-equal to ORT" does not cover such rows.
fn nan_row(x: &mut [f32], sum: f32) -> bool {
    if sum.is_nan() {
        x.fill(f32::NAN);
    }
    sum.is_nan()
}

/// `std::max(m, v)`, the tail's: `v` only when `m < v`, so a NaN `v` is skipped.
#[inline(always)]
fn tail_max(m: f32, v: f32) -> f32 {
    if m < v { v } else { m }
}

mod portable {
    use super::*;

    type F4 = [f32; 4];

    fn load(x: &[f32]) -> F4 {
        x[..4].try_into().expect("four values")
    }

    fn max4(a: F4, b: F4) -> F4 {
        std::array::from_fn(|i| fmax(a[i], b[i]))
    }

    /// `MlasComputeSumExpVector` on one lane.
    #[inline(always)]
    fn sum_exp(v: f32, neg_max: f32) -> f32 {
        let v = fmax(LOWER_RANGE_SUM_EXP, v + neg_max);
        let biased = fmadd(v, LOG2_RECIPROCAL, ROUNDING_BIAS);
        let m = biased - ROUNDING_BIAS;
        let v = fmadd(m, LOG2_HIGH, v);
        let v = fmadd(m, LOG2_LOW, v);
        let normal = (biased.to_bits() as i32)
            .wrapping_shl(23)
            .wrapping_add(MAXIMUM_EXPONENT);
        let mut p = POLY[0];
        for &c in &POLY[1..] {
            p = fmadd(p, v, c);
        }
        let p = fmadd(p, v, POLY_56);
        let p = fmadd(p, v, POLY_56);
        p * f32::from_bits(normal as u32)
    }

    pub(super) fn row(x: &mut [f32], log: bool) {
        // MlasReduceMaximumF32Kernel.
        let (body16, rest) = x.as_chunks::<16>();
        let (body4, tail) = rest.as_chunks::<4>();
        let mut max = f32::MIN;
        if x.len() >= 4 {
            let mut m = [[f32::MIN; 4]; 4];
            for c in body16 {
                for (j, mj) in m.iter_mut().enumerate() {
                    *mj = max4(*mj, load(&c[4 * j..]));
                }
            }
            let mut m0 = if body16.is_empty() {
                m[0]
            } else {
                max4(max4(m[0], m[1]), max4(m[2], m[3]))
            };
            for c in body4 {
                m0 = max4(m0, *c);
            }
            max = fmax(fmax(m0[0], m0[1]), fmax(m0[2], m0[3]));
        }
        for &v in tail {
            max = tail_max(max, v);
        }
        let neg_max = -max;

        // MlasComputeSumExpF32Kernel: its eight-at-a-time loop adds each four in turn, so
        // every whole four in order, into one accumulator.
        let n = x.len();
        let mut sum = 0.0f32;
        let i = n / 4 * 4;
        if n >= 4 {
            let mut acc = [0.0f32; 4];
            for c in x[..i].as_chunks_mut::<4>().0 {
                let e: F4 = std::array::from_fn(|l| sum_exp(c[l], neg_max));
                for (a, e) in acc.iter_mut().zip(e) {
                    *a += e;
                }
                if !log {
                    *c = e;
                }
            }
            sum = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        }
        for v in &mut x[i..] {
            let e = sum_exp(*v, neg_max);
            sum += e;
            if !log {
                *v = e;
            }
        }

        if nan_row(x, sum) {
            return;
        }
        if log {
            // MlasComputeLogSoftmaxOutputF32Kernel.
            let ln = sum.ln();
            x.iter_mut().for_each(|v| *v = *v + neg_max - ln);
        } else {
            // MlasComputeSoftmaxOutputF32Kernel.
            let scale = 1.0 / sum;
            x.iter_mut().for_each(|v| *v *= scale);
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use super::*;

    /// `MlasComputeSumExpVector`.
    #[inline]
    #[target_feature(enable = "neon")]
    fn sum_exp(v: float32x4_t, neg_max: float32x4_t) -> float32x4_t {
        let v = vmaxq_f32(vdupq_n_f32(LOWER_RANGE_SUM_EXP), vaddq_f32(v, neg_max));
        let bias = vdupq_n_f32(ROUNDING_BIAS);
        let biased = vfmaq_f32(bias, v, vdupq_n_f32(LOG2_RECIPROCAL));
        let m = vsubq_f32(biased, bias);
        let v = vfmaq_f32(v, m, vdupq_n_f32(LOG2_HIGH));
        let v = vfmaq_f32(v, m, vdupq_n_f32(LOG2_LOW));
        let normal = vaddq_s32(
            vshlq_n_s32::<23>(vreinterpretq_s32_f32(biased)),
            vdupq_n_s32(MAXIMUM_EXPONENT),
        );
        let mut p = vdupq_n_f32(POLY[0]);
        for &c in &POLY[1..] {
            p = vfmaq_f32(vdupq_n_f32(c), p, v);
        }
        let p = vfmaq_f32(vdupq_n_f32(POLY_56), p, v);
        let p = vfmaq_f32(vdupq_n_f32(POLY_56), p, v);
        vmulq_f32(p, vreinterpretq_f32_s32(normal))
    }

    #[inline(always)]
    fn load(x: &[f32], i: usize) -> float32x4_t {
        let c = &x[i..i + 4];
        // SAFETY: `c` is four f32s.
        unsafe { vld1q_f32(c.as_ptr()) }
    }

    #[inline(always)]
    fn store(x: &mut [f32], i: usize, v: float32x4_t) {
        let c = &mut x[i..i + 4];
        // SAFETY: `c` is four f32s.
        unsafe { vst1q_f32(c.as_mut_ptr(), v) }
    }

    #[target_feature(enable = "neon")]
    pub(super) fn row(x: &mut [f32], log: bool) {
        let n = x.len();

        // MlasReduceMaximumF32Kernel.
        let mut max = f32::MIN;
        let mut i = 0;
        if n >= 4 {
            let mut m0 = vdupq_n_f32(max);
            if n >= 16 {
                let (mut m1, mut m2, mut m3) = (m0, m0, m0);
                while n - i >= 16 {
                    m0 = vmaxq_f32(m0, load(x, i));
                    m1 = vmaxq_f32(m1, load(x, i + 4));
                    m2 = vmaxq_f32(m2, load(x, i + 8));
                    m3 = vmaxq_f32(m3, load(x, i + 12));
                    i += 16;
                }
                m0 = vmaxq_f32(m0, m1);
                m2 = vmaxq_f32(m2, m3);
                m0 = vmaxq_f32(m0, m2);
            }
            while n - i >= 4 {
                m0 = vmaxq_f32(m0, load(x, i));
                i += 4;
            }
            max = vmaxvq_f32(m0);
        }
        for &v in &x[i..] {
            max = tail_max(max, v);
        }
        let neg_max = -max;
        let nm = vdupq_n_f32(neg_max);

        // MlasComputeSumExpF32Kernel.
        let mut sum = 0.0f32;
        let mut i = 0;
        if n >= 4 {
            let mut acc = vdupq_n_f32(0.0);
            while n - i >= 8 {
                let v0 = sum_exp(load(x, i), nm);
                let v1 = sum_exp(load(x, i + 4), nm);
                acc = vaddq_f32(acc, v0);
                acc = vaddq_f32(acc, v1);
                if !log {
                    store(x, i, v0);
                    store(x, i + 4, v1);
                }
                i += 8;
            }
            while n - i >= 4 {
                let v = sum_exp(load(x, i), nm);
                acc = vaddq_f32(acc, v);
                if !log {
                    store(x, i, v);
                }
                i += 4;
            }
            let acc = vpaddq_f32(acc, acc);
            sum = vgetq_lane_f32::<0>(vpaddq_f32(acc, acc));
        }
        for v in &mut x[i..] {
            let e = vgetq_lane_f32::<0>(sum_exp(vdupq_n_f32(*v), nm));
            sum += e;
            if !log {
                *v = e;
            }
        }

        if nan_row(x, sum) {
            return;
        }
        let mut i = 0;
        if log {
            // MlasComputeLogSoftmaxOutputF32Kernel.
            let ln = sum.ln();
            let lv = vdupq_n_f32(ln);
            while n - i >= 4 {
                store(x, i, vsubq_f32(vaddq_f32(load(x, i), nm), lv));
                i += 4;
            }
            x[i..].iter_mut().for_each(|v| *v = *v + neg_max - ln);
        } else {
            // MlasComputeSoftmaxOutputF32Kernel.
            let scale = 1.0 / sum;
            let sv = vdupq_n_f32(scale);
            while n - i >= 4 {
                store(x, i, vmulq_f32(sv, load(x, i)));
                i += 4;
            }
            x[i..].iter_mut().for_each(|v| *v *= scale);
        }
    }
}
