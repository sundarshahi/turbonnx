// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/quantization/dynamicquantizelinear.cc, onnxruntime/core/util/qmath.h, onnxruntime/core/mlas/lib/quantize.cpp and onnxruntime/core/mlas/lib/compute.cpp. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! DynamicQuantizeLinear's arithmetic: the scale and zero point from the input's range, and the
//! u8 quantisation. The min/max and quantise passes run NEON when `isa::caps().neon` allows,
//! else a portable version with the same bits. `qgemm::quantize_pack_a` runs the same two passes,
//! the second writing each 8 values straight into packed panels (`quantize_blocks`).

use rayon::prelude::*;
use turbonnx_core::{Result, TurbonnxError};

/// Elements per block of a split pass, `par::parts` blocks of `x`: a multiple of 64, so every
/// block but the last is whole NEON vectors.
fn block_len(len: usize) -> Option<usize> {
    let parts = crate::par::parts(len.saturating_mul(4), crate::par::Work::Bytes, len / 64);
    (parts > 1).then(|| len.div_ceil(parts).next_multiple_of(64))
}

/// C++ `std::min(a, b)`: `b < a ? b : a`, so a NaN `b` is skipped and a NaN `a` sticks.
fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// C++ `std::max(a, b)`: `a < b ? b : a`.
fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// `GetQuantizationParameter<uint8_t>` (`qmath.h`): the range of `x`, widened to include 0,
/// mapped onto `[0, 255]`, as `(scale, zero_point)`.
///
/// The min/max pass is MLAS's `MlasReduceMinimumMaximumF32Kernel` (`compute.cpp`) as built for
/// arm64: NEON lanes over the first `len - len % 4` elements, where FMIN/FMAX make a NaN stick,
/// then a scalar `std::min`/`std::max` tail that skips a NaN.
///
/// The lanes part is the minimum and maximum of `x[..len - len % 4]` and the seeds `f32::MAX` /
/// `f32::MIN`, or NaN for both when it holds a NaN. Min and max are order-free (a `-0` against
/// a `+0` changes no output: see `lanes_min_max`), so it runs in blocks, on rayon threads for a
/// large input, with the single pass's result.
///
/// ponytail: the single-pass result, which is ORT's with one intra-op thread; ORT's thread pool
/// splits inputs above roughly 10^5 elements (with default intra-op threads) into blocks and
/// drops a block holding a NaN, so its result there differs only when such an input holds a
/// NaN. Port the block split if a real model ever feeds DynamicQuantizeLinear a NaN.
pub(crate) fn params(x: &[f32], neon: bool) -> (f32, u8) {
    let (lanes, tail) = x.split_at(x.len() - x.len() % 4);
    let (min, max) = if let Some(block) = block_len(lanes.len()) {
        lanes
            .par_chunks(block)
            .map(|b| lanes_min_max(b, neon))
            .reduce(|| (f32::MAX, f32::MIN), merge_min_max)
    } else {
        lanes_min_max(lanes, neon)
    };
    scale_and_zero_point((min, max), tail.iter().copied())
}

/// `params` from the lanes part's `(min, max)`: folds in the tail (`std::min`/`std::max`,
/// skipping a NaN), widens to include 0 and maps onto `[0, 255]`.
fn scale_and_zero_point(
    (mut min, mut max): (f32, f32),
    tail: impl Iterator<Item = f32>,
) -> (f32, u8) {
    for v in tail {
        (min, max) = (cpp_min(min, v), cpp_max(max, v));
    }
    let min = cpp_min(min, 0.0);
    let max = cpp_max(max, 0.0);

    let scale = if max == min { 1.0 } else { (max - min) / 255.0 };
    let initial_zero_point = 0.0 - min / scale;
    // The clamp comes before the rounding, in `std::max(qmin, std::min(qmax, zp))` order: a NaN
    // `initial_zero_point` becomes 255. Bounded: the clamped value is a finite number in
    // [0, 255].
    let zero_point = cpp_max(0.0, cpp_min(255.0, initial_zero_point)).round_ties_even() as u8;
    (scale, zero_point)
}

/// The minimum and maximum of `x` and the seeds `f32::MAX` / `f32::MIN`, NaN for both when `x`
/// holds a NaN: MLAS's FMIN/FMAX lanes, which make a NaN stick. A `-0` against a `+0` may come
/// out either way; that changes no output: a zero minimum or maximum enters the scale and zero
/// point only through `max - min`, `max == min` and `0 - min / scale`, which give the same
/// values for either sign.
fn lanes_min_max(x: &[f32], neon: bool) -> (f32, f32) {
    #[cfg(target_arch = "aarch64")]
    if neon {
        // SAFETY: NEON is part of the aarch64 base ISA; `neon` is the caller's `caps()` read.
        return unsafe { neon::min_max(x) };
    }
    let _ = neon;
    // Eight independent lanes, so the loop vectorises.
    let (mut min, mut max, mut nan) = ([f32::MAX; 8], [f32::MIN; 8], [false; 8]);
    let (blocks, rest) = x.as_chunks::<8>();
    for b in blocks {
        for (i, &v) in b.iter().enumerate() {
            nan[i] |= v.is_nan();
            min[i] = min[i].min(v);
            max[i] = max[i].max(v);
        }
    }
    for (i, &v) in rest.iter().enumerate() {
        nan[i] |= v.is_nan();
        min[i] = min[i].min(v);
        max[i] = max[i].max(v);
    }
    let lanes = (0..8).fold((f32::MAX, f32::MIN), |acc, i| {
        merge_min_max(acc, (min[i], max[i]))
    });
    if nan.contains(&true) {
        (f32::NAN, f32::NAN)
    } else {
        lanes
    }
}

/// Two blocks' `lanes_min_max`, as one block's.
fn merge_min_max(a: (f32, f32), b: (f32, f32)) -> (f32, f32) {
    if a.0.is_nan() || b.0.is_nan() {
        (f32::NAN, f32::NAN)
    } else {
        (a.0.min(b.0), a.1.max(b.1))
    }
}

/// `MlasQuantizeLinearVector` (`quantize.cpp`) for one value: divide, clamp to the
/// zero-point-shifted `[0, 255]` with FMAXNM/FMINNM (which pick the number over a NaN, as
/// `f32::max`/`f32::min` do), round half to even, then add the zero point back.
fn dynamic_quantize_value(v: f32, scale: f32, zero_point: u8) -> u8 {
    let zp = f32::from(zero_point);
    let q = (v / scale).max(-zp).min(255.0 - zp);
    // Bounded: `q` is a finite whole number in [-zp, 255 - zp].
    (q.round_ties_even() + zp) as u8
}

/// `y[i] = dynamic_quantize_value(x[i], ..)` on this thread; `y` is as long as `x`.
/// The length check is a real `assert!`, not a debug one: the NEON path writes `y` through
/// `unsafe`. It is one compare per call, and a call covers a chunk of a tensor.
pub(crate) fn quantize(x: &[f32], scale: f32, zero_point: u8, y: &mut [u8], neon: bool) {
    assert_eq!(x.len(), y.len(), "quantize: x and y differ in length");
    #[cfg(target_arch = "aarch64")]
    if neon {
        // SAFETY: as in `lanes_min_max`; the assert above made `y` as long as `x`.
        return unsafe { neon::quantize(x, scale, zero_point, y) };
    }
    let _ = neon;
    for (d, &v) in y.iter_mut().zip(x) {
        *d = dynamic_quantize_value(v, scale, zero_point);
    }
}

/// `quantize` for a packing: each 8 values' bytes go to `put(block, bytes)`, the last block
/// padded with 128 (i8 0 once the packing flips the top bit). Returns the wrapping sum of the
/// values as i8 (`q − 128`), the row sum a u8 A's packing keeps.
pub(crate) fn quantize_blocks(
    x: &[f32],
    scale: f32,
    zero_point: u8,
    neon: bool,
    mut put: impl FnMut(usize, [u8; 8]),
) -> i32 {
    let (blocks, rest) = x.as_chunks::<8>();
    #[cfg(target_arch = "aarch64")]
    let mut sum = if neon {
        // SAFETY: as in `lanes_min_max`.
        unsafe { neon::quantize_blocks(blocks, scale, zero_point, &mut put) }
    } else {
        portable_blocks(blocks, scale, zero_point, &mut put)
    };
    #[cfg(not(target_arch = "aarch64"))]
    let mut sum = {
        let _ = neon;
        portable_blocks(blocks, scale, zero_point, &mut put)
    };
    if !rest.is_empty() {
        let mut raw = [128u8; 8];
        for (d, &v) in raw.iter_mut().zip(rest) {
            *d = dynamic_quantize_value(v, scale, zero_point);
            sum = sum.wrapping_add(i32::from(*d) - 128);
        }
        put(blocks.len(), raw);
    }
    sum
}

fn portable_blocks(
    blocks: &[[f32; 8]],
    scale: f32,
    zero_point: u8,
    put: &mut impl FnMut(usize, [u8; 8]),
) -> i32 {
    let mut sum = 0i32;
    for (i, b) in blocks.iter().enumerate() {
        let raw = b.map(|v| dynamic_quantize_value(v, scale, zero_point));
        sum = raw
            .iter()
            .fold(sum, |s, &q| s.wrapping_add(i32::from(q) - 128));
        put(i, raw);
    }
    sum
}

/// DynamicQuantizeLinear of `x` into `y` (as long as `x`): returns the scale and zero point.
/// Both passes run on rayon threads for a large `x`; any split gives the same bytes.
pub fn dynamic_quantize_linear(x: &[f32], y: &mut [u8]) -> Result<(f32, u8)> {
    if x.len() != y.len() {
        return Err(TurbonnxError::Shape(format!(
            "DynamicQuantizeLinear: {} outputs for {} inputs",
            y.len(),
            x.len()
        )));
    }
    let neon = crate::isa::caps().neon;
    let (scale, zero_point) = params(x, neon);
    if let Some(block) = block_len(x.len()) {
        y.par_chunks_mut(block)
            .zip(x.par_chunks(block))
            .for_each(|(y, x)| quantize(x, scale, zero_point, y, neon));
    } else {
        quantize(x, scale, zero_point, y, neon);
    }
    Ok((scale, zero_point))
}

#[cfg(target_arch = "aarch64")]
mod neon {
    //! NEON is part of the aarch64 base ISA, so no feature check is needed.

    use core::arch::aarch64::*;

    use super::{dynamic_quantize_value, merge_min_max};

    /// `lanes_min_max` with FMIN/FMAX over two 4-lane accumulators: a NaN sticks in its lane.
    ///
    /// # Safety
    /// None beyond NEON, which aarch64 always has.
    pub(super) unsafe fn min_max(x: &[f32]) -> (f32, f32) {
        let (blocks, rest) = x.as_chunks::<8>();
        // SAFETY: each load reads 4 values inside one 8-value block.
        let (lo, hi) = unsafe {
            let (mut lo0, mut lo1) = (vdupq_n_f32(f32::MAX), vdupq_n_f32(f32::MAX));
            let (mut hi0, mut hi1) = (vdupq_n_f32(f32::MIN), vdupq_n_f32(f32::MIN));
            for b in blocks {
                let (v0, v1) = (vld1q_f32(b.as_ptr()), vld1q_f32(b.as_ptr().add(4)));
                (lo0, lo1) = (vminq_f32(lo0, v0), vminq_f32(lo1, v1));
                (hi0, hi1) = (vmaxq_f32(hi0, v0), vmaxq_f32(hi1, v1));
            }
            let (mut lo, mut hi) = ([0f32; 8], [0f32; 8]);
            vst1q_f32(lo.as_mut_ptr(), lo0);
            vst1q_f32(lo.as_mut_ptr().add(4), lo1);
            vst1q_f32(hi.as_mut_ptr(), hi0);
            vst1q_f32(hi.as_mut_ptr().add(4), hi1);
            (lo, hi)
        };
        // FMIN and FMAX each make a NaN stick in its lane, so a NaN shows in both.
        let lanes = lo
            .iter()
            .zip(&hi)
            .fold((f32::MAX, f32::MIN), |acc, (&l, &h)| {
                merge_min_max(acc, (l, h))
            });
        rest.iter()
            .fold(lanes, |acc, &v| merge_min_max(acc, (v, v)))
    }

    /// `quantize` eight values at a time (`Quantiser`).
    ///
    /// # Safety
    /// `y` is as long as `x`.
    pub(super) unsafe fn quantize(x: &[f32], scale: f32, zero_point: u8, y: &mut [u8]) {
        let (blocks, rest) = x.as_chunks::<8>();
        // SAFETY: block `i` writes y[8i..8i + 8], inside `y`, which is as long as `x`.
        unsafe {
            let q = Quantiser::new(scale, zero_point);
            for (i, b) in blocks.iter().enumerate() {
                let (q0, q1) = q.block(b);
                vst1_u8(y.as_mut_ptr().add(8 * i), narrow(q0, q1));
            }
        }
        let done = x.len() - rest.len();
        for (d, &v) in y[done..].iter_mut().zip(rest) {
            *d = dynamic_quantize_value(v, scale, zero_point);
        }
    }

    /// `super::quantize_blocks` for the whole blocks: the bytes, and the sum of `q − 128`.
    ///
    /// # Safety
    /// None beyond NEON.
    pub(super) unsafe fn quantize_blocks(
        blocks: &[[f32; 8]],
        scale: f32,
        zero_point: u8,
        put: &mut impl FnMut(usize, [u8; 8]),
    ) -> i32 {
        // SAFETY: registers and the 8-byte array only.
        unsafe {
            let q = Quantiser::new(scale, zero_point);
            let mut acc = vdupq_n_u32(0);
            for (i, b) in blocks.iter().enumerate() {
                let (q0, q1) = q.block(b);
                acc = vaddq_u32(acc, vaddq_u32(q0, q1));
                put(
                    i,
                    vget_lane_u64::<0>(vreinterpret_u64_u8(narrow(q0, q1))).to_ne_bytes(),
                );
            }
            // Each lane sums at most 2 x 255 per block; wrapping keeps the i32 sum exact mod 2^32.
            (vaddvq_u32(acc) as i32).wrapping_sub((blocks.len() as i32).wrapping_mul(8 * 128))
        }
    }

    /// FDIV, FMAXNM, FMINNM, FRINTN, FADD, then FCVTZU, which is exact for the whole numbers in
    /// [0, 255] the steps before leave.
    struct Quantiser {
        s: float32x4_t,
        lo: float32x4_t,
        hi: float32x4_t,
        z: float32x4_t,
    }

    impl Quantiser {
        #[inline(always)]
        unsafe fn new(scale: f32, zero_point: u8) -> Self {
            let zp = f32::from(zero_point);
            // SAFETY: registers only.
            unsafe {
                Quantiser {
                    s: vdupq_n_f32(scale),
                    lo: vdupq_n_f32(-zp),
                    hi: vdupq_n_f32(255.0 - zp),
                    z: vdupq_n_f32(zp),
                }
            }
        }

        /// One 8-value block as two vectors of u32 in [0, 255].
        #[inline(always)]
        unsafe fn block(&self, b: &[f32; 8]) -> (uint32x4_t, uint32x4_t) {
            // SAFETY: two loads of 4 inside the block.
            unsafe {
                let q = |v: float32x4_t| {
                    let v = vminnmq_f32(vmaxnmq_f32(vdivq_f32(v, self.s), self.lo), self.hi);
                    vcvtq_u32_f32(vaddq_f32(vrndnq_f32(v), self.z))
                };
                (q(vld1q_f32(b.as_ptr())), q(vld1q_f32(b.as_ptr().add(4))))
            }
        }
    }

    /// Two vectors of values in [0, 255] as 8 bytes.
    #[inline(always)]
    unsafe fn narrow(q0: uint32x4_t, q1: uint32x4_t) -> uint8x8_t {
        // SAFETY: registers only.
        unsafe { vmovn_u16(vcombine_u16(vmovn_u32(q0), vmovn_u32(q1))) }
    }
}

#[cfg(test)]
mod tests {
    /// `quantize` writes through `unsafe` on aarch64, so a length mismatch must stop it in
    /// every build, not only with debug assertions (here on the portable path, which is safe
    /// either way).
    #[test]
    #[should_panic(expected = "quantize")]
    fn quantize_refuses_mismatched_lengths() {
        super::quantize(&[1.0; 4], 1.0, 0, &mut [0u8; 3], false);
    }
}
