// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/erf.cpp, onnxruntime/core/mlas/lib/logistic.cpp, onnxruntime/core/mlas/lib/tanh.cpp and onnxruntime/core/mlas/lib/compute.cpp. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! MLAS's f32 polynomials for Erf, Sigmoid (logistic), Tanh and Exp, one lane at a time.
//!
//! Each function is branch-free (both erf halves are computed and one is selected), so a
//! loop over a slice compiles to NEON, and an element's value never depends on where it sits
//! in a slice or on how a slice is split across threads. Sigmoid, Tanh and Exp fuse every
//! multiply-add as MLAS's `MlasMultiplyAddFloat32x4` (`vfmaq_f32`) does (`fmadd`), and on
//! aarch64 match ORT 1.32 bit for bit on 2 M inputs. Erf has two bodies: `erf_fused_in_place`
//! is `MlasErfKernel`'s vector body (fused, ORT 1.32's bits on aarch64), and `erf_in_place`
//! keeps MLAS's scalar loop's arithmetic (see `erf_f32`) for an Erf a dynamic quantize reads.
//! A clamp is written `if x < lo`, which keeps a NaN, as `vmaxq_f32`/`vminq_f32` do.

// The constants are MLAS's own literals, digit for digit.
#![allow(clippy::excessive_precision, clippy::approx_constant)]

#[inline(always)]
fn at_least(v: f32, lo: f32) -> f32 {
    if v < lo { lo } else { v }
}

#[inline(always)]
fn at_most(v: f32, hi: f32) -> f32 {
    if v > hi { hi } else { v }
}

/// `a * b + c`, fused where the target has a fused multiply-add instruction (every aarch64,
/// and x86_64 built with `+fma`), as MLAS's `MlasMultiplyAddFloat32x4` is. Without one,
/// `f32::mul_add` is a libm `fmaf` call per element that stops the loop vectorising, so it
/// is a plain multiply then add there (x86 bits then differ from aarch64's in the last place).
#[inline(always)]
pub(crate) fn fmadd(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(any(target_arch = "aarch64", target_feature = "fma"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(any(target_arch = "aarch64", target_feature = "fma")))]
    {
        a * b + c
    }
}

const ERF_SPLIT_BOUNDARY: f32 = 0.921875;
const ERF_SMALL_P: [f32; 6] = [
    -5.99104969e-4,
    4.99339588e-3,
    -2.67667342e-2,
    1.12818025e-1,
    -3.76124859e-1,
    1.28379151e-1,
];
const ERF_UPPER_ABS_RANGE: f32 = 3.925;
const ERF_BIG_P: [f32; 7] = [
    1.72948930e-5,
    -3.83208680e-4,
    3.88393435e-3,
    -2.42545605e-2,
    1.06777847e-1,
    6.34846687e-1,
    1.28717512e-1,
];
const ERF_EXP_LOWER_RANGE: f32 = -88.3762626647949;
const ERF_EXP_LOG2_RECIPROCAL: f32 = 1.44269504088896341;
const ERF_EXP_LOG2_HI: f32 = -6.93145752e-1;
const ERF_EXP_LOG2_LO: f32 = -1.42860677e-6;
const ERF_EXP_P: [f32; 7] = [
    1.38319808e-3,
    8.37550033e-3,
    4.16689515e-2,
    1.66664466e-1,
    4.99999851e-1,
    1.0,
    1.0,
];
const ERF_EXP_C: f32 = 1.25829120e7;

/// `erf_f32` for `|value| <= 0.921875`: the odd polynomial alone.
#[inline(always)]
fn erf_small(value: f32) -> f32 {
    let square = value * value;
    let mut small = ERF_SMALL_P[0];
    for &p in &ERF_SMALL_P[1..] {
        small = small * square + p;
    }
    small * value + value
}

/// `erf_f32` over a slice in place: four values at a time on NEON (at the `neon` ISA level and
/// above), then eight at a time portably. A group with no value past the split skips the large
/// half, which costs three times the small one. Every value is `erf_f32`'s, bit for bit.
pub fn erf_in_place(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    let x = if crate::isa::caps().neon {
        // SAFETY: the CPU has NEON (`caps`).
        let done = unsafe { neon::erf_in_place(x) };
        &mut x[done..]
    } else {
        x
    };
    for group in x.chunks_mut(8) {
        if group.iter().all(|v| v.abs() <= ERF_SPLIT_BOUNDARY) {
            group.iter_mut().for_each(|v| *v = erf_small(*v));
        } else {
            group.iter_mut().for_each(|v| *v = erf_f32(*v));
        }
    }
}

/// Erf over a slice in place, as ORT 1.32's `MlasErfKernel` vector body computes each value
/// (`erf.cpp`): fused multiply-adds throughout, both halves on every lane (the other half's
/// input masked to zero) and the sign put back last. On aarch64 every value is ORT's, bit for
/// bit, at every ISA level. A value's bits never depend on its place in the slice: the last
/// one to three values take the vector body too. MLAS's scalar tail is not ported; on aarch64
/// ORT's tail gives the vector body's bits, checked against ORT's own outputs for 6,084 slices
/// of length 4k + 1..3 (the oracle's tail runs). Where the target has no fused multiply-add,
/// `fmadd`'s fallback applies (within an ulp or so of ORT).
pub fn erf_fused_in_place(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    if crate::isa::caps().neon {
        // SAFETY: the CPU has NEON (`caps`).
        unsafe { neon::erf_fused_in_place(x) };
        return;
    }
    x.iter_mut().for_each(|v| *v = erf_fused_lane(*v));
}

const SIGN: u32 = 0x8000_0000;

/// One lane of `MlasErfKernel`'s vector body: `neon::erf_fused`'s operations in its order.
#[inline(always)]
fn erf_fused_lane(value: f32) -> f32 {
    let sign = value.to_bits() & SIGN;
    let abs = at_most(f32::from_bits(value.to_bits() & !SIGN), ERF_UPPER_ABS_RANGE);
    let square = abs * abs;
    let mut small = ERF_SMALL_P[0];
    for &p in &ERF_SMALL_P[1..] {
        small = fmadd(small, square, p);
    }
    let small = fmadd(small, abs, abs);
    let large = abs > ERF_SPLIT_BOUNDARY;
    let small = if large { 0 } else { small.to_bits() };
    let a = if large { abs } else { 0.0 };

    let mut big = ERF_BIG_P[0];
    for &p in &ERF_BIG_P[1..] {
        big = fmadd(big, a, p);
    }
    let big = at_least(-fmadd(big, a, a), ERF_EXP_LOWER_RANGE);
    let r = fmadd(ERF_EXP_LOG2_RECIPROCAL, big, ERF_EXP_C) - ERF_EXP_C;
    let fx = fmadd(r, ERF_EXP_LOG2_HI, big);
    let fx = fmadd(r, ERF_EXP_LOG2_LO, fx);
    let mut y = ERF_EXP_P[0];
    for &p in &ERF_EXP_P[1..] {
        y = fmadd(y, fx, p);
    }
    let pow2 = f32::from_bits(((r as i32).wrapping_add(127) as u32) << 23);
    let y = 1.0 - y * pow2;
    f32::from_bits(small | y.to_bits() | sign)
}

/// `MlasErfKernel`'s scalar loop (`erf.cpp`, `MlasErfConstants`): each multiply and add
/// rounded on its own, as turbonnx's Erf has always computed it. Branch-free (both halves,
/// then a select); `erf_in_place`'s NEON body does the same operations lane by lane.
///
/// MLAS's vector body (fused multiply-adds, `erf_fused_in_place`) is what ORT 1.32 runs on
/// arm64, but on an Erf a dynamic quantize reads it moved stt_int8 below its argmax bar (0.987
/// against ORT unfused's 1.000: DynamicQuantizeLinear turns the last-bit changes into flipped
/// levels), so those Erf nodes keep this arithmetic.
#[inline(always)]
pub fn erf_f32(value: f32) -> f32 {
    let abs = value.abs();
    let small = erf_small(value);

    // 1 - exp(-r) for the large half: the reduction, the exp polynomial, then 2^r.
    let a = ERF_UPPER_ABS_RANGE.min(abs);
    let mut big = ERF_BIG_P[0];
    for &p in &ERF_BIG_P[1..] {
        big = big * a + p;
    }
    let big = (-(big * a + a)).max(ERF_EXP_LOWER_RANGE);
    let r = ERF_EXP_LOG2_RECIPROCAL * big + ERF_EXP_C;
    let r = r - ERF_EXP_C;
    let fx = r * ERF_EXP_LOG2_HI + big;
    let fx = r * ERF_EXP_LOG2_LO + fx;
    let mut y = ERF_EXP_P[0];
    for &p in &ERF_EXP_P[1..] {
        y = y * fx + p;
    }
    // `ldexpf(y, r)`: r is a whole number in [-128, 0], and in [-28, 0] for the lanes kept
    // (|x| <= 3.925), where 2^r is a normal float built from its exponent bits.
    let pow2 = f32::from_bits(((r as i32).wrapping_add(127) as u32) << 23);
    let big = 1.0 - y * pow2;
    let big = if value <= -0.0 { -big } else { big };

    if abs > ERF_SPLIT_BOUNDARY { big } else { small }
}

/// `MlasLogisticKernel`'s vector body (`logistic.cpp`).
#[inline(always)]
pub fn sigmoid_f32(value: f32) -> f32 {
    const ALPHA: [f32; 5] = [
        4.37031012579801e-11,
        1.15627324459942e-07,
        6.08574864600143e-05,
        8.51377133304701e-03,
        2.48287947061529e-01,
    ];
    const BETA: [f32; 6] = [
        6.10247389755681e-13,
        5.76102136993427e-09,
        6.29106785017040e-06,
        1.70198817374094e-03,
        1.16817656904453e-01,
        9.93151921023180e-01,
    ];
    let v = at_most(at_least(value, -18.0), 18.0);
    let sq = v * v;
    let mut p = fmadd(sq, ALPHA[0], ALPHA[1]);
    for &a in &ALPHA[2..] {
        p = fmadd(p, sq, a);
    }
    let p = p * v;
    let mut q = fmadd(sq, BETA[0], BETA[1]);
    for &b in &BETA[2..] {
        q = fmadd(q, sq, b);
    }
    at_most(at_least(p / q + 0.5, 0.0), 1.0)
}

/// `MlasTanhKernel`'s vector body (`tanh.cpp`).
#[inline(always)]
pub fn tanh_f32(value: f32) -> f32 {
    const ALPHA: [f32; 7] = [
        -2.76076847742355e-16,
        2.00018790482477e-13,
        -8.60467152213735e-11,
        5.12229709037114e-08,
        1.48572235717979e-05,
        6.37261928875436e-04,
        4.89352455891786e-03,
    ];
    const BETA: [f32; 4] = [
        1.19825839466702e-06,
        1.18534705686654e-04,
        2.26843463243900e-03,
        4.89352518554385e-03,
    ];
    let v = at_most(at_least(value, -9.0), 9.0);
    let sq = v * v;
    let mut p = fmadd(sq, ALPHA[0], ALPHA[1]);
    for &a in &ALPHA[2..] {
        p = fmadd(p, sq, a);
    }
    let p = p * v;
    let mut q = fmadd(sq, BETA[0], BETA[1]);
    for &b in &BETA[2..] {
        q = fmadd(q, sq, b);
    }
    p / q
}

// `MlasExpConstants` (compute.cpp). The polynomial's hex literals, as bits.
const EXP_LOWER_RANGE: f32 = -103.9720840454;
const EXP_UPPER_RANGE: f32 = 88.7762626647950;
const EXP_ROUNDING_BIAS: f32 = 12582912.0;
const EXP_LOG2_RECIPROCAL: f32 = 1.44269504088896341;
const EXP_LOG2_HIGH: f32 = -6.93145752e-1;
const EXP_LOG2_LOW: f32 = -1.42860677e-6;
const EXP_POLY: [f32; 5] = [
    f32::from_bits(0x3ab4_a000), // 0x1.694000p-10
    f32::from_bits(0x3c09_2f6e), // 0x1.125edcp-7
    f32::from_bits(0x3d2a_adad), // 0x1.555b5ap-5
    f32::from_bits(0x3e2a_aa28), // 0x1.555450p-3
    f32::from_bits(0x3eff_fffb), // 0x1.fffff6p-2
];
const EXP_POLY_56: f32 = 1.0;
const EXP_MINIMUM_EXPONENT: i32 = 0xC100_0000_u32 as i32;
const EXP_MAXIMUM_EXPONENT: i32 = 0x3F80_0000;

/// `MlasComputeExpVector` (`compute.cpp`): exp over [-103.97, 88.78], with 2^m rebuilt from
/// two factors so the subnormal results stay.
#[inline(always)]
pub fn exp_f32(value: f32) -> f32 {
    let v = at_most(at_least(value, EXP_LOWER_RANGE), EXP_UPPER_RANGE);
    let biased = fmadd(v, EXP_LOG2_RECIPROCAL, EXP_ROUNDING_BIAS);
    let m = biased - EXP_ROUNDING_BIAS;
    let v = fmadd(m, EXP_LOG2_HIGH, v);
    let v = fmadd(m, EXP_LOG2_LOW, v);

    let overflow = (biased.to_bits() as i32).wrapping_shl(23);
    let normal = overflow.clamp(EXP_MINIMUM_EXPONENT, EXP_MAXIMUM_EXPONENT);
    let overflow = overflow
        .wrapping_sub(normal)
        .wrapping_add(EXP_MAXIMUM_EXPONENT);
    let normal = normal.wrapping_add(EXP_MAXIMUM_EXPONENT);

    let mut p = EXP_POLY[0];
    for &c in &EXP_POLY[1..] {
        p = fmadd(p, v, c);
    }
    let p = fmadd(p, v, EXP_POLY_56);
    let overflow = f32::from_bits(overflow as u32);
    let v = v * overflow;
    let p = fmadd(p, v, overflow);
    p * f32::from_bits(normal as u32)
}

/// `erf_f32` on four lanes: the same operations in the same order, each rounded on its own
/// (`vmulq` then `vaddq`, never a fused multiply-add), Rust's NaN-ignoring `min`/`max` as
/// `vminnmq`/`vmaxnmq`, and `as i32` as `vcvtq_s32_f32` (both saturate, NaN to 0). And
/// `MlasErfKernel`'s vector body (`erf_fused`).
#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use super::*;

    /// `erf_f32` over the whole four-value groups of `x`, in place; returns how many values
    /// it did.
    #[target_feature(enable = "neon")]
    pub(super) fn erf_in_place(x: &mut [f32]) -> usize {
        let (body, _) = x.as_chunks_mut::<4>();
        let split = vdupq_n_f32(ERF_SPLIT_BOUNDARY);
        for c in body.iter_mut() {
            // SAFETY: `c` is four f32s.
            let v = unsafe { vld1q_f32(c.as_ptr()) };
            let abs = vabsq_f32(v);
            let small = small(v);
            // A NaN maximum takes the large half too, and the select still keeps the small.
            let out = if vmaxvq_f32(abs) <= ERF_SPLIT_BOUNDARY {
                small
            } else {
                vbslq_f32(vcgtq_f32(abs, split), big(v, abs), small)
            };
            // SAFETY: as the load.
            unsafe { vst1q_f32(c.as_mut_ptr(), out) };
        }
        body.len() * 4
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn small(v: float32x4_t) -> float32x4_t {
        let square = vmulq_f32(v, v);
        let mut s = vdupq_n_f32(ERF_SMALL_P[0]);
        for &p in &ERF_SMALL_P[1..] {
            s = vaddq_f32(vmulq_f32(s, square), vdupq_n_f32(p));
        }
        vaddq_f32(vmulq_f32(s, v), v)
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn big(v: float32x4_t, abs: float32x4_t) -> float32x4_t {
        let a = vminnmq_f32(vdupq_n_f32(ERF_UPPER_ABS_RANGE), abs);
        let mut b = vdupq_n_f32(ERF_BIG_P[0]);
        for &p in &ERF_BIG_P[1..] {
            b = vaddq_f32(vmulq_f32(b, a), vdupq_n_f32(p));
        }
        let b = vnegq_f32(vaddq_f32(vmulq_f32(b, a), a));
        let b = vmaxnmq_f32(b, vdupq_n_f32(ERF_EXP_LOWER_RANGE));
        let c = vdupq_n_f32(ERF_EXP_C);
        let r = vaddq_f32(vmulq_f32(vdupq_n_f32(ERF_EXP_LOG2_RECIPROCAL), b), c);
        let r = vsubq_f32(r, c);
        let fx = vaddq_f32(vmulq_f32(r, vdupq_n_f32(ERF_EXP_LOG2_HI)), b);
        let fx = vaddq_f32(vmulq_f32(r, vdupq_n_f32(ERF_EXP_LOG2_LO)), fx);
        let mut y = vdupq_n_f32(ERF_EXP_P[0]);
        for &p in &ERF_EXP_P[1..] {
            y = vaddq_f32(vmulq_f32(y, fx), vdupq_n_f32(p));
        }
        let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(
            vcvtq_s32_f32(r),
            vdupq_n_s32(127),
        )));
        let b = vsubq_f32(vdupq_n_f32(1.0), vmulq_f32(y, pow2));
        vbslq_f32(vcleq_f32(v, vdupq_n_f32(-0.0)), vnegq_f32(b), b)
    }

    /// `erf_fused` over `x` in place: each whole four-value group, then the last one to three
    /// values padded into one group, so every value takes the same operations.
    #[target_feature(enable = "neon")]
    pub(super) fn erf_fused_in_place(x: &mut [f32]) {
        let (body, tail) = x.as_chunks_mut::<4>();
        for c in body.iter_mut() {
            // SAFETY: `c` is four f32s.
            unsafe { vst1q_f32(c.as_mut_ptr(), erf_fused(vld1q_f32(c.as_ptr()))) };
        }
        if !tail.is_empty() {
            let mut buf = [0.0f32; 4];
            buf[..tail.len()].copy_from_slice(tail);
            // SAFETY: `buf` is four f32s.
            unsafe { vst1q_f32(buf.as_mut_ptr(), erf_fused(vld1q_f32(buf.as_ptr()))) };
            let n = tail.len();
            tail.copy_from_slice(&buf[..n]);
        }
    }

    /// `MlasErfKernel`'s vector body (`erf.cpp`), lane for lane: `MlasMultiplyAddFloat32x4` is
    /// `vfmaq_f32`, `MlasMinimumFloat32x4`/`MlasMaximumFloat32x4` are `vminq_f32`/`vmaxq_f32`,
    /// `MlasPowerOf2Float32x4` is `(vcvtq_s32_f32(r) + 127) << 23`, and the masks are bitwise.
    #[inline]
    #[target_feature(enable = "neon")]
    fn erf_fused(v: float32x4_t) -> float32x4_t {
        let fma = |acc: float32x4_t, a: float32x4_t, c: f32| vfmaq_f32(vdupq_n_f32(c), acc, a);
        let bits = vreinterpretq_u32_f32(v);
        let sign_bit = vdupq_n_u32(SIGN);
        let sign = vandq_u32(bits, sign_bit);
        let abs = vreinterpretq_f32_u32(vbicq_u32(bits, sign_bit));
        let abs = vminq_f32(vdupq_n_f32(ERF_UPPER_ABS_RANGE), abs);
        let square = vmulq_f32(abs, abs);

        let mut small = vdupq_n_f32(ERF_SMALL_P[0]);
        for &p in &ERF_SMALL_P[1..] {
            small = fma(small, square, p);
        }
        let small = vfmaq_f32(abs, small, abs);
        let large = vcgtq_f32(abs, vdupq_n_f32(ERF_SPLIT_BOUNDARY));
        if vmaxvq_u32(large) == 0 {
            // No lane takes the large half: there `a` is +0, so `1 - y * pow2` is +0 on every
            // lane and the OR below leaves `small | sign`, the same bits without the work.
            return vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(small), sign));
        }
        let small = vbicq_u32(vreinterpretq_u32_f32(small), large);
        let a = vreinterpretq_f32_u32(vandq_u32(large, vreinterpretq_u32_f32(abs)));

        let mut big = vdupq_n_f32(ERF_BIG_P[0]);
        for &p in &ERF_BIG_P[1..] {
            big = fma(big, a, p);
        }
        let big = vfmaq_f32(a, big, a);
        let big = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(big), sign_bit));
        let big = vmaxq_f32(vdupq_n_f32(ERF_EXP_LOWER_RANGE), big);
        let c = vdupq_n_f32(ERF_EXP_C);
        let r = vfmaq_f32(c, vdupq_n_f32(ERF_EXP_LOG2_RECIPROCAL), big);
        let r = vsubq_f32(r, c);
        let fx = vfmaq_f32(big, r, vdupq_n_f32(ERF_EXP_LOG2_HI));
        let fx = vfmaq_f32(fx, r, vdupq_n_f32(ERF_EXP_LOG2_LO));
        let mut y = vdupq_n_f32(ERF_EXP_P[0]);
        for &p in &ERF_EXP_P[1..] {
            y = fma(y, fx, p);
        }
        let pow2 = vreinterpretq_f32_s32(vshlq_n_s32::<23>(vaddq_s32(
            vcvtq_s32_f32(r),
            vdupq_n_s32(127),
        )));
        let y = vsubq_f32(vdupq_n_f32(1.0), vmulq_f32(y, pow2));
        let y = vorrq_u32(vorrq_u32(small, vreinterpretq_u32_f32(y)), sign);
        vreinterpretq_f32_u32(y)
    }
}
