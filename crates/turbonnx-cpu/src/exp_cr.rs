//! turbonnx's own correctly rounded f32 exp (not ported): `exp_cr_f32(x)` is the f32 nearest
//! `e^x` for every f32 `x`, on every host, so a kernel that uses it has the same bits everywhere
//! (the platform `expf` is not correctly rounded, and differs between libms).
//!
//! In f64, after clamping `x` to [−112, 89]: `k = round(x · 64 / ln 2)` (adding 1.5 · 2⁵², which
//! leaves `k` in the low bits); `r = x − k · ln 2 / 64` (|r| ≤ ln 2 / 128), with `ln 2 / 64` in a
//! high and a low part; `t = 2^(j / 64)` (`j = k mod 64`) from a 64-entry table; `q ≈ e^r − 1` by a
//! degree-5 polynomial (Taylor's, economised once by Chebyshev: |error| < 2.3e-18 on the
//! interval); `t + t · q`; `2^(k div 64)` by an exponent add; then one rounding to f32.
//!
//! Two bodies, with different roundings inside:
//! - **NEON** (two f64 lanes, `exp_cr_in_place` on aarch64): fused multiply-adds throughout (every
//!   aarch64 has them): `k` by one FMA with the 1.5 · 2⁵², `r` by two, the polynomial and
//!   `t + t · q` by FMAs.
//! - **Scalar** (`exp_cr_f32`, and `exp_cr_in_place` below NEON): no fused operation at all, so an
//!   x86_64 build without FMA runs it at full speed. `k` from a rounded product plus the 1.5 · 2⁵²;
//!   a Cody-Waite split whose high part has 39 bits, so `k · CW_HI` and `x − k · CW_HI` are exact;
//!   plain multiplies and adds elsewhere. Rust never contracts `a * b + c`, so these are the
//!   same IEEE operations on every host.
//!
//! The f64 value is within about 2⁻⁵² (relative) of `e^x` in either body, which alone would not
//! decide the f32 rounding of an `e^x` lying that close to an f32 midpoint. Correct rounding
//! therefore rests on the exhaustive check in `tests/exp_cr.rs`: every input in [−112, 0] and
//! (0, 89] (the whole clamp range; from −104 down the result is +0, from 88.73 up +inf) gives the
//! correctly rounded f32 through both bodies with exactly these operations, so any change to them
//! must pass that check again. A correctly rounded result is unique, so the two bodies agree bit
//! for bit.

/// `64 / ln 2`.
const INV_L: f64 = f64::from_bits(0x4057_1547_652b_82fe);
/// 1.5 · 2⁵²: `x · 64 / ln 2 + SHIFT` rounds to an integer `k` held in the low bits.
const SHIFT: f64 = 6_755_399_441_055_744.0;
/// `ln 2 / 64`, rounded, and what that leaves: the NEON body's split, each step one fused
/// multiply-add.
#[cfg(target_arch = "aarch64")]
const L_HI: f64 = f64::from_bits(0x3f86_2e42_fefa_39ef);
#[cfg(target_arch = "aarch64")]
const L_LO: f64 = f64::from_bits(0x3c1a_bc9e_3b39_803f);
/// `ln 2 / 64` to 39 bits, and what that leaves: the scalar body's Cody-Waite split. `k · CW_HI`
/// is exact for |k| < 2¹⁴ (the clamp keeps |k| ≤ 10342), and `x − k · CW_HI` is then exact too.
const CW_HI: f64 = f64::from_bits(0x3f86_2e42_fefa_4000);
const CW_LO: f64 = f64::from_bits(0xbce8_432a_1b0e_2634);
/// `e^r − 1 ≈ r + C2 r² + C3 r³ + C4 r⁴ + C5 r⁵` on |r| ≤ ln 2 / 128.
const C2: f64 = f64::from_bits(0x3fdf_ffff_ffff_d0ba);
const C3: f64 = f64::from_bits(0x3fc5_5555_5555_5555);
const C4: f64 = f64::from_bits(0x3fa5_5557_621d_bbb3);
const C5: f64 = f64::from_bits(0x3f81_1111_1111_1111);
/// Outside [LOW, HIGH] the result is +0 or +inf either way; the clamp keeps `k` in range.
const LOW: f32 = -112.0;
const HIGH: f32 = 89.0;

/// `2^(j / 64)` for j in 0..64, each the f64 nearest it.
static TABLE: [f64; 64] = [
    f64::from_bits(0x3ff0_0000_0000_0000),
    f64::from_bits(0x3ff0_2c9a_3e77_8061),
    f64::from_bits(0x3ff0_59b0_d315_8574),
    f64::from_bits(0x3ff0_8745_1875_9bc8),
    f64::from_bits(0x3ff0_b558_6cf9_890f),
    f64::from_bits(0x3ff0_e3ec_32d3_d1a2),
    f64::from_bits(0x3ff1_1301_d012_5b51),
    f64::from_bits(0x3ff1_429a_aea9_2de0),
    f64::from_bits(0x3ff1_72b8_3c7d_517b),
    f64::from_bits(0x3ff1_a35b_eb6f_cb75),
    f64::from_bits(0x3ff1_d487_3168_b9aa),
    f64::from_bits(0x3ff2_063b_8862_8cd6),
    f64::from_bits(0x3ff2_387a_6e75_6238),
    f64::from_bits(0x3ff2_6b45_65e2_7cdd),
    f64::from_bits(0x3ff2_9e9d_f51f_dee1),
    f64::from_bits(0x3ff2_d285_a6e4_030b),
    f64::from_bits(0x3ff3_06fe_0a31_b715),
    f64::from_bits(0x3ff3_3c08_b264_16ff),
    f64::from_bits(0x3ff3_71a7_373a_a9cb),
    f64::from_bits(0x3ff3_a7db_34e5_9ff7),
    f64::from_bits(0x3ff3_dea6_4c12_3422),
    f64::from_bits(0x3ff4_160a_21f7_2e2a),
    f64::from_bits(0x3ff4_4e08_6061_892d),
    f64::from_bits(0x3ff4_86a2_b5c1_3cd0),
    f64::from_bits(0x3ff4_bfda_d536_2a27),
    f64::from_bits(0x3ff4_f9b2_769d_2ca7),
    f64::from_bits(0x3ff5_342b_569d_4f82),
    f64::from_bits(0x3ff5_6f47_36b5_27da),
    f64::from_bits(0x3ff5_ab07_dd48_5429),
    f64::from_bits(0x3ff5_e76f_15ad_2148),
    f64::from_bits(0x3ff6_247e_b03a_5585),
    f64::from_bits(0x3ff6_6238_8255_2225),
    f64::from_bits(0x3ff6_a09e_667f_3bcd),
    f64::from_bits(0x3ff6_dfb2_3c65_1a2f),
    f64::from_bits(0x3ff7_1f75_e8ec_5f74),
    f64::from_bits(0x3ff7_5feb_5642_67c9),
    f64::from_bits(0x3ff7_a114_73eb_0187),
    f64::from_bits(0x3ff7_e2f3_36cf_4e62),
    f64::from_bits(0x3ff8_2589_994c_ce13),
    f64::from_bits(0x3ff8_68d9_9b44_92ed),
    f64::from_bits(0x3ff8_ace5_422a_a0db),
    f64::from_bits(0x3ff8_f1ae_9915_7736),
    f64::from_bits(0x3ff9_3737_b0cd_c5e5),
    f64::from_bits(0x3ff9_7d82_9fde_4e50),
    f64::from_bits(0x3ff9_c491_82a3_f090),
    f64::from_bits(0x3ffa_0c66_7b5d_e565),
    f64::from_bits(0x3ffa_5503_b23e_255d),
    f64::from_bits(0x3ffa_9e6b_5579_fdbf),
    f64::from_bits(0x3ffa_e89f_995a_d3ad),
    f64::from_bits(0x3ffb_33a2_b84f_15fb),
    f64::from_bits(0x3ffb_7f76_f2fb_5e47),
    f64::from_bits(0x3ffb_cc1e_904b_c1d2),
    f64::from_bits(0x3ffc_199b_dd85_529c),
    f64::from_bits(0x3ffc_67f1_2e57_d14b),
    f64::from_bits(0x3ffc_b720_dcef_9069),
    f64::from_bits(0x3ffd_072d_4a07_897c),
    f64::from_bits(0x3ffd_5818_dcfb_a487),
    f64::from_bits(0x3ffd_a9e6_03db_3285),
    f64::from_bits(0x3ffd_fc97_337b_9b5f),
    f64::from_bits(0x3ffe_502e_e78b_3ff6),
    f64::from_bits(0x3ffe_a4af_a2a4_90da),
    f64::from_bits(0x3ffe_fa1b_ee61_5a27),
    f64::from_bits(0x3fff_5076_5b6e_4540),
    f64::from_bits(0x3fff_a7c1_819e_90d8),
];

/// The f32 nearest `e^x` (a NaN gives a NaN, −inf +0, +inf +inf).
#[inline]
pub fn exp_cr_f32(x: f32) -> f32 {
    let x = x.clamp(LOW, HIGH) as f64;
    let kt = x * INV_L + SHIFT;
    let kf = kt - SHIFT;
    let r = (x - kf * CW_HI) - kf * CW_LO;
    let kb = kt.to_bits();
    let t = TABLE[(kb & 63) as usize];
    let r2 = r * r;
    let p = (C4 + r * C5) * r2 + (C2 + r * C3);
    let q = p * r2 + r;
    let y = t * q + t;
    // `kb`'s low 18 bits are `k` (|k| < 2^17): `(k div 64) << 52` is `(kb & !63) << 46`.
    f64::from_bits(y.to_bits().wrapping_add((kb & !63) << 46)) as f32
}

/// `exp_cr_f32` on each value of `x`, in place, two f64 lanes at a time on NEON.
pub fn exp_cr_in_place(x: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    if crate::isa::caps().neon {
        // SAFETY: the CPU has NEON (`caps`).
        unsafe { neon::exp_in_place(x) };
        return;
    }
    x.iter_mut().for_each(|v| *v = exp_cr_f32(*v));
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use core::arch::aarch64::*;

    use super::*;

    /// `exp_cr_f32` on two lanes, before the rounding to f32.
    #[inline]
    #[target_feature(enable = "neon")]
    fn exp_lanes(x: float64x2_t) -> float64x2_t {
        let kt = vfmaq_f64(vdupq_n_f64(SHIFT), x, vdupq_n_f64(INV_L));
        let kf = vsubq_f64(kt, vdupq_n_f64(SHIFT));
        let r = vfmsq_f64(x, kf, vdupq_n_f64(L_HI));
        let r = vfmsq_f64(r, kf, vdupq_n_f64(L_LO));
        let kb = vreinterpretq_u64_f64(kt);
        let t = vsetq_lane_f64::<1>(
            TABLE[(vgetq_lane_u64::<1>(kb) & 63) as usize],
            vdupq_n_f64(TABLE[(vgetq_lane_u64::<0>(kb) & 63) as usize]),
        );
        let r2 = vmulq_f64(r, r);
        let a = vfmaq_f64(vdupq_n_f64(C2), r, vdupq_n_f64(C3));
        let b = vfmaq_f64(vdupq_n_f64(C4), r, vdupq_n_f64(C5));
        let p = vfmaq_f64(a, r2, b);
        let q = vfmaq_f64(r, r2, p);
        let y = vreinterpretq_u64_f64(vfmaq_f64(t, t, q));
        let e = vshlq_n_u64::<46>(vbicq_u64(kb, vdupq_n_u64(63)));
        vreinterpretq_f64_u64(vaddq_u64(y, e))
    }

    /// `exp_cr_f32` on each lane.
    #[inline]
    #[target_feature(enable = "neon")]
    pub(crate) fn exp4(v: float32x4_t) -> float32x4_t {
        let v = vminq_f32(vmaxq_f32(v, vdupq_n_f32(LOW)), vdupq_n_f32(HIGH));
        let lo = exp_lanes(vcvt_f64_f32(vget_low_f32(v)));
        let hi = exp_lanes(vcvt_high_f64_f32(v));
        vcvt_high_f32_f64(vcvt_f32_f64(lo), hi)
    }

    #[target_feature(enable = "neon")]
    pub(super) fn exp_in_place(x: &mut [f32]) {
        let (body, tail) = x.as_chunks_mut::<4>();
        for c in body {
            // SAFETY: `c` is four f32s.
            unsafe { vst1q_f32(c.as_mut_ptr(), exp4(vld1q_f32(c.as_ptr()))) };
        }
        if !tail.is_empty() {
            let mut c = [0.0f32; 4];
            c[..tail.len()].copy_from_slice(tail);
            // SAFETY: `c` is four f32s.
            unsafe { vst1q_f32(c.as_mut_ptr(), exp4(vld1q_f32(c.as_ptr()))) };
            tail.copy_from_slice(&c[..tail.len()]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 64 constants are `(j / 64).exp2()` to the last bit.
    #[test]
    fn table_is_two_to_the_j_over_64() {
        for (j, &t) in TABLE.iter().enumerate() {
            assert_eq!(t.to_bits(), (j as f64 / 64.0).exp2().to_bits(), "j {j}");
        }
    }
}
