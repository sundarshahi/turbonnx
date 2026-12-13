//! `exp_cr_f32` and `exp_cr_in_place` are correctly rounded: every f32 `x` in [−112, 0] and in
//! (0, 89], the whole range inside the kernels' clamp (below −112 and above 89 the clamp gives the
//! same +0 and +inf), gives the f32 nearest `e^x`. That covers a Softmax's `x − max`, the underflow
//! to +0 (from −104 down, which the test asserts) and the overflow edge (+inf from 88.73 up, also
//! asserted).
//!
//! The reference is `(x as f64).exp() as f32`, which is the nearest f32 unless the f64 value lies
//! so close to an f32 rounding midpoint that the f64's own error, or its second rounding, could put
//! it on the wrong side. Every input whose f64 value lies within 2⁻⁴⁸ (relative) of a midpoint is
//! re-checked against the test's own double-double `e^x` (about 2⁻¹⁰⁰ relative), which must be
//! decisive. The test prints how many inputs took that re-check, how many of them the f64 reference
//! alone had rounded the wrong way, and how many inputs the platform `expf` rounds differently from
//! the correctly rounded value.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use rayon::prelude::*;
use turbonnx_cpu::{exp_cr_f32, exp_cr_in_place};

/// `(s, e)` with `s + e == a + b` exactly.
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    (s, (a - (s - bb)) + (b - bb))
}

/// `(p, e)` with `p + e == a · b` exactly.
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    (p, a.mul_add(b, -p))
}

type Dd = (f64, f64);

fn dd_add(a: Dd, b: Dd) -> Dd {
    let (s, e) = two_sum(a.0, b.0);
    let (t, f) = two_sum(a.1, b.1);
    let (s, e) = two_sum(s, e + t);
    two_sum(s, e + f)
}

fn dd_mul(a: Dd, b: Dd) -> Dd {
    let (p, e) = two_prod(a.0, b.0);
    two_sum(p, e + (a.0 * b.1 + a.1 * b.0))
}

/// `a / n` for a small integer `n`.
fn dd_div(a: Dd, n: f64) -> Dd {
    let q = a.0 / n;
    let (p, e) = two_prod(q, n);
    let r = ((a.0 - p) - e + a.1) / n;
    two_sum(q, r)
}

/// ln 2 as three f64s (each the rounding of what the ones before leave).
const LN2: [f64; 3] = [
    f64::from_bits(0x3fe6_2e42_fefa_39ef),
    f64::from_bits(0x3c7a_bc9e_3b39_803f),
    f64::from_bits(0x3907_b57a_079a_1934),
];

/// `e^x` as a double-double, about 2⁻¹⁰⁰ relative: `x = k ln2 + r` with |r| ≤ ln2 / 2 in
/// double-double, the Taylor series of `e^r` to well past 2⁻¹¹⁰, then `2^k`.
fn exp_dd(x: f64) -> Dd {
    let k = (x / LN2[0]).round_ties_even();
    let mut r = (x, 0.0);
    for c in LN2 {
        let (p, e) = two_prod(-k, c);
        r = dd_add(r, (p, e));
    }
    let (mut sum, mut term) = ((1.0, 0.0), (1.0, 0.0));
    for n in 1..40 {
        term = dd_div(dd_mul(term, r), n as f64);
        sum = dd_add(sum, term);
        if term.0.abs() < 1e-45 {
            break;
        }
    }
    let s = 2f64.powi(k as i32);
    (sum.0 * s, sum.1 * s)
}

/// The correctly rounded `e^x`, and whether it took the double-double re-check (and, if so,
/// whether `(x as f64).exp() as f32` alone was wrong).
fn reference(x: f32) -> (f32, bool, bool) {
    let y = (x as f64).exp();
    let f = y as f32;
    let fd = f as f64;
    if fd == y || y.is_nan() {
        return (f, false, false);
    }
    // The f32 next to `f` on `y`'s side, and the midpoint between them.
    let g = if fd < y { f.next_up() } else { f.next_down() };
    let m = if g.is_infinite() {
        fd + 2f64.powi(103) // f32::MAX plus half its ulp
    } else {
        (fd + g as f64) / 2.0
    };
    if (y - m).abs() > y * 2f64.powi(-48) {
        return (f, false, false);
    }
    let (h, l) = exp_dd(x as f64);
    let d = (h - m) + l;
    assert!(
        d.abs() > y * 2f64.powi(-90),
        "x {x:e} ({:#010x}): the double-double e^x is not decisive about the midpoint ({d:e})",
        x.to_bits()
    );
    let want = if (d > 0.0) == (g as f64 > fd) { g } else { f };
    (want, true, want.to_bits() != f.to_bits())
}

#[test]
#[ignore = "exhaustive over about 2.24e9 inputs: the gate's --ignored pass runs it"]
fn exp_cr_is_correctly_rounded_everywhere() {
    let ranges = [
        (0x8000_0000u32, (-112.0f32).to_bits()), // -0 down to -112, the clamp
        (1u32, 89.0f32.to_bits()),               // the least subnormal up to 89, the clamp
    ];
    let failures = std::sync::Mutex::new(Vec::new());
    for (lo, hi) in ranges {
        let (checked, near, ref_wrong, libm) = (
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
            AtomicU64::new(0),
        );
        const BLOCK: u32 = 1 << 16;
        let blocks = (hi - lo) / BLOCK + 1;
        (0..blocks).into_par_iter().for_each(|b| {
            let start = lo + b * BLOCK;
            let end = (start as u64 + BLOCK as u64).min(hi as u64 + 1) as u32;
            let xs: Vec<f32> = (start..end).map(f32::from_bits).collect();
            let mut lanes = xs.clone();
            exp_cr_in_place(&mut lanes);
            let (mut n, mut nn, mut rw, mut lm) = (0, 0, 0, 0);
            for (&x, &v) in xs.iter().zip(&lanes) {
                let s = exp_cr_f32(x);
                let (want, was_near, wrong) = reference(x);
                if x <= -104.0 {
                    assert_eq!(want.to_bits(), 0, "e^{x:e} is not +0");
                } else if x >= 88.73 {
                    assert_eq!(want, f32::INFINITY, "e^{x:e} is not +inf");
                }
                n += 1;
                nn += was_near as u64;
                rw += wrong as u64;
                lm += (x.exp().to_bits() != want.to_bits()) as u64;
                if s.to_bits() != want.to_bits() || v.to_bits() != want.to_bits() {
                    failures.lock().unwrap().push((x, s, v, want, was_near));
                }
            }
            checked.fetch_add(n, Relaxed);
            near.fetch_add(nn, Relaxed);
            ref_wrong.fetch_add(rw, Relaxed);
            libm.fetch_add(lm, Relaxed);
        });
        println!(
            "exp_cr on [{:e}, {:e}]: {} inputs checked; {} within 2^-48 of a midpoint \
             (double-double re-check), {} of them rounded the wrong way by the f64 reference \
             alone; platform expf differs from the correctly rounded value on {}",
            f32::from_bits(lo),
            f32::from_bits(hi),
            checked.load(Relaxed),
            near.load(Relaxed),
            ref_wrong.load(Relaxed),
            libm.load(Relaxed),
        );
    }
    let failures = failures.into_inner().unwrap();
    println!("exp_cr failures: {}", failures.len());
    for (x, s, v, want, was_near) in failures.iter().take(20) {
        println!(
            "  x {x:e} ({:#010x}): scalar {:#010x}, lanes {:#010x}, want {:#010x}, near {was_near}",
            x.to_bits(),
            s.to_bits(),
            v.to_bits(),
            want.to_bits()
        );
    }
    assert!(
        failures.is_empty(),
        "{} inputs not correctly rounded",
        failures.len()
    );
}

/// The double-double reference itself: `e^0 = 1`; `e^1`, `e^-100` and `e^-87.5` against their
/// values to 2⁻¹⁰⁶ (from mpmath at 300 bits); and `e^x · e^-x = 1` and `e^(x/2)² = e^x` to 2⁻¹⁰⁰.
#[test]
fn exp_dd_reference_is_sound() {
    assert_eq!(exp_dd(0.0), (1.0, 0.0));
    for (x, want) in [
        (1.0, (0x4005_bf0a_8b14_5769u64, 0x3ca4_d57e_e2b1_013au64)),
        (-100.0, (0x36ea_8c1f_14e2_af5d, 0xb384_3089_bb22_8e2c)),
        (-87.5, (0x380b_2cae_eaab_824a, 0xb440_fc7e_5a94_fa0c)),
    ] {
        let (h, l) = exp_dd(x);
        let (wh, wl) = (f64::from_bits(want.0), f64::from_bits(want.1));
        assert!(
            ((h - wh) + (l - wl)).abs() <= wh * 2f64.powi(-100),
            "e^{x}: {h:e} {l:e}"
        );
    }
    for x in [-103.97, -87.33, -20.5, -1.0e-3, 0.3, 7.25, 88.7] {
        let one = dd_mul(exp_dd(x), exp_dd(-x));
        assert!(
            ((one.0 - 1.0) + one.1).abs() <= 2f64.powi(-100),
            "e^{x} e^-{x}"
        );
        let (h, l) = exp_dd(x);
        let sq = dd_mul(exp_dd(x / 2.0), exp_dd(x / 2.0));
        assert!(
            ((sq.0 - h) + (sq.1 - l)).abs() <= h * 2f64.powi(-100),
            "e^{x}"
        );
    }
}
