//! 2-D MaxPool and AveragePool over NCHW f32: the rules of turbonnx-onnx's
//! general N-d pool, bit for bit, on four output columns per NEON vector.
//!
//! Each plane is copied into a padded plane first (as `conv2d`), filled with
//! a value its fold ignores exactly: `-inf` for max, `+0` for the sum (which
//! starts at `+0` and so is never `-0`), so a fold over any taps that
//! include a window's in-bounds ones gives that window's value: the kernels
//! skip the rows and columns of taps that are padding for every output of a
//! block. Max is IEEE 754-2019 `maximum`
//! seeded at `-inf`: NaN wins (as the canonical NaN), and `-0 < +0`; that
//! operation is commutative and associative, so a lane's fold gives the
//! scalar fold's bits. That also makes max separable: on NEON a kernel
//! with more taps than `kh + kw` takes each padded row's maxima over `kw`
//! columns, then those rows' maxima over `kh`, the same bits in `kh + kw`
//! steps instead of `kh * kw`. Average sums in window order, as the scalar
//! path does, then divides once. Work is split as `conv2d`'s.
//!
//! A max with no leading pad that does not take the separable way skips
//! the copy: the outputs whose windows lie inside the input read it in
//! place, the edge outputs fold their in-bounds taps one by one.

use turbonnx_core::Result;

#[cfg(target_arch = "aarch64")]
use crate::conv2d::grow;
use crate::conv2d::{Conv2dGeom, for_tiles, taps};

/// Max of each window's in-bounds values (`maximum`, seeded at `-inf`, NaN
/// propagating as `f32::NAN`, `-0 < +0`): the general MaxPool's
/// single-output rule. A window with no in-bounds value gives `f32::MIN`,
/// the general MaxPool's fill.
///
/// `Err` when a length does not match `g` (see `Conv2dGeom`).
pub fn max_pool2d_f32(x: &[f32], g: &Conv2dGeom, out: &mut [f32]) -> Result<()> {
    pool2d::<true>(x, g, false, out)
}

/// Average of each window: the in-bounds sum divided by the in-bounds count,
/// or by `kh * kw` with `count_include_pad` (the general AveragePool's
/// divisor whenever `ceil_mode` is off, no pad is negative and the last
/// window ends inside the padded input). A window with no in-bounds value
/// gives 0.
///
/// `Err` when a length does not match `g` (see `Conv2dGeom`).
pub fn avg_pool2d_f32(
    x: &[f32],
    g: &Conv2dGeom,
    count_include_pad: bool,
    out: &mut [f32],
) -> Result<()> {
    pool2d::<false>(x, g, count_include_pad, out)
}

/// `maximum(a, b)`, as the general MaxPool's `nan_propagating_max`.
#[inline(always)]
fn maximum(a: f32, b: f32) -> f32 {
    if a.is_nan() || b.is_nan() {
        f32::NAN
    } else if b > a || (b == a && a == 0.0 && a.is_sign_negative()) {
        b
    } else {
        a
    }
}

fn pool2d<const MAX: bool>(
    x: &[f32],
    g: &Conv2dGeom,
    include_pad: bool,
    out: &mut [f32],
) -> Result<()> {
    let (x_plane, _) = g.planes(x.len(), out.len())?;
    // The in-bounds taps `[lo, hi)` of each output row and column.
    let range = |o: usize, s: usize, d: usize, k: usize, len: usize, pad: isize| {
        taps((o * s) as isize - pad, d, k, len)
    };
    let ky: Vec<Taps> = (0..g.oh)
        .map(|o| range(o, g.sh, g.dh, g.kh, g.h, g.pad_top))
        .collect();
    let kx: Vec<Taps> = (0..g.ow)
        .map(|o| range(o, g.sw, g.dw, g.kw, g.w, g.pad_left))
        .collect();
    let empty = |t: &[Taps]| t.iter().any(|&(lo, hi)| lo == hi);
    let finish = !MAX || empty(&ky) || empty(&kx);
    let full = (g.kh * g.kw) as f32;
    let fill = if MAX { f32::NEG_INFINITY } else { 0.0 };
    let work = g.ow.saturating_mul(g.kh * g.kw);
    // With no leading pad every in-bounds tap is at its padded-plane
    // position in the input itself, so a max that does not take the
    // separable way reads the input in place: no padded copy.
    let in_place = MAX && g.pad_top == 0 && g.pad_left == 0 && !separable(g);
    if in_place {
        IN_PLACE.with(|n| n.set(n.get() + 1));
    }
    if MAX && window_kernel(g) {
        WINDOW.with(|n| n.set(n.get() + 1));
    }
    for_tiles(out, g, work, |buf, p, oy0, gb, o| {
        let plane = &x[p * x_plane..(p + 1) * x_plane];
        let ky = &ky[oy0..oy0 + gb.oh];
        if in_place {
            // The band's rows start at input row `oy0 * sh`.
            let start = (oy0 * g.sh).saturating_mul(g.w).min(plane.len());
            let gi = Conv2dGeom { pad_top: 0, ..*gb };
            max_in_place(&plane[start..], &gi, (ky, &kx), o);
        } else {
            let pw = gb.pad_plane(plane, fill, buf)?;
            if !(MAX && max_separable(buf, pw, gb, o)?) {
                pool_plane::<MAX>(buf, pw, gb, (ky, &kx), o);
            }
        }
        if !finish {
            return Ok(());
        }
        for (row, &(y0, y1)) in o.chunks_exact_mut(g.ow).zip(ky) {
            for (v, &(x0, x1)) in row.iter_mut().zip(&kx) {
                *v = match (MAX, (y1 - y0) * (x1 - x0)) {
                    (true, 0) => f32::MIN,
                    (true, _) => *v,
                    (false, 0) => 0.0,
                    (false, _) if include_pad => *v / full,
                    (false, n) => *v / n as f32,
                };
            }
        }
        Ok(())
    })
}

thread_local! {
    /// Max pools called on this thread that read their input in place.
    static IN_PLACE: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Max pools called on this thread so far that read their input in place
/// (no padded copy): the probe tests use to prove that path ran. Per
/// thread, so another test's pools running meanwhile never move it.
#[doc(hidden)]
pub fn in_place_max_pools() -> u64 {
    IN_PLACE.with(std::cell::Cell::get)
}

thread_local! {
    /// Max pools called on this thread that run the 2x2 or 3x3 stride-2 window kernels.
    static WINDOW: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Max pools called on this thread so far that run the NEON 2x2 or 3x3 stride-2 window
/// kernels: the probe tests use to prove those paths ran.
#[doc(hidden)]
pub fn max_pool_window_kernels() -> u64 {
    WINDOW.with(std::cell::Cell::get)
}

/// In-bounds taps `[lo, hi)` along one axis of one output row or column.
type Taps = (usize, usize);

/// One plane's max over the padded plane in `buf` (rows of `pw`) as row
/// maxima then column maxima, with the row maxima appended to `buf`; false,
/// having done nothing, where that is not the faster way.
#[cfg(target_arch = "aarch64")]
fn max_separable(buf: &mut Vec<f32>, pw: usize, g: &Conv2dGeom, out: &mut [f32]) -> Result<bool> {
    if !separable(g) {
        return Ok(false);
    }
    // At most the padded plane again (`sw <= 2`), which `planes` allows for.
    let n = buf.len();
    let len = n + n / pw * g.ow.next_multiple_of(4);
    grow(buf, len)?;
    buf.resize(len, 0.0);
    let (pad, rows) = buf.split_at_mut(n);
    // SAFETY: `pad` is `g`'s padded plane (rows of `pw`), `rows` holds one
    // row of maxima per padded row, `out` is one `oh * ow` plane and
    // `g.sw <= 2`.
    unsafe { neon::max_separable(pad, pw, g, rows, out) };
    Ok(true)
}

/// Off NEON the separable max is never the faster way.
#[cfg(not(target_arch = "aarch64"))]
fn max_separable(_: &mut [f32], _: usize, _: &Conv2dGeom, _: &mut [f32]) -> Result<bool> {
    Ok(false)
}

/// Whether the max takes the separable way (on NEON, at the `neon` ISA level
/// and above): more taps than `kh + kw`, at a stride NEON runs, and not a
/// window kernel's.
fn separable(g: &Conv2dGeom) -> bool {
    cfg!(target_arch = "aarch64")
        && crate::isa::caps().neon
        && g.sw <= 2
        && g.kh * g.kw > g.kh + g.kw
        && !window_kernel(g)
}

/// Whether the max takes a NEON window kernel (at the `neon` ISA level and
/// above): a 2x2 or 3x3 window at stride 2, undilated.
fn window_kernel(g: &Conv2dGeom) -> bool {
    cfg!(target_arch = "aarch64")
        && crate::isa::caps().neon
        && (g.sh, g.sw, g.dh, g.dw) == (2, 2, 1, 1)
        && matches!((g.kh, g.kw), (2, 2) | (3, 3))
}

/// One plane's max over the input plane `x` itself (rows of `w`, starting
/// at the band's first input row, no leading pad): on NEON the outputs
/// whose windows, and the vector loads that cover them, lie inside `x`,
/// then the rest one by one over their in-bounds taps. The same values as
/// over the padded plane, whose extra taps are `-inf`.
fn max_in_place(x: &[f32], g: &Conv2dGeom, (ky, kx): (&[Taps], &[Taps]), out: &mut [f32]) {
    let w = g.w;
    // Rows whose whole window lies inside `x`.
    let rows = x.len() / w.max(1);
    let reach_y = (g.kh - 1) * g.dh;
    let inner_rows = if rows > reach_y {
        g.oh.min((rows - 1 - reach_y) / g.sh + 1)
    } else {
        0
    };
    // Whole four-column vectors whose loads (8 values apart at stride 2)
    // stay inside each row.
    #[cfg(target_arch = "aarch64")]
    let cols = if g.sw <= 2 && inner_rows > 0 && crate::isa::caps().neon {
        let fit = w.saturating_sub((g.kw - 1) * g.dw) / g.sw;
        let cols = fit.min(g.ow) / 4 * 4;
        // SAFETY: rows `..inner_rows` and the vectors of columns `..cols`
        // read only inside `x` (rows of `w`), by the two bounds above; `ky`
        // and `kx` hold `oh` and `ow` ranges within the kernel.
        unsafe { neon::plane_part::<true>(x, w, g, (ky, kx), out, (inner_rows, cols)) };
        cols
    } else {
        0
    };
    #[cfg(not(target_arch = "aarch64"))]
    let cols = 0;
    scalar_rows::<true>(x, w, g, (ky, kx), out, (0..inner_rows, cols));
    scalar_rows::<true>(x, w, g, (ky, kx), out, (inner_rows..g.oh, 0));
}

/// One plane's max, or sum, over the padded plane `pad`; `ky` and `kx` are
/// the in-bounds taps of each output row and column.
fn pool_plane<const MAX: bool>(
    pad: &[f32],
    pw: usize,
    g: &Conv2dGeom,
    (ky, kx): (&[Taps], &[Taps]),
    out: &mut [f32],
) {
    // Columns `..done` of every row are done on NEON (at the `neon` ISA level and above).
    #[cfg(target_arch = "aarch64")]
    let done = if g.sw <= 2 && crate::isa::caps().neon {
        // SAFETY: as `conv2d::dw_plane`'s; `ky` and `kx` hold `oh` and `ow`
        // ranges within the kernel.
        unsafe { neon::plane_part::<MAX>(pad, pw, g, (ky, kx), out, (g.oh, g.ow)) }
    } else {
        0
    };
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    scalar_rows::<MAX>(pad, pw, g, (ky, kx), out, (0..g.oh, done));
}

/// Outputs of rows `rows`, from column `from` on, one by one over their
/// in-bounds taps of `pad` (rows of `pw`, output `(oy, ox)`'s first tap at
/// `oy * sh * pw + ox * sw`).
fn scalar_rows<const MAX: bool>(
    pad: &[f32],
    pw: usize,
    g: &Conv2dGeom,
    (ky, kx): (&[Taps], &[Taps]),
    out: &mut [f32],
    (rows, from): (std::ops::Range<usize>, usize),
) {
    for oy in rows {
        let row = &mut out[oy * g.ow..(oy + 1) * g.ow];
        for (ox, v) in row.iter_mut().enumerate().skip(from) {
            let mut acc = if MAX { f32::NEG_INFINITY } else { 0.0 };
            // A window with no in-bounds column can start past the end of an
            // input read in place, so its taps are never sliced; `pool2d`
            // fills it.
            let taps_y = if kx[ox].0 < kx[ox].1 {
                ky[oy].0..ky[oy].1
            } else {
                0..0
            };
            for ky in taps_y {
                let pr = &pad[(oy * g.sh + ky * g.dh) * pw + ox * g.sw..];
                for kx in kx[ox].0..kx[ox].1 {
                    let xv = pr[kx * g.dw];
                    acc = if MAX { maximum(acc, xv) } else { acc + xv };
                }
            }
            *v = acc;
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use super::Taps;
    use crate::conv2d::Conv2dGeom;
    use crate::conv2d::neon::{load, store_n};

    /// The smallest tap range holding every range in `t`.
    #[inline(always)]
    fn span(t: &[Taps]) -> Taps {
        t.iter()
            .fold((usize::MAX, 0), |(lo, hi), &(a, b)| (lo.min(a), hi.max(b)))
    }

    /// Outputs `(oy + r, ox + 4b + lane)` for `r < R`, `b < B`, stored at
    /// `out + r * os + 4b + lane`, over taps `ky` x `kx` (a superset of
    /// each output's in-bounds taps) in the scalar path's order. `(kh, kw)`
    /// is the kernel when it is a constant, to unroll the tap loops.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn block<const MAX: bool, const S: usize, const R: usize, const B: usize>(
        pad: *const f32,
        pw: usize,
        g: &Conv2dGeom,
        (kh, kw): (usize, usize),
        (ky, kx): (Taps, Taps),
        (oy, ox): (usize, usize),
        out: *mut f32,
        os: usize,
    ) {
        unsafe {
            let seed = if MAX { f32::NEG_INFINITY } else { 0.0 };
            let mut acc = [[vdupq_n_f32(seed); B]; R];
            // Each row's first tap, and the steps between taps.
            let rp: [*const f32; R] =
                core::array::from_fn(|r| pad.add((oy + r) * g.sh * pw + ox * S));
            let (ys, xs) = (g.dh * pw, g.dw);
            // A whole window when it is not clipped keeps the loops at
            // their constant bounds.
            let ky = if ky == (0, kh) { 0..kh } else { ky.0..ky.1 };
            let kx = if kx == (0, kw) { 0..kw } else { kx.0..kx.1 };
            for ky in ky {
                for kx in kx.clone() {
                    for (r, ar) in acc.iter_mut().enumerate() {
                        let p = rp[r].add(ky * ys + kx * xs);
                        for (b, a) in ar.iter_mut().enumerate() {
                            let v = load::<S>(p.add(4 * S * b));
                            *a = if MAX {
                                vmaxq_f32(*a, v)
                            } else {
                                vaddq_f32(*a, v)
                            };
                        }
                    }
                }
            }
            let nan = vdupq_n_f32(f32::NAN);
            for (r, ar) in acc.iter().enumerate() {
                for (b, a) in ar.iter().enumerate() {
                    // FMAX keeps a NaN operand's payload; the scalar rule
                    // returns the canonical NaN.
                    let v = if MAX {
                        vbslq_f32(vceqq_f32(*a, *a), *a, nan)
                    } else {
                        *a
                    };
                    vst1q_f32(out.add(r * os + 4 * b), v);
                }
            }
        }
    }

    /// Output rows `oy..oy + R`, columns `..cols` (`cols <= ow`; a partial
    /// last vector only when `cols` is not a multiple of 4).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn rows<const MAX: bool, const S: usize, const R: usize>(
        pad: *const f32,
        pw: usize,
        g: &Conv2dGeom,
        k: (usize, usize),
        (ky, kx): (&[Taps], &[Taps]),
        oy: usize,
        out: *mut f32,
        cols: usize,
    ) {
        let (mut ox, ow) = (0, g.ow);
        let ty = span(&ky[oy..oy + R]);
        let t = |ox: usize, n: usize| (ty, span(&kx[ox..(ox + n).min(ow)]));
        unsafe {
            let out = out.add(oy * ow);
            while ox + 16 <= cols {
                block::<MAX, S, R, 4>(pad, pw, g, k, t(ox, 16), (oy, ox), out.add(ox), ow);
                ox += 16;
            }
            while ox + 4 <= cols {
                block::<MAX, S, R, 1>(pad, pw, g, k, t(ox, 4), (oy, ox), out.add(ox), ow);
                ox += 4;
            }
            // As `conv2d::neon::rows`: the partial vector via a stack tile.
            if ox < cols {
                let mut tile = [0.0f32; 16];
                let (tt, o) = (t(ox, 4), (oy, ox));
                block::<MAX, S, R, 1>(pad, pw, g, k, tt, o, tile.as_mut_ptr(), 4);
                for r in 0..R {
                    let dst = out.add(r * ow + ox);
                    store_n(dst, vld1q_f32(tile.as_ptr().add(4 * r)), cols - ox);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn run<const MAX: bool, const S: usize>(
        pad: &[f32],
        pw: usize,
        g: &Conv2dGeom,
        k: (usize, usize),
        t: (&[Taps], &[Taps]),
        out: &mut [f32],
        (oh, cols): (usize, usize),
    ) {
        let (pp, op) = (pad.as_ptr(), out.as_mut_ptr());
        let mut oy = 0;
        unsafe {
            while oy + 4 <= oh {
                rows::<MAX, S, 4>(pp, pw, g, k, t, oy, op, cols);
                oy += 4;
            }
            while oy < oh {
                rows::<MAX, S, 1>(pp, pw, g, k, t, oy, op, cols);
                oy += 1;
            }
        }
    }

    /// As `conv2d::neon::dw_plane`, for the pool folds, over output rows
    /// `..oh` and columns `..cols` (`cols`, which it returns, is the whole
    /// row or a multiple of 4); `t` holds the in-bounds taps of each output
    /// row and column.
    pub(super) unsafe fn plane_part<const MAX: bool>(
        pad: &[f32],
        pw: usize,
        g: &Conv2dGeom,
        t: (&[Taps], &[Taps]),
        out: &mut [f32],
        part: (usize, usize),
    ) -> usize {
        unsafe {
            if MAX && super::window_kernel(g) {
                window(pad.as_ptr(), pw, g, out.as_mut_ptr(), part);
                return part.1;
            }
            match (g.sw, g.kh, g.kw) {
                (1, 2, 2) => run::<MAX, 1>(pad, pw, g, (2, 2), t, out, part),
                (1, 3, 3) => run::<MAX, 1>(pad, pw, g, (3, 3), t, out, part),
                (1, kh, kw) => run::<MAX, 1>(pad, pw, g, (kh, kw), t, out, part),
                (_, 2, 2) => run::<MAX, 2>(pad, pw, g, (2, 2), t, out, part),
                (_, 3, 3) => run::<MAX, 2>(pad, pw, g, (3, 3), t, out, part),
                (_, kh, kw) => run::<MAX, 2>(pad, pw, g, (kh, kw), t, out, part),
            }
        }
        part.1
    }

    /// The maximum of each lane's 2 (`K == 2`) or 3 taps across one row at stride 2, four
    /// outputs from `p`: one deinterleaving load gives taps 0 and 1, a second one, two
    /// columns on, tap 2.
    #[inline(always)]
    unsafe fn across<const K: usize>(p: *const f32) -> float32x4_t {
        unsafe {
            let a = vld2q_f32(p);
            let m = vmaxq_f32(a.0, a.1);
            if K == 3 {
                vmaxq_f32(m, vld2q_f32(p.add(2)).0)
            } else {
                m
            }
        }
    }

    /// Output row `oy`'s vector of four from column `ox`: the maximum over the window's
    /// `K` rows, NaN lanes as the canonical NaN.
    #[inline(always)]
    unsafe fn window_vec<const K: usize>(
        pad: *const f32,
        pw: usize,
        oy: usize,
        ox: usize,
    ) -> float32x4_t {
        unsafe {
            let p = pad.add(2 * oy * pw + 2 * ox);
            let mut m = vmaxq_f32(across::<K>(p), across::<K>(p.add(pw)));
            if K == 3 {
                m = vmaxq_f32(m, across::<K>(p.add(2 * pw)));
            }
            vbslq_f32(vceqq_f32(m, m), m, vdupq_n_f32(f32::NAN))
        }
    }

    /// The 2x2 and 3x3 stride-2 max over output rows `..oh` and columns `..cols` (`cols` a
    /// multiple of 4 or the whole row), every tap read whether in bounds or not: `pad` is the
    /// padded plane (out-of-bounds taps `-inf`), or the input itself with `oh` and `cols`
    /// inside it (`max_in_place`). Taps 0, 1 and 2 of a row are one pair of deinterleaving
    /// loads, the same `maximum` in another order: the bits of `block`'s fold.
    unsafe fn window(
        pad: *const f32,
        pw: usize,
        g: &Conv2dGeom,
        out: *mut f32,
        (oh, cols): (usize, usize),
    ) {
        unsafe {
            for oy in 0..oh {
                let row = out.add(oy * g.ow);
                let mut ox = 0;
                while ox + 4 <= cols {
                    let v = if g.kh == 3 {
                        window_vec::<3>(pad, pw, oy, ox)
                    } else {
                        window_vec::<2>(pad, pw, oy, ox)
                    };
                    vst1q_f32(row.add(ox), v);
                    ox += 4;
                }
                // The padded plane holds a row's last partial vector whole.
                if ox < cols {
                    let v = if g.kh == 3 {
                        window_vec::<3>(pad, pw, oy, ox)
                    } else {
                        window_vec::<2>(pad, pw, oy, ox)
                    };
                    store_n(row.add(ox), v, cols - ox);
                }
            }
        }
    }

    /// `max(-inf, x[r * rs + t * step + 4 * S * b + S * lane])` over
    /// `t < k`, for rows `r < R` and vectors `b < B`: `R * B` independent
    /// chains.
    #[inline(always)]
    unsafe fn fold<const S: usize, const R: usize, const B: usize>(
        x: *const f32,
        rs: usize,
        k: usize,
        step: usize,
    ) -> [[float32x4_t; B]; R] {
        unsafe {
            let mut acc = [[vdupq_n_f32(f32::NEG_INFINITY); B]; R];
            for t in 0..k {
                for (r, ar) in acc.iter_mut().enumerate() {
                    let p = x.add(r * rs + t * step);
                    for (b, a) in ar.iter_mut().enumerate() {
                        *a = vmaxq_f32(*a, load::<S>(p.add(4 * S * b)));
                    }
                }
            }
            acc
        }
    }

    /// Row maxima: `dst[r * rw + ox]` for rows `r < R` and columns `ox <
    /// rw` (a multiple of 4), over `k` taps `step` apart in rows of `src`
    /// `pw` apart.
    #[inline(always)]
    unsafe fn row_max<const S: usize, const R: usize>(
        src: *const f32,
        pw: usize,
        (k, step): (usize, usize),
        dst: *mut f32,
        rw: usize,
    ) {
        let mut ox = 0;
        unsafe {
            while ox + 16 <= rw {
                let v = fold::<S, R, 4>(src.add(ox * S), pw, k, step);
                for (r, vr) in v.iter().enumerate() {
                    for (b, a) in vr.iter().enumerate() {
                        vst1q_f32(dst.add(r * rw + ox + 4 * b), *a);
                    }
                }
                ox += 16;
            }
            while ox < rw {
                let v = fold::<S, R, 1>(src.add(ox * S), pw, k, step);
                for (r, vr) in v.iter().enumerate() {
                    vst1q_f32(dst.add(r * rw + ox), vr[0]);
                }
                ox += 4;
            }
        }
    }

    /// Output rows `oy..oy + R`: each the maximum of `kh` row maxima, NaN
    /// lanes as the canonical NaN; a row's last partial vector through a
    /// stack tile.
    #[inline(always)]
    unsafe fn col_max<const R: usize>(
        rows: *const f32,
        rw: usize,
        g: &Conv2dGeom,
        oy: usize,
        out: *mut f32,
    ) {
        let (ow, rs, step) = (g.ow, g.sh * rw, g.dh * rw);
        let nan = unsafe { vdupq_n_f32(f32::NAN) };
        let canon = |a: float32x4_t| unsafe { vbslq_f32(vceqq_f32(a, a), a, nan) };
        let mut ox = 0;
        unsafe {
            let (src, dst) = (rows.add(oy * rs), out.add(oy * ow));
            while ox + 16 <= ow {
                let v = fold::<1, R, 4>(src.add(ox), rs, g.kh, step);
                for (r, vr) in v.iter().enumerate() {
                    for (b, a) in vr.iter().enumerate() {
                        vst1q_f32(dst.add(r * ow + ox + 4 * b), canon(*a));
                    }
                }
                ox += 16;
            }
            while ox < ow {
                let v = fold::<1, R, 1>(src.add(ox), rs, g.kh, step);
                let n = (ow - ox).min(4);
                for (r, vr) in v.iter().enumerate() {
                    store_n(dst.add(r * ow + ox), canon(vr[0]), n);
                }
                ox += 4;
            }
        }
    }

    #[inline(always)]
    unsafe fn separable<const S: usize>(
        pad: &[f32],
        pw: usize,
        g: &Conv2dGeom,
        rows: &mut [f32],
        out: &mut [f32],
    ) {
        let rw = g.ow.next_multiple_of(4);
        let (pp, rp, op) = (pad.as_ptr(), rows.as_mut_ptr(), out.as_mut_ptr());
        let (n, k) = (rows.len() / rw, (g.kw, g.dw));
        unsafe {
            let mut r = 0;
            while r + 4 <= n {
                row_max::<S, 4>(pp.add(r * pw), pw, k, rp.add(r * rw), rw);
                r += 4;
            }
            while r < n {
                row_max::<S, 1>(pp.add(r * pw), pw, k, rp.add(r * rw), rw);
                r += 1;
            }
            let mut oy = 0;
            while oy + 4 <= g.oh {
                col_max::<4>(rp, rw, g, oy, op);
                oy += 4;
            }
            while oy < g.oh {
                col_max::<1>(rp, rw, g, oy, op);
                oy += 1;
            }
        }
    }

    /// The separable max; the caller guarantees `pad` is `g`'s padded plane
    /// (rows of `pw`), `rows` one row of `ow` rounded up to 4 per padded
    /// row, `out` one `oh * ow` plane and `g.sw <= 2`.
    pub(super) unsafe fn max_separable(
        pad: &[f32],
        pw: usize,
        g: &Conv2dGeom,
        rows: &mut [f32],
        out: &mut [f32],
    ) {
        unsafe {
            if g.sw == 1 {
                separable::<1>(pad, pw, g, rows, out);
            } else {
                separable::<2>(pad, pw, g, rows, out);
            }
        }
    }
}
