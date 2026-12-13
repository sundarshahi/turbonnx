//! Direct 2-D depthwise convolution over NCHW f32, with the conv's bias,
//! residual and activation applied to each output row while it is hot.
//!
//! The input rows a few output rows read are first copied into a padded
//! band (zeros outside the input), so every output window lies inside it
//! and no tap needs a bounds test. Every output is then one chain of multiply-adds over all
//! `kh * kw` taps, `ky` then `kx` ascending, from 0 -- im2col's terms, padding
//! zeros included. The NEON path (four output columns per vector, up to
//! four rows at once, `vfmaq_f32`; a row's last partial vector is computed
//! whole and only its real lanes kept) and the scalar path (`f32::mul_add`
//! on aarch64) run that same chain with the same fused rounding, so which
//! outputs take which path never changes a bit. Work is split across rayon
//! threads by whole planes, or by bands of output rows when planes are few;
//! either way each output is one chain, so the thread count never changes a
//! bit either.

use std::mem::MaybeUninit;

use rayon::prelude::*;

use turbonnx_core::{Result, TurbonnxError};

use crate::Epilogue;

/// The geometry of a 2-D sliding window over an NCHW tensor, shared by the
/// depthwise conv and the pools. Output `(oy, ox)` reads input row
/// `oy * sh + ky * dh - pad_top` and column `ox * sw + kx * dw - pad_left`
/// for `ky < kh`, `kx < kw`; coordinates outside the input are padding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Conv2dGeom {
    pub n: usize,
    pub c: usize,
    pub h: usize,
    pub w: usize,
    pub kh: usize,
    pub kw: usize,
    pub sh: usize,
    pub sw: usize,
    pub dh: usize,
    pub dw: usize,
    pub pad_top: isize,
    pub pad_left: isize,
    pub oh: usize,
    pub ow: usize,
}

impl Conv2dGeom {
    /// Checks the geometry against `x` and `out` and returns the input and
    /// output plane sizes. `Err` on a zero kernel, stride or dilation, on a
    /// size (`kh * kw` included) that overflows, on lengths that are not
    /// `n * c` planes, on window coordinates that do not fit `isize`, or on
    /// a padded plane `padded_plane` refuses.
    pub(crate) fn planes(&self, x_len: usize, out_len: usize) -> Result<(usize, usize)> {
        let g = self;
        let bad = |what: &str| Err(TurbonnxError::Shape(format!("Conv2dGeom: {what} in {g:?}")));
        if !(g.kh > 0 && g.kw > 0 && g.sh > 0 && g.sw > 0 && g.dh > 0 && g.dw > 0) {
            return bad("zero kernel, stride or dilation");
        }
        let mul = |a: usize, b: usize| a.checked_mul(b);
        // The kernel area is checked even for an empty output, which skips
        // the padded-plane bound below.
        let (Some(x_plane), Some(out_plane), Some(planes), Some(_)) = (
            mul(g.h, g.w),
            mul(g.oh, g.ow),
            mul(g.n, g.c),
            mul(g.kh, g.kw),
        ) else {
            return bad("size overflows");
        };
        if Some(x_len) != mul(planes, x_plane) {
            return bad(&format!("x has {x_len} values"));
        }
        if Some(out_len) != mul(planes, out_plane) {
            return bad(&format!("out has {out_len} values"));
        }
        // Every coordinate the kernels form is at most this far from 0.
        let reach = |o: usize, s: usize, k: usize, d: usize, len: usize, pad: isize| {
            mul(o, s)
                .zip(mul(k, d))
                .and_then(|(a, b)| a.checked_add(b))
                .and_then(|v| v.checked_add(len))
                .and_then(|v| isize::try_from(v).ok())
                .and_then(|v| v.checked_add(pad.checked_abs()?))
                .is_some()
        };
        let Some(ow4) = g.ow.checked_next_multiple_of(4) else {
            return bad("size overflows");
        };
        if !(reach(g.oh, g.sh, g.kh, g.dh, g.h, g.pad_top)
            && reach(ow4, g.sw, g.kw, g.dw, g.w, g.pad_left))
        {
            return bad("window coordinates overflow isize");
        }
        if g.padded_plane().is_none() {
            return bad("padded plane too large");
        }
        Ok((x_plane, out_plane))
    }

    /// The rows and row length of the padded plane the kernels copy each
    /// input plane into: every tap of every output window and, where NEON
    /// runs (`sw <= 2`), of each row's last partial four-column vector, plus
    /// the column past the last a two-lane deinterleaving load reads at
    /// stride 2. `(0, 0)` for an empty output. `None` when that plane, twice
    /// over (the separable max appends up to as much again), would not fit
    /// the address space, or a size overflows. Needs a nonzero kernel.
    pub fn padded_plane(&self) -> Option<(usize, usize)> {
        if self.oh == 0 || self.ow == 0 {
            return Some((0, 0));
        }
        // Columns of the first `o` outputs' windows.
        let span = |o: usize, s: usize, k: usize, d: usize| {
            (o - 1)
                .checked_mul(s)?
                .checked_add(k.checked_sub(1)?.checked_mul(d)?)?
                .checked_add(1)
        };
        let rows = span(self.oh, self.sh, self.kh, self.dh)?;
        let cols = if self.sw <= 2 {
            let ow4 = self.ow.checked_next_multiple_of(4)?;
            span(ow4, self.sw, self.kw, self.dw)?.checked_add(usize::from(self.sw == 2))?
        } else {
            span(self.ow, self.sw, self.kw, self.dw)?
        };
        let max = isize::MAX as usize / (2 * size_of::<f32>());
        rows.checked_mul(cols).filter(|&n| n <= max)?;
        Some((rows, cols))
    }

    /// The geometry of output rows `oy0..oy0 + rows` alone, over the same
    /// input plane.
    fn band(&self, oy0: usize, rows: usize) -> Self {
        Conv2dGeom {
            oh: rows,
            pad_top: self.pad_top - (oy0 * self.sh) as isize,
            ..*self
        }
    }

    /// Copies one input plane into `buf` as the padded plane, `fill`
    /// outside the input, and returns its row length; `Err` when `buf`
    /// cannot grow to it.
    pub(crate) fn pad_plane(&self, x_ch: &[f32], fill: f32, buf: &mut Vec<f32>) -> Result<usize> {
        let (rows, cols) = self.padded_plane().expect("checked by `planes`");
        grow(buf, rows * cols)?;
        // Every element is written below, once.
        buf.resize(rows * cols, fill);
        let (top, left, w) = (self.pad_top, self.pad_left, self.w as isize);
        let (c0, c1) = (left.max(0), (left + w).min(cols as isize).max(0));
        let (c0, c1) = (c0 as usize, (c1 as usize).max(c0 as usize));
        let ix0 = (c0 as isize - left) as usize;
        for (r, dst) in buf.chunks_exact_mut(cols).enumerate() {
            let iy = r as isize - top;
            if c0 < c1 && (0..self.h as isize).contains(&iy) {
                let src = iy as usize * self.w + ix0;
                dst[..c0].fill(fill);
                dst[c0..c1].copy_from_slice(&x_ch[src..src + (c1 - c0)]);
                dst[c1..].fill(fill);
            } else {
                dst.fill(fill);
            }
        }
        Ok(cols)
    }
}

/// Makes room in `buf` for `len` values in all, or `Err` when the allocator
/// refuses, so a huge plane is an error and not an abort.
pub(crate) fn grow(buf: &mut Vec<f32>, len: usize) -> Result<()> {
    buf.try_reserve(len.saturating_sub(buf.len()))
        .map_err(|_| TurbonnxError::Shape(format!("cannot allocate a {len}-value scratch plane")))
}

/// The taps `k < kn` whose coordinate `base + k * d` lies in `0..len`; they
/// are always one contiguous range `[lo, hi)`, empty when `lo == hi`.
pub(crate) fn taps(base: isize, d: usize, kn: usize, len: usize) -> (usize, usize) {
    let lo = if base >= 0 {
        0
    } else {
        base.unsigned_abs().div_ceil(d)
    };
    let hi = if base >= len as isize {
        0
    } else {
        (len as isize - base).unsigned_abs().div_ceil(d)
    };
    let lo = lo.min(kn);
    (lo, hi.clamp(lo, kn))
}

/// Runs `f(scratch, plane_index, oy0, band, tile)` over `out`'s `(n, c)`
/// planes of `g`, where `tile` is output rows `oy0..` of plane
/// `plane_index` and `band` their geometry (`g` itself for a whole plane).
/// The job goes to rayon threads in `par::parts` parts of its multiply-adds
/// (or window reads): by whole planes when there are as many, else by bands
/// of rows.
/// One scratch buffer per worker. Each output is computed by one call, so
/// the split never changes a value. The first `Err` of `f` is returned.
pub(crate) fn for_tiles<T: Send>(
    out: &mut [T],
    g: &Conv2dGeom,
    work_per_row: usize,
    f: impl Fn(&mut Vec<f32>, usize, usize, &Conv2dGeom, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    let plane = g.oh * g.ow;
    if plane == 0 || out.is_empty() {
        return Ok(());
    }
    let (planes, row) = (out.len() / plane, work_per_row.max(1));
    let rows = g.oh.saturating_mul(planes);
    let parts = crate::par::parts(row.saturating_mul(rows), crate::par::Work::Macs, rows);
    if parts <= 1 {
        let mut buf = Vec::new();
        for (p, o) in out.chunks_mut(plane).enumerate() {
            f(&mut buf, p, 0, g, o)?;
        }
        Ok(())
    } else if planes >= parts || g.oh == 1 {
        out.par_chunks_mut(plane)
            .with_min_len(planes.div_ceil(parts))
            .enumerate()
            .try_for_each_init(Vec::new, |buf, (p, o)| f(buf, p, 0, g, o))
    } else {
        let band = rows.div_ceil(parts).min(g.oh);
        out.par_chunks_mut(plane)
            .enumerate()
            .try_for_each(|(p, o)| {
                o.par_chunks_mut(band * g.ow).enumerate().try_for_each_init(
                    Vec::new,
                    |buf, (i, t)| {
                        let oy0 = i * band;
                        f(buf, p, oy0, &g.band(oy0, t.len() / g.ow), t)
                    },
                )
            })
    }
}

/// `acc + x * w` rounded once on aarch64, as `vfmaq_f32` computes it.
#[inline(always)]
fn madd(x: f32, w: f32, acc: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        x.mul_add(w, acc)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        acc + x * w
    }
}

/// Depthwise conv (`group == C_in == C_out`, one filter per channel) over an
/// NCHW `x` of `[n, c, h, w]`, with `w` of `[c, 1, kh, kw]` and `out` of
/// `[n, c, oh, ow]`. Each output is `act(sum + bias[c] + z)`: the bias, then
/// `z`'s element (`z` has `out`'s shape), then `ep`, the order of separate
/// Conv, Add and activation ops (`Epilogue::apply_rows`).
///
/// `Err` when a length does not match `g` (see `Conv2dGeom`).
pub fn depthwise_conv2d_f32(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: &Epilogue,
    out: &mut [f32],
) -> Result<()> {
    let len = out.len();
    // SAFETY: `MaybeUninit<f32>` has `f32`'s layout, and only initialised values are written.
    let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), len) };
    depthwise_conv2d_f32_uninit(x, w, bias, z, g, ep, out)
}

/// `depthwise_conv2d_f32` into memory not yet written, such as a `Vec`'s spare capacity: on
/// `Ok` every element of `out` holds its value, so the caller skips zero-filling it.
pub fn depthwise_conv2d_f32_uninit(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: &Epilogue,
    out: &mut [MaybeUninit<f32>],
) -> Result<()> {
    let (x_plane, out_plane) = g.planes(x.len(), out.len())?;
    // Fits: `planes` checked `kh * kw`.
    let taps_per_channel = g.kh * g.kw;
    if Some(w.len()) != g.c.checked_mul(taps_per_channel)
        || bias.is_some_and(|b| b.len() != g.c)
        || z.is_some_and(|z| z.len() != out.len())
        || ep.check_channels(g.c).is_err()
    {
        return Err(TurbonnxError::Shape(format!(
            "depthwise: w ({}), bias or z does not match {g:?}",
            w.len()
        )));
    }
    // Rows go through the kernel and then the epilogue a few at a time, so
    // the epilogue finds them in L1: about 2 Ki outputs, a multiple of the
    // kernel's four-row groups.
    let chunk = (2048 / g.ow.max(1)).next_multiple_of(4).max(4);
    // With no residual between them, the kernel applies Relu itself.
    let relu = *ep == Epilogue::Relu && z.is_none();
    let work = g.ow.saturating_mul(taps_per_channel);
    // Only the input rows a band of output rows reads are padded, into a buffer that stays in
    // cache for the kernel, not the whole plane: a large plane's padded copy falls out of cache
    // before the kernel reads it back. A band is whole chunks, enough that the rows two bands
    // both copy (the kernel's reach) are at most a quarter of one. Saturating: a huge row stride
    // makes one chunk a band.
    let reach = (g.kh - 1) * g.dh;
    let per_band = reach
        .saturating_mul(4)
        .div_ceil(chunk.saturating_mul(g.sh))
        .max(1)
        .saturating_mul(chunk);
    // Whether a whole plane's padded copy fits L1 (8 Ki values, 32 KiB): a band of it does too.
    let small = g
        .padded_plane()
        .is_some_and(|(rows, cols)| rows.saturating_mul(cols) <= 8 << 10);
    for_tiles(out, g, work, |buf, p, oy0, gb, o| {
        let ch = p % g.c;
        let x_ch = &x[p * x_plane..(p + 1) * x_plane];
        let w_ch = &w[ch * taps_per_channel..(ch + 1) * taps_per_channel];
        let z_ch = z.map(|z| &z[p * out_plane + oy0 * g.ow..][..o.len()]);
        // The band padded into `buf`: its first output row, its geometry and row length. A
        // plane of one band, or whose padded copy fits L1 anyway, is padded whole up front:
        // bands there would only re-copy the rows they share.
        let whole = small || gb.oh <= per_band;
        let per_band = if whole { usize::MAX } else { per_band };
        let mut band: Option<(usize, Conv2dGeom, usize)> = None;
        if whole {
            band = Some((0, *gb, gb.pad_plane(x_ch, 0.0, buf)?));
        }
        for (i, rows) in o.chunks_mut(chunk * g.ow).enumerate() {
            let oy = i * chunk;
            let by = oy / per_band * per_band;
            let (_, gs, pw) = match band {
                Some(b) if b.0 == by => b,
                _ => {
                    let gs = gb.band(by, (gb.oh - by).min(per_band));
                    *band.insert((by, gs, gs.pad_plane(x_ch, 0.0, buf)?))
                }
            };
            let sub = Conv2dGeom {
                oh: rows.len() / g.ow,
                ..gs
            };
            let post = Post {
                bias: bias.map(|b| b[ch]),
                relu,
            };
            dw_plane(&buf[(oy - by) * g.sh * pw..], pw, (w_ch, post), &sub, rows);
            // SAFETY: `dw_plane` has written every element of `rows`.
            let rows = unsafe { &mut *(rows as *mut [MaybeUninit<f32>] as *mut [f32]) };
            // Then `+ z` and `ep`, as separate ops round them.
            if let Some(z) = z_ch {
                let z = &z[oy * g.ow..][..rows.len()];
                rows.iter_mut().zip(z).for_each(|(v, &zv)| *v += zv);
            }
            if !relu {
                ep.apply(rows, ch);
            }
        }
        Ok(())
    })
}

/// What the kernel does to a tap sum before storing it: `+ bias` when
/// there is one, then Relu (as `Epilogue::Relu`: NaN kept, else `max(v,
/// 0)`) when `relu`.
#[derive(Clone, Copy)]
pub(crate) struct Post {
    bias: Option<f32>,
    relu: bool,
}

impl Post {
    #[inline(always)]
    fn apply(self, acc: f32) -> f32 {
        let v = self.bias.map_or(acc, |b| acc + b);
        if self.relu {
            crate::elementwise::relu(v)
        } else {
            v
        }
    }
}

/// One channel's output plane, each output its tap sum after `post`, from
/// its padded plane `pad` (rows of `pw`). Writes every element of `out`.
fn dw_plane(
    pad: &[f32],
    pw: usize,
    (w_ch, post): (&[f32], Post),
    g: &Conv2dGeom,
    out: &mut [MaybeUninit<f32>],
) {
    // Columns `..done` of every row are done on NEON (at the `neon` ISA level and above).
    #[cfg(target_arch = "aarch64")]
    let done = if g.sw <= 2 && crate::isa::caps().neon {
        // SAFETY: `pad` starts at the padded plane row of `g`'s first
        // output row and holds every tap of every output window (whole
        // vectors of four included, `padded_plane`), and `out` is `oh * ow`.
        unsafe { neon::dw_plane(pad, pw, (w_ch, post), g, out) }
    } else {
        0
    };
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    for (oy, row) in out.chunks_exact_mut(g.ow).enumerate() {
        for (ox, v) in row.iter_mut().enumerate().skip(done) {
            let mut acc = 0.0f32;
            for ky in 0..g.kh {
                let base = (oy * g.sh + ky * g.dh) * pw + ox * g.sw;
                let (pr, wr) = (&pad[base..], &w_ch[ky * g.kw..(ky + 1) * g.kw]);
                for (kx, &wv) in wr.iter().enumerate() {
                    acc = madd(pr[kx * g.dw], wv, acc);
                }
            }
            v.write(post.apply(acc));
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(crate) mod neon {
    use core::arch::aarch64::*;

    use super::{Conv2dGeom, Post};

    /// Stores the first `n` lanes of `v` (all four when `n >= 4`) at `dst`.
    #[inline(always)]
    pub(crate) unsafe fn store_n(dst: *mut f32, v: float32x4_t, n: usize) {
        unsafe {
            match n {
                1 => vst1q_lane_f32::<0>(dst, v),
                2 => vst1_f32(dst, vget_low_f32(v)),
                3 => {
                    vst1_f32(dst, vget_low_f32(v));
                    vst1q_lane_f32::<2>(dst.add(2), v);
                }
                _ => vst1q_f32(dst, v),
            }
        }
    }

    /// Four output columns, `S` input columns apart, starting at `p`.
    #[inline(always)]
    pub(crate) unsafe fn load<const S: usize>(p: *const f32) -> float32x4_t {
        unsafe { if S == 1 { vld1q_f32(p) } else { vld2q_f32(p).0 } }
    }

    /// Outputs `(oy + r, ox + 4b + lane)` for `r < R`, `b < B`, stored at
    /// `out + r * os + 4b + lane`: one accumulator chain per lane, taps in
    /// the scalar path's order, then `post` as `Post::apply`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    unsafe fn block<const S: usize, const R: usize, const B: usize>(
        pad: *const f32,
        pw: usize,
        (w, post): (*const f32, Post),
        g: &Conv2dGeom,
        (kh, kw): (usize, usize),
        (oy, ox): (usize, usize),
        out: *mut f32,
        os: usize,
    ) {
        unsafe {
            let mut acc = [[vdupq_n_f32(0.0); B]; R];
            // Each row's first tap, and the steps between taps.
            let rp: [*const f32; R] =
                core::array::from_fn(|r| pad.add((oy + r) * g.sh * pw + ox * S));
            let (ys, xs) = (g.dh * pw, g.dw);
            for ky in 0..kh {
                for kx in 0..kw {
                    let wv = vdupq_n_f32(*w.add(ky * kw + kx));
                    for (r, ar) in acc.iter_mut().enumerate() {
                        let p = rp[r].add(ky * ys + kx * xs);
                        for (b, a) in ar.iter_mut().enumerate() {
                            *a = vfmaq_f32(*a, load::<S>(p.add(4 * S * b)), wv);
                        }
                    }
                }
            }
            for (r, ar) in acc.iter().enumerate() {
                for (b, a) in ar.iter().enumerate() {
                    let mut v = match post.bias {
                        Some(bv) => vaddq_f32(*a, vdupq_n_f32(bv)),
                        None => *a,
                    };
                    if post.relu {
                        // `relu`: NaN kept, else `FMAXNM` with 0.
                        v = vbslq_f32(vceqq_f32(v, v), vmaxnmq_f32(v, vdupq_n_f32(0.0)), v);
                    }
                    vst1q_f32(out.add(r * os + 4 * b), v);
                }
            }
        }
    }

    /// Rows `oy..oy + R` (`R <= 4`), every column: the last partial vector
    /// goes through a stack tile, and only its real lanes are kept.
    #[inline(always)]
    unsafe fn rows<const S: usize, const R: usize>(
        pad: *const f32,
        pw: usize,
        w: (*const f32, Post),
        g: &Conv2dGeom,
        k: (usize, usize),
        oy: usize,
        out: *mut f32,
    ) {
        let (mut ox, ow) = (0, g.ow);
        unsafe {
            let out = out.add(oy * ow);
            if R == 1 {
                while ox + 32 <= ow {
                    block::<S, 1, 8>(pad, pw, w, g, k, (oy, ox), out.add(ox), ow);
                    ox += 32;
                }
            } else {
                while ox + 16 <= ow {
                    block::<S, R, 4>(pad, pw, w, g, k, (oy, ox), out.add(ox), ow);
                    ox += 16;
                }
            }
            while ox + 4 <= ow {
                block::<S, R, 1>(pad, pw, w, g, k, (oy, ox), out.add(ox), ow);
                ox += 4;
            }
            if ox < ow {
                let mut tile = [0.0f32; 16];
                block::<S, R, 1>(pad, pw, w, g, k, (oy, ox), tile.as_mut_ptr(), 4);
                for r in 0..R {
                    let dst = out.add(r * ow + ox);
                    store_n(dst, vld1q_f32(tile.as_ptr().add(4 * r)), ow - ox);
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn plane<const S: usize>(
        pad: &[f32],
        pw: usize,
        (w, post): (&[f32], Post),
        g: &Conv2dGeom,
        k: (usize, usize),
        out: &mut [core::mem::MaybeUninit<f32>],
    ) {
        let (pp, wp, op) = (
            pad.as_ptr(),
            (w.as_ptr(), post),
            out.as_mut_ptr().cast::<f32>(),
        );
        let mut oy = 0;
        unsafe {
            while oy + 4 <= g.oh {
                rows::<S, 4>(pp, pw, wp, g, k, oy, op);
                oy += 4;
            }
            while oy < g.oh {
                rows::<S, 1>(pp, pw, wp, g, k, oy, op);
                oy += 1;
            }
        }
    }

    /// Fills every column of every output row and returns `ow`. The caller
    /// guarantees `pad` is `g`'s padded plane, `out` one `oh * ow` plane
    /// and `g.sw <= 2`.
    pub(crate) unsafe fn dw_plane(
        pad: &[f32],
        pw: usize,
        w: (&[f32], Post),
        g: &Conv2dGeom,
        out: &mut [core::mem::MaybeUninit<f32>],
    ) -> usize {
        // The common kernel sizes get the tap loops unrolled.
        unsafe {
            match (g.sw, g.kh, g.kw) {
                (1, 3, 3) => plane::<1>(pad, pw, w, g, (3, 3), out),
                (1, 5, 5) => plane::<1>(pad, pw, w, g, (5, 5), out),
                (1, kh, kw) => plane::<1>(pad, pw, w, g, (kh, kw), out),
                (_, 3, 3) => plane::<2>(pad, pw, w, g, (3, 3), out),
                (_, 5, 5) => plane::<2>(pad, pw, w, g, (5, 5), out),
                (_, kh, kw) => plane::<2>(pad, pw, w, g, (kh, kw), out),
            }
        }
        g.ow
    }
}
