// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/tensor/upsample.cc,
// onnxruntime/core/providers/cpu/tensor/upsample.h. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! Linear Resize: bilinear on 2-D, NCHW and NHWC inputs
//! (`UpsampleBilinear`, `NhwcUpsampleBilinear`,
//! `NhwcUpsampleBilinearInteger`) and trilinear on 3-D and 5-D inputs
//! (`UpsampleTrilinear`).

use rayon::prelude::*;

use super::{Elem, Geometry};
use crate::error::Result;
use crate::ops::{checked_product, try_filled_vec, try_reserved_vec};

/// One output index's two input neighbours on an axis and their weights
/// (`SetupUpsampleBilinear`): `d1` weighs `hi`, `d2` weighs `lo`.
struct Tap {
    /// The unclamped source coordinate, for the extrapolation test.
    original: f32,
    lo: usize,
    hi: usize,
    d1: f32,
    d2: f32,
}

impl Tap {
    /// `SetupUpsampleBilinearInteger`'s weights in 1/1024 units. ORT takes
    /// `|trunc(c * 1024) - lo * 1024|`; `c - lo` is the exact fractional
    /// part, so `trunc(d1 * 1024)` is the same number without the i32
    /// overflow for large coordinates.
    fn fixed(&self) -> (i32, i32) {
        let f = (self.d1 * 1024.0) as i32;
        (f, 1024 - f)
    }
}

fn taps(g: &Geometry, axis: usize) -> Result<Vec<Tap>> {
    let in_len = g.in_dims[axis];
    // Bounded: a non-empty output means every input dim is >= 1.
    let last = in_len.saturating_sub(1);
    let mut taps = try_reserved_vec("Resize", g.out_dims[axis])?;
    for i in 0..g.out_dims[axis] {
        let original = g.source(axis, i);
        // `std::max(0.0f, std::min(c, last))`: NaN lands on 0.
        let c = if (last as f32) < original {
            last as f32
        } else {
            original
        };
        let c = if 0.0 < c { c } else { 0.0 };
        let lo = (c as usize).min(last);
        let hi = (lo + 1).min(last);
        let (d1, d2) = if lo == hi {
            (0.5, 0.5)
        } else {
            ((c - lo as f32).abs(), (c - hi as f32).abs())
        };
        taps.push(Tap {
            original,
            lo,
            hi,
            d1,
            d2,
        });
    }
    Ok(taps)
}

/// A 2-D resample's layout: `images` independent `h x w x channels`
/// blocks, channels innermost (1 for NCHW planes).
struct Layout {
    images: usize,
    channels: usize,
    h_axis: usize,
    w_axis: usize,
}

impl Layout {
    fn channels_last(&self) -> bool {
        self.w_axis == 2
    }
}

/// Picks the bilinear layout `BaseCompute` uses, or `None` for the
/// trilinear ranks.
fn layout(g: &Geometry) -> Result<Option<Layout>> {
    Ok(match g.in_dims.len() {
        2 => Some(Layout {
            images: 1,
            channels: 1,
            h_axis: 0,
            w_axis: 1,
        }),
        4 if g.scales[1] == 1.0 => Some(Layout {
            images: g.planes()?,
            channels: 1,
            h_axis: 2,
            w_axis: 3,
        }),
        4 => {
            g.check_kept(&[0, 3])?;
            Some(Layout {
                images: g.in_dims[0],
                channels: g.in_dims[3],
                h_axis: 1,
                w_axis: 2,
            })
        }
        _ => None,
    })
}

/// Images are independent outputs, so they run on rayon threads; each
/// output keeps its blend.
fn bilinear<T: Elem>(
    x: &[T],
    g: &Geometry,
    lay: &Layout,
    blend: impl Fn([T; 4], &Tap, &Tap) -> T + Sync,
) -> Result<Vec<T>> {
    let ys = taps(g, lay.h_axis)?;
    let xs = taps(g, lay.w_axis)?;
    let (in_w, ch) = (g.in_dims[lay.w_axis], lay.channels);
    let in_image = checked_product("Resize", &[g.in_dims[lay.h_axis], in_w, ch])?;
    let out_image = checked_product("Resize", &[ys.len(), xs.len(), ch])?;
    let out_len = checked_product("Resize", &[lay.images, out_image])?;
    let extrapolated = T::from_f32(g.extrapolation_value);
    let mut y = try_filled_vec("Resize", out_len, extrapolated)?;
    if out_len == 0 {
        return Ok(y);
    }
    let x_out: Vec<bool> = xs
        .iter()
        .map(|t| g.outside(lay.w_axis, t.original))
        .collect();
    let one = |image: &[T], dst: &mut [T]| {
        let mut px = dst.chunks_exact_mut(ch);
        for ty in &ys {
            let y_out = g.outside(lay.h_axis, ty.original);
            for (tx, &x_out) in xs.iter().zip(&x_out) {
                let px = px.next().expect("out_image holds every pixel");
                if y_out || x_out {
                    continue;
                }
                // Bounded: `lo`/`hi` are inside their axes, so each offset
                // plus `c < ch` indexes inside the image.
                let at = |row: usize, col: usize, c: usize| image[(row * in_w + col) * ch + c];
                for (c, v) in px.iter_mut().enumerate() {
                    let p = [
                        at(ty.lo, tx.lo, c),
                        at(ty.lo, tx.hi, c),
                        at(ty.hi, tx.lo, c),
                        at(ty.hi, tx.hi, c),
                    ];
                    *v = blend(p, tx, ty);
                }
            }
        }
    };
    // ~1 ns an output value.
    let images = out_len / out_image.max(1);
    let parts = turbonnx_cpu::par::parts(out_len, turbonnx_cpu::par::Work::Elements, images);
    if parts > 1 {
        y.par_chunks_mut(out_image)
            .zip(x.par_chunks_exact(in_image))
            .with_min_len(images.div_ceil(parts))
            .for_each(|(dst, image)| one(image, dst));
    } else {
        y.chunks_mut(out_image)
            .zip(x.chunks_exact(in_image))
            .for_each(|(dst, image)| one(image, dst));
    }
    Ok(y)
}

/// Sums `coef[i] * x[i]` the way ORT's arm64 build evaluates its blend
/// expression `c0 * X0 + c1 * X1 + c2 * X2 + ...`: the compiler contracts
/// it into `fma(c0, X0, c1 * X1)`, then one `fma(ci, Xi, acc)` per later
/// term. The float result can land 1 ulp below a whole number, which the
/// integer types then truncate, so the order matters for exact integers.
fn fma_blend(coef: &[f32], x: &[f32]) -> f32 {
    let mut acc = coef[0].mul_add(x[0], coef[1] * x[1]);
    for (c, v) in coef.iter().zip(x).skip(2) {
        acc = c.mul_add(*v, acc);
    }
    acc
}

/// `X11, X21, X12, X22` (column-then-row naming) blended in `f32`, with the
/// coefficients formed first (`dx2 * dy2`, ...) as in `upsample.h`.
fn float_blend<T: Elem>(p: [T; 4], tx: &Tap, ty: &Tap) -> T {
    let coef = [tx.d2 * ty.d2, tx.d1 * ty.d2, tx.d2 * ty.d1, tx.d1 * ty.d1];
    T::from_f32(fma_blend(&coef, &p.map(Elem::to_f32)))
}

/// `NhwcUpsampleBilinearInteger`: 2^-20 fixed point, truncating.
fn fixed_blend<T: Elem + Into<i32>>(p: [T; 4], tx: &Tap, ty: &Tap) -> T {
    let ((x1, x2), (y1, y2)) = (tx.fixed(), ty.fixed());
    // Bounded: the four weights sum to 2^20 and |p| <= 255, so the sum
    // stays below 2^28.
    let sum = x2 * y2 * p[0].into()
        + x1 * y2 * p[1].into()
        + x2 * y1 * p[2].into()
        + x1 * y1 * p[3].into();
    T::from_f32((sum / (1 << 20)) as f32)
}

fn trilinear<T: Elem>(x: &[T], g: &Geometry) -> Result<Vec<T>> {
    let (planes, first) = match g.in_dims.len() {
        3 => (1, 0),
        _ => (g.planes()?, 2),
    };
    let zs = taps(g, first)?;
    let ys = taps(g, first + 1)?;
    let xs = taps(g, first + 2)?;
    let (in_h, in_w) = (g.in_dims[first + 1], g.in_dims[first + 2]);
    let in_plane = checked_product("Resize", &g.in_dims[first..])?;
    let out_len = checked_product("Resize", &[planes, zs.len(), ys.len(), xs.len()])?;
    let extrapolated = T::from_f32(g.extrapolation_value);
    let mut y = try_reserved_vec("Resize", out_len)?;
    for plane in x.chunks_exact(in_plane).take(planes) {
        for tz in &zs {
            for ty in &ys {
                for tx in &xs {
                    if g.outside(first, tz.original)
                        || g.outside(first + 1, ty.original)
                        || g.outside(first + 2, tx.original)
                    {
                        y.push(extrapolated);
                        continue;
                    }
                    // Bounded: every tap index is inside its axis.
                    let at =
                        |z: usize, r: usize, c: usize| plane[(z * in_h + r) * in_w + c].to_f32();
                    let coef = [
                        tx.d2 * ty.d2 * tz.d2,
                        tx.d1 * ty.d2 * tz.d2,
                        tx.d2 * ty.d1 * tz.d2,
                        tx.d1 * ty.d1 * tz.d2,
                        tx.d2 * ty.d2 * tz.d1,
                        tx.d1 * ty.d2 * tz.d1,
                        tx.d2 * ty.d1 * tz.d1,
                        tx.d1 * ty.d1 * tz.d1,
                    ];
                    let vals = [
                        at(tz.lo, ty.lo, tx.lo),
                        at(tz.lo, ty.lo, tx.hi),
                        at(tz.lo, ty.hi, tx.lo),
                        at(tz.lo, ty.hi, tx.hi),
                        at(tz.hi, ty.lo, tx.lo),
                        at(tz.hi, ty.lo, tx.hi),
                        at(tz.hi, ty.hi, tx.lo),
                        at(tz.hi, ty.hi, tx.hi),
                    ];
                    y.push(T::from_f32(fma_blend(&coef, &vals)));
                }
            }
        }
    }
    Ok(y)
}

pub(super) fn resize<T: Elem>(x: &[T], g: &Geometry) -> Result<Vec<T>> {
    match layout(g)? {
        Some(lay) => bilinear(x, g, &lay, float_blend),
        None => trilinear(x, g),
    }
}

/// i8/u8: NHWC 4-D blends in fixed point, every other layout in `f32`.
pub(super) fn resize_8bit<T: Elem + Into<i32>>(x: &[T], g: &Geometry) -> Result<Vec<T>> {
    match layout(g)? {
        Some(lay) if lay.channels_last() => bilinear(x, g, &lay, fixed_blend),
        Some(lay) => bilinear(x, g, &lay, float_blend),
        None => trilinear(x, g),
    }
}
