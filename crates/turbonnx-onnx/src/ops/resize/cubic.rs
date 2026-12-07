// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/tensor/upsample.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Bicubic Resize on 2-D and NCHW 4-D `f32` inputs (`ResizeBiCubic`).

use super::{Geometry, unsupported};
use crate::error::Result;
use crate::ops::{Node, checked_product, try_reserved_vec};

/// `GetCubicCoeffs` (Keys' kernel with parameter `a`), all in `f32`.
fn cubic_coeffs(s: f32, a: f32) -> [f32; 4] {
    let s = s.abs();
    [
        ((a * (s + 1.0) - 5.0 * a) * (s + 1.0) + 8.0 * a) * (s + 1.0) - 4.0 * a,
        ((a + 2.0) * s - (a + 3.0)) * s * s + 1.0,
        ((a + 2.0) * (1.0 - s) - (a + 3.0)) * (1.0 - s) * (1.0 - s) + 1.0,
        ((a * (2.0 - s) - 5.0 * a) * (2.0 - s) + 8.0 * a) * (2.0 - s) - 4.0 * a,
    ]
}

/// One output index's four taps on an axis.
struct Taps {
    original: f32,
    /// `floor(original)`; the taps are `int - 1 ..= int + 2`.
    int: i64,
    coeffs: [f32; 4],
    sum: f32,
}

fn taps(g: &Geometry, axis: usize, a: f32, exclude_outside: bool) -> Result<Vec<Taps>> {
    let len = i64::try_from(g.in_dims[axis]).unwrap_or(i64::MAX);
    let mut taps = try_reserved_vec("Resize", g.out_dims[axis])?;
    for i in 0..g.out_dims[axis] {
        let original = g.source(axis, i);
        // `as i64` saturates and sends NaN to 0, like ORT's cast on arm64.
        let int = original.floor() as i64;
        // ORT memoises coefficients in a map keyed by `original -
        // floor(original)` and reads it back with `original - int`. The two
        // keys agree (a value in [0, 1]; a tiny negative `original` such as
        // -1e-8 rounds it up to exactly 1) unless `original` is NaN,
        // infinite or past +-2^63; then the lookup misses and `operator[]`
        // hands back zero coefficients.
        let s = original - int as f32;
        let mut coeffs = if (0.0..=1.0).contains(&s) {
            cubic_coeffs(s, a)
        } else {
            [0.0; 4]
        };
        let mut sum = 1.0;
        if exclude_outside {
            sum = 0.0;
            for (j, c) in coeffs.iter_mut().enumerate() {
                let at = int.saturating_add(j as i64 - 1);
                if at < 0 || at >= len {
                    *c = 0.0;
                }
                sum += *c;
            }
        }
        taps.push(Taps {
            original,
            int,
            coeffs,
            sum,
        });
    }
    Ok(taps)
}

/// `GetDataForCoordinate`'s clamp of tap `j` into `[0, len - 1]`.
fn clamped(int: i64, j: usize, len: usize) -> usize {
    let at = int.saturating_add(j as i64 - 1);
    // Bounded: a non-empty output means `len >= 1`.
    usize::try_from(at).unwrap_or(0).min(len - 1)
}

pub(super) fn resize(
    node: &Node,
    x: &[f32],
    g: &Geometry,
    a: f32,
    exclude_outside: bool,
) -> Result<Vec<f32>> {
    let (planes, h_axis) = match g.in_dims.len() {
        2 => (1, 0),
        _ if g.scales[1] == 1.0 => (g.planes()?, 2),
        // ponytail: an NHWC upsample (scales [1, h, w, 1]) runs ORT's
        // antialias kernel, which is not ported; no M1 model resizes
        // NHWC bicubically. Port `NhwcResizeBiCubicAntiAlias` to add it.
        _ => return Err(unsupported(node, "cubic NHWC")),
    };
    let w_axis = h_axis + 1;
    let ys = taps(g, h_axis, a, exclude_outside)?;
    let xs = taps(g, w_axis, a, exclude_outside)?;
    let (in_h, in_w) = (g.in_dims[h_axis], g.in_dims[w_axis]);
    let in_plane = checked_product("Resize", &[in_h, in_w])?;
    let out_len = checked_product("Resize", &[planes, ys.len(), xs.len()])?;
    let mut y = try_reserved_vec("Resize", out_len)?;
    // Bounded: a non-empty output means `in_plane >= 1`.
    for plane in x.chunks_exact(in_plane).take(planes) {
        for ty in &ys {
            if g.outside(h_axis, ty.original) {
                y.extend(std::iter::repeat_n(g.extrapolation_value, xs.len()));
                continue;
            }
            for tx in &xs {
                if g.outside(w_axis, tx.original) {
                    y.push(g.extrapolation_value);
                    continue;
                }
                let mut v = 0.0f32;
                for (i, cy) in ty.coeffs.iter().enumerate() {
                    let row = &plane[clamped(ty.int, i, in_h) * in_w..][..in_w];
                    let mut r = 0.0f32;
                    for (j, cx) in tx.coeffs.iter().enumerate() {
                        r += cx / tx.sum * row[clamped(tx.int, j, in_w)];
                    }
                    v += r * cy / ty.sum;
                }
                y.push(v);
            }
        }
    }
    Ok(y)
}
