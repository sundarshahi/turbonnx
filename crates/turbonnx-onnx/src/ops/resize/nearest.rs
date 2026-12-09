// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/tensor/upsample.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Nearest-neighbour Resize at any rank (`UpsampleNearestImpl`).

use rayon::prelude::*;

use super::{Elem, Geometry, NearestMode};
use crate::error::Result;
use crate::ops::{checked_product, try_filled_vec, try_reserved_vec};

/// Per-axis input offsets (`index * stride`) for every output index;
/// `None` where tf_crop_and_resize extrapolates.
fn axis_map(
    g: &Geometry,
    mode: NearestMode,
    axis: usize,
    stride: usize,
) -> Result<Vec<Option<usize>>> {
    let in_len = g.in_dims[axis];
    let out_len = g.out_dims[axis];
    let scale = g.scales[axis];
    // Bounded: a non-empty output means every input dim is >= 1.
    let last = in_len.saturating_sub(1);
    let mut map = try_reserved_vec("Resize", out_len)?;
    for i in 0..out_len {
        if scale == 1.0 {
            // A unit scale normally means `out_len == in_len`; `min` keeps
            // a `sizes` ratio that only rounds to 1.0f inside the input.
            map.push(Some(i.min(last) * stride));
            continue;
        }
        let v = g.transform.original(
            i as f32,
            scale,
            out_len as f32,
            in_len as f32,
            g.roi[axis],
            g.roi[g.in_dims.len() + axis],
        );
        let idx = mode
            .pixel(v, scale < 1.0)
            .clamp(0, i64::try_from(last).unwrap_or(i64::MAX));
        // Bounded: `idx` is in `[0, last]`, so `idx * stride` is an offset
        // inside the input.
        let offset = usize::try_from(idx).unwrap_or(last) * stride;
        map.push((!g.outside(axis, v)).then_some(offset));
    }
    Ok(map)
}

/// Every output value is the input value its per-axis maps select, so the
/// planes (the last two axes) are independent: they run on rayon threads,
/// and an output row whose source row is the previous one's is a copy of it.
pub(super) fn resize<T: Elem>(x: &[T], g: &Geometry, mode: NearestMode) -> Result<Vec<T>> {
    let rank = g.in_dims.len();
    let mut maps = Vec::with_capacity(rank);
    let mut stride = 1usize;
    for axis in (0..rank).rev() {
        maps.push(axis_map(g, mode, axis, stride)?);
        // Bounded: the strides multiply up to the input's element count.
        stride *= g.in_dims[axis];
    }
    maps.reverse();
    let extrapolated = T::from_f32(g.extrapolation_value);

    let out_len = checked_product("Resize", g.out_dims)?;
    let mut y = try_filled_vec("Resize", out_len, extrapolated)?;
    if out_len == 0 {
        return Ok(y);
    }
    // A rank-1 input is one plane of one row.
    let (outer_maps, plane_maps) = maps.split_at(rank.saturating_sub(2));
    let (row_map, inner): (&[Option<usize>], &[Option<usize>]) = match plane_maps {
        [rows, cols] => (rows, cols),
        [cols] => (&[Some(0)], cols),
        _ => unreachable!("rank >= 1"),
    };
    let outer_dims = &g.out_dims[..outer_maps.len()];
    // Bounded: each is a factor of `out_len`.
    let row_len = inner.len();
    let plane_len = row_map.len() * row_len;
    let inner_all: Option<Vec<usize>> = inner.iter().copied().collect();
    let plane = |p: usize, dst: &mut [T]| {
        let mut base = Some(0usize);
        let mut rest = p;
        for (m, &d) in outer_maps.iter().zip(outer_dims).rev() {
            base = base.and_then(|b| m[rest % d].map(|o| b + o));
            rest /= d;
        }
        for r in 0..row_map.len() {
            let (done, row) = dst.split_at_mut(r * row_len);
            let row = &mut row[..row_len];
            if r > 0 && row_map[r] == row_map[r - 1] {
                row.copy_from_slice(&done[(r - 1) * row_len..]);
                continue;
            }
            // Bounded: each axis offset is `index * stride` with
            // `index < dim`, so the sum is a valid flat input index.
            match (base.and_then(|b| row_map[r].map(|o| b + o)), &inner_all) {
                (Some(b), Some(cols)) => {
                    let src = &x[b..];
                    for (d, &o) in row.iter_mut().zip(cols) {
                        *d = src[o];
                    }
                }
                (Some(b), None) => {
                    for (d, &o) in row.iter_mut().zip(inner) {
                        if let Some(o) = o {
                            *d = x[b + o];
                        }
                    }
                }
                (None, _) => {}
            }
        }
    };
    // A gather runs near memory speed.
    let planes = out_len / plane_len.max(1);
    let parts = turbonnx_cpu::par::parts(
        out_len.saturating_mul(size_of::<T>()),
        turbonnx_cpu::par::Work::Bytes,
        planes,
    );
    if parts > 1 {
        y.par_chunks_mut(plane_len)
            .enumerate()
            .with_min_len(planes.div_ceil(parts))
            .for_each(|(p, dst)| plane(p, dst));
    } else {
        y.chunks_mut(plane_len)
            .enumerate()
            .for_each(|(p, dst)| plane(p, dst));
    }
    Ok(y)
}
