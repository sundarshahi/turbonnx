// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/tensor/upsample.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Nearest-neighbour Resize at any rank (`UpsampleNearestImpl`).

use super::{Elem, Geometry, NearestMode};
use crate::error::Result;
use crate::ops::conv::odometer_step;
use crate::ops::{checked_product, try_reserved_vec};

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

    let mut y = try_reserved_vec("Resize", checked_product("Resize", g.out_dims)?)?;
    let (outer_maps, inner) = maps.split_at(rank - 1);
    let inner = &inner[0];
    let outer_dims = &g.out_dims[..rank - 1];
    let rows = checked_product("Resize", outer_dims)?;
    let mut pos = vec![0usize; rank - 1];
    for _ in 0..rows {
        let base = outer_maps
            .iter()
            .zip(&pos)
            .try_fold(0usize, |acc, (m, &p)| m[p].map(|o| acc + o));
        for &o in inner {
            y.push(match (base, o) {
                // Bounded: each axis offset is `index * stride` with
                // `index < dim`, so the sum is a valid flat input index.
                (Some(b), Some(o)) => x[b + o],
                _ => extrapolated,
            });
        }
        odometer_step(&mut pos, outer_dims);
    }
    Ok(y)
}
