// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/nn/pool.cc,
// onnxruntime/core/providers/cpu/nn/pool_functors.h. Copyright (c) Microsoft
// Corporation. Licensed under the MIT License.

//! MaxPool and AveragePool: direct N-d loops (no MLAS fast path). Both
//! are F32; MaxPool also takes I8/U8 (its vendored node tests use uint8,
//! and ORT's own kernel enables int8 too from opset 12).

use ndarray::{ArrayD, IxDyn};

use super::geometry::{
    PoolGeometry, check_pool_output_size, checked_product, column_major_flat_signed,
    resolve_pool_geometry, row_major_flat_signed, try_filled_vec,
};
use super::im2col::{inner_dim_range, odometer_step, window_step};
use crate::error::{Result, TurbonnxError};
use crate::ops::Node;
use crate::tensor::Tensor;

/// `MaxPool{1,2,3}DTask` (`pool_functors.h`), generalized to N-d: for each
/// output position, the max over the (dilated, padded) kernel window --
/// ties keep the first-visited position (row-major over the kernel), and
/// `Indices` (when requested) stores the flat index into `x` (batch and
/// channel folded into the leading dim, per ORT), row- or column-major
/// over just the spatial dims per `storage_order`. When no kernel
/// position falls inside the real input at all (reachable only with
/// dilation -- e.g. 1-D `in=1, k=2, dilation=2, pads=[1,1]`), ORT leaves
/// `Y` at its already-`lowest()`-initialized fill, but `Indices` is NOT
/// simply left untouched: each per-axis index variable starts at `-1`
/// and, found or not, the *same* flat-index formula runs over whatever
/// those variables ended up as (`pool_functors.h` lines 225, 291, 372).
/// Confirmed against onnxruntime 1.32.0: a 1-D `in_dim=1` channel-0
/// window that never validates writes `-1`, but channel 1's writes `0`
/// (`1 * in_spatial + (-1)`), so this has
/// to run `row_major_flat_signed`/`column_major_flat_signed` over the
/// per-axis `-1` defaults unconditionally rather than special-casing the
/// not-found case into a sentinel.
#[allow(clippy::too_many_arguments)]
fn max_pool_core<T: Copy + PartialOrd>(
    x: &[T],
    y: &mut [T],
    mut indices: Option<&mut [i64]>,
    total_channels: usize,
    in_spatial: usize,
    in_dims: &[usize],
    geom: &PoolGeometry,
    storage_order: i64,
) {
    let rank = in_dims.len();
    let last = rank - 1;
    let out_spatial: usize = geom.out_dims.iter().product();
    let kernel_outer: usize = geom.kernel[..last].iter().product();

    let mut o_pos = vec![0usize; rank];
    let mut k_outer = vec![0usize; last];
    let mut cur_outer = vec![0usize; last];
    let mut best_pos = vec![-1i64; rank];

    // ORT takes two different code paths depending on whether `Indices`
    // is requested (`MaxPoolV8::ComputeImpl`, `pool.cc`): with no second
    // output, `storage_order == 0`, and no dilation, it routes to MLAS's
    // `std::max`-fold kernel (`MLAS_MAXIMUM_POOLING::Reduce`,
    // `pooling.cpp`), which silently skips a NaN candidate (`v > current`
    // is false whenever `v` is NaN, so the fold never updates on it,
    // leaving whatever real value -- or the initial `lowest()` -- it had
    // before). Otherwise it falls back to a manual first-wins scan
    // (`MaxPool{1,2,3}DTask`, `pool_functors.h`) where a NaN, once
    // selected as the first in-bounds value, is never beaten by anything
    // later (`v > bv` is also false against a NaN `bv`), so it stays the
    // winner. Both are ported here, selected the same way ORT selects
    // them, rather than always running the scan.
    let use_mlas_fold =
        indices.is_none() && storage_order == 0 && !geom.dilations.iter().any(|&d| d > 1);

    for ch in 0..total_channels {
        let x_ch = &x[ch * in_spatial..(ch + 1) * in_spatial];
        let y_ch = &mut y[ch * out_spatial..(ch + 1) * out_spatial];
        o_pos.fill(0);
        for o in 0..out_spatial {
            if o > 0 {
                odometer_step(&mut o_pos, &geom.out_dims);
            }

            // The innermost kernel axis is linear in the kernel index for
            // a fixed output position, so its in-bounds range is a single
            // `[lo, hi)` (see `inner_dim_range`); only the outer kernel
            // axes still need a per-position `window_step` bounds check.
            let base_last = (o_pos[last] * geom.strides[last]) as i64 - geom.pad_head[last];
            let (lo, hi) = inner_dim_range(
                geom.kernel[last],
                geom.dilations[last],
                base_last,
                in_dims[last],
            );

            if use_mlas_fold {
                // `y_ch[o]` already holds the `lowest()` fill, a real
                // (never-NaN) sentinel -- fold directly into it.
                k_outer.fill(0);
                for ko in 0..kernel_outer {
                    if ko > 0 {
                        odometer_step(&mut k_outer, &geom.kernel[..last]);
                    }
                    let Some(outer_flat) = window_step(
                        &o_pos[..last],
                        &k_outer,
                        &geom.strides[..last],
                        &geom.dilations[..last],
                        &geom.pad_head[..last],
                        &in_dims[..last],
                        &mut cur_outer,
                    ) else {
                        continue;
                    };
                    let row = &x_ch[outer_flat * in_dims[last]..];
                    for k_last in lo..hi {
                        let coord = (base_last + (k_last * geom.dilations[last]) as i64) as usize;
                        let v = row[coord];
                        if v > y_ch[o] {
                            y_ch[o] = v;
                        }
                    }
                }
                continue;
            }

            let mut best: Option<T> = None;
            best_pos.fill(-1);
            k_outer.fill(0);
            for ko in 0..kernel_outer {
                if ko > 0 {
                    odometer_step(&mut k_outer, &geom.kernel[..last]);
                }
                let Some(outer_flat) = window_step(
                    &o_pos[..last],
                    &k_outer,
                    &geom.strides[..last],
                    &geom.dilations[..last],
                    &geom.pad_head[..last],
                    &in_dims[..last],
                    &mut cur_outer,
                ) else {
                    continue;
                };
                let row = &x_ch[outer_flat * in_dims[last]..];
                for k_last in lo..hi {
                    let coord = (base_last + (k_last * geom.dilations[last]) as i64) as usize;
                    let v = row[coord];
                    let better = match best {
                        None => true,
                        Some(bv) => v > bv,
                    };
                    if better {
                        best = Some(v);
                        for (dst, &src) in best_pos[..last].iter_mut().zip(cur_outer.iter()) {
                            *dst = src as i64;
                        }
                        best_pos[last] = coord as i64;
                    }
                }
            }
            // `Y` only changes when a real position was found (otherwise
            // it keeps its `lowest()` fill); `Indices`, when requested,
            // always writes -- found or not -- per the doc above.
            if let Some(v) = best {
                y_ch[o] = v;
            }
            if let Some(idx) = indices.as_deref_mut() {
                let spatial_idx = if storage_order == 0 {
                    row_major_flat_signed(&best_pos, in_dims)
                } else {
                    column_major_flat_signed(&best_pos, in_dims)
                };
                idx[ch * out_spatial + o] = ch as i64 * in_spatial as i64 + spatial_idx;
            }
        }
    }
}

/// `MaxPoolV8::ComputeImpl` (`pool.cc`): F32/I8/U8 (ORT's own
/// `EnabledMaxPool*DataTypes`), with the optional second `Indices` output
/// produced only when the node actually declares a *real* second output
/// name -- `output.len() > 1` alone is also true for an explicitly
/// skipped optional output (an empty name in that slot), which must not
/// trigger computing `Indices`.
pub(crate) fn max_pool(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    if x.shape().len() < 3 {
        return Err(TurbonnxError::Shape(format!(
            "MaxPool: input rank must be >= 3, got {}",
            x.shape().len()
        )));
    }
    let ceil_mode = node.attr_i("ceil_mode").unwrap_or(0) != 0;
    let storage_order = node.attr_i("storage_order").unwrap_or(0);
    if storage_order != 0 && storage_order != 1 {
        return Err(TurbonnxError::Model(format!(
            "MaxPool: storage_order must be 0 or 1, got {storage_order}"
        )));
    }
    let want_indices = node.proto.output.get(1).is_some_and(|s| !s.is_empty());

    macro_rules! run {
        ($Variant:ident, $T:ty) => {{
            let Tensor::$Variant(xa) = x else {
                unreachable!("dtype already matched below")
            };
            let shape = xa.shape().to_vec();
            let (n, c) = (shape[0], shape[1]);
            let in_dims = shape[2..].to_vec();
            let geom = resolve_pool_geometry("MaxPool", node, &in_dims, ceil_mode)?;
            check_pool_output_size("MaxPool", n, c, &geom.out_dims)?;
            let total_channels = checked_product("MaxPool", &[n, c])?;
            let in_spatial = checked_product("MaxPool", &in_dims)?;
            let out_spatial = checked_product("MaxPool", &geom.out_dims)?;
            let x_cow = xa.as_standard_layout();
            let x_data = x_cow.as_slice().expect("standard layout is contiguous");

            let y_len = checked_product("MaxPool", &[total_channels, out_spatial])?;
            let mut y = try_filled_vec("MaxPool", y_len, <$T>::MIN)?;
            let mut indices = if want_indices {
                try_filled_vec("MaxPool", y_len, -1i64)?
            } else {
                Vec::new()
            };
            max_pool_core(
                x_data,
                &mut y,
                if want_indices {
                    Some(&mut indices)
                } else {
                    None
                },
                total_channels,
                in_spatial,
                &in_dims,
                &geom,
                storage_order,
            );

            let mut out_shape = vec![n, c];
            out_shape.extend_from_slice(&geom.out_dims);
            let y_t = Tensor::$Variant(
                ArrayD::from_shape_vec(IxDyn(&out_shape), y).expect("length matches shape"),
            );
            let mut outs = vec![y_t];
            if want_indices {
                outs.push(Tensor::I64(
                    ArrayD::from_shape_vec(IxDyn(&out_shape), indices)
                        .expect("length matches shape"),
                ));
            }
            outs
        }};
    }

    let outs = match x {
        Tensor::F32(_) => run!(F32, f32),
        Tensor::I8(_) => run!(I8, i8),
        Tensor::U8(_) => run!(U8, u8),
        other => {
            return Err(TurbonnxError::Type(format!(
                "MaxPool does not support {:?}",
                other.dtype()
            )));
        }
    };
    Ok(outs)
}

/// `AveragePool{1,2,3}DTask` (`pool_functors.h`), generalized to N-d: the
/// sum over the real (in-bounds) positions in the window, divided by
/// either that same count (`count_include_pad = 0`) or the window clipped
/// to `in_dim + pad_tail` per axis (`= 1`) -- the clip is what keeps
/// `ceil_mode`'s extra "phantom" cells (past the real padding) out of the
/// include-pad divisor.
// ponytail: `o` drives both the odometer step and 3 separate
// `y_ch[o] = ...` assignment branches below; an iterator rewrite would
// need the same index threaded through anyway, so `#[allow]` beats
// restructuring for clarity.
#[allow(clippy::needless_range_loop)]
fn average_pool_core(
    x: &[f32],
    y: &mut [f32],
    total_channels: usize,
    in_spatial: usize,
    in_dims: &[usize],
    geom: &PoolGeometry,
    count_include_pad: bool,
) {
    let rank = in_dims.len();
    let last = rank - 1;
    let out_spatial: usize = geom.out_dims.iter().product();
    let kernel_outer: usize = geom.kernel[..last].iter().product();

    let mut o_pos = vec![0usize; rank];
    let mut k_outer = vec![0usize; last];
    let mut cur_outer = vec![0usize; last];

    for ch in 0..total_channels {
        let x_ch = &x[ch * in_spatial..(ch + 1) * in_spatial];
        let y_ch = &mut y[ch * out_spatial..(ch + 1) * out_spatial];
        o_pos.fill(0);
        for o in 0..out_spatial {
            if o > 0 {
                odometer_step(&mut o_pos, &geom.out_dims);
            }
            let mut sum = 0.0f32;
            let mut counted = 0usize;

            // See `max_pool_core`: the innermost kernel axis's in-bounds
            // range is a single `[lo, hi)`, computed once per output
            // position instead of per kernel element.
            let base_last = (o_pos[last] * geom.strides[last]) as i64 - geom.pad_head[last];
            let (lo, hi) = inner_dim_range(
                geom.kernel[last],
                geom.dilations[last],
                base_last,
                in_dims[last],
            );

            k_outer.fill(0);
            for ko in 0..kernel_outer {
                if ko > 0 {
                    odometer_step(&mut k_outer, &geom.kernel[..last]);
                }
                let Some(outer_flat) = window_step(
                    &o_pos[..last],
                    &k_outer,
                    &geom.strides[..last],
                    &geom.dilations[..last],
                    &geom.pad_head[..last],
                    &in_dims[..last],
                    &mut cur_outer,
                ) else {
                    continue;
                };
                let row = &x_ch[outer_flat * in_dims[last]..];
                for k_last in lo..hi {
                    let coord = (base_last + (k_last * geom.dilations[last]) as i64) as usize;
                    sum += row[coord];
                    counted += 1;
                }
            }

            if counted == 0 {
                y_ch[o] = 0.0;
                continue;
            }
            if count_include_pad {
                let mut clipped_total: i64 = 1;
                for d in 0..rank {
                    let start = (o_pos[d] * geom.strides[d]) as i64 - geom.pad_head[d];
                    let mut end = start + (geom.kernel[d] * geom.dilations[d]) as i64;
                    let tail_bound = in_dims[d] as i64 + geom.pad_tail[d] as i64;
                    end = end.min(tail_bound);
                    let count = if end > start {
                        1 + (end - start - 1) / geom.dilations[d] as i64
                    } else {
                        0
                    };
                    clipped_total *= count;
                }
                y_ch[o] = sum / clipped_total as f32;
            } else {
                y_ch[o] = sum / counted as f32;
            }
        }
    }
}

/// `Pool<float, AveragePool>::Compute` / `AveragePoolV19::Compute`
/// (`pool.cc`): F32 only, always via the reference-style loop above
/// (which is correct for every `ceil_mode`/`count_include_pad` combination,
/// not just the one ORT routes off its MLAS fast path for).
pub(crate) fn average_pool(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let Tensor::F32(xa) = x else {
        return Err(TurbonnxError::Type(format!(
            "AveragePool only supports F32, got {:?}",
            x.dtype()
        )));
    };
    if xa.ndim() < 3 {
        return Err(TurbonnxError::Shape(format!(
            "AveragePool: input rank must be >= 3, got {}",
            xa.ndim()
        )));
    }
    let ceil_mode = node.attr_i("ceil_mode").unwrap_or(0) != 0;
    let count_include_pad = node.attr_i("count_include_pad").unwrap_or(0) != 0;

    let shape = xa.shape().to_vec();
    let (n, c) = (shape[0], shape[1]);
    let in_dims = shape[2..].to_vec();
    let geom = resolve_pool_geometry("AveragePool", node, &in_dims, ceil_mode)?;
    check_pool_output_size("AveragePool", n, c, &geom.out_dims)?;
    let total_channels = checked_product("AveragePool", &[n, c])?;
    let in_spatial = checked_product("AveragePool", &in_dims)?;
    let out_spatial = checked_product("AveragePool", &geom.out_dims)?;

    let x_cow = xa.as_standard_layout();
    let x_data = x_cow.as_slice().expect("standard layout is contiguous");
    let y_len = checked_product("AveragePool", &[total_channels, out_spatial])?;
    let mut y = try_filled_vec("AveragePool", y_len, 0.0f32)?;
    average_pool_core(
        x_data,
        &mut y,
        total_channels,
        in_spatial,
        &in_dims,
        &geom,
        count_include_pad,
    );

    let mut out_shape = vec![n, c];
    out_shape.extend_from_slice(&geom.out_dims);
    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&out_shape), y).expect("length matches shape"),
    )])
}
