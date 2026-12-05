// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/nn/pool.cc,
// onnxruntime/core/providers/cpu/nn/pool_functors.h. Copyright (c) Microsoft
// Corporation. Licensed under the MIT License.

//! MaxPool and AveragePool: direct N-d loops (no MLAS fast path). Both
//! are F32; MaxPool also takes I8/U8 (its vendored node tests use uint8,
//! and ORT's own kernel enables int8 too from opset 12).

use ndarray::{ArrayD, IxDyn};

use super::geometry::{
    PoolGeometry, check_pool_input_size, checked_product, column_major_flat_signed,
    resolve_pool_geometry, row_major_flat_signed, shape_overflow, try_filled_vec,
};
use super::im2col::{axis_coord, inner_dim_range, odometer_step, window_step};
use crate::error::{Result, TurbonnxError};
use crate::ops::Node;
use crate::tensor::Tensor;

/// What `max_pool_core`'s "MLAS path" (see its doc) needs per element
/// type: a seed for its max-fold, whether a value is NaN, and whether it
/// is `-0`. Only `f32` can be NaN or `-0`; `i8`/`u8` get a seed of their
/// own minimum and never take either branch, so the fold is an ordinary
/// max for them.
trait PoolElement: Copy + PartialOrd {
    fn mlas_seed() -> Self;
    fn is_nan(self) -> bool;
    fn nan() -> Self;
    fn is_neg_zero(self) -> bool;
}

impl PoolElement for f32 {
    fn mlas_seed() -> Self {
        f32::NEG_INFINITY
    }
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
    fn nan() -> Self {
        f32::NAN
    }
    fn is_neg_zero(self) -> bool {
        self == 0.0 && self.is_sign_negative()
    }
}

impl PoolElement for i8 {
    fn mlas_seed() -> Self {
        i8::MIN
    }
    fn is_nan(self) -> bool {
        false
    }
    fn nan() -> Self {
        0
    }
    fn is_neg_zero(self) -> bool {
        false
    }
}

impl PoolElement for u8 {
    fn mlas_seed() -> Self {
        u8::MIN
    }
    fn is_nan(self) -> bool {
        false
    }
    fn nan() -> Self {
        0
    }
    fn is_neg_zero(self) -> bool {
        false
    }
}

/// IEEE 754-2019 `maximum`: NaN propagates regardless of which operand it
/// is in, unlike `std::max`/`PartialOrd::max`, where a NaN comparison is
/// always `false` and the *first* operand silently wins; and `-0` orders
/// below `+0`, so two zeros of different sign give `+0` whichever comes
/// first. This is the `ponytail:` MLAS-path rule below; see
/// `max_pool_core`'s doc.
fn nan_propagating_max<T: PoolElement>(a: T, b: T) -> T {
    if a.is_nan() || b.is_nan() {
        T::nan()
    } else if b > a || (b == a && a.is_neg_zero()) {
        b
    } else {
        a
    }
}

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
fn max_pool_core<T: PoolElement>(
    x: &[T],
    y: &mut [T],
    mut indices: Option<&mut [i64]>,
    total_channels: usize,
    in_spatial: usize,
    in_dims: &[usize],
    geom: &PoolGeometry,
    storage_order: i64,
    declares_one_output: bool,
) -> Result<()> {
    let rank = in_dims.len();
    let last = rank - 1;
    let out_spatial = checked_product("MaxPool", &geom.out_dims)?;
    let kernel_outer = checked_product("MaxPool", &geom.kernel[..last])?;

    let mut o_pos = vec![0usize; rank];
    let mut k_outer = vec![0usize; last];
    let mut cur_outer = vec![0usize; last];
    let mut best_pos = vec![-1i64; rank];

    // ORT takes two different code paths depending on the node, not on
    // whether `Indices` was actually requested (`MaxPoolV8::ComputeImpl`,
    // `pool.cc:297-299`): when the node *declares* exactly one output
    // (an empty-named, unused 2nd output slot still counts as declaring
    // two), `storage_order == 0`, and there's no dilation, it routes to
    // MLAS (`pooling.cpp`); otherwise it falls back to a manual
    // first-wins scan (`MaxPool{1,2,3}DTask`, `pool_functors.h`) where a
    // NaN, once selected as the first in-bounds value, is never beaten by
    // anything later (`v > bv` is false against a NaN `bv`), so it stays
    // the winner -- this scan path matches ORT exactly, and is unchanged
    // here.
    //
    // ponytail: the MLAS path itself has no single rule to port -- which
    // of MLAS's several pooling kernels (global, 2-D/3-D vector, 1-D
    // sliding, generic) ORT's own kernel-selection logic picks depends on
    // the shape, and its NaN and signed-zero behaviour then also depends
    // on the CPU's SIMD max (arm64 propagates NaN, x86 drops it). Below
    // uses ONE fixed, CPU-independent rule instead: IEEE 754-2019
    // `maximum` (NaN propagates, `-0 < +0`, seeded at `-inf`, padding
    // never counted). On arm64 that matches ORT's global kernel for a
    // window of 4+ elements and its 2-D vector kernel at stride 2, the
    // shapes the pinned tests in tests/ops_conv.rs cover. Known
    // divergences from ORT 1.32.0 on arm64, none of them pinned:
    // - 1-D `[NaN, 1]`, k=2: ORT gives 1 (a global window under 4
    //   elements keeps the first value, so `[-0, +0]` gives `-0` too).
    // - 6x6 arange with `x[0] = NaN`, k=2 s=3: ORT's generic kernel
    //   gives `[7, 10, 25, 28]`.
    // - 3x3 with a centre NaN, k=2 s=1: ORT gives `[3, 5, NaN, NaN]`.
    // - all-`-inf` windows that overlap padding: ORT gives `-FLT_MAX`
    //   (its padding value) for some of them, we give `-inf`.
    // - signed zeros: ORT's 2-D vector kernel at stride 1 (e.g. 3x3 k=2)
    //   and its generic kernel (e.g. 1-D k=2 s=2, 6x6 k=2 s=3) can return
    //   `-0` for a window that holds a `+0`, giving mixed signs where
    //   this rule gives `+0`.
    // Upgrade path for M2: port the MLAS pool kernels per CPU, with
    // MLAS's own kernel dispatch, so NaN and signed-zero results then
    // follow each CPU the way ORT does.
    let use_mlas_fold =
        declares_one_output && storage_order == 0 && !geom.dilations.iter().any(|&d| d > 1);

    for ch in 0..total_channels {
        // Bounded: `(ch + 1) * in_spatial <= x.len()` and `(ch + 1) *
        // out_spatial <= y.len()`, both real buffers the caller sized.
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
            let base_last = axis_coord(o_pos[last], geom.strides[last], 0, 0, geom.pad_head[last]);
            let (lo, hi) = inner_dim_range(
                geom.kernel[last],
                geom.dilations[last],
                base_last,
                in_dims[last],
            );

            if use_mlas_fold {
                // Seeded at `-inf` (not `y_ch[o]`'s `lowest()` fill), so
                // an all-`-inf` window still folds to `-inf` rather than
                // whatever sentinel the element type's `MIN` happens to
                // be. Only committed to `y_ch[o]` if at least one
                // position was valid, the scan path's own convention.
                // On this path `found` is always true: there is no
                // dilation, every pad is smaller than the kernel, and a
                // `ceil_mode` window starts inside `in + pad_head`, so
                // every window overlaps the input (only dilation can
                // skip it entirely, see the doc above).
                let mut acc = T::mlas_seed();
                let mut found = false;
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
                    // Bounded: `outer_flat < product(in_dims[..last])`.
                    let row = &x_ch[outer_flat * in_dims[last]..];
                    for k_last in lo..hi {
                        // Bounded: `k_last` in `[lo, hi)` means `0 <= coord
                        // < in_dims[last]` (`inner_dim_range`'s contract).
                        let coord = (base_last + (k_last * geom.dilations[last]) as i64) as usize;
                        acc = nan_propagating_max(acc, row[coord]);
                        found = true;
                    }
                }
                if found {
                    y_ch[o] = acc;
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
                // Bounded: `outer_flat < product(in_dims[..last])`.
                let row = &x_ch[outer_flat * in_dims[last]..];
                for k_last in lo..hi {
                    // Bounded, as in the fold above.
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
                }
                .ok_or_else(|| shape_overflow("MaxPool"))?;
                // Bounded: `ch * in_spatial < x.len()`, and `spatial_idx <
                // in_spatial`, so a positive sum stays `< x.len()`; a
                // negative `spatial_idx` can't overflow a non-negative sum.
                idx[ch * out_spatial + o] = ch as i64 * in_spatial as i64 + spatial_idx;
            }
        }
    }
    Ok(())
}

/// `MaxPoolV8::ComputeImpl` (`pool.cc`): F32/I8/U8 (ORT's own
/// `EnabledMaxPool*DataTypes`), with the optional second `Indices` output
/// produced only when the node actually declares a *real* second output
/// name -- `output.len() > 1` alone is also true for an explicitly
/// skipped optional output (an empty name in that slot), which must not
/// trigger computing `Indices`. Note this is a *different* question from
/// `max_pool_core`'s MLAS-path gate just above, which cares whether the
/// node declares a second output slot at all (even an empty-named one).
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
    // Whether `Indices` has a real name, not just whether it's declared
    // -- a node can declare 2 outputs with the 2nd left empty, which
    // still routes to the "functor" path (see `max_pool_core`'s doc).
    let declares_one_output = node.proto.output.len() == 1;

    macro_rules! run {
        ($Variant:ident, $T:ty) => {{
            let Tensor::$Variant(xa) = x else {
                unreachable!("dtype already matched below")
            };
            let shape = xa.shape().to_vec();
            let (n, c) = (shape[0], shape[1]);
            let in_dims = shape[2..].to_vec();
            check_pool_input_size("MaxPool", n, xa.len())?;
            let geom = resolve_pool_geometry("MaxPool", node, &in_dims, ceil_mode)?;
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
                declares_one_output,
            )?;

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
) -> Result<()> {
    let rank = in_dims.len();
    let last = rank - 1;
    let out_spatial = checked_product("AveragePool", &geom.out_dims)?;
    let kernel_outer = checked_product("AveragePool", &geom.kernel[..last])?;

    let mut o_pos = vec![0usize; rank];
    let mut k_outer = vec![0usize; last];
    let mut cur_outer = vec![0usize; last];

    for ch in 0..total_channels {
        // Bounded: `(ch + 1) * in_spatial <= x.len()` and `(ch + 1) *
        // out_spatial <= y.len()`, both real buffers the caller sized.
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
            let base_last = axis_coord(o_pos[last], geom.strides[last], 0, 0, geom.pad_head[last]);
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
                // Bounded: `outer_flat < product(in_dims[..last])`.
                let row = &x_ch[outer_flat * in_dims[last]..];
                for k_last in lo..hi {
                    // Bounded: `k_last` in `[lo, hi)` means `0 <= coord <
                    // in_dims[last]` (`inner_dim_range`'s contract).
                    let coord = (base_last + (k_last * geom.dilations[last]) as i64) as usize;
                    sum += row[coord];
                    // Bounded: one step per loop iteration.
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
                    let start = axis_coord(o_pos[d], geom.strides[d], 0, 0, geom.pad_head[d]);
                    // Same overflow risk as `axis_coord`: `kernel[d]` is a
                    // real, small dim, but `dilations[d]` can be huge.
                    let extent = i64::try_from(geom.kernel[d].saturating_mul(geom.dilations[d]))
                        .unwrap_or(i64::MAX);
                    let mut end = start.saturating_add(extent);
                    // Bounded: `pool_output_size` already computed `in +
                    // pad_head + pad_tail` checked, with both pads >= 0.
                    let tail_bound = in_dims[d] as i64 + geom.pad_tail[d] as i64;
                    end = end.min(tail_bound);
                    // Bounded: `start >= -pad_head` and `end <= in +
                    // pad_tail`, so `end - start` fits the same checked sum.
                    let count = if end > start {
                        1 + (end - start - 1) / geom.dilations[d] as i64
                    } else {
                        0
                    };
                    // Each `count` is at most `kernel[d]`, but their
                    // product across axes can still pass `i64::MAX`.
                    clipped_total = clipped_total
                        .checked_mul(count)
                        .ok_or_else(|| shape_overflow("AveragePool"))?;
                }
                y_ch[o] = sum / clipped_total as f32;
            } else {
                y_ch[o] = sum / counted as f32;
            }
        }
    }
    Ok(())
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
    check_pool_input_size("AveragePool", n, xa.len())?;
    let geom = resolve_pool_geometry("AveragePool", node, &in_dims, ceil_mode)?;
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
    )?;

    let mut out_shape = vec![n, c];
    out_shape.extend_from_slice(&geom.out_dims);
    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&out_shape), y).expect("length matches shape"),
    )])
}
