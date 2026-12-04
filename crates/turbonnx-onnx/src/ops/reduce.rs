// Ported from onnxruntime v1.32.0
// onnxruntime/core/providers/cpu/reduction/reduction_ops.{cc,h},
// onnxruntime/core/providers/cpu/math/{softmax.cc,softmax_shared.cc,top_k.cc},
// onnxruntime/core/providers/cpu/nn/{layer_norm_impl.cc,batch_norm.h,batch_norm_helper.h,pool.cc}.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Reductions (ReduceSum, ReduceMean, ReduceMax), Softmax, LayerNormalization,
//! BatchNormalization, GlobalAveragePool and TopK.

use std::cmp::Ordering;

use ndarray::{ArrayD, Axis, IxDyn, indices};

use super::{Node, norm_axis};
use crate::error::{Result, TurbonnxError};
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// Shared helpers: row-major strides and per-axis "row" base offsets, used by
// Softmax (opset >= 13, arbitrary axis position) and TopK. `ArrayD::iter()`
// always yields elements in shape-order regardless of the array's actual
// memory layout, so every helper below works from a plain `Vec<T>` flattened
// via `.iter().cloned().collect()` and never needs `as_standard_layout`.

/// Standard (C-order) strides for `shape`.
fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// The flat offset of index 0 along `axis`, for every combination of indices
/// in the other dimensions of `shape` (using `strides`, which may belong to a
/// differently-shaped-at-`axis` array -- see `top_k_generic`, which zips this
/// against a second call sharing the same non-`axis` dims).
fn base_offsets(shape: &[usize], strides: &[usize], axis: usize) -> Vec<usize> {
    let mut offsets = vec![0usize];
    for (d, &dim) in shape.iter().enumerate() {
        if d == axis {
            continue;
        }
        let stride = strides[d];
        let mut next = Vec::with_capacity(offsets.len() * dim);
        for &base in &offsets {
            for i in 0..dim {
                next.push(base + i * stride);
            }
        }
        offsets = next;
    }
    offsets
}

// ---------------------------------------------------------------------------
// ReduceSum / ReduceMean / ReduceMax shared machinery.
//
// `None` from `resolve_reduce_axes` means `noop_with_empty_axes` fired: the
// caller must return the input unchanged. `Some(axes)` is always normalized,
// sorted and deduplicated (including the "reduce every axis" case, when no
// `axes` were given and noop doesn't apply).

fn resolve_reduce_axes(
    node: &Node,
    inputs: &[Option<&Tensor>],
    axes_as_input_since: i64,
    rank: usize,
) -> Result<Option<Vec<usize>>> {
    let axes_is_input = node.opset >= axes_as_input_since;
    let raw: Option<Vec<i64>> = if axes_is_input {
        match inputs.get(1).copied().flatten() {
            Some(t) => Some(t.as_i64_vec()?),
            None => None,
        }
    } else {
        node.attr_ints("axes")
    };

    match raw {
        Some(axes) if !axes.is_empty() => {
            let mut resolved: Vec<usize> = axes
                .iter()
                .map(|&a| norm_axis(a, rank))
                .collect::<Result<_>>()?;
            resolved.sort_unstable();
            resolved.dedup();
            Ok(Some(resolved))
        }
        _ => {
            let noop = axes_is_input && node.attr_i("noop_with_empty_axes").unwrap_or(0) != 0;
            if noop {
                Ok(None)
            } else {
                Ok(Some((0..rank).collect()))
            }
        }
    }
}

/// The output shape when the whole input is empty (`x.is_empty()`): reduced
/// axes become size 1 (dropped if `!keepdims`), every other axis keeps its
/// original size (which may itself be 0) -- per
/// `check_and_reduce_empty_set_input`.
fn empty_reduce_output_shape(orig_shape: &[usize], axes: &[usize], keepdims: bool) -> Vec<usize> {
    orig_shape
        .iter()
        .enumerate()
        .filter_map(|(i, &d)| {
            if axes.contains(&i) {
                keepdims.then_some(1)
            } else {
                Some(d)
            }
        })
        .collect()
}

/// Folds `x` over `axes` (fresh `identity()` per axis, combined via `fold`),
/// then applies `finalize` elementwise (count = the product of the reduced
/// axes' original sizes), then reinserts size-1 axes if `keepdims`. Assumes
/// `x` is non-empty -- callers handle the empty-input case themselves via
/// `empty_reduce_output_shape`.
fn reduce_core<T: Clone>(
    x: &ArrayD<T>,
    axes: &[usize],
    keepdims: bool,
    identity: impl Fn() -> T,
    fold: impl Fn(T, T) -> T,
    finalize: impl Fn(T, usize) -> T,
) -> ArrayD<T> {
    let orig_shape = x.shape().to_vec();
    let count: usize = axes.iter().map(|&a| orig_shape[a]).product();

    let mut desc = axes.to_vec();
    desc.sort_unstable_by(|a, b| b.cmp(a));
    let mut acc: ArrayD<T> = x.to_owned();
    for &a in &desc {
        acc = acc.fold_axis(Axis(a), identity(), |acc_v, v| {
            fold(acc_v.clone(), v.clone())
        });
    }

    let mut acc = acc.mapv(|v| finalize(v, count));
    let mut asc = axes.to_vec();
    asc.sort_unstable();
    if keepdims {
        for &a in &asc {
            acc = acc.insert_axis(Axis(a));
        }
    }
    acc
}

/// `ReduceMax`'s own fold, matching ORT's `ReduceAggregatorMax` exactly
/// (`reduction_ops.h`): seeded with its own first element (not a
/// `-inf`/lowest identity) and then updated with
/// `if v > acc { v } else { acc }`. This -- not a commutative `max` -- is
/// why a NaN *first* element makes the whole reduced group NaN (comparing
/// anything to the NaN accumulator is always false, so it never updates
/// away), while a NaN *elsewhere* is silently dropped (`NaN > acc` is also
/// always false).
///
/// With several reduced axes, "first" must be the single element at
/// reduced-indices-all-zero for the whole group at once (ORT's
/// `NoTransposePrepareForReduce` builds one flat projection over every
/// reduced axis together and seeds from its first entry, which is always
/// index 0 in that projection) -- not a per-axis re-seed from a nested
/// nested fold, which would seed on a different, intermediate element
/// whenever a NaN sits at a non-outermost axis's own index-0 position.
/// Fixing the non-reduced axes and taking a view over just the reduced
/// axes (in their original relative order) gives exactly that flat
/// projection: its `.iter()` -- row-major over the view's own axes --
/// visits reduced-indices-all-zero first and increments the
/// original-order-last reduced axis fastest, matching ORT's own
/// cumulative-shape flattening.
///
/// Assumes `x` is non-empty: callers handle the empty-input case
/// themselves via `empty_reduce_output_shape` -- that's ORT's separate
/// `fill_for_empty_set` pre-check, run before this aggregation ever starts.
fn reduce_max_core<T: Clone + PartialOrd>(
    x: &ArrayD<T>,
    axes: &[usize],
    keepdims: bool,
) -> ArrayD<T> {
    let rank = x.ndim();
    let out_shape: Vec<usize> = x
        .shape()
        .iter()
        .enumerate()
        .filter(|(i, _)| !axes.contains(i))
        .map(|(_, &d)| d)
        .collect();
    let non_reduced: Vec<usize> = (0..rank).filter(|i| !axes.contains(i)).collect();
    // Removing axes in descending original-index order never shifts the
    // position of an axis with a smaller original index, so this can be
    // computed once outside the loop below.
    let mut non_reduced_desc = non_reduced.clone();
    non_reduced_desc.sort_unstable_by(|a, b| b.cmp(a));

    let mut out_data: Vec<T> = Vec::with_capacity(out_shape.iter().product());
    let mut full_idx = vec![0usize; rank];
    for out_idx in indices(IxDyn(&out_shape)) {
        for (pos, &ax) in non_reduced.iter().enumerate() {
            full_idx[ax] = out_idx[pos];
        }
        let mut group = x.view();
        for &ax in &non_reduced_desc {
            group = group.index_axis_move(Axis(ax), full_idx[ax]);
        }
        let mut it = group.iter();
        let mut acc = it
            .next()
            .expect("each reduced group has >= 1 element -- x is non-empty")
            .clone();
        for v in it {
            if *v > acc {
                acc = v.clone();
            }
        }
        out_data.push(acc);
    }

    let mut acc = ArrayD::from_shape_vec(IxDyn(&out_shape), out_data)
        .expect("out_data has exactly out_shape's element count");
    if keepdims {
        let mut asc = axes.to_vec();
        asc.sort_unstable();
        for &a in &asc {
            acc = acc.insert_axis(Axis(a));
        }
    }
    acc
}

fn reduce_sum_or_mean(
    node: &Node,
    inputs: &[Option<&Tensor>],
    is_mean: bool,
) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let rank = x.shape().len();
    let axes_as_input_since = if is_mean { 18 } else { 13 };
    let axes_spec = resolve_reduce_axes(node, inputs, axes_as_input_since, rank)?;
    let keepdims = node.attr_i("keepdims").unwrap_or(1) != 0;
    let op_name = if is_mean { "ReduceMean" } else { "ReduceSum" };

    macro_rules! arm {
        ($Variant:ident, $T:ty) => {{
            let Tensor::$Variant(xa) = x else {
                unreachable!("dtype already matched below")
            };
            match &axes_spec {
                None => Tensor::$Variant(xa.clone()),
                Some(axes) if xa.is_empty() => {
                    let shape = empty_reduce_output_shape(xa.shape(), axes, keepdims);
                    Tensor::$Variant(ArrayD::from_elem(IxDyn(&shape), 0.0 as $T))
                }
                Some(axes) => Tensor::$Variant(reduce_core(
                    xa,
                    axes,
                    keepdims,
                    || 0.0 as $T,
                    |a: $T, b: $T| a + b,
                    |a: $T, count: usize| if is_mean { a / count as $T } else { a },
                )),
            }
        }};
    }

    let out = match x {
        Tensor::F32(_) => arm!(F32, f32),
        Tensor::F64(_) => arm!(F64, f64),
        other => {
            return Err(TurbonnxError::Type(format!(
                "{op_name} does not support {:?}",
                other.dtype()
            )));
        }
    };
    Ok(vec![out])
}

pub(crate) fn reduce_sum(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    reduce_sum_or_mean(node, inputs, false)
}

pub(crate) fn reduce_mean(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    reduce_sum_or_mean(node, inputs, true)
}

pub(crate) fn reduce_max(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let rank = x.shape().len();
    let axes_spec = resolve_reduce_axes(node, inputs, 18, rank)?;
    let keepdims = node.attr_i("keepdims").unwrap_or(1) != 0;

    macro_rules! float_arm {
        ($Variant:ident, $T:ty) => {{
            let Tensor::$Variant(xa) = x else {
                unreachable!("dtype already matched below")
            };
            match &axes_spec {
                None => Tensor::$Variant(xa.clone()),
                Some(axes) if xa.is_empty() => {
                    let shape = empty_reduce_output_shape(xa.shape(), axes, keepdims);
                    Tensor::$Variant(ArrayD::from_elem(IxDyn(&shape), <$T>::NEG_INFINITY))
                }
                Some(axes) => Tensor::$Variant(reduce_max_core(xa, axes, keepdims)),
            }
        }};
    }

    let out = match x {
        Tensor::F32(_) => float_arm!(F32, f32),
        Tensor::F64(_) => float_arm!(F64, f64),
        Tensor::Bool(xa) => match &axes_spec {
            None => Tensor::Bool(xa.clone()),
            Some(axes) if xa.is_empty() => {
                // ORT's own CPU kernel throws here (`fill_for_empty_set` is
                // `ORT_NOT_IMPLEMENTED` for bool), but the vendored
                // `test_reduce_max_empty_set_bool` fixture expects a plain
                // `false` fill (the ONNX reference implementation's answer,
                // not ORT's) -- ruling: follow the vendored test.
                let shape = empty_reduce_output_shape(xa.shape(), axes, keepdims);
                Tensor::Bool(ArrayD::from_elem(IxDyn(&shape), false))
            }
            Some(axes) => Tensor::Bool(reduce_max_core(xa, axes, keepdims)),
        },
        other => {
            return Err(TurbonnxError::Type(format!(
                "ReduceMax does not support {:?}",
                other.dtype()
            )));
        }
    };
    Ok(vec![out])
}

// ---------------------------------------------------------------------------
// GlobalAveragePool: ReduceMean over every spatial dim (2..rank), keepdims
// always on. `global_pooling` in `pool.cc` sets the kernel to the full
// spatial extent with no padding, which collapses to exactly this.

pub(crate) fn global_average_pool(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let rank = x.shape().len();
    if rank < 3 {
        return Err(TurbonnxError::Model(format!(
            "GlobalAveragePool: input rank must be >= 3, got {rank}"
        )));
    }
    let axes: Vec<usize> = (2..rank).collect();

    macro_rules! arm {
        ($Variant:ident, $T:ty) => {{
            let Tensor::$Variant(xa) = x else {
                unreachable!("dtype already matched below")
            };
            if xa.is_empty() {
                let shape = empty_reduce_output_shape(xa.shape(), &axes, true);
                Tensor::$Variant(ArrayD::from_elem(IxDyn(&shape), 0.0 as $T))
            } else {
                Tensor::$Variant(reduce_core(
                    xa,
                    &axes,
                    true,
                    || 0.0 as $T,
                    |a: $T, b: $T| a + b,
                    |a: $T, count: usize| a / count as $T,
                ))
            }
        }};
    }

    let out = match x {
        Tensor::F32(_) => arm!(F32, f32),
        Tensor::F64(_) => arm!(F64, f64),
        other => {
            return Err(TurbonnxError::Type(format!(
                "GlobalAveragePool does not support {:?}",
                other.dtype()
            )));
        }
    };
    Ok(vec![out])
}

// ---------------------------------------------------------------------------
// Softmax: opset < 13 coerces the input to 2D (`[prod(dims[..axis]),
// prod(dims[axis..])]`) and softmaxes each row; opset >= 13 softmaxes only
// over `axis` itself, independently for every combination of the other
// axes (`softmax.cc`'s "transpose axis to the end" plan, done here via
// strided gather/scatter instead of an actual transpose).

macro_rules! softmax_row_fn {
    ($name:ident, $T:ty) => {
        fn $name(row: &mut [$T]) {
            let max = row
                .iter()
                .copied()
                .fold(<$T>::NEG_INFINITY, |a, b| if b > a { b } else { a });
            let mut sum: $T = 0.0;
            for v in row.iter_mut() {
                *v = (*v - max).exp();
                sum += *v;
            }
            for v in row.iter_mut() {
                *v /= sum;
            }
        }
    };
}
softmax_row_fn!(softmax_row_f32, f32);
softmax_row_fn!(softmax_row_f64, f64);

pub(crate) fn softmax(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let rank = x.shape().len();
    let default_axis = if node.opset < 13 { 1 } else { -1 };
    let axis = norm_axis(node.attr_i("axis").unwrap_or(default_axis), rank)?;

    macro_rules! arm {
        ($Variant:ident, $T:ty, $row_fn:ident) => {{
            let Tensor::$Variant(xa) = x else {
                unreachable!("dtype already matched below")
            };
            if xa.is_empty() {
                Tensor::$Variant(xa.clone())
            } else if node.opset < 13 {
                let d: usize = xa.shape()[axis..].iter().product();
                let mut flat: Vec<$T> = xa.iter().cloned().collect();
                if d > 0 {
                    for row in flat.chunks_mut(d) {
                        $row_fn(row);
                    }
                }
                Tensor::$Variant(
                    ArrayD::from_shape_vec(IxDyn(xa.shape()), flat).expect("length matches shape"),
                )
            } else {
                let shape = xa.shape().to_vec();
                let strides = row_major_strides(&shape);
                let axis_dim = shape[axis];
                let axis_stride = strides[axis];
                let bases = base_offsets(&shape, &strides, axis);
                let mut flat: Vec<$T> = xa.iter().cloned().collect();
                let mut row = vec![0.0 as $T; axis_dim];
                for &base in &bases {
                    for (i, slot) in row.iter_mut().enumerate() {
                        *slot = flat[base + i * axis_stride];
                    }
                    $row_fn(&mut row);
                    for (i, &v) in row.iter().enumerate() {
                        flat[base + i * axis_stride] = v;
                    }
                }
                Tensor::$Variant(
                    ArrayD::from_shape_vec(IxDyn(&shape), flat).expect("length matches shape"),
                )
            }
        }};
    }

    let out = match x {
        Tensor::F32(_) => arm!(F32, f32, softmax_row_f32),
        Tensor::F64(_) => arm!(F64, f64, softmax_row_f64),
        other => {
            return Err(TurbonnxError::Type(format!(
                "Softmax does not support {:?}",
                other.dtype()
            )));
        }
    };
    Ok(vec![out])
}

// ---------------------------------------------------------------------------
// LayerNormalization: accumulates mean and mean-of-squares in f64 (per
// `ComputeJobGenericShared` in `layer_norm_impl.cc`), then
// `denom = sqrt(mean_sq - mean^2 + epsilon)` -- ORT's exact variance
// formula, not a two-pass or Welford recomputation. `scale`/`bias` must
// match the normalized dims exactly (no generic broadcasting): every
// vendored test, and every ordinary model, uses that shape.

pub(crate) fn layer_normalization(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let scale = Node::input(inputs, 1)?;
    let bias = inputs.get(2).copied().flatten();
    let rank = x.shape().len();
    let axis = norm_axis(node.attr_i("axis").unwrap_or(-1), rank)?;
    let epsilon = f64::from(node.attr_f("epsilon").unwrap_or(1e-5));

    let norm_shape = &x.shape()[axis..];
    if scale.shape() != norm_shape {
        return Err(TurbonnxError::Shape(format!(
            "LayerNormalization: 'scale' shape {:?} must equal the normalized dims {:?}",
            scale.shape(),
            norm_shape
        )));
    }
    if let Some(b) = bias
        && b.shape() != norm_shape
    {
        return Err(TurbonnxError::Shape(format!(
            "LayerNormalization: 'B' shape {:?} must equal the normalized dims {:?}",
            b.shape(),
            norm_shape
        )));
    }

    let stats_shape: Vec<usize> = x
        .shape()
        .iter()
        .enumerate()
        .map(|(i, &d)| if i < axis { d } else { 1 })
        .collect();
    let norm_size: usize = norm_shape.iter().product::<usize>().max(1);
    let n_out = node.proto.output.len();

    macro_rules! arm {
        ($Variant:ident, $T:ty) => {{
            let (Tensor::$Variant(xa), Tensor::$Variant(sa)) = (x, scale) else {
                return Err(TurbonnxError::Type(
                    "LayerNormalization: 'scale' dtype must match 'X'".to_string(),
                ));
            };
            let ba: Option<&ArrayD<$T>> = match bias {
                Some(Tensor::$Variant(b)) => Some(b),
                Some(other) => {
                    return Err(TurbonnxError::Type(format!(
                        "LayerNormalization: 'B' dtype must match 'X', got {:?}",
                        other.dtype()
                    )));
                }
                None => None,
            };

            let num_rows = xa.len() / norm_size;
            let x_flat: Vec<$T> = xa.iter().cloned().collect();
            let s_flat: Vec<$T> = sa.iter().cloned().collect();
            let b_flat: Option<Vec<$T>> = ba.map(|b| b.iter().cloned().collect());

            let mut y = vec![0.0 as $T; x_flat.len()];
            // ORT's `layer_norm.cc` registers `U` (Mean/InvStdDev's type) as
            // `float` for every registered `T` (float/double/float16/
            // bfloat16) -- these stay F32 regardless of X's own dtype.
            let mut means = vec![0.0f32; num_rows];
            let mut inv_std = vec![0.0f32; num_rows];

            for r in 0..num_rows {
                let row = &x_flat[r * norm_size..(r + 1) * norm_size];
                let mut mean = 0.0f64;
                let mut mean_sq = 0.0f64;
                for &v in row {
                    let xv = v as f64;
                    mean += xv;
                    mean_sq += xv * xv;
                }
                mean /= norm_size as f64;
                mean_sq /= norm_size as f64;
                let denom = (mean_sq - mean * mean + epsilon).sqrt();

                for i in 0..norm_size {
                    let xv = row[i] as f64;
                    let sv = s_flat[i] as f64;
                    let bv = b_flat.as_ref().map(|b| b[i] as f64).unwrap_or(0.0);
                    y[r * norm_size + i] = ((xv - mean) / denom * sv + bv) as $T;
                }
                means[r] = mean as f32;
                inv_std[r] = (1.0 / denom) as f32;
            }

            let y_t = Tensor::$Variant(
                ArrayD::from_shape_vec(IxDyn(xa.shape()), y).expect("length matches shape"),
            );
            let mean_t = Tensor::F32(
                ArrayD::from_shape_vec(IxDyn(&stats_shape), means).expect("length matches shape"),
            );
            let inv_t = Tensor::F32(
                ArrayD::from_shape_vec(IxDyn(&stats_shape), inv_std).expect("length matches shape"),
            );
            (y_t, mean_t, inv_t)
        }};
    }

    let (y, mean_out, inv_out) = match x {
        Tensor::F32(_) => arm!(F32, f32),
        Tensor::F64(_) => arm!(F64, f64),
        other => {
            return Err(TurbonnxError::Type(format!(
                "LayerNormalization does not support {:?}",
                other.dtype()
            )));
        }
    };

    let mut outputs = vec![y];
    if n_out > 1 {
        outputs.push(mean_out);
    }
    if n_out > 2 {
        outputs.push(inv_out);
    }
    Ok(outputs)
}

// ---------------------------------------------------------------------------
// BatchNormalization (spatial; `batch_norm.h`). Inference mode applies the
// given `mean`/`var` directly. Training mode (ruling: implement it, matching
// ORT's `batch_norm.h`) computes the batch's own (biased/population) mean
// and variance, normalizes with those, and also returns the momentum-blended
// running mean/var as outputs 1 and 2.

macro_rules! batch_norm_fn {
    ($name:ident, $T:ty) => {
        #[allow(clippy::too_many_arguments)]
        fn $name(
            xa: &ArrayD<$T>,
            scale: &ArrayD<$T>,
            bias: &ArrayD<$T>,
            mean: &ArrayD<$T>,
            var: &ArrayD<$T>,
            epsilon: $T,
            momentum: $T,
            training: bool,
            c: usize,
        ) -> (ArrayD<$T>, ArrayD<$T>, ArrayD<$T>) {
            let shape = xa.shape().to_vec();
            let n = shape[0];
            let sample_size: usize = if shape.len() > 2 {
                shape[2..].iter().product()
            } else {
                1
            };
            let x_flat: Vec<$T> = xa.iter().cloned().collect();
            let s_flat: Vec<$T> = scale.iter().cloned().collect();
            let b_flat: Vec<$T> = bias.iter().cloned().collect();
            let m_flat: Vec<$T> = mean.iter().cloned().collect();
            let v_flat: Vec<$T> = var.iter().cloned().collect();

            let (use_mean, use_var, running_mean, running_var) = if training {
                let count = (n * sample_size) as $T;
                let mut batch_mean = vec![0.0 as $T; c];
                for nn in 0..n {
                    for cc in 0..c {
                        let base = (nn * c + cc) * sample_size;
                        for s in 0..sample_size {
                            batch_mean[cc] += x_flat[base + s];
                        }
                    }
                }
                for v in batch_mean.iter_mut() {
                    *v /= count;
                }
                let mut batch_var = vec![0.0 as $T; c];
                for nn in 0..n {
                    for cc in 0..c {
                        let base = (nn * c + cc) * sample_size;
                        for s in 0..sample_size {
                            let d = x_flat[base + s] - batch_mean[cc];
                            batch_var[cc] += d * d;
                        }
                    }
                }
                for v in batch_var.iter_mut() {
                    *v /= count;
                }

                let running_mean: Vec<$T> = (0..c)
                    .map(|cc| m_flat[cc] * momentum + batch_mean[cc] * (1.0 as $T - momentum))
                    .collect();
                let running_var: Vec<$T> = (0..c)
                    .map(|cc| v_flat[cc] * momentum + batch_var[cc] * (1.0 as $T - momentum))
                    .collect();
                (batch_mean, batch_var, running_mean, running_var)
            } else {
                (
                    m_flat.clone(),
                    v_flat.clone(),
                    m_flat.clone(),
                    v_flat.clone(),
                )
            };

            let mut y = vec![0.0 as $T; x_flat.len()];
            for nn in 0..n {
                for cc in 0..c {
                    let base = (nn * c + cc) * sample_size;
                    let inv_std = 1.0 as $T / (use_var[cc] + epsilon).sqrt();
                    let new_scale = inv_std * s_flat[cc];
                    let new_bias = b_flat[cc] - use_mean[cc] * new_scale;
                    for s in 0..sample_size {
                        y[base + s] = x_flat[base + s] * new_scale + new_bias;
                    }
                }
            }

            (
                ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape"),
                ArrayD::from_shape_vec(IxDyn(&[c]), running_mean).expect("length matches c"),
                ArrayD::from_shape_vec(IxDyn(&[c]), running_var).expect("length matches c"),
            )
        }
    };
}
batch_norm_fn!(batch_norm_f32, f32);
batch_norm_fn!(batch_norm_f64, f64);

pub(crate) fn batch_normalization(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let scale = Node::input(inputs, 1)?;
    let bias = Node::input(inputs, 2)?;
    let mean = Node::input(inputs, 3)?;
    let var = Node::input(inputs, 4)?;

    let rank = x.shape().len();
    if rank < 1 {
        return Err(TurbonnxError::Model(
            "BatchNormalization: 'X' must have rank >= 1".to_string(),
        ));
    }
    let c = if rank > 1 { x.shape()[1] } else { 1 };
    for (name, t) in [("scale", scale), ("B", bias), ("mean", mean), ("var", var)] {
        if t.shape() != [c] {
            return Err(TurbonnxError::Shape(format!(
                "BatchNormalization: '{name}' shape {:?} must be [{c}]",
                t.shape()
            )));
        }
    }

    let epsilon = node.attr_f("epsilon").unwrap_or(1e-5);
    let momentum = node.attr_f("momentum").unwrap_or(0.9);
    let training = node.opset >= 14 && node.attr_i("training_mode").unwrap_or(0) != 0;
    let n_out = node.proto.output.len();

    macro_rules! arm {
        ($Variant:ident, $T:ty, $fn:ident) => {{
            let (
                Tensor::$Variant(xa),
                Tensor::$Variant(sa),
                Tensor::$Variant(ba),
                Tensor::$Variant(ma),
                Tensor::$Variant(va),
            ) = (x, scale, bias, mean, var)
            else {
                return Err(TurbonnxError::Type(
                    "BatchNormalization: 'X'/'scale'/'B'/'mean'/'var' must share one dtype"
                        .to_string(),
                ));
            };
            $fn(
                xa,
                sa,
                ba,
                ma,
                va,
                epsilon as $T,
                momentum as $T,
                training,
                c,
            )
        }};
    }

    let (y, running_mean, running_var) = match x {
        Tensor::F32(_) => {
            let (y, rm, rv) = arm!(F32, f32, batch_norm_f32);
            (Tensor::F32(y), Tensor::F32(rm), Tensor::F32(rv))
        }
        Tensor::F64(_) => {
            let (y, rm, rv) = arm!(F64, f64, batch_norm_f64);
            (Tensor::F64(y), Tensor::F64(rm), Tensor::F64(rv))
        }
        other => {
            return Err(TurbonnxError::Type(format!(
                "BatchNormalization does not support {:?}",
                other.dtype()
            )));
        }
    };

    let mut outputs = vec![y];
    if training && n_out > 1 {
        outputs.push(running_mean);
    }
    if training && n_out > 2 {
        outputs.push(running_var);
    }
    Ok(outputs)
}

// ---------------------------------------------------------------------------
// TopK (`top_k.cc`): `k` (and `largest`/`sorted`) select the top-k elements
// along `axis`. Ties keep the lower original index, matching
// `GreaterValueCmp`/`LesserValueCmp`'s "when values are equal, lhs wins if
// its index is lower" rule -- so this always sorts fully (not just
// `nth_element`s) and always applies that tie-break, regardless of the
// `sorted` attribute (whose only effect per spec is unobserved output order
// when false; no vendored test depends on an unsorted order).

trait TopKElem: Clone + Default {
    /// A total order with NaN (where applicable) as the unique maximum,
    /// matching `IsNaNValue`/`GreaterValueCmp` in `top_k.cc`.
    fn topk_cmp(&self, other: &Self) -> Ordering;
}

macro_rules! topk_elem_ord {
    ($t:ty) => {
        impl TopKElem for $t {
            fn topk_cmp(&self, other: &Self) -> Ordering {
                self.cmp(other)
            }
        }
    };
}
topk_elem_ord!(i64);
topk_elem_ord!(i32);
topk_elem_ord!(i8);
topk_elem_ord!(u8);

macro_rules! topk_elem_float {
    ($t:ty) => {
        impl TopKElem for $t {
            fn topk_cmp(&self, other: &Self) -> Ordering {
                match (self.is_nan(), other.is_nan()) {
                    (true, true) => Ordering::Equal,
                    (true, false) => Ordering::Greater,
                    (false, true) => Ordering::Less,
                    (false, false) => self.partial_cmp(other).expect("neither operand is NaN"),
                }
            }
        }
    };
}
topk_elem_float!(f32);
topk_elem_float!(f64);

fn top_k_generic<T: TopKElem>(
    xa: &ArrayD<T>,
    axis: usize,
    k: usize,
    largest: bool,
    out_shape: &[usize],
) -> (ArrayD<T>, ArrayD<i64>) {
    let in_shape = xa.shape().to_vec();
    let axis_dim = in_shape[axis];
    let in_strides = row_major_strides(&in_shape);
    let out_strides = row_major_strides(out_shape);
    let in_bases = base_offsets(&in_shape, &in_strides, axis);
    let out_bases = base_offsets(out_shape, &out_strides, axis);
    let in_axis_stride = in_strides[axis];
    let out_axis_stride = out_strides[axis];

    let flat: Vec<T> = xa.iter().cloned().collect();
    let total_out: usize = out_shape.iter().product();
    let mut values = vec![T::default(); total_out];
    let mut indices = vec![0i64; total_out];

    for (&in_base, &out_base) in in_bases.iter().zip(out_bases.iter()) {
        let mut pairs: Vec<(T, i64)> = (0..axis_dim)
            .map(|i| (flat[in_base + i * in_axis_stride].clone(), i as i64))
            .collect();
        pairs.sort_by(|a, b| {
            let primary = if largest {
                b.0.topk_cmp(&a.0)
            } else {
                a.0.topk_cmp(&b.0)
            };
            primary.then_with(|| a.1.cmp(&b.1))
        });
        for (j, (val, idx)) in pairs.into_iter().take(k).enumerate() {
            values[out_base + j * out_axis_stride] = val;
            indices[out_base + j * out_axis_stride] = idx;
        }
    }

    (
        ArrayD::from_shape_vec(IxDyn(out_shape), values).expect("length matches shape"),
        ArrayD::from_shape_vec(IxDyn(out_shape), indices).expect("length matches shape"),
    )
}

pub(crate) fn top_k(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let rank = x.shape().len();
    let axis = norm_axis(node.attr_i("axis").unwrap_or(-1), rank)?;
    let largest = node.attr_i("largest").unwrap_or(1) != 0;

    let k_vec = Node::input(inputs, 1)?.as_i64_vec()?;
    let k_raw = *k_vec.first().ok_or_else(|| {
        TurbonnxError::Model("TopK: 'K' must have exactly one element".to_string())
    })?;
    if k_raw < 0 {
        return Err(TurbonnxError::Model(
            "TopK: 'K' must not be negative".to_string(),
        ));
    }
    let axis_dim = x.shape()[axis];
    let k = k_raw as usize;
    if k > axis_dim {
        return Err(TurbonnxError::Model(format!(
            "TopK: k ({k}) must not be greater than the axis dimension ({axis_dim})"
        )));
    }

    let mut out_shape = x.shape().to_vec();
    out_shape[axis] = k;

    macro_rules! arm {
        ($Variant:ident, $T:ty) => {{
            let Tensor::$Variant(xa) = x else {
                unreachable!("dtype already matched below")
            };
            let (values, indices) = top_k_generic::<$T>(xa, axis, k, largest, &out_shape);
            (Tensor::$Variant(values), indices)
        }};
    }

    let (values, indices) = match x {
        Tensor::F32(_) => arm!(F32, f32),
        Tensor::F64(_) => arm!(F64, f64),
        Tensor::I64(_) => arm!(I64, i64),
        Tensor::I32(_) => arm!(I32, i32),
        Tensor::I8(_) => arm!(I8, i8),
        Tensor::U8(_) => arm!(U8, u8),
        // ONNX's TopK type constraint excludes bool.
        Tensor::Bool(_) => {
            return Err(TurbonnxError::Type(
                "TopK does not support Bool".to_string(),
            ));
        }
    };
    Ok(vec![values, Tensor::I64(indices)])
}
