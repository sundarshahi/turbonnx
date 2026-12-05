// Ported from onnxruntime v1.32.0
// onnxruntime/core/providers/cpu/reduction/reduction_ops.{cc,h},
// onnxruntime/core/providers/cpu/nn/pool.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Reductions (ReduceSum, ReduceMean, ReduceMax) and GlobalAveragePool.
//! Softmax lives in `softmax.rs`, LayerNormalization/BatchNormalization in
//! `layer_norm.rs`, TopK in `topk.rs`.

use ndarray::{ArrayD, Axis, IxDyn, indices};

use super::{Node, norm_axis};
use crate::error::{Result, TurbonnxError};
use crate::tensor::Tensor;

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
///
/// Takes `x` by value: a caller that already owns the array it wants
/// reduced (e.g. one produced by its own `mapv` conversion) passes it
/// straight through instead of paying for a second copy here.
fn reduce_core<T: Clone>(
    x: ArrayD<T>,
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
    let mut acc: ArrayD<T> = x;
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
// ponytail: one index_axis_move view per output position (O(outputs) view
// setup), not a vectorized fold; permute the reduced axes to the end and
// fold contiguous lanes if ReduceMax over several axes on large tensors
// ever gets hot.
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
        ($xa:expr, $Variant:ident, $T:ty) => {{
            let xa = $xa;
            match &axes_spec {
                None => Tensor::$Variant(xa.clone()),
                Some(axes) if xa.is_empty() => {
                    let shape = empty_reduce_output_shape(xa.shape(), axes, keepdims);
                    Tensor::$Variant(ArrayD::from_elem(IxDyn(&shape), 0.0 as $T))
                }
                Some(axes) => Tensor::$Variant(reduce_core(
                    xa.to_owned(),
                    axes,
                    keepdims,
                    || 0.0 as $T,
                    |a: $T, b: $T| a + b,
                    |a: $T, count: usize| if is_mean { a / count as $T } else { a },
                )),
            }
        }};
    }

    // ORT's integer aggregators sum in f64 and convert back saturating, so
    // an overflowing sum clamps to the type's range instead of wrapping.
    // Rust's `f64 as` cast truncates toward zero and saturates exactly like
    // ORT's `>= max` / `<= min` checks followed by `static_cast<T>`.
    // ponytail: plain f64 sum, exact while partial sums stay under 2^53; ORT
    // adds Kahan compensation for int64 on some reduce paths, which only
    // differs past that, so port it if such sums ever matter.
    macro_rules! int_arm {
        ($xa:expr, $Variant:ident, $T:ty) => {{
            let xa = $xa;
            match &axes_spec {
                None => Tensor::$Variant(xa.clone()),
                Some(axes) if xa.is_empty() => {
                    let shape = empty_reduce_output_shape(xa.shape(), axes, keepdims);
                    Tensor::$Variant(ArrayD::from_elem(IxDyn(&shape), 0))
                }
                Some(axes) => {
                    // `mapv` already allocates a fresh owned f64 array, so
                    // passing it straight through (rather than `&...`) is
                    // the only copy of `xa`'s data this path makes.
                    let sums = reduce_core(
                        xa.mapv(|v| v as f64),
                        axes,
                        keepdims,
                        || 0.0,
                        |a, b| a + b,
                        |a, count| if is_mean { a / count as f64 } else { a },
                    );
                    Tensor::$Variant(sums.mapv(|v| v as $T))
                }
            }
        }};
    }

    let out = match x {
        Tensor::F32(xa) => arm!(xa, F32, f32),
        Tensor::F64(xa) => arm!(xa, F64, f64),
        Tensor::I64(xa) => int_arm!(xa, I64, i64),
        Tensor::I32(xa) => int_arm!(xa, I32, i32),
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
        ($xa:expr, $Variant:ident, $T:ty) => {{
            let xa = $xa;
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
        Tensor::F32(xa) => float_arm!(xa, F32, f32),
        Tensor::F64(xa) => float_arm!(xa, F64, f64),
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
        ($xa:expr, $Variant:ident, $T:ty) => {{
            let xa = $xa;
            if xa.is_empty() {
                let shape = empty_reduce_output_shape(xa.shape(), &axes, true);
                Tensor::$Variant(ArrayD::from_elem(IxDyn(&shape), 0.0 as $T))
            } else {
                Tensor::$Variant(reduce_core(
                    xa.to_owned(),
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
        Tensor::F32(xa) => arm!(xa, F32, f32),
        Tensor::F64(xa) => arm!(xa, F64, f64),
        other => {
            return Err(TurbonnxError::Type(format!(
                "GlobalAveragePool does not support {:?}",
                other.dtype()
            )));
        }
    };
    Ok(vec![out])
}
