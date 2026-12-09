// Ported from onnxruntime v1.32.0
// onnxruntime/core/providers/cpu/reduction/reduction_ops.{cc,h},
// onnxruntime/core/providers/cpu/nn/pool.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Reductions (ReduceSum, ReduceMean, ReduceMax) and GlobalAveragePool.
//! Softmax lives in `softmax.rs`, LayerNormalization/BatchNormalization in
//! `layer_norm.rs`, TopK in `topk.rs`.

use ndarray::{ArrayD, ArrayViewD, Axis, IxDyn, indices};
use rayon::prelude::*;

use super::{Node, checked_alloc, norm_axis};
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
/// Reads `x` in place: the first fold makes the first array, and the result
/// goes into a block from the session's slots when one fits.
fn reduce_core<T: Copy + 'static>(
    x: ArrayViewD<'_, T>,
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
    let mut acc: Option<ArrayD<T>> = None;
    for &a in &desc {
        let f = |acc_v: &T, v: &T| fold(*acc_v, *v);
        acc = Some(match &acc {
            Some(m) => m.fold_axis(Axis(a), identity(), f),
            None => x.fold_axis(Axis(a), identity(), f),
        });
    }

    // The result, in a block from the session's slots when one fits.
    let mut acc = match &acc {
        Some(m) => super::arena::map_array(m, |v| finalize(v, count)),
        None => x.mapv(|v| finalize(v, count)),
    };
    let mut asc = axes.to_vec();
    asc.sort_unstable();
    if keepdims {
        for &a in &asc {
            acc = acc.insert_axis(Axis(a));
        }
    }
    acc
}

/// Applies `f` to every reduced group of `x` and collects the results into
/// the reduced shape (size-1 axes reinserted if `keepdims`). A group is a
/// view over just the reduced axes, in their original relative order, so
/// its `.iter()` walks the group in row-major order: reduced-indices-all-zero
/// first, the original-order-last reduced axis fastest. That is ORT's own
/// flat projection of the reduced axes (`NoTransposePrepareForReduce`).
///
/// Assumes `x` is non-empty: callers handle the empty-input case
/// themselves via `empty_reduce_output_shape` -- that's ORT's separate
/// `fill_for_empty_set` pre-check, run before any aggregation starts.
// ponytail: one index_axis_move view per output position (O(outputs) view
// setup), not a vectorized fold; permute the reduced axes to the end and
// fold contiguous lanes if a reduction over large tensors ever gets hot.
fn reduce_groups<T, O>(
    x: &ArrayD<T>,
    axes: &[usize],
    keepdims: bool,
    f: impl Fn(ndarray::ArrayViewD<T>) -> O,
) -> ArrayD<O> {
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

    let mut out_data: Vec<O> = Vec::with_capacity(out_shape.iter().product());
    let mut full_idx = vec![0usize; rank];
    for out_idx in indices(IxDyn(&out_shape)) {
        for (pos, &ax) in non_reduced.iter().enumerate() {
            full_idx[ax] = out_idx[pos];
        }
        let mut group = x.view();
        for &ax in &non_reduced_desc {
            group = group.index_axis_move(Axis(ax), full_idx[ax]);
        }
        out_data.push(f(group));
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

/// `reduce_core`'s sums for `N` outputs at once, each a block of `h * w`
/// values: `reduce_core` folds the last axis first, so an output is
/// `0 + s_0 + s_1 + ...` in order, where `s_i = 0 + x_i0 + x_i1 + ...` is row
/// `i`'s own left-to-right sum (one reduced axis is `h = 1`). The `N` chains
/// run side by side for the core's spare adders; each takes exactly its own
/// steps, so every value is the general path's, bit for bit.
fn block_sums<const N: usize>(blocks: [&[f32]; N], h: usize, w: usize) -> [f32; N] {
    let mut out = [0.0f32; N];
    for i in 0..h {
        let mut row = [0.0f32; N];
        for j in i * w..(i + 1) * w {
            for (s, b) in row.iter_mut().zip(&blocks) {
                *s += b[j];
            }
        }
        for (o, s) in out.iter_mut().zip(row) {
            *o += s;
        }
    }
    out
}

/// Fewest input values per rayon task in `reduce_trailing_f32` (~0.3 ns a
/// value with four chains in flight), so a task is worth waking a thread.
const REDUCE_PAR_MIN: usize = 64 * 1024;

/// F32 ReduceSum/ReduceMean (`mean`) over the last one or two axes of a
/// standard-layout non-empty input: each output is one contiguous block of the
/// input, summed by `block_sums` in `reduce_core`'s order, four outputs at a
/// time, blocks threaded. `None` for any other axes (three or more trailing
/// axes nest one more fold, left to the general path).
fn reduce_trailing_f32(
    x: &ArrayD<f32>,
    axes: &[usize],
    keepdims: bool,
    mean: bool,
) -> Option<ArrayD<f32>> {
    let rank = x.ndim();
    let first = rank.checked_sub(axes.len())?;
    let trailing = axes.iter().enumerate().all(|(i, &a)| a == first + i);
    let data = x.as_slice()?;
    if !trailing || !(1..=2).contains(&axes.len()) || data.is_empty() {
        return None;
    }
    let w = x.shape()[rank - 1];
    let h = if axes.len() == 2 { x.shape()[first] } else { 1 };
    let block = h * w;
    let finish = |s: f32| if mean { s / block as f32 } else { s };
    // In a block from the session's slots when one fits.
    let mut out = super::try_filled_vec("ReduceSum", data.len() / block, 0.0f32).ok()?;
    // Four outputs at a time; a last partial group one by one.
    let group = |(o, xs): (&mut [f32], &[f32])| {
        let b = |k: usize| &xs[k * block..(k + 1) * block];
        if o.len() == 4 {
            let sums = block_sums([b(0), b(1), b(2), b(3)], h, w);
            for (o, s) in o.iter_mut().zip(sums) {
                *o = finish(s);
            }
        } else {
            for (k, o) in o.iter_mut().enumerate() {
                *o = finish(block_sums([b(k)], h, w)[0]);
            }
        }
    };
    if data.len() >= 2 * REDUCE_PAR_MIN && rayon::current_num_threads() > 1 {
        out.par_chunks_mut(4)
            .zip(data.par_chunks(4 * block))
            .with_min_len(REDUCE_PAR_MIN.div_ceil(4 * block))
            .for_each(group);
    } else {
        out.chunks_mut(4)
            .zip(data.chunks(4 * block))
            .for_each(group);
    }
    let mut shape = x.shape()[..first].to_vec();
    if keepdims {
        shape.resize(rank, 1);
    }
    Some(ArrayD::from_shape_vec(IxDyn(&shape), out).expect("one value per row"))
}

/// A ReduceMax element: floats report NaN so it can propagate.
trait MaxElem: Clone + PartialOrd {
    fn is_nan(&self) -> bool {
        false
    }
}
impl MaxElem for f32 {
    fn is_nan(&self) -> bool {
        f32::is_nan(*self)
    }
}
impl MaxElem for f64 {
    fn is_nan(&self) -> bool {
        f64::is_nan(*self)
    }
}
impl MaxElem for i64 {}
impl MaxElem for i32 {}
impl MaxElem for i8 {}
impl MaxElem for u8 {}
impl MaxElem for bool {}

/// ReduceMax over each group, seeded with its first element and updated
/// with `v > acc` like ORT's `ReduceAggregatorMax`, except that a NaN
/// anywhere in a group makes the result NaN, as IEEE/numpy `max` and the
/// ONNX reference do. ORT 1.32.0 is not consistent here: reduce-all and
/// some last-axis shapes (`[2,3,4]` over axis 2) propagate NaN, while its
/// generic `v > acc` path (middle axes, and other last-axis shapes such
/// as `[2,3]` over axis 1) drops a NaN that isn't the group's first
/// element. turbonnx returns NaN on every path; that is the divergence.
fn reduce_max_core<T: MaxElem>(x: &ArrayD<T>, axes: &[usize], keepdims: bool) -> ArrayD<T> {
    reduce_groups(x, axes, keepdims, |group| {
        let mut it = group.iter();
        let mut acc = it
            .next()
            .expect("each reduced group has >= 1 element -- x is non-empty")
            .clone();
        for v in it {
            if acc.is_nan() {
                break;
            }
            if v.is_nan() || *v > acc {
                acc = v.clone();
            }
        }
        acc
    })
}

/// An integer ReduceSum/ReduceMean element. ORT (`ReduceAggregatorSum`/
/// `ReduceAggregatorMean`) sums integers in f64, then divides (Mean) and
/// saturates back to the type, so an overflowing sum clamps instead of
/// wrapping. Only int64 may use Kahan compensation, and only on some paths
/// (`int64_uses_kahan`).
trait IntSum: Copy {
    const MAY_KAHAN: bool;
    fn to_f64(self) -> f64;
    /// Saturating, truncating conversion back (`f64 as` does exactly
    /// ORT's `>= max` / `<= min` checks followed by `static_cast<T>`).
    fn from_f64(v: f64) -> Self;
}
macro_rules! int_sum {
    ($t:ty, $kahan:expr) => {
        impl IntSum for $t {
            const MAY_KAHAN: bool = $kahan;
            fn to_f64(self) -> f64 {
                self as f64
            }
            fn from_f64(v: f64) -> Self {
                v as $t
            }
        }
    };
}
int_sum!(i64, true);
int_sum!(i32, false);

/// ORT's `ThreadPool::DegreeOfParallelism` in its path choice below. ORT's
/// own value follows its intra-op pool: 1 single-threaded, 20 with default
/// threads on the 10-core Apple M the parity oracle runs on (measured at
/// the KRK, RKR and RK thresholds). This fixes it at the oracle's value so
/// a result never depends on the machine turbonnx runs on.
const ORT_DOP: usize = 20;

/// Whether ORT 1.32.0 sums an int64 ReduceSum/ReduceMean group with Kahan
/// compensation. `OptimizeShapeForFastReduce` merges adjacent axes with the
/// same reduced/kept flag; `CommonFastReduceSwitch` then picks a fast path,
/// which sums in plain f64 -- except Sum's KR path, which calls the Kahan
/// `aggall` -- or falls back to the generic aggregator and reduce-all
/// `aggall`, which use Kahan. Every path sums a group in the same row-major
/// order, so the path only decides Kahan or not.
fn int64_uses_kahan(shape: &[usize], axes: &[usize], is_mean: bool) -> bool {
    let mut runs: Vec<(bool, usize)> = Vec::new();
    for (i, &d) in shape.iter().enumerate() {
        let reduced = axes.contains(&i);
        match runs.last_mut() {
            Some((r, n)) if *r == reduced => *n *= d,
            _ => runs.push((reduced, d)),
        }
    }
    let fast_plain = match runs.as_slice() {
        [(false, _), (true, _)] => is_mean,
        [(true, r), (false, k)] => *r > ORT_DOP * 16 && (*r).max(*k) > ORT_DOP * 256,
        [(false, k), (true, _), (false, _)] | [(true, _), (false, k), (true, _)] => {
            *k >= ORT_DOP.max(2)
        }
        _ => false,
    };
    !fast_plain
}

/// The f64 sum of `values`, compensated (Kahan) when `kahan`.
fn int_group_sum<'a, T: IntSum + 'a>(values: impl Iterator<Item = &'a T>, kahan: bool) -> f64 {
    let (mut sum, mut comp) = (0.0f64, 0.0f64);
    for &v in values {
        if kahan {
            let y = v.to_f64() - comp;
            let t = sum + y;
            comp = (t - sum) - y;
            sum = t;
        } else {
            sum += v.to_f64();
        }
    }
    sum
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
                    checked_alloc::<$T>(op_name, &shape)?;
                    Tensor::$Variant(ArrayD::from_elem(IxDyn(&shape), 0.0 as $T))
                }
                Some(axes) => Tensor::$Variant(reduce_core(
                    xa.view(),
                    axes,
                    keepdims,
                    || 0.0 as $T,
                    |a: $T, b: $T| a + b,
                    |a: $T, count: usize| if is_mean { a / count as $T } else { a },
                )),
            }
        }};
    }

    // ponytail: ORT's int64 answer past 2^53 depends on its path, and its
    // RK/KRK/RKR choice on its thread count; `int64_uses_kahan` mirrors ORT
    // at default threads on the oracle machine (ORT_DOP = 20), so a
    // single-threaded ORT, or one on another machine, can differ past 2^53
    // on a mid-sized KRK/RKR/RK shape. Make ORT_DOP a session option if
    // parity with those ever matters.
    macro_rules! int_arm {
        ($xa:expr, $Variant:ident, $T:ty) => {{
            let xa = $xa;
            match &axes_spec {
                None => Tensor::$Variant(xa.clone()),
                Some(axes) if xa.is_empty() => {
                    let shape = empty_reduce_output_shape(xa.shape(), axes, keepdims);
                    checked_alloc::<$T>(op_name, &shape)?;
                    Tensor::$Variant(ArrayD::from_elem(IxDyn(&shape), 0))
                }
                Some(axes) => {
                    let kahan = <$T>::MAY_KAHAN && int64_uses_kahan(xa.shape(), axes, is_mean);
                    Tensor::$Variant(reduce_groups(xa, axes, keepdims, |group| {
                        let count = group.len() as f64;
                        let sum = int_group_sum::<$T>(group.iter(), kahan);
                        <$T>::from_f64(if is_mean { sum / count } else { sum })
                    }))
                }
            }
        }};
    }

    let out = match x {
        Tensor::F32(xa) => match axes_spec
            .as_deref()
            .and_then(|axes| reduce_trailing_f32(xa, axes, keepdims, is_mean))
        {
            Some(y) => Tensor::F32(y),
            None => arm!(xa, F32, f32),
        },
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

    // `empty` is ORT's `fill_for_empty_set`: -inf for floats, the type's
    // lowest value for integers.
    macro_rules! arm {
        ($xa:expr, $Variant:ident, $T:ty, $empty:expr) => {{
            let xa = $xa;
            match &axes_spec {
                None => Tensor::$Variant(xa.clone()),
                Some(axes) if xa.is_empty() => {
                    let shape = empty_reduce_output_shape(xa.shape(), axes, keepdims);
                    checked_alloc::<$T>("ReduceMax", &shape)?;
                    Tensor::$Variant(ArrayD::from_elem(IxDyn(&shape), $empty))
                }
                Some(axes) => Tensor::$Variant(reduce_max_core(xa, axes, keepdims)),
            }
        }};
    }

    // ORT registers int8/uint8 ReduceMax from opset 12; f32/f64/i32/i64
    // throughout.
    let out = match x {
        Tensor::F32(xa) => arm!(xa, F32, f32, f32::NEG_INFINITY),
        Tensor::F64(xa) => arm!(xa, F64, f64, f64::NEG_INFINITY),
        Tensor::I64(xa) => arm!(xa, I64, i64, i64::MIN),
        Tensor::I32(xa) => arm!(xa, I32, i32, i32::MIN),
        Tensor::I8(xa) if node.opset >= 12 => arm!(xa, I8, i8, i8::MIN),
        Tensor::U8(xa) if node.opset >= 12 => arm!(xa, U8, u8, u8::MIN),
        // ORT's own CPU kernel throws on an empty bool input
        // (`fill_for_empty_set` is `ORT_NOT_IMPLEMENTED` for bool). The ONNX
        // reference implementation, and the vendored
        // `test_reduce_max_empty_set_bool` fixture, fill with `false`, the
        // identity of a boolean max, so this does too.
        Tensor::Bool(xa) => arm!(xa, Bool, bool, false),
        other => {
            return Err(TurbonnxError::Type(format!(
                "ReduceMax does not support {:?} at opset {}",
                other.dtype(),
                node.opset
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
                checked_alloc::<$T>("GlobalAveragePool", &shape)?;
                Tensor::$Variant(ArrayD::from_elem(IxDyn(&shape), 0.0 as $T))
            } else {
                Tensor::$Variant(reduce_core(
                    xa.view(),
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
        Tensor::F32(xa) => match reduce_trailing_f32(xa, &axes, true, true) {
            Some(y) => Tensor::F32(y),
            None => arm!(xa, F32, f32),
        },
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
