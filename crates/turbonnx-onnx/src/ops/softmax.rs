// Ported from onnxruntime v1.32.0
// onnxruntime/core/providers/cpu/math/{softmax.cc,softmax_shared.cc}.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Softmax.

use std::borrow::Cow;

use ndarray::{Axis, IxDyn};
use rayon::prelude::*;

use super::{Node, arena, norm_axis, take_input};
use crate::error::{Result, TurbonnxError};
use crate::tensor::Tensor;

/// `softmax_lane_f32` on one contiguous row, value for value: the maximum in
/// four lanes (a maximum is exact in any order, and both forms skip NaN; a
/// zero's sign may differ, which no `x - max` can tell apart), `exp(x - max)`,
/// their sum left to right, then the divides, which vectorise here.
fn softmax_row_f32(row: &mut [f32]) {
    let max_of = |a: f32, b: f32| if b > a { b } else { a };
    let (body, tail) = row.as_chunks::<4>();
    let mut lanes = [f32::NEG_INFINITY; 4];
    for chunk in body {
        for (m, &v) in lanes.iter_mut().zip(chunk) {
            *m = max_of(*m, v);
        }
    }
    let max = tail.iter().fold(
        lanes.into_iter().fold(f32::NEG_INFINITY, max_of),
        |a, &b| max_of(a, b),
    );
    row.iter_mut().for_each(|v| *v = (*v - max).exp());
    let sum = row.iter().fold(0.0f32, |s, &v| s + v);
    row.iter_mut().for_each(|v| *v /= sum);
}

/// `softmax_row_f32` over contiguous rows of `row_len`, in place, rows on
/// rayon threads, each whole on one, so the split never changes a value.
///
/// Only a Softmax a dynamic quantize reads runs this (`NodeCache::reaches_quantize`):
/// with MLAS's arithmetic, the optimiser off moved stt_int8 below its argmax bar.
fn softmax_rows_libm(x: &mut [f32], row_len: usize) {
    let row = softmax_row_f32;
    // ~3 ns a value: libm's `expf`.
    let rows = x.len() / row_len;
    let parts = turbonnx_cpu::par::parts(x.len(), turbonnx_cpu::par::Work::Elements, rows);
    if parts > 1 {
        x.par_chunks_mut(row_len)
            .with_min_len(rows.div_ceil(parts))
            .for_each(row);
    } else {
        x.chunks_mut(row_len).for_each(row);
    }
}

/// F32 Softmax whose rows are contiguous -- every opset < 13 axis, and the
/// last axis from 13 -- runs in place in an owned input (a lent input is
/// copied into the output first): MLAS's softmax
/// (`turbonnx_cpu::softmax_rows_f32`, ORT 1.32's bits on aarch64), or
/// `softmax_rows_libm` where a dynamic quantize reads the output. Anything
/// else is the general path.
pub(crate) fn softmax(
    node: &Node,
    mut inputs: Vec<Option<Cow<'_, Tensor>>>,
) -> Result<Vec<Tensor>> {
    let x = take_input(&mut inputs, 0)?;
    if let Tensor::F32(xa) = x.as_ref() {
        let rank = xa.ndim();
        let default_axis = if node.opset < 13 { 1 } else { -1 };
        let axis = norm_axis(node.attr_i("axis").unwrap_or(default_axis), rank)?;
        let row_len = if node.opset < 13 {
            xa.shape()[axis..].iter().product()
        } else if axis + 1 == rank {
            xa.shape()[axis]
        } else {
            0
        };
        if row_len > 0 && !xa.is_empty() {
            let mut y = match x {
                Cow::Owned(Tensor::F32(a)) if a.is_standard_layout() => a,
                _ => {
                    let y = arena::standard_copy(xa.view());
                    arena::recycle_owned([Some(x)]);
                    y
                }
            };
            let rows = y.as_slice_mut().expect("standard layout");
            if node.cache.reaches_quantize {
                softmax_rows_libm(rows, row_len);
            } else {
                turbonnx_cpu::softmax_rows_f32(rows, row_len, false)
                    .map_err(super::quant::cpu_err)?;
            }
            return Ok(vec![Tensor::F32(y)]);
        }
    }
    softmax_general(node, &[Some(x.as_ref())])
}

// ---------------------------------------------------------------------------
// Softmax: opset < 13 coerces the input to 2D (`[prod(dims[..axis]),
// prod(dims[axis..])]`) and softmaxes each row; opset >= 13 softmaxes only
// over `axis` itself, independently for every combination of the other
// axes. Both forms work lane-by-lane over a single owned output copy
// (ndarray's `lanes_mut`) rather than gathering the whole tensor into a
// separate flat `Vec<T>` first: that owned copy -- unavoidable, since it
// *is* the output -- is the only allocation; there is no second scratch
// buffer.

macro_rules! softmax_lane_fn {
    ($name:ident, $T:ty) => {
        fn $name(mut row: ndarray::ArrayViewMut1<$T>) {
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
softmax_lane_fn!(softmax_lane_f32, f32);
softmax_lane_fn!(softmax_lane_f64, f64);

fn softmax_general(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let rank = x.shape().len();
    let default_axis = if node.opset < 13 { 1 } else { -1 };
    let axis = norm_axis(node.attr_i("axis").unwrap_or(default_axis), rank)?;

    macro_rules! arm {
        ($Variant:ident, $T:ty, $lane_fn:ident) => {{
            let Tensor::$Variant(xa) = x else {
                unreachable!("dtype already matched below")
            };
            if xa.is_empty() {
                Tensor::$Variant(xa.clone())
            } else if node.opset < 13 {
                let dim0: usize = xa.shape()[..axis].iter().product();
                let dim1: usize = xa.shape()[axis..].iter().product();
                let mut y = xa
                    .to_shape(IxDyn(&[dim0, dim1]))
                    .map(|c| c.into_owned())
                    .map_err(|e| TurbonnxError::Shape(format!("Softmax: {e}")))?;
                for row in y.lanes_mut(Axis(1)) {
                    $lane_fn(row);
                }
                Tensor::$Variant(
                    y.into_shape_with_order(IxDyn(xa.shape())).expect(
                        "y is a fresh standard-layout owned array of xa's own element count",
                    ),
                )
            } else {
                let mut y = xa.to_owned();
                for row in y.lanes_mut(Axis(axis)) {
                    $lane_fn(row);
                }
                Tensor::$Variant(y)
            }
        }};
    }

    let out = match x {
        Tensor::F32(_) => arm!(F32, f32, softmax_lane_f32),
        Tensor::F64(_) => arm!(F64, f64, softmax_lane_f64),
        other => {
            return Err(TurbonnxError::Type(format!(
                "Softmax does not support {:?}",
                other.dtype()
            )));
        }
    };
    Ok(vec![out])
}
