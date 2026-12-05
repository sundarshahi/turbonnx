// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/math/top_k.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! TopK.

use std::cmp::Ordering;

use ndarray::{ArrayD, Axis, IxDyn};

use super::{Node, checked_alloc, norm_axis};
use crate::error::{Result, TurbonnxError};
use crate::tensor::Tensor;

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

/// Lane by lane along `axis`, writing straight into the two output arrays.
/// `order` -- the current lane's candidate indices, sized to the axis
/// length -- is the one scratch buffer this needs, reused across lanes
/// instead of reallocated per lane; indexing through it into `in_lane`
/// means no second buffer of cloned values is needed to sort by.
fn top_k_generic<T: TopKElem>(
    xa: &ArrayD<T>,
    axis: usize,
    k: usize,
    largest: bool,
    out_shape: &[usize],
) -> (ArrayD<T>, ArrayD<i64>) {
    let axis_dim = xa.shape()[axis];
    let mut values = ArrayD::from_elem(IxDyn(out_shape), T::default());
    let mut indices = ArrayD::from_elem(IxDyn(out_shape), 0i64);

    let in_lanes = xa.lanes(Axis(axis)).into_iter();
    let val_lanes = values.lanes_mut(Axis(axis)).into_iter();
    let idx_lanes = indices.lanes_mut(Axis(axis)).into_iter();

    let mut order: Vec<usize> = Vec::with_capacity(axis_dim);
    for ((in_lane, mut val_lane), mut idx_lane) in in_lanes.zip(val_lanes).zip(idx_lanes) {
        order.clear();
        order.extend(0..axis_dim);
        order.sort_by(|&a, &b| {
            let primary = if largest {
                in_lane[b].topk_cmp(&in_lane[a])
            } else {
                in_lane[a].topk_cmp(&in_lane[b])
            };
            primary.then_with(|| a.cmp(&b))
        });
        for (j, &i) in order.iter().take(k).enumerate() {
            val_lane[j] = in_lane[i].clone();
            idx_lane[j] = i as i64;
        }
    }

    (values, indices)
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
    // The i64 indices output is the wider of the two (8x a u8 input).
    checked_alloc::<i64>("TopK", &out_shape)?;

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
