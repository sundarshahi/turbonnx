//! Elementwise binary ops, with numpy-style multidirectional broadcasting.

use crate::error::{Result, TurbonnxError};
use crate::ops::Node;
use crate::tensor::Tensor;
use ndarray::{ArrayD, IxDyn};

/// Numpy multidirectional broadcasting: aligns shapes from the right,
/// treating a missing or `1` dimension as stretchable. Later tasks use this
/// for their own elementwise ops.
pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0usize; n];
    for i in 0..n {
        let da = a.len().checked_sub(1 + i).map(|idx| a[idx]).unwrap_or(1);
        let db = b.len().checked_sub(1 + i).map(|idx| b[idx]).unwrap_or(1);
        let d = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return Err(TurbonnxError::Shape(format!(
                "cannot broadcast shapes {a:?} and {b:?}"
            )));
        };
        out[n - 1 - i] = d;
    }
    Ok(out)
}

fn broadcast_zip<T: Copy>(
    a: &ArrayD<T>,
    b: &ArrayD<T>,
    shape: &[usize],
    op: impl Fn(T, T) -> T,
) -> Result<ArrayD<T>> {
    let av = a.broadcast(IxDyn(shape)).ok_or_else(|| {
        TurbonnxError::Shape(format!("cannot broadcast {:?} to {shape:?}", a.shape()))
    })?;
    let bv = b.broadcast(IxDyn(shape)).ok_or_else(|| {
        TurbonnxError::Shape(format!("cannot broadcast {:?} to {shape:?}", b.shape()))
    })?;
    let data: Vec<T> = av.iter().zip(bv.iter()).map(|(&x, &y)| op(x, y)).collect();
    ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|e| TurbonnxError::Shape(format!("broadcast collect failed: {e}")))
}

/// All M1 numeric dtypes, with numpy broadcasting. Integer addition uses
/// `wrapping_add` -- debug builds panic on overflow otherwise, and no
/// panics is a hard rule. Mismatched input dtypes are `Err(Type)`.
pub(crate) fn add(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let b = Node::input(inputs, 1)?;
    if a.dtype() != b.dtype() {
        return Err(TurbonnxError::Type(format!(
            "Add dtype mismatch: {:?} vs {:?}",
            a.dtype(),
            b.dtype()
        )));
    }
    let shape = broadcast_shape(a.shape(), b.shape())?;
    let out = match (a, b) {
        (Tensor::F32(aa), Tensor::F32(bb)) => {
            Tensor::F32(broadcast_zip(aa, bb, &shape, |x, y| x + y)?)
        }
        (Tensor::F64(aa), Tensor::F64(bb)) => {
            Tensor::F64(broadcast_zip(aa, bb, &shape, |x, y| x + y)?)
        }
        (Tensor::I64(aa), Tensor::I64(bb)) => {
            Tensor::I64(broadcast_zip(aa, bb, &shape, i64::wrapping_add)?)
        }
        (Tensor::I32(aa), Tensor::I32(bb)) => {
            Tensor::I32(broadcast_zip(aa, bb, &shape, i32::wrapping_add)?)
        }
        (Tensor::I8(aa), Tensor::I8(bb)) => {
            Tensor::I8(broadcast_zip(aa, bb, &shape, i8::wrapping_add)?)
        }
        (Tensor::U8(aa), Tensor::U8(bb)) => {
            Tensor::U8(broadcast_zip(aa, bb, &shape, u8::wrapping_add)?)
        }
        (Tensor::Bool(_), Tensor::Bool(_)) => {
            return Err(TurbonnxError::Type("Add does not support Bool".to_string()));
        }
        _ => unreachable!("dtype equality already checked above"),
    };
    Ok(vec![out])
}
