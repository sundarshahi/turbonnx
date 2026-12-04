// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/tensor/cast_op.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Cast: elementwise dtype conversion between the seven M1 dtypes. Mirrors
//! `TensorCaster`'s generic `static_cast`/Eigen `.cast<T>()` path: numeric
//! -> Bool is "nonzero or NaN" (NaN != 0 under IEEE 754, so plain `!= 0`
//! already covers it), int <-> int truncates/reinterprets bits, float ->
//! int saturates and maps NaN to 0, never panicking.

use crate::error::{Result, TurbonnxError};
use crate::ops::Node;
use crate::tensor::{DType, Tensor};

/// Cast: reads the `to` attribute (an ONNX dtype code) and converts
/// elementwise between any two of the seven M1 dtypes. Numeric <-> numeric
/// uses Rust's `as` (int <-> int truncates/reinterprets bits; float -> int
/// saturates and maps NaN to 0, never panicking). Bool -> numeric is 0/1;
/// numeric -> Bool is "nonzero or NaN" (NaN != 0 is true under IEEE 754, so
/// the plain `!= 0` comparison already covers it).
pub(crate) fn cast(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let to_code = node
        .attr_i("to")
        .ok_or_else(|| TurbonnxError::Model("Cast requires a 'to' attribute".to_string()))?;
    let to = DType::from_onnx(to_code as i32)?;
    let x = Node::input(inputs, 0)?;
    Ok(vec![cast_tensor(x, to)])
}

fn cast_tensor(x: &Tensor, to: DType) -> Tensor {
    macro_rules! numeric_to_all {
        ($arr:expr) => {
            match to {
                DType::F32 => Tensor::F32($arr.mapv(|v| v as f32)),
                DType::F64 => Tensor::F64($arr.mapv(|v| v as f64)),
                DType::I64 => Tensor::I64($arr.mapv(|v| v as i64)),
                DType::I32 => Tensor::I32($arr.mapv(|v| v as i32)),
                DType::I8 => Tensor::I8($arr.mapv(|v| v as i8)),
                DType::U8 => Tensor::U8($arr.mapv(|v| v as u8)),
                DType::Bool => Tensor::Bool($arr.mapv(|v| v != Default::default())),
            }
        };
    }
    match x {
        Tensor::F32(a) => numeric_to_all!(a),
        Tensor::F64(a) => numeric_to_all!(a),
        Tensor::I64(a) => numeric_to_all!(a),
        Tensor::I32(a) => numeric_to_all!(a),
        Tensor::I8(a) => numeric_to_all!(a),
        Tensor::U8(a) => numeric_to_all!(a),
        Tensor::Bool(a) => match to {
            DType::Bool => Tensor::Bool(a.clone()),
            DType::F32 => Tensor::F32(a.mapv(|v| v as u8 as f32)),
            DType::F64 => Tensor::F64(a.mapv(|v| v as u8 as f64)),
            DType::I64 => Tensor::I64(a.mapv(|v| v as i64)),
            DType::I32 => Tensor::I32(a.mapv(|v| v as i32)),
            DType::I8 => Tensor::I8(a.mapv(|v| v as i8)),
            DType::U8 => Tensor::U8(a.mapv(|v| v as u8)),
        },
    }
}
