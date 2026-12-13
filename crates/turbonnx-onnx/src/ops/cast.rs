// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/tensor/cast_op.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Cast: elementwise dtype conversion between the seven M1 dtypes. Mirrors
//! `TensorCaster`'s generic `static_cast`/Eigen `.cast<T>()` path: numeric
//! -> Bool is "nonzero or NaN" (NaN != 0 under IEEE 754, so plain `!= 0`
//! already covers it), int <-> int truncates/reinterprets bits, float ->
//! int never panics (NaN maps to 0). For most targets that is a saturating
//! `as` cast, but float -> I8/U8 (and F64 -> I32) first widens to the
//! source's natural integer width and only then truncates — see
//! `cast_tensor` below for the oracle evidence.

use crate::error::{Result, TurbonnxError};
use crate::ops::arena::map_array;
use crate::ops::{Node, check_tensor_bytes};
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
    // A widening cast (u8 -> f64) can need 8x its input's bytes.
    let elem_size = match to {
        DType::F64 | DType::I64 => 8,
        DType::F32 | DType::I32 => 4,
        DType::I8 | DType::U8 | DType::Bool => 1,
    };
    check_tensor_bytes("Cast", x.len(), elem_size)?;
    Ok(vec![cast_tensor(x, to)])
}

/// `v != 0`, typed: with turbonnx-cpu linked, a bare `v != Default::default()`
/// no longer infers.
fn nonzero<T: Default + PartialEq>(v: T) -> bool {
    v != T::default()
}

fn cast_tensor(x: &Tensor, to: DType) -> Tensor {
    macro_rules! numeric_to_all {
        ($arr:expr) => {
            match to {
                DType::F32 => Tensor::F32(map_array($arr, |v| v as f32)),
                DType::F64 => Tensor::F64(map_array($arr, |v| v as f64)),
                DType::I64 => Tensor::I64(map_array($arr, |v| v as i64)),
                DType::I32 => Tensor::I32(map_array($arr, |v| v as i32)),
                DType::I8 => Tensor::I8(map_array($arr, |v| v as i8)),
                DType::U8 => Tensor::U8(map_array($arr, |v| v as u8)),
                DType::Bool => Tensor::Bool(map_array($arr, nonzero)),
            }
        };
    }
    match x {
        // A copy, in a buffer of the session's arena when it is large.
        Tensor::F32(a) if to == DType::F32 && crate::ops::arena::active() => {
            Tensor::F32(crate::ops::arena::clone_array(a))
        }
        Tensor::F32(a) => match to {
            // One documented rule for an out-of-range value: convert to a
            // 32-bit int (saturating, NaN -> 0), then truncate to the
            // narrower width -- F32 [300, -1.7, 3e9, -300, 127.9, NaN] ->
            // I8 [44, -1, -1, -44, 127, 0], -> U8 [44, 255, 255, 212, 127,
            // 0]. In-range values convert exactly as ORT does.
            //
            // Known divergence: an out-of-range float -> uint8 cast is
            // undefined behaviour in ORT's C++, and onnxruntime 1.32.0 has
            // no single answer for it -- the result depends on the array's
            // length and the element's position (its 8/16-lane SIMD
            // chunks vs. the scalar tail). That sample happens to match
            // this rule; other lengths and positions don't. turbonnx keeps
            // the one rule for every element, and a parity check must not
            // treat out-of-range F32 -> U8 as a failure.
            DType::I8 => Tensor::I8(map_array(a, |v| v as i32 as i8)),
            DType::U8 => Tensor::U8(map_array(a, |v| v as i32 as u8)),
            _ => numeric_to_all!(a),
        },
        Tensor::F64(a) => match to {
            // One rule for every element: same shape as the F32 case, but
            // F64's natural intermediate width is 64 bits, not 32. The
            // oracle for F64 3e9 -> I8 is 0 (3_000_000_000 as i64, low byte
            // 0), not -1 (which `v as i32 as i8` would give, since
            // `3e9_f64 as i32` saturates to i32::MAX first). F64 -> I32
            // shows the same i64 intermediate: oracle 2147483648.0 at a
            // bulk array position -> I32 is -2147483648 (wraps through
            // i64), not i32::MAX (which plain saturating `v as i32` would
            // give).
            //
            // Known divergence: ORT's own Cast kernel is vectorized and
            // only applies this i64-intermediate rule to elements in a
            // full SIMD lane. A scalar "tail" element (the last few of an
            // array whose length isn't a multiple of the lane width)
            // instead saturates through i32, like the F32 case above --
            // e.g. the oracle gives 2147483648.0 -> I8 -1 there, not the 0
            // this engine always returns. turbonnx does not replicate that
            // position-dependent split; it applies the one bulk rule to
            // every element.
            DType::I8 => Tensor::I8(map_array(a, |v| v as i64 as i8)),
            DType::U8 => Tensor::U8(map_array(a, |v| v as i64 as u8)),
            DType::I32 => Tensor::I32(map_array(a, |v| v as i64 as i32)),
            _ => numeric_to_all!(a),
        },
        Tensor::I64(a) => numeric_to_all!(a),
        Tensor::I32(a) => numeric_to_all!(a),
        Tensor::I8(a) => numeric_to_all!(a),
        Tensor::U8(a) => numeric_to_all!(a),
        Tensor::Bool(a) => match to {
            DType::Bool => Tensor::Bool(a.clone()),
            DType::F32 => Tensor::F32(map_array(a, |v| v as u8 as f32)),
            DType::F64 => Tensor::F64(map_array(a, |v| v as u8 as f64)),
            DType::I64 => Tensor::I64(map_array(a, |v| v as i64)),
            DType::I32 => Tensor::I32(map_array(a, |v| v as i32)),
            DType::I8 => Tensor::I8(map_array(a, |v| v as i8)),
            DType::U8 => Tensor::U8(map_array(a, |v| v as u8)),
        },
    }
}
