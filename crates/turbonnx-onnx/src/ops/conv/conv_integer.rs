// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/quantization/conv_integer.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! ConvInteger: grouped im2col + the integer GEMM MatMulInteger also
//! uses, N-d, U8/I8 in any pairing, I32 out.

use ndarray::{ArrayD, IxDyn};

use super::geometry::{check_conv_channels, conv_dims, conv_pads_and_output_shape, parse_group};
use super::im2col::im2col;
use crate::error::{Result, TurbonnxError};
use crate::ops::quant::{QuantElem, qgemm, scalar_zero_point, zero_point_array};
use crate::ops::{Node, checked_product, try_filled_vec};
use crate::tensor::Tensor;

/// `w_zero_point` as one per-tensor value, or `m` values, one per output
/// channel: 0 when absent. A scalar or a 1-element 1-D tensor is
/// per-tensor; a 1-D `[M]` tensor is per-channel, as the ONNX spec
/// allows. ORT 1.32.0's CPU kernel rejects the per-channel form ("Non
/// per-tensor quantization is not supported now"); this follows the spec
/// instead. Any other shape is `Err(Shape)`.
fn w_zero_points<W: QuantElem>(op: &str, zp: Option<&Tensor>, m: usize) -> Result<Vec<i32>> {
    let Some(zp) = zp else {
        return Ok(vec![0]);
    };
    let za = zero_point_array::<W>(op, "w_zero_point", zp)?;
    if za.ndim() > 1 || (za.ndim() == 1 && za.len() != 1 && za.len() != m) {
        return Err(TurbonnxError::Shape(format!(
            "{op}: 'w_zero_point' must be a scalar or a 1-D tensor of size 1 or M ({m}), got shape {:?}",
            za.shape()
        )));
    }
    Ok(za.iter().map(|&v| v.into()).collect())
}

/// `ConvInteger::Compute`: `Y = (X - x_zero_point) * (W - w_zero_point)`,
/// where W is the GEMM's left operand and X's im2col columns its right.
/// `x_zero_point` is per-tensor; `w_zero_point` may be per output
/// channel. Padded taps take `x_zero_point` (ORT's `Im2col` padding
/// value), so they contribute 0.
fn conv_integer_typed<X: QuantElem, W: QuantElem>(
    node: &Node,
    xa: &ArrayD<X>,
    wa: &ArrayD<W>,
    inputs: &[Option<&Tensor>],
) -> Result<Vec<Tensor>> {
    let op = "ConvInteger";
    let x_zp: X = scalar_zero_point(op, "x_zero_point", inputs.get(2).copied().flatten())?;

    let d = conv_dims(op, node, xa.shape(), wa.shape())?;
    let (x_shape, w_shape) = (xa.shape(), wa.shape());
    let (n, c, m) = (x_shape[0], x_shape[1], w_shape[0]);
    let w_zps = w_zero_points::<W>(op, inputs.get(3).copied().flatten(), m)?;
    let group = parse_group(op, node)?;
    check_conv_channels(op, c, w_shape[1], m, group)?;
    let (pad_head, _, out_dims) = conv_pads_and_output_shape(
        op,
        node,
        &d.in_dims,
        &d.kernel_shape,
        &d.strides,
        &d.dilations,
    )?;

    let c_per_group = c / group;
    let m_per_group = m / group;
    let in_spatial = checked_product(op, &d.in_dims)?;
    let out_spatial = checked_product(op, &out_dims)?;
    let kernel_dim = checked_product(op, &[c_per_group, checked_product(op, &d.kernel_shape)?])?;
    let w_group_size = checked_product(op, &[m_per_group, kernel_dim])?;
    let y_len = checked_product(op, &[n, m, out_spatial])?;
    let mut y = try_filled_vec(op, y_len, 0i32)?;

    let x_cow = xa.as_standard_layout();
    let x_data = x_cow.as_slice().expect("standard layout is contiguous");
    let w_cow = wa.as_standard_layout();
    let w_data = w_cow.as_slice().expect("standard layout is contiguous");
    let x_zp_i32 = x_zp.into();

    // Bounded: each offset below ends at most at the full length of its
    // buffer -- `x` (`n * c * in_spatial`, a real tensor), `W` (`group *
    // w_group_size`, a real tensor) or `y` (`y_len`, checked above).
    for ni in 0..n {
        for g in 0..group {
            let x_off = (ni * c + g * c_per_group) * in_spatial;
            let x_group = &x_data[x_off..x_off + c_per_group * in_spatial];
            let col = im2col(
                x_group,
                c_per_group,
                &d.in_dims,
                &d.kernel_shape,
                &pad_head,
                &d.strides,
                &d.dilations,
                &out_dims,
                x_zp,
            )?;
            let w_group = &w_data[g * w_group_size..(g + 1) * w_group_size];
            // Bounded: a per-channel `w_zps` holds `m = group * m_per_group`.
            let w_group_zps = if w_zps.len() == 1 {
                &w_zps[..]
            } else {
                &w_zps[g * m_per_group..(g + 1) * m_per_group]
            };
            let y_off = (ni * m + g * m_per_group) * out_spatial;
            let y_group = &mut y[y_off..y_off + m_per_group * out_spatial];
            qgemm(
                m_per_group,
                out_spatial,
                kernel_dim,
                w_group,
                w_group_zps,
                &col,
                &[x_zp_i32],
                y_group,
            )?;
        }
    }

    let mut shape = vec![n, m];
    shape.extend_from_slice(&out_dims);
    Ok(vec![Tensor::I32(
        ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape"),
    )])
}

pub(crate) fn conv_integer(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let w = Node::input(inputs, 1)?;
    match (x, w) {
        (Tensor::U8(xa), Tensor::U8(wa)) => conv_integer_typed(node, xa, wa, inputs),
        (Tensor::U8(xa), Tensor::I8(wa)) => conv_integer_typed(node, xa, wa, inputs),
        (Tensor::I8(xa), Tensor::U8(wa)) => conv_integer_typed(node, xa, wa, inputs),
        (Tensor::I8(xa), Tensor::I8(wa)) => conv_integer_typed(node, xa, wa, inputs),
        _ => Err(TurbonnxError::Type(format!(
            "ConvInteger only supports U8 or I8 inputs, got {:?} and {:?}",
            x.dtype(),
            w.dtype()
        ))),
    }
}
