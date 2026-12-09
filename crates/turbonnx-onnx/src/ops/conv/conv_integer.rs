// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/quantization/conv_integer.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! ConvInteger: grouped im2col + the packed int8 GEMM MatMulInteger also
//! uses, N-d, U8/I8 in any pairing, I32 out.

use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{PackedB, QA, best_isa, pack_b_transposed, qgemm_transposed};

use super::geometry::{check_conv_channels, conv_dims, conv_pads_and_output_shape, parse_group};
use super::im2col::im2col_into;
use crate::error::{Result, TurbonnxError};
use crate::ops::quant::{QuantElem, check_packing, cpu_err, scalar_zero_point, zero_point_array};
use crate::ops::{Node, checked_product, try_filled_vec, try_reserved_vec};
use crate::tensor::Tensor;

/// W packed once at load for a single-group conv: `[M, kernel_dim]` read as
/// the GEMM's `B`ᵀ. `None` for anything else (W is then packed per call).
pub(crate) fn pack_conv_w(w: &Tensor, group: i64) -> Option<PackedB> {
    let (qa, shape) = match w {
        Tensor::U8(a) => (QA::U8(a.as_slice()?), a.shape()),
        Tensor::I8(a) => (QA::I8(a.as_slice()?), a.shape()),
        _ => return None,
    };
    if group != 1 || shape.len() < 3 {
        return None;
    }
    let kernel_dim = shape[1..]
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))?;
    check_packing("ConvInteger", shape[0], kernel_dim).ok()?;
    pack_b_transposed(qa, kernel_dim, shape[0]).ok()
}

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
/// run transposed as `Yᵀ = (colᵀ - x_zero_point) · (Wᵀ - w_zero_point)`, so
/// W is the packed `B` (prepacked by the session when it can be) and a
/// per-channel `w_zero_point` is a per-column one. `x_zero_point` is
/// per-tensor. Padded taps take `x_zero_point` (ORT's `Im2col` padding
/// value), so they contribute 0.
///
/// `w` is W's data, or `None` when the session prepacked W and dropped it:
/// then `w_shape` is the shape W had.
fn conv_integer_typed<X: QuantElem, W: QuantElem>(
    node: &Node,
    xa: &ArrayD<X>,
    w_shape: &[usize],
    w: Option<&ArrayD<W>>,
    inputs: &[Option<&Tensor>],
) -> Result<Vec<Tensor>> {
    let op = "ConvInteger";
    let x_zp: X = scalar_zero_point(op, "x_zero_point", inputs.get(2).copied().flatten())?;

    let d = conv_dims(op, node, xa.shape(), w_shape)?;
    let x_shape = xa.shape();
    let (n, c, m) = (x_shape[0], x_shape[1], w_shape[0]);
    let w_zps = w_zero_points::<W>(op, inputs.get(3).copied().flatten(), m)?;
    let group = parse_group(op, node)?;
    check_conv_channels(op, c, w_shape[1], m, group)?;
    let (pad_head, pad_tail, out_dims) = conv_pads_and_output_shape(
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
    let mut shape = vec![n, m];
    shape.extend_from_slice(&out_dims);
    let y_tensor = |y| {
        Ok(vec![Tensor::I32(
            ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape"),
        )])
    };
    if y_len == 0 || kernel_dim == 0 {
        // An empty sum is 0: nothing to pack or multiply.
        return y_tensor(y);
    }

    let x_cow = xa.as_standard_layout();
    let x_data = x_cow.as_slice().expect("standard layout is contiguous");
    let x_zp_i32 = x_zp.into();

    // The session's packed W is this node's own initializer, so it fits
    // whenever its shape does.
    let cached = node
        .cache
        .packed_b
        .as_deref()
        .filter(|p| group == 1 && p.k() == kernel_dim && p.n() == m);
    let w_cow = match (cached, w) {
        (Some(_), _) => None,
        (None, Some(wa)) => Some(wa.as_standard_layout()),
        (None, None) => {
            return Err(TurbonnxError::Model(format!(
                "{op}: W was prepacked for shape {w_shape:?} and no longer fits"
            )));
        }
    };
    let isa = best_isa();
    // The column matrix (A) packs per GEMM, W's group (B) when not prepacked.
    check_packing(op, out_spatial, kernel_dim)?;
    if cached.is_none() {
        check_packing(op, m_per_group, kernel_dim)?;
    }

    // ORT's `HasStridesOneAndNoPadding` fast path: a 1x1 kernel with unit
    // strides and no padding needs no im2col; X itself is the column matrix.
    let no_im2col = d.kernel_shape.iter().all(|&k| k == 1)
        && d.strides.iter().all(|&s| s == 1)
        && pad_head.iter().chain(&pad_tail).all(|&p| p == 0);
    let mut col: Vec<X> = if no_im2col {
        Vec::new()
    } else {
        try_reserved_vec(op, checked_product(op, &[kernel_dim, out_spatial])?)?
    };

    // Group by group, each packing W's group only while its own GEMMs run,
    // so a per-call packing never holds a second copy of all of W.
    // Bounded: each offset below ends at most at the full length of its
    // buffer -- `x` (`n * c * in_spatial`, a real tensor) or `y` (`y_len`,
    // checked above).
    for g in 0..group {
        let own: PackedB;
        let w_packed = match (cached, w_cow.as_ref().and_then(|w| w.as_slice())) {
            (Some(p), _) => p,
            (None, Some(w_data)) => {
                // Bounded: `group * w_group_size` is W's own length.
                let w_group = &w_data[g * w_group_size..(g + 1) * w_group_size];
                own =
                    pack_b_transposed(W::qa(w_group), kernel_dim, m_per_group).map_err(cpu_err)?;
                &own
            }
            (None, None) => {
                return Err(TurbonnxError::Model(format!("{op}: W is missing")));
            }
        };
        for ni in 0..n {
            let x_off = (ni * c + g * c_per_group) * in_spatial;
            let x_group = &x_data[x_off..x_off + c_per_group * in_spatial];
            let col_slice: &[X] = if no_im2col {
                x_group
            } else {
                im2col_into(
                    &mut col,
                    x_group,
                    c_per_group,
                    &d.in_dims,
                    &d.kernel_shape,
                    &pad_head,
                    &d.strides,
                    &d.dilations,
                    &out_dims,
                    x_zp,
                );
                &col
            };
            // Bounded: a per-channel `w_zps` holds `m = group * m_per_group`.
            let w_group_zps = if w_zps.len() == 1 {
                &w_zps[..]
            } else {
                &w_zps[g * m_per_group..(g + 1) * m_per_group]
            };
            let y_off = (ni * m + g * m_per_group) * out_spatial;
            let y_group = &mut y[y_off..y_off + m_per_group * out_spatial];
            qgemm_transposed(
                isa,
                out_spatial,
                X::qa(col_slice),
                x_zp_i32,
                w_packed,
                w_group_zps,
                y_group,
            )
            .map_err(cpu_err)?;
        }
    }
    crate::ops::arena::give_back(col);

    y_tensor(y)
}

/// ConvInteger. A W the session prepacked runs from that packing alone.
pub(crate) fn conv_integer(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    if let Some(packed) = &node.cache.packed_b {
        let ws = &node.cache.weight_shape[..];
        return match (x, packed.is_signed()) {
            (Tensor::U8(xa), false) => conv_integer_typed::<_, u8>(node, xa, ws, None, inputs),
            (Tensor::U8(xa), true) => conv_integer_typed::<_, i8>(node, xa, ws, None, inputs),
            (Tensor::I8(xa), false) => conv_integer_typed::<_, u8>(node, xa, ws, None, inputs),
            (Tensor::I8(xa), true) => conv_integer_typed::<_, i8>(node, xa, ws, None, inputs),
            _ => Err(TurbonnxError::Type(format!(
                "ConvInteger only supports U8 or I8 inputs, got {:?} for X",
                x.dtype()
            ))),
        };
    }
    let w = Node::input(inputs, 1)?;
    match (x, w) {
        (Tensor::U8(xa), Tensor::U8(wa)) => {
            conv_integer_typed(node, xa, wa.shape(), Some(wa), inputs)
        }
        (Tensor::U8(xa), Tensor::I8(wa)) => {
            conv_integer_typed(node, xa, wa.shape(), Some(wa), inputs)
        }
        (Tensor::I8(xa), Tensor::U8(wa)) => {
            conv_integer_typed(node, xa, wa.shape(), Some(wa), inputs)
        }
        (Tensor::I8(xa), Tensor::I8(wa)) => {
            conv_integer_typed(node, xa, wa.shape(), Some(wa), inputs)
        }
        _ => Err(TurbonnxError::Type(format!(
            "ConvInteger only supports U8 or I8 inputs, got {:?} and {:?}",
            x.dtype(),
            w.dtype()
        ))),
    }
}
