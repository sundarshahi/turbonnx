// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/nn/conv_transpose.cc,
// onnxruntime/core/providers/cpu/nn/conv_transpose_attributes.h. Copyright (c)
// Microsoft Corporation. Licensed under the MIT License.

//! ConvTranspose: `sgemm` + `col2im`, grouped, N-d, F32 only.

use ndarray::{ArrayD, IxDyn};

use super::geometry::{
    add_bias, check_sgemm_dims, checked_product, conv_prelude, conv_transpose_pad_and_output,
    non_negative_dims, parse_auto_pad, parse_group, parse_raw_pads, reject_pads_and_auto_pad,
    shape_overflow, try_filled_vec,
};
use super::im2col::col2im_into;
use crate::error::{Result, TurbonnxError};
use crate::ops::Node;
use crate::ops::matmul::sgemm;
use crate::tensor::Tensor;

/// `ConvTranspose<float>::DoConvTranspose` (`conv_transpose.cc`): a
/// weight-term `sgemm` (`W` transposed times `X`) followed by `col2im`
/// scatter-add into `Y`, grouped, N-d. The weight-term scratch buffer is
/// allocated once and reused across every `(batch, group)` pair.
pub(crate) fn conv_transpose(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let p = conv_prelude("ConvTranspose", node, inputs)?;

    // ORT requires every spatial input dim to be positive unconditionally
    // (M6): without this, an explicit `output_shape` combined with
    // `output_padding = 0` can make a 0-length input dim pass through
    // the pad/output-size math below without ever being rejected.
    for (d, &dim) in p.in_dims.iter().enumerate() {
        if dim == 0 {
            return Err(TurbonnxError::Shape(format!(
                "ConvTranspose: input spatial dimension must be positive, got 0 at dim {d}"
            )));
        }
    }

    let x_shape = p.xa.shape().to_vec();
    let w_shape = p.wa.shape().to_vec();
    let group = parse_group("ConvTranspose", node)?;
    let (n, c) = (x_shape[0], x_shape[1]);
    let w_channels = w_shape[0];
    if w_channels != c {
        return Err(TurbonnxError::Model(format!(
            "ConvTranspose: filter channel count ({w_channels}) does not equal input channels ({c})"
        )));
    }
    if c % group != 0 {
        return Err(TurbonnxError::Model(format!(
            "ConvTranspose: input channels C ({c}) is not divisible by group ({group})"
        )));
    }
    let m_per_group = w_shape[1];
    let m = m_per_group
        .checked_mul(group)
        .ok_or_else(|| shape_overflow("ConvTranspose"))?;
    if let Some(ba) = p.bias
        && (ba.ndim() != 1 || ba.len() != m)
    {
        return Err(TurbonnxError::Shape(format!(
            "ConvTranspose: bias must be a 1-D tensor of size {m} (output channels), got {:?}",
            ba.shape()
        )));
    }

    let rank = p.kernel_shape.len();
    let output_padding = non_negative_dims("ConvTranspose", "output_padding", node, rank)?;
    for (d, &op_d) in output_padding.iter().enumerate() {
        let limit = p.strides[d].max(p.dilations[d]);
        if op_d >= limit {
            return Err(TurbonnxError::Model(format!(
                "ConvTranspose: output_padding[{d}] ({op_d}) must be less than max(stride, dilation) ({limit})"
            )));
        }
    }

    let auto_pad = parse_auto_pad(node)?;
    reject_pads_and_auto_pad("ConvTranspose", node, auto_pad)?;
    let raw_pads = parse_raw_pads("ConvTranspose", node, rank)?;
    for &v in &raw_pads {
        if v < 0 {
            return Err(TurbonnxError::Model(format!(
                "ConvTranspose: negative pad {v}"
            )));
        }
    }
    let mut pad_head_i = raw_pads[..rank].to_vec();
    let mut pad_tail_i = raw_pads[rank..].to_vec();

    let explicit_output_shape = node.attr_ints("output_shape");
    if let Some(os) = &explicit_output_shape
        && os.len() != rank
        && os.len() != rank + 2
    {
        return Err(TurbonnxError::Model(format!(
            "ConvTranspose: output_shape has {} elements, expected {rank} or {}",
            os.len(),
            rank + 2
        )));
    }

    let mut out_dims = vec![0usize; rank];
    for d in 0..rank {
        let (in_d, stride, kernel, dilation, adj) = (
            p.in_dims[d] as i64,
            p.strides[d] as i64,
            p.kernel_shape[d] as i64,
            p.dilations[d] as i64,
            output_padding[d] as i64,
        );
        let requested = explicit_output_shape
            .as_ref()
            .map(|os| if os.len() == rank { os[d] } else { os[d + 2] });
        let mut ph = pad_head_i[d];
        let mut pt = pad_tail_i[d];
        let out = conv_transpose_pad_and_output(
            in_d, stride, kernel, dilation, adj, auto_pad, requested, &mut ph, &mut pt,
        )?;
        if ph < 0 || pt < 0 {
            return Err(TurbonnxError::Model(format!(
                "ConvTranspose: negative pad ({ph}, {pt})"
            )));
        }
        if out <= 0 {
            return Err(TurbonnxError::Shape(format!(
                "ConvTranspose: computed output dimension is <= 0 for spatial dim {d}"
            )));
        }
        pad_head_i[d] = ph;
        pad_tail_i[d] = pt;
        out_dims[d] = out as usize;
    }
    // `col2im_into` only needs the head pad (see `im2col.rs`'s own `pads`
    // convention), so `pad_tail_i` -- fully validated above -- has
    // nothing left to feed.
    let pad_head = pad_head_i;

    let c_per_group = c / group;
    let in_spatial = checked_product("ConvTranspose", &p.in_dims)?;
    let out_spatial = checked_product("ConvTranspose", &out_dims)?;
    let kernel_size = checked_product("ConvTranspose", &p.kernel_shape)?;
    let kernel_dim = checked_product("ConvTranspose", &[m_per_group, kernel_size])?;
    let w_group_size = checked_product("ConvTranspose", &[c_per_group, kernel_dim])?;

    let y_len = checked_product("ConvTranspose", &[n, m, out_spatial])?;
    let mut y = try_filled_vec("ConvTranspose", y_len, 0.0f32)?;

    let x_cow = p.xa.as_standard_layout();
    let x_data = x_cow.as_slice().expect("standard layout is contiguous");
    let w_cow = p.wa.as_standard_layout();
    let w_data = w_cow.as_slice().expect("standard layout is contiguous");

    let col_len = checked_product("ConvTranspose", &[kernel_dim, in_spatial])?;
    let mut col_buffer = try_filled_vec("ConvTranspose", col_len, 0.0f32)?;

    for ni in 0..n {
        for g in 0..group {
            let x_off = (ni * c + g * c_per_group) * in_spatial;
            let x_group = &x_data[x_off..x_off + c_per_group * in_spatial];
            let w_off = g * w_group_size;
            let w_group = &w_data[w_off..w_off + w_group_size];
            // col_buffer[kernel_dim, in_spatial] = W_group^T . X_group
            check_sgemm_dims(
                "ConvTranspose",
                kernel_dim,
                in_spatial,
                c_per_group,
                w_group,
                x_group,
                &col_buffer,
            )?;
            sgemm(
                kernel_dim,
                in_spatial,
                c_per_group,
                w_group,
                true,
                x_group,
                false,
                &mut col_buffer,
                1.0,
                0.0,
            );

            let y_off = (ni * m + g * m_per_group) * out_spatial;
            let y_group = &mut y[y_off..y_off + m_per_group * out_spatial];
            col2im_into(
                y_group,
                &col_buffer,
                m_per_group,
                &out_dims,
                &p.kernel_shape,
                &pad_head,
                &p.strides,
                &p.dilations,
                &p.in_dims,
            );
        }
    }
    add_bias(&mut y, p.bias, n, m, out_spatial);

    let mut shape = vec![n, m];
    shape.extend_from_slice(&out_dims);
    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape"),
    )])
}
