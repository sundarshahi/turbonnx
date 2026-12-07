// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/nn/conv.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Conv: grouped im2col + `sgemm`, N-d, F32 only; 2-D depthwise runs a
//! direct kernel.

use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{Epilogue, depthwise_conv2d_f32};

use super::geometry::{
    check_bias_shape, check_conv_channels, check_sgemm_dims, conv_pads_and_output_shape,
    conv_prelude, parse_group, window_2d,
};
use super::im2col::im2col_into;
use crate::error::Result;
use crate::ops::matmul::sgemm;
use crate::ops::{Node, checked_product, try_filled_vec};
use crate::tensor::Tensor;

pub(crate) fn conv(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let (y, _) = conv_epilogue(node, inputs, None, Epilogue::None)?;
    Ok(vec![y])
}

/// `Conv<float>::Compute` (`conv.cc`): grouped im2col + `sgemm`, N-d
/// through the shared `im2col_into`. One scratch column buffer is
/// allocated once and reused across every `(batch, group)` pair; when the
/// kernel is all-1s with unit stride/dilation and no padding, `im2col` is
/// skipped entirely and the input slice is handed to `sgemm` directly --
/// ORT's own fast path (`conv.cc`'s `HasStridesOneAndNoPadding` check).
///
/// Each group's output rows get `act(y + bias + z)` right after its
/// `sgemm` (`Epilogue::apply_rows`, threaded over independent chunks like
/// the standalone ops): the bias, then `z`'s element, then the activation,
/// the same f32 operations in the same order as separate Conv, Add and
/// activation nodes. `z` applies only when it has
/// exactly the output's shape and the output is 4-D (ORT's FusedConv
/// condition); otherwise neither `z` nor `act` is applied and the flag
/// returned is false, so the caller can run them unfused.
///
/// A 2-D depthwise conv (`group == C == M`) that `window_2d` covers skips
/// all of that for `turbonnx_cpu::depthwise_conv2d_f32`: a direct sliding
/// window, threaded over `(n, c)` planes or bands of output rows, applying
/// the same bias, `z` and activation to each few rows as they finish.
pub(crate) fn conv_epilogue(
    node: &Node,
    inputs: &[Option<&Tensor>],
    z: Option<&ArrayD<f32>>,
    act: Epilogue,
) -> Result<(Tensor, bool)> {
    let p = conv_prelude("Conv", node, inputs)?;

    let x_shape = p.xa.shape().to_vec();
    let w_shape = p.wa.shape().to_vec();
    let (n, c, m) = (x_shape[0], x_shape[1], w_shape[0]);
    let group = parse_group("Conv", node)?;
    check_conv_channels("Conv", c, w_shape[1], m, group)?;
    check_bias_shape("Conv", p.bias, m)?;

    let (pad_head, pad_tail, out_dims) = conv_pads_and_output_shape(
        "Conv",
        node,
        &p.in_dims,
        &p.kernel_shape,
        &p.strides,
        &p.dilations,
    )?;

    let mut shape = vec![n, m];
    shape.extend_from_slice(&out_dims);
    let fused = z.is_none_or(|z| shape.len() == 4 && z.shape() == shape.as_slice());
    let z = z.filter(|_| fused).map(|z| z.as_standard_layout());
    let z_data = z
        .as_ref()
        .map(|z| z.as_slice().expect("standard layout is contiguous"));
    let act = if fused { act } else { Epilogue::None };

    let c_per_group = c / group;
    let m_per_group = m / group;
    let in_spatial = checked_product("Conv", &p.in_dims)?;
    let out_spatial = checked_product("Conv", &out_dims)?;
    let kernel_size = checked_product("Conv", &p.kernel_shape)?;
    let kernel_dim = checked_product("Conv", &[c_per_group, kernel_size])?;
    let w_group_size = checked_product("Conv", &[m_per_group, kernel_dim])?;

    let y_len = checked_product("Conv", &[n, m, out_spatial])?;
    let mut y = try_filled_vec("Conv", y_len, 0.0f32)?;

    let x_cow = p.xa.as_standard_layout();
    let x_data = x_cow.as_slice().expect("standard layout is contiguous");
    let w_cow = p.wa.as_standard_layout();
    let w_data = w_cow.as_slice().expect("standard layout is contiguous");
    let b_cow = p.bias.map(|b| b.as_standard_layout());
    let b_data = b_cow
        .as_ref()
        .map(|b| b.as_slice().expect("standard layout is contiguous"));

    // Depthwise (one filter per channel) 2-D: the direct kernel, with the
    // epilogue fused per few output rows.
    let depthwise = group == c && m == c;
    if let Some(g) = depthwise
        .then(|| {
            window_2d(
                n,
                c,
                &p.in_dims,
                &p.kernel_shape,
                &p.strides,
                &p.dilations,
                &pad_head,
                &pad_tail,
                &out_dims,
            )
        })
        .flatten()
    {
        depthwise_conv2d_f32(x_data, w_data, b_data, z_data, &g, act, &mut y);
        crate::ops::count_direct();
        let y = ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape");
        return Ok((Tensor::F32(y), fused));
    }

    let fast_path = kernel_size == 1
        && p.strides.iter().all(|&s| s == 1)
        && pad_head.iter().all(|&ph| ph == 0)
        && pad_tail.iter().all(|&pt| pt == 0)
        && p.dilations.iter().all(|&d| d == 1);
    let col_len = checked_product("Conv", &[kernel_dim, out_spatial])?;
    let mut col_buffer: Vec<f32> = if fast_path {
        Vec::new()
    } else {
        try_filled_vec("Conv", col_len, 0.0f32)?
    };

    // Bounded: each offset below ends at most at the full length of its
    // buffer -- `x` (`n * c * in_spatial`, a real tensor), `W` (`group *
    // w_group_size`, a real tensor), `y` (`y_len`, checked above) or `z`
    // (`y`'s shape, checked above).
    for ni in 0..n {
        for g in 0..group {
            let x_off = (ni * c + g * c_per_group) * in_spatial;
            let x_group = &x_data[x_off..x_off + c_per_group * in_spatial];
            let col_slice: &[f32] = if fast_path {
                x_group
            } else {
                im2col_into(
                    &mut col_buffer,
                    x_group,
                    c_per_group,
                    &p.in_dims,
                    &p.kernel_shape,
                    &pad_head,
                    &p.strides,
                    &p.dilations,
                    &out_dims,
                    0.0,
                );
                &col_buffer
            };
            let w_group = &w_data[g * w_group_size..(g + 1) * w_group_size];
            let y_off = (ni * m + g * m_per_group) * out_spatial;
            let y_group = &mut y[y_off..y_off + m_per_group * out_spatial];
            check_sgemm_dims(
                "Conv",
                m_per_group,
                out_spatial,
                kernel_dim,
                w_group,
                col_slice,
                y_group,
            )?;
            sgemm(
                m_per_group,
                out_spatial,
                kernel_dim,
                w_group,
                false,
                col_slice,
                false,
                y_group,
                1.0,
                0.0,
            );
            act.apply_rows(
                y_group,
                out_spatial,
                b_data.map(|b| &b[g * m_per_group..(g + 1) * m_per_group]),
                z_data.map(|z| &z[y_off..y_off + m_per_group * out_spatial]),
            );
        }
    }

    let y = ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape");
    Ok((Tensor::F32(y), fused))
}
