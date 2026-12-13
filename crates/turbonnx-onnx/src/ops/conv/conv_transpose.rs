// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/nn/conv_transpose.cc,
// onnxruntime/core/providers/cpu/nn/conv_transpose_attributes.h. Copyright (c)
// Microsoft Corporation. Licensed under the MIT License.

//! ConvTranspose: `sgemm` + `col2im`, grouped, N-d, F32 only.

use std::borrow::Cow;

use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{MatA, MatB, Sgemm};

use super::geometry::{
    add_bias, check_bias_shape, conv_prelude, conv_transpose_pad_and_output, non_negative_dims,
    parse_auto_pad_and_raw_pads, parse_group,
};
use super::im2col::col2im_into;
use crate::error::{Result, TurbonnxError};
use crate::onnx::NodeProto;
use crate::ops::matmul::{own_sgemm, sgemm_cols};
use crate::ops::quant::cpu_err;
use crate::ops::{Node, checked_product, shape_overflow, try_reserved_vec};
use crate::tensor::Tensor;

/// Each group's `W^T`, `[kernel_dim, c_per_group]`, the groups in order, from W's
/// `[group * c_per_group, kernel_dim]` values, appended to `wt` (reserved by the caller).
fn transpose_w(w: &[f32], group: usize, c_per_group: usize, kernel_dim: usize, wt: &mut Vec<f32>) {
    let w_group_size = c_per_group * kernel_dim;
    for w_group in w.chunks_exact(w_group_size.max(1)).take(group) {
        for r in 0..kernel_dim {
            wt.extend(w_group[r..].iter().step_by(kernel_dim).take(c_per_group));
        }
    }
}

/// A ConvTranspose's constant F32 W (`[C, M / group, k...]`) as `transpose_w` gives it, done
/// once at load (`NodeCache::conv_t`), or `None` when W's shape or `group` is not one a run
/// could take.
pub(crate) fn pack_conv_transpose_w(proto: &NodeProto, weight: &Tensor) -> Option<Vec<f32>> {
    let Tensor::F32(w) = weight else {
        return None;
    };
    let shape = w.shape();
    let group = proto
        .attribute
        .iter()
        .find(|a| a.name == "group")
        .map_or(1, |a| a.i);
    let group = usize::try_from(group).ok().filter(|&g| g > 0)?;
    if shape.len() < 3 || shape[0] % group != 0 {
        return None;
    }
    let kernel_dim = shape[1..]
        .iter()
        .try_fold(1usize, |a, &d| a.checked_mul(d))?;
    let w = w.as_standard_layout();
    let mut wt = Vec::new();
    wt.try_reserve_exact(w.len()).ok()?;
    transpose_w(w.as_slice()?, group, shape[0] / group, kernel_dim, &mut wt);
    Some(wt)
}

/// `ConvTranspose<float>::DoConvTranspose` (`conv_transpose.cc`): a
/// weight-term `sgemm` (`W` transposed times `X`) followed by `col2im`
/// scatter-add into `Y`, grouped, N-d. The weight-term scratch buffer is
/// allocated once and reused across every `(batch, group)` pair. A constant W
/// the session transposed at load (`NodeCache::conv_t`) runs from that copy alone.
pub(crate) fn conv_transpose(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let held = node.cache.conv_t.as_deref();
    let held_shape = held.map(|_| &node.cache.weight_shape[..]);
    let p = conv_prelude("ConvTranspose", node, inputs, held_shape)?;

    let x_shape = p.xa.shape().to_vec();
    let w_shape = p.w_shape.clone();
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
    check_bias_shape("ConvTranspose", p.bias, m)?;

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

    let (auto_pad, raw_pads) = parse_auto_pad_and_raw_pads("ConvTranspose", node, rank)?;
    let mut pad_head_i = raw_pads[..rank].to_vec();
    let mut pad_tail_i = raw_pads[rank..].to_vec();

    let explicit_output_shape = node.attr_ints("output_shape");
    // Bounded: `rank` is a real `Vec` length, so `rank + 2` (and `d + 2`
    // below, with `d < rank`) fits `usize`.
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
    // ORT checks a zero spatial input dim ONLY when `output_shape` was
    // given explicitly (`conv_transpose_attributes.h:316-319`): a crafted
    // `output_shape` can make the derived-input consistency check below
    // pass even with `in_dim = 0` (see
    // `conv_transpose_zero_input_dim_is_err_not_panic`), so that branch
    // needs its own explicit guard. Without an explicit
    // `output_shape`, a zero input dim is a legitimate (if degenerate)
    // input -- ORT runs the ordinary output-size formula and produces an
    // all-zero output of the size that formula gives.
    if explicit_output_shape.is_some() {
        for (d, &dim) in p.in_dims.iter().enumerate() {
            if dim == 0 {
                return Err(TurbonnxError::Shape(format!(
                    "ConvTranspose: input spatial dimension must be positive, got 0 at dim {d}"
                )));
            }
        }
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
    // A 2-D kernel equal to its stride, with no pad, dilation or output padding (the 2x2
    // stride-2 upsamplers): each output takes exactly one GEMM value, so the rows go straight
    // to their places (depth to space), with the bias, and `y` is never zero-filled.
    let direct = rank == 2
        && p.kernel_shape == p.strides
        && p.dilations.iter().all(|&d| d == 1)
        && pad_head.iter().all(|&ph| ph == 0)
        && (0..rank).all(|d| out_dims[d] == p.in_dims[d] * p.kernel_shape[d]);
    let mut y: Vec<f32> = try_reserved_vec("ConvTranspose", y_len)?;
    if !direct {
        // `col2im_into` adds into zeros.
        y.resize(y_len, 0.0);
    }

    let x_cow = p.xa.as_standard_layout();
    let x_data = x_cow.as_slice().expect("standard layout is contiguous");
    let w_len = checked_product("ConvTranspose", &[group, w_group_size])?;
    // Each group's `W^T`, `[kernel_dim, c_per_group]`: held from load, or transposed once here
    // rather than by the GEMM for every block of columns it runs.
    let wt: Cow<[f32]> = match (held, p.wa) {
        (Some(wt), _) => Cow::Borrowed(wt),
        (None, Some(wa)) => {
            let w_cow = wa.as_standard_layout();
            let w_data = w_cow.as_slice().expect("standard layout is contiguous");
            if w_data.len() < w_len {
                return Err(TurbonnxError::Shape(
                    "ConvTranspose: W is smaller than its shape says".to_string(),
                ));
            }
            let mut wt = try_reserved_vec("ConvTranspose", w_len)?;
            transpose_w(w_data, group, c_per_group, kernel_dim, &mut wt);
            Cow::Owned(wt)
        }
        (None, None) => return Err(TurbonnxError::Model("ConvTranspose: no W".to_string())),
    };
    if wt.len() < w_len || x_data.len() < checked_product("ConvTranspose", &[n, c, in_spatial])? {
        return Err(TurbonnxError::Shape(
            "ConvTranspose: X or W is smaller than its shape says".to_string(),
        ));
    }
    let bias = p.bias.map(|b| b.as_standard_layout());
    let bias = bias
        .as_ref()
        .map(|b| b.as_slice().expect("standard layout is contiguous"));

    let col_len = checked_product("ConvTranspose", &[kernel_dim, in_spatial])?;
    // Never zero-filled: each GEMM writes all of it (beta 0) before it is read.
    let mut col_buffer: Vec<f32> = try_reserved_vec("ConvTranspose", col_len)?;
    let own = own_sgemm(node, kernel_dim, in_spatial);

    // Bounded: each offset below ends at most at the full length of its
    // buffer -- `x` (`n * c * in_spatial`, checked above), `W^T` (`group *
    // w_group_size`) or `y` (`y_len`).
    for ni in 0..n {
        for g in 0..group {
            let x_off = (ni * c + g * c_per_group) * in_spatial;
            let x_group = &x_data[x_off..x_off + c_per_group * in_spatial];
            let wt_group = &wt[g * w_group_size..(g + 1) * w_group_size];
            // col_buffer[kernel_dim, in_spatial] = W_group^T . X_group
            let dst = col_buffer.as_mut_ptr();
            if own {
                let gemm = Sgemm {
                    m: kernel_dim,
                    n: in_spatial,
                    k: c_per_group,
                    alpha: 1.0,
                    a: MatA {
                        data: wt_group,
                        ld: c_per_group,
                        trans: false,
                    },
                    b: MatB::Plain {
                        data: x_group,
                        ld: in_spatial,
                        trans: false,
                    },
                    beta: 0.0,
                    epilogue: None,
                    parallel: true,
                };
                // SAFETY: `col_buffer` has room for `kernel_dim * in_spatial` values, row stride
                // `in_spatial`, and nothing else touches it during the call.
                unsafe { gemm.run_raw(dst, in_spatial) }.map_err(cpu_err)?;
            } else {
                // SAFETY: as above.
                unsafe {
                    sgemm_cols(
                        kernel_dim,
                        in_spatial,
                        c_per_group,
                        wt_group,
                        c_per_group,
                        x_group,
                        in_spatial,
                        dst,
                        in_spatial,
                        gemm::Parallelism::Rayon(0),
                    );
                }
            }
            // SAFETY: the GEMM has written all `col_len` values (none when a dim is 0 and so
            // `col_len` is 0).
            let col = unsafe { std::slice::from_raw_parts(col_buffer.as_ptr(), col_len) };

            let y_off = (ni * m + g * m_per_group) * out_spatial;
            if direct {
                let y_group = &mut y.spare_capacity_mut()[y_off..y_off + m_per_group * out_spatial];
                depth_to_space(
                    y_group,
                    col,
                    &p.kernel_shape,
                    &p.in_dims,
                    bias.map(|b| &b[g * m_per_group..(g + 1) * m_per_group]),
                );
                continue;
            }
            col2im_into(
                &mut y[y_off..y_off + m_per_group * out_spatial],
                col,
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
    crate::ops::arena::give_back(col_buffer);
    if let Cow::Owned(wt) = wt {
        crate::ops::arena::give_back(wt);
    }
    if direct {
        // SAFETY: `depth_to_space` wrote every element of every `(batch, group)` block, and
        // the blocks cover `y_len` (`out_spatial = in_spatial * kh * kw`).
        unsafe { y.set_len(y_len) };
    } else {
        add_bias(&mut y, p.bias, n, m, out_spatial);
    }

    let mut shape = vec![n, m];
    shape.extend_from_slice(&out_dims);
    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape"),
    )])
}

/// One `(batch, group)` block of a kernel-equals-stride 2-D ConvTranspose: `col` row
/// `(mi * kh + ky) * kw + kx`, column `iy * w + ix` goes to output `mi`, `(iy * kh + ky,
/// ix * kw + kx)`, as `(0 + v) + bias[mi]`: the bits of col2im's add into zeros, then
/// `add_bias`.
fn depth_to_space(
    y: &mut [std::mem::MaybeUninit<f32>],
    col: &[f32],
    kernel: &[usize],
    in_dims: &[usize],
    bias: Option<&[f32]>,
) {
    let (kh, kw, h, w) = (kernel[0], kernel[1], in_dims[0], in_dims[1]);
    let (ow, in_spatial) = (w * kw, h * w);
    for (mi, plane) in y.chunks_exact_mut(h * kh * ow).enumerate() {
        let b = bias.map(|b| b[mi]);
        for ky in 0..kh {
            for kx in 0..kw {
                let row = &col[((mi * kh + ky) * kw + kx) * in_spatial..][..in_spatial];
                for (iy, src) in row.chunks_exact(w).enumerate() {
                    let dst = &mut plane[(iy * kh + ky) * ow + kx..];
                    for (ix, &v) in src.iter().enumerate() {
                        let v = 0.0 + v;
                        dst[ix * kw].write(b.map_or(v, |b| v + b));
                    }
                }
            }
        }
    }
}
