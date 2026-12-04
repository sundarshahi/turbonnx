// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/nn/conv.cc,
// onnxruntime/core/providers/cpu/nn/conv_attributes.h,
// onnxruntime/core/providers/cpu/nn/conv_transpose.cc,
// onnxruntime/core/providers/cpu/nn/conv_transpose_attributes.h,
// onnxruntime/core/providers/cpu/nn/pool.cc,
// onnxruntime/core/providers/cpu/nn/pool_attributes.h,
// onnxruntime/core/providers/cpu/nn/pool_functors.h,
// onnxruntime/core/providers/common.h. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! Conv and ConvTranspose (`im2col`/`col2im` + `sgemm`, grouped, N-d) and
//! MaxPool/AveragePool (direct N-d loops, no MLAS fast path). Conv,
//! ConvTranspose and AveragePool are F32 only; MaxPool also takes I8/U8
//! (its vendored node tests use uint8, and ORT's own kernel enables int8
//! too from opset 12).
//!
//! `im2col` is `pub(crate)` with the exact signature Task 10's ConvInteger
//! reuses, passing its zero point as `pad_value`. Its `pads` parameter is
//! the *head* pad per spatial dim only (length = rank): that's all a
//! gather needs to locate the input relative to the (already-computed)
//! output grid, matching `math::Im2col`'s own N-d generic overload in
//! ORT's `math_cpu.cc`, which likewise only ever reads `pad[d]` (never the
//! tail half) despite being handed the full `ConvPadVector`.
//!
//! ponytail: this is a plain gather/scatter double loop over `(channel *
//! kernel position, output position)`, not ORT's contiguous-run-copy fast
//! path -- it copies the input once per conv (`O(channels * kernel_size *
//! output_size)`, the same asymptotic cost ORT's own fallback path pays).
//! M2 ports MLAS direct/NCHWc conv if that copy shows up in a profile.

use ndarray::{ArrayD, IxDyn};

use super::Node;
use super::matmul::{sgemm, unravel};
use crate::error::{Result, TurbonnxError};
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// Shared small helpers: `auto_pad`, checked products, attribute parsing.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AutoPad {
    NotSet,
    Valid,
    SameUpper,
    SameLower,
}

fn parse_auto_pad(node: &Node) -> Result<AutoPad> {
    match node.attr_s("auto_pad").as_deref() {
        None | Some("") | Some("NOTSET") => Ok(AutoPad::NotSet),
        Some("VALID") => Ok(AutoPad::Valid),
        Some("SAME_UPPER") => Ok(AutoPad::SameUpper),
        Some("SAME_LOWER") => Ok(AutoPad::SameLower),
        Some(other) => Err(TurbonnxError::Model(format!(
            "unknown auto_pad value {other:?}"
        ))),
    }
}

fn shape_overflow(op: &str) -> TurbonnxError {
    TurbonnxError::Shape(format!("{op}: a size calculation overflows"))
}

/// Checked total element count of `dims` -- `Err(Shape)` instead of a
/// capacity-overflow panic on the later allocation.
fn checked_product(op: &str, dims: &[usize]) -> Result<usize> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| shape_overflow(op))
}

fn parse_group(op: &str, node: &Node) -> Result<usize> {
    let g = node.attr_i("group").unwrap_or(1);
    match usize::try_from(g) {
        Ok(0) | Err(_) => Err(TurbonnxError::Model(format!(
            "{op}: group must be positive, got {g}"
        ))),
        Ok(g) => Ok(g),
    }
}

/// `ComputeKernelShape` (`conv_attributes.h`): `kernel_shape` from the
/// attribute if present (checked against `W`'s own spatial dims), else
/// inferred directly from them.
fn kernel_shape_from(op: &str, node: &Node, w_shape: &[usize]) -> Result<Vec<usize>> {
    match node.attr_ints("kernel_shape") {
        Some(ks) => {
            if ks.len() + 2 != w_shape.len() {
                return Err(TurbonnxError::Shape(format!(
                    "{op}: kernel_shape {ks:?} is not compatible with W {w_shape:?}"
                )));
            }
            ks.into_iter()
                .enumerate()
                .map(|(i, v)| {
                    if v <= 0 || v as usize != w_shape[i + 2] {
                        Err(TurbonnxError::Shape(format!(
                            "{op}: kernel_shape is not compatible with W {w_shape:?}"
                        )))
                    } else {
                        Ok(v as usize)
                    }
                })
                .collect()
        }
        None => Ok(w_shape[2..].to_vec()),
    }
}

/// `strides`/`dilations`: default to all-ones (length = `rank`) when the
/// attribute is absent or empty, otherwise every value must be positive --
/// a 0 or negative stride/dilation is a model error, never a panic.
fn positive_dims(op: &str, name: &str, node: &Node, rank: usize) -> Result<Vec<usize>> {
    let raw = node.attr_ints(name).unwrap_or_default();
    let values = if raw.is_empty() {
        vec![1i64; rank]
    } else {
        raw
    };
    if values.len() != rank {
        return Err(TurbonnxError::Model(format!(
            "{op}: {name} length {} does not match the spatial rank {rank}",
            values.len()
        )));
    }
    values
        .into_iter()
        .map(|v| {
            if v <= 0 {
                Err(TurbonnxError::Model(format!(
                    "{op}: {name} values must be positive, got {v}"
                )))
            } else {
                Ok(v as usize)
            }
        })
        .collect()
}

/// `output_padding`: defaults to all-zeros, otherwise every value must be
/// non-negative.
fn non_negative_dims(op: &str, name: &str, node: &Node, rank: usize) -> Result<Vec<usize>> {
    let raw = node.attr_ints(name).unwrap_or_default();
    let values = if raw.is_empty() {
        vec![0i64; rank]
    } else {
        raw
    };
    if values.len() != rank {
        return Err(TurbonnxError::Model(format!(
            "{op}: {name} length {} does not match the spatial rank {rank}",
            values.len()
        )));
    }
    values
        .into_iter()
        .map(|v| {
            usize::try_from(v).map_err(|_| {
                TurbonnxError::Model(format!("{op}: {name} must be non-negative, got {v}"))
            })
        })
        .collect()
}

fn row_major_flat(pos: &[usize], dims: &[usize]) -> usize {
    let mut idx = 0usize;
    for d in 0..pos.len() {
        idx = idx * dims[d] + pos[d];
    }
    idx
}

fn column_major_flat(pos: &[usize], dims: &[usize]) -> usize {
    let mut idx = 0usize;
    let mut stride = 1usize;
    for d in 0..pos.len() {
        idx += pos[d] * stride;
        stride *= dims[d];
    }
    idx
}

// ---------------------------------------------------------------------------
// im2col / col2im.

/// Fills `dst` (already sized `channels * kernel_size * out_spatial`, row-
/// major `[channel, kernel-position, output-position]` -- the layout
/// `sgemm`'s `B` operand needs against `W` reshaped `[M/group,
/// kernel_dim]`) with padding fallback; the workhorse behind both the
/// public, allocating `im2col` and Conv's own reused scratch buffer.
#[allow(clippy::too_many_arguments)]
fn im2col_into<T: Copy>(
    dst: &mut [T],
    x: &[T],
    channels: usize,
    in_dims: &[usize],
    kernel: &[usize],
    pads: &[usize],
    strides: &[usize],
    dilations: &[usize],
    out_dims: &[usize],
    pad_value: T,
) {
    let rank = in_dims.len();
    let kernel_size: usize = kernel.iter().product();
    let in_spatial: usize = in_dims.iter().product();
    let out_spatial: usize = out_dims.iter().product();

    for c in 0..channels {
        let x_c = &x[c * in_spatial..(c + 1) * in_spatial];
        for k in 0..kernel_size {
            let k_pos = unravel(k, kernel);
            let row = &mut dst
                [(c * kernel_size + k) * out_spatial..(c * kernel_size + k + 1) * out_spatial];
            for (o, slot) in row.iter_mut().enumerate() {
                let o_pos = unravel(o, out_dims);
                let mut idx = 0usize;
                let mut valid = true;
                for d in 0..rank {
                    let coord = o_pos[d] * strides[d] + k_pos[d] * dilations[d];
                    match coord.checked_sub(pads[d]) {
                        Some(c2) if c2 < in_dims[d] => idx = idx * in_dims[d] + c2,
                        _ => {
                            valid = false;
                            break;
                        }
                    }
                }
                *slot = if valid { x_c[idx] } else { pad_value };
            }
        }
    }
}

/// N-d im2col: gathers `x` (`[channels, in_dims...]`) into the column
/// matrix `sgemm` multiplies against the reshaped weights, filling any
/// position that falls outside `x` with `pad_value`. `pads` is the head
/// pad only (length = `in_dims.len()`); see the module doc for why.
/// Task 10's `ConvInteger` passes its zero point as `pad_value`.
///
/// `Conv`/`ConvTranspose` in this file call the non-allocating
/// `im2col_into`/`col2im_into` instead (the reused-scratch-buffer
/// requirement), so until Task 10 lands this has no caller outside its own
/// unit test below -- hence the explicit `allow` rather than a false
/// "unused" signal.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn im2col<T: Copy>(
    x: &[T],
    channels: usize,
    in_dims: &[usize],
    kernel: &[usize],
    pads: &[usize],
    strides: &[usize],
    dilations: &[usize],
    out_dims: &[usize],
    pad_value: T,
) -> Vec<T> {
    let kernel_size: usize = kernel.iter().product();
    let out_spatial: usize = out_dims.iter().product();
    let mut dst = vec![pad_value; channels * kernel_size * out_spatial];
    im2col_into(
        &mut dst, x, channels, in_dims, kernel, pads, strides, dilations, out_dims, pad_value,
    );
    dst
}

/// Scatter-adds `col` (shape `[channels * kernel_size, free_spatial]`,
/// `sgemm`'s weight-term output) into `dst` (zeroed first, shape
/// `[channels, out_dims...]`) -- the transpose of `im2col`, used by
/// `ConvTranspose` (ORT's `Col2imNd`, generalized to N-d directly here
/// instead of its fast/slow-path split; see the module `ponytail` note).
/// `free_dims` is the Gemm's own free spatial dims (X's spatial shape, the
/// forward-conv input this inverts); `out_dims` is the image scattered
/// into (Y's spatial shape). `pads` is head-only, same convention as
/// `im2col`.
#[allow(clippy::too_many_arguments)]
fn col2im_into(
    dst: &mut [f32],
    col: &[f32],
    channels: usize,
    out_dims: &[usize],
    kernel: &[usize],
    pads: &[usize],
    strides: &[usize],
    dilations: &[usize],
    free_dims: &[usize],
) {
    dst.fill(0.0);
    let rank = out_dims.len();
    let kernel_size: usize = kernel.iter().product();
    let out_spatial: usize = out_dims.iter().product();
    let free_spatial: usize = free_dims.iter().product();

    for c in 0..channels {
        let img_c = &mut dst[c * out_spatial..(c + 1) * out_spatial];
        for k in 0..kernel_size {
            let k_pos = unravel(k, kernel);
            let row = &col
                [(c * kernel_size + k) * free_spatial..(c * kernel_size + k + 1) * free_spatial];
            for (f, &val) in row.iter().enumerate() {
                let f_pos = unravel(f, free_dims);
                let mut idx = 0usize;
                let mut valid = true;
                for d in 0..rank {
                    let coord = f_pos[d] * strides[d] + k_pos[d] * dilations[d];
                    match coord.checked_sub(pads[d]) {
                        Some(c2) if c2 < out_dims[d] => idx = idx * out_dims[d] + c2,
                        _ => {
                            valid = false;
                            break;
                        }
                    }
                }
                if valid {
                    img_c[idx] += val;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Conv.

/// `common.h`'s `ComputeOutputShape`: `in_dim + pad_head + pad_tail -
/// dkernel`, divided through `f64` and truncated -- not plain integer
/// division. ORT genuinely routes this through `double` before the
/// truncating cast to `int64_t`, and that can disagree with integer
/// truncation when the numerator is negative (e.g. numerator=-1,
/// stride=3: the double path gives 0, integer truncation gives 1), so the
/// float round-trip has to stay exactly here to match.
fn conv_output_shape(
    in_dim: i64,
    stride: i64,
    kernel: i64,
    dilation: i64,
    pad_head: i64,
    pad_tail: i64,
) -> Result<i64> {
    let dkernel = dilation
        .checked_mul(kernel - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| shape_overflow("Conv"))?;
    let numerator = in_dim
        .checked_add(pad_head)
        .and_then(|v| v.checked_add(pad_tail))
        .and_then(|v| v.checked_sub(dkernel))
        .ok_or_else(|| shape_overflow("Conv"))?;
    let out = numerator as f64 / stride as f64 + 1.0;
    if !out.is_finite() || out.abs() >= 2f64.powi(63) {
        return Err(shape_overflow("Conv"));
    }
    Ok(out.trunc() as i64)
}

/// `common.h`'s `ComputePad`: NOTSET leaves `pad_head`/`pad_tail`
/// unchanged, VALID zeroes both, and SAME_UPPER/SAME_LOWER (dilation must
/// be 1) pad until the output is `ceil(in_dim / stride)`, splitting
/// head/tail per `SAME_LOWER` rounding the extra pad onto the head instead
/// of the tail.
fn conv_compute_pad(
    in_dim: i64,
    stride: i64,
    kernel: i64,
    dilation: i64,
    auto_pad: AutoPad,
    pad_head: &mut i64,
    pad_tail: &mut i64,
) -> Result<()> {
    match auto_pad {
        AutoPad::NotSet => {}
        AutoPad::Valid => {
            *pad_head = 0;
            *pad_tail = 0;
        }
        AutoPad::SameUpper | AutoPad::SameLower => {
            if dilation != 1 {
                return Err(TurbonnxError::Shape(
                    "Conv: dilation is not supported for auto_pad SAME_UPPER or SAME_LOWER"
                        .to_string(),
                ));
            }
            let legacy_target_size = (in_dim + stride - 1) / stride;
            let mut pad_needed = (legacy_target_size - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(kernel))
                .and_then(|v| v.checked_sub(in_dim))
                .ok_or_else(|| shape_overflow("Conv"))?;
            let actual_out_size =
                conv_output_shape(in_dim, stride, kernel, 1, pad_needed, pad_needed)?;
            if actual_out_size < legacy_target_size {
                pad_needed += 1;
            }
            *pad_head = if auto_pad == AutoPad::SameLower {
                (pad_needed + 1) / 2
            } else {
                pad_needed / 2
            };
            *pad_tail = pad_needed - *pad_head;
        }
    }
    Ok(())
}

/// `ConvAttributes::InferPadsAndOutputShape`: resolves `pads`/`auto_pad`
/// per spatial dim, erroring (never panicking) on a negative pad, an
/// overflowing product, or a kernel too large for the padded input --
/// matching ORT, which errors in that last case rather than returning a
/// 0-size output (`output_dim_size <= 0` in `conv_attributes.h`).
fn conv_pads_and_output_shape(
    op: &str,
    node: &Node,
    in_dims: &[usize],
    kernel_shape: &[usize],
    strides: &[usize],
    dilations: &[usize],
) -> Result<(Vec<usize>, Vec<usize>, Vec<usize>)> {
    let rank = kernel_shape.len();
    let auto_pad = parse_auto_pad(node)?;
    let explicit_pads = node.attr_ints("pads");
    if explicit_pads.is_some() && auto_pad != AutoPad::NotSet {
        return Err(TurbonnxError::Model(format!(
            "{op}: a node has both 'auto_pad' and 'pads' attributes"
        )));
    }
    let mut pads: Vec<i64> = match explicit_pads {
        Some(p) => {
            if p.len() != rank * 2 {
                return Err(TurbonnxError::Model(format!(
                    "{op}: pads length {} does not match 2 * spatial rank {}",
                    p.len(),
                    rank * 2
                )));
            }
            p
        }
        None => vec![0i64; rank * 2],
    };
    for &v in &pads {
        if v < 0 {
            return Err(TurbonnxError::Model(format!("{op}: negative pad {v}")));
        }
    }

    let mut pad_head = vec![0usize; rank];
    let mut pad_tail = vec![0usize; rank];
    let mut out_dims = vec![0usize; rank];
    for d in 0..rank {
        let (in_d, stride, kernel, dilation) = (
            in_dims[d] as i64,
            strides[d] as i64,
            kernel_shape[d] as i64,
            dilations[d] as i64,
        );
        let mut ph = pads[d];
        let mut pt = pads[d + rank];
        conv_compute_pad(in_d, stride, kernel, dilation, auto_pad, &mut ph, &mut pt)?;
        if ph < 0 || pt < 0 {
            return Err(TurbonnxError::Model(format!(
                "{op}: negative pad ({ph}, {pt})"
            )));
        }
        let out = conv_output_shape(in_d, stride, kernel, dilation, ph, pt)?;
        if out <= 0 {
            return Err(TurbonnxError::Shape(format!(
                "{op}: invalid output shape for spatial dim {d} (in={in_d}, kernel={kernel}, stride={stride}, dilation={dilation}, pads=({ph},{pt}))"
            )));
        }
        pads[d] = ph;
        pads[d + rank] = pt;
        pad_head[d] = ph as usize;
        pad_tail[d] = pt as usize;
        out_dims[d] = out as usize;
    }
    Ok((pad_head, pad_tail, out_dims))
}

/// `Conv<float>::Compute` (`conv.cc`): grouped im2col + `sgemm`, N-d
/// through the shared `im2col_into`. One scratch column buffer is
/// allocated once and reused across every `(batch, group)` pair; when the
/// kernel is all-1s with unit stride/dilation and no padding, `im2col` is
/// skipped entirely and the input slice is handed to `sgemm` directly --
/// ORT's own fast path (`conv.cc`'s `HasStridesOneAndNoPadding` check).
pub(crate) fn conv(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let w = Node::input(inputs, 1)?;
    let b = inputs.get(2).copied().flatten();

    let (Tensor::F32(xa), Tensor::F32(wa)) = (x, w) else {
        return Err(TurbonnxError::Type(format!(
            "Conv only supports F32, got {:?} and {:?}",
            x.dtype(),
            w.dtype()
        )));
    };
    let bias = match b {
        None => None,
        Some(Tensor::F32(ba)) => Some(ba),
        Some(other) => {
            return Err(TurbonnxError::Type(format!(
                "Conv: 'B' must be F32, got {:?}",
                other.dtype()
            )));
        }
    };

    if xa.ndim() != wa.ndim() {
        return Err(TurbonnxError::Shape(format!(
            "Conv: X rank {} does not match W rank {}",
            xa.ndim(),
            wa.ndim()
        )));
    }
    if xa.ndim() < 3 {
        return Err(TurbonnxError::Shape(format!(
            "Conv: X must have rank >= 3, got {}",
            xa.ndim()
        )));
    }

    let x_shape = xa.shape().to_vec();
    let w_shape = wa.shape().to_vec();
    let (n, c, m) = (x_shape[0], x_shape[1], w_shape[0]);
    let group = parse_group("Conv", node)?;
    let w_channels = w_shape[1];
    if c != w_channels
        .checked_mul(group)
        .ok_or_else(|| shape_overflow("Conv"))?
    {
        return Err(TurbonnxError::Model(format!(
            "Conv: input channels C ({c}) is not equal to kernel channels ({w_channels}) * group ({group})"
        )));
    }
    if m % group != 0 {
        return Err(TurbonnxError::Model(format!(
            "Conv: output channels M ({m}) is not divisible by group ({group})"
        )));
    }
    if let Some(ba) = bias
        && (ba.ndim() != 1 || ba.len() != m)
    {
        return Err(TurbonnxError::Shape(format!(
            "Conv: bias must be a 1-D tensor of size {m} (output channels), got {:?}",
            ba.shape()
        )));
    }

    let kernel_shape = kernel_shape_from("Conv", node, &w_shape)?;
    let rank = kernel_shape.len();
    let in_dims = x_shape[2..].to_vec();
    if in_dims.len() != rank {
        return Err(TurbonnxError::Shape(format!(
            "Conv: X's spatial rank {} does not match the kernel's {rank}",
            in_dims.len()
        )));
    }
    let strides = positive_dims("Conv", "strides", node, rank)?;
    let dilations = positive_dims("Conv", "dilations", node, rank)?;
    let (pad_head, pad_tail, out_dims) =
        conv_pads_and_output_shape("Conv", node, &in_dims, &kernel_shape, &strides, &dilations)?;

    let c_per_group = c / group;
    let m_per_group = m / group;
    let in_spatial = checked_product("Conv", &in_dims)?;
    let out_spatial = checked_product("Conv", &out_dims)?;
    let kernel_size = checked_product("Conv", &kernel_shape)?;
    let kernel_dim = c_per_group
        .checked_mul(kernel_size)
        .ok_or_else(|| shape_overflow("Conv"))?;

    let y_len = n
        .checked_mul(m)
        .and_then(|v| v.checked_mul(out_spatial))
        .ok_or_else(|| shape_overflow("Conv"))?;
    let mut y = vec![0.0f32; y_len];

    let x_owned = xa.as_standard_layout().into_owned();
    let x_data = x_owned.as_slice().expect("standard layout is contiguous");
    let w_owned = wa.as_standard_layout().into_owned();
    let w_data = w_owned.as_slice().expect("standard layout is contiguous");

    let fast_path = kernel_size == 1
        && strides.iter().all(|&s| s == 1)
        && pad_head.iter().all(|&p| p == 0)
        && pad_tail.iter().all(|&p| p == 0)
        && dilations.iter().all(|&d| d == 1);
    let mut col_buffer = if fast_path {
        Vec::new()
    } else {
        vec![0.0f32; kernel_dim * out_spatial]
    };
    let w_group_size = m_per_group * kernel_dim;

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
                    &in_dims,
                    &kernel_shape,
                    &pad_head,
                    &strides,
                    &dilations,
                    &out_dims,
                    0.0,
                );
                &col_buffer
            };
            let w_group = &w_data[g * w_group_size..(g + 1) * w_group_size];
            let y_off = (ni * m + g * m_per_group) * out_spatial;
            let y_group = &mut y[y_off..y_off + m_per_group * out_spatial];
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
        }
        if let Some(ba) = bias {
            for mi in 0..m {
                let off = (ni * m + mi) * out_spatial;
                let bv = ba[mi];
                for v in &mut y[off..off + out_spatial] {
                    *v += bv;
                }
            }
        }
    }

    let mut shape = vec![n, m];
    shape.extend_from_slice(&out_dims);
    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape"),
    )])
}

// ---------------------------------------------------------------------------
// ConvTranspose.

fn compute_total_pad(
    in_dim: i64,
    stride: i64,
    output_padding: i64,
    kernel: i64,
    dilation: i64,
    out_size: i64,
) -> Result<i64> {
    let dkernel = (kernel - 1)
        .checked_mul(dilation)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| shape_overflow("ConvTranspose"))?;
    let pad = (in_dim - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(output_padding))
        .and_then(|v| v.checked_add(dkernel))
        .and_then(|v| v.checked_sub(out_size))
        .ok_or_else(|| shape_overflow("ConvTranspose"))?;
    Ok(pad.max(0))
}

fn distribute_padding(auto_pad: AutoPad, total_pad: i64, pad_head: &mut i64, pad_tail: &mut i64) {
    if auto_pad == AutoPad::SameUpper {
        *pad_head = total_pad / 2;
        *pad_tail = total_pad - total_pad / 2;
    } else {
        *pad_head = total_pad - total_pad / 2;
        *pad_tail = total_pad / 2;
    }
}

/// `ConvTransposeAttributes::ComputeTransposePadAndOutputShape`'s per-dim
/// logic: either the output size is given explicitly (`output_shape`,
/// pads derived to match it) or it's computed from `pad_head`/`pad_tail`
/// (themselves possibly overwritten by `auto_pad` SAME_UPPER/SAME_LOWER).
/// Either way, a consistency check re-derives the input size from the
/// result and errors if it doesn't match `in_dim` -- the sole validation
/// ORT has for an inconsistent explicit `output_shape`/`pads`/`strides`/
/// `dilations`/`output_padding` combination.
#[allow(clippy::too_many_arguments)]
fn conv_transpose_pad_and_output(
    in_dim: i64,
    stride: i64,
    kernel: i64,
    dilation: i64,
    output_padding: i64,
    auto_pad: AutoPad,
    requested_out: Option<i64>,
    pad_head: &mut i64,
    pad_tail: &mut i64,
) -> Result<i64> {
    let op = "ConvTranspose";
    let dkernel = (kernel - 1)
        .checked_mul(dilation)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| shape_overflow(op))?;

    let out_size = if let Some(out_size) = requested_out {
        if out_size <= 0 {
            return Err(TurbonnxError::Model(format!(
                "{op}: explicit output size must be positive, got {out_size}"
            )));
        }
        let total_pad =
            compute_total_pad(in_dim, stride, output_padding, kernel, dilation, out_size)?;
        distribute_padding(auto_pad, total_pad, pad_head, pad_tail);
        out_size
    } else {
        if matches!(auto_pad, AutoPad::SameUpper | AutoPad::SameLower) {
            let auto_out_size = in_dim
                .checked_mul(stride)
                .ok_or_else(|| shape_overflow(op))?;
            let total_pad = compute_total_pad(
                in_dim,
                stride,
                output_padding,
                kernel,
                dilation,
                auto_out_size,
            )?;
            distribute_padding(auto_pad, total_pad, pad_head, pad_tail);
        }
        (in_dim - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(output_padding))
            .and_then(|v| v.checked_add(dkernel))
            .and_then(|v| v.checked_sub(*pad_head))
            .and_then(|v| v.checked_sub(*pad_tail))
            .ok_or_else(|| shape_overflow(op))?
    };

    let derived_in = (out_size + *pad_head + *pad_tail - dkernel) / stride + 1;
    if derived_in != in_dim {
        return Err(TurbonnxError::Shape(format!(
            "{op}: output_shape/pads are inconsistent with the input spatial dimensions (expected input size {derived_in}, got {in_dim})"
        )));
    }
    Ok(out_size)
}

/// `ConvTranspose<float>::DoConvTranspose` (`conv_transpose.cc`): a
/// weight-term `sgemm` (`W` transposed times `X`) followed by `col2im`
/// scatter-add into `Y`, grouped, N-d. The weight-term scratch buffer is
/// allocated once and reused across every `(batch, group)` pair.
pub(crate) fn conv_transpose(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let w = Node::input(inputs, 1)?;
    let b = inputs.get(2).copied().flatten();

    let (Tensor::F32(xa), Tensor::F32(wa)) = (x, w) else {
        return Err(TurbonnxError::Type(format!(
            "ConvTranspose only supports F32, got {:?} and {:?}",
            x.dtype(),
            w.dtype()
        )));
    };
    let bias = match b {
        None => None,
        Some(Tensor::F32(ba)) => Some(ba),
        Some(other) => {
            return Err(TurbonnxError::Type(format!(
                "ConvTranspose: 'B' must be F32, got {:?}",
                other.dtype()
            )));
        }
    };

    if xa.ndim() != wa.ndim() {
        return Err(TurbonnxError::Shape(format!(
            "ConvTranspose: X rank {} does not match W rank {}",
            xa.ndim(),
            wa.ndim()
        )));
    }
    if xa.ndim() < 3 {
        return Err(TurbonnxError::Shape(format!(
            "ConvTranspose: X must have rank >= 3, got {}",
            xa.ndim()
        )));
    }

    let x_shape = xa.shape().to_vec();
    let w_shape = wa.shape().to_vec();
    let group = parse_group("ConvTranspose", node)?;
    let (n, c) = (x_shape[0], x_shape[1]);
    let w_channels = w_shape[0];
    if w_channels != c {
        return Err(TurbonnxError::Model(format!(
            "ConvTranspose: filter channel count ({w_channels}) does not equal input channels ({c})"
        )));
    }
    if group == 0 || c % group != 0 {
        return Err(TurbonnxError::Model(format!(
            "ConvTranspose: input channels C ({c}) is not divisible by group ({group})"
        )));
    }
    let m_per_group = w_shape[1];
    let m = m_per_group
        .checked_mul(group)
        .ok_or_else(|| shape_overflow("ConvTranspose"))?;
    if let Some(ba) = bias
        && (ba.ndim() != 1 || ba.len() != m)
    {
        return Err(TurbonnxError::Shape(format!(
            "ConvTranspose: bias must be a 1-D tensor of size {m} (output channels), got {:?}",
            ba.shape()
        )));
    }

    let kernel_shape = kernel_shape_from("ConvTranspose", node, &w_shape)?;
    let rank = kernel_shape.len();
    let in_dims = x_shape[2..].to_vec();
    if in_dims.len() != rank {
        return Err(TurbonnxError::Shape(format!(
            "ConvTranspose: X's spatial rank {} does not match the kernel's {rank}",
            in_dims.len()
        )));
    }
    let strides = positive_dims("ConvTranspose", "strides", node, rank)?;
    let dilations = positive_dims("ConvTranspose", "dilations", node, rank)?;
    let output_padding = non_negative_dims("ConvTranspose", "output_padding", node, rank)?;
    for d in 0..rank {
        let limit = strides[d].max(dilations[d]);
        if output_padding[d] >= limit {
            return Err(TurbonnxError::Model(format!(
                "ConvTranspose: output_padding[{d}] ({}) must be less than max(stride, dilation) ({limit})",
                output_padding[d]
            )));
        }
    }

    let auto_pad = parse_auto_pad(node)?;
    let explicit_pads = node.attr_ints("pads");
    let mut pad_head_i = vec![0i64; rank];
    let mut pad_tail_i = vec![0i64; rank];
    if let Some(p) = &explicit_pads {
        if p.len() != rank * 2 {
            return Err(TurbonnxError::Model(format!(
                "ConvTranspose: pads length {} does not match 2 * spatial rank {}",
                p.len(),
                rank * 2
            )));
        }
        for &v in p {
            if v < 0 {
                return Err(TurbonnxError::Model(format!(
                    "ConvTranspose: negative pad {v}"
                )));
            }
        }
        pad_head_i[..rank].copy_from_slice(&p[..rank]);
        pad_tail_i[..rank].copy_from_slice(&p[rank..rank * 2]);
    }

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
            in_dims[d] as i64,
            strides[d] as i64,
            kernel_shape[d] as i64,
            dilations[d] as i64,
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
    // `col2im_into` only needs the head pad (see the module doc on
    // `im2col`'s own `pads` convention), so `pad_tail_i` -- fully
    // validated above -- has nothing left to feed.
    let pad_head: Vec<usize> = pad_head_i.iter().map(|&v| v as usize).collect();

    let c_per_group = c / group;
    let in_spatial = checked_product("ConvTranspose", &in_dims)?;
    let out_spatial = checked_product("ConvTranspose", &out_dims)?;
    let kernel_size = checked_product("ConvTranspose", &kernel_shape)?;
    let kernel_dim = m_per_group
        .checked_mul(kernel_size)
        .ok_or_else(|| shape_overflow("ConvTranspose"))?;

    let y_len = n
        .checked_mul(m)
        .and_then(|v| v.checked_mul(out_spatial))
        .ok_or_else(|| shape_overflow("ConvTranspose"))?;
    let mut y = vec![0.0f32; y_len];

    let x_owned = xa.as_standard_layout().into_owned();
    let x_data = x_owned.as_slice().expect("standard layout is contiguous");
    let w_owned = wa.as_standard_layout().into_owned();
    let w_data = w_owned.as_slice().expect("standard layout is contiguous");

    let mut col_buffer = vec![0.0f32; kernel_dim * in_spatial];
    let w_group_size = c_per_group * kernel_dim;

    for ni in 0..n {
        for g in 0..group {
            let x_off = (ni * c + g * c_per_group) * in_spatial;
            let x_group = &x_data[x_off..x_off + c_per_group * in_spatial];
            let w_off = g * w_group_size;
            let w_group = &w_data[w_off..w_off + w_group_size];
            // col_buffer[kernel_dim, in_spatial] = W_group^T . X_group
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
                &kernel_shape,
                &pad_head,
                &strides,
                &dilations,
                &in_dims,
            );
        }
        if let Some(ba) = bias {
            for mi in 0..m {
                let off = (ni * m + mi) * out_spatial;
                let bv = ba[mi];
                for v in &mut y[off..off + out_spatial] {
                    *v += bv;
                }
            }
        }
    }

    let mut shape = vec![n, m];
    shape.extend_from_slice(&out_dims);
    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape"),
    )])
}

// ---------------------------------------------------------------------------
// MaxPool / AveragePool shared geometry.

struct PoolGeometry {
    kernel: Vec<usize>,
    pad_head: Vec<usize>,
    pad_tail: Vec<usize>,
    strides: Vec<usize>,
    dilations: Vec<usize>,
    out_dims: Vec<usize>,
}

fn kernel_shape_attr(op: &str, node: &Node) -> Result<Vec<usize>> {
    let ks = node
        .attr_ints("kernel_shape")
        .ok_or_else(|| TurbonnxError::Model(format!("{op}: no kernel_shape is set")))?;
    ks.into_iter()
        .map(|v| {
            if v <= 0 {
                Err(TurbonnxError::Model(format!(
                    "{op}: kernel_shape values must be positive, got {v}"
                )))
            } else {
                Ok(v as usize)
            }
        })
        .collect()
}

/// `pool_attributes.h`'s `ComputeOutputSize`: same numerator as Conv's
/// `conv_output_shape` (`in_dim + pad_head + pad_tail - dkernel`) but
/// divided by plain truncating integer division (Rust's default for
/// `i64`, same as C++'s), with a `ceil_mode` branch that recomputes via an
/// `f32` ceiling and then backs off by one if the last window would start
/// entirely in the tail padding (the "last pooling must start inside the
/// image" rule from onnx/onnx#5741).
fn pool_output_size(
    in_dim: i64,
    stride: i64,
    kernel: i64,
    pad_head: i64,
    pad_tail: i64,
    dilation: i64,
    ceil_mode: bool,
) -> Result<i64> {
    let op = "Pool";
    let dkernel = dilation
        .checked_mul(kernel - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| shape_overflow(op))?;
    let numerator = in_dim
        .checked_add(pad_head)
        .and_then(|v| v.checked_add(pad_tail))
        .and_then(|v| v.checked_sub(dkernel))
        .ok_or_else(|| shape_overflow(op))?;
    let mut out = numerator / stride + 1;
    if ceil_mode {
        let ceil_div = (numerator as f32 / stride as f32).ceil();
        if !ceil_div.is_finite() {
            return Err(shape_overflow(op));
        }
        out = ceil_div as i64 + 1;
        let last_pool_start = out
            .checked_sub(1)
            .and_then(|v| v.checked_mul(stride))
            .ok_or_else(|| shape_overflow(op))?;
        let input_extent = in_dim
            .checked_add(pad_head)
            .ok_or_else(|| shape_overflow(op))?;
        if last_pool_start >= input_extent {
            out -= 1;
        }
    }
    if out < 0 {
        return Err(TurbonnxError::Shape(format!(
            "{op}: computed output dimension is negative (in={in_dim}, stride={stride}, kernel={kernel}, pads=({pad_head},{pad_tail}), dilation={dilation})"
        )));
    }
    Ok(out)
}

/// `pool_attributes.h`'s `ComputeSizePadDilations`: NOTSET uses the given
/// `pad_head`/`pad_tail` as-is; VALID zeroes both; SAME_UPPER/SAME_LOWER
/// pad until the output is `ceil(in_dim / stride)` -- unlike Conv's
/// `conv_compute_pad`, there's no dilation restriction and no "+1"
/// legacy-target-size fixup here, matching this file's own (simpler)
/// switch rather than `common.h`'s `ComputePad`.
#[allow(clippy::too_many_arguments)]
fn pool_compute_pad(
    in_dim: i64,
    stride: i64,
    kernel: i64,
    dilation: i64,
    auto_pad: AutoPad,
    ceil_mode: bool,
    pad_head: &mut i64,
    pad_tail: &mut i64,
) -> Result<i64> {
    match auto_pad {
        AutoPad::Valid => {
            *pad_head = 0;
            *pad_tail = 0;
            pool_output_size(in_dim, stride, kernel, 0, 0, dilation, ceil_mode)
        }
        AutoPad::SameUpper | AutoPad::SameLower => {
            let legacy_target_size = (in_dim + stride - 1) / stride;
            let pad_needed = (legacy_target_size - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(kernel))
                .and_then(|v| v.checked_sub(in_dim))
                .ok_or_else(|| shape_overflow("Pool"))?;
            *pad_head = if auto_pad == AutoPad::SameLower {
                (pad_needed + 1) / 2
            } else {
                pad_needed / 2
            };
            *pad_tail = pad_needed - *pad_head;
            pool_output_size(
                in_dim, stride, kernel, *pad_head, *pad_tail, dilation, ceil_mode,
            )
        }
        AutoPad::NotSet => pool_output_size(
            in_dim, stride, kernel, *pad_head, *pad_tail, dilation, ceil_mode,
        ),
    }
}

/// `PoolAttributes`'s constructor + `InferOutputSize`: parses
/// `kernel_shape`/`strides`/`pads`/`dilations`/`auto_pad`, checks every
/// raw (pre-`auto_pad`) pad is non-negative and smaller than its kernel
/// dim (ORT's unconditional `ORT_ENFORCE`s), then resolves the final
/// pads/output shape per spatial dim.
fn resolve_pool_geometry(
    op: &str,
    node: &Node,
    in_dims: &[usize],
    ceil_mode: bool,
) -> Result<PoolGeometry> {
    let kernel = kernel_shape_attr(op, node)?;
    let rank = kernel.len();
    if in_dims.len() != rank {
        return Err(TurbonnxError::Shape(format!(
            "{op}: kernel_shape rank {rank} does not match the input's spatial rank {}",
            in_dims.len()
        )));
    }
    let strides = positive_dims(op, "strides", node, rank)?;
    let dilations = positive_dims(op, "dilations", node, rank)?;

    let mut pads: Vec<i64> = match node.attr_ints("pads") {
        Some(p) => {
            if p.len() != rank * 2 {
                return Err(TurbonnxError::Model(format!(
                    "{op}: pads length {} does not match 2 * spatial rank {}",
                    p.len(),
                    rank * 2
                )));
            }
            p
        }
        None => vec![0i64; rank * 2],
    };
    for d in 0..rank {
        let (head, tail) = (pads[d], pads[d + rank]);
        if head < 0 || tail < 0 {
            return Err(TurbonnxError::Model(format!(
                "{op}: negative pad ({head}, {tail})"
            )));
        }
        if head >= kernel[d] as i64 || tail >= kernel[d] as i64 {
            return Err(TurbonnxError::Model(format!(
                "{op}: pad ({head}, {tail}) must be smaller than kernel_shape[{d}] ({})",
                kernel[d]
            )));
        }
    }

    let auto_pad = parse_auto_pad(node)?;
    let mut out_dims = vec![0usize; rank];
    for d in 0..rank {
        let (in_d, stride, k, dilation) = (
            in_dims[d] as i64,
            strides[d] as i64,
            kernel[d] as i64,
            dilations[d] as i64,
        );
        let mut head = pads[d];
        let mut tail = pads[d + rank];
        let out = pool_compute_pad(
            in_d, stride, k, dilation, auto_pad, ceil_mode, &mut head, &mut tail,
        )?;
        if head < 0 || tail < 0 {
            return Err(TurbonnxError::Model(format!(
                "{op}: negative pad ({head}, {tail})"
            )));
        }
        pads[d] = head;
        pads[d + rank] = tail;
        out_dims[d] = out as usize;
    }

    Ok(PoolGeometry {
        kernel,
        pad_head: pads[..rank].iter().map(|&v| v as usize).collect(),
        pad_tail: pads[rank..].iter().map(|&v| v as usize).collect(),
        strides,
        dilations,
        out_dims,
    })
}

// ---------------------------------------------------------------------------
// MaxPool.

/// `MaxPool{1,2,3}DTask` (`pool_functors.h`), generalized to N-d: for each
/// output position, the max over the (dilated, padded) kernel window --
/// ties keep the first-visited position (row-major over the kernel), and
/// `Indices` (when requested) stores the flat index into `x` (batch and
/// channel folded into the leading dim, per ORT), row- or column-major
/// over just the spatial dims per `storage_order`.
#[allow(clippy::too_many_arguments)]
fn max_pool_core<T: Copy + PartialOrd>(
    x: &[T],
    y: &mut [T],
    mut indices: Option<&mut [i64]>,
    total_channels: usize,
    in_spatial: usize,
    in_dims: &[usize],
    geom: &PoolGeometry,
    storage_order: i64,
) {
    let rank = in_dims.len();
    let out_spatial: usize = geom.out_dims.iter().product();
    let kernel_size: usize = geom.kernel.iter().product();

    for ch in 0..total_channels {
        let x_ch = &x[ch * in_spatial..(ch + 1) * in_spatial];
        let y_ch = &mut y[ch * out_spatial..(ch + 1) * out_spatial];
        for o in 0..out_spatial {
            let o_pos = unravel(o, &geom.out_dims);
            let mut best: Option<(T, Vec<usize>)> = None;
            for k in 0..kernel_size {
                let k_pos = unravel(k, &geom.kernel);
                let mut in_pos = vec![0usize; rank];
                let mut valid = true;
                for d in 0..rank {
                    let coord = o_pos[d] * geom.strides[d] + k_pos[d] * geom.dilations[d];
                    match coord.checked_sub(geom.pad_head[d]) {
                        Some(c2) if c2 < in_dims[d] => in_pos[d] = c2,
                        _ => {
                            valid = false;
                            break;
                        }
                    }
                }
                if !valid {
                    continue;
                }
                let flat = row_major_flat(&in_pos, in_dims);
                let v = x_ch[flat];
                let better = match &best {
                    None => true,
                    Some((bv, _)) => v > *bv,
                };
                if better {
                    best = Some((v, in_pos));
                }
            }
            match best {
                Some((v, pos)) => {
                    y_ch[o] = v;
                    if let Some(idx) = indices.as_deref_mut() {
                        let spatial_idx = if storage_order == 0 {
                            row_major_flat(&pos, in_dims)
                        } else {
                            column_major_flat(&pos, in_dims)
                        };
                        idx[ch * out_spatial + o] = (ch * in_spatial + spatial_idx) as i64;
                    }
                }
                None => {
                    // No kernel position fell inside the real input for
                    // this output window -- unreachable for any vendored
                    // fixture (pad < kernel_shape is enforced above, so
                    // every window overlaps at least one real position
                    // unless dilation skips clean over it), but `Y` is
                    // already `lowest()` and a sentinel keeps `Indices`
                    // well-defined rather than reusing a stale value.
                    if let Some(idx) = indices.as_deref_mut() {
                        idx[ch * out_spatial + o] = -1;
                    }
                }
            }
        }
    }
}

/// `MaxPoolV8::ComputeImpl` (`pool.cc`): F32/I8/U8 (ORT's own
/// `EnabledMaxPool*DataTypes`), with the optional second `Indices` output
/// produced only when the node actually declares it.
pub(crate) fn max_pool(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    if x.shape().len() < 3 {
        return Err(TurbonnxError::Shape(format!(
            "MaxPool: input rank must be >= 3, got {}",
            x.shape().len()
        )));
    }
    let ceil_mode = node.attr_i("ceil_mode").unwrap_or(0) != 0;
    let storage_order = node.attr_i("storage_order").unwrap_or(0);
    if storage_order != 0 && storage_order != 1 {
        return Err(TurbonnxError::Model(format!(
            "MaxPool: storage_order must be 0 or 1, got {storage_order}"
        )));
    }
    let want_indices = node.proto.output.len() > 1;

    macro_rules! run {
        ($Variant:ident, $T:ty) => {{
            let Tensor::$Variant(xa) = x else {
                unreachable!("dtype already matched below")
            };
            let shape = xa.shape().to_vec();
            let (n, c) = (shape[0], shape[1]);
            let in_dims = shape[2..].to_vec();
            let geom = resolve_pool_geometry("MaxPool", node, &in_dims, ceil_mode)?;
            let total_channels = n.checked_mul(c).ok_or_else(|| shape_overflow("MaxPool"))?;
            let in_spatial = checked_product("MaxPool", &in_dims)?;
            let out_spatial = checked_product("MaxPool", &geom.out_dims)?;
            let x_owned = xa.as_standard_layout().into_owned();
            let x_data = x_owned.as_slice().expect("standard layout is contiguous");

            let mut y = vec![<$T>::MIN; total_channels * out_spatial];
            let mut indices = if want_indices {
                vec![0i64; total_channels * out_spatial]
            } else {
                Vec::new()
            };
            max_pool_core(
                x_data,
                &mut y,
                if want_indices {
                    Some(&mut indices)
                } else {
                    None
                },
                total_channels,
                in_spatial,
                &in_dims,
                &geom,
                storage_order,
            );

            let mut out_shape = vec![n, c];
            out_shape.extend_from_slice(&geom.out_dims);
            let y_t = Tensor::$Variant(
                ArrayD::from_shape_vec(IxDyn(&out_shape), y).expect("length matches shape"),
            );
            let mut outs = vec![y_t];
            if want_indices {
                outs.push(Tensor::I64(
                    ArrayD::from_shape_vec(IxDyn(&out_shape), indices)
                        .expect("length matches shape"),
                ));
            }
            outs
        }};
    }

    let outs = match x {
        Tensor::F32(_) => run!(F32, f32),
        Tensor::I8(_) => run!(I8, i8),
        Tensor::U8(_) => run!(U8, u8),
        other => {
            return Err(TurbonnxError::Type(format!(
                "MaxPool does not support {:?}",
                other.dtype()
            )));
        }
    };
    Ok(outs)
}

// ---------------------------------------------------------------------------
// AveragePool.

/// `AveragePool{1,2,3}DTask` (`pool_functors.h`), generalized to N-d: the
/// sum over the real (in-bounds) positions in the window, divided by
/// either that same count (`count_include_pad = 0`) or the window clipped
/// to `in_dim + pad_tail` per axis (`= 1`) -- the clip is what keeps
/// `ceil_mode`'s extra "phantom" cells (past the real padding) out of the
/// include-pad divisor.
// ponytail: `o` drives both `unravel` and 3 separate `y_ch[o] = ...`
// assignment branches below; an iterator rewrite would need the same index
// threaded through anyway, so `#[allow]` beats restructuring for clarity.
#[allow(clippy::needless_range_loop)]
fn average_pool_core(
    x: &[f32],
    y: &mut [f32],
    total_channels: usize,
    in_spatial: usize,
    in_dims: &[usize],
    geom: &PoolGeometry,
    count_include_pad: bool,
) {
    let rank = in_dims.len();
    let out_spatial: usize = geom.out_dims.iter().product();
    let kernel_size: usize = geom.kernel.iter().product();

    for ch in 0..total_channels {
        let x_ch = &x[ch * in_spatial..(ch + 1) * in_spatial];
        let y_ch = &mut y[ch * out_spatial..(ch + 1) * out_spatial];
        for o in 0..out_spatial {
            let o_pos = unravel(o, &geom.out_dims);
            let mut sum = 0.0f32;
            let mut counted = 0usize;
            for k in 0..kernel_size {
                let k_pos = unravel(k, &geom.kernel);
                let mut in_pos = vec![0usize; rank];
                let mut valid = true;
                for d in 0..rank {
                    let coord = o_pos[d] * geom.strides[d] + k_pos[d] * geom.dilations[d];
                    match coord.checked_sub(geom.pad_head[d]) {
                        Some(c2) if c2 < in_dims[d] => in_pos[d] = c2,
                        _ => {
                            valid = false;
                            break;
                        }
                    }
                }
                if valid {
                    sum += x_ch[row_major_flat(&in_pos, in_dims)];
                    counted += 1;
                }
            }

            if counted == 0 {
                y_ch[o] = 0.0;
                continue;
            }
            if count_include_pad {
                let mut clipped_total: i64 = 1;
                for d in 0..rank {
                    let start = (o_pos[d] * geom.strides[d]) as i64 - geom.pad_head[d] as i64;
                    let mut end = start + (geom.kernel[d] * geom.dilations[d]) as i64;
                    let tail_bound = in_dims[d] as i64 + geom.pad_tail[d] as i64;
                    end = end.min(tail_bound);
                    let count = if end > start {
                        1 + (end - start - 1) / geom.dilations[d] as i64
                    } else {
                        0
                    };
                    clipped_total *= count;
                }
                y_ch[o] = sum / clipped_total as f32;
            } else {
                y_ch[o] = sum / counted as f32;
            }
        }
    }
}

/// `Pool<float, AveragePool>::Compute` / `AveragePoolV19::Compute`
/// (`pool.cc`): F32 only, always via the reference-style loop above
/// (which is correct for every `ceil_mode`/`count_include_pad` combination,
/// not just the one ORT routes off its MLAS fast path for).
pub(crate) fn average_pool(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let Tensor::F32(xa) = x else {
        return Err(TurbonnxError::Type(format!(
            "AveragePool only supports F32, got {:?}",
            x.dtype()
        )));
    };
    if xa.ndim() < 3 {
        return Err(TurbonnxError::Shape(format!(
            "AveragePool: input rank must be >= 3, got {}",
            xa.ndim()
        )));
    }
    let ceil_mode = node.attr_i("ceil_mode").unwrap_or(0) != 0;
    let count_include_pad = node.attr_i("count_include_pad").unwrap_or(0) != 0;

    let shape = xa.shape().to_vec();
    let (n, c) = (shape[0], shape[1]);
    let in_dims = shape[2..].to_vec();
    let geom = resolve_pool_geometry("AveragePool", node, &in_dims, ceil_mode)?;
    let total_channels = n
        .checked_mul(c)
        .ok_or_else(|| shape_overflow("AveragePool"))?;
    let in_spatial = checked_product("AveragePool", &in_dims)?;
    let out_spatial = checked_product("AveragePool", &geom.out_dims)?;

    let x_owned = xa.as_standard_layout().into_owned();
    let x_data = x_owned.as_slice().expect("standard layout is contiguous");
    let mut y = vec![0.0f32; total_channels * out_spatial];
    average_pool_core(
        x_data,
        &mut y,
        total_channels,
        in_spatial,
        &in_dims,
        &geom,
        count_include_pad,
    );

    let mut out_shape = vec![n, c];
    out_shape.extend_from_slice(&geom.out_dims);
    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&out_shape), y).expect("length matches shape"),
    )])
}

#[cfg(test)]
mod tests {
    use super::im2col;

    /// A 1-channel 3x3 input, kernel 2x2, stride 1, no padding: the column
    /// matrix is `[kernel_size=4, out_spatial=4]`, each row the input
    /// shifted by its kernel offset -- checked directly against a hand
    /// transcription, independent of `Conv`'s own (buffer-reusing)
    /// `im2col_into` path.
    #[test]
    fn im2col_gathers_sliding_windows() {
        let x = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // [3,3]
        let col = im2col(
            &x,
            1,
            &[3, 3],
            &[2, 2],
            &[0, 0],
            &[1, 1],
            &[1, 1],
            &[2, 2],
            -1.0,
        );
        // row k=(0,0): top-left of every 2x2 window -> x[0,0..2), x[1,0..2)
        assert_eq!(
            col,
            vec![
                0.0, 1.0, 3.0, 4.0, // k=(0,0)
                1.0, 2.0, 4.0, 5.0, // k=(0,1)
                3.0, 4.0, 6.0, 7.0, // k=(1,0)
                4.0, 5.0, 7.0, 8.0, // k=(1,1)
            ]
        );
    }

    /// Padding is filled with `pad_value`, not zero unconditionally --
    /// Task 10's `ConvInteger` relies on this to pass its own zero point.
    #[test]
    fn im2col_fills_padding_with_pad_value() {
        let x = [5.0f32]; // [1,1]
        let col = im2col(
            &x,
            1,
            &[1, 1],
            &[2, 2],
            &[0, 0],
            &[1, 1],
            &[1, 1],
            &[1, 1],
            -7.0,
        );
        // Single output position, kernel (0,0) hits the real pixel; the
        // other 3 kernel positions fall outside the 1x1 input.
        assert_eq!(col, vec![5.0, -7.0, -7.0, -7.0]);
    }
}
