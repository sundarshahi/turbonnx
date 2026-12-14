// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/quantization/conv_integer.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! ConvInteger: grouped im2col + the packed int8 GEMM MatMulInteger also
//! uses, N-d, U8/I8 in any pairing, I32 out. And ConvIntegerToFloat, the
//! optimiser's ConvInteger -> Cast -> Mul [-> Add]: the same GEMM writing F32.
//!
//! ConvIntegerToFloat's memory beside its output, per image (A is rebuilt for
//! each image of the batch and freed after its GEMM): the packed A,
//! `ceil8(positions) * ceil8(C * kernel)` bytes plus 4 bytes of row sum per
//! row (RF-DETR int8's largest, 576 x 1536, is about 0.9 MB), and one
//! `[kernel, rows]` scratch tile per thread part while A is packed, each at
//! most `max(1 MiB, 8 * C * kernel)` bytes (`pack_a_t_tiles`).

use std::mem::MaybeUninit;
use std::ops::Range;

use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{
    PackedB, QA, best_isa, pack_a_t_tiles, pack_b_transposed, qgemm_f32_transposed,
    qgemm_transposed,
};

use super::geometry::{
    ConvDims, check_conv_channels, conv_dims, conv_pads_and_output_shape, parse_group,
};
use super::im2col::{im2col_cols, im2col_into};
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

/// What both ConvInteger ops take from X's and W's shapes, the zero points
/// and the attributes.
struct Geometry<X> {
    d: ConvDims,
    x_zp: X,
    w_zps: Vec<i32>,
    group: usize,
    pad_head: Vec<i64>,
    pad_tail: Vec<i64>,
    out_dims: Vec<usize>,
    in_spatial: usize,
    out_spatial: usize,
    /// One group's channels times the kernel's size.
    kernel_dim: usize,
    /// The output's: `[N, M, out_dims..]`.
    shape: Vec<usize>,
    len: usize,
}

impl<X> Geometry<X> {
    /// ORT's `HasStridesOneAndNoPadding` fast path: a 1x1 kernel with unit
    /// strides and no padding needs no im2col; X itself is the column matrix.
    fn no_im2col(&self) -> bool {
        self.d.kernel_shape.iter().all(|&k| k == 1)
            && self.d.strides.iter().all(|&s| s == 1)
            && self.pad_head.iter().chain(&self.pad_tail).all(|&p| p == 0)
    }
}

fn geometry<X: QuantElem, W: QuantElem>(
    op: &str,
    node: &Node,
    x_shape: &[usize],
    w_shape: &[usize],
    inputs: &[Option<&Tensor>],
) -> Result<Geometry<X>> {
    let x_zp: X = scalar_zero_point(op, "x_zero_point", inputs.get(2).copied().flatten())?;
    let d = conv_dims(op, node, x_shape, w_shape)?;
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
    let in_spatial = checked_product(op, &d.in_dims)?;
    let out_spatial = checked_product(op, &out_dims)?;
    let kernel_dim = checked_product(op, &[c / group, checked_product(op, &d.kernel_shape)?])?;
    let len = checked_product(op, &[n, m, out_spatial])?;
    let mut shape = vec![n, m];
    shape.extend_from_slice(&out_dims);
    Ok(Geometry {
        d,
        x_zp,
        w_zps,
        group,
        pad_head,
        pad_tail,
        out_dims,
        in_spatial,
        out_spatial,
        kernel_dim,
        shape,
        len,
    })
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
    let g = geometry::<X, W>(op, node, xa.shape(), w_shape, inputs)?;
    let no_im2col = g.no_im2col();
    let Geometry {
        d,
        x_zp,
        w_zps,
        group,
        pad_head,
        out_dims,
        in_spatial,
        out_spatial,
        kernel_dim,
        shape,
        len: y_len,
        ..
    } = g;
    let (n, c, m) = (shape[0], xa.shape()[1], shape[1]);
    let c_per_group = c / group;
    let m_per_group = m / group;
    let w_group_size = checked_product(op, &[m_per_group, kernel_dim])?;
    let mut y = try_filled_vec(op, y_len, 0i32)?;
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

/// Whether a tensor of `shape` is one value, or one per output channel of a
/// rank-`rank` conv output with `m` channels: every dim 1 but the one that
/// broadcasts onto the channel axis, and no more dims than the output, so
/// broadcasting it leaves the output's shape as it is.
pub(crate) fn per_channel(shape: &[usize], m: usize, rank: usize) -> bool {
    shape.len() <= rank
        && shape
            .iter()
            .enumerate()
            .all(|(i, &d)| d == 1 || (d == m && shape.len() - i + 1 == rank))
}

/// `t`'s values as `qgemm_f32`'s per-column ones: its one value, or its `m`
/// per-channel ones (`per_channel`).
fn channel_values(op: &str, what: &str, t: &Tensor, m: usize, rank: usize) -> Result<Vec<f32>> {
    match t {
        Tensor::F32(a) if per_channel(a.shape(), m, rank) => Ok(a.iter().copied().collect()),
        _ => Err(TurbonnxError::Shape(format!(
            "{op}: '{what}' must be F32, one value or one per output channel ({m}), got {:?} {:?}",
            t.dtype(),
            t.shape()
        ))),
    }
}

/// ConvIntegerToFloat, the optimiser's ConvInteger -> Cast -> Mul [-> Add]
/// (group 1): X, W, X's and W's zero points, the scale and an optional bias,
/// the scale and bias each one value or one per output channel. Each
/// image's im2col columns go a tile at a time straight into the GEMM's
/// packed A (`pack_a_t_tiles`), and `qgemm_f32_transposed` writes
/// `(sum as f32) * scale + bias` per channel: the unfused graph's bits, with
/// no column matrix and no I32 tensor. W runs from the session's packing,
/// else it is packed per call.
pub(crate) fn conv_integer_to_float(
    node: &Node,
    inputs: &[Option<&Tensor>],
) -> Result<Vec<Tensor>> {
    let op = "ConvIntegerToFloat";
    let own: PackedB;
    let (packed, w_shape) = match (
        node.cache.packed_b.as_deref(),
        inputs.get(1).copied().flatten(),
    ) {
        (Some(p), _) => (p, &node.cache.weight_shape[..]),
        (None, Some(w)) => {
            own = pack_conv_w(w, 1).ok_or_else(|| {
                TurbonnxError::Model(format!(
                    "{op}: W ({:?} {:?}) does not pack for the int8 GEMM",
                    w.dtype(),
                    w.shape()
                ))
            })?;
            (&own, w.shape())
        }
        (None, None) => return Err(TurbonnxError::Model(format!("{op}: W is missing"))),
    };
    match (Node::input(inputs, 0)?, packed.is_signed()) {
        (Tensor::U8(x), false) => to_float::<_, u8>(op, node, x, w_shape, packed, inputs),
        (Tensor::U8(x), true) => to_float::<_, i8>(op, node, x, w_shape, packed, inputs),
        (Tensor::I8(x), false) => to_float::<_, u8>(op, node, x, w_shape, packed, inputs),
        (Tensor::I8(x), true) => to_float::<_, i8>(op, node, x, w_shape, packed, inputs),
        (x, _) => Err(TurbonnxError::Type(format!(
            "{op} only supports U8 or I8 X, got {:?}",
            x.dtype()
        ))),
    }
}

fn to_float<X: QuantElem, W: QuantElem>(
    op: &str,
    node: &Node,
    xa: &ArrayD<X>,
    w_shape: &[usize],
    packed: &PackedB,
    inputs: &[Option<&Tensor>],
) -> Result<Vec<Tensor>> {
    let g = geometry::<X, W>(op, node, xa.shape(), w_shape, inputs)?;
    let (c, m, rank) = (xa.shape()[1], w_shape[0], g.shape.len());
    if g.group != 1 || packed.k() != g.kernel_dim || packed.n() != m {
        return Err(TurbonnxError::Model(format!(
            "{op}: W packed as {} x {} does not fit a group-1 conv with W {w_shape:?}",
            packed.k(),
            packed.n()
        )));
    }
    let scale = channel_values(op, "scale", Node::input(inputs, 4)?, m, rank)?;
    let bias = match inputs.get(5).copied().flatten() {
        Some(b) => match channel_values(op, "bias", b, m, rank)? {
            v if v.len() == 1 => Some(vec![v[0]; m]),
            v => Some(v),
        },
        None => None,
    };
    let mut y: Vec<f32> = try_reserved_vec(op, g.len)?;
    if g.len > 0 {
        check_packing(op, g.out_spatial, g.kernel_dim)?;
        let x_cow = xa.as_standard_layout();
        let x_data = x_cow.as_slice().expect("standard layout is contiguous");
        let (isa, no_im2col) = (best_isa(), g.no_im2col());
        // Bounded: `y` holds `n` images of `m * out_spatial`, `x` `n` of `c * in_spatial`.
        let slots = &mut y.spare_capacity_mut()[..g.len];
        for (ni, y) in slots.chunks_exact_mut(m * g.out_spatial).enumerate() {
            let x = &x_data[ni * c * g.in_spatial..][..c * g.in_spatial];
            // Writes all of `t`: `k` runs of `rows.len()` values, copied (no im2col) or built
            // by `im2col_cols`, which writes every slot of its tile.
            let fill = |rows: Range<usize>, t: &mut [MaybeUninit<u8>]| {
                let t = X::uninit_bytes(t);
                if no_im2col {
                    let len = rows.len();
                    for (kk, t) in t.chunks_exact_mut(len).enumerate() {
                        let x = &x[kk * g.out_spatial + rows.start..][..len];
                        for (t, &v) in t.iter_mut().zip(x) {
                            t.write(v);
                        }
                    }
                    return;
                }
                im2col_cols(
                    t,
                    x,
                    c,
                    &g.d.in_dims,
                    &g.d.kernel_shape,
                    &g.pad_head,
                    &g.d.strides,
                    &g.d.dilations,
                    &g.out_dims,
                    g.x_zp,
                    rows,
                    false,
                );
            };
            let (signed, layout) = (X::SIGNED, packed.layout());
            // SAFETY: `fill` writes every element of its slice (above).
            let a = unsafe { pack_a_t_tiles(signed, g.out_spatial, g.kernel_dim, layout, fill) }
                .map_err(cpu_err)?;
            let x_zp = g.x_zp.into();
            qgemm_f32_transposed(isa, &a, x_zp, packed, &g.w_zps, &scale, bias.as_deref(), y)
                .map_err(cpu_err)?;
        }
    }
    // SAFETY: each image's `m * out_spatial` slots were written by `qgemm_f32_transposed`,
    // which writes all of them on `Ok` (an `Err` returned above).
    unsafe { y.set_len(g.len) };
    let y = ArrayD::from_shape_vec(IxDyn(&g.shape), y).expect("length matches shape");
    Ok(vec![Tensor::F32(y)])
}
