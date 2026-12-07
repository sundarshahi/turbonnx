// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/nn/conv_attributes.h,
// onnxruntime/core/providers/cpu/nn/conv_transpose_attributes.h,
// onnxruntime/core/providers/cpu/nn/pool_attributes.h,
// onnxruntime/core/providers/common.h. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! Shared attribute parsing, checked-size arithmetic and the per-op
//! `auto_pad`/output-size resolution for Conv, ConvTranspose and the
//! pools. Conv's and Pool's own output-size/pad formulas are kept as
//! separate functions deliberately -- ORT's `common.h::ComputePad` and
//! this file's own `pool_attributes.h`-derived switch genuinely differ
//! (dilation restriction, the "+1" legacy-target-size fixup), so a single
//! "obviously equivalent" helper would silently change one op's behavior.

use ndarray::ArrayD;

use crate::error::{Result, TurbonnxError};
use crate::ops::{Node, shape_overflow};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum AutoPad {
    NotSet,
    Valid,
    SameUpper,
    SameLower,
}

pub(super) fn parse_auto_pad(node: &Node) -> Result<AutoPad> {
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

pub(super) fn parse_group(op: &str, node: &Node) -> Result<usize> {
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
pub(super) fn kernel_shape_from(op: &str, node: &Node, w_shape: &[usize]) -> Result<Vec<usize>> {
    match node.attr_ints("kernel_shape") {
        Some(ks) => {
            // Bounded: `ks.len()` is a real `Vec` length, so `+ 2` (and
            // `i + 2` below, with `i < ks.len()`) fits `usize`.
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
        None => {
            if w_shape[2..].contains(&0) {
                return Err(TurbonnxError::Shape(format!(
                    "{op}: kernel_shape inferred from W {w_shape:?} has a zero dimension"
                )));
            }
            Ok(w_shape[2..].to_vec())
        }
    }
}

/// Shared body for `strides`/`dilations` (must be positive, default 1)
/// and `output_padding` (must be non-negative, default 0): one
/// implementation instead of two near-identical copies.
fn dims_attr(
    op: &str,
    name: &str,
    node: &Node,
    rank: usize,
    default: i64,
    require_positive: bool,
) -> Result<Vec<usize>> {
    let raw = node.attr_ints(name).unwrap_or_default();
    let values = if raw.is_empty() {
        vec![default; rank]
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
            if require_positive && v <= 0 {
                return Err(TurbonnxError::Model(format!(
                    "{op}: {name} values must be positive, got {v}"
                )));
            }
            usize::try_from(v).map_err(|_| {
                TurbonnxError::Model(format!("{op}: {name} must be non-negative, got {v}"))
            })
        })
        .collect()
}

pub(super) fn positive_dims(op: &str, name: &str, node: &Node, rank: usize) -> Result<Vec<usize>> {
    dims_attr(op, name, node, rank, 1, true)
}

/// `output_padding`: defaults to all-zeros, otherwise every value must be
/// non-negative.
pub(super) fn non_negative_dims(
    op: &str,
    name: &str,
    node: &Node,
    rank: usize,
) -> Result<Vec<usize>> {
    dims_attr(op, name, node, rank, 0, false)
}

/// Raw `pads`, length-checked only: absent means all-zero (length
/// `rank*2`); present-but-empty is ORT's own "unset" shorthand for the
/// same all-zero default (`conv.cc`'s `pads.resize(rank * 2, 0)` when the
/// attribute was never actually filled in), not a length-mismatch error.
/// Negativity is each caller's own concern: Conv/ConvTranspose check it in
/// `parse_auto_pad_and_raw_pads`, Pool in `resolve_pool_geometry` (each
/// with its own error wording); all of them check it unconditionally.
pub(super) fn parse_raw_pads(op: &str, node: &Node, rank: usize) -> Result<Vec<i64>> {
    // Bounded: `rank` is the length of a `Vec` that already exists, so
    // `rank * 2` fits `usize`.
    let raw = node.attr_ints("pads").unwrap_or_default();
    let pads = if raw.is_empty() {
        vec![0i64; rank * 2]
    } else {
        raw
    };
    if pads.len() != rank * 2 {
        return Err(TurbonnxError::Model(format!(
            "{op}: pads length {} does not match 2 * spatial rank {}",
            pads.len(),
            rank * 2
        )));
    }
    Ok(pads)
}

/// `conv_attributes.h`'s `ORT_ENFORCE`: a node may give `auto_pad` or
/// `pads`, never both. ConvTranspose inherits this from `ConvAttributes`
/// too (`conv_transpose_attributes.h`), so both call this.
pub(super) fn reject_pads_and_auto_pad(op: &str, node: &Node, auto_pad: AutoPad) -> Result<()> {
    if node.attr_ints("pads").is_some() && auto_pad != AutoPad::NotSet {
        return Err(TurbonnxError::Model(format!(
            "{op}: a node has both 'auto_pad' and 'pads' attributes"
        )));
    }
    Ok(())
}

/// Conv and ConvTranspose's shared pad-attribute prelude: `auto_pad` and
/// raw `pads` are mutually exclusive, and the raw `pads` a node gives
/// (before any `auto_pad`-driven override) must be non-negative. Both
/// ops run exactly this sequence before computing their own (differing)
/// per-dim output size.
pub(super) fn parse_auto_pad_and_raw_pads(
    op: &str,
    node: &Node,
    rank: usize,
) -> Result<(AutoPad, Vec<i64>)> {
    let auto_pad = parse_auto_pad(node)?;
    reject_pads_and_auto_pad(op, node, auto_pad)?;
    let pads = parse_raw_pads(op, node, rank)?;
    for &v in &pads {
        if v < 0 {
            return Err(TurbonnxError::Model(format!("{op}: negative pad {v}")));
        }
    }
    Ok((auto_pad, pads))
}

/// A row- or column-major flat index in signed arithmetic, for MaxPool's
/// `Indices`: when a kernel window has no valid position at all
/// (reachable with dilation), ORT does not special-case the write -- it
/// runs each per-axis index variable, left at its initial `-1` sentinel,
/// through the *same* flat-index formula it uses for a real position
/// (`pool_functors.h`). Confirmed against onnxruntime 1.32.0: for a 1-D
/// `in_dim=1` window that never validates, channel 0 writes `-1` and
/// channel 1 writes `0` (`0*1 + (-1)` and `1*1 + (-1)`), not a uniform
/// `-1` -- so this has to do the same signed arithmetic ORT does, not
/// special-case the not-found window into a sentinel. `None` only when
/// that arithmetic overflows `i64`: the `-1` terms add up across axes, so
/// the most negative result is about `rank * product(dims)`, past what
/// `product(dims)` alone bounds.
pub(super) fn row_major_flat_signed(pos: &[i64], dims: &[usize]) -> Option<i64> {
    let mut idx = 0i64;
    for d in 0..pos.len() {
        idx = idx.checked_mul(dims[d] as i64)?.checked_add(pos[d])?;
    }
    Some(idx)
}

pub(super) fn column_major_flat_signed(pos: &[i64], dims: &[usize]) -> Option<i64> {
    let mut idx = 0i64;
    let mut stride = 1i64;
    for d in 0..pos.len() {
        idx = idx.checked_add(pos[d].checked_mul(stride)?)?;
        stride = stride.checked_mul(dims[d] as i64)?;
    }
    Some(idx)
}

/// `dilation * (kernel - 1) + 1`, checked: the kernel's true extent once
/// dilation spreads its taps out. Computed identically by Conv's output
/// shape, ConvTranspose's total-pad and Pool's output size -- one
/// definition instead of four.
pub(super) fn dilated_kernel_extent(op: &str, kernel: i64, dilation: i64) -> Result<i64> {
    dilation
        .checked_mul(kernel - 1)
        .and_then(|v| v.checked_add(1))
        .ok_or_else(|| shape_overflow(op))
}

/// `ceil(in_dim / stride)` via the `(in_dim + stride - 1) / stride` idiom,
/// checked: both `common.h::ComputePad` (Conv) and this file's own Pool
/// switch compute this as their SAME_UPPER/SAME_LOWER `legacy_target_size`,
/// and an adversarial `stride` can overflow the unchecked addition in a
/// debug build.
pub(super) fn ceil_div(op: &str, in_dim: i64, stride: i64) -> Result<i64> {
    in_dim
        .checked_add(stride)
        .and_then(|v| v.checked_sub(1))
        .map(|v| v / stride)
        .ok_or_else(|| shape_overflow(op))
}

// ---------------------------------------------------------------------------
// Conv: output shape and auto_pad.

/// `common.h`'s `ComputeOutputShape`: `in_dim + pad_head + pad_tail -
/// dkernel`, divided through `f64` and truncated -- not plain integer
/// division. ORT genuinely routes this through `double` before the
/// truncating cast to `int64_t`, and that can disagree with integer
/// truncation when the numerator is negative (e.g. numerator=-1,
/// stride=3: the double path gives 0, integer truncation gives 1), so the
/// float round-trip has to stay exactly here to match.
pub(super) fn conv_output_shape(
    in_dim: i64,
    stride: i64,
    kernel: i64,
    dilation: i64,
    pad_head: i64,
    pad_tail: i64,
) -> Result<i64> {
    let dkernel = dilated_kernel_extent("Conv", kernel, dilation)?;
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
/// of the tail. The result can come out negative when the kernel is
/// smaller than the stride (`stride - kernel >= 2`): ORT runs that case
/// rather than rejecting it (confirmed against onnxruntime 1.32.0), so
/// this returns the pad as computed, unclamped --
/// `conv_pads_and_output_shape` is the one that decides what to do with
/// a negative result.
pub(super) fn conv_compute_pad(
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
            let legacy_target_size = ceil_div("Conv", in_dim, stride)?;
            let mut pad_needed = (legacy_target_size - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(kernel))
                .and_then(|v| v.checked_sub(in_dim))
                .ok_or_else(|| shape_overflow("Conv"))?;
            let actual_out_size =
                conv_output_shape(in_dim, stride, kernel, 1, pad_needed, pad_needed)?;
            // Bounded: `(ceil(in_dim / stride) - 1) * stride < in_dim`, so
            // `pad_needed < kernel`, a real dim of `W`; `pad_needed + 1`
            // (here, then again in the SAME_LOWER split) stays `<= kernel
            // + 1`, which fits `i64`.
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
/// per spatial dim, erroring (never panicking) on an overflowing product
/// or a kernel too large for the padded input -- matching ORT, which
/// errors in that last case rather than returning a 0-size output
/// (`output_dim_size <= 0` in `conv_attributes.h`). `pad_head`/`pad_tail`
/// are returned signed (see `conv_compute_pad`'s own doc above): a
/// negative `auto_pad`-computed head pad is a real, valid ORT outcome and
/// feeds the gather directly rather than being clamped or rejected.
pub(super) fn conv_pads_and_output_shape(
    op: &str,
    node: &Node,
    in_dims: &[usize],
    kernel_shape: &[usize],
    strides: &[usize],
    dilations: &[usize],
) -> Result<(Vec<i64>, Vec<i64>, Vec<usize>)> {
    let rank = kernel_shape.len();
    let (auto_pad, mut pads) = parse_auto_pad_and_raw_pads(op, node, rank)?;

    let mut pad_head = vec![0i64; rank];
    let mut pad_tail = vec![0i64; rank];
    let mut out_dims = vec![0usize; rank];
    for d in 0..rank {
        let (in_d, stride, kernel, dilation) = (
            in_dims[d] as i64,
            strides[d] as i64,
            kernel_shape[d] as i64,
            dilations[d] as i64,
        );
        let mut ph = pads[d];
        // Bounded: `d + rank < pads.len() == 2 * rank`.
        let mut pt = pads[d + rank];
        conv_compute_pad(in_d, stride, kernel, dilation, auto_pad, &mut ph, &mut pt)?;
        let out = conv_output_shape(in_d, stride, kernel, dilation, ph, pt)?;
        if out <= 0 {
            return Err(TurbonnxError::Shape(format!(
                "{op}: invalid output shape for spatial dim {d} (in={in_d}, kernel={kernel}, stride={stride}, dilation={dilation}, pads=({ph},{pt}))"
            )));
        }
        pads[d] = ph;
        pads[d + rank] = pt;
        pad_head[d] = ph;
        pad_tail[d] = pt;
        out_dims[d] = out as usize;
    }
    Ok((pad_head, pad_tail, out_dims))
}

// ---------------------------------------------------------------------------
// ConvTranspose: output shape and auto_pad.

pub(super) fn compute_total_pad(
    in_dim: i64,
    stride: i64,
    output_padding: i64,
    kernel: i64,
    dilation: i64,
    out_size: i64,
) -> Result<i64> {
    let dkernel = dilated_kernel_extent("ConvTranspose", kernel, dilation)?;
    let pad = (in_dim - 1)
        .checked_mul(stride)
        .and_then(|v| v.checked_add(output_padding))
        .and_then(|v| v.checked_add(dkernel))
        .and_then(|v| v.checked_sub(out_size))
        .ok_or_else(|| shape_overflow("ConvTranspose"))?;
    Ok(pad.max(0))
}

pub(super) fn distribute_padding(
    auto_pad: AutoPad,
    total_pad: i64,
    pad_head: &mut i64,
    pad_tail: &mut i64,
) {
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
pub(super) fn conv_transpose_pad_and_output(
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
    let dkernel = dilated_kernel_extent(op, kernel, dilation)?;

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

    let derived_in = out_size
        .checked_add(*pad_head)
        .and_then(|v| v.checked_add(*pad_tail))
        .and_then(|v| v.checked_sub(dkernel))
        .and_then(|v| (v / stride).checked_add(1))
        .ok_or_else(|| shape_overflow(op))?;
    if derived_in != in_dim {
        return Err(TurbonnxError::Shape(format!(
            "{op}: output_shape/pads are inconsistent with the input spatial dimensions (expected input size {derived_in}, got {in_dim})"
        )));
    }
    Ok(out_size)
}

// ---------------------------------------------------------------------------
// Pool: shared geometry.

pub(super) struct PoolGeometry {
    pub(super) kernel: Vec<usize>,
    pub(super) pad_head: Vec<i64>,
    pub(super) pad_tail: Vec<i64>,
    pub(super) strides: Vec<usize>,
    pub(super) dilations: Vec<usize>,
    pub(super) out_dims: Vec<usize>,
}

pub(super) fn kernel_shape_attr(op: &str, node: &Node) -> Result<Vec<usize>> {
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
pub(super) fn pool_output_size(
    in_dim: i64,
    stride: i64,
    kernel: i64,
    pad_head: i64,
    pad_tail: i64,
    dilation: i64,
    ceil_mode: bool,
) -> Result<i64> {
    let op = "Pool";
    let dkernel = dilated_kernel_extent(op, kernel, dilation)?;
    let numerator = in_dim
        .checked_add(pad_head)
        .and_then(|v| v.checked_add(pad_tail))
        .and_then(|v| v.checked_sub(dkernel))
        .ok_or_else(|| shape_overflow(op))?;
    // Bounded: `dkernel >= 1`, so `numerator < i64::MAX` and `+ 1` fits.
    let mut out = numerator / stride + 1;
    if ceil_mode {
        let ceil_div = (numerator as f32 / stride as f32).ceil();
        if !ceil_div.is_finite() {
            return Err(shape_overflow(op));
        }
        // `f32` rounding can carry a quotient past `i64::MAX`, where `as
        // i64` saturates, so this `+ 1` is checked.
        out = (ceil_div as i64)
            .checked_add(1)
            .ok_or_else(|| shape_overflow(op))?;
        let last_pool_start = out
            .checked_sub(1)
            .and_then(|v| v.checked_mul(stride))
            .ok_or_else(|| shape_overflow(op))?;
        let input_extent = in_dim
            .checked_add(pad_head)
            .ok_or_else(|| shape_overflow(op))?;
        if last_pool_start >= input_extent {
            // Bounded: `out` was just computed as a checked `+ 1`.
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
/// switch rather than `common.h`'s `ComputePad`. When the kernel is
/// smaller than the stride, SAME padding comes out negative (e.g.
/// `in=6, k=1, s=3` gives `(-1, -1)`): that shifts each window into the
/// input instead of padding it, and is accepted on every pool path.
/// ORT runs it on AveragePool, MaxPool with dilations or `Indices`, and
/// integer MaxPool; only its float single-output MaxPool (MLAS) refuses
/// it, so this is a superset there.
#[allow(clippy::too_many_arguments)]
pub(super) fn pool_compute_pad(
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
            let legacy_target_size = ceil_div("Pool", in_dim, stride)?;
            let pad_needed = (legacy_target_size - 1)
                .checked_mul(stride)
                .and_then(|v| v.checked_add(kernel))
                .and_then(|v| v.checked_sub(in_dim))
                .ok_or_else(|| shape_overflow("Pool"))?;
            // Bounded: `(ceil(in_dim / stride) - 1) * stride < in_dim`, so
            // `pad_needed < kernel <= i64::MAX` and `pad_needed + 1` fits.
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
/// `kernel_shape`/`strides`/`pads`/`dilations`/`auto_pad`. The raw
/// (pre-`auto_pad`) pad's negativity is rejected unconditionally, even
/// under VALID/SAME_*: ORT's own op-level constructor only checks this
/// when `auto_pad` is NOTSET (`pool_attributes.h:85-87`), but end to end
/// ORT rejects a negative `pads` attribute at ONNX shape-inference time,
/// before the op's own constructor ever runs ("Attribute pads must not
/// contain negative values") -- confirmed against onnxruntime 1.32.0
/// under both VALID and SAME_UPPER. The pad-smaller-than-kernel check is
/// also unconditional (`pool_attributes.h:88-89`), on whatever raw `pads`
/// the node gives even under VALID/SAME_*. Then resolves the final
/// pads/output shape per spatial dim.
pub(super) fn resolve_pool_geometry(
    op: &str,
    node: &Node,
    in_dims: &[usize],
    ceil_mode: bool,
) -> Result<PoolGeometry> {
    // A zero spatial input dim is NOT rejected here: ORT allows it to
    // flow through to a (possibly zero) output spatial dim; whether the
    // resulting empty output is legitimate depends on the batch dim N,
    // which this function never sees -- the caller checks the *input*
    // shape for that, before ever calling this function.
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
    let auto_pad = parse_auto_pad(node)?;
    let mut pads = parse_raw_pads(op, node, rank)?;
    // Every `d + rank` index below is `< pads.len() == 2 * rank`.
    for d in 0..rank {
        let (head, tail) = (pads[d], pads[d + rank]);
        if head < 0 || tail < 0 {
            return Err(TurbonnxError::Model(format!(
                "{op}: negative pad ({head}, {tail})"
            )));
        }
    }
    for d in 0..rank {
        let (head, tail) = (pads[d], pads[d + rank]);
        if head >= kernel[d] as i64 || tail >= kernel[d] as i64 {
            return Err(TurbonnxError::Model(format!(
                "{op}: pad ({head}, {tail}) must be smaller than kernel_shape[{d}] ({})",
                kernel[d]
            )));
        }
    }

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
        pads[d] = head;
        pads[d + rank] = tail;
        // `out` can never be negative here: `pool_compute_pad` always
        // returns through `pool_output_size`, which already errors on a
        // negative result (see its own doc above) before this ever runs.
        out_dims[d] = out as usize;
    }

    Ok(PoolGeometry {
        kernel,
        pad_head: pads[..rank].to_vec(),
        pad_tail: pads[rank..].to_vec(),
        strides,
        dilations,
        out_dims,
    })
}

/// `PoolBase::Compute`'s own zero-size check (`pool_attributes.h:124`):
/// `input_shape.Size() > 0 || input_shape[0] == 0`, checked on the
/// **input** shape, before `InferOutputSize` ever runs -- not on the
/// resolved output size. An empty *input* is legitimate only via a zero
/// *batch* dim (`N == 0`); a zero channel or spatial input dim with a
/// non-zero `N` is a model error ("Only N can be zero"), regardless of
/// what `kernel_shape`/`pads`/`ceil_mode` would have produced. Shared by
/// MaxPool and AveragePool, both of which call this before resolving the
/// pool geometry at all.
pub(super) fn check_pool_input_size(op: &str, n: usize, in_size: usize) -> Result<()> {
    if in_size == 0 && n != 0 {
        return Err(TurbonnxError::Shape(format!(
            "{op}: input has zero elements (N={n}); Only N can be zero"
        )));
    }
    Ok(())
}

/// The resolved window as `turbonnx_cpu::Conv2dGeom`, when the direct 2-D
/// kernels cover it: two spatial dims, every pad in `0..` the dilated
/// kernel extent, the last window inside the padded input (a pool's
/// truncating output size can give one window over a smaller input, where
/// AveragePool's include-pad divisor shrinks), every window coordinate
/// within `isize` (the kernels' own precondition), and the kernels' padded
/// plane no larger than the padded input's, but for a few columns. `None`
/// sends the op down its general path.
#[allow(clippy::too_many_arguments)]
pub(super) fn window_2d(
    n: usize,
    c: usize,
    in_dims: &[usize],
    kernel: &[usize],
    strides: &[usize],
    dilations: &[usize],
    pad_head: &[i64],
    pad_tail: &[i64],
    out_dims: &[usize],
) -> Option<turbonnx_cpu::Conv2dGeom> {
    if in_dims.len() != 2 {
        return None;
    }
    let mut padded = [0; 2];
    for d in 0..2 {
        if strides[d] == 0 || dilations[d] == 0 {
            return None;
        }
        let extent = kernel[d]
            .checked_sub(1)?
            .checked_mul(dilations[d])?
            .checked_add(1)?;
        // Pads within the window and the input keep the kernels' padded
        // plane under three times the input.
        let pad = |p: i64| {
            usize::try_from(p)
                .ok()
                .filter(|&p| p < extent && p <= in_dims[d])
        };
        let (head, tail) = (pad(pad_head[d])?, pad(pad_tail[d])?);
        // `Conv2dGeom`'s own bound, over whole vectors of four outputs.
        let reach = out_dims[d]
            .checked_next_multiple_of(4)?
            .checked_mul(strides[d])?
            .checked_add(kernel[d].checked_mul(dilations[d])?)?
            .checked_add(in_dims[d])?;
        isize::try_from(reach).ok()?.checked_add(head as isize)?;
        padded[d] = in_dims[d].checked_add(head)?.checked_add(tail)?;
        let last_end = match out_dims[d].checked_sub(1) {
            Some(o) => o.checked_mul(strides[d])?.checked_add(extent)?,
            None => 0,
        };
        if last_end > padded[d] {
            return None;
        }
    }
    let g = turbonnx_cpu::Conv2dGeom {
        n,
        c,
        h: in_dims[0],
        w: in_dims[1],
        kh: kernel[0],
        kw: kernel[1],
        sh: strides[0],
        sw: strides[1],
        dh: dilations[0],
        dw: dilations[1],
        pad_top: pad_head[0] as isize,
        pad_left: pad_head[1] as isize,
        oh: out_dims[0],
        ow: out_dims[1],
    };
    // The kernels' padded plane stays within the padded input plus a few
    // columns for whole vectors of four, whatever the stride.
    let (rows, cols) = g.padded_plane()?;
    let bound = padded[0].checked_mul(padded[1].checked_add(8)?)?;
    (rows * cols <= bound).then_some(g)
}

// ---------------------------------------------------------------------------
// Shared Conv/ConvTranspose prelude and bias-add.

/// X/W/B dtype + rank + `kernel_shape`/`strides`/`dilations` parsing,
/// identical between Conv and ConvTranspose up to this point (group,
/// channel-count and bias-length validation differ per op from here, so
/// they stay out of this struct).
pub(super) struct ConvPrelude<'a> {
    pub(super) xa: &'a ArrayD<f32>,
    pub(super) wa: &'a ArrayD<f32>,
    pub(super) bias: Option<&'a ArrayD<f32>>,
    pub(super) kernel_shape: Vec<usize>,
    pub(super) in_dims: Vec<usize>,
    pub(super) strides: Vec<usize>,
    pub(super) dilations: Vec<usize>,
}

pub(super) fn conv_prelude<'a>(
    op: &str,
    node: &Node,
    inputs: &[Option<&'a crate::tensor::Tensor>],
) -> Result<ConvPrelude<'a>> {
    use crate::tensor::Tensor;

    let x = Node::input(inputs, 0)?;
    let w = Node::input(inputs, 1)?;
    let b = inputs.get(2).copied().flatten();

    let (Tensor::F32(xa), Tensor::F32(wa)) = (x, w) else {
        return Err(TurbonnxError::Type(format!(
            "{op} only supports F32, got {:?} and {:?}",
            x.dtype(),
            w.dtype()
        )));
    };
    let bias = match b {
        None => None,
        Some(Tensor::F32(ba)) => Some(ba),
        Some(other) => {
            return Err(TurbonnxError::Type(format!(
                "{op}: 'B' must be F32, got {:?}",
                other.dtype()
            )));
        }
    };

    let ConvDims {
        kernel_shape,
        in_dims,
        strides,
        dilations,
    } = conv_dims(op, node, xa.shape(), wa.shape())?;
    Ok(ConvPrelude {
        xa,
        wa,
        bias,
        kernel_shape,
        in_dims,
        strides,
        dilations,
    })
}

/// The dtype-independent half of the prelude, shared with ConvInteger:
/// `ValidateInputShape`'s rank checks, `ComputeKernelShape`, and the
/// `strides`/`dilations` attributes.
pub(super) struct ConvDims {
    pub(super) kernel_shape: Vec<usize>,
    pub(super) in_dims: Vec<usize>,
    pub(super) strides: Vec<usize>,
    pub(super) dilations: Vec<usize>,
}

pub(super) fn conv_dims(
    op: &str,
    node: &Node,
    x_shape: &[usize],
    w_shape: &[usize],
) -> Result<ConvDims> {
    if x_shape.len() != w_shape.len() {
        return Err(TurbonnxError::Shape(format!(
            "{op}: X rank {} does not match W rank {}",
            x_shape.len(),
            w_shape.len()
        )));
    }
    if x_shape.len() < 3 {
        return Err(TurbonnxError::Shape(format!(
            "{op}: X must have rank >= 3, got {}",
            x_shape.len()
        )));
    }

    let kernel_shape = kernel_shape_from(op, node, w_shape)?;
    let rank = kernel_shape.len();
    let in_dims = x_shape[2..].to_vec();
    if in_dims.len() != rank {
        return Err(TurbonnxError::Shape(format!(
            "{op}: X's spatial rank {} does not match the kernel's {rank}",
            in_dims.len()
        )));
    }
    let strides = positive_dims(op, "strides", node, rank)?;
    let dilations = positive_dims(op, "dilations", node, rank)?;
    Ok(ConvDims {
        kernel_shape,
        in_dims,
        strides,
        dilations,
    })
}

/// `ValidateInputShape`'s channel rules for Conv and ConvInteger: `C`
/// equals W's channels times `group`, and `M` divides by `group`.
pub(super) fn check_conv_channels(
    op: &str,
    c: usize,
    w_channels: usize,
    m: usize,
    group: usize,
) -> Result<()> {
    if c != w_channels
        .checked_mul(group)
        .ok_or_else(|| shape_overflow(op))?
    {
        return Err(TurbonnxError::Model(format!(
            "{op}: input channels C ({c}) is not equal to kernel channels ({w_channels}) * group ({group})"
        )));
    }
    if !m.is_multiple_of(group) {
        return Err(TurbonnxError::Model(format!(
            "{op}: output channels M ({m}) is not divisible by group ({group})"
        )));
    }
    Ok(())
}

/// `sgemm`'s own doc says every caller validates `a`/`b`/`c` lengths
/// against `m`/`n`/`k` before calling it, returning `Err(Shape)` instead
/// of reaching its internal `assert!`: Conv's and ConvTranspose's
/// call sites didn't, relying only on the buffer sizes being correct by
/// construction. This makes that check explicit and checked, so a future
/// change to either call site's buffer-size arithmetic fails safely
/// (`Err`) instead of either panicking inside `sgemm` or (if the checked
/// multiply itself were skipped) silently reading/writing out of bounds.
pub(super) fn check_sgemm_dims(
    op: &str,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &[f32],
) -> Result<()> {
    let mk = m.checked_mul(k).ok_or_else(|| shape_overflow(op))?;
    let kn = k.checked_mul(n).ok_or_else(|| shape_overflow(op))?;
    let mn = m.checked_mul(n).ok_or_else(|| shape_overflow(op))?;
    if a.len() < mk || b.len() < kn || c.len() < mn {
        return Err(TurbonnxError::Shape(format!(
            "{op}: sgemm operand too small for m={m}, n={n}, k={k}"
        )));
    }
    Ok(())
}

/// Conv and ConvTranspose share the same bias-shape rule: an optional
/// 1-D tensor of exactly `m` (output channels) elements. Checked once
/// here instead of once per op.
pub(super) fn check_bias_shape(op: &str, bias: Option<&ArrayD<f32>>, m: usize) -> Result<()> {
    if let Some(ba) = bias
        && (ba.ndim() != 1 || ba.len() != m)
    {
        return Err(TurbonnxError::Shape(format!(
            "{op}: bias must be a 1-D tensor of size {m} (output channels), got {:?}",
            ba.shape()
        )));
    }
    Ok(())
}

/// The per-batch bias-add loop, identical between Conv and ConvTranspose:
/// `Y[n, m, ...] += B[m]` broadcast over every spatial position.
pub(super) fn add_bias(
    y: &mut [f32],
    bias: Option<&ArrayD<f32>>,
    n: usize,
    m: usize,
    out_spatial: usize,
) {
    let Some(bias) = bias else {
        return;
    };
    for ni in 0..n {
        for mi in 0..m {
            // Bounded: `off + out_spatial <= n * m * out_spatial ==
            // y.len()`, which the caller sized with `checked_product`.
            let off = (ni * m + mi) * out_spatial;
            let bv = bias[mi];
            for v in &mut y[off..off + out_spatial] {
                *v += bv;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        check_sgemm_dims, column_major_flat_signed, pool_output_size, row_major_flat_signed,
    };

    /// Every `sgemm` call site must reject an undersized operand before
    /// reaching `sgemm`'s own internal `assert!`.
    #[test]
    fn check_sgemm_dims_rejects_undersized_buffers() {
        let a = vec![0.0f32; 6]; // needs m*k = 2*3 = 6: exactly enough.
        let b = vec![0.0f32; 3]; // needs k*n = 3*4 = 12: too small.
        let c = vec![0.0f32; 8]; // needs m*n = 2*4 = 8: exactly enough.
        assert!(check_sgemm_dims("Test", 2, 4, 3, &a, &b, &c).is_err());
    }

    #[test]
    fn check_sgemm_dims_accepts_exact_buffers() {
        let a = vec![0.0f32; 6];
        let b = vec![0.0f32; 12];
        let c = vec![0.0f32; 8];
        assert!(check_sgemm_dims("Test", 2, 4, 3, &a, &b, &c).is_ok());
    }

    /// The not-found `-1` terms add up across axes, so the flat index can
    /// pass `i64::MIN` even when `product(dims)` (2^62 here) fits; that
    /// must be `None`.
    #[test]
    fn flat_signed_overflow_is_none() {
        let big = 1usize << 62;
        let all_missing = [-1i64; 5];
        assert_eq!(
            row_major_flat_signed(&all_missing, &[1, 1, 1, 1, big]),
            None
        );
        assert_eq!(
            column_major_flat_signed(&all_missing, &[big, 1, 1, 1, 1]),
            None
        );
        assert_eq!(row_major_flat_signed(&[0, 1, 2], &[2, 3, 4]), Some(6));
        assert_eq!(column_major_flat_signed(&[0, 1, 2], &[2, 3, 4]), Some(14));
    }

    /// `ceil_mode`'s `f32` quotient rounds `i64::MAX - 2` up to `2^63`,
    /// where `as i64` saturates; the `+ 1` after it must be `Err`.
    #[test]
    fn pool_output_size_ceil_mode_near_i64_max_is_err() {
        assert!(pool_output_size(i64::MAX - 1, 1, 1, 0, 0, 1, true).is_err());
        assert_eq!(pool_output_size(5, 2, 2, 0, 0, 1, true).unwrap(), 3);
    }
}
