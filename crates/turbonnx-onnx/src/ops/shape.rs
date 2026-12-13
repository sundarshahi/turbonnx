// Ported from onnxruntime v1.32.0
// onnxruntime/core/providers/cpu/tensor/{reshape_helper.h,squeeze.h,unsqueeze.h,
// unsqueeze.cc,split.h,split.cc,slice.cc,slice_helper.h,gather.cc,
// gather_elements.cc,expand.cc,tile.cc,scatter_nd.cc,shape_op.h},
// onnxruntime/core/providers/cpu/nn/flatten.h,
// onnxruntime/core/providers/cpu/generator/{range.cc,constant_of_shape.cc}.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Shape and indexing ops: Shape, Reshape, Flatten, Transpose, Squeeze,
//! Unsqueeze, Concat, Split, Slice, Gather, GatherElements, Expand, Tile,
//! Range, ConstantOfShape, ScatterND.

use std::borrow::Cow;

use ndarray::{ArrayD, Axis, IxDyn, concatenate};

use super::elementwise::broadcast_shape;
use super::{Node, check_out, count_copy, norm_axis, take_input};
use crate::error::{Result, TurbonnxError};
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// Shared dtype dispatch.
//
// Shape ops move data without interpreting it, so every single-tensor op
// below is written once, generic over the element type (`T: Elem`, i.e.
// `Clone`); `dispatch!` is the one place that matches on the `Tensor`
// variant to pick which monomorphization to call.

/// Bridges a `Tensor` variant to its element type, so a generic op body
/// (selected once via `dispatch!`, on the first/data tensor) can pull out
/// any *other* tensor expected to share that dtype (Concat's later inputs,
/// ScatterND's `updates`) without a second enum match.
trait Elem: Copy + 'static {
    fn unwrap(t: &Tensor) -> Option<&ArrayD<Self>>;
    fn wrap(a: ArrayD<Self>) -> Tensor;
}

macro_rules! impl_elem {
    ($t:ty, $Variant:ident) => {
        impl Elem for $t {
            fn unwrap(t: &Tensor) -> Option<&ArrayD<Self>> {
                match t {
                    Tensor::$Variant(a) => Some(a),
                    _ => None,
                }
            }
            fn wrap(a: ArrayD<Self>) -> Tensor {
                Tensor::$Variant(a)
            }
        }
    };
}

impl_elem!(f32, F32);
impl_elem!(f64, F64);
impl_elem!(i64, I64);
impl_elem!(i32, I32);
impl_elem!(i8, I8);
impl_elem!(u8, U8);
impl_elem!(bool, Bool);

/// Extracts a tensor expected to share a dtype already fixed by
/// `dispatch!`'s match, erroring (never panicking) if it doesn't.
fn as_elem<'a, T: Elem>(t: &'a Tensor, op: &str) -> Result<&'a ArrayD<T>> {
    T::unwrap(t).ok_or_else(|| {
        TurbonnxError::Type(format!(
            "{op}: dtype mismatch, got {:?}, expected to match the first tensor",
            t.dtype()
        ))
    })
}

/// The one dispatcher, on the `Tensor` variant, shared by every op below
/// that only moves data: `dispatch!(x, |a| body)` matches `x`, binds `a` to
/// the inner `&ArrayD<T>` for whichever variant it is, evaluates `body`
/// (any expression of type `ArrayD<T>`, typically ending in `?`), and
/// rewraps the result in that same variant.
macro_rules! dispatch {
    ($x:expr, |$a:ident| $body:expr) => {
        match $x {
            Tensor::F32($a) => Elem::wrap($body),
            Tensor::F64($a) => Elem::wrap($body),
            Tensor::I64($a) => Elem::wrap($body),
            Tensor::I32($a) => Elem::wrap($body),
            Tensor::I8($a) => Elem::wrap($body),
            Tensor::U8($a) => Elem::wrap($body),
            Tensor::Bool($a) => Elem::wrap($body),
        }
    };
}

// ---------------------------------------------------------------------------
// Small shared helpers.

/// Converts a flattened shape-like `i64` list (a Shape/Expand/Tile input,
/// etc.) to `usize` dims, rejecting negatives with `Err(Model)` instead of
/// panicking on the `as` cast.
fn to_usize_dims(dims: &[i64], op: &str) -> Result<Vec<usize>> {
    dims.iter()
        .map(|&d| {
            usize::try_from(d)
                .map_err(|_| TurbonnxError::Model(format!("{op}: negative dimension {d}")))
        })
        .collect()
}

/// Reshapes `a` to `shape` (same total element count), copying if `a`'s
/// current memory layout doesn't already support it as a pure relabeling
/// (e.g. a non-contiguous array coming out of Transpose).
fn reshape_to<T: Copy + 'static>(a: &ArrayD<T>, shape: &[usize]) -> Result<ArrayD<T>> {
    let err = |e| TurbonnxError::Shape(format!("cannot reshape {:?} to {shape:?}: {e}", a.shape()));
    // The copy goes into a block from the session's slots when one fits.
    a.to_shape(IxDyn(shape))
        .map_err(err)
        .map(|c| super::arena::standard_copy(c.view()))
}

/// `a` relabeled to `shape` in place: a standard-layout buffer is moved,
/// anything else is copied once (and counted).
fn move_to_shape<T: Copy + 'static>(a: ArrayD<T>, shape: &[usize]) -> Result<ArrayD<T>> {
    if !a.is_standard_layout() {
        count_copy(a.len());
        return reshape_to(&a, shape);
    }
    let from = a.shape().to_vec();
    a.into_shape_with_order(IxDyn(shape))
        .map_err(|e| TurbonnxError::Shape(format!("cannot reshape {from:?} to {shape:?}: {e}")))
}

/// The output of Reshape, Flatten, Squeeze and Unsqueeze: `x`'s elements
/// under `shape`. An owned `x` keeps its buffer; a borrowed one is copied.
fn relabel(x: Cow<'_, Tensor>, shape: &[usize]) -> Result<Tensor> {
    Ok(match x {
        Cow::Owned(t) => dispatch!(t, |a| move_to_shape(a, shape)?),
        Cow::Borrowed(t) => {
            count_copy(t.len());
            dispatch!(t, |a| reshape_to(a, shape)?)
        }
    })
}

// ---------------------------------------------------------------------------
// Shape (opset 15's start/end attributes; defaults are the identity slice).

pub(crate) fn shape(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let rank = x.shape().len() as i64;
    let clamp = |v: i64| -> i64 {
        let v = if v < 0 { v.saturating_add(rank) } else { v };
        v.clamp(0, rank)
    };
    // `start`/`end` are opset 15 additions (`shape_op.h`); below that they
    // don't exist on the node and must be ignored, like Squeeze/Unsqueeze/
    // Split's own explicit opset gates on their newer attributes/inputs.
    let (start_attr, end_attr) = if node.opset >= 15 {
        (node.attr_i("start"), node.attr_i("end"))
    } else {
        (None, None)
    };
    let start = clamp(start_attr.unwrap_or(0));
    let end = clamp(end_attr.unwrap_or(rank));
    let len = (end - start).max(0) as usize;
    let dims: Vec<i64> = x.shape()[start as usize..start as usize + len]
        .iter()
        .map(|&d| d as i64)
        .collect();
    Ok(vec![Tensor::I64(
        ArrayD::from_shape_vec(IxDyn(&[len]), dims).expect("length matches the dims collected"),
    )])
}

// ---------------------------------------------------------------------------
// Reshape (opset 14's allowzero attribute).

/// Resolves Reshape's requested shape against `input_shape`, per ORT's
/// `ReshapeHelper` (`reshape_helper.h`): at most one `-1` (inferred from the
/// total element count), and -- when `allow_zero` is false -- a `0` dim
/// copies the corresponding input dim instead of literally sizing to zero.
fn resolve_reshape(
    input_shape: &[usize],
    requested: &[i64],
    allow_zero: bool,
) -> Result<Vec<usize>> {
    let n = requested.len();
    let mut dims = vec![0i64; n];
    let mut unknown: Option<usize> = None;
    let mut size: i64 = 1;
    let mut size_for_inference: i64 = 1;
    let mut has_zero_dim = false;

    let overflow = || TurbonnxError::Shape("Reshape: requested shape overflows".to_string());

    for i in 0..n {
        let mut d = requested[i];
        if d < -1 {
            return Err(TurbonnxError::Model(format!(
                "Reshape: a dimension cannot be less than -1, got {d}"
            )));
        }
        if d == -1 {
            if unknown.is_some() {
                return Err(TurbonnxError::Model(
                    "Reshape: at most one dimension can be -1".to_string(),
                ));
            }
            unknown = Some(i);
            continue;
        }
        if !allow_zero && d == 0 {
            if i >= input_shape.len() {
                return Err(TurbonnxError::Model(
                    "Reshape: a zero dimension exceeds the input tensor's rank".to_string(),
                ));
            }
            d = input_shape[i] as i64;
        }
        dims[i] = d;
        size = size.checked_mul(d).ok_or_else(overflow)?;
        if d == 0 {
            has_zero_dim = allow_zero;
        } else {
            size_for_inference = size_for_inference.checked_mul(d).ok_or_else(overflow)?;
        }
    }

    let input_size: i64 = input_shape.iter().map(|&d| d as i64).product();

    if let Some(u) = unknown {
        if has_zero_dim {
            if input_size != 0 || size_for_inference == 0 {
                return Err(TurbonnxError::Shape(format!(
                    "Reshape: cannot infer the -1 dimension, input shape {input_shape:?}, requested {requested:?}"
                )));
            }
            let mut input_nonzero: i64 = 1;
            for &d in input_shape {
                if d != 0 {
                    input_nonzero = input_nonzero.checked_mul(d as i64).ok_or_else(overflow)?;
                }
            }
            if input_nonzero % size_for_inference != 0 {
                return Err(TurbonnxError::Shape(format!(
                    "Reshape: cannot infer the -1 dimension, input shape {input_shape:?}, requested {requested:?}"
                )));
            }
            dims[u] = input_nonzero / size_for_inference;
        } else {
            if size == 0 || input_size % size != 0 {
                return Err(TurbonnxError::Shape(format!(
                    "Reshape: cannot infer the -1 dimension, input shape {input_shape:?}, requested {requested:?}"
                )));
            }
            dims[u] = input_size / size;
        }
    } else if input_size != size {
        return Err(TurbonnxError::Shape(format!(
            "Reshape: cannot reshape {input_shape:?} to {requested:?}"
        )));
    }

    dims.iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| {
                TurbonnxError::Model(format!("Reshape: negative resolved dimension {d}"))
            })
        })
        .collect()
}

pub(crate) fn reshape(
    node: &Node,
    mut inputs: Vec<Option<Cow<'_, Tensor>>>,
) -> Result<Vec<Tensor>> {
    let x = take_input(&mut inputs, 0)?;
    let requested = take_input(&mut inputs, 1)?.as_i64_vec()?;
    // `allowzero` is an opset 14 addition (`reshape_helper.h`); below that
    // it doesn't exist on the node and must behave as 0, like Squeeze/
    // Unsqueeze/Split's own explicit opset gates on their newer attributes.
    let allow_zero = node.opset >= 14 && node.attr_i("allowzero").unwrap_or(0) != 0;
    let shape = resolve_reshape(x.shape(), &requested, allow_zero)?;
    Ok(vec![relabel(x, &shape)?])
}

// ---------------------------------------------------------------------------
// Flatten.

pub(crate) fn flatten(
    node: &Node,
    mut inputs: Vec<Option<Cow<'_, Tensor>>>,
) -> Result<Vec<Tensor>> {
    let x = take_input(&mut inputs, 0)?;
    let rank = x.shape().len();
    let axis_attr = node.attr_i("axis").unwrap_or(1);
    // Flatten's valid range is [-rank, rank] (axis == rank is allowed, unlike
    // `norm_axis`'s [-rank, rank) -- see `nn/flatten.h`'s own comment).
    let axis = if axis_attr < 0 {
        norm_axis(axis_attr, rank)?
    } else {
        let a = usize::try_from(axis_attr)
            .map_err(|_| TurbonnxError::Model(format!("Flatten: invalid axis {axis_attr}")))?;
        if a > rank {
            return Err(TurbonnxError::Model(format!(
                "Flatten: axis {axis_attr} out of range for rank {rank}"
            )));
        }
        a
    };
    let dim0: usize = x.shape()[..axis].iter().product();
    let dim1: usize = x.shape()[axis..].iter().product();
    Ok(vec![relabel(x, &[dim0, dim1])?])
}

// ---------------------------------------------------------------------------
// Transpose.

pub(crate) fn transpose(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let rank = x.shape().len();
    let perm: Vec<usize> = match node.attr_ints("perm") {
        Some(p) => {
            if p.len() != rank {
                return Err(TurbonnxError::Model(format!(
                    "Transpose: 'perm' length {} does not match rank {rank}",
                    p.len()
                )));
            }
            let mut seen = vec![false; rank];
            let mut out = Vec::with_capacity(rank);
            for &a in &p {
                let idx = norm_axis(a, rank)?;
                if seen[idx] {
                    return Err(TurbonnxError::Model(
                        "Transpose: 'perm' has a duplicate axis".to_string(),
                    ));
                }
                seen[idx] = true;
                out.push(idx);
            }
            out
        }
        None => (0..rank).rev().collect(),
    };
    // Materialized in standard layout here, once, so no consumer has to
    // copy it again to get a contiguous buffer. A stride-only relabel was
    // measured and is no faster overall (1T, Transpose plus its consumers;
    // every figure below was taken with the machine at load ~10, so read
    // the ratios, not the absolute ms):
    // with ndarray elementwise ops, STT 548 vs 424 ms and RF-DETR 152 vs
    // 130 ms (the repeat run; Task 2's table shows the first, 550 vs 427
    // and 152 vs 130); with the turbonnx-cpu kernels, which copy strided operands
    // first, STT 131-138 vs 129-134 ms and RF-DETR 51 vs 52 ms. At default
    // threads the relabel loses outright (whole run, median of 5 interleaved):
    // STT int8 833 vs 553 ms and RF-DETR 476 vs 408 ms, as LayerNorm, Gelu,
    // Concat and Mul then read strided inputs.
    // A standard-layout input goes through `transpose_copy`; any other
    // through ndarray's element-by-element copy.
    let out_shape: Vec<usize> = perm.iter().map(|&p| x.shape()[p]).collect();
    let out = dispatch!(x, |a| match a.as_slice() {
        Some(src) =>
            ArrayD::from_shape_vec(IxDyn(&out_shape), transpose_copy(src, a.shape(), &perm))
                .expect("transpose_copy fills the output shape"),
        None => super::arena::standard_copy(a.view().permuted_axes(IxDyn(&perm))),
    });
    Ok(vec![out])
}

/// Rows (and columns) per cache tile when the output's last axis is strided
/// in the input.
const TRANSPOSE_TILE: usize = 16;

/// `x` (row-major, `shape`) with its axes permuted by `perm`, as a new
/// row-major buffer: `strided_copy` with the input's strides in `perm`
/// order.
pub(crate) fn transpose_copy<T: Copy + Send + Sync + 'static>(
    x: &[T],
    shape: &[usize],
    perm: &[usize],
) -> Vec<T> {
    let strides = row_major_strides(shape);
    let dims: Vec<(usize, isize)> = perm.iter().map(|&p| (shape[p], strides[p])).collect();
    strided_copy(x, 0, &dims)
}

/// Row-major strides of `shape`, in elements. Every caller's `shape` is a
/// real tensor's, so the products fit.
fn row_major_strides(shape: &[usize]) -> Vec<isize> {
    let mut strides = vec![1isize; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * shape[k + 1] as isize;
    }
    strides
}

/// `a`'s values in row-major order: `strided_copy` when its memory is one block in some order
/// (a permuted view), else an element-by-element walk.
pub(crate) fn row_major<T: Copy + Send + Sync + 'static>(a: &ArrayD<T>) -> Vec<T> {
    if let Some(mem) = a.as_slice_memory_order()
        && a.strides().iter().all(|&s| s >= 0)
    {
        let dims: Vec<(usize, isize)> = a
            .shape()
            .iter()
            .copied()
            .zip(a.strides().iter().copied())
            .collect();
        return strided_copy(mem, 0, &dims);
    }
    a.iter().copied().collect()
}

/// The row-major array with `dims` (size, stride in `x`) per axis whose
/// element at index `i` is `x[offset + sum(i[k] * stride[k])]`: a pure copy,
/// so the bits are the input's. Transpose and Slice are this with their own
/// strides; every index the caller describes must lie inside `x`.
///
/// Size-1 axes are dropped and axes whose strides chain are merged, which
/// leaves output rows (the last axis) that are either a contiguous run of
/// `x` (copied whole) or a strided one. In the strided case, when the axis
/// before reads `x` at stride 1, rows go in groups of `TRANSPOSE_TILE`
/// filled a tile of columns at a time, so each cache line of `x` is used
/// whole. Output rows are split across rayon tasks, each writing its own.
pub(crate) fn strided_copy<T: Copy + Send + Sync + 'static>(
    x: &[T],
    offset: usize,
    dims: &[(usize, isize)],
) -> Vec<T> {
    let total: usize = dims.iter().map(|&(d, _)| d).product();
    if total == 0 {
        return Vec::new();
    }
    let mut merged: Vec<(usize, isize)> = Vec::new();
    for &(d, s) in dims {
        if d == 1 {
            continue;
        }
        match merged.last_mut() {
            Some((ld, ls)) if *ls == s * d as isize => {
                *ld *= d;
                *ls = s;
            }
            _ => merged.push((d, s)),
        }
    }
    let Some(&(row_len, col_stride)) = merged.last() else {
        return vec![x[offset]];
    };
    let outer = &merged[..merged.len() - 1];
    // Every index the description reaches lies in `x`: checked once here, so the copies below
    // read without a check per value.
    let (lo, hi) = merged
        .iter()
        .fold((offset as isize, offset as isize), |(lo, hi), &(d, s)| {
            let span = (d as isize - 1) * s;
            if s < 0 {
                (lo + span, hi)
            } else {
                (lo, hi + span)
            }
        });
    assert!(
        lo >= 0 && (hi as usize) < x.len(),
        "strided_copy: an index outside the input"
    );
    // The axis before the rows, when it reads `x` at stride 1.
    let tiled = col_stride != 1 && outer.last().is_some_and(|&(_, s)| s == 1);
    // Whole 16 x 16 tiles of 4-byte values go through NEON 4 x 4 transposes.
    #[cfg(target_arch = "aarch64")]
    let neon = if turbonnx_cpu::isa::caps().neon {
        size_of::<T>() == 4 && align_of::<T>() == 4
    } else {
        false
    };
    let fill = |first_row: usize, dst: &mut [std::mem::MaybeUninit<T>]| {
        let rows = dst.len() / row_len;
        // An odometer over the outer axes: `pos` and the input offset of the current row, set
        // once from `first_row` and stepped per row (no division per row).
        let (mut pos, mut base) = (vec![0usize; outer.len()], offset as isize);
        let mut rest = first_row;
        for (p, &(d, s)) in pos.iter_mut().zip(outer).rev() {
            *p = rest % d;
            base += *p as isize * s;
            rest /= d;
        }
        let step = |pos: &mut [usize], base: &mut isize| {
            for (p, &(d, s)) in pos.iter_mut().zip(outer).rev() {
                *p += 1;
                *base += s;
                if *p < d {
                    return;
                }
                *p = 0;
                *base -= d as isize * s;
            }
        };
        let (src, out) = (x.as_ptr(), dst.as_mut_ptr().cast::<T>());
        let mut r = 0;
        while r < rows {
            if col_stride == 1 {
                // SAFETY: the row's `row_len` values from `base` lie in `x` (checked above);
                // output row `r` is in `dst`; the two never overlap.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.offset(base), out.add(r * row_len), row_len)
                };
                step(&mut pos, &mut base);
                r += 1;
                continue;
            }
            // Rows `r..r + g` start at `base + k`: one run of the axis before the rows, filled
            // a tile of columns at a time so each cache line of `x` is used whole.
            let g = match (tiled, pos.last()) {
                (true, Some(&p)) => TRANSPOSE_TILE
                    .min(outer[outer.len() - 1].0 - p)
                    .min(rows - r),
                _ => 1,
            };
            for c0 in (0..row_len).step_by(TRANSPOSE_TILE) {
                let c1 = (c0 + TRANSPOSE_TILE).min(row_len);
                #[cfg(target_arch = "aarch64")]
                let whole = g.min(c1 - c0) == TRANSPOSE_TILE;
                #[cfg(target_arch = "aarch64")]
                if neon && whole {
                    // SAFETY: the tile's rows `r..r + 16` and columns `c0..c0 + 16` lie in `x`
                    // (checked above) and in `dst`; `neon` holds only for 4-byte, 4-aligned T.
                    unsafe {
                        neon::tile16(
                            src.offset(base + c0 as isize * col_stride).cast(),
                            col_stride,
                            out.add(r * row_len + c0).cast(),
                            row_len,
                        )
                    };
                    continue;
                }
                for k in 0..g {
                    for c in c0..c1 {
                        // SAFETY: row `r + k`'s value `c` is in `x` (checked above) and its
                        // output in `dst`.
                        unsafe {
                            let v = src
                                .offset(base + k as isize + c as isize * col_stride)
                                .read();
                            out.add((r + k) * row_len + c).write(v);
                        }
                    }
                }
            }
            for _ in 0..g {
                step(&mut pos, &mut base);
            }
            r += g;
        }
    };
    let mut out = super::arena::alloc(total).unwrap_or_else(|| Vec::with_capacity(total));
    let dst = &mut out.spare_capacity_mut()[..total];
    // A copy runs at memory speed; tasks hold whole tiles of rows.
    let rows = total / row_len;
    let parts = turbonnx_cpu::par::parts(
        total.saturating_mul(size_of::<T>()),
        turbonnx_cpu::par::Work::Bytes,
        rows.div_ceil(TRANSPOSE_TILE),
    );
    let rows_per_task = rows.div_ceil(parts).next_multiple_of(TRANSPOSE_TILE);
    if parts > 1 {
        use rayon::prelude::*;
        dst.par_chunks_mut(rows_per_task * row_len)
            .enumerate()
            .for_each(|(i, chunk)| fill(i * rows_per_task, chunk));
    } else {
        fill(0, dst);
    }
    // SAFETY: `fill` wrote every one of the `total` elements: each output
    // row once, whole rows only (`total` is `row_len` times the product of
    // the other axes, so every chunk holds whole rows).
    unsafe { out.set_len(total) };
    out
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// One 16 x 16 tile of 4-byte values, as 4 x 4 register transposes:
    /// `out[k * ldo + c] = src[k + c * lds]` for every `k, c < 16`.
    ///
    /// # Safety
    ///
    /// Every such `src` value must be readable and every `out` value writable, the two apart.
    pub(super) unsafe fn tile16(src: *const u32, lds: isize, out: *mut u32, ldo: usize) {
        for kk in (0..16).step_by(4) {
            for cc in (0..16).step_by(4) {
                // SAFETY: inside the tile (the caller's contract).
                unsafe {
                    let at = |j: usize| src.offset(kk as isize + (cc + j) as isize * lds);
                    let (v0, v1, v2, v3) = (
                        vld1q_u32(at(0)),
                        vld1q_u32(at(1)),
                        vld1q_u32(at(2)),
                        vld1q_u32(at(3)),
                    );
                    let (t0, t1) = (vtrn1q_u32(v0, v1), vtrn2q_u32(v0, v1));
                    let (t2, t3) = (vtrn1q_u32(v2, v3), vtrn2q_u32(v2, v3));
                    let w = |a: uint32x4_t, b: uint32x4_t, hi: bool| {
                        let (a, b) = (vreinterpretq_u64_u32(a), vreinterpretq_u64_u32(b));
                        vreinterpretq_u32_u64(if hi {
                            vtrn2q_u64(a, b)
                        } else {
                            vtrn1q_u64(a, b)
                        })
                    };
                    let rows = [
                        w(t0, t2, false),
                        w(t1, t3, false),
                        w(t0, t2, true),
                        w(t1, t3, true),
                    ];
                    for (i, v) in rows.into_iter().enumerate() {
                        vst1q_u32(out.add((kk + i) * ldo + cc), v);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Squeeze (opset 13's axes-as-input).

pub(crate) fn squeeze(
    node: &Node,
    mut inputs: Vec<Option<Cow<'_, Tensor>>>,
) -> Result<Vec<Tensor>> {
    let x = take_input(&mut inputs, 0)?;
    let rank = x.shape().len();
    let axes: Option<Vec<i64>> = if node.opset >= 13 {
        match inputs.get(1).and_then(|t| t.as_deref()) {
            Some(t) => Some(t.as_i64_vec()?),
            None => None,
        }
    } else {
        node.attr_ints("axes")
    };

    let shape = x.shape();
    let squeeze_axes: Vec<usize> = match axes {
        Some(axes) => {
            let mut resolved: Vec<usize> = Vec::with_capacity(axes.len());
            for a in axes {
                let idx = norm_axis(a, rank)?;
                if shape[idx] != 1 {
                    return Err(TurbonnxError::Model(format!(
                        "Squeeze: dimension {idx} has size {}, not 1",
                        shape[idx]
                    )));
                }
                if resolved.contains(&idx) {
                    return Err(TurbonnxError::Model(
                        "Squeeze: 'axes' has a duplicate axis".to_string(),
                    ));
                }
                resolved.push(idx);
            }
            resolved
        }
        None => shape
            .iter()
            .enumerate()
            .filter(|&(_, &d)| d == 1)
            .map(|(i, _)| i)
            .collect(),
    };

    let new_shape: Vec<usize> = shape
        .iter()
        .enumerate()
        .filter(|(i, _)| !squeeze_axes.contains(i))
        .map(|(_, &d)| d)
        .collect();

    Ok(vec![relabel(x, &new_shape)?])
}

// ---------------------------------------------------------------------------
// Unsqueeze (opset 13's axes-as-input; axes normalize against the *output*
// rank, as the ONNX spec defines them).

pub(crate) fn unsqueeze(
    node: &Node,
    mut inputs: Vec<Option<Cow<'_, Tensor>>>,
) -> Result<Vec<Tensor>> {
    let x = take_input(&mut inputs, 0)?;
    let in_rank = x.shape().len();
    let axes_raw: Vec<i64> = if node.opset >= 13 {
        take_input(&mut inputs, 1)?.as_i64_vec()?
    } else {
        node.attr_ints("axes").ok_or_else(|| {
            TurbonnxError::Model("Unsqueeze requires an 'axes' attribute".to_string())
        })?
    };
    if axes_raw.is_empty() {
        return Err(TurbonnxError::Model(
            "Unsqueeze: 'axes' must not be empty".to_string(),
        ));
    }

    let out_rank = in_rank + axes_raw.len();
    let mut axes: Vec<usize> = axes_raw
        .iter()
        .map(|&a| norm_axis(a, out_rank))
        .collect::<Result<_>>()?;
    axes.sort_unstable();
    if axes.windows(2).any(|w| w[0] == w[1]) {
        return Err(TurbonnxError::Model(
            "Unsqueeze: 'axes' has a duplicate axis".to_string(),
        ));
    }

    let mut out_shape = Vec::with_capacity(out_rank);
    let mut in_iter = x.shape().iter();
    let mut ai = 0;
    for pos in 0..out_rank {
        if ai < axes.len() && axes[ai] == pos {
            out_shape.push(1);
            ai += 1;
        } else {
            out_shape.push(
                *in_iter
                    .next()
                    .expect("remaining input dims match remaining output positions"),
            );
        }
    }

    Ok(vec![relabel(x, &out_shape)?])
}

// ---------------------------------------------------------------------------
// Concat.

pub(crate) fn concat(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let tensors: Vec<&Tensor> = (0..inputs.len())
        .map(|i| Node::input(inputs, i))
        .collect::<Result<_>>()?;
    let Some(&first) = tensors.first() else {
        return Err(TurbonnxError::Model(
            "Concat requires at least one input".to_string(),
        ));
    };
    let rank = first.shape().len();
    let axis_attr = node
        .attr_i("axis")
        .ok_or_else(|| TurbonnxError::Model("Concat requires an 'axis' attribute".to_string()))?;
    let axis = norm_axis(axis_attr, rank)?;

    for &t in &tensors[1..] {
        if t.dtype() != first.dtype() {
            return Err(TurbonnxError::Type(format!(
                "Concat dtype mismatch: {:?} vs {:?}",
                first.dtype(),
                t.dtype()
            )));
        }
        if t.shape().len() != rank {
            return Err(TurbonnxError::Shape(format!(
                "Concat: rank mismatch {:?} vs {:?}",
                first.shape(),
                t.shape()
            )));
        }
        for d in 0..rank {
            if d != axis && t.shape()[d] != first.shape()[d] {
                return Err(TurbonnxError::Shape(format!(
                    "Concat: dim {d} mismatch between {:?} and {:?}",
                    first.shape(),
                    t.shape()
                )));
            }
        }
    }

    let mut out_shape = first.shape().to_vec();
    out_shape[axis] = tensors
        .iter()
        .try_fold(0usize, |acc, t| acc.checked_add(t.shape()[axis]))
        .ok_or_else(|| super::shape_overflow("Concat"))?;
    let out = dispatch!(first, |a| {
        check_out(a, "Concat", &out_shape)?;
        let mut views = vec![a.view()];
        for &t in &tensors[1..] {
            views.push(as_elem(t, "Concat")?.view());
        }
        let slices: Option<Vec<&[_]>> = views.iter().map(|v| v.to_slice()).collect();
        if let Some(slices) = slices {
            let out = concat_runs(&slices, &out_shape, axis)?;
            ArrayD::from_shape_vec(IxDyn(&out_shape), out).expect("length matches shape")
        } else if super::arena::active() {
            // Row-major, each index of the axes before `axis` takes each
            // input's run for it in turn (as `concatenate` lays it out), in
            // a buffer that can come from the session's slots.
            let rows: Vec<_> = views.iter().map(|v| v.as_standard_layout()).collect();
            let slices: Vec<&[_]> = rows
                .iter()
                .map(|r| r.as_slice().expect("standard layout is contiguous"))
                .collect();
            let out = concat_runs(&slices, &out_shape, axis)?;
            ArrayD::from_shape_vec(IxDyn(&out_shape), out).expect("length matches shape")
        } else {
            concatenate(Axis(axis), &views)
                .map_err(|e| TurbonnxError::Shape(format!("Concat: {e}")))?
        }
    });
    Ok(vec![out])
}

/// Concat of row-major inputs along `axis`: each index of the axes before it takes each input's
/// run for it in turn, as `concatenate` lays them out. A run under 16 values is pushed value by
/// value (rfdetr_nano's `[1, 300, 64, 1]` pairs on their last axis copy runs of 1). A pure copy.
fn concat_runs<T: Copy + 'static>(xs: &[&[T]], out_shape: &[usize], axis: usize) -> Result<Vec<T>> {
    let total = super::checked_product("Concat", out_shape)?;
    let mut out = super::try_reserved_vec("Concat", total)?;
    let outer: usize = out_shape[..axis].iter().product();
    if total == 0 {
        return Ok(out);
    }
    let runs: Vec<usize> = xs.iter().map(|x| x.len() / outer).collect();
    for o in 0..outer {
        for (x, &run) in xs.iter().zip(&runs) {
            let src = &x[o * run..][..run];
            if run < 16 {
                for &v in src {
                    out.push(v);
                }
            } else {
                out.extend_from_slice(src);
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Split (opset 13's split-as-input, opset 18's num_outputs): one copy of a
// contiguous range of `axis` per output.

pub(crate) fn split(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let rank = x.shape().len();
    let axis = norm_axis(node.attr_i("axis").unwrap_or(0), rank)?;
    let dim = x.shape()[axis];
    let n_out = node.proto.output.len();
    if n_out == 0 {
        return Err(TurbonnxError::Model(
            "Split: at least one output is required".to_string(),
        ));
    }

    let explicit_split: Option<Vec<i64>> = if node.opset >= 13 {
        match inputs.get(1).copied().flatten() {
            Some(t) => Some(t.as_i64_vec()?),
            None => None,
        }
    } else {
        node.attr_ints("split")
    };
    let num_outputs_attr = if node.opset >= 18 {
        node.attr_i("num_outputs")
    } else {
        None
    };

    let sizes: Vec<usize> = if let Some(sizes) = explicit_split {
        if sizes.len() != n_out {
            return Err(TurbonnxError::Model(format!(
                "Split: 'split' has {} entries but there are {n_out} outputs",
                sizes.len()
            )));
        }
        let mut remaining = dim as i64;
        let mut out = Vec::with_capacity(n_out);
        for &s in &sizes {
            if s < 0 {
                return Err(TurbonnxError::Model(
                    "Split: 'split' values must be >= 0".to_string(),
                ));
            }
            if s > remaining {
                return Err(TurbonnxError::Model(
                    "Split: 'split' exceeds the remaining axis size".to_string(),
                ));
            }
            remaining -= s;
            out.push(s as usize);
        }
        if remaining != 0 {
            return Err(TurbonnxError::Model(
                "Split: 'split' does not sum to the axis size".to_string(),
            ));
        }
        out
    } else if let Some(num_outputs) = num_outputs_attr {
        if num_outputs <= 0 || num_outputs as usize != n_out {
            return Err(TurbonnxError::Model(
                "Split: 'num_outputs' must be positive and match the node's output count"
                    .to_string(),
            ));
        }
        let num_outputs = num_outputs as usize;
        let split_size = dim.div_ceil(num_outputs);
        let last = dim as i64 - split_size as i64 * (num_outputs as i64 - 1);
        if last < 0 {
            return Err(TurbonnxError::Model(
                "Split: 'num_outputs' produces a negative final chunk".to_string(),
            ));
        }
        let mut out = vec![split_size; num_outputs];
        *out.last_mut().expect("num_outputs > 0") = last as usize;
        out
    } else {
        if dim % n_out != 0 {
            return Err(TurbonnxError::Model(format!(
                "Split: axis size {dim} does not divide evenly into {n_out} outputs"
            )));
        }
        vec![dim / n_out; n_out]
    };

    let mut outputs = Vec::with_capacity(n_out);
    let mut start = 0usize;
    for &len in &sizes {
        let end = start + len;
        // A contiguous range of `axis`: one copy, into a block from the
        // session's slots when one fits.
        outputs.push(dispatch!(x, |a| super::arena::standard_copy(
            a.slice_axis(Axis(axis), ndarray::Slice::from(start..end))
        )));
        start = end;
    }
    Ok(outputs)
}

// ---------------------------------------------------------------------------
// Slice. Clamps per `slice_helper.h`'s `PrepareForComputeHelper` and never
// errors on an out-of-range value.

/// Before opset 10 `starts`, `ends` and `axes` are attributes and every step
/// is 1; from 10 they are inputs. Both forms clamp the same way.
pub(crate) fn slice(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let rank = x.shape().len();
    if rank == 0 {
        return Err(TurbonnxError::Model(
            "Slice: cannot slice a scalar".to_string(),
        ));
    }
    let (starts, ends, axes, steps) = if node.opset < 10 {
        let required = |name: &str| {
            node.attr_ints(name).ok_or_else(|| {
                TurbonnxError::Model(format!("Slice: attribute '{name}' is required"))
            })
        };
        let (starts, ends) = (required("starts")?, required("ends")?);
        let n = starts.len();
        let axes = node
            .attr_ints("axes")
            .unwrap_or_else(|| (0..n as i64).collect());
        (starts, ends, axes, vec![1; n])
    } else {
        let starts = Node::input(inputs, 1)?.as_i64_vec()?;
        let ends = Node::input(inputs, 2)?.as_i64_vec()?;
        let n = starts.len();
        let axes: Vec<i64> = match inputs.get(3).copied().flatten() {
            Some(t) => t.as_i64_vec()?,
            None => (0..n as i64).collect(),
        };
        let steps: Vec<i64> = match inputs.get(4).copied().flatten() {
            Some(t) => t.as_i64_vec()?,
            None => vec![1; n],
        };
        (starts, ends, axes, steps)
    };
    let n = starts.len();
    if ends.len() != n || axes.len() != n || steps.len() != n {
        return Err(TurbonnxError::Model(
            "Slice: 'starts'/'ends'/'axes'/'steps' must have the same length".to_string(),
        ));
    }

    // Default: the full range at step 1, for every axis `axes` doesn't name.
    let mut resolved: Vec<(i64, i64, i64)> = x.shape().iter().map(|&d| (0, d as i64, 1)).collect();
    let mut seen = vec![false; rank];

    for i in 0..n {
        let axis = norm_axis(axes[i], rank)?;
        if seen[axis] {
            return Err(TurbonnxError::Model(
                "Slice: 'axes' has duplicates".to_string(),
            ));
        }
        seen[axis] = true;

        let dim = x.shape()[axis] as i64;
        let step_in = steps[i];
        if step_in == 0 {
            return Err(TurbonnxError::Model(
                "Slice: 'steps' cannot be 0".to_string(),
            ));
        }
        if dim == 0 {
            resolved[axis] = (0, 0, 1);
            continue;
        }
        // Clamp step to avoid overflow on a stupidly large value.
        let step = step_in.clamp(-dim, dim);

        let mut start = starts[i];
        if start < 0 {
            start = start.saturating_add(dim);
        }
        start = if step < 0 {
            start.clamp(0, dim - 1)
        } else {
            start.clamp(0, dim)
        };

        let mut end = ends[i];
        // INT32_MAX/INT64_MAX are a special "to the end" sentinel.
        if end == i64::MAX || end == i64::from(i32::MAX) {
            end = if step < 0 { -1 } else { dim };
        } else {
            if end < 0 {
                end = end.saturating_add(dim);
            }
            end = if step < 0 {
                end.clamp(-1, dim)
            } else {
                end.clamp(0, dim)
            };
        }

        resolved[axis] = (start, end, step);
    }

    // A standard-layout input is one `strided_copy`: each axis starts at its
    // `start` and steps `step` input strides; any other through `select`.
    let strides = row_major_strides(x.shape());
    let offset: usize = resolved
        .iter()
        .zip(&strides)
        .map(|(&(start, end, _), &s)| {
            if start == end {
                0
            } else {
                start as usize * s as usize
            }
        })
        .sum();
    let dims: Vec<(usize, isize)> = resolved
        .iter()
        .zip(&strides)
        .map(|(&(start, end, step), &s)| (slice_len(start, end, step), step as isize * s))
        .collect();
    let out_shape: Vec<usize> = dims.iter().map(|&(d, _)| d).collect();
    let out = dispatch!(x, |a| match a.as_slice() {
        Some(src) => ArrayD::from_shape_vec(IxDyn(&out_shape), strided_copy(src, offset, &dims))
            .expect("strided_copy fills the output shape"),
        None => slice_generic(a, &resolved),
    });
    Ok(vec![out])
}

/// The number of indices `start, start + step, ..` before `end` (exclusive,
/// either direction): `slice_generic`'s own count.
fn slice_len(start: i64, end: i64, step: i64) -> usize {
    let span = if step > 0 { end - start } else { start - end };
    if span <= 0 {
        0
    } else {
        ((span - 1) / step.abs() + 1) as usize
    }
}

/// Slices `a` per `(start, end, step)` on each axis, by repeated `select`:
/// each axis's explicit index list (built below) is already bounds-checked
/// by the caller, so this never panics.
fn slice_generic<T: Clone>(a: &ArrayD<T>, resolved: &[(i64, i64, i64)]) -> ArrayD<T> {
    fn axis_indices((start, end, step): (i64, i64, i64)) -> Vec<usize> {
        let mut idxs = Vec::new();
        let mut cur = start;
        if step > 0 {
            while cur < end {
                idxs.push(cur as usize);
                cur += step;
            }
        } else {
            while cur > end {
                idxs.push(cur as usize);
                cur += step;
            }
        }
        idxs
    }

    let Some((first, rest)) = resolved.split_first() else {
        return a.clone();
    };
    let mut out = a.select(Axis(0), &axis_indices(*first));
    for (axis, &spec) in rest.iter().enumerate() {
        out = out.select(Axis(axis + 1), &axis_indices(spec));
    }
    out
}

// ---------------------------------------------------------------------------
// Gather.

pub(crate) fn gather(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let indices_t = Node::input(inputs, 1)?;
    let rank = x.shape().len();
    let axis = norm_axis(node.attr_i("axis").unwrap_or(0), rank)?;
    let axis_dim = x.shape()[axis] as i64;

    let idx_shape = indices_t.shape().to_vec();
    let mut resolved = Vec::with_capacity(idx_shape.iter().product());
    for raw in indices_t.as_i64_vec()? {
        let i = if raw < 0 { raw + axis_dim } else { raw };
        if i < 0 || i >= axis_dim {
            return Err(TurbonnxError::Model(format!(
                "Gather: index {raw} out of range for axis dim {axis_dim}"
            )));
        }
        resolved.push(i as usize);
    }

    let out = dispatch!(x, |a| gather_generic(a, axis, &resolved, &idx_shape)?);
    Ok(vec![out])
}

fn gather_generic<T: Copy + 'static>(
    a: &ArrayD<T>,
    axis: usize,
    resolved: &[usize],
    idx_shape: &[usize],
) -> Result<ArrayD<T>> {
    let mut out_shape = a.shape()[..axis].to_vec();
    out_shape.extend_from_slice(idx_shape);
    out_shape.extend_from_slice(&a.shape()[axis + 1..]);
    check_out(a, "Gather", &out_shape)?;
    // Row-major, each outer index takes the `inner`-long run of every
    // resolved index in turn: `select`'s elements, in a block from the
    // session's slots when one fits.
    let a = a.as_standard_layout();
    let src = a.as_slice().expect("standard layout is contiguous");
    let (dim, inner) = (
        a.shape()[axis],
        a.shape()[axis + 1..].iter().product::<usize>(),
    );
    let outer: usize = a.shape()[..axis].iter().product();
    let mut out = super::try_reserved_vec("Gather", outer * resolved.len() * inner)?;
    for o in 0..outer {
        for &i in resolved {
            out.extend_from_slice(&src[(o * dim + i) * inner..][..inner]);
        }
    }
    Ok(ArrayD::from_shape_vec(IxDyn(&out_shape), out).expect("length matches shape"))
}

// ---------------------------------------------------------------------------
// GatherElements.

fn to_i64_array(t: &Tensor) -> Result<ArrayD<i64>> {
    match t {
        Tensor::I64(a) => Ok(a.clone()),
        Tensor::I32(a) => Ok(a.mapv(i64::from)),
        other => Err(TurbonnxError::Type(format!(
            "expected I64 or I32 indices, got {:?}",
            other.dtype()
        ))),
    }
}

pub(crate) fn gather_elements(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let indices_t = Node::input(inputs, 1)?;
    let rank = x.shape().len();
    if rank == 0 {
        return Err(TurbonnxError::Model(
            "GatherElements: cannot operate on a scalar".to_string(),
        ));
    }
    if indices_t.shape().len() != rank {
        return Err(TurbonnxError::Shape(format!(
            "GatherElements: indices rank {} must equal data rank {rank}",
            indices_t.shape().len()
        )));
    }
    let axis = norm_axis(node.attr_i("axis").unwrap_or(0), rank)?;
    for d in 0..rank {
        if d != axis && indices_t.shape()[d] > x.shape()[d] {
            return Err(TurbonnxError::Shape(format!(
                "GatherElements: indices dim {d} ({}) exceeds data dim ({})",
                indices_t.shape()[d],
                x.shape()[d]
            )));
        }
    }
    let idx = to_i64_array(indices_t)?;
    let out = dispatch!(x, |a| gather_elements_generic(a, axis, &idx)?);
    Ok(vec![out])
}

fn gather_elements_generic<T: Clone>(
    a: &ArrayD<T>,
    axis: usize,
    idx: &ArrayD<i64>,
) -> Result<ArrayD<T>> {
    let axis_dim = a.shape()[axis] as i64;
    let rank = a.ndim();
    let mut out: Vec<T> = Vec::with_capacity(idx.len());
    let mut data_index = vec![0usize; rank];
    for (out_idx, &raw) in idx.indexed_iter() {
        let i = if raw < 0 { raw + axis_dim } else { raw };
        if i < 0 || i >= axis_dim {
            return Err(TurbonnxError::Model(format!(
                "GatherElements: index {raw} out of range for axis dim {axis_dim}"
            )));
        }
        for d in 0..rank {
            data_index[d] = if d == axis { i as usize } else { out_idx[d] };
        }
        out.push(a[data_index.as_slice()].clone());
    }
    ArrayD::from_shape_vec(IxDyn(idx.shape()), out)
        .map_err(|e| TurbonnxError::Shape(format!("GatherElements: {e}")))
}

// ---------------------------------------------------------------------------
// Expand (numpy multidirectional broadcasting, per `broadcast_shape`).

pub(crate) fn expand(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let shape_in = to_usize_dims(&Node::input(inputs, 1)?.as_i64_vec()?, "Expand")?;
    let out_shape = broadcast_shape(x.shape(), &shape_in)?;
    let out = dispatch!(x, |a| {
        check_out(a, "Expand", &out_shape)?;
        let v = a.broadcast(IxDyn(&out_shape)).ok_or_else(|| {
            TurbonnxError::Shape(format!(
                "Expand: cannot broadcast {:?} to {out_shape:?}",
                a.shape()
            ))
        })?;
        // A broadcast that is not contiguous copies to standard layout
        // either way; a contiguous one keeps its own layout.
        if v.as_slice_memory_order().is_some() {
            v.to_owned()
        } else {
            super::arena::standard_copy(v)
        }
    });
    Ok(vec![out])
}

// ---------------------------------------------------------------------------
// Tile.

pub(crate) fn tile(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let repeats_raw = Node::input(inputs, 1)?.as_i64_vec()?;
    if repeats_raw.len() != x.shape().len() {
        return Err(TurbonnxError::Model(
            "Tile: 'repeats' length must equal the input rank".to_string(),
        ));
    }
    let repeats = to_usize_dims(&repeats_raw, "Tile")?;
    let mut out_shape = Vec::with_capacity(repeats.len());
    for (&d, &r) in x.shape().iter().zip(&repeats) {
        out_shape.push(
            d.checked_mul(r)
                .ok_or_else(|| TurbonnxError::Shape("Tile: output size overflows".to_string()))?,
        );
    }
    let out = dispatch!(x, |a| {
        check_out(a, "Tile", &out_shape)?;
        match a.as_slice() {
            Some(src) => {
                ArrayD::from_shape_vec(IxDyn(&out_shape), tile_rows(src, a.shape(), &out_shape)?)
                    .expect("tile_rows fills the output shape")
            }
            None => tile_generic(a, &out_shape),
        }
    });
    Ok(vec![out])
}

/// Tile of a row-major `x`: each output row (the last axis) is its input row, picked by the
/// other axes' indices modulo the input's, repeated whole. A pure copy, so the bits are
/// `tile_generic`'s.
fn tile_rows<T: Copy + 'static>(
    x: &[T],
    in_shape: &[usize],
    out_shape: &[usize],
) -> Result<Vec<T>> {
    let total = super::checked_product("Tile", out_shape)?;
    let mut out = super::try_reserved_vec("Tile", total)?;
    let (Some((&row, in_outer)), Some((&out_row, out_outer))) =
        (in_shape.split_last(), out_shape.split_last())
    else {
        out.extend_from_slice(x);
        return Ok(out);
    };
    if total == 0 {
        return Ok(out);
    }
    // In rows: every dim is at least 1 here, as the output is not empty.
    let mut strides = vec![1usize; in_outer.len()];
    for d in (0..in_outer.len().saturating_sub(1)).rev() {
        strides[d] = strides[d + 1] * in_outer[d + 1];
    }
    let mut pos = vec![0usize; out_outer.len()];
    for _ in 0..total / out_row {
        let at: usize = pos
            .iter()
            .zip(in_outer)
            .zip(&strides)
            .map(|((&p, &d), &s)| p % d * s)
            .sum();
        let src = &x[at * row..][..row];
        for _ in 0..out_row / row {
            out.extend_from_slice(src);
        }
        super::odometer_step(&mut pos, out_outer);
    }
    Ok(out)
}

fn tile_generic<T: Copy + 'static>(a: &ArrayD<T>, out_shape: &[usize]) -> ArrayD<T> {
    let in_shape = a.shape().to_vec();
    let rank = in_shape.len();
    let mut src = vec![0usize; rank];
    super::arena::from_iter(
        out_shape,
        ndarray::indices(IxDyn(out_shape)).into_iter().map(|idx| {
            for d in 0..rank {
                src[d] = idx[d] % in_shape[d].max(1);
            }
            a[src.as_slice()]
        }),
    )
}

// ---------------------------------------------------------------------------
// Range.

pub(crate) fn range(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let start = Node::input(inputs, 0)?;
    let limit = Node::input(inputs, 1)?;
    let delta = inputs.get(2).copied().flatten();

    /// `ceil((limit - start) / delta)`, clamped to `>= 0`, per `range.cc`'s
    /// float path (used here for both the float and int dtypes -- the
    /// vendored node tests use small enough values that `f64` is exact).
    fn count(start: f64, limit: f64, delta: f64) -> Result<usize> {
        let c = ((limit - start) / delta).ceil();
        if !c.is_finite() {
            return Err(TurbonnxError::Shape(
                "Range: the computed element count is not finite".to_string(),
            ));
        }
        if c <= 0.0 {
            return Ok(0);
        }
        if c >= 9_223_372_036_854_775_808.0 {
            return Err(TurbonnxError::Shape(
                "Range: the computed number of elements exceeds the supported range".to_string(),
            ));
        }
        Ok(c as usize)
    }

    macro_rules! range_variant {
        ($Variant:ident, $T:ty, $zero:expr, $one:expr, $step:expr) => {{
            let scalar = |t: &Tensor| -> Result<$T> {
                match t {
                    Tensor::$Variant(a) if a.len() == 1 => Ok(*a.iter().next().expect("len == 1")),
                    Tensor::$Variant(_) => Err(TurbonnxError::Shape(
                        "Range: start/limit/delta must be scalar".to_string(),
                    )),
                    other => Err(TurbonnxError::Type(format!(
                        "Range: dtype mismatch, got {:?}",
                        other.dtype()
                    ))),
                }
            };
            let s = scalar(start)?;
            let l = scalar(limit)?;
            let d = match delta {
                Some(t) => scalar(t)?,
                None => $one,
            };
            if d == $zero {
                return Err(TurbonnxError::Model("Range: delta cannot be 0".to_string()));
            }
            let n = count(s as f64, l as f64, d as f64)?;
            let mut data: Vec<$T> = super::try_reserved_vec("Range", n)?;
            let mut cur = s;
            for i in 0..n {
                data.push(cur);
                if i + 1 < n {
                    cur = $step(cur, d);
                }
            }
            Tensor::$Variant(ArrayD::from_shape_vec(IxDyn(&[n]), data).expect("length matches n"))
        }};
    }

    let out = match start {
        Tensor::F32(_) => range_variant!(F32, f32, 0.0, 1.0, |a: f32, b: f32| a + b),
        Tensor::F64(_) => range_variant!(F64, f64, 0.0, 1.0, |a: f64, b: f64| a + b),
        Tensor::I64(_) => range_variant!(I64, i64, 0, 1, i64::wrapping_add),
        Tensor::I32(_) => range_variant!(I32, i32, 0, 1, i32::wrapping_add),
        other => {
            return Err(TurbonnxError::Type(format!(
                "Range does not support {:?}",
                other.dtype()
            )));
        }
    };
    Ok(vec![out])
}

// ---------------------------------------------------------------------------
// ConstantOfShape.

fn fill_value<T: Clone>(a: &ArrayD<T>) -> Result<T> {
    if a.len() != 1 {
        return Err(TurbonnxError::Model(
            "ConstantOfShape: 'value' must have exactly one element".to_string(),
        ));
    }
    Ok(a.iter().next().expect("len == 1").clone())
}

pub(crate) fn constant_of_shape(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let shape_t = Node::input(inputs, 0)?;
    let shape = to_usize_dims(&shape_t.as_i64_vec()?, "ConstantOfShape")?;
    // Default (no `value` attribute): a 0-valued F32 scalar, per spec.
    let value = match node.attr_t("value") {
        Some(t) => t?,
        None => Tensor::F32(ArrayD::from_elem(IxDyn(&[]), 0.0)),
    };
    let out = dispatch!(&value, |a| {
        let v = fill_value(a)?;
        check_out(a, "ConstantOfShape", &shape)?;
        ArrayD::from_elem(IxDyn(&shape), v)
    });
    Ok(vec![out])
}

// ---------------------------------------------------------------------------
// ScatterND (opset 16's `reduction` attribute: none/add/mul/max/min).

/// Combines a value already written to the output with the matching
/// `updates` value for ScatterND's `reduction` attribute. `none` (a plain
/// overwrite) is defined for every M1 dtype; the arithmetic reductions
/// mirror ORT's `Func_*_ND` functors (`scatter_nd.cc`) and are undefined for
/// Bool, matching ORT's own `NOT_IMPLEMENTED` there.
trait ScatterReduce: Clone {
    fn reduce(op: &str, current: Self, update: Self) -> Result<Self>;
}

macro_rules! scatter_reduce_float {
    ($t:ty) => {
        impl ScatterReduce for $t {
            fn reduce(op: &str, current: Self, update: Self) -> Result<Self> {
                Ok(match op {
                    "none" => update,
                    "add" => current + update,
                    "mul" => current * update,
                    "max" => current.max(update),
                    "min" => current.min(update),
                    other => {
                        return Err(TurbonnxError::Model(format!(
                            "ScatterND: unknown reduction '{other}'"
                        )));
                    }
                })
            }
        }
    };
}

macro_rules! scatter_reduce_int {
    ($t:ty) => {
        impl ScatterReduce for $t {
            fn reduce(op: &str, current: Self, update: Self) -> Result<Self> {
                Ok(match op {
                    "none" => update,
                    "add" => current.wrapping_add(update),
                    "mul" => current.wrapping_mul(update),
                    "max" => current.max(update),
                    "min" => current.min(update),
                    other => {
                        return Err(TurbonnxError::Model(format!(
                            "ScatterND: unknown reduction '{other}'"
                        )));
                    }
                })
            }
        }
    };
}

scatter_reduce_float!(f32);
scatter_reduce_float!(f64);
scatter_reduce_int!(i64);
scatter_reduce_int!(i32);
scatter_reduce_int!(i8);
scatter_reduce_int!(u8);

impl ScatterReduce for bool {
    fn reduce(op: &str, current: Self, update: Self) -> Result<Self> {
        match op {
            // ORT's `Func_Add_ND<bool>`/`Func_Mul_ND<bool>` (`scatter_nd.cc`)
            // specialize Add as logical OR and Mul as logical AND. Max/Min
            // stay `ORT_NOT_IMPLEMENTED` there, so they stay `Err` here too.
            "none" => Ok(update),
            "add" => Ok(current || update),
            "mul" => Ok(current && update),
            other => Err(TurbonnxError::Type(format!(
                "ScatterND: reduction '{other}' is not supported for Bool"
            ))),
        }
    }
}

pub(crate) fn scatter_nd(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let data = Node::input(inputs, 0)?;
    let indices_t = Node::input(inputs, 1)?;
    let updates = Node::input(inputs, 2)?;
    if data.dtype() != updates.dtype() {
        return Err(TurbonnxError::Type(format!(
            "ScatterND: data/updates dtype mismatch: {:?} vs {:?}",
            data.dtype(),
            updates.dtype()
        )));
    }

    let data_shape = data.shape().to_vec();
    let rank = data_shape.len();
    let indices_shape = indices_t.shape().to_vec();
    let k = *indices_shape.last().ok_or_else(|| {
        TurbonnxError::Model("ScatterND: 'indices' must have rank >= 1".to_string())
    })?;
    if k == 0 || k > rank {
        return Err(TurbonnxError::Model(format!(
            "ScatterND: indices' last dimension {k} must be in [1, {rank}]"
        )));
    }

    let expected_updates_shape: Vec<usize> = indices_shape[..indices_shape.len() - 1]
        .iter()
        .copied()
        .chain(data_shape[k..].iter().copied())
        .collect();
    if updates.shape() != expected_updates_shape.as_slice() {
        return Err(TurbonnxError::Shape(format!(
            "ScatterND: 'updates' shape {:?} does not match the expected {:?}",
            updates.shape(),
            expected_updates_shape
        )));
    }

    // Standard row-major strides over the *full* data shape: summing
    // `idx[j] * full_strides[j]` for `j` in `0..k` gives the flat element
    // offset of the first element of the `data_shape[k..]`-sized block that
    // index tuple addresses.
    let mut full_strides = vec![1i64; rank];
    for d in (0..rank.saturating_sub(1)).rev() {
        full_strides[d] = full_strides[d + 1] * data_shape[d + 1] as i64;
    }
    let element_to_copy: usize = data_shape[k..].iter().product();
    let indices = indices_t.as_i64_vec()?;
    let num_tuples = indices.len() / k;

    let reduction = node
        .attr_s("reduction")
        .unwrap_or_else(|| "none".to_string());

    let out = dispatch!(data, |a| {
        let upd = as_elem(updates, "ScatterND")?;
        scatter_nd_generic(
            a,
            upd,
            &indices,
            num_tuples,
            k,
            &full_strides,
            &data_shape,
            element_to_copy,
            &reduction,
        )?
    });
    Ok(vec![out])
}

#[allow(clippy::too_many_arguments)]
fn scatter_nd_generic<T: ScatterReduce>(
    data: &ArrayD<T>,
    updates: &ArrayD<T>,
    indices: &[i64],
    num_tuples: usize,
    k: usize,
    full_strides: &[i64],
    data_shape: &[usize],
    element_to_copy: usize,
    reduction: &str,
) -> Result<ArrayD<T>> {
    let mut out: Vec<T> = data.iter().cloned().collect();
    let updates_flat: Vec<T> = updates.iter().cloned().collect();

    for t in 0..num_tuples {
        let mut flat_offset: i64 = 0;
        for j in 0..k {
            let mut idx = indices[t * k + j];
            let dim = data_shape[j] as i64;
            if idx >= 0 {
                if idx >= dim {
                    return Err(TurbonnxError::Model(format!(
                        "ScatterND: index {idx} out of range for dimension {j} (size {dim})"
                    )));
                }
            } else {
                if idx < -dim {
                    return Err(TurbonnxError::Model(format!(
                        "ScatterND: index {idx} out of range for dimension {j} (size {dim})"
                    )));
                }
                idx += dim;
            }
            flat_offset += idx * full_strides[j];
        }
        let out_start = flat_offset as usize;
        let upd_start = t * element_to_copy;
        for e in 0..element_to_copy {
            let current = out[out_start + e].clone();
            let update = updates_flat[upd_start + e].clone();
            out[out_start + e] = T::reduce(reduction, current, update)?;
        }
    }

    ArrayD::from_shape_vec(IxDyn(data_shape), out)
        .map_err(|e| TurbonnxError::Shape(format!("ScatterND: {e}")))
}
