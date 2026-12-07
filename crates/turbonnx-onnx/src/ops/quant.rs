// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/quantization/dynamicquantizelinear.cc,
// onnxruntime/core/util/qmath.h, onnxruntime/core/mlas/lib/quantize.cpp,
// onnxruntime/core/mlas/lib/compute.cpp,
// onnxruntime/core/providers/cpu/quantization/matmul_integer.cc,
// onnxruntime/core/providers/cpu/quantization/matmul_integer_base.h,
// onnxruntime/core/providers/cpu/math/matmul_helper.h,
// onnxruntime/core/providers/common.h. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! DynamicQuantizeLinear, MatMulInteger, and the integer GEMM and
//! zero-point helpers MatMulInteger and ConvInteger share.

use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{PackedB, QA, best_isa, pack_b, qgemm};

use super::matmul::matmul_core;
use super::{Node, try_reserved_vec};
use crate::error::{Result, TurbonnxError};
use crate::tensor::{DType, Tensor};

/// The 8-bit element types ORT's integer kernels register (`uint8_t` and
/// `int8_t`), with the `Tensor` variant each one lives in.
pub(crate) trait QuantElem: Copy + Default + Into<i32> {
    const DTYPE: DType;
    fn array(t: &Tensor) -> Option<&ArrayD<Self>>;
    fn qa(s: &[Self]) -> QA<'_>;
}

impl QuantElem for u8 {
    const DTYPE: DType = DType::U8;
    fn array(t: &Tensor) -> Option<&ArrayD<u8>> {
        match t {
            Tensor::U8(a) => Some(a),
            _ => None,
        }
    }
    fn qa(s: &[u8]) -> QA<'_> {
        QA::U8(s)
    }
}

impl QuantElem for i8 {
    const DTYPE: DType = DType::I8;
    fn array(t: &Tensor) -> Option<&ArrayD<i8>> {
        match t {
            Tensor::I8(a) => Some(a),
            _ => None,
        }
    }
    fn qa(s: &[i8]) -> QA<'_> {
        QA::I8(s)
    }
}

/// A zero point as its operand's own element type: ONNX binds an operand
/// and its zero point to one type parameter, so any other dtype is
/// `Err(Type)`.
pub(crate) fn zero_point_array<'a, T: QuantElem>(
    op: &str,
    name: &str,
    zp: &'a Tensor,
) -> Result<&'a ArrayD<T>> {
    T::array(zp).ok_or_else(|| {
        TurbonnxError::Type(format!(
            "{op}: '{name}' must be {:?} like its operand, got {:?}",
            T::DTYPE,
            zp.dtype()
        ))
    })
}

/// `IsScalarOr1ElementVector` (`common.h`).
fn is_scalar_or_1_element_vector(shape: &[usize]) -> bool {
    shape.is_empty() || shape == [1]
}

/// A per-tensor zero point: 0 when absent, else a scalar or a 1-element
/// 1-D tensor (`IsScalarOr1ElementVector`); any other shape is the
/// `ORT_ENFORCE` failure ORT raises for it.
pub(crate) fn scalar_zero_point<T: QuantElem>(
    op: &str,
    name: &str,
    zp: Option<&Tensor>,
) -> Result<T> {
    let Some(zp) = zp else {
        return Ok(T::default());
    };
    let za = zero_point_array::<T>(op, name, zp)?;
    match za.iter().next() {
        Some(&v) if is_scalar_or_1_element_vector(za.shape()) => Ok(v),
        _ => Err(TurbonnxError::Shape(format!(
            "{op}: '{name}' must be a scalar or a 1-D tensor of size 1, got shape {:?}",
            za.shape()
        ))),
    }
}

/// `acc + (a - a_zp) * (b - b_zp)`, every step wrapping in `i32` like
/// MLAS's own i32 accumulator, so a sum past `i32` comes out exactly as
/// ORT's does.
fn mac(acc: i32, a: i32, b: i32, b_zp: i32) -> i32 {
    acc.wrapping_add(a.wrapping_mul(b.wrapping_sub(b_zp)))
}

/// `c = (a - a_zp) . (b - b_zp)` for row-major `a` `[m, k]`, `b` `[k, n]`
/// and `c` `[m, n]`. `a_zp` is one per-tensor zero point or `m` of them,
/// one per row of `a`; `b_zp` is one per-tensor zero point or `n` of them,
/// one per column of `b`.
///
/// ponytail: naive O(mnk) loop, kept only for a per-row `a_zero_point`
/// (which ORT 1.32.0 rejects); every other case runs `turbonnx_cpu::qgemm`.
#[allow(clippy::too_many_arguments)]
fn naive_qgemm<A: QuantElem, B: QuantElem>(
    m: usize,
    n: usize,
    k: usize,
    a: &[A],
    a_zp: &[i32],
    b: &[B],
    b_zp: &[i32],
    c: &mut [i32],
) -> Result<()> {
    let holds = |len: usize, rows: usize, cols: usize| {
        rows.checked_mul(cols).is_some_and(|need| len >= need)
    };
    if !(holds(a.len(), m, k)
        && holds(b.len(), k, n)
        && holds(c.len(), m, n)
        && (a_zp.len() == 1 || a_zp.len() == m)
        && (b_zp.len() == 1 || b_zp.len() == n))
    {
        return Err(TurbonnxError::Shape(format!(
            "qgemm: operands too small for m={m}, n={n}, k={k}, or {} A and {} B zero points",
            a_zp.len(),
            b_zp.len()
        )));
    }
    // Bounded: the check above puts every index below inside its slice.
    for row in 0..m {
        let az = if a_zp.len() == 1 { a_zp[0] } else { a_zp[row] };
        let c_row = &mut c[row * n..(row + 1) * n];
        c_row.fill(0);
        for d in 0..k {
            let av = a[row * k + d].into().wrapping_sub(az);
            let b_row = &b[d * n..(d + 1) * n];
            match b_zp {
                &[bz] => {
                    for (cv, &bv) in c_row.iter_mut().zip(b_row) {
                        *cv = mac(*cv, av, bv.into(), bz);
                    }
                }
                _ => {
                    for ((cv, &bv), &bz) in c_row.iter_mut().zip(b_row).zip(b_zp) {
                        *cv = mac(*cv, av, bv.into(), bz);
                    }
                }
            }
        }
    }
    Ok(())
}

/// A `turbonnx_cpu` error as this crate's own: the int8 GEMM fails only on
/// lengths, so it is a shape error.
pub(crate) fn cpu_err(e: impl std::fmt::Display) -> TurbonnxError {
    TurbonnxError::Shape(e.to_string())
}

// ---------------------------------------------------------------------------
// DynamicQuantizeLinear

/// C++ `std::min(a, b)`: `b < a ? b : a`, so a NaN `b` is skipped and a
/// NaN `a` sticks.
fn cpp_min(a: f32, b: f32) -> f32 {
    if b < a { b } else { a }
}

/// C++ `std::max(a, b)`: `a < b ? b : a`.
fn cpp_max(a: f32, b: f32) -> f32 {
    if a < b { b } else { a }
}

/// `GetQuantizationParameter<uint8_t>` (`qmath.h`): the input's range,
/// widened to include 0, mapped onto `[0, 255]`.
///
/// The min/max pass is MLAS's `MlasReduceMinimumMaximumF32Kernel`
/// (`compute.cpp`) as built for arm64: NEON lanes over the first
/// `len - len % 4` elements, where FMIN/FMAX make a NaN stick, then a
/// scalar `std::min`/`std::max` tail that skips a NaN.
///
/// ponytail: one min/max pass over the whole input, which is ORT's
/// result with one intra-op thread; ORT's thread pool splits inputs above
/// roughly 10^5 elements (with default intra-op threads) into blocks and
/// drops a block holding a NaN, so its result there differs only when
/// such an input holds a NaN.
/// Port the block split if a real model ever feeds DynamicQuantizeLinear
/// a NaN.
fn quantization_parameter(x: &ArrayD<f32>) -> (f32, u8) {
    let lanes_end = x.len() - x.len() % 4;
    let (mut min, mut max) = (f32::MAX, f32::MIN);
    for (i, &v) in x.iter().enumerate() {
        if i < lanes_end {
            if min.is_nan() || v.is_nan() {
                (min, max) = (f32::NAN, f32::NAN);
            } else {
                (min, max) = (min.min(v), max.max(v));
            }
        } else {
            (min, max) = (cpp_min(min, v), cpp_max(max, v));
        }
    }
    let min = cpp_min(min, 0.0);
    let max = cpp_max(max, 0.0);

    let scale = if max == min { 1.0 } else { (max - min) / 255.0 };
    let initial_zero_point = 0.0 - min / scale;
    // The clamp comes before the rounding, in `std::max(qmin,
    // std::min(qmax, zp))` order: a NaN `initial_zero_point` becomes 255.
    // Bounded: the clamped value is a finite number in [0, 255].
    let zero_point = cpp_max(0.0, cpp_min(255.0, initial_zero_point)).round_ties_even() as u8;
    (scale, zero_point)
}

/// `MlasQuantizeLinearVector` (`quantize.cpp`) for one value: divide,
/// clamp to the zero-point-shifted `[0, 255]` with FMAXNM/FMINNM (which
/// pick the number over a NaN, as `f32::max`/`f32::min` do), round half to
/// even, then add the zero point back.
fn quantize(v: f32, scale: f32, zero_point: u8) -> u8 {
    let zp = f32::from(zero_point);
    let q = (v / scale).max(-zp).min(255.0 - zp);
    // Bounded: `q` is a finite whole number in [-zp, 255 - zp].
    (q.round_ties_even() + zp) as u8
}

/// DynamicQuantizeLinear (`dynamicquantizelinear.cc`): `y = saturate(x /
/// scale + zero_point)` with the scale and zero point computed from `x`
/// itself; F32 in, U8 out.
pub(crate) fn dynamic_quantize_linear(
    _node: &Node,
    inputs: &[Option<&Tensor>],
) -> Result<Vec<Tensor>> {
    let op = "DynamicQuantizeLinear";
    let x = Node::input(inputs, 0)?;
    let Tensor::F32(xa) = x else {
        return Err(TurbonnxError::Type(format!(
            "{op} only supports F32 input, got {:?}",
            x.dtype()
        )));
    };
    let (scale, zero_point) = quantization_parameter(xa);
    let mut y = try_reserved_vec(op, xa.len())?;
    y.extend(xa.iter().map(|&v| quantize(v, scale, zero_point)));
    Ok(vec![
        Tensor::U8(ArrayD::from_shape_vec(IxDyn(xa.shape()), y).expect("length matches shape")),
        Tensor::F32(ArrayD::from_elem(IxDyn(&[]), scale)),
        Tensor::U8(ArrayD::from_elem(IxDyn(&[]), zero_point)),
    ])
}

// ---------------------------------------------------------------------------
// MatMulInteger

/// Whether a MatMulInteger zero point's shape is supported for an operand
/// of shape `operand`, whose reduced `K` axis sits `k_from_end` axes from
/// the end (1 for A, 2 for B): per-tensor (a scalar or a 1-element 1-D
/// tensor), a 1-D vector over the other matrix axis of a 2-D operand
/// (`[M]` for A, `[N]` for B), or the operand's own shape with the `K`
/// axis set to 1. For B this is `MatMulIntegerBase::IsBQuantParamSupported`.
///
/// For A it is the ONNX spec's per-row rule (`[M]` for a 2-D A,
/// `[D1, D2, M, 1]` for an N-D one). ORT 1.32.0's CPU kernel rejects any
/// per-row `a_zero_point` ("input1 zero point must be a scalar or 1D
/// tensor of size 1"); this follows the spec instead.
fn is_zero_point_supported(zp: &[usize], operand: &[usize], k_from_end: usize) -> bool {
    if is_scalar_or_1_element_vector(zp) {
        return true;
    }
    let rank = zp.len();
    if rank == 1 {
        // Bounded: `k_from_end` is 1 or 2, so the index is 0 or 1.
        return operand.len() == 2 && zp[0] == operand[k_from_end - 1];
    }
    // Bounded: the `is_scalar_or_1_element_vector` check and the `rank == 1`
    // branch above both return early, so by here `rank >= 2`; `k_from_end`
    // is 1 or 2 (1 for A, 2 for B), so `rank - k_from_end` falls in
    // `0..rank` -- a valid index into `zp`, whose length is `rank`.
    rank == operand.len()
        && zp[rank - k_from_end] == 1
        && (0..rank).all(|d| d == rank - k_from_end || zp[d] == operand[d])
}

/// One MatMulInteger operand's zero point as `i32` values, and whether it
/// is per row/column: then it holds one run of zero points per operand
/// matrix, in the operand's own batch order. Absent is a per-tensor 0.
fn matmul_zero_points<T: QuantElem>(
    name: &str,
    zp: Option<&Tensor>,
    operand: &[usize],
    k_from_end: usize,
) -> Result<(Vec<i32>, bool)> {
    let op = "MatMulInteger";
    let Some(zp) = zp else {
        return Ok((vec![0], false));
    };
    let za = zero_point_array::<T>(op, name, zp)?;
    if !is_zero_point_supported(za.shape(), operand, k_from_end) {
        return Err(TurbonnxError::Shape(format!(
            "{op}: {name} shape {:?} is not valid for an operand of shape {operand:?}",
            za.shape()
        )));
    }
    let values = za.iter().map(|&v| v.into()).collect();
    Ok((values, !is_scalar_or_1_element_vector(za.shape())))
}

/// The zero points matrix `idx` reads: run `idx` of `len` values when
/// `per_matrix`, else the one shared per-tensor value.
fn zero_point_run<'a>(
    name: &str,
    zps: &'a [i32],
    per_matrix: bool,
    idx: usize,
    len: usize,
) -> Result<&'a [i32]> {
    if !per_matrix {
        return Ok(zps);
    }
    idx.checked_mul(len)
        .and_then(|start| zps.get(start..start.checked_add(len)?))
        .ok_or_else(|| {
            TurbonnxError::Shape(format!("MatMulInteger: {name} has no run for matrix {idx}"))
        })
}

/// B packed once at load: a 2-D U8/I8 tensor in standard layout, else
/// `None` (B is then packed on every call).
pub(crate) fn pack_matmul_b(b: &Tensor) -> Option<PackedB> {
    let (qa, shape) = match b {
        Tensor::U8(a) => (QA::U8(a.as_slice()?), a.shape()),
        Tensor::I8(a) => (QA::I8(a.as_slice()?), a.shape()),
        _ => return None,
    };
    match shape {
        &[k, n] => pack_b(qa, k, n).ok(),
        _ => None,
    }
}

fn matmul_integer_typed<A: QuantElem, B: QuantElem>(
    node: &Node,
    a: &ArrayD<A>,
    b: &ArrayD<B>,
    a_zp: Option<&Tensor>,
    b_zp: Option<&Tensor>,
) -> Result<Vec<Tensor>> {
    let (a_zps, per_row) = matmul_zero_points::<A>("a_zero_point", a_zp, a.shape(), 1)?;
    let (b_zps, per_column) = matmul_zero_points::<B>("b_zero_point", b_zp, b.shape(), 2)?;
    let isa = best_isa();
    let (out, out_shape) = matmul_core(
        "MatMulInteger",
        a,
        b,
        |m, n, k, a_mat, b_mat, (a_idx, b_idx), out_mat| {
            let a_row = zero_point_run("a_zero_point", &a_zps, per_row, a_idx, m)?;
            let b_row = zero_point_run("b_zero_point", &b_zps, per_column, b_idx, n)?;
            let &[a_zero] = a_row else {
                return naive_qgemm(m, n, k, a_mat, a_row, b_mat, b_row, out_mat);
            };
            // The cache holds the session's own 2-D B, so it fits whenever k and n do.
            let packed;
            let b_packed = match &node.cache.packed_b {
                Some(p) if p.k() == k && p.n() == n => p,
                _ => {
                    packed = pack_b(B::qa(b_mat), k, n).map_err(cpu_err)?;
                    &packed
                }
            };
            qgemm(isa, m, A::qa(a_mat), a_zero, b_packed, b_row, out_mat).map_err(cpu_err)
        },
    )?;
    Ok(vec![Tensor::I32(
        ArrayD::from_shape_vec(IxDyn(&out_shape), out).expect("length matches shape"),
    )])
}

/// MatMulInteger (`matmul_integer.cc`): MatMul's shapes and broadcasting
/// over `(A - a_zero_point) . (B - b_zero_point)`, U8/I8 in any pairing,
/// I32 out. `a_zero_point` may be per row and `b_zero_point` per
/// column.
pub(crate) fn matmul_integer(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let b = Node::input(inputs, 1)?;
    let a_zp = inputs.get(2).copied().flatten();
    let b_zp = inputs.get(3).copied().flatten();
    match (a, b) {
        (Tensor::U8(aa), Tensor::U8(bb)) => matmul_integer_typed(node, aa, bb, a_zp, b_zp),
        (Tensor::U8(aa), Tensor::I8(bb)) => matmul_integer_typed(node, aa, bb, a_zp, b_zp),
        (Tensor::I8(aa), Tensor::U8(bb)) => matmul_integer_typed(node, aa, bb, a_zp, b_zp),
        (Tensor::I8(aa), Tensor::I8(bb)) => matmul_integer_typed(node, aa, bb, a_zp, b_zp),
        _ => Err(TurbonnxError::Type(format!(
            "MatMulInteger only supports U8 or I8 inputs, got {:?} and {:?}",
            a.dtype(),
            b.dtype()
        ))),
    }
}
