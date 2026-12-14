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

use std::mem::MaybeUninit;

use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{PackedB, QA, best_isa, pack_b, packed_bytes, qgemm};

use super::matmul::matmul_core;
use super::{Node, check_tensor_bytes, checked_product, count_copy, try_filled_vec};
use crate::error::{Result, TurbonnxError};
use crate::tensor::{DType, Tensor};

/// The 8-bit element types ORT's integer kernels register (`uint8_t` and
/// `int8_t`), with the `Tensor` variant each one lives in.
pub(crate) trait QuantElem: Copy + Default + Into<i32> + Send + Sync + 'static {
    const DTYPE: DType;
    /// i8, not u8.
    const SIGNED: bool;
    fn array(t: &Tensor) -> Option<&ArrayD<Self>>;
    fn qa(s: &[Self]) -> QA<'_>;
    /// `t`'s bytes as values of this type to write.
    ///
    /// # Safety
    /// Only initialised values are written through the result.
    unsafe fn uninit_bytes(t: &mut [u8]) -> &mut [MaybeUninit<Self>] {
        // SAFETY: `Self` is u8 or i8 (the two impls below): u8's size and alignment, every bit
        // pattern valid; the caller writes only initialised values.
        unsafe { std::slice::from_raw_parts_mut(t.as_mut_ptr().cast(), t.len()) }
    }
}

impl QuantElem for u8 {
    const DTYPE: DType = DType::U8;
    const SIGNED: bool = false;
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
    const SIGNED: bool = true;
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

/// A `turbonnx_cpu` error as this crate's own: the int8 GEMM fails only on
/// lengths, so it is a shape error.
pub(crate) fn cpu_err(e: impl std::fmt::Display) -> TurbonnxError {
    TurbonnxError::Shape(e.to_string())
}

// ---------------------------------------------------------------------------
// DynamicQuantizeLinear

/// DynamicQuantizeLinear (`dynamicquantizelinear.cc`): `y = saturate(x /
/// scale + zero_point)` with the scale and zero point computed from `x`
/// itself; F32 in, U8 out. The arithmetic is `turbonnx_cpu`'s
/// (`dynamic_quantize_linear`), which `quantize_pack_a` shares.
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
    let copy;
    let x = match xa.as_slice() {
        Some(x) => x,
        None => {
            // A strided view (RF-DETR int8 feeds a channels-last [1, 128, 24, 24]) is copied to
            // row-major by Transpose's tiled copy, then quantised as a contiguous input: the same
            // bits, as the rule reads values in logical order. Walking the view element by
            // element took 2.2 ms for those 74K values.
            count_copy(xa.len());
            copy = super::shape::row_major(xa);
            &copy[..]
        }
    };
    let mut y = try_filled_vec(op, x.len(), 0u8)?;
    let (scale, zero_point) = turbonnx_cpu::dynamic_quantize_linear(x, &mut y).map_err(cpu_err)?;
    Ok(dql_outputs(xa.shape(), y, scale, zero_point))
}

/// DynamicQuantizeLinear's three outputs: `y` (`shape`), scale, zero point.
fn dql_outputs(shape: &[usize], y: Vec<u8>, scale: f32, zero_point: u8) -> Vec<Tensor> {
    vec![
        Tensor::U8(ArrayD::from_shape_vec(IxDyn(shape), y).expect("length matches shape")),
        Tensor::F32(ArrayD::from_elem(IxDyn(&[]), scale)),
        Tensor::U8(ArrayD::from_elem(IxDyn(&[]), zero_point)),
    ]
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
pub(crate) fn matmul_zero_points<T: QuantElem>(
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

/// The per-tensor byte cap on an int8 packing of `rows` rows of `k`
/// values, A's or B's, checked before packing: padding makes it up to 64
/// times its input (`packed_bytes`).
pub(crate) fn check_packing(op: &str, rows: usize, k: usize) -> Result<()> {
    let bytes = packed_bytes(rows, k)
        .ok_or_else(|| TurbonnxError::Shape(format!("{op}: packing {rows} x {k} overflows")))?;
    check_tensor_bytes(op, bytes, 1)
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
        &[k, n] => {
            check_packing("MatMulInteger", n, k).ok()?;
            pack_b(qa, k, n).ok()
        }
        _ => None,
    }
}

/// `out = (a - a_zero) . (b - b_zero)` for `a` row-major `[rows, k]` and
/// `out` `[rows, n]`, with one per-tensor zero point in `a_zeros` or one per
/// row. Per row, each row is its own one-row GEMM: ORT 1.32.0 rejects a
/// per-row `a_zero_point`, so that case only has to be exact.
fn qgemm_rows<A: QuantElem>(
    rows: usize,
    a: &[A],
    a_zeros: &[i32],
    packed: &PackedB,
    b_zeros: &[i32],
    out: &mut [i32],
) -> Result<()> {
    let (k, n) = (packed.k(), packed.n());
    if rows == 0 || k == 0 || n == 0 {
        out.fill(0);
        return Ok(());
    }
    let isa = best_isa();
    if let &[z] = a_zeros {
        check_packing("MatMulInteger", rows, k)?;
        return qgemm(isa, rows, A::qa(a), z, packed, b_zeros, out).map_err(cpu_err);
    }
    let fits = |len: usize, cols: usize| rows.checked_mul(cols) == Some(len);
    if a_zeros.len() != rows || !fits(a.len(), k) || !fits(out.len(), n) {
        return Err(TurbonnxError::Shape(format!(
            "MatMulInteger: {} A zero points for {rows} rows",
            a_zeros.len()
        )));
    }
    check_packing("MatMulInteger", 1, k)?;
    for ((a_row, out_row), &z) in a.chunks_exact(k).zip(out.chunks_exact_mut(n)).zip(a_zeros) {
        qgemm(isa, 1, A::qa(a_row), z, packed, b_zeros, out_row).map_err(cpu_err)?;
    }
    Ok(())
}

/// MatMulInteger against the B the session packed at load (which it may
/// have dropped since): B is 2-D, so every row of A, whatever its batch, is
/// one row of a single GEMM.
fn matmul_integer_packed<A: QuantElem, B: QuantElem>(
    a: &ArrayD<A>,
    packed: &PackedB,
    a_zp: Option<&Tensor>,
    b_zp: Option<&Tensor>,
) -> Result<Vec<Tensor>> {
    let op = "MatMulInteger";
    let (k, n) = (packed.k(), packed.n());
    let (a_zps, _) = matmul_zero_points::<A>("a_zero_point", a_zp, a.shape(), 1)?;
    let (b_zps, _) = matmul_zero_points::<B>("b_zero_point", b_zp, &[k, n], 2)?;
    let Some((&a_k, batch)) = a.shape().split_last() else {
        return Err(TurbonnxError::Shape(format!(
            "{op}: 'A' and 'B' must have rank >= 1"
        )));
    };
    if a_k != k {
        return Err(TurbonnxError::Shape(format!(
            "{op}: inner dimensions do not match ({a_k} vs {k})"
        )));
    }
    let rows = checked_product(op, batch)?;
    let mut out = try_filled_vec(op, checked_product(op, &[rows, n])?, 0i32)?;
    if !a.is_standard_layout() {
        count_copy(a.len());
    }
    let a_std = a.as_standard_layout();
    let a_data = a_std.as_slice().expect("standard layout is contiguous");
    qgemm_rows(rows, a_data, &a_zps, packed, &b_zps, &mut out)?;
    // A 1-D A has no batch: the result is `[n]`, as MatMul drops the prepended 1.
    let mut shape = batch.to_vec();
    shape.push(n);
    Ok(vec![Tensor::I32(
        ArrayD::from_shape_vec(IxDyn(&shape), out).expect("length matches shape"),
    )])
}

fn matmul_integer_typed<A: QuantElem, B: QuantElem>(
    a: &ArrayD<A>,
    b: &ArrayD<B>,
    a_zp: Option<&Tensor>,
    b_zp: Option<&Tensor>,
) -> Result<Vec<Tensor>> {
    let (a_zps, per_row) = matmul_zero_points::<A>("a_zero_point", a_zp, a.shape(), 1)?;
    let (b_zps, per_column) = matmul_zero_points::<B>("b_zero_point", b_zp, b.shape(), 2)?;
    let (out, out_shape) = matmul_core(
        "MatMulInteger",
        a,
        b,
        |_, _, _, _| (false, false),
        |m, n, k, a_mat, b_mat, (a_idx, b_idx), out_mat, _| {
            for v in out_mat.iter_mut() {
                v.write(0);
            }
            // SAFETY: every value was just written; `MaybeUninit<i32>` has `i32`'s layout.
            let out_mat =
                unsafe { &mut *(out_mat as *mut [std::mem::MaybeUninit<i32>] as *mut [i32]) };
            let a_row = zero_point_run("a_zero_point", &a_zps, per_row, a_idx, m)?;
            let b_row = zero_point_run("b_zero_point", &b_zps, per_column, b_idx, n)?;
            if m == 0 || n == 0 || k == 0 {
                // `out_mat` starts zeroed: an empty sum is 0.
                return Ok(());
            }
            check_packing("MatMulInteger", n, k)?;
            let packed = pack_b(B::qa(b_mat), k, n).map_err(cpu_err)?;
            qgemm_rows(m, a_mat, a_row, &packed, b_row, out_mat)
        },
    )?;
    Ok(vec![Tensor::I32(
        ArrayD::from_shape_vec(IxDyn(&out_shape), out).expect("length matches shape"),
    )])
}

/// MatMulInteger (`matmul_integer.cc`): MatMul's shapes and broadcasting
/// over `(A - a_zero_point) . (B - b_zero_point)`, U8/I8 in any pairing,
/// I32 out. `a_zero_point` may be per row and `b_zero_point` per
/// column. A B the session prepacked runs from that packing alone.
pub(crate) fn matmul_integer(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let a_zp = inputs.get(2).copied().flatten();
    let b_zp = inputs.get(3).copied().flatten();
    if let Some(packed) = &node.cache.packed_b {
        return match (a, packed.is_signed()) {
            (Tensor::U8(aa), false) => matmul_integer_packed::<u8, u8>(aa, packed, a_zp, b_zp),
            (Tensor::U8(aa), true) => matmul_integer_packed::<u8, i8>(aa, packed, a_zp, b_zp),
            (Tensor::I8(aa), false) => matmul_integer_packed::<i8, u8>(aa, packed, a_zp, b_zp),
            (Tensor::I8(aa), true) => matmul_integer_packed::<i8, i8>(aa, packed, a_zp, b_zp),
            _ => Err(TurbonnxError::Type(format!(
                "MatMulInteger only supports U8 or I8 inputs, got {:?} for A",
                a.dtype()
            ))),
        };
    }
    let b = Node::input(inputs, 1)?;
    match (a, b) {
        (Tensor::U8(aa), Tensor::U8(bb)) => matmul_integer_typed(aa, bb, a_zp, b_zp),
        (Tensor::U8(aa), Tensor::I8(bb)) => matmul_integer_typed(aa, bb, a_zp, b_zp),
        (Tensor::I8(aa), Tensor::U8(bb)) => matmul_integer_typed(aa, bb, a_zp, b_zp),
        (Tensor::I8(aa), Tensor::I8(bb)) => matmul_integer_typed(aa, bb, a_zp, b_zp),
        _ => Err(TurbonnxError::Type(format!(
            "MatMulInteger only supports U8 or I8 inputs, got {:?} and {:?}",
            a.dtype(),
            b.dtype()
        ))),
    }
}
