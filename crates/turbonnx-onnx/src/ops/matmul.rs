// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/math/matmul_helper.h,
// onnxruntime/core/providers/cpu/math/gemm.cc. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! MatMul (numpy-style batched matrix multiply, `matmul_helper.h`; F32 and
//! F64) and Gemm (`gemm.cc`; F32 only), both via `sgemm` on the F32 path: a
//! safe wrapper around the `gemm` crate's single `unsafe` call (Task 8's
//! Conv im2col reuses it).

use ndarray::{ArrayD, Axis, IxDyn};

use super::Node;
use super::elementwise::broadcast_shape;
use crate::error::{Result, TurbonnxError};
use crate::tensor::Tensor;

/// `m x k` times `k x n` into `m x n`, in the ONNX convention: `alpha` scales
/// `A . B`, `beta` scales (pre-existing) `C`. `trans_a`/`trans_b` select
/// whether `a`/`b` are stored as `[m,k]`/`[k,n]` (row-major) or transposed
/// (`[k,m]`/`[n,k]`) -- expressed as strides into the data as given, never a
/// copy. `c` is read (as the prior `C`) only when `beta != 0.0`, and always
/// holds the result on return.
///
/// Every caller validates `a`/`b`/`c` lengths against `m`/`n`/`k` itself and
/// returns `Err(Shape)` before reaching here, so the `assert!` below guards
/// an internal invariant that a malformed model can never trigger -- it is
/// the one panic this function is allowed, per the no-panics rule.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sgemm(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    trans_a: bool,
    b: &[f32],
    trans_b: bool,
    c: &mut [f32],
    alpha: f32,
    beta: f32,
) {
    assert!(
        m.checked_mul(k).is_some_and(|mk| a.len() >= mk)
            && k.checked_mul(n).is_some_and(|kn| b.len() >= kn)
            && m.checked_mul(n).is_some_and(|mn| c.len() >= mn),
        "sgemm: buffer too small for m={m}, n={n}, k={k}"
    );

    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        // A . B is the empty sum (all zeros), so Y is just beta * C -- and
        // the gemm crate's own gemm() call isn't needed at all.
        for v in c[..m * n].iter_mut() {
            *v = if beta == 0.0 { 0.0 } else { beta * *v };
        }
        return;
    }

    // Row/column strides (in elements) of the logical [rows, cols] matrix
    // each buffer represents, varying by whether it's stored transposed.
    let (lhs_rs, lhs_cs): (isize, isize) = if trans_a {
        (1, m as isize)
    } else {
        (k as isize, 1)
    };
    let (rhs_rs, rhs_cs): (isize, isize) = if trans_b {
        (1, k as isize)
    } else {
        (n as isize, 1)
    };
    // `c` is always the plain row-major [m, n] output buffer (never transposed).
    let (dst_rs, dst_cs): (isize, isize) = (n as isize, 1);

    // Trap: the gemm crate's own convention is
    // `dst := alpha_gemm * dst + beta_gemm * (lhs . rhs)` -- its alpha/beta
    // are swapped relative to ONNX Gemm (and BLAS), so our `beta` (which
    // scales C) maps to its alpha, and our `alpha` (which scales A . B) maps
    // to its beta.
    let read_dst = beta != 0.0;
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            c.as_mut_ptr(),
            dst_cs,
            dst_rs,
            read_dst,
            a.as_ptr(),
            lhs_cs,
            lhs_rs,
            b.as_ptr(),
            rhs_cs,
            rhs_rs,
            beta,
            alpha,
            false,
            false,
            false,
            gemm::Parallelism::Rayon(0),
        );
    }
}

/// The shape bookkeeping `matmul_helper.h` does once, shared by the F32
/// (`sgemm`) and F64 (plain triple loop) element paths below: `m`/`k`/`n`
/// and the batch shape, plus the flattened `a_full_shape`/`b_full_shape`
/// each operand broadcasts to and the final (1-D-collapsed) `out_shape`.
struct MatmulPlan {
    batch: usize,
    m: usize,
    k: usize,
    n: usize,
    a_full_shape: Vec<usize>,
    b_full_shape: Vec<usize>,
    out_shape: Vec<usize>,
}

/// A 1-D operand gets a 1 prepended (`append = false`, for `A`) or appended
/// (`append = true`, for `B`) before broadcasting. `ndarray`'s own
/// `broadcast` only pads missing dims on the left (like numpy), so `B`'s
/// trailing 1 must be materialized explicitly -- `A`'s leading 1 would
/// already be implied by right-aligned broadcasting, but this keeps both
/// paths symmetric and obviously correct.
fn promote_1d<T: Clone>(arr: &ArrayD<T>, append: bool) -> ArrayD<T> {
    if arr.ndim() != 1 {
        return arr.clone();
    }
    if append {
        let rank = arr.ndim();
        arr.clone().insert_axis(Axis(rank))
    } else {
        arr.clone().insert_axis(Axis(0))
    }
}

fn matmul_plan(a_shape: &[usize], b_shape: &[usize]) -> Result<MatmulPlan> {
    if a_shape.is_empty() || b_shape.is_empty() {
        return Err(TurbonnxError::Shape(
            "MatMul: 'A' and 'B' must have rank >= 1".to_string(),
        ));
    }
    let a_was_1d = a_shape.len() == 1;
    let b_was_1d = b_shape.len() == 1;
    // A 1-D operand gets a 1 prepended (A) or appended (B) before the
    // batched machinery runs; `eff` always has rank >= 2.
    let a_eff: Vec<usize> = if a_was_1d {
        std::iter::once(1).chain(a_shape.iter().copied()).collect()
    } else {
        a_shape.to_vec()
    };
    let b_eff: Vec<usize> = if b_was_1d {
        b_shape.iter().copied().chain(std::iter::once(1)).collect()
    } else {
        b_shape.to_vec()
    };

    let a_rank = a_eff.len();
    let b_rank = b_eff.len();
    let (m, k) = (a_eff[a_rank - 2], a_eff[a_rank - 1]);
    let (k2, n) = (b_eff[b_rank - 2], b_eff[b_rank - 1]);
    if k != k2 {
        return Err(TurbonnxError::Shape(format!(
            "MatMul: inner dimensions do not match ({k} vs {k2})"
        )));
    }

    let batch_shape = broadcast_shape(&a_eff[..a_rank - 2], &b_eff[..b_rank - 2])?;
    let mut a_full_shape = batch_shape.clone();
    a_full_shape.push(m);
    a_full_shape.push(k);
    let mut b_full_shape = batch_shape.clone();
    b_full_shape.push(k);
    b_full_shape.push(n);

    let mut out_shape = batch_shape.clone();
    if !a_was_1d {
        out_shape.push(m);
    }
    if !b_was_1d {
        out_shape.push(n);
    }

    Ok(MatmulPlan {
        batch: batch_shape.iter().product(),
        m,
        k,
        n,
        a_full_shape,
        b_full_shape,
        out_shape,
    })
}

/// MatMul (`matmul_helper.h`): a 1-D `A` gets a 1 prepended (removed from the
/// result afterwards), a 1-D `B` gets a 1 appended (likewise removed); the
/// remaining leading dims are batch dims that broadcast numpy-style; the
/// last two dims of each operand are the `[m,k]`/`[k,n]` matrices multiplied
/// per batch entry.
///
/// F32 uses `sgemm` (the fast path Task 8's Conv also reuses); F64 is a
/// plain per-batch triple loop -- correctness, not a performance path (no
/// real model or benchmark in this plan uses F64 MatMul), needed only
/// because the vendored node-test suite has one F64 MatMul fixture
/// (`test_flexattention_double_expanded_ver26`).
pub(crate) fn matmul(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let b = Node::input(inputs, 1)?;

    match (a, b) {
        (Tensor::F32(aa), Tensor::F32(bb)) => {
            let plan = matmul_plan(aa.shape(), bb.shape())?;
            let a_eff = promote_1d(aa, false);
            let b_eff = promote_1d(bb, true);
            let a_view = a_eff.broadcast(IxDyn(&plan.a_full_shape)).ok_or_else(|| {
                TurbonnxError::Shape(format!(
                    "MatMul: cannot broadcast 'A' {:?} to {:?}",
                    aa.shape(),
                    plan.a_full_shape
                ))
            })?;
            let b_view = b_eff.broadcast(IxDyn(&plan.b_full_shape)).ok_or_else(|| {
                TurbonnxError::Shape(format!(
                    "MatMul: cannot broadcast 'B' {:?} to {:?}",
                    bb.shape(),
                    plan.b_full_shape
                ))
            })?;
            let a_flat: Vec<f32> = a_view.iter().cloned().collect();
            let b_flat: Vec<f32> = b_view.iter().cloned().collect();

            let (m, k, n) = (plan.m, plan.k, plan.n);
            let mut out_flat = vec![0.0f32; plan.batch * m * n];
            for i in 0..plan.batch {
                let a_slice = &a_flat[i * m * k..(i + 1) * m * k];
                let b_slice = &b_flat[i * k * n..(i + 1) * k * n];
                let out_slice = &mut out_flat[i * m * n..(i + 1) * m * n];
                sgemm(m, n, k, a_slice, false, b_slice, false, out_slice, 1.0, 0.0);
            }
            Ok(vec![Tensor::F32(
                ArrayD::from_shape_vec(IxDyn(&plan.out_shape), out_flat)
                    .expect("length matches shape"),
            )])
        }
        (Tensor::F64(aa), Tensor::F64(bb)) => {
            let plan = matmul_plan(aa.shape(), bb.shape())?;
            let a_eff = promote_1d(aa, false);
            let b_eff = promote_1d(bb, true);
            let a_view = a_eff.broadcast(IxDyn(&plan.a_full_shape)).ok_or_else(|| {
                TurbonnxError::Shape(format!(
                    "MatMul: cannot broadcast 'A' {:?} to {:?}",
                    aa.shape(),
                    plan.a_full_shape
                ))
            })?;
            let b_view = b_eff.broadcast(IxDyn(&plan.b_full_shape)).ok_or_else(|| {
                TurbonnxError::Shape(format!(
                    "MatMul: cannot broadcast 'B' {:?} to {:?}",
                    bb.shape(),
                    plan.b_full_shape
                ))
            })?;
            let a_flat: Vec<f64> = a_view.iter().cloned().collect();
            let b_flat: Vec<f64> = b_view.iter().cloned().collect();

            let (m, k, n) = (plan.m, plan.k, plan.n);
            let mut out_flat = vec![0.0f64; plan.batch * m * n];
            for i in 0..plan.batch {
                let a_mat = &a_flat[i * m * k..(i + 1) * m * k];
                let b_mat = &b_flat[i * k * n..(i + 1) * k * n];
                let out_mat = &mut out_flat[i * m * n..(i + 1) * m * n];
                for row in 0..m {
                    for col in 0..n {
                        let mut acc = 0.0f64;
                        for d in 0..k {
                            acc += a_mat[row * k + d] * b_mat[d * n + col];
                        }
                        out_mat[row * n + col] = acc;
                    }
                }
            }
            Ok(vec![Tensor::F64(
                ArrayD::from_shape_vec(IxDyn(&plan.out_shape), out_flat)
                    .expect("length matches shape"),
            )])
        }
        _ => Err(TurbonnxError::Type(format!(
            "MatMul only supports F32 or F64, got {:?} and {:?}",
            a.dtype(),
            b.dtype()
        ))),
    }
}

/// Gemm (`gemm.cc`): `Y = alpha * A' * B' + beta * C`, where `A'`/`B'` are
/// `A`/`B` or their transpose per `transA`/`transB`, and `C` (optional from
/// opset 11) broadcasts unidirectionally to `[m, n]`.
pub(crate) fn gemm(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let b = Node::input(inputs, 1)?;
    let c = if node.opset >= 11 {
        inputs.get(2).copied().flatten()
    } else {
        Some(Node::input(inputs, 2)?)
    };

    let (Tensor::F32(aa), Tensor::F32(bb)) = (a, b) else {
        return Err(TurbonnxError::Type(format!(
            "Gemm only supports F32, got {:?} and {:?}",
            a.dtype(),
            b.dtype()
        )));
    };
    if aa.ndim() != 2 || bb.ndim() != 2 {
        return Err(TurbonnxError::Shape(format!(
            "Gemm: 'A' and 'B' must be 2-D, got {:?} and {:?}",
            aa.shape(),
            bb.shape()
        )));
    }

    let trans_a = node.attr_i("transA").unwrap_or(0) != 0;
    let trans_b = node.attr_i("transB").unwrap_or(0) != 0;
    let alpha = node.attr_f("alpha").unwrap_or(1.0);
    let beta = node.attr_f("beta").unwrap_or(1.0);

    let (m, k) = if trans_a {
        (aa.shape()[1], aa.shape()[0])
    } else {
        (aa.shape()[0], aa.shape()[1])
    };
    let (k2, n) = if trans_b {
        (bb.shape()[1], bb.shape()[0])
    } else {
        (bb.shape()[0], bb.shape()[1])
    };
    if k != k2 {
        return Err(TurbonnxError::Shape(format!(
            "Gemm: inner dimensions do not match ({k} vs {k2})"
        )));
    }

    // `effective_beta` forces beta's contribution to zero -- and so `C`
    // unread inside `sgemm` -- whenever `C` is absent, regardless of the
    // `beta` attribute's own value: there is no C term to scale.
    let mut c_buf = vec![0.0f32; m * n];
    let effective_beta = match c {
        None => 0.0,
        Some(c) => {
            let Tensor::F32(ca) = c else {
                return Err(TurbonnxError::Type(format!(
                    "Gemm: 'C' must be F32, got {:?}",
                    c.dtype()
                )));
            };
            broadcast_shape(ca.shape(), &[m, n]).map_err(|_| {
                TurbonnxError::Shape(format!(
                    "Gemm: 'C' shape {:?} does not broadcast to [{m}, {n}]",
                    ca.shape()
                ))
            })?;
            let view = ca
                .broadcast(IxDyn(&[m, n]))
                .expect("broadcastability already validated above");
            c_buf = view.iter().cloned().collect();
            beta
        }
    };

    let a_flat: Vec<f32> = aa.iter().cloned().collect();
    let b_flat: Vec<f32> = bb.iter().cloned().collect();
    sgemm(
        m,
        n,
        k,
        &a_flat,
        trans_a,
        &b_flat,
        trans_b,
        &mut c_buf,
        alpha,
        effective_beta,
    );

    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&[m, n]), c_buf).expect("length matches shape"),
    )])
}
