// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/math/matmul_helper.h,
// onnxruntime/core/providers/cpu/math/gemm.cc. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! MatMul (numpy-style batched matrix multiply, `matmul_helper.h`; F32 and
//! F64) and Gemm (`gemm.cc`; F32 only), both via `sgemm` on the F32 path: a
//! safe wrapper around the `gemm` crate's single `unsafe` call (Conv's
//! im2col path reuses it).

use ndarray::{ArrayD, ArrayViewD, Axis, CowArray, IxDyn};
use rayon::prelude::*;
use turbonnx_cpu::gemv_f32;

use super::elementwise::broadcast_shape;
use super::quant::cpu_err;
use super::{Node, checked_product, count_copy, try_filled_vec};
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
    sgemm_with(
        m,
        n,
        k,
        a,
        trans_a,
        b,
        trans_b,
        c,
        alpha,
        beta,
        gemm::Parallelism::Rayon(0),
    );
}

/// `sgemm` with the gemm crate's own threading chosen by the caller: `None`
/// inside a task that is already one of several on rayon threads. gemm
/// splits only the output's rows and columns across threads, never one
/// output's sum, so the choice never changes a value.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sgemm_with(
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
    parallelism: gemm::Parallelism,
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
            parallelism,
        );
    }
}

/// `C = A . B` for an `A [m, k]` with row stride `lda`, a `B [k, n]` with row
/// stride `ldb` and a `C [m, n]` with row stride `ldc`, overwriting `C`: `sgemm_with`
/// (`alpha` 1, `beta` 0, no transposes) on a block of columns of a wider `B`
/// and `C`, Conv's column tiles. With the gemm crate a block of more than 64
/// columns gets the bits the whole product gives those columns: its depth
/// blocking depends on `k` alone above 64 rows or columns, and each output's
/// sum over one depth block is one FMA chain.
///
/// # Safety
///
/// `c` must be valid for writes at `i * ldc + j` for every `i < m`, `j < n`,
/// and no other thread may read or write those elements during the call.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_cols(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    parallelism: gemm::Parallelism,
) {
    if m == 0 || n == 0 {
        return;
    }
    assert!(
        lda >= k
            && ldb >= n
            && ldc >= n
            && (m - 1)
                .checked_mul(lda)
                .and_then(|x| x.checked_add(k))
                .is_some_and(|mk| a.len() >= mk)
            && (k == 0
                || (k - 1)
                    .checked_mul(ldb)
                    .and_then(|x| x.checked_add(n))
                    .is_some_and(|kn| b.len() >= kn)),
        "sgemm_cols: buffer too small for m={m}, n={n}, k={k}"
    );
    if k == 0 {
        for i in 0..m {
            // SAFETY: row `i`, columns `0..n`, per the caller's contract.
            unsafe { std::slice::from_raw_parts_mut(c.add(i * ldc), n) }.fill(0.0);
        }
        return;
    }
    // SAFETY: `a` and `b` hold every element read (asserted above), `c` per
    // the caller's contract. gemm's alpha/beta are swapped against ONNX's
    // (see `sgemm_with`): it scales `C` by 0 without reading it and `A . B`
    // by 1.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            c,
            1,
            ldc as isize,
            false,
            a.as_ptr(),
            1,
            lda as isize,
            b.as_ptr(),
            1,
            ldb as isize,
            0.0,
            1.0,
            false,
            false,
            false,
            parallelism,
        );
    }
}

/// A 1-D operand gets a 1 prepended (`append = false`, for `A`) or appended
/// (`append = true`, for `B`) before broadcasting. `ndarray`'s own
/// `broadcast` only pads missing dims on the left (like numpy), so `B`'s
/// trailing 1 must be added explicitly -- `A`'s leading 1 would already be
/// implied by right-aligned broadcasting, but this keeps both paths
/// symmetric and obviously correct. A view: nothing is copied.
fn promote_1d<T>(arr: &ArrayD<T>, append: bool) -> ArrayViewD<'_, T> {
    let view = arr.view();
    match (arr.ndim(), append) {
        (1, true) => view.insert_axis(Axis(1)),
        (1, false) => view.insert_axis(Axis(0)),
        _ => view,
    }
}

/// `v` itself when it is already standard layout (the usual case: every
/// op's output and every initializer is), else a counted standard-layout
/// copy -- so an operand is never copied just to read it.
fn standard<T: Clone>(v: ArrayViewD<'_, T>) -> CowArray<'_, T, IxDyn> {
    if v.is_standard_layout() {
        CowArray::from(v)
    } else {
        count_copy(v.len());
        CowArray::from(v.as_standard_layout().into_owned())
    }
}

/// Row-major strides for `shape`, in units of whatever the caller treats as
/// one element -- here, whole `[m,k]`/`[k,n]` matrices, never raw floats.
fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Decomposes a flat row-major index into per-axis coordinates for `shape`.
fn unravel(mut idx: usize, shape: &[usize]) -> Vec<usize> {
    let mut coords = vec![0usize; shape.len()];
    for i in (0..shape.len()).rev() {
        let dim = shape[i].max(1);
        coords[i] = idx % dim;
        idx /= dim;
    }
    coords
}

/// The per-axis stride (in matrix-count units) that maps an output batch
/// coordinate back to one of an operand's own matrices, given the
/// operand's own (unbroadcast) batch dims `own_batch` -- right-aligned
/// against `batch_rank`, per numpy broadcasting. A batch dim of size 1 (or
/// a leading dim `own_batch` doesn't reach at all) gets stride 0: every
/// output coordinate along that axis maps back to matrix index 0, i.e. the
/// operand's one matrix is reused for the whole axis, broadcast without
/// ever being copied. A real dim keeps its normal row-major stride.
fn broadcast_batch_strides(own_batch: &[usize], batch_rank: usize) -> Vec<usize> {
    let own_strides = row_major_strides(own_batch);
    let offset = batch_rank - own_batch.len();
    let mut strides = vec![0usize; batch_rank];
    for (i, &dim) in own_batch.iter().enumerate() {
        if dim != 1 {
            strides[offset + i] = own_strides[i];
        }
    }
    strides
}

/// The shared `matmul_helper.h` machinery: 1-D promotion/removal, numpy
/// batch broadcasting, and per-batch-entry dispatch to `kernel` -- without
/// ever materializing a broadcast operand. Each operand is made
/// standard-layout and contiguous exactly once, at its own (unbroadcast)
/// size; for every output batch entry, `broadcast_batch_strides` maps the
/// batch coordinate straight to that operand's one real backing matrix
/// (reused, never copied, along any axis where it's size 1), and a plain
/// slice of that matrix goes straight to `kernel`. Memory and copying are
/// O(each operand's own size), never O(batch size).
///
/// `kernel(m, n, k, a, b, (a_idx, b_idx), out)` also gets the index of
/// each operand's matrix within that operand's own (unbroadcast) batch,
/// for per-matrix parameters (MatMulInteger's per-row and per-column zero
/// points).
///
/// `batch_tasks(batch, m, n, k)` says whether the batch entries run as
/// rayon tasks; `kernel` then gets `true` as its last argument and should
/// not thread itself. Each entry is an independent output either way.
pub(crate) fn matmul_core<TA, TB, TO>(
    op: &str,
    aa: &ArrayD<TA>,
    bb: &ArrayD<TB>,
    batch_tasks: impl Fn(usize, usize, usize, usize) -> bool,
    kernel: impl Fn(usize, usize, usize, &[TA], &[TB], (usize, usize), &mut [TO], bool) -> Result<()>
    + Sync,
) -> Result<(Vec<TO>, Vec<usize>)>
where
    TA: Copy + Sync,
    TB: Copy + Sync,
    TO: Clone + Default + Send + 'static,
{
    if aa.ndim() == 0 || bb.ndim() == 0 {
        return Err(TurbonnxError::Shape(format!(
            "{op}: 'A' and 'B' must have rank >= 1"
        )));
    }
    let a_was_1d = aa.ndim() == 1;
    let b_was_1d = bb.ndim() == 1;
    let a_eff = standard(promote_1d(aa, false));
    let b_eff = standard(promote_1d(bb, true));

    let a_rank = a_eff.ndim();
    let b_rank = b_eff.ndim();
    let (m, k) = (a_eff.shape()[a_rank - 2], a_eff.shape()[a_rank - 1]);
    let (k2, n) = (b_eff.shape()[b_rank - 2], b_eff.shape()[b_rank - 1]);
    if k != k2 {
        return Err(TurbonnxError::Shape(format!(
            "{op}: inner dimensions do not match ({k} vs {k2})"
        )));
    }

    let a_batch = &a_eff.shape()[..a_rank - 2];
    let b_batch = &b_eff.shape()[..b_rank - 2];
    let batch_shape = broadcast_shape(a_batch, b_batch)?;
    // `m` comes from A and `n` from B, and broadcasting multiplies the two
    // batches, so the output can be far larger than either operand.
    let batch_total = checked_product(op, &batch_shape)?;
    let out_mat_size = checked_product(op, &[m, n])?;
    let out_len = checked_product(op, &[batch_total, out_mat_size])?;

    let a_data = a_eff
        .as_slice()
        .expect("a standard-layout array is contiguous");
    let b_data = b_eff
        .as_slice()
        .expect("a standard-layout array is contiguous");
    let a_strides = broadcast_batch_strides(a_batch, batch_shape.len());
    let b_strides = broadcast_batch_strides(b_batch, batch_shape.len());

    // Bounded: `m * k` and `k * n` are each a factor of a real operand's
    // element count, which ndarray keeps within `isize::MAX`; every
    // `a_idx`/`b_idx` is below its operand's own batch count, so each slice
    // end is at most that operand's length, and each `out` slice end is at
    // most `out_len`.
    let (a_mat_size, b_mat_size) = (m * k, k * n);
    let mut out = try_filled_vec(op, out_len, TO::default())?;
    let tasks = out_mat_size > 0 && batch_total > 1 && batch_tasks(batch_total, m, n, k);
    let entry = |i: usize, out_slice: &mut [TO]| {
        let coords = unravel(i, &batch_shape);
        let a_idx: usize = coords.iter().zip(&a_strides).map(|(&c, &s)| c * s).sum();
        let b_idx: usize = coords.iter().zip(&b_strides).map(|(&c, &s)| c * s).sum();
        let a_slice = &a_data[a_idx * a_mat_size..(a_idx + 1) * a_mat_size];
        let b_slice = &b_data[b_idx * b_mat_size..(b_idx + 1) * b_mat_size];
        kernel(m, n, k, a_slice, b_slice, (a_idx, b_idx), out_slice, tasks)
    };
    if tasks {
        out.par_chunks_mut(out_mat_size)
            .enumerate()
            .try_for_each(|(i, o)| entry(i, o))?;
    } else {
        for i in 0..batch_total {
            entry(i, &mut out[i * out_mat_size..(i + 1) * out_mat_size])?;
        }
    }

    let mut out_shape = batch_shape;
    if !a_was_1d {
        out_shape.push(m);
    }
    if !b_was_1d {
        out_shape.push(n);
    }
    Ok((out, out_shape))
}

/// Fewest multiply-adds a batched F32 MatMul needs before its entries run as
/// rayon tasks: below it the whole product is ~100 us on one core.
const BATCH_PAR_MIN_MACS: usize = 1 << 22;
/// A matrix product with fewer multiply-adds than this is too small for gemm
/// to thread well (its own threshold is 48 x 48 x 256), so a batch of them
/// runs as rayon tasks even when there are fewer entries than threads.
const SMALL_GEMM_MACS: usize = 1 << 23;

/// Whether a batched F32 MatMul runs its entries as rayon tasks: with more
/// than one thread, when the whole product is worth threading and either
/// every thread gets an entry or each entry is too small for gemm's own
/// threading.
fn batch_tasks(batch: usize, m: usize, n: usize, k: usize) -> bool {
    let per = m.saturating_mul(n).saturating_mul(k);
    let threads = rayon::current_num_threads();
    threads > 1
        && batch.saturating_mul(per) >= BATCH_PAR_MIN_MACS
        && (batch >= threads || per < SMALL_GEMM_MACS)
}

/// MatMul (`matmul_helper.h`): a 1-D `A` gets a 1 prepended (removed from the
/// result afterwards), a 1-D `B` gets a 1 appended (likewise removed); the
/// remaining leading dims are batch dims that broadcast numpy-style; the
/// last two dims of each operand are the `[m,k]`/`[k,n]` matrices multiplied
/// per batch entry.
///
/// F32 uses `sgemm` per batch entry (the same path Conv's im2col also
/// reuses); F64 is a plain per-batch triple loop -- correctness, not a
/// performance path (no real model or benchmark in this plan uses F64
/// MatMul), needed only because the vendored node-test suite has one F64
/// MatMul fixture (`test_flexattention_double_expanded_ver26`).
pub(crate) fn matmul(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let b = Node::input(inputs, 1)?;

    match (a, b) {
        (Tensor::F32(aa), Tensor::F32(bb)) => {
            let (out, out_shape) = matmul_core(
                "MatMul",
                aa,
                bb,
                batch_tasks,
                |m, n, k, a_mat, b_mat, _, out_mat, task| {
                    let par = if task {
                        gemm::Parallelism::None
                    } else {
                        gemm::Parallelism::Rayon(0)
                    };
                    sgemm_with(m, n, k, a_mat, false, b_mat, false, out_mat, 1.0, 0.0, par);
                    Ok(())
                },
            )?;
            Ok(vec![Tensor::F32(
                ArrayD::from_shape_vec(IxDyn(&out_shape), out).expect("length matches shape"),
            )])
        }
        (Tensor::F64(aa), Tensor::F64(bb)) => {
            let (out, out_shape) = matmul_core(
                "MatMul",
                aa,
                bb,
                |_, _, _, _| false,
                |m, n, k, a_mat: &[f64], b_mat: &[f64], _, out_mat: &mut [f64], _| {
                    for row in 0..m {
                        for col in 0..n {
                            let mut acc = 0.0f64;
                            for d in 0..k {
                                acc += a_mat[row * k + d] * b_mat[d * n + col];
                            }
                            out_mat[row * n + col] = acc;
                        }
                    }
                    Ok(())
                },
            )?;
            Ok(vec![Tensor::F64(
                ArrayD::from_shape_vec(IxDyn(&out_shape), out).expect("length matches shape"),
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
    let mut c_buf = try_filled_vec("Gemm", checked_product("Gemm", &[m, n])?, 0.0f32)?;
    let effective_beta = match c {
        None => 0.0,
        Some(c) => {
            let Tensor::F32(ca) = c else {
                return Err(TurbonnxError::Type(format!(
                    "Gemm: 'C' must be F32, got {:?}",
                    c.dtype()
                )));
            };
            // `ArrayD::broadcast` IS the real unidirectional check here
            // (numpy-style, right-aligned against the fixed `[m, n]`
            // target): it returns `None` exactly when `C` can't broadcast
            // to `[m, n]`. `broadcast_shape` is a *symmetric* peer union of
            // two shapes, not this -- e.g. unioning `[2,3,4]` with `[m,n]`
            // can succeed (giving back `[2,3,4]`) even though `C` of shape
            // `[2,3,4]` can never actually broadcast into the fixed
            // `[m, n]` target, so it must never gate this check.
            let view = ca.broadcast(IxDyn(&[m, n])).ok_or_else(|| {
                TurbonnxError::Shape(format!(
                    "Gemm: 'C' shape {:?} does not broadcast to [{m}, {n}]",
                    ca.shape()
                ))
            })?;
            let one_row = n > 0 && ca.len() == n && ca.shape().last() == Some(&n);
            match ca.as_slice().filter(|_| one_row) {
                // One row (`[n]` or `[1, n]`), the usual bias: copied per row.
                Some(row) => c_buf
                    .chunks_exact_mut(n)
                    .for_each(|dst| dst.copy_from_slice(row)),
                None => {
                    for (dst, &v) in c_buf.iter_mut().zip(view.iter()) {
                        *dst = v;
                    }
                }
            }
            beta
        }
    };

    // One row of A against B stored `[n, k]` (`transB`): a dot product per
    // output from B's own buffer (`gemv_f32`, threaded over outputs), then
    // `alpha * AB + beta * C`. A `[1, k]` or `[k, 1]` A is k contiguous
    // values either way.
    if m == 1
        && trans_b
        && let (Some(a_flat), Some(b_flat)) = (aa.as_slice(), bb.as_slice())
    {
        let mut y = try_filled_vec("Gemm", n, 0.0f32)?;
        gemv_f32(a_flat, b_flat, &mut y).map_err(cpu_err)?;
        for (o, &c) in y.iter_mut().zip(&c_buf) {
            *o = if effective_beta == 0.0 {
                alpha * *o
            } else {
                alpha * *o + effective_beta * c
            };
        }
        return Ok(vec![Tensor::F32(
            ArrayD::from_shape_vec(IxDyn(&[m, n]), y).expect("length matches shape"),
        )]);
    }

    let (a_std, b_std) = (standard(aa.view()), standard(bb.view()));
    let a_flat = a_std
        .as_slice()
        .expect("a standard-layout array is contiguous");
    let b_flat = b_std
        .as_slice()
        .expect("a standard-layout array is contiguous");
    sgemm(
        m,
        n,
        k,
        a_flat,
        trans_a,
        b_flat,
        trans_b,
        &mut c_buf,
        alpha,
        effective_beta,
    );

    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&[m, n]), c_buf).expect("length matches shape"),
    )])
}
