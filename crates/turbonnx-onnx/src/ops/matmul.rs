// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/math/matmul_helper.h,
// onnxruntime/core/providers/cpu/math/gemm.cc. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! MatMul (numpy-style batched matrix multiply, `matmul_helper.h`; F32 and
//! F64) and Gemm (`gemm.cc`; F32 only), both via `sgemm` on the F32 path:
//! `turbonnx_cpu::Sgemm` (MLAS's NEON SGEMM) on aarch64, the `gemm` crate
//! elsewhere (Conv's im2col path reuses both). A constant B is packed once
//! at load (`pack_matmul_b_f32`, `pack_gemm_b`) and the node then runs from
//! the packing alone.

use std::mem::MaybeUninit;

use ndarray::{ArrayD, ArrayViewD, Axis, CowArray, IxDyn};
use rayon::prelude::*;
use turbonnx_cpu::{Epilogue, GemmEpilogue, MatA, MatB, PackedF32, Sgemm, gemv_f32};

use super::elementwise::broadcast_shape;
use super::quant::cpu_err;
use super::{Node, checked_product, count_copy, try_filled_vec, try_reserved_vec};
use crate::error::{Result, TurbonnxError};
use crate::tensor::Tensor;

/// Whether `node`'s f32 products run on `turbonnx_cpu::Sgemm` with B packed
/// once at load rather than on the `gemm` crate: on aarch64, where every
/// shape class measured at or below the gemm crate (Task 8e report), unless
/// the node is a weight layer feeding a dynamic quantize
/// (`NodeCache::gemm_crate`). Elsewhere the gemm crate stays.
pub(crate) fn own_sgemm_packed(node: &Node) -> bool {
    cfg!(target_arch = "aarch64") && !node.cache.gemm_crate
}

/// `own_sgemm_packed` for an `[m, k] x [k, n]` product reading B in place:
/// except a tall, wide one (m >= 128, n >= 4096), the one class where the
/// gemm crate measured faster (1.06-1.16x at 1 thread, Task 8e report).
pub(crate) fn own_sgemm(node: &Node, m: usize, n: usize) -> bool {
    own_sgemm_packed(node) && !(m >= 128 && n >= 4096)
}

/// `m x k` times `k x n` into `m x n`, in the ONNX convention: `alpha` scales
/// `A . B`, `beta` scales (pre-existing) `C`. `trans_a`/`trans_b` select
/// whether `a`/`b` are stored as `[m,k]`/`[k,n]` (row-major) or transposed
/// (`[k,m]`/`[n,k]`) -- expressed as strides into the data as given, never a
/// copy. `c` is read (as the prior `C`) only when `beta != 0.0`, and always
/// holds the result on return. `parallel` lets the product use the rayon
/// pool: `false` inside a task that is already one of several on rayon
/// threads. `own` picks `turbonnx_cpu::Sgemm` over the gemm crate
/// (`own_sgemm`). Only rows and columns of the output are split across threads,
/// never one output's sum, so the choice never changes a value.
///
/// Every caller validates `a`/`b`/`c` lengths against `m`/`n`/`k` itself and
/// returns `Err(Shape)` before reaching here, so the `assert!` below guards
/// an internal invariant that a malformed model can never trigger -- it is
/// the one panic this function is allowed, per the no-panics rule. `Err`
/// is an allocation failure of the packing scratch.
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
    parallel: bool,
    own: bool,
) -> Result<()> {
    assert!(
        m.checked_mul(n).is_some_and(|mn| c.len() >= mn),
        "sgemm: buffer too small for m={m}, n={n}, k={k}"
    );
    // SAFETY: `c` holds the `m x n` C (asserted), borrowed mutably for the call.
    unsafe {
        sgemm_raw(
            m,
            n,
            k,
            a,
            trans_a,
            b,
            trans_b,
            c.as_mut_ptr(),
            alpha,
            beta,
            parallel,
            own,
        )
    }
}

/// `sgemm` into the `[m, n]` C at `c`.
///
/// # Safety
///
/// `c` must be valid for reads and writes of `m * n` values, untouched by anything else for
/// the call. C is read only when `beta` is not 0, so with `beta` 0 it may be memory not yet
/// written: every value is then written.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn sgemm_raw(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    trans_a: bool,
    b: &[f32],
    trans_b: bool,
    c: *mut f32,
    alpha: f32,
    beta: f32,
    parallel: bool,
    own: bool,
) -> Result<()> {
    assert!(
        m.checked_mul(k).is_some_and(|mk| a.len() >= mk)
            && k.checked_mul(n).is_some_and(|kn| b.len() >= kn),
        "sgemm: buffer too small for m={m}, n={n}, k={k}"
    );

    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        // A . B is the empty sum (all zeros), so Y is just beta * C -- and
        // the gemm crate's own gemm() call isn't needed at all.
        for i in 0..m * n {
            // SAFETY: inside C (the caller's contract); read only when beta is not 0.
            unsafe {
                let v = c.add(i);
                v.write(if beta == 0.0 { 0.0 } else { beta * v.read() });
            }
        }
        return Ok(());
    }
    if own {
        // SAFETY: the caller's contract; Sgemm reads C only when beta is not 0.
        return unsafe {
            Sgemm {
                m,
                n,
                k,
                alpha,
                a: MatA {
                    data: &a[..m * k],
                    ld: if trans_a { m } else { k },
                    trans: trans_a,
                },
                b: MatB::Plain {
                    data: &b[..k * n],
                    ld: if trans_b { k } else { n },
                    trans: trans_b,
                },
                beta,
                epilogue: None,
                parallel,
            }
            .run_raw(c, n)
        }
        .map_err(cpu_err);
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
    let parallelism = if parallel {
        gemm::Parallelism::Rayon(0)
    } else {
        gemm::Parallelism::None
    };
    // SAFETY: the assert above keeps every element the strides address
    // inside `a`, `b` and `c`; `c` is borrowed mutably for the call.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            c,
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
    Ok(())
}

/// `C = A . B` for an `A [m, k]` with row stride `lda`, a `B [k, n]` with row
/// stride `ldb` and a `C [m, n]` with row stride `ldc`, overwriting `C`: `sgemm`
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
            // SAFETY: row `i`, columns `0..n`, per the caller's contract; written, never read,
            // so `c` may be memory not yet written. All-zero bytes are `0.0f32`.
            unsafe { std::ptr::write_bytes(c.add(i * ldc), 0, n) };
        }
        return;
    }
    // SAFETY: `a` and `b` hold every element read (asserted above), `c` per
    // the caller's contract. gemm's alpha/beta are swapped against ONNX's
    // (see `sgemm`): it scales `C` by 0 without reading it and `A . B`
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
/// rayon tasks, and whether each may then thread itself too; `kernel` gets
/// `true` as its last argument when it should not. Each entry is an
/// independent output either way, and `kernel` writes each of its values.
pub(crate) fn matmul_core<TA, TB, TO>(
    op: &str,
    aa: &ArrayD<TA>,
    bb: &ArrayD<TB>,
    batch_tasks: impl Fn(usize, usize, usize, usize) -> (bool, bool),
    kernel: impl Fn(
        usize,
        usize,
        usize,
        &[TA],
        &[TB],
        (usize, usize),
        &mut [MaybeUninit<TO>],
        bool,
    ) -> Result<()>
    + Sync,
) -> Result<(Vec<TO>, Vec<usize>)>
where
    TA: Copy + Sync,
    TB: Copy + Sync,
    TO: Copy + Send + 'static,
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
    // Not filled first: every entry's kernel writes each of its values (Task 8, audit J).
    let mut out = try_reserved_vec::<TO>(op, out_len)?;
    let (tasks, inner) = if out_mat_size > 0 && batch_total > 1 {
        batch_tasks(batch_total, m, n, k)
    } else {
        (false, false)
    };
    let entry = |i: usize, out_slice: &mut [MaybeUninit<TO>]| {
        let coords = unravel(i, &batch_shape);
        let a_idx: usize = coords.iter().zip(&a_strides).map(|(&c, &s)| c * s).sum();
        let b_idx: usize = coords.iter().zip(&b_strides).map(|(&c, &s)| c * s).sum();
        let a_slice = &a_data[a_idx * a_mat_size..(a_idx + 1) * a_mat_size];
        let b_slice = &b_data[b_idx * b_mat_size..(b_idx + 1) * b_mat_size];
        kernel(
            m,
            n,
            k,
            a_slice,
            b_slice,
            (a_idx, b_idx),
            out_slice,
            tasks && !inner,
        )
    };
    let dst = &mut out.spare_capacity_mut()[..out_len];
    if tasks {
        dst.par_chunks_mut(out_mat_size)
            .enumerate()
            .try_for_each(|(i, o)| entry(i, o))?;
    } else if out_mat_size > 0 {
        for (i, o) in dst.chunks_mut(out_mat_size).enumerate() {
            entry(i, o)?;
        }
    }
    // SAFETY: each batch entry's kernel wrote all `out_mat_size` values of its chunk, and the
    // chunks cover all `out_len` (none when the matrices are empty).
    unsafe { out.set_len(out_len) };

    let mut out_shape = batch_shape;
    if !a_was_1d {
        out_shape.push(m);
    }
    if !b_was_1d {
        out_shape.push(n);
    }
    Ok((out, out_shape))
}

/// How a batched F32 MatMul's entries run: `(tasks, inner)`. As rayon tasks when `par::parts`
/// splits the whole product over its entries; and each entry may then split its own rows or
/// columns (`inner`) when the entries do not fill the threads evenly, so the last round of
/// entries does not leave threads idle (rfdetr_nano's 6 and 24 attention entries, stt_int8's
/// 16, on 10 threads: Task 8).
fn batch_tasks(batch: usize, m: usize, n: usize, k: usize) -> (bool, bool) {
    let per = m.saturating_mul(n).saturating_mul(k);
    let work = batch.saturating_mul(per);
    let tasks = turbonnx_cpu::par::parts(work, turbonnx_cpu::par::Work::Macs, batch) > 1;
    (
        tasks,
        tasks && !batch.is_multiple_of(rayon::current_num_threads()),
    )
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
pub(crate) fn matmul(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    if let Some(packed) = &node.cache.packed_f32 {
        return match a {
            Tensor::F32(aa) => matmul_packed(aa, packed, None),
            _ => Err(TurbonnxError::Type(format!(
                "MatMul: 'A' must be F32 against its F32 'B', got {:?}",
                a.dtype()
            ))),
        };
    }
    let b = Node::input(inputs, 1)?;

    match (a, b) {
        (Tensor::F32(aa), Tensor::F32(bb)) => {
            let (out, out_shape) = matmul_core(
                "MatMul",
                aa,
                bb,
                batch_tasks,
                |m, n, k, a_mat, b_mat, _, out_mat, task| {
                    let own = own_sgemm(node, m, n);
                    // SAFETY: `out_mat` is this entry's `m x n` output, written whole (beta 0).
                    unsafe {
                        sgemm_raw(
                            m,
                            n,
                            k,
                            a_mat,
                            false,
                            b_mat,
                            false,
                            out_mat.as_mut_ptr().cast(),
                            1.0,
                            0.0,
                            !task,
                            own,
                        )
                    }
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
                |_, _, _, _| (false, false),
                |m, n, k, a_mat: &[f64], b_mat: &[f64], _, out_mat: &mut [MaybeUninit<f64>], _| {
                    for row in 0..m {
                        for col in 0..n {
                            let mut acc = 0.0f64;
                            for d in 0..k {
                                acc += a_mat[row * k + d] * b_mat[d * n + col];
                            }
                            out_mat[row * n + col].write(acc);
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

/// MatMul against the B the session packed at load (and may have dropped
/// since): B is 2-D, so every row of A, whatever its batch, is one row of a
/// single product.
fn matmul_packed(
    aa: &ArrayD<f32>,
    packed: &PackedF32,
    bias: Option<&[f32]>,
) -> Result<Vec<Tensor>> {
    let (k, n) = (packed.k(), packed.n());
    let shape = aa.shape();
    let Some((&ka, batch)) = shape.split_last() else {
        return Err(TurbonnxError::Shape(
            "MatMul: 'A' and 'B' must have rank >= 1".to_string(),
        ));
    };
    if ka != k {
        return Err(TurbonnxError::Shape(format!(
            "MatMul: inner dimensions do not match ({ka} vs {k})"
        )));
    }
    let rows = checked_product("MatMul", batch)?;
    let mut out_shape = batch.to_vec();
    out_shape.push(n);
    let len = checked_product("MatMul", &[rows, n])?;
    // Not filled first: the product writes every value (beta 0; Task 8, audit J).
    let mut out = try_reserved_vec::<f32>("MatMul", len)?;
    let a_std = standard(aa.view());
    let a_flat = a_std
        .as_slice()
        .expect("a standard-layout array is contiguous");
    let gemm = Sgemm {
        m: rows,
        n,
        k,
        alpha: 1.0,
        a: MatA {
            data: a_flat,
            ld: k,
            trans: false,
        },
        b: MatB::Packed(packed),
        beta: 0.0,
        // The bias as `z` with row stride 0: one row added to every row of C.
        epilogue: bias.map(|b| GemmEpilogue {
            act: Epilogue::None,
            bias: None,
            z: Some(b),
            ldz: 0,
        }),
        parallel: true,
    };
    // SAFETY: `out` has room for the `rows x n` C (row stride n); beta 0, so it is written
    // whole and never read.
    unsafe { gemm.run_raw(out.as_mut_ptr(), n) }.map_err(cpu_err)?;
    // SAFETY: just written whole.
    unsafe { out.set_len(len) };
    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&out_shape), out).expect("length matches shape"),
    )])
}

/// `MatMulBias` (the `matmul_bias_add` pass): MatMul, then the constant `[n]` bias (input 2)
/// added to each output row. With B packed the add runs in Sgemm's epilogue after each
/// output's whole sum, `y + b` once, so the bits are the separate Add's; otherwise MatMul runs
/// as it would alone and the add follows.
pub(crate) fn matmul_bias(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let bias = match Node::input(inputs, 2)? {
        Tensor::F32(b) if b.ndim() == 1 => b.as_slice().expect("a 1-D array is contiguous"),
        b => {
            return Err(TurbonnxError::Type(format!(
                "MatMulBias: the bias must be 1-D F32, got {:?} {:?}",
                b.dtype(),
                b.shape()
            )));
        }
    };
    let n = bias.len();
    let a = Node::input(inputs, 0)?;
    if let (Some(packed), Tensor::F32(aa)) = (&node.cache.packed_f32, a) {
        if packed.n() != n {
            return Err(TurbonnxError::Shape(format!(
                "MatMulBias: {n} bias values for {} columns",
                packed.n()
            )));
        }
        return matmul_packed(aa, packed, Some(bias));
    }
    let mut out = matmul(node, &inputs[..2])?;
    let Some(Tensor::F32(y)) = out.first_mut() else {
        return Err(TurbonnxError::Type("MatMulBias: F32 only".to_string()));
    };
    if y.ndim() == 0 || y.shape().last() != Some(&n) {
        return Err(TurbonnxError::Shape(format!(
            "MatMulBias: {n} bias values for output {:?}",
            y.shape()
        )));
    }
    let y = y
        .as_slice_mut()
        .expect("MatMul's output is standard layout");
    for row in y.chunks_exact_mut(n.max(1)) {
        for (v, &b) in row.iter_mut().zip(bias) {
            *v += b;
        }
    }
    Ok(out)
}

/// MatMul's B packed once at load for `Sgemm`: a 2-D F32 tensor in standard
/// layout, on a target where `Sgemm` runs (aarch64); else `None` (B is then read as
/// given on every call).
pub(crate) fn pack_matmul_b_f32(b: &Tensor) -> Option<PackedF32> {
    match b {
        Tensor::F32(bb) if bb.ndim() == 2 && cfg!(target_arch = "aarch64") => {
            PackedF32::new(bb.as_slice()?, bb.shape()[0], bb.shape()[1], false).ok()
        }
        _ => None,
    }
}

/// Gemm's B packed once at load, as `pack_matmul_b_f32`: stored `[k, n]`, or
/// `[n, k]` with `trans_b`.
pub(crate) fn pack_gemm_b(b: &Tensor, trans_b: bool) -> Option<PackedF32> {
    match b {
        Tensor::F32(bb) if bb.ndim() == 2 && cfg!(target_arch = "aarch64") => {
            let (r, c) = (bb.shape()[0], bb.shape()[1]);
            let (k, n) = if trans_b { (c, r) } else { (r, c) };
            PackedF32::new(bb.as_slice()?, k, n, trans_b).ok()
        }
        _ => None,
    }
}

/// `pack_gemm_b` with `trans_b` for a weight the caller gives up: packed in
/// its own buffer (`PackedF32::from_transposed`), so B is never held twice.
/// `Err` gives the weight back.
pub(crate) fn pack_gemm_b_owned(w: ArrayD<f32>) -> std::result::Result<PackedF32, ArrayD<f32>> {
    if w.ndim() != 2 || !w.is_standard_layout() || !cfg!(target_arch = "aarch64") {
        return Err(w);
    }
    let shape = w.shape().to_vec();
    let (n, k) = (shape[0], shape[1]);
    let (mut v, offset) = w.into_raw_vec_and_offset();
    // Standard layout: the values are the `n * k` from the offset on.
    v.drain(..offset.unwrap_or(0));
    v.truncate(n * k);
    PackedF32::from_transposed(v, k, n).map_err(|v| {
        ArrayD::from_shape_vec(IxDyn(&shape), v).expect("from_transposed gives back n x k values")
    })
}

/// Gemm (`gemm.cc`): `Y = alpha * A' * B' + beta * C`, where `A'`/`B'` are
/// `A`/`B` or their transpose per `transA`/`transB`, and `C` (optional from
/// opset 11) broadcasts unidirectionally to `[m, n]`.
pub(crate) fn gemm(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let packed = node.cache.packed_f32.as_ref();
    // A B the session packed is not read (it may be gone).
    let b = match packed {
        Some(_) => None,
        None => Some(Node::input(inputs, 1)?),
    };
    let c = if node.opset >= 11 {
        inputs.get(2).copied().flatten()
    } else {
        Some(Node::input(inputs, 2)?)
    };

    let bb = match b {
        None => None,
        Some(Tensor::F32(bb)) => Some(bb),
        Some(other) => {
            return Err(TurbonnxError::Type(format!(
                "Gemm only supports F32, got {:?} and {:?}",
                a.dtype(),
                other.dtype()
            )));
        }
    };
    let Tensor::F32(aa) = a else {
        return Err(TurbonnxError::Type(format!(
            "Gemm only supports F32, got {:?} for 'A'",
            a.dtype()
        )));
    };
    if aa.ndim() != 2 || bb.is_some_and(|bb| bb.ndim() != 2) {
        return Err(TurbonnxError::Shape(format!(
            "Gemm: 'A' and 'B' must be 2-D, got {:?} and {:?}",
            aa.shape(),
            bb.map(|bb| bb.shape())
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
    let (k2, n) = match (packed, bb) {
        (Some(p), _) => (p.k(), p.n()),
        (None, Some(bb)) if trans_b => (bb.shape()[1], bb.shape()[0]),
        (None, Some(bb)) => (bb.shape()[0], bb.shape()[1]),
        (None, None) => unreachable!("B is read whenever it is not packed"),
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

    let (a_std, a_ld) = (standard(aa.view()), if trans_a { m } else { k });
    let a_flat = a_std
        .as_slice()
        .expect("a standard-layout array is contiguous");
    if let Some(p) = packed {
        Sgemm {
            m,
            n,
            k,
            alpha,
            a: MatA {
                data: a_flat,
                ld: a_ld,
                trans: trans_a,
            },
            b: MatB::Packed(p),
            beta: effective_beta,
            epilogue: None,
            parallel: true,
        }
        .run(&mut c_buf, n)
        .map_err(cpu_err)?;
        return Ok(vec![Tensor::F32(
            ArrayD::from_shape_vec(IxDyn(&[m, n]), c_buf).expect("length matches shape"),
        )]);
    }
    let bb = bb.expect("B is read whenever it is not packed");

    // One row of A against B stored `[n, k]` (`transB`): a dot product per
    // output from B's own buffer (`gemv_f32`, threaded over outputs), then
    // `alpha * AB + beta * C`. A `[1, k]` or `[k, 1]` A is k contiguous
    // values either way.
    if m == 1
        && trans_b
        && let Some(b_flat) = bb.as_slice()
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

    let b_std = standard(bb.view());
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
        true,
        own_sgemm(node, m, n),
    )?;

    Ok(vec![Tensor::F32(
        ArrayD::from_shape_vec(IxDyn(&[m, n]), c_buf).expect("length matches shape"),
    )])
}
