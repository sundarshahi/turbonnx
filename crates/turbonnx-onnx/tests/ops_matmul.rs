//! Task 7: MatMul and Gemm.

mod common;

use common::{assert_close, run_node, run_node_tests, t_f32};
use turbonnx_onnx::TurbonnxError;
use turbonnx_onnx::onnx::AttributeProto;

/// Every op this task adds, per the task brief.
const OPS: &[&str] = &["MatMul", "Gemm"];

#[test]
fn node_tests_pass() {
    let summary = run_node_tests(Some(OPS));
    println!(
        "matmul family: active {}, passed {}, known-gap {}, inactive {}, blocked {}",
        summary.active,
        summary.passed,
        summary.known_gap,
        summary.inactive.len(),
        summary.blocked.len(),
    );
    assert!(
        summary.failed.is_empty(),
        "node test failures: {:#?}",
        summary.failed
    );
    assert!(
        summary.inactive.is_empty(),
        "unfinished tests in this family: {:#?}",
        summary.inactive
    );
}

fn attr_i(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        i: value,
        ..Default::default()
    }
}

fn attr_f(name: &str, value: f32) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        f: value,
        ..Default::default()
    }
}

/// `matmul_helper.h`: a 1-D left operand gets a 1 prepended then removed; a
/// 1-D right operand gets a 1 appended then removed.
#[test]
fn matmul_1d_operands() {
    // [3] x [3,2] -> [2]: a 1-D A gets its 1 prepended ([1,3] x [3,2] = [1,2])
    // and then removed.
    let a = t_f32(&[3], vec![1., 2., 3.]);
    let b = t_f32(&[3, 2], vec![1., 2., 3., 4., 5., 6.]);
    let out = run_node("MatMul", 13, vec![], vec![a, b], 1).expect("MatMul [3]x[3,2]");
    assert_eq!(out[0].shape(), &[2]);
    // [1*1+2*3+3*5, 1*2+2*4+3*6] = [22, 28]
    assert_close(
        "matmul [3]x[3,2]",
        &out[0],
        &t_f32(&[2], vec![22., 28.]),
        1e-5,
        1e-6,
    );

    // [2,3] x [3] -> [2]: a 1-D B gets its 1 appended ([2,3] x [3,1] = [2,1])
    // and then removed.
    let a = t_f32(&[2, 3], vec![1., 2., 3., 4., 5., 6.]);
    let b = t_f32(&[3], vec![1., 2., 3.]);
    let out = run_node("MatMul", 13, vec![], vec![a, b], 1).expect("MatMul [2,3]x[3]");
    assert_eq!(out[0].shape(), &[2]);
    // [1*1+2*2+3*3, 4*1+5*2+6*3] = [14, 32]
    assert_close(
        "matmul [2,3]x[3]",
        &out[0],
        &t_f32(&[2], vec![14., 32.]),
        1e-5,
        1e-6,
    );
}

/// [2,1,2,3] x [3,4] -> [2,1,2,4], equal to a naive triple loop over the
/// broadcast batch.
#[test]
fn matmul_batch_broadcast() {
    let a_data: Vec<f32> = (0..12).map(|i| i as f32 + 1.0).collect();
    let b_data: Vec<f32> = (0..12).map(|i| i as f32 + 1.0).collect();
    let a = t_f32(&[2, 1, 2, 3], a_data.clone());
    let b = t_f32(&[3, 4], b_data.clone());

    let out = run_node("MatMul", 13, vec![], vec![a, b], 1).expect("MatMul batch broadcast");
    assert_eq!(out[0].shape(), &[2, 1, 2, 4]);

    // Naive triple loop, repeating A's batch (2) against B's single matrix.
    let (m, k, n) = (2, 3, 4);
    let mut want = vec![0.0f32; 2 * m * n];
    for batch in 0..2 {
        let a_mat = &a_data[batch * m * k..(batch + 1) * m * k];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for l in 0..k {
                    acc += a_mat[i * k + l] * b_data[l * n + j];
                }
                want[batch * m * n + i * n + j] = acc;
            }
        }
    }
    assert_close(
        "matmul batch broadcast",
        &out[0],
        &t_f32(&[2, 1, 2, 4], want),
        1e-4,
        1e-5,
    );
}

/// A non-batched "weight" operand broadcasts across the other operand's
/// batch, on either side: [4,2,3]x[3,5] (B is the fixed weight) and
/// [2,3]x[4,3,5] (A is the fixed weight) -- both checked against a naive
/// loop. `matmul_batch_broadcast` above already covers the B-is-fixed case
/// with a leading size-1 batch dim on A ([2,1,2,3]x[3,4]); this covers both
/// sides with no size-1 dim involved at all, which is what the eager
/// materialization fix (fix round 1, Important finding) is specifically
/// about: neither operand's broadcast batch is ever actually copied.
#[test]
fn matmul_weight_broadcast_either_side() {
    // A batched [4,2,3], B fixed [3,5].
    let (batch, m, k, n) = (4usize, 2usize, 3usize, 5usize);
    let a_data: Vec<f32> = (0..(batch * m * k)).map(|i| i as f32 + 1.0).collect();
    let b_data: Vec<f32> = (0..(k * n)).map(|i| i as f32 + 1.0).collect();
    let a = t_f32(&[batch, m, k], a_data.clone());
    let b = t_f32(&[k, n], b_data.clone());

    let out = run_node("MatMul", 13, vec![], vec![a, b], 1).expect("MatMul [4,2,3]x[3,5]");
    assert_eq!(out[0].shape(), &[batch, m, n]);

    let mut want = vec![0.0f32; batch * m * n];
    for bi in 0..batch {
        let a_mat = &a_data[bi * m * k..(bi + 1) * m * k];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for l in 0..k {
                    acc += a_mat[i * k + l] * b_data[l * n + j];
                }
                want[bi * m * n + i * n + j] = acc;
            }
        }
    }
    assert_close(
        "matmul [4,2,3]x[3,5]",
        &out[0],
        &t_f32(&[batch, m, n], want),
        1e-4,
        1e-5,
    );

    // A fixed [2,3], B batched [4,3,5].
    let a = t_f32(&[m, k], a_data[..m * k].to_vec());
    let b_batched_data: Vec<f32> = (0..(batch * k * n)).map(|i| i as f32 + 1.0).collect();
    let b = t_f32(&[batch, k, n], b_batched_data.clone());

    let out = run_node("MatMul", 13, vec![], vec![a, b], 1).expect("MatMul [2,3]x[4,3,5]");
    assert_eq!(out[0].shape(), &[batch, m, n]);

    let a_mat = &a_data[..m * k];
    let mut want = vec![0.0f32; batch * m * n];
    for bi in 0..batch {
        let b_mat = &b_batched_data[bi * k * n..(bi + 1) * k * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for l in 0..k {
                    acc += a_mat[i * k + l] * b_mat[l * n + j];
                }
                want[bi * m * n + i * n + j] = acc;
            }
        }
    }
    assert_close(
        "matmul [2,3]x[4,3,5]",
        &out[0],
        &t_f32(&[batch, m, n], want),
        1e-4,
        1e-5,
    );
}

/// transA = 1, transB = 1, alpha = 0.5, beta = 2, C of shape [1, n]
/// broadcast -- compared against a naive loop.
#[test]
fn gemm_trans_alpha_beta_broadcast_c() {
    // A given as [k, m] = [3, 2] (so A' = A^T is the logical [2,3] used in
    // the multiply); B given as [n, k] = [4, 3] (so B' = B^T is [3,4]).
    let (m, k, n) = (2usize, 3usize, 4usize);
    let a_phys: Vec<f32> = (0..(k * m)).map(|i| i as f32 + 1.0).collect(); // [k, m]
    let b_phys: Vec<f32> = (0..(n * k)).map(|i| i as f32 + 1.0).collect(); // [n, k]
    let c_data: Vec<f32> = (0..n).map(|i| i as f32 + 1.0).collect(); // [1, n]

    let a = t_f32(&[k, m], a_phys.clone());
    let b = t_f32(&[n, k], b_phys.clone());
    let c = t_f32(&[1, n], c_data.clone());

    let out = run_node(
        "Gemm",
        13,
        vec![
            attr_i("transA", 1),
            attr_i("transB", 1),
            attr_f("alpha", 0.5),
            attr_f("beta", 2.0),
        ],
        vec![a, b, c],
        1,
    )
    .expect("Gemm trans/alpha/beta/broadcast-C");
    assert_eq!(out[0].shape(), &[m, n]);

    // A'[i,l] = a_phys[l*m + i]; B'[l,j] = b_phys[j*k + l].
    let a_prime = |i: usize, l: usize| a_phys[l * m + i];
    let b_prime = |l: usize, j: usize| b_phys[j * k + l];
    let mut want = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for l in 0..k {
                acc += a_prime(i, l) * b_prime(l, j);
            }
            want[i * n + j] = 0.5 * acc + 2.0 * c_data[j];
        }
    }
    assert_close(
        "gemm trans/alpha/beta/broadcast-C",
        &out[0],
        &t_f32(&[m, n], want),
        1e-4,
        1e-5,
    );
}

/// Fix round 1, Critical finding: a `C` that can't unidirectionally
/// broadcast to `[m, n]` must be `Err(Shape)`, never a panic. A [3,2], B
/// [2,4] -> m=3, n=4; C [2,3,4] is NOT broadcastable to [3,4] (ndarray's
/// `.broadcast` only pads/matches from the right, and C's leading "2" has
/// nowhere to align), even though `broadcast_shape`'s own *symmetric* peer
/// union of C's shape and [m,n] happens to succeed (it would return
/// `[2,3,4]`) -- that mismatch between "symmetric union succeeds" and
/// "unidirectional broadcast to the fixed target fails" was exactly the
/// bug.
#[test]
fn gemm_c_broadcast_shape_mismatch_is_err_not_panic() {
    let a = t_f32(&[3, 2], vec![1., 2., 3., 4., 5., 6.]);
    let b = t_f32(&[2, 4], (0..8).map(|i| i as f32).collect());
    let c = t_f32(&[2, 3, 4], (0..24).map(|i| i as f32).collect());
    let err = run_node("Gemm", 13, vec![], vec![a, b, c], 1)
        .expect_err("Gemm with a non-broadcastable C must be Err, not a panic");
    assert!(
        matches!(err, TurbonnxError::Shape(_)),
        "expected Err(Shape), got {err:?}"
    );
}
