//! Task 6: reductions, Softmax, normalization and TopK.

mod common;

use common::{assert_close, run_node, run_node_tests, t_bool, t_f32, t_i64};
use turbonnx_onnx::TurbonnxError;
use turbonnx_onnx::onnx::AttributeProto;

/// Every op this task adds, per the task brief.
const OPS: &[&str] = &[
    "ReduceSum",
    "ReduceMean",
    "ReduceMax",
    "Softmax",
    "LayerNormalization",
    "BatchNormalization",
    "GlobalAveragePool",
    "TopK",
];

#[test]
fn node_tests_pass() {
    let summary = run_node_tests(Some(OPS));
    println!(
        "reduce family: active {}, passed {}, known-gap {}, inactive {}, blocked {}",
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

fn attr_ints(name: &str, values: Vec<i64>) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        ints: values,
        ..Default::default()
    }
}

fn attr_i(name: &str, value: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        i: value,
        ..Default::default()
    }
}

#[test]
fn reduce_axes_attribute_vs_input() {
    let x = t_f32(&[2, 3], vec![1., 2., 3., 4., 5., 6.]);

    // ReduceSum: opset 11 attribute `axes` vs opset 13 `axes` input.
    let attr_out = run_node(
        "ReduceSum",
        11,
        vec![attr_ints("axes", vec![1])],
        vec![x.clone()],
        1,
    )
    .expect("ReduceSum opset 11 with an 'axes' attribute is supported");
    let input_out = run_node(
        "ReduceSum",
        13,
        vec![],
        vec![x.clone(), t_i64(&[1], vec![1])],
        1,
    )
    .expect("ReduceSum opset 13 with an 'axes' input is supported");
    assert_close(
        "ReduceSum attr vs input",
        &attr_out[0],
        &input_out[0],
        0.0,
        0.0,
    );

    // ReduceMean: opset 17 attribute `axes` vs opset 18 `axes` input.
    let attr_out = run_node(
        "ReduceMean",
        17,
        vec![attr_ints("axes", vec![1])],
        vec![x.clone()],
        1,
    )
    .expect("ReduceMean opset 17 with an 'axes' attribute is supported");
    let input_out = run_node(
        "ReduceMean",
        18,
        vec![],
        vec![x.clone(), t_i64(&[1], vec![1])],
        1,
    )
    .expect("ReduceMean opset 18 with an 'axes' input is supported");
    assert_close(
        "ReduceMean attr vs input",
        &attr_out[0],
        &input_out[0],
        0.0,
        0.0,
    );
}

#[test]
fn reduce_empty_axes_noop() {
    let x = t_f32(&[2, 3], vec![1., 2., 3., 4., 5., 6.]);
    let empty_axes = t_i64(&[0], vec![]);
    let outputs = run_node(
        "ReduceMean",
        18,
        vec![attr_i("noop_with_empty_axes", 1)],
        vec![x.clone(), empty_axes],
        1,
    )
    .expect("ReduceMean with noop_with_empty_axes=1 and no axes is supported");
    assert_close("reduce_empty_axes_noop", &outputs[0], &x, 0.0, 0.0);
}

#[test]
fn softmax_opset11_coerces_to_2d() {
    let x = t_f32(&[2, 2, 2], vec![0., 1., 2., 3., 4., 5., 6., 7.]);

    // opset 11: coerced to 2D -- normalizes over the last 4 values per batch.
    let outputs = run_node("Softmax", 11, vec![attr_i("axis", 1)], vec![x.clone()], 1)
        .expect("Softmax opset 11 is supported");
    let want_11 = t_f32(
        &[2, 2, 2],
        vec![
            0.032_058_6,
            0.087_144_32,
            0.236_882_82,
            0.643_914_3,
            0.032_058_6,
            0.087_144_32,
            0.236_882_82,
            0.643_914_3,
        ],
    );
    assert_close("softmax opset11", &outputs[0], &want_11, 1e-4, 1e-5);

    // opset 13: axis=1 normalizes only over dim 1, independently per (dim0, dim2).
    let outputs = run_node("Softmax", 13, vec![attr_i("axis", 1)], vec![x.clone()], 1)
        .expect("Softmax opset 13 is supported");
    let want_13 = t_f32(
        &[2, 2, 2],
        vec![
            0.119_202_92,
            0.119_202_92,
            0.880_797_1,
            0.880_797_1,
            0.119_202_92,
            0.119_202_92,
            0.880_797_1,
            0.880_797_1,
        ],
    );
    assert_close("softmax opset13", &outputs[0], &want_13, 1e-4, 1e-5);
}

#[test]
fn topk_ties_keep_lower_index() {
    let x = t_f32(&[4], vec![1., 3., 3., 2.]);
    let k = t_i64(&[1], vec![2]);
    let outputs = run_node("TopK", 11, vec![], vec![x, k], 2).expect("TopK is supported");
    assert_close(
        "topk values",
        &outputs[0],
        &t_f32(&[2], vec![3., 3.]),
        0.0,
        0.0,
    );
    assert_close(
        "topk indices",
        &outputs[1],
        &t_i64(&[2], vec![1, 2]),
        0.0,
        0.0,
    );
}

#[test]
fn topk_k_zero() {
    let x = t_f32(&[4], vec![1., 3., 3., 2.]);
    let k = t_i64(&[1], vec![0]);
    let outputs = run_node("TopK", 11, vec![], vec![x, k], 2).expect("TopK with k=0 is supported");
    assert_eq!(outputs[0].shape(), &[0]);
    assert_eq!(outputs[1].shape(), &[0]);
}

#[test]
fn reduce_max_bool_tie_sanity() {
    // Smoke-check that ReduceMax on Bool (opset 20) works at all -- the full
    // vendored coverage (including the empty-set case) lives in node_tests_pass.
    let x = t_bool(&[2, 2], vec![false, true, false, false]);
    let axes = t_i64(&[1], vec![1]);
    let outputs = run_node(
        "ReduceMax",
        20,
        vec![attr_i("keepdims", 0)],
        vec![x, axes],
        1,
    )
    .expect("ReduceMax on Bool is supported");
    assert_close(
        "reduce_max_bool",
        &outputs[0],
        &t_bool(&[2], vec![true, false]),
        0.0,
        0.0,
    );
}

#[test]
fn topk_rejects_bool() {
    // ONNX's TopK type constraint excludes Bool.
    let x = t_bool(&[4], vec![false, true, true, false]);
    let k = t_i64(&[1], vec![2]);
    let err =
        run_node("TopK", 11, vec![], vec![x, k], 2).expect_err("TopK on Bool must be rejected");
    assert!(
        matches!(err, TurbonnxError::Type(_)),
        "expected Err(Type), got {err:?}"
    );
}

#[test]
fn reduce_max_nan_matches_ort_first_element_seeding() {
    // ORT's `ReduceAggregatorMax` seeds each reduced row with its own first
    // element and updates with `v > acc`, not a commutative `max`: a NaN
    // *first* element makes the whole row NaN (nothing ever compares
    // greater than NaN), while a NaN elsewhere is silently dropped.
    // Confirmed against the oracle (onnxruntime 1.32.0,
    // tools/.venv/bin/python -I): output [NaN, 2.0] -- see task-6-report.md
    // "Fix round 1" for the exact oracle script and output.
    let nan = f32::NAN;
    let x = t_f32(&[2, 3], vec![nan, 1., 2., 1., nan, 2.]);
    let axes = t_i64(&[1], vec![1]);
    let outputs = run_node(
        "ReduceMax",
        18,
        vec![attr_i("keepdims", 0)],
        vec![x, axes],
        1,
    )
    .expect("ReduceMax on F32 is supported");
    assert_close(
        "reduce_max_nan",
        &outputs[0],
        &t_f32(&[2], vec![nan, 2.]),
        0.0,
        0.0,
    );
}
