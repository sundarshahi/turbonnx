//! Task 5: shape and indexing ops.

mod common;

use common::{assert_close, run_node, run_node_tests, t_f32, t_i64};
use turbonnx_onnx::onnx::AttributeProto;

/// Every op this task adds, per the task brief.
const OPS: &[&str] = &[
    "Shape",
    "Reshape",
    "Flatten",
    "Transpose",
    "Squeeze",
    "Unsqueeze",
    "Concat",
    "Split",
    "Slice",
    "Gather",
    "GatherElements",
    "Expand",
    "Tile",
    "Range",
    "ConstantOfShape",
    "ScatterND",
];

#[test]
fn node_tests_pass() {
    let summary = run_node_tests(Some(OPS));
    println!(
        "shape family: active {}, passed {}, known-gap {}, inactive {}, blocked {}",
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
fn squeeze_unsqueeze_opset11_axes_attribute() {
    let x = t_f32(&[1, 3], vec![1., 2., 3.]);
    let outputs = run_node("Squeeze", 11, vec![attr_ints("axes", vec![0])], vec![x], 1)
        .expect("Squeeze opset 11 is supported");
    assert_eq!(outputs[0].shape(), &[3]);

    let x = t_f32(&[3], vec![1., 2., 3.]);
    let outputs = run_node(
        "Unsqueeze",
        11,
        vec![attr_ints("axes", vec![0, -1])],
        vec![x],
        1,
    )
    .expect("Unsqueeze opset 11 is supported");
    assert_eq!(outputs[0].shape(), &[1, 3, 1]);
}

#[test]
fn split_opset11_split_attribute() {
    let x = t_f32(&[3], vec![1., 2., 3.]);
    let outputs = run_node(
        "Split",
        11,
        vec![attr_i("axis", 0), attr_ints("split", vec![1, 2])],
        vec![x],
        2,
    )
    .expect("Split opset 11 is supported");
    assert_eq!(outputs[0].shape(), &[1]);
    assert_eq!(outputs[1].shape(), &[2]);
}

#[test]
fn slice_empty_result() {
    let x = t_f32(&[4], vec![1., 2., 3., 4.]);
    let starts = t_i64(&[1], vec![1]);
    let ends = t_i64(&[1], vec![1]);
    let outputs = run_node("Slice", 13, vec![], vec![x, starts, ends], 1)
        .expect("Slice with an empty result is not an error");
    assert_eq!(outputs[0].shape(), &[0]);
}

#[test]
fn concat_with_empty_input() {
    let a = t_f32(&[2, 3], vec![0.; 6]);
    let b = t_f32(&[0, 3], vec![]);
    let outputs = run_node("Concat", 13, vec![attr_i("axis", 0)], vec![a.clone(), b], 1)
        .expect("Concat with an empty input is supported");
    assert_close("concat_with_empty_input", &outputs[0], &a, 0.0, 0.0);
}

#[test]
fn reshape_zero_and_allowzero() {
    let x = t_f32(&[2, 3], vec![1., 2., 3., 4., 5., 6.]);
    let shape = t_i64(&[2], vec![0, -1]);
    let outputs = run_node("Reshape", 14, vec![], vec![x, shape], 1)
        .expect("Reshape with a 0 dim (copy from input) is supported");
    assert_eq!(outputs[0].shape(), &[2, 3]);

    let x = t_f32(&[0, 3], vec![]);
    let shape = t_i64(&[2], vec![0, 3]);
    let outputs = run_node(
        "Reshape",
        14,
        vec![attr_i("allowzero", 1)],
        vec![x, shape],
        1,
    )
    .expect("Reshape with allowzero=1 and an empty input is supported");
    assert_eq!(outputs[0].shape(), &[0, 3]);
}

#[test]
fn gather_negative_index() {
    let x = t_f32(&[3], vec![10., 20., 30.]);
    let indices = t_i64(&[1], vec![-1]);
    let outputs = run_node("Gather", 13, vec![], vec![x, indices], 1)
        .expect("Gather with a negative index is supported");
    assert_close(
        "gather_negative_index",
        &outputs[0],
        &t_f32(&[1], vec![30.]),
        0.0,
        0.0,
    );
}
