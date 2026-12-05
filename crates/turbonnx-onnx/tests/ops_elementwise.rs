//! Elementwise arithmetic, activations, logic, Clip, Cast and Where node tests.

mod common;

use common::{assert_close, run_node, run_node_tests, t_bool, t_f32, t_i64};
use turbonnx_onnx::TurbonnxError;
use turbonnx_onnx::onnx::AttributeProto;

/// Every op this task adds (plus Clip and Add, already active from earlier
/// tasks), per the task brief.
const OPS: &[&str] = &[
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Mod",
    "Sqrt",
    "Exp",
    "Erf",
    "Sin",
    "Cos",
    "Relu",
    "Sigmoid",
    "HardSigmoid",
    "HardSwish",
    "Clip",
    "PRelu",
    "Not",
    "And",
    "Equal",
    "Greater",
    "Less",
    "Where",
    "Cast",
];

#[test]
fn node_tests_pass() {
    let summary = run_node_tests(Some(OPS));
    println!(
        "elementwise family: active {}, passed {}, known-gap {}, inactive {}, blocked {}",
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

#[test]
fn div_int_truncates_toward_zero() {
    let a = t_i64(&[2], vec![-7, 7]);
    let b = t_i64(&[2], vec![2, -2]);
    let outputs = run_node("Div", 14, vec![], vec![a, b], 1).expect("Div on I64 is supported");
    assert_close(
        "div_int_truncates",
        &outputs[0],
        &t_i64(&[2], vec![-3, -3]),
        0.0,
        0.0,
    );
}

#[test]
fn mod_int_sign_follows_divisor() {
    // fmod=0 (default): integer result takes the divisor's sign.
    let a = t_i64(&[2], vec![-7, 7]);
    let b = t_i64(&[2], vec![3, -3]);
    let outputs = run_node("Mod", 14, vec![], vec![a, b], 1).expect("Mod on I64 is supported");
    assert_close(
        "mod_int_fmod0",
        &outputs[0],
        &t_i64(&[2], vec![2, -2]),
        0.0,
        0.0,
    );

    // fmod=1: float result takes the dividend's sign (C fmod semantics).
    let a = t_f32(&[2], vec![-7., 7.]);
    let b = t_f32(&[2], vec![3., -3.]);
    let attrs = vec![attr_i("fmod", 1)];
    let outputs = run_node("Mod", 14, attrs, vec![a, b], 1).expect("Mod on F32 is supported");
    assert_close(
        "mod_float_fmod1",
        &outputs[0],
        &t_f32(&[2], vec![-1., 1.]),
        1e-6,
        1e-6,
    );
}

#[test]
fn mod_float_fmod0_is_rejected() {
    // ORT (`element_wise_ops.cc`'s `CallModImpl` for floating-point types)
    // enforces `fmod || supports_float_floor_mod`; `supports_float_floor_mod`
    // only turns on at opset >= 28, so a float Mod with fmod unset (0) must
    // be `Err(Model)`, not silently compute FloorMod.
    let a = t_f32(&[2], vec![-7., 7.]);
    let b = t_f32(&[2], vec![3., -3.]);
    let err = run_node("Mod", 14, vec![], vec![a, b], 1)
        .expect_err("float Mod with fmod=0 must be rejected");
    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Err(Model), got {err:?}"
    );
}

#[test]
fn cast_f32_to_i64_truncates() {
    let x = t_f32(&[2], vec![2.7, -2.7]);
    let attrs = vec![attr_i("to", 7)]; // ONNX code 7 == INT64
    let outputs = run_node("Cast", 14, attrs, vec![x], 1).expect("Cast F32 -> I64 is supported");
    assert_close(
        "cast_f32_to_i64",
        &outputs[0],
        &t_i64(&[2], vec![2, -2]),
        0.0,
        0.0,
    );
}

#[test]
fn cast_f32_to_bool_nonzero_true() {
    let x = t_f32(&[3], vec![0., -0.5, f32::NAN]);
    let attrs = vec![attr_i("to", 9)]; // ONNX code 9 == BOOL
    let outputs = run_node("Cast", 14, attrs, vec![x], 1).expect("Cast F32 -> Bool is supported");
    assert_close(
        "cast_f32_to_bool",
        &outputs[0],
        &t_bool(&[3], vec![false, true, true]),
        0.0,
        0.0,
    );
}

#[test]
fn clip_opset6_attributes() {
    let x = t_f32(&[3], vec![-1., 0.5, 2.]);
    let attrs = vec![attr_f("min", 0.0), attr_f("max", 1.0)];
    let outputs = run_node("Clip", 6, attrs, vec![x], 1).expect("Clip opset 6 is supported");
    assert_close(
        "clip_opset6",
        &outputs[0],
        &t_f32(&[3], vec![0., 0.5, 1.]),
        1e-6,
        1e-6,
    );
}

#[test]
fn broadcast_incompatible_is_shape_error() {
    let a = t_f32(&[2, 3], vec![0.; 6]);
    let b = t_f32(&[4], vec![0.; 4]);
    let err = run_node("Add", 14, vec![], vec![a, b], 1).expect_err("shapes do not broadcast");
    assert!(matches!(err, TurbonnxError::Shape(_)));
}
