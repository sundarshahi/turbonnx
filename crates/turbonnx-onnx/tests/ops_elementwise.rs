//! Elementwise arithmetic, activations, logic, Clip, Cast and Where node tests.

mod common;

use common::{
    assert_close, run_node, run_node_tests, t_bool, t_f32, t_f64, t_i8, t_i32, t_i64, t_u8,
};
use turbonnx_onnx::__private::onnx::AttributeProto;
use turbonnx_onnx::TurbonnxError;

/// The ops this file covers.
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
fn cast_f32_to_i8_u8_widens_through_i32() {
    // onnxruntime 1.32.0, F32 [300, -1.7, 3e9, -300, 127.9, NaN]:
    // -> INT8 [44, -1, -1, -44, 127, 0], -> UINT8 [44, 255, 255, 212, 127, 0].
    let vals = vec![300., -1.7, 3e9, -300., 127.9, f32::NAN];
    let x = t_f32(&[6], vals.clone());
    let outputs = run_node("Cast", 14, vec![attr_i("to", 3)], vec![x], 1)
        .expect("Cast F32 -> I8 is supported");
    assert_close(
        "cast_f32_to_i8",
        &outputs[0],
        &t_i8(&[6], vec![44, -1, -1, -44, 127, 0]),
        0.0,
        0.0,
    );

    let x = t_f32(&[6], vals);
    let outputs = run_node("Cast", 14, vec![attr_i("to", 2)], vec![x], 1)
        .expect("Cast F32 -> U8 is supported");
    assert_close(
        "cast_f32_to_u8",
        &outputs[0],
        &t_u8(&[6], vec![44, 255, 255, 212, 127, 0]),
        0.0,
        0.0,
    );
}

#[test]
fn cast_f64_to_i8_u8_i32_widens_through_i64() {
    // onnxruntime 1.32.0, F64 [300, -1.7, 3e9, 2147483648.0, -300, 127.9,
    // NaN]: F64's natural intermediate width is 64 bits, not 32, so these
    // differ from the F32 case above (e.g. 3e9 -> I8 is 0 here, not -1:
    // `3e9_f64 as i32` would saturate to i32::MAX before truncating,
    // `3e9_f64 as i64` does not).
    //
    // ORT's own Cast kernel is vectorized and applies that i64-intermediate
    // rule only to elements in a full SIMD lane ("bulk"); a scalar "tail"
    // element (the last `len % lane_width` of the array) instead saturates
    // through i32, same as the F32 case. On this oracle, the lane width for
    // F64 is 4, so a 7-element array's tail is its last 3 elements. 2^31
    // sits at index 3 here (the last bulk element) specifically so this
    // test pins the i64-intermediate rule turbonnx implements, not the
    // scalar tail's divergent saturation (which turbonnx does not follow —
    // see the comment on `cast_tensor` in cast.rs).
    let vals = vec![300., -1.7, 3e9, 2147483648.0, -300., 127.9, f64::NAN];
    let x = t_f64(&[7], vals.clone());
    let outputs = run_node("Cast", 14, vec![attr_i("to", 3)], vec![x], 1)
        .expect("Cast F64 -> I8 is supported");
    assert_close(
        "cast_f64_to_i8",
        &outputs[0],
        &t_i8(&[7], vec![44, -1, 0, 0, -44, 127, 0]),
        0.0,
        0.0,
    );

    let x = t_f64(&[7], vals.clone());
    let outputs = run_node("Cast", 14, vec![attr_i("to", 2)], vec![x], 1)
        .expect("Cast F64 -> U8 is supported");
    assert_close(
        "cast_f64_to_u8",
        &outputs[0],
        &t_u8(&[7], vec![44, 255, 0, 0, 212, 127, 0]),
        0.0,
        0.0,
    );

    // I32: the oracle wraps through i64 (-2147483648), it does not
    // saturate at i32::MAX as a direct `v as i32` would.
    let x = t_f64(&[7], vals);
    let outputs = run_node("Cast", 14, vec![attr_i("to", 6)], vec![x], 1)
        .expect("Cast F64 -> I32 is supported");
    assert_close(
        "cast_f64_to_i32",
        &outputs[0],
        &t_i32(&[7], vec![300, -1, -1294967296, -2147483648, -300, 127, 0]),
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

/// Opset 14 added int8 and int32 Relu.
#[test]
fn relu_runs_on_int8_and_int32_from_opset_14() {
    let y = run_node(
        "Relu",
        14,
        vec![],
        vec![common::t_i8(&[4], vec![-128, -1, 0, 127])],
        1,
    )
    .expect("int8 Relu");
    assert_close(
        "i8",
        &y[0],
        &common::t_i8(&[4], vec![0, 0, 0, 127]),
        0.0,
        0.0,
    );
    let y = run_node(
        "Relu",
        14,
        vec![],
        vec![common::t_i32(&[3], vec![i32::MIN, -7, 9])],
        1,
    )
    .expect("int32 Relu");
    assert_close("i32", &y[0], &common::t_i32(&[3], vec![0, 0, 9]), 0.0, 0.0);
    let err = run_node("Relu", 13, vec![], vec![common::t_i8(&[1], vec![1])], 1)
        .expect_err("int8 Relu needs opset 14");
    assert!(matches!(err, TurbonnxError::Type(_)), "{err:?}");
}
