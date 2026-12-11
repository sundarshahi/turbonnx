//! Shape and indexing node tests.

mod common;

use common::{
    assert_close, run_node, run_node_tests, run_node_with_inits, t_bool, t_f32, t_f64, t_i64,
};
use turbonnx_onnx::__private::onnx::AttributeProto;
use turbonnx_onnx::{Tensor, TurbonnxError};

/// The ops this file covers.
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
    "Dropout",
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

fn attr_s(name: &str, value: &str) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        s: value.as_bytes().to_vec(),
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
fn reshape_allowzero_ignored_below_opset14() {
    // ORT gates `allowzero` to opset >= 14 (like Squeeze/Unsqueeze/Split's
    // own explicit opset gates); below that it must behave as allowzero=0,
    // so a 0 dim copies the input dim instead of literally sizing to zero.
    let x = t_f32(&[2, 3], vec![1., 2., 3., 4., 5., 6.]);
    let shape = t_i64(&[2], vec![0, 3]);
    let outputs = run_node(
        "Reshape",
        13,
        vec![attr_i("allowzero", 1)],
        vec![x, shape],
        1,
    )
    .expect("Reshape at opset 13 ignores allowzero");
    assert_eq!(outputs[0].shape(), &[2, 3]);
}

#[test]
fn shape_start_end_ignored_below_opset15() {
    // ORT gates Shape's `start`/`end` attributes to opset >= 15; below that
    // they must be ignored (the identity slice over the whole rank), like
    // the already-gated Squeeze/Unsqueeze/Split attributes.
    let x = t_f32(&[2, 3, 4], vec![0.; 24]);
    let outputs = run_node("Shape", 13, vec![attr_i("start", 1)], vec![x.clone()], 1)
        .expect("Shape at opset 13 ignores start/end");
    assert_close(
        "shape_start_ignored_opset13",
        &outputs[0],
        &t_i64(&[3], vec![2, 3, 4]),
        0.0,
        0.0,
    );

    let outputs = run_node("Shape", 15, vec![attr_i("start", 1)], vec![x], 1)
        .expect("Shape at opset 15 honors start");
    assert_close(
        "shape_start_honored_opset15",
        &outputs[0],
        &t_i64(&[2], vec![3, 4]),
        0.0,
        0.0,
    );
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

#[test]
fn scatter_nd_bool_add_is_or_mul_is_and() {
    // ORT's `scatter_nd.cc` specializes `Func_Add_ND<bool>` as `a |= b` and
    // `Func_Mul_ND<bool>` as `a &= b`. Confirmed against the oracle
    // (onnxruntime 1.32.0, tools/.venv/bin/python -I): data
    // [T,F,T,F] with indices [[1],[2]] and updates [T,F] gives
    // add -> [T,T,T,F], mul -> [T,F,F,F].
    let data = t_bool(&[4], vec![true, false, true, false]);
    let indices = t_i64(&[2, 1], vec![1, 2]);
    let updates = t_bool(&[2], vec![true, false]);

    let outputs = run_node(
        "ScatterND",
        16,
        vec![attr_s("reduction", "add")],
        vec![data.clone(), indices.clone(), updates.clone()],
        1,
    )
    .expect("ScatterND reduction=add on Bool is supported");
    assert_close(
        "scatter_nd_bool_add",
        &outputs[0],
        &t_bool(&[4], vec![true, true, true, false]),
        0.0,
        0.0,
    );

    let outputs = run_node(
        "ScatterND",
        16,
        vec![attr_s("reduction", "mul")],
        vec![data, indices, updates],
        1,
    )
    .expect("ScatterND reduction=mul on Bool is supported");
    assert_close(
        "scatter_nd_bool_mul",
        &outputs[0],
        &t_bool(&[4], vec![true, false, false, false]),
        0.0,
        0.0,
    );
}

#[test]
fn scatter_nd_bool_max_min_still_rejected() {
    // ORT's `Func_Max_ND<bool>`/`Func_Min_ND<bool>` stay `ORT_NOT_IMPLEMENTED`
    // -- only add/mul gain Bool support.
    let data = t_bool(&[4], vec![true, false, true, false]);
    let indices = t_i64(&[2, 1], vec![1, 2]);
    let updates = t_bool(&[2], vec![true, false]);
    for reduction in ["max", "min"] {
        let err = run_node(
            "ScatterND",
            18,
            vec![attr_s("reduction", reduction)],
            vec![data.clone(), indices.clone(), updates.clone()],
            1,
        )
        .expect_err("ScatterND max/min on Bool must be rejected");
        assert!(
            matches!(err, TurbonnxError::Type(_)),
            "expected Err(Type), got {err:?}"
        );
    }
}

#[test]
fn concat_with_no_inputs_is_err() {
    let err = run_node("Concat", 13, vec![attr_i("axis", 0)], vec![], 1)
        .expect_err("Concat needs at least one input");
    assert!(matches!(err, TurbonnxError::Model(_)), "{err:?}");
}

/// Small models that ask for terabyte outputs are refused by the
/// per-tensor byte cap in milliseconds, before anything is allocated.
#[test]
fn model_sized_outputs_are_refused_by_the_byte_cap() {
    const M: usize = 1 << 20;
    let big = vec![M as i64, M as i64];
    let col = t_f32(&[M, 1], vec![1.0; M]);
    let row = t_f32(&[1, M], vec![1.0; M]);
    let cases: Vec<(&str, Vec<AttributeProto>, Vec<turbonnx_onnx::Tensor>)> = vec![
        ("ConstantOfShape", vec![], vec![t_i64(&[2], big.clone())]),
        (
            "Expand",
            vec![],
            vec![t_f32(&[1], vec![1.0]), t_i64(&[2], big.clone())],
        ),
        (
            "Tile",
            vec![],
            vec![t_f32(&[1, 1], vec![1.0]), t_i64(&[2], big.clone())],
        ),
        (
            "Range",
            vec![],
            vec![
                t_f32(&[], vec![0.0]),
                t_f32(&[], vec![1e12]),
                t_f32(&[], vec![1.0]),
            ],
        ),
        (
            "Range",
            vec![],
            vec![
                t_i64(&[], vec![0]),
                t_i64(&[], vec![1 << 40]),
                t_i64(&[], vec![1]),
            ],
        ),
        ("MatMul", vec![], vec![col.clone(), row.clone()]),
        ("Gemm", vec![], vec![col.clone(), row.clone()]),
        ("Add", vec![], vec![col.clone(), row.clone()]),
        (
            "Where",
            vec![],
            vec![t_bool(&[M, 1], vec![true; M]), row, t_f32(&[1], vec![0.0])],
        ),
    ];
    for (op, attrs, inputs) in cases {
        let start = std::time::Instant::now();
        let err = run_node(op, 13, attrs, inputs, 1).expect_err(op);
        assert!(
            matches!(
                &err,
                TurbonnxError::Budget {
                    kind: turbonnx_onnx::BudgetKind::Tensor,
                    ..
                }
            ) && err.to_string().contains("TURBONNX_MAX_TENSOR_BYTES"),
            "{op}: {err:?}"
        );
        assert!(
            start.elapsed().as_secs() < 2,
            "{op} took {:?}",
            start.elapsed()
        );
    }
}

// ---------------------------------------------------------------------------
// Slice before opset 10: `starts`, `ends` and `axes` are attributes, with
// opset 10's clamping. Expected values: onnxruntime 1.32.0.

/// `[3, 4]` holding 0..12.
fn grid() -> Tensor {
    t_f32(&[3, 4], (0..12).map(|v| v as f32).collect())
}

fn slice9(attrs: Vec<AttributeProto>) -> turbonnx_onnx::Result<Tensor> {
    run_node("Slice", 9, attrs, vec![grid()], 1).map(|mut o| o.remove(0))
}

#[test]
fn slice_opset9_attributes_match_ort() {
    let cases: Vec<(&str, Vec<AttributeProto>, Tensor)> = vec![
        (
            "default axes, two of them",
            vec![
                attr_ints("starts", vec![0, 1]),
                attr_ints("ends", vec![2, 3]),
            ],
            t_f32(&[2, 2], vec![1., 2., 5., 6.]),
        ),
        (
            "negative start and end",
            vec![
                attr_ints("starts", vec![-2]),
                attr_ints("ends", vec![-1]),
                attr_ints("axes", vec![1]),
            ],
            t_f32(&[3, 1], vec![2., 6., 10.]),
        ),
        (
            "negative axis",
            vec![
                attr_ints("starts", vec![1]),
                attr_ints("ends", vec![3]),
                attr_ints("axes", vec![-1]),
            ],
            t_f32(&[3, 2], vec![1., 2., 5., 6., 9., 10.]),
        ),
        (
            "clamped, INT64_MAX end",
            vec![
                attr_ints("starts", vec![-100, 1]),
                attr_ints("ends", vec![1000, i64::MAX]),
                attr_ints("axes", vec![0, 1]),
            ],
            t_f32(&[3, 3], vec![1., 2., 3., 5., 6., 7., 9., 10., 11.]),
        ),
        (
            "axes out of order",
            vec![
                attr_ints("starts", vec![1, 2]),
                attr_ints("ends", vec![4, 3]),
                attr_ints("axes", vec![1, 0]),
            ],
            t_f32(&[1, 3], vec![9., 10., 11.]),
        ),
        (
            "start past end",
            vec![
                attr_ints("starts", vec![2]),
                attr_ints("ends", vec![1]),
                attr_ints("axes", vec![0]),
            ],
            t_f32(&[0, 4], vec![]),
        ),
    ];
    for (label, attrs, want) in cases {
        let got = slice9(attrs).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_close(label, &got, &want, 0.0, 0.0);
    }
}

/// Opset 1, the first Slice, reads the same attributes; INT32_MAX ends a range.
#[test]
fn slice_opset1_int32_max_end() {
    let got = run_node(
        "Slice",
        1,
        vec![
            attr_ints("starts", vec![1]),
            attr_ints("ends", vec![i64::from(i32::MAX)]),
            attr_ints("axes", vec![0]),
        ],
        vec![grid()],
        1,
    )
    .unwrap();
    let want = t_f32(&[2, 4], (4..12).map(|v| v as f32).collect());
    assert_close("opset 1", &got[0], &want, 0.0, 0.0);
}

#[test]
fn slice_opset9_bad_attributes_are_errors() {
    let cases: Vec<(&str, Vec<AttributeProto>)> = vec![
        ("no starts", vec![attr_ints("ends", vec![2])]),
        ("no ends", vec![attr_ints("starts", vec![0])]),
        (
            "lengths differ",
            vec![attr_ints("starts", vec![0, 0]), attr_ints("ends", vec![2])],
        ),
        (
            "duplicate axes",
            vec![
                attr_ints("starts", vec![0, 0]),
                attr_ints("ends", vec![2, 2]),
                attr_ints("axes", vec![1, 1]),
            ],
        ),
        (
            "axis out of range",
            vec![
                attr_ints("starts", vec![0]),
                attr_ints("ends", vec![2]),
                attr_ints("axes", vec![2]),
            ],
        ),
    ];
    for (label, attrs) in cases {
        assert!(slice9(attrs).is_err(), "{label}");
    }
}

// ---------------------------------------------------------------------------
// Dropout at inference: Y is X. The mask, when a node reads it, is what
// onnxruntime 1.32.0 writes: zeros of X's type at opsets 7-9, false at 10
// and 11, true from 12. ORT has no Dropout kernel below opset 7: the
// opset-6 zeros are extrapolated from 7-9, not checked against ORT.

fn x23() -> Tensor {
    t_f32(&[2, 3], vec![0., 1., 2., 3., 4., 5.])
}

#[test]
fn dropout_is_identity_with_and_without_mask() {
    for opset in [6, 7, 10, 12, 13, 22] {
        let y = run_node("Dropout", opset, vec![], vec![x23()], 1).unwrap();
        assert_close(&format!("opset {opset} Y"), &y[0], &x23(), 0.0, 0.0);

        let out = run_node("Dropout", opset, vec![], vec![x23()], 2).unwrap();
        assert_close(
            &format!("opset {opset} Y, mask read"),
            &out[0],
            &x23(),
            0.0,
            0.0,
        );
        let mask = match opset {
            ..10 => t_f32(&[2, 3], vec![0.0; 6]),
            10 | 11 => t_bool(&[2, 3], vec![false; 6]),
            _ => t_bool(&[2, 3], vec![true; 6]),
        };
        assert_close(&format!("opset {opset} mask"), &out[1], &mask, 0.0, 0.0);
    }
}

/// `ratio` is ignored at inference, and `training_mode` false too.
#[test]
fn dropout_ratio_and_training_false_are_identity() {
    let inputs = vec![x23(), t_f32(&[], vec![0.5]), t_bool(&[], vec![false])];
    for inits in [&[][..], &[1, 2]] {
        let out = run_node_with_inits("Dropout", 13, vec![], inputs.clone(), 2, inits).unwrap();
        assert_close("Y", &out[0], &x23(), 0.0, 0.0);
        assert_close("mask", &out[1], &t_bool(&[2, 3], vec![true; 6]), 0.0, 0.0);
    }
    // ratio 0 drops nothing even in training, as ORT.
    let inputs = vec![x23(), t_f64(&[], vec![0.0]), t_bool(&[], vec![true])];
    let out = run_node_with_inits("Dropout", 13, vec![], inputs, 1, &[1, 2]).unwrap();
    assert_close("training, ratio 0", &out[0], &x23(), 0.0, 0.0);
}

/// Training mode drops at random: refused, fed or constant, never a silent identity.
#[test]
fn dropout_training_mode_is_unsupported() {
    let with_ratio = vec![x23(), t_f32(&[], vec![0.5]), t_bool(&[], vec![true])];
    for (label, inputs, inits) in [
        ("constant", with_ratio.clone(), &[1, 2][..]),
        ("fed", with_ratio, &[][..]),
    ] {
        for n_out in [1, 2] {
            let got = run_node_with_inits("Dropout", 13, vec![], inputs.clone(), n_out, inits);
            assert!(
                matches!(got, Err(TurbonnxError::Unsupported { .. })),
                "{label}, {n_out} outputs: {got:?}"
            );
        }
    }
}

/// A `ratio` input outside [0, 1), or not one value, is an error, fed or
/// constant: stricter than ORT's default session, which removes the node
/// before checking; matches ORT with optimisations off (`GetRatioOrDefault`).
/// turbonnx gives one result with its optimiser on and off. The `ratio`
/// attribute of opsets 7-11 is not checked by ORT, and runs here too.
#[test]
fn dropout_ratio_outside_0_1_is_an_error() {
    for ratio in [
        t_f32(&[], vec![1.0]),
        t_f32(&[], vec![-0.1]),
        t_f32(&[2], vec![0.1, 0.2]),
    ] {
        for inits in [&[][..], &[1]] {
            for n_out in [1, 2] {
                let inputs = vec![x23(), ratio.clone()];
                let got = run_node_with_inits("Dropout", 13, vec![], inputs, n_out, inits);
                assert!(
                    got.is_err(),
                    "ratio {ratio:?}, inits {inits:?}, {n_out} outputs: {got:?}"
                );
            }
        }
    }
    let ratio = |r: f32| AttributeProto {
        name: "ratio".to_string(),
        f: r,
        ..Default::default()
    };
    for opset in [7, 10] {
        for r in [1.0, -0.1] {
            let y = run_node("Dropout", opset, vec![ratio(r)], vec![x23()], 1).unwrap();
            assert_close(&format!("opset {opset} ratio {r}"), &y[0], &x23(), 0.0, 0.0);
        }
    }
}
