//! Reductions, Softmax, normalization and TopK node tests.

mod common;

use common::{assert_close, run_node, run_node_tests, t_bool, t_f32, t_f64, t_i32, t_i64};
use turbonnx_onnx::onnx::AttributeProto;
use turbonnx_onnx::{DType, TurbonnxError};

/// The ops this file covers.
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
fn topk_k_equal_axis_length_is_a_full_sort() {
    // k == the axis dimension is a degenerate but legal TopK: every
    // element comes back, just sorted. Oracle-confirmed (onnxruntime
    // 1.32.0, tools/.venv/bin/python -I) for both largest=1 and
    // largest=0.
    let x = t_f32(&[2, 3], vec![3., 1., 2., 5., 4., 6.]);
    let k = t_i64(&[1], vec![3]);

    let outputs = run_node(
        "TopK",
        11,
        vec![attr_i("largest", 1)],
        vec![x.clone(), k.clone()],
        2,
    )
    .expect("TopK with k == axis length is supported");
    assert_close(
        "topk_full_sort_largest",
        &outputs[0],
        &t_f32(&[2, 3], vec![3., 2., 1., 6., 5., 4.]),
        0.0,
        0.0,
    );
    assert_close(
        "topk_full_sort_largest_indices",
        &outputs[1],
        &t_i64(&[2, 3], vec![0, 2, 1, 2, 0, 1]),
        0.0,
        0.0,
    );

    let outputs = run_node("TopK", 11, vec![attr_i("largest", 0)], vec![x, k], 2)
        .expect("TopK with k == axis length is supported");
    assert_close(
        "topk_full_sort_smallest",
        &outputs[0],
        &t_f32(&[2, 3], vec![1., 2., 3., 4., 5., 6.]),
        0.0,
        0.0,
    );
    assert_close(
        "topk_full_sort_smallest_indices",
        &outputs[1],
        &t_i64(&[2, 3], vec![1, 2, 0, 1, 0, 2]),
        0.0,
        0.0,
    );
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
fn reduce_max_nan_propagates_on_the_last_axis_and_reduce_all() {
    // A NaN anywhere in a group makes it NaN. ORT 1.32.0 agrees on
    // reduce-all and on `[2,3,4]` over axis 2 (`[[3,7,nan],[15,nan,23]]`
    // with NaN at [0,2,0] and [1,1,2]) but gives `[nan, 2]` for this
    // `[2,3]` over axis 1: turbonnx returns NaN on every path.
    let nan = f32::NAN;
    let x = t_f32(&[2, 3], vec![nan, 1., 2., 1., nan, 2.]);
    let outputs = run_node(
        "ReduceMax",
        18,
        vec![attr_i("keepdims", 0)],
        vec![x.clone(), t_i64(&[1], vec![1])],
        1,
    )
    .expect("ReduceMax on F32 is supported");
    assert_close(
        "last axis",
        &outputs[0],
        &t_f32(&[2], vec![nan, nan]),
        0.0,
        0.0,
    );

    let mut v: Vec<f32> = (0..24).map(|i| i as f32).collect();
    v[8] = nan; // [0, 2, 0]
    v[18] = nan; // [1, 1, 2]
    let x4 = t_f32(&[2, 3, 4], v);
    let outputs = run_node(
        "ReduceMax",
        18,
        vec![attr_i("keepdims", 0)],
        vec![x4.clone(), t_i64(&[1], vec![2])],
        1,
    )
    .expect("ReduceMax on F32 is supported");
    assert_close(
        "last axis, ORT 1.32.0 values",
        &outputs[0],
        &t_f32(&[2, 3], vec![3., 7., nan, 15., nan, 23.]),
        0.0,
        0.0,
    );

    for input in [x, x4] {
        let outputs = run_node("ReduceMax", 18, vec![attr_i("keepdims", 0)], vec![input], 1)
            .expect("ReduceMax on F32 is supported");
        assert_close("reduce all", &outputs[0], &t_f32(&[], vec![nan]), 0.0, 0.0);
    }
}

#[test]
fn layer_norm_mean_and_inv_std_dev_are_always_f32() {
    // ORT's `layer_norm.cc` registers `U` (Mean/InvStdDev's type) as
    // `float` only, for every registered `T` (float/double/float16/
    // bfloat16) -- so these optional outputs stay F32 even when X is F64.
    // Oracle-confirmed (onnxruntime 1.32.0, tools/.venv/bin/python -I):
    // X=f64 still gives mean/istd dtype float32.
    let x = t_f64(&[2, 3], vec![1., 2., 3., 4., 5., 6.]);
    let scale = t_f64(&[3], vec![1., 1., 1.]);
    let bias = t_f64(&[3], vec![0., 0., 0.]);
    let outputs = run_node(
        "LayerNormalization",
        17,
        vec![attr_i("stash_type", 1)],
        vec![x, scale, bias],
        3,
    )
    .expect("LayerNormalization on F64 is supported");
    assert_eq!(outputs[0].dtype(), DType::F64, "Y keeps X's dtype");
    assert_eq!(outputs[1].dtype(), DType::F32, "Mean is always F32");
    assert_eq!(outputs[2].dtype(), DType::F32, "InvStdDev is always F32");
    assert_close(
        "layer_norm_f64_mean",
        &outputs[1],
        &t_f32(&[2, 1], vec![2., 5.]),
        1e-5,
        1e-5,
    );
}

#[test]
fn reduce_max_nan_multi_axis_propagates_from_any_position() {
    // ReduceMax over axes {0,2} of a [2,2,2] tensor, keepdims=0: a NaN in
    // a group makes it NaN wherever it sits. ORT 1.32.0 agrees when the
    // NaN is the group's first element ([0,0,0] -> [NaN, 8]) and drops it
    // otherwise ([1,0,0] -> [4, 8]); see `reduce_max_core`'s doc.
    let nan = f32::NAN;
    let axes = t_i64(&[2], vec![0, 2]);

    let x_true_first = t_f32(&[2, 2, 2], vec![nan, 2., 5., 6., 3., 4., 7., 8.]);
    let outputs = run_node(
        "ReduceMax",
        18,
        vec![attr_i("keepdims", 0)],
        vec![x_true_first, axes.clone()],
        1,
    )
    .expect("ReduceMax over two axes on F32 is supported");
    assert_close(
        "reduce_max_multi_axis_nan_at_true_first",
        &outputs[0],
        &t_f32(&[2], vec![nan, 8.]),
        0.0,
        0.0,
    );

    let x_not_first = t_f32(&[2, 2, 2], vec![1., 2., 5., 6., nan, 4., 7., 8.]);
    let outputs = run_node(
        "ReduceMax",
        18,
        vec![attr_i("keepdims", 0)],
        vec![x_not_first, axes],
        1,
    )
    .expect("ReduceMax over two axes on F32 is supported");
    assert_close(
        "reduce_max_multi_axis_nan_not_first",
        &outputs[0],
        &t_f32(&[2], vec![nan, 8.]),
        0.0,
        0.0,
    );
}

#[test]
fn reduce_max_scalar_input_is_identity_not_a_panic() {
    // A rank-0 (scalar) input with no axes given resolves to an *empty*
    // axes list (there is no axis to name), which is a real path into
    // `reduce_max_core`'s rewritten multi-axis fold: the reduced-group
    // view ends up with zero axes removed, i.e. the whole scalar itself.
    // Must return the scalar unchanged, never panic.
    let x = t_f32(&[], vec![7.]);
    let empty_axes = t_i64(&[0], vec![]);
    let outputs = run_node("ReduceMax", 18, vec![], vec![x, empty_axes], 1)
        .expect("ReduceMax on a scalar with no axes is supported");
    assert_close(
        "reduce_max_scalar_identity",
        &outputs[0],
        &t_f32(&[], vec![7.]),
        0.0,
        0.0,
    );
}

#[test]
fn reduce_sum_and_mean_on_integers_match_ort() {
    // ORT registers ReduceSum and ReduceMean for int32 and int64 too, and
    // its integer aggregators sum in double, then convert back saturating
    // (never wrapping) and truncating toward zero. RF-DETR sums an int64
    // mask this way. Oracle values (onnxruntime 1.32.0, arm64):
    //   ReduceSum  i64 [[1,0,1],[1,1,1]]                axes [1] -> [2, 3]
    //   ReduceSum  i64 [[4e9, 4e9, -5]]                 axes [1] -> [7999999995]
    //   ReduceSum  i32 [[i32::MAX, 1], [i32::MIN, -1]]  axes [1] -> [i32::MAX, i32::MIN]
    //   ReduceMean i32 [[-3, -4], [3, 4]]               axes [1] -> [-3, 3]
    //   ReduceMean i64 [[1, 2], [4, 7]] opset 13, axes attr [0] -> [[2, 4]]
    let axis_1 = || t_i64(&[1], vec![1]);
    let keep_0 = || vec![attr_i("keepdims", 0)];
    let cases = [
        (
            "ReduceSum",
            t_i64(&[2, 3], vec![1, 0, 1, 1, 1, 1]),
            t_i64(&[2], vec![2, 3]),
        ),
        (
            "ReduceSum",
            t_i64(&[1, 3], vec![4_000_000_000, 4_000_000_000, -5]),
            t_i64(&[1], vec![7_999_999_995]),
        ),
        (
            "ReduceSum",
            t_i32(&[2, 2], vec![i32::MAX, 1, i32::MIN, -1]),
            t_i32(&[2], vec![i32::MAX, i32::MIN]),
        ),
        (
            "ReduceMean",
            t_i32(&[2, 2], vec![-3, -4, 3, 4]),
            t_i32(&[2], vec![-3, 3]),
        ),
    ];
    for (op, x, want) in cases {
        let outputs =
            run_node(op, 18, keep_0(), vec![x, axis_1()], 1).expect("integer reduce is supported");
        assert_close(op, &outputs[0], &want, 0.0, 0.0);
    }

    let outputs = run_node(
        "ReduceMean",
        13,
        vec![attr_ints("axes", vec![0])],
        vec![t_i64(&[2, 2], vec![1, 2, 4, 7])],
        1,
    )
    .expect("ReduceMean opset 13 on I64 is supported");
    assert_close(
        "ReduceMean i64",
        &outputs[0],
        &t_i64(&[1, 2], vec![2, 4]),
        0.0,
        0.0,
    );
}

#[test]
fn layer_norm_matches_ort_bit_for_bit() {
    // ORT's arm64 LayerNormalization runs Welford's single pass in f32 and
    // contracts `M2 += delta * delta2` and `* scale + bias` into fused
    // multiply-adds. Summing in f64, or dropping either fused multiply-add,
    // changes 2-3 of these six outputs by an ulp. Oracle values
    // (onnxruntime 1.32.0, arm64, epsilon 1e-5). Baseline x86_64 has no fused
    // multiply-add in ORT's build or ours, so there both round each step and
    // land within an ulp of these.
    let atol = if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        0.0
    } else {
        1e-6
    };
    let x = t_f32(&[1, 6], vec![0.09, 3.6, -2.85, 3.59, -1.51, -0.61]);
    let scale = t_f32(&[6], vec![1.31, -0.36, 0.2, -1.89, 1.01, 0.15]);
    let bias = t_f32(&[6], vec![-0.34, 0.58, -0.39, -0.09, -0.73, -0.19]);
    let outputs = run_node("LayerNormalization", 17, vec![], vec![x, scale, bias], 3)
        .expect("LayerNormalization on F32 is supported");
    assert_close(
        "layer_norm_y",
        &outputs[0],
        &t_f32(
            &[1, 6],
            vec![
                -0.49833685,
                0.1057885,
                -0.6550897,
                -2.5718668,
                -1.5141861,
                -0.2511509,
            ],
        ),
        0.0,
        atol,
    );
    assert_close(
        "layer_norm_mean",
        &outputs[1],
        &t_f32(&[1, 1], vec![0.38500005]),
        0.0,
        0.0,
    );
    assert_close(
        "layer_norm_inv_std_dev",
        &outputs[2],
        &t_f32(&[1, 1], vec![0.40972134]),
        0.0,
        atol,
    );
}

/// ReduceMax on the integer types ORT registers: int32/int64 always,
/// int8/uint8 from opset 12. Exact.
#[test]
fn reduce_max_runs_on_integers() {
    let axes = || t_i64(&[1], vec![1]);
    let keep0 = || vec![attr_i("keepdims", 0)];
    let y = run_node(
        "ReduceMax",
        18,
        keep0(),
        vec![
            t_i64(&[2, 3], vec![i64::MIN, -1, 5, 7, i64::MAX, 0]),
            axes(),
        ],
        1,
    )
    .expect("i64");
    assert_close("i64", &y[0], &t_i64(&[2], vec![5, i64::MAX]), 0.0, 0.0);
    let y = run_node(
        "ReduceMax",
        18,
        keep0(),
        vec![t_i32(&[2, 2], vec![-3, -9, 4, 2]), axes()],
        1,
    )
    .expect("i32");
    assert_close("i32", &y[0], &t_i32(&[2], vec![-3, 4]), 0.0, 0.0);
    let y = run_node(
        "ReduceMax",
        18,
        keep0(),
        vec![common::t_i8(&[2, 2], vec![-128, -100, 3, 127]), axes()],
        1,
    )
    .expect("i8");
    assert_close("i8", &y[0], &common::t_i8(&[2], vec![-100, 127]), 0.0, 0.0);
    let y = run_node(
        "ReduceMax",
        18,
        keep0(),
        vec![common::t_u8(&[2, 2], vec![0, 255, 9, 8]), axes()],
        1,
    )
    .expect("u8");
    assert_close("u8", &y[0], &common::t_u8(&[2], vec![255, 9]), 0.0, 0.0);
    let err = run_node(
        "ReduceMax",
        11,
        keep0(),
        vec![common::t_u8(&[2], vec![1, 2])],
        1,
    )
    .expect_err("uint8 ReduceMax needs opset 12");
    assert!(matches!(err, TurbonnxError::Type(_)), "{err:?}");
}

/// Integer ReduceSum/ReduceMean as ORT 1.32.0 computes them: summed in
/// f64 (Kahan-compensated for int64), divided in f64 for the mean, then
/// converted back with saturation. Every expected value is ORT's.
#[test]
fn integer_sum_and_mean_match_ort() {
    let b: i64 = 1 << 61;
    let x = || t_i64(&[2, 4], vec![b + 1, b + 3, 1, 7, b + 5, -b + 9, 3, b + 511]);
    let run = |op: &str, x: turbonnx_onnx::Tensor, axes: Option<Vec<i64>>| {
        let mut inputs = vec![x];
        if let Some(a) = axes {
            inputs.push(t_i64(&[a.len()], a));
        }
        run_node(op, 18, vec![attr_i("keepdims", 0)], inputs, 1)
            .expect(op)
            .remove(0)
    };
    type Case = (&'static str, Option<Vec<i64>>, Vec<usize>, Vec<i64>);
    let cases: Vec<Case> = vec![
        ("ReduceSum", None, vec![], vec![6917529027641081856]),
        (
            "ReduceSum",
            Some(vec![1]),
            vec![2],
            vec![4611686018427387904, 2305843009213694464],
        ),
        (
            "ReduceSum",
            Some(vec![0]),
            vec![4],
            vec![4611686018427387904, 0, 4, 2305843009213694464],
        ),
        ("ReduceMean", None, vec![], vec![864691128455135232]),
        (
            "ReduceMean",
            Some(vec![1]),
            vec![2],
            vec![1152921504606846976, 576460752303423616],
        ),
        (
            "ReduceMean",
            Some(vec![0]),
            vec![4],
            vec![2305843009213693952, 0, 2, 1152921504606847232],
        ),
    ];
    for (op, axes, shape, want) in cases {
        let label = format!("{op} {axes:?}");
        assert_close(&label, &run(op, x(), axes), &t_i64(&shape, want), 0.0, 0.0);
    }
    // Kahan keeps the small terms next to 2^53.
    let k: i64 = 1 << 53;
    let x5 = t_i64(&[2, 5], vec![k, 1, 1, 1, 1, 1, 1, 1, 1, k]);
    assert_close(
        "kahan",
        &run("ReduceSum", x5, None),
        &t_i64(&[], vec![18014398509481992]),
        0.0,
        0.0,
    );
    // Saturates instead of wrapping.
    let over = t_i64(&[5], vec![b; 5]);
    assert_close(
        "saturate",
        &run("ReduceSum", over, None),
        &t_i64(&[], vec![i64::MAX]),
        0.0,
        0.0,
    );
    let x32 = || t_i32(&[3], vec![i32::MAX, i32::MAX, -5]);
    assert_close(
        "i32 sum",
        &run("ReduceSum", x32(), None),
        &t_i32(&[], vec![i32::MAX]),
        0.0,
        0.0,
    );
    assert_close(
        "i32 mean",
        &run("ReduceMean", x32(), None),
        &t_i32(&[], vec![1431655763]),
        0.0,
        0.0,
    );
    let m = run("ReduceMean", t_i64(&[3], vec![7, 8, -3]), None);
    assert_close("mean truncates", &m, &t_i64(&[], vec![4]), 0.0, 0.0);
}

/// int64 ReduceSum/ReduceMean past 2^53, one case per ORT path. Each group
/// holds 2^53 followed by small terms, so Kahan and plain f64 sums differ:
/// ORT's KR Sum, generic and reduce-all paths use Kahan; its KR Mean and
/// its RK/KRK/RKR fast paths (taken above a size threshold) do not.
/// Expected values are ORT 1.32.0's with default threads; the first nine
/// cases give the same answer single-threaded.
#[test]
fn int64_sum_and_mean_follow_ort_path_choice() {
    const K: i64 = 1 << 53;
    // A tensor of ones with 2^53 wherever `is_k(index)` holds.
    let x = |shape: &[usize], is_k: &dyn Fn(&[usize]) -> bool| {
        let n: usize = shape.iter().product();
        let data = (0..n)
            .map(|mut flat| {
                let mut idx = vec![0; shape.len()];
                for d in (0..shape.len()).rev() {
                    idx[d] = flat % shape[d];
                    flat /= shape[d];
                }
                if is_k(&idx) { K } else { 1 }
            })
            .collect();
        t_i64(shape, data)
    };
    let run = |op: &str, x: turbonnx_onnx::Tensor, axes: Option<&[i64]>| {
        let mut inputs = vec![x];
        if let Some(a) = axes {
            inputs.push(t_i64(&[a.len()], a.to_vec()));
        }
        run_node(op, 18, vec![attr_i("keepdims", 0)], inputs, 1)
            .expect(op)
            .remove(0)
    };
    let kr = |i: &[usize]| (i[0] == 0 && i[1] == 0) || (i[0] == 1 && i[1] == 2);
    let first_row = |i: &[usize]| i[0] == 0;
    let krk = |i: &[usize]| i[1] == 0;
    let rkr = |i: &[usize]| i[0] == 0 && i[2] == 0;
    let generic = |i: &[usize]| i[1] == 0 && i[3] == 0;
    let corner = |i: &[usize]| i.iter().all(|&v| v == 0);
    type Case<'a> = (
        &'a str,
        Vec<usize>,
        Option<&'a [i64]>,
        &'a dyn Fn(&[usize]) -> bool,
        Vec<i64>,
        Vec<i64>,
    );
    let cases: Vec<Case> = vec![
        (
            "KR",
            vec![2, 3],
            Some(&[1]),
            &kr,
            vec![K + 2; 2],
            vec![3002399751580330, 3002399751580331],
        ),
        (
            "RK small: generic",
            vec![3, 2],
            Some(&[0]),
            &first_row,
            vec![K + 2; 2],
            vec![3002399751580331; 2],
        ),
        (
            "RK large: fast",
            vec![12000, 1],
            Some(&[0]),
            &first_row,
            vec![K],
            vec![750599937895],
        ),
        (
            "KRK k=1: generic",
            vec![1, 3, 2],
            Some(&[1]),
            &krk,
            vec![K + 2; 2],
            vec![3002399751580331; 2],
        ),
        (
            "KRK k=64: fast",
            vec![64, 3, 2],
            Some(&[1]),
            &krk,
            vec![K; 128],
            vec![3002399751580330; 128],
        ),
        (
            "RKR k=1: generic",
            vec![3, 1, 2],
            Some(&[0, 2]),
            &rkr,
            vec![K + 4],
            vec![1501199875790166],
        ),
        (
            "RKR k=64: fast",
            vec![3, 64, 2],
            Some(&[0, 2]),
            &rkr,
            vec![K; 64],
            vec![1501199875790165; 64],
        ),
        (
            "reduce-all",
            vec![2, 3],
            None,
            &corner,
            vec![K + 4],
            vec![1501199875790166],
        ),
        (
            "generic KRKR",
            vec![2, 2, 2, 2],
            Some(&[1, 3]),
            &generic,
            vec![K + 4; 4],
            vec![2251799813685249; 4],
        ),
        // The thresholds at ORT's default-thread degree of parallelism (20):
        // KRK/RKR go fast from a kept size of 20, RK above 16*20 reduced
        // rows and 256*20 for the larger side. Single-threaded ORT takes
        // the fast path for all six.
        (
            "KRK k=19: generic",
            vec![19, 3, 2],
            Some(&[1]),
            &krk,
            vec![K + 2; 38],
            vec![3002399751580331; 38],
        ),
        (
            "KRK k=20: fast",
            vec![20, 3, 2],
            Some(&[1]),
            &krk,
            vec![K; 40],
            vec![3002399751580330; 40],
        ),
        (
            "RKR k=19: generic",
            vec![3, 19, 2],
            Some(&[0, 2]),
            &rkr,
            vec![K + 4; 19],
            vec![1501199875790166; 19],
        ),
        (
            "RKR k=20: fast",
            vec![3, 20, 2],
            Some(&[0, 2]),
            &rkr,
            vec![K; 20],
            vec![1501199875790165; 20],
        ),
        (
            "RK 5120 rows: generic",
            vec![5120, 1],
            Some(&[0]),
            &first_row,
            vec![K + 5120],
            vec![1759218604442],
        ),
        (
            "RK 5121 rows: fast",
            vec![5121, 1],
            Some(&[0]),
            &first_row,
            vec![K],
            vec![1758875074153],
        ),
    ];
    for (name, shape, axes, is_k, sum, mean) in cases {
        for (op, want) in [("ReduceSum", sum), ("ReduceMean", mean)] {
            let got = run(op, x(&shape, is_k), axes);
            let out_shape: Vec<usize> = (0..shape.len())
                .filter(|&d| axes.is_some_and(|a| !a.contains(&(d as i64))))
                .map(|d| shape[d])
                .collect();
            let label = format!("{name} {op}");
            assert_close(&label, &got, &t_i64(&out_shape, want), 0.0, 0.0);
        }
    }
}

#[test]
fn layer_norm_with_an_empty_normalized_shape_is_err() {
    let err = run_node(
        "LayerNormalization",
        17,
        vec![attr_i("axis", -1)],
        vec![t_f32(&[2, 0], vec![]), t_f32(&[0], vec![])],
        1,
    )
    .expect_err("ORT: Size of X.shape[axis:] must be at least 1");
    assert!(
        matches!(&err, TurbonnxError::Shape(m) if m.contains("must be at least 1")),
        "{err:?}"
    );
}

/// Scale and bias that broadcast to the normalized shape. Expected values
/// are ORT 1.32.0's (epsilon 1e-5).
#[test]
fn layer_norm_broadcasts_scale_and_bias() {
    let x = || t_f32(&[2, 3], vec![1., 2., 4., -1., 0.5, 3.]);
    let ln = |inputs: Vec<turbonnx_onnx::Tensor>, axis: i64| {
        run_node(
            "LayerNormalization",
            17,
            vec![attr_i("axis", axis)],
            inputs,
            1,
        )
        .expect("LayerNormalization")
        .remove(0)
    };
    let cases = [
        (
            t_f32(&[1], vec![1.5]),
            t_f32(&[1], vec![0.25]),
            vec![
                -1.353562355,
                -0.150890574,
                2.254452943,
                -1.416748643,
                -0.053045206,
                2.219793797,
            ],
        ),
        (
            t_f32(&[1], vec![1.5]),
            t_f32(&[3], vec![0.25, -1., 2.]),
            vec![
                -1.353562355,
                -1.400890589,
                4.004452705,
                -1.416748643,
                -1.303045154,
                3.969793797,
            ],
        ),
        (
            t_f32(&[3], vec![1.5, 2., -1.]),
            t_f32(&[1], vec![0.5]),
            vec![
                -1.103562355,
                -0.034520764,
                -0.836301923,
                -1.166748643,
                0.095939726,
                -0.813195884,
            ],
        ),
    ];
    for (i, (s, b, want)) in cases.into_iter().enumerate() {
        let want: Vec<f32> = want.into_iter().map(|v| v as f32).collect();
        assert_close(
            &format!("case {i}"),
            &ln(vec![x(), s, b], -1),
            &t_f32(&[2, 3], want),
            1e-6,
            1e-6,
        );
    }
    let x3 = t_f32(&[2, 2, 3], (0..12).map(|i| i as f32 * 0.7 - 2.).collect());
    let y = ln(
        vec![
            x3,
            t_f32(&[1, 3], vec![1.5, 2., -1.]),
            t_f32(&[3], vec![0.5, 0., 1.]),
        ],
        1,
    );
    let want: [f64; 12] = [
        -1.695767522,
        -1.756613851,
        1.292768955,
        0.939153433,
        1.756613970,
        -0.463845015,
        -1.695767641,
        -1.756613731,
        1.292768955,
        0.939153314,
        1.756614208,
        -0.463844955,
    ];
    assert_close(
        "3-D axis 1",
        &y,
        &t_f32(&[2, 2, 3], want.iter().map(|&v| v as f32).collect()),
        1e-6,
        1e-6,
    );
}
