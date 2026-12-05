//! Reductions, Softmax, normalization and TopK node tests.

mod common;

use common::{assert_close, run_node, run_node_tests, t_bool, t_f32, t_f64, t_i32, t_i64};
use turbonnx_onnx::onnx::AttributeProto;
use turbonnx_onnx::{DType, TurbonnxError};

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
fn reduce_max_nan_matches_ort_first_element_seeding() {
    // ORT's `ReduceAggregatorMax` seeds each reduced row with its own first
    // element and updates with `v > acc`, not a commutative `max`: a NaN
    // *first* element makes the whole row NaN (nothing ever compares
    // greater than NaN), while a NaN elsewhere is silently dropped.
    // Confirmed against the oracle (onnxruntime 1.32.0,
    // tools/.venv/bin/python -I): output [NaN, 2.0].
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
fn reduce_max_nan_multi_axis_seeds_on_the_true_first_element() {
    // ORT's NoTransposePrepareForReduce builds one flat projection over all
    // reduced axes together and seeds the accumulator with the single
    // element at reduced-indices-all-zero; it never re-seeds per axis. A
    // naive per-axis nested fold (reduce axis 2 first, then axis 0) instead
    // re-seeds at each axis, which mis-poisons the result when a NaN sits
    // at a *sub*-seed position that isn't the true first element.
    //
    // Oracle-confirmed (onnxruntime 1.32.0, tools/.venv/bin/python -I),
    // ReduceMax over axes {0,2} of a [2,2,2] tensor, keepdims=0:
    //   NaN at [0,0,0] (the true first element) -> [NaN, 8.0]
    //   NaN at [1,0,0] (not the true first element) -> [4.0, 8.0]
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
        &t_f32(&[2], vec![4., 8.]),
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
    // (onnxruntime 1.32.0, arm64, epsilon 1e-5).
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
        0.0,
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
        0.0,
    );
}
