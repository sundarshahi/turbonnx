//! DynamicQuantizeLinear, MatMulInteger and ConvInteger tests. Every
//! expected value described as an "ORT 1.32.0" value comes from running the
//! same one-node model through onnxruntime 1.32.0's CPU execution provider
//! on arm64.

mod common;

use common::{
    assert_close, run_node, run_node_tests, run_node_with_inits, t_f32, t_i8, t_i32, t_u8,
};
use turbonnx_onnx::__private::onnx::{AttributeProto, NodeProto};
use turbonnx_onnx::__private::ops;
use turbonnx_onnx::{Tensor, TurbonnxError};

const OPS: &[&str] = &["DynamicQuantizeLinear", "MatMulInteger", "ConvInteger"];

#[test]
fn node_tests_pass() {
    let summary = run_node_tests(Some(OPS));
    println!(
        "quant family: active {}, passed {}, known-gap {}, inactive {}, blocked {}",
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

fn attr_s(name: &str, value: &str) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        s: value.as_bytes().to_vec(),
        ..Default::default()
    }
}

fn attr_ints(name: &str, values: Vec<i64>) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        ints: values,
        ..Default::default()
    }
}

/// Runs one node through `ops::run_op`, so an absent optional input
/// (`None`, an empty name in the node) can sit between present ones.
fn run_op(
    op: &str,
    opset: i64,
    attrs: Vec<AttributeProto>,
    inputs: &[Option<&Tensor>],
) -> turbonnx_onnx::Result<Tensor> {
    let proto = NodeProto {
        input: inputs
            .iter()
            .enumerate()
            .map(|(i, t)| {
                if t.is_some() {
                    format!("in{i}")
                } else {
                    String::new()
                }
            })
            .collect(),
        output: vec!["out0".to_string()],
        op_type: op.to_string(),
        attribute: attrs,
        ..Default::default()
    };
    let node = ops::Node::new(op, opset, &proto);
    let out = ops::run_op(
        &node,
        inputs
            .iter()
            .map(|t| t.map(std::borrow::Cow::Borrowed))
            .collect(),
    )?;
    Ok(out.into_iter().next().expect("one output"))
}

fn check_i32(label: &str, got: &Tensor, shape: &[usize], want: Vec<i32>) {
    assert_close(label, got, &t_i32(shape, want), 0.0, 0.0);
}

fn assert_shape_err(label: &str, r: turbonnx_onnx::Result<Tensor>) {
    assert!(
        matches!(r, Err(TurbonnxError::Shape(_))),
        "{label}: expected Err(Shape), got {r:?}"
    );
}

fn assert_type_err(label: &str, r: turbonnx_onnx::Result<Tensor>) {
    assert!(
        matches!(r, Err(TurbonnxError::Type(_))),
        "{label}: expected Err(Type), got {r:?}"
    );
}

// ---------------------------------------------------------------------------
// DynamicQuantizeLinear

/// Runs DynamicQuantizeLinear on a 1-D `x` through a session and returns
/// `(y, scale, zero_point)`, checking each output's dtype and shape.
fn dql(x: &[f32]) -> (Vec<u8>, f32, u8) {
    let n = x.len();
    let out = run_node(
        "DynamicQuantizeLinear",
        11,
        vec![],
        vec![t_f32(&[n], x.to_vec())],
        3,
    )
    .expect("DynamicQuantizeLinear");
    let (Tensor::U8(y), Tensor::F32(scale), Tensor::U8(zp)) = (&out[0], &out[1], &out[2]) else {
        panic!("dtypes: got {out:?}");
    };
    assert_eq!(y.shape(), &[n]);
    assert_eq!(scale.shape(), &[] as &[usize]);
    assert_eq!(zp.shape(), &[] as &[usize]);
    let first = |a: &ndarray::ArrayD<f32>| *a.iter().next().expect("scalar");
    (
        y.iter().copied().collect(),
        first(scale),
        *zp.iter().next().expect("scalar"),
    )
}

/// Checks `dql(x)` against ORT 1.32.0's `y`, scale bits and zero point.
fn assert_dql(x: &[f32], y: &[u8], scale_bits: u32, zp: u8) {
    let (got_y, got_scale, got_zp) = dql(x);
    assert_eq!(got_y, y, "y for x = {x:?}");
    assert_eq!(
        got_scale.to_bits(),
        scale_bits,
        "scale for x = {x:?}: got {got_scale}"
    );
    assert_eq!(got_zp, zp, "zero point for x = {x:?}");
}

const ONE: u32 = 0x3f80_0000;
const INF: u32 = 0x7f80_0000;

/// `[0, 0.5, 1.5, 2.5, 255]` spans `[0, 255]`, so scale 1 and zero point 0;
/// the quantized values round half to even. `[-1, 1]`: scale = 2/255, and
/// `-min / scale` is 127.49999 in f32, so ORT 1.32.0's zero point is 127 and
/// 1.0 lands on 254.
#[test]
fn dynamic_quantize_round_half_even_and_saturate() {
    assert_dql(&[0.0, 0.5, 1.5, 2.5, 255.0], &[0, 0, 2, 2, 255], ONE, 0);
    assert_dql(&[-1.0, 1.0], &[0, 254], 0x3c00_8081, 127);
    assert_dql(
        &[0.0, 255.0, 0.5, 1.5, 2.5, 3.5, -0.0],
        &[0, 255, 0, 2, 2, 4, 0],
        ONE,
        0,
    );
}

/// The range always includes 0: an all-zero (or empty) input has
/// `max == min`, which ORT 1.32.0 maps to scale 1 (not 0) and zero point 0;
/// an all-negative input puts the zero point at 255.
#[test]
fn dynamic_quantize_all_zero_empty_and_all_negative() {
    assert_dql(&[0.0, 0.0, 0.0, 0.0], &[0, 0, 0, 0], ONE, 0);
    assert_dql(&[], &[], ONE, 0);
    assert_dql(&[-1.0, -2.0, -3.0], &[170, 85, 0], 0x3c40_c0c1, 255);
}

/// ORT 1.32.0's min/max pass (MLAS on arm64) runs NEON lanes over the
/// first `len - len % 4` elements, where a NaN sticks, then a scalar
/// `std::min`/`std::max` tail, where a NaN is skipped. A NaN in the lanes
/// makes the scale NaN, the zero point 255 and every `y` 0; a NaN in the
/// tail only quantizes to 0 itself.
#[test]
fn dynamic_quantize_nan_in_lanes_or_tail() {
    let (y, scale, zp) = dql(&[f32::NAN, 1.0, 2.0, 3.0, 4.0]);
    assert_eq!(y, vec![0, 0, 0, 0, 0]);
    assert!(scale.is_nan(), "scale {scale}");
    assert_eq!(zp, 255);

    assert_dql(
        &[1.0, 2.0, 3.0, 4.0, f32::NAN],
        &[64, 127, 191, 255, 0],
        0x3c80_8081,
        0,
    );
    assert_dql(&[f32::NAN], &[0], ONE, 0);
    assert_dql(&[1.0, f32::NAN, 2.0], &[127, 0, 255], 0x3c00_8081, 0);
}

/// Infinite and tiny ranges, ORT 1.32.0: `+inf` gives scale inf and
/// `inf / inf` = NaN, which quantizes to 0; `-inf` makes `min / scale`
/// NaN, which the zero-point clamp turns into 255; a range of one
/// subnormal underflows the scale to 0, so `x / 0` saturates.
#[test]
fn dynamic_quantize_inf_and_zero_scale() {
    assert_dql(&[f32::INFINITY], &[0], INF, 0);
    assert_dql(&[f32::NEG_INFINITY, 1.0], &[0, 255], INF, 255);
    assert_dql(
        &[f32::NEG_INFINITY, 1.0, 2.0, 3.0],
        &[0, 255, 255, 255],
        INF,
        255,
    );
    assert_dql(&[0.0, f32::from_bits(1)], &[0, 255], 0, 255);
    assert_dql(&[-3e38, 3e38], &[0, 0], INF, 0);
}

/// A strided x (a channels-last view, as RF-DETR int8 feeds one) gives its
/// row-major copy's outputs.
#[test]
fn dynamic_quantize_strided_view_matches_row_major() {
    let v = (0..2 * 24 * 3 * 5)
        .map(|i| ((i * 37) % 101) as f32 * 0.25 - 9.0)
        .collect();
    let Tensor::F32(a) = t_f32(&[2, 24, 3, 5], v) else {
        unreachable!()
    };
    let view = a.permuted_axes(vec![0, 2, 3, 1]);
    assert!(!view.is_standard_layout());
    let copy = view.as_standard_layout().into_owned();
    let proto = NodeProto {
        input: vec!["x".to_string()],
        output: ["y", "s", "z"].map(String::from).to_vec(),
        op_type: "DynamicQuantizeLinear".to_string(),
        ..Default::default()
    };
    let node = ops::Node::new("DynamicQuantizeLinear", 11, &proto);
    let run = |x: Tensor| {
        let out = ops::run_op(&node, vec![Some(std::borrow::Cow::Owned(x))]);
        format!("{:?}", out.expect("DynamicQuantizeLinear"))
    };
    assert_eq!(run(Tensor::F32(view)), run(Tensor::F32(copy)));
}

#[test]
fn dynamic_quantize_rejects_non_f32() {
    let r = run_op(
        "DynamicQuantizeLinear",
        11,
        vec![],
        &[Some(&t_u8(&[2], vec![1, 2]))],
    );
    assert_type_err("u8 input", r);
}

// ---------------------------------------------------------------------------
// MatMulInteger

fn mmi(
    a: &Tensor,
    b: &Tensor,
    a_zp: Option<&Tensor>,
    b_zp: Option<&Tensor>,
) -> turbonnx_onnx::Result<Tensor> {
    run_op("MatMulInteger", 10, vec![], &[Some(a), Some(b), a_zp, b_zp])
}

fn a_u8() -> Tensor {
    t_u8(&[2, 3], vec![0, 128, 255, 1, 200, 77])
}

fn b_i8() -> Tensor {
    t_i8(&[3, 2], vec![-128, 127, 5, -3, 100, -100])
}

fn u8s(v: u8) -> Tensor {
    t_u8(&[], vec![v])
}

fn i8s(v: i8) -> Tensor {
    t_i8(&[], vec![v])
}

/// A u8 with zero point 128, B i8 with zero point 0: the I32 result is
/// `(a - 128) . b`, from a plain loop and from ORT 1.32.0 alike.
#[test]
fn matmul_integer_u8_i8_with_zero_points() {
    let a: Vec<u8> = vec![0, 128, 255, 1, 200, 77];
    let b: Vec<i8> = vec![-128, 127, 5, -3, 100, -100];
    let mut want = vec![0i32; 4];
    for row in 0..2 {
        for col in 0..2 {
            for d in 0..3 {
                want[row * 2 + col] +=
                    (i32::from(a[row * 3 + d]) - 128) * i32::from(b[d * 2 + col]);
            }
        }
    }
    assert_eq!(want, vec![29084, -28956, 11516, -11245]);
    let got = mmi(&a_u8(), &b_i8(), Some(&u8s(128)), Some(&i8s(0))).unwrap();
    check_i32("u8 x i8", &got, &[2, 2], want.clone());
    // A 1-element 1-D zero point is a scalar too.
    let got = mmi(&a_u8(), &b_i8(), Some(&t_u8(&[1], vec![128])), None).unwrap();
    check_i32("a_zero_point [1]", &got, &[2, 2], want);
}

/// ORT 1.32.0 registers every u8/i8 pairing of A and B.
#[test]
fn matmul_integer_all_dtype_pairs() {
    let a_i8 = t_i8(&[2, 3], vec![-128, 0, 127, 1, -100, 77]);
    let b_u8 = t_u8(&[3, 2], vec![0, 255, 5, 3, 100, 200]);
    let got = mmi(&a_u8(), &b_u8, Some(&u8s(3)), Some(&u8s(250))).unwrap();
    check_i32(
        "u8 x u8",
        &got,
        &[2, 2],
        vec![-67675, -43490, -58865, -52369],
    );
    let got = mmi(&a_i8, &b_u8, Some(&i8s(-5)), Some(&u8s(7))).unwrap();
    check_i32("i8 x u8", &got, &[2, 2], vec![13127, -5048, 7774, 17694]);
    let got = mmi(&a_i8, &b_i8(), Some(&i8s(-128)), Some(&i8s(127))).unwrap();
    check_i32(
        "i8 x i8",
        &got,
        &[2, 2],
        vec![-22501, -74525, -41846, -50175],
    );
    let got = mmi(&a_u8(), &b_i8(), None, None).unwrap();
    check_i32(
        "no zero points",
        &got,
        &[2, 2],
        vec![26140, -25884, 8572, -8173],
    );
    let got = mmi(&a_u8(), &b_i8(), None, Some(&i8s(-1))).unwrap();
    check_i32(
        "b zero point only",
        &got,
        &[2, 2],
        vec![26523, -25501, 8850, -7895],
    );
}

/// A per-column B zero point: `[N]` (or `[1, N]`) for a 2-D B, and B's own
/// shape with the second-to-last dim 1 for a batched B, indexed by B's
/// matrix even when A broadcasts against it. ORT 1.32.0 values.
#[test]
fn matmul_integer_per_column_b_zero_point() {
    let want = vec![29087, -28960, 11834, -11669];
    let got = mmi(
        &a_u8(),
        &b_i8(),
        Some(&u8s(128)),
        Some(&t_i8(&[2], vec![3, -4])),
    )
    .unwrap();
    check_i32("[N]", &got, &[2, 2], want.clone());
    let got = mmi(
        &a_u8(),
        &b_i8(),
        Some(&u8s(128)),
        Some(&t_i8(&[1, 2], vec![3, -4])),
    )
    .unwrap();
    check_i32("[1, N]", &got, &[2, 2], want);

    let a3 = t_u8(&[2, 2, 3], (0..12).collect());
    let b3 = t_i8(&[2, 3, 2], (-6..6).collect());
    let z3 = t_i8(&[2, 1, 2], vec![1, -2, 3, 4]);
    let got = mmi(&a3, &b3, None, Some(&z3)).unwrap();
    check_i32(
        "batched",
        &got,
        &[2, 2, 2],
        vec![-11, 1, -56, -8, -17, -17, -26, -26],
    );

    let got = mmi(&a3, &b_i8(), None, Some(&t_i8(&[2], vec![1, -2]))).unwrap();
    let want3 = vec![202, -197, 124, -107, 46, -17, -32, 73];
    check_i32("A batched over a 2-D B", &got, &[2, 2, 2], want3.clone());
    let b13 = t_i8(&[1, 3, 2], vec![-128, 127, 5, -3, 100, -100]);
    let got = mmi(&a3, &b13, None, Some(&t_i8(&[1, 1, 2], vec![1, -2]))).unwrap();
    check_i32("A batched over B [1, K, N]", &got, &[2, 2, 2], want3);

    let a1 = t_u8(&[1, 1, 3], vec![1, 2, 3]);
    let got = mmi(&a1, &b3, None, Some(&z3)).unwrap();
    check_i32(
        "B batched over A [1, 1, K]",
        &got,
        &[2, 1, 2],
        vec![-26, -2, -2, -2],
    );
}

/// 1-D operands follow MatMul's promotion rules. ORT 1.32.0 values.
#[test]
fn matmul_integer_1d_operands() {
    let v = t_u8(&[3], vec![1, 2, 3]);
    let got = mmi(&v, &b_i8(), Some(&u8s(1)), Some(&t_i8(&[2], vec![1, 2]))).unwrap();
    check_i32("1-D A", &got, &[2], vec![202, -209]);
    let w = t_i8(&[3], vec![1, 2, 3]);
    let got = mmi(&a_u8(), &w, Some(&u8s(1)), Some(&i8s(2))).unwrap();
    check_i32("1-D B", &got, &[2], vec![255, 76]);
    let got = mmi(&v, &w, None, None).unwrap();
    check_i32("1-D both", &got, &[], vec![14]);
}

/// ORT 1.32.0 accumulates in i32 and wraps: with K = 33100 every product
/// is 255 * 255 and the true sum 2152327500 wraps to -2142639796.
#[test]
fn matmul_integer_accumulator_wraps_like_ort() {
    let k = 33100;
    let got = mmi(
        &t_u8(&[1, k], vec![255; k]),
        &t_u8(&[k, 1], vec![255; k]),
        None,
        None,
    )
    .unwrap();
    check_i32("u8 x u8", &got, &[1, 1], vec![-2142639796]);
    let got = mmi(
        &t_u8(&[1, k], vec![0; k]),
        &t_i8(&[k, 1], vec![127; k]),
        Some(&u8s(255)),
        Some(&i8s(-128)),
    )
    .unwrap();
    check_i32("u8 x i8, zero points", &got, &[1, 1], vec![2142639796]);
}

/// An empty output, and `K = 0` (the empty sum is 0; ORT 1.32.0 leaves
/// that output unwritten, so its values there are whatever memory held).
#[test]
fn matmul_integer_empty_dims() {
    let got = mmi(&t_u8(&[0, 3], vec![]), &b_i8(), None, None).unwrap();
    check_i32("M = 0", &got, &[0, 2], vec![]);
    let got = mmi(
        &t_u8(&[2, 0], vec![]),
        &t_i8(&[0, 2], vec![]),
        Some(&u8s(5)),
        Some(&i8s(3)),
    )
    .unwrap();
    check_i32("K = 0", &got, &[2, 2], vec![0, 0, 0, 0]);
}

/// `(a - a_zp[row]) . (b - b_zp[col])` for one `[m, k]` x `[k, n]` pair.
fn mmi_loop(
    a: &[i32],
    b: &[i32],
    (m, k, n): (usize, usize, usize),
    a_zp: &[i32],
    b_zp: &[i32],
) -> Vec<i32> {
    let mut c = vec![0i32; m * n];
    for row in 0..m {
        for col in 0..n {
            for d in 0..k {
                c[row * n + col] += (a[row * k + d] - a_zp[row]) * (b[d * n + col] - b_zp[col]);
            }
        }
    }
    c
}

/// A per-row `a_zero_point` follows the ONNX spec (`[M]` for a 2-D A, A's
/// shape with the last dim 1 for an N-D one), which ORT 1.32.0's CPU
/// kernel rejects ("input1 zero point must be a scalar or 1D tensor of
/// size 1"): each row subtracts its own zero point, checked against a
/// plain loop, alone, with a per-column B zero point, and batched.
#[test]
fn matmul_integer_per_row_a_zero_point() {
    let a: Vec<i32> = vec![0, 128, 255, 1, 200, 77];
    let b: Vec<i32> = vec![-128, 127, 5, -3, 100, -100];
    let want = mmi_loop(&a, &b, (2, 3, 2), &[5, 200], &[0, 0]);
    let got = mmi(&a_u8(), &b_i8(), Some(&t_u8(&[2], vec![5, 200])), None).unwrap();
    check_i32("[M]", &got, &[2, 2], want.clone());
    let got = mmi(&a_u8(), &b_i8(), Some(&t_u8(&[2, 1], vec![5, 200])), None).unwrap();
    check_i32("[M, 1]", &got, &[2, 2], want);

    let want = mmi_loop(&a, &b, (2, 3, 2), &[5, 200], &[3, -4]);
    let got = mmi(
        &a_u8(),
        &b_i8(),
        Some(&t_u8(&[2], vec![5, 200])),
        Some(&t_i8(&[2], vec![3, -4])),
    )
    .unwrap();
    check_i32("[M] with a per-column B", &got, &[2, 2], want);

    // A [2, 2, 3] over a 2-D B: batch `i` reads zero-point rows `i`.
    let a3: Vec<i32> = (0..12).map(|v| v * 20).collect();
    let zps = [9, 250, 0, 77];
    let mut want = mmi_loop(&a3[..6], &b, (2, 3, 2), &zps[..2], &[0, 0]);
    want.extend(mmi_loop(&a3[6..], &b, (2, 3, 2), &zps[2..], &[0, 0]));
    let got = mmi(
        &t_u8(&[2, 2, 3], a3.iter().map(|&v| v as u8).collect()),
        &b_i8(),
        Some(&t_u8(&[2, 2, 1], zps.iter().map(|&v| v as u8).collect())),
        None,
    )
    .unwrap();
    check_i32("batched [2, M, 1]", &got, &[2, 2, 2], want);
}

/// A zero point that is neither per-tensor nor per-row is a shape error,
/// and so is a B zero point that is neither a scalar, `[N]` for a 2-D B,
/// nor B's shape with the second-to-last dim 1 (ORT 1.32.0: "B zero point
/// is not valid").
#[test]
fn matmul_integer_rejects_unsupported_zero_point_shapes() {
    let a = a_u8();
    let b = b_i8();
    assert_shape_err(
        "a_zero_point [K]",
        mmi(&a, &b, Some(&t_u8(&[3], vec![1, 2, 3])), None),
    );
    assert_shape_err(
        "a_zero_point [1, 1]",
        mmi(&a, &b, Some(&t_u8(&[1, 1], vec![128])), None),
    );
    assert_shape_err(
        "a_zero_point [M, 2]",
        mmi(&a, &b, Some(&t_u8(&[2, 2], vec![1, 2, 3, 4])), None),
    );
    assert_shape_err(
        "a_zero_point [M] with a 3-D A",
        mmi(
            &t_u8(&[2, 2, 3], (0..12).collect()),
            &b,
            Some(&t_u8(&[2], vec![1, 2])),
            None,
        ),
    );
    assert_shape_err(
        "b_zero_point [K]",
        mmi(&a, &b, None, Some(&t_i8(&[3], vec![3, -4, 5]))),
    );
    assert_shape_err(
        "b_zero_point [2, N]",
        mmi(&a, &b, None, Some(&t_i8(&[2, 2], vec![3, -4, 1, 1]))),
    );
    let a3 = t_u8(&[2, 2, 3], (0..12).collect());
    let b3 = t_i8(&[2, 3, 2], (-6..6).collect());
    assert_shape_err(
        "b_zero_point [N] with a 3-D B",
        mmi(&a3, &b3, None, Some(&t_i8(&[2], vec![1, -2]))),
    );
    assert_shape_err(
        "b_zero_point [K] with a 1-D B",
        mmi(
            &a,
            &t_i8(&[3], vec![1, 2, 3]),
            None,
            Some(&t_i8(&[3], vec![2, 2, 2])),
        ),
    );
}

/// A zero point must share its operand's dtype (ORT 1.32.0 fails type
/// binding for `T1`/`T2`); f32 operands are not a registered kernel.
#[test]
fn matmul_integer_rejects_bad_dtypes_and_shapes() {
    let a = a_u8();
    let b = b_i8();
    assert_type_err("i8 a_zero_point for u8 A", mmi(&a, &b, Some(&i8s(1)), None));
    assert_type_err("u8 b_zero_point for i8 B", mmi(&a, &b, None, Some(&u8s(1))));
    let f = t_f32(&[2, 3], vec![0.0; 6]);
    assert_type_err("f32 A", mmi(&f, &b, None, None));
    let i32a = t_i32(&[2, 3], vec![0; 6]);
    assert_type_err("i32 A", mmi(&i32a, &b, None, None));
    assert_shape_err(
        "K mismatch",
        mmi(&a, &t_i8(&[2, 2], vec![1, 2, 3, 4]), None, None),
    );
}

/// An output element count past `usize`, or past what can be allocated,
/// is `Err(Shape)`, not a panic. Both operands here are empty.
#[test]
fn matmul_integer_huge_output_is_err() {
    let big = 1usize << 32;
    let a = Tensor::U8(ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&[big, 0]), vec![]).unwrap());
    let b = Tensor::I8(ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&[0, big]), vec![]).unwrap());
    assert_shape_err("m * n overflows usize", mmi(&a, &b, None, None));
    let big = 1usize << 31;
    let a = Tensor::U8(ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&[big, 0]), vec![]).unwrap());
    let b = Tensor::I8(ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&[0, big]), vec![]).unwrap());
    let r = mmi(&a, &b, None, None);
    assert!(
        matches!(
            r,
            Err(TurbonnxError::Budget {
                kind: turbonnx_onnx::BudgetKind::Tensor,
                ..
            })
        ),
        "2^62 i32 outputs: expected the per-tensor cap, got {r:?}"
    );
}

// ---------------------------------------------------------------------------
// ConvInteger

fn conv_int(
    x: &Tensor,
    w: &Tensor,
    x_zp: Option<&Tensor>,
    w_zp: Option<&Tensor>,
    attrs: Vec<AttributeProto>,
) -> turbonnx_onnx::Result<Tensor> {
    run_op("ConvInteger", 10, attrs, &[Some(x), Some(w), x_zp, w_zp])
}

fn pads(v: Vec<i64>) -> Vec<AttributeProto> {
    vec![attr_ints("pads", v)]
}

/// `[1, 1, 3, 4]` u8.
fn x2() -> Tensor {
    t_u8(
        &[1, 1, 3, 4],
        vec![10, 200, 3, 7, 0, 255, 128, 9, 50, 60, 70, 80],
    )
}

/// `x2() - 128` as i8.
fn x2_i8() -> Tensor {
    t_i8(
        &[1, 1, 3, 4],
        vec![-118, 72, -125, -121, -128, 127, 0, -119, -78, -68, -58, -48],
    )
}

/// `[2, 1, 2, 3]` i8.
fn w2() -> Tensor {
    t_i8(
        &[2, 1, 2, 3],
        vec![1, -2, 3, -4, 5, -6, 7, 0, -1, 2, 2, -128],
    )
}

/// `w2() + 128` as u8.
fn w2_u8() -> Tensor {
    t_u8(
        &[2, 1, 2, 3],
        vec![129, 126, 131, 124, 133, 122, 135, 128, 127, 130, 130, 0],
    )
}

/// Padded taps take the input zero point, so they contribute
/// `(x_zp - x_zp) * (w - w_zp) = 0`. Asymmetric pads, ORT 1.32.0 values.
#[test]
fn conv_integer_padding_uses_the_input_zero_point() {
    let got = conv_int(
        &x2(),
        &w2(),
        Some(&u8s(100)),
        Some(&i8s(-3)),
        pads(vec![1, 2, 0, 1]),
    )
    .unwrap();
    check_i32(
        "u8 x, i8 w",
        &got,
        &[1, 2, 3, 5],
        vec![
            270, -1020, 1181, -597, -647, -240, -755, 414, 87, -1237, -450, 550, -257, -38, -109,
            11250, -12950, 12175, 11640, -950, 12320, -19945, -4019, 12813, -1564, 6050, 4760,
            2821, 3602, -243,
        ],
    );
    let got = conv_int(
        &x2_i8(),
        &w2(),
        Some(&i8s(-20)),
        Some(&i8s(5)),
        pads(vec![1, 1, 1, 1]),
    )
    .unwrap();
    check_i32(
        "i8 x, i8 w",
        &got,
        &[1, 2, 4, 4],
        vec![
            -1012, 2037, 283, 945, -1115, 710, 335, 947, 990, 303, 210, 955, 502, 644, 514, 348,
            -11942, 13983, 13472, 618, -19289, -2803, 13981, 532, 6216, 4301, 4770, 733, 578, 352,
            262, 64,
        ],
    );
}

/// The other two dtype pairs, with strides and dilations. ORT 1.32.0.
#[test]
fn conv_integer_strides_dilations_and_dtype_pairs() {
    let mut attrs = pads(vec![0, 1, 1, 0]);
    attrs.push(attr_ints("strides", vec![2, 1]));
    let got = conv_int(&x2_i8(), &w2_u8(), Some(&i8s(7)), Some(&u8s(130)), attrs).unwrap();
    check_i32(
        "i8 x, u8 w, strides",
        &got,
        &[1, 2, 2, 3],
        vec![
            -800, 959, 602, 265, 320, 280, -15545, 551, 17353, 395, -80, -80,
        ],
    );
    let mut attrs = pads(vec![1, 1, 1, 1]);
    attrs.push(attr_ints("dilations", vec![1, 2]));
    let got = conv_int(&x2(), &w2_u8(), Some(&u8s(9)), Some(&u8s(128)), attrs).unwrap();
    check_i32(
        "u8 x, u8 w, dilations",
        &got,
        &[1, 2, 4, 2],
        vec![
            967, -34, 842, 644, -663, -106, 111, -81, 638, -10, 494, 227, -8986, 141, -71, 287,
        ],
    );
    let got = conv_int(&x2_i8(), &w2_u8(), None, None, vec![]).unwrap();
    check_i32(
        "no zero points",
        &got,
        &[1, 2, 2, 2],
        vec![
            -21506, -21083, -26302, -21208, -22719, -5137, -20004, -14348,
        ],
    );
}

/// Grouped, plus a pointwise (1x1) grouped kernel. ORT 1.32.0 values.
#[test]
fn conv_integer_grouped() {
    let x = t_u8(&[1, 4, 3, 3], (0..36).collect());
    let w = t_i8(&[4, 2, 2, 2], (-16..16).collect());
    let mut attrs = pads(vec![1, 0, 0, 1]);
    attrs.push(attr_i("group", 2));
    let got = conv_int(&x, &w, Some(&u8s(10)), Some(&i8s(1)), attrs).unwrap();
    check_i32(
        "group 2",
        &got,
        &[1, 4, 3, 3],
        vec![
            287, 237, 109, 464, 356, 154, 140, 32, -14, 127, 109, 53, 240, 196, 90, 108, 64, 18,
            219, 233, 105, 376, 396, 170, 436, 456, 194, 635, 681, 337, 1304, 1388, 682, 1556,
            1640, 802,
        ],
    );
    let w1 = t_i8(&[4, 2, 1, 1], vec![-16, -12, -8, -4, 0, 4, 8, 12]);
    let got = conv_int(
        &x,
        &w1,
        Some(&u8s(3)),
        Some(&i8s(2)),
        vec![attr_i("group", 2)],
    )
    .unwrap();
    check_i32(
        "group 2, 1x1",
        &got,
        &[1, 4, 3, 3],
        vec![
            -30, -62, -94, -126, -158, -190, -222, -254, -286, -6, -22, -38, -54, -70, -86, -102,
            -118, -134, 18, 18, 18, 18, 18, 18, 18, 18, 18, 330, 346, 362, 378, 394, 410, 426, 442,
            458,
        ],
    );
}

/// 1-D and 3-D kernels, a batch of 2, and `auto_pad`. ORT 1.32.0 values.
#[test]
fn conv_integer_1d_3d_batch_and_auto_pad() {
    let x = t_u8(&[1, 2, 5], vec![3, 9, 27, 81, 243, 1, 2, 3, 4, 5]);
    let w = t_i8(&[1, 2, 2], vec![1, -1, 2, 0]);
    let mut attrs = pads(vec![1, 2]);
    attrs.push(attr_ints("strides", vec![2]));
    let got = conv_int(&x, &w, Some(&u8s(3)), Some(&i8s(1)), attrs).unwrap();
    check_i32("1-D", &got, &[1, 1, 4], vec![2, -49, -481, 0]);

    let x = t_u8(&[1, 1, 3, 3, 4], (0..36).collect());
    let w = t_i8(&[1, 1, 2, 2, 2], vec![1, -1, 0, 2, 3, 0, -2, 1]);
    let got = conv_int(
        &x,
        &w,
        Some(&u8s(5)),
        Some(&i8s(-1)),
        pads(vec![1, 0, 1, 0, 1, 1]),
    )
    .unwrap();
    check_i32(
        "3-D",
        &got,
        &[1, 1, 3, 3, 5],
        vec![
            -7, -23, -17, -11, -10, 5, 1, 7, 13, 2, 3, 16, 21, 26, 24, 26, 38, 50, 62, 24, 50, 86,
            98, 110, 48, 15, 82, 89, 96, 84, 98, 182, 194, 206, 96, 122, 230, 242, 254, 120, 27,
            166, 173, 180, 156,
        ],
    );

    let xb = t_u8(
        &[2, 1, 3, 4],
        vec![
            10, 200, 3, 7, 0, 255, 128, 9, 50, 60, 70, 80, 245, 55, 252, 248, 255, 0, 127, 246,
            205, 195, 185, 175,
        ],
    );
    let got = conv_int(
        &xb,
        &w2(),
        Some(&u8s(100)),
        Some(&i8s(-3)),
        pads(vec![1, 1, 1, 1]),
    )
    .unwrap();
    check_i32(
        "batch 2",
        &got,
        &[2, 2, 4, 4],
        vec![
            -1020, 1181, -597, -647, -755, 414, 87, -1237, 550, -257, -38, -109, -290, -420, -310,
            -140, -12950, 12175, 11640, -950, -19945, -4019, 12813, -1564, 4760, 2821, 3602, -243,
            -230, -680, -530, -360, 1295, -961, 817, 1032, 1415, 411, 738, 1897, 110, 1082, 863,
            769, 675, 1025, 915, 415, 6350, -18500, -17965, 1500, 13620, -1481, -18313, 2829,
            -11085, -8321, -9102, 1508, 505, 1505, 1355, 1075,
        ],
    );

    let xs = t_u8(&[1, 1, 7], (1..8).collect());
    let attrs = vec![
        attr_s("auto_pad", "SAME_UPPER"),
        attr_ints("strides", vec![4]),
    ];
    let got = conv_int(&xs, &t_i8(&[1, 1, 1], vec![2]), Some(&u8s(1)), None, attrs).unwrap();
    check_i32(
        "SAME_UPPER, kernel 1, stride 4",
        &got,
        &[1, 1, 2],
        vec![0, 8],
    );
    let attrs = vec![
        attr_s("auto_pad", "SAME_LOWER"),
        attr_ints("strides", vec![2]),
    ];
    let got = conv_int(
        &xs,
        &t_i8(&[1, 1, 2], vec![1, 3]),
        Some(&u8s(2)),
        None,
        attrs,
    )
    .unwrap();
    check_i32(
        "SAME_LOWER, stride 2",
        &got,
        &[1, 1, 4],
        vec![-3, 3, 11, 19],
    );
}

/// An empty batch gives an empty output of the right shape; the i32
/// accumulator wraps exactly as in MatMulInteger. ORT 1.32.0 values.
#[test]
fn conv_integer_empty_batch_and_wrapping() {
    let got = conv_int(&t_u8(&[0, 1, 3, 4], vec![]), &w2(), None, None, vec![]).unwrap();
    check_i32("N = 0", &got, &[0, 2, 2, 2], vec![]);
    let c = 33100;
    let got = conv_int(
        &t_u8(&[1, c, 1, 1], vec![255; c]),
        &t_u8(&[1, c, 1, 1], vec![255; c]),
        None,
        None,
        vec![],
    )
    .unwrap();
    check_i32("wraps", &got, &[1, 1, 1, 1], vec![-2142639796]);
}

/// A 1-element 1-D zero point is per-tensor (ORT 1.32.0 values); a
/// `[1, 1]` `x_zero_point`, or a `w_zero_point` that is neither per-tensor
/// nor 1-D `[M]`, is a shape error.
#[test]
fn conv_integer_zero_point_shapes() {
    let got = conv_int(&x2(), &w2(), Some(&t_u8(&[1], vec![1])), None, vec![]).unwrap();
    check_i32(
        "x_zero_point [1]",
        &got,
        &[1, 2, 2, 2],
        vec![129, -216, -443, -341, -15689, 1125, -8750, -8086],
    );
    let got = conv_int(
        &x2(),
        &w2(),
        Some(&u8s(1)),
        Some(&t_i8(&[1], vec![2])),
        vec![],
    )
    .unwrap();
    check_i32(
        "w_zero_point [1]",
        &got,
        &[1, 2, 2, 2],
        vec![-1051, -1408, -1557, -1533, -16869, -67, -9864, -9278],
    );
    assert_shape_err(
        "x_zero_point [1, 1]",
        conv_int(&x2(), &w2(), Some(&t_u8(&[1, 1], vec![1])), None, vec![]),
    );
    assert_shape_err(
        "w_zero_point [M + 1]",
        conv_int(&x2(), &w2(), None, Some(&t_i8(&[3], vec![1, 2, 3])), vec![]),
    );
    assert_shape_err(
        "w_zero_point [M, 1]",
        conv_int(&x2(), &w2(), None, Some(&t_i8(&[2, 1], vec![1, 2])), vec![]),
    );
}

/// A plain loop for a 2-D, unit-stride, undilated ConvInteger with
/// per-channel W zero points: padded taps contribute 0.
#[allow(clippy::too_many_arguments)]
fn conv_int_loop(
    x: &[i32],
    (c, h, w): (usize, usize, usize),
    x_zp: i32,
    wt: &[i32],
    (m, kh, kw): (usize, usize, usize),
    w_zps: &[i32],
    group: usize,
    pad: usize,
) -> Vec<i32> {
    let (oh, ow) = (h + 2 * pad - kh + 1, w + 2 * pad - kw + 1);
    let (cg, mg) = (c / group, m / group);
    let mut y = vec![0i32; m * oh * ow];
    for mi in 0..m {
        let g = mi / mg;
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = 0;
                for ci in 0..cg {
                    for ky in 0..kh {
                        for kx in 0..kw {
                            let (iy, ix) =
                                ((oy + ky) as i64 - pad as i64, (ox + kx) as i64 - pad as i64);
                            if iy < 0 || ix < 0 || iy >= h as i64 || ix >= w as i64 {
                                continue;
                            }
                            let xv = x[((g * cg + ci) * h + iy as usize) * w + ix as usize] - x_zp;
                            let wv = wt[((mi * cg + ci) * kh + ky) * kw + kx] - w_zps[mi];
                            acc += xv * wv;
                        }
                    }
                }
                y[(mi * oh + oy) * ow + ox] = acc;
            }
        }
    }
    y
}

/// A per-channel `w_zero_point` (1-D `[M]`, one per output channel) follows
/// the ONNX spec, which ORT 1.32.0's CPU kernel rejects ("Non per-tensor
/// quantization is not supported now"): each output channel subtracts its
/// own zero point, checked against a plain loop, ungrouped and grouped.
/// The vendored `test_convinteger_with_padding` pins the same rule to the
/// ONNX reference output.
#[test]
fn conv_integer_per_channel_w_zero_point() {
    let x: Vec<u8> = vec![10, 200, 3, 7, 0, 255, 128, 9, 50, 60, 70, 80];
    let wt: Vec<i8> = vec![1, -2, 3, -4, 5, -6, 7, 0, -1, 2, 2, -128];
    let want = conv_int_loop(
        &x.iter().map(|&v| i32::from(v)).collect::<Vec<_>>(),
        (1, 3, 4),
        100,
        &wt.iter().map(|&v| i32::from(v)).collect::<Vec<_>>(),
        (2, 2, 3),
        &[-3, 5],
        1,
        1,
    );
    let got = conv_int(
        &x2(),
        &w2(),
        Some(&u8s(100)),
        Some(&t_i8(&[2], vec![-3, 5])),
        pads(vec![1, 1, 1, 1]),
    )
    .unwrap();
    check_i32("M = 2", &got, &[1, 2, 4, 4], want);

    let xg: Vec<u8> = (0..36).collect();
    let wg: Vec<i8> = (-16..16).collect();
    let zps = [7, -3, 0, 11];
    let want = conv_int_loop(
        &xg.iter().map(|&v| i32::from(v)).collect::<Vec<_>>(),
        (4, 3, 3),
        10,
        &wg.iter().map(|&v| i32::from(v)).collect::<Vec<_>>(),
        (4, 2, 2),
        &zps,
        2,
        1,
    );
    let mut attrs = pads(vec![1, 1, 1, 1]);
    attrs.push(attr_i("group", 2));
    let got = conv_int(
        &t_u8(&[1, 4, 3, 3], xg),
        &t_i8(&[4, 2, 2, 2], wg),
        Some(&u8s(10)),
        Some(&t_i8(&[4], zps.iter().map(|&v| v as i8).collect())),
        attrs,
    )
    .unwrap();
    check_i32("group 2, M = 4", &got, &[1, 4, 4, 4], want);
}

/// dtype and shape errors, as in ORT 1.32.0: zero point dtype must match
/// its operand, f32 is not registered, and ConvAttributes' checks apply.
#[test]
fn conv_integer_rejects_bad_inputs() {
    assert_type_err(
        "i8 x_zero_point for u8 X",
        conv_int(&x2(), &w2(), Some(&i8s(1)), None, vec![]),
    );
    assert_type_err(
        "u8 w_zero_point for i8 W",
        conv_int(&x2(), &w2(), None, Some(&u8s(1)), vec![]),
    );
    let xf = t_f32(&[1, 1, 3, 4], vec![0.0; 12]);
    assert_type_err("f32 X", conv_int(&xf, &w2(), None, None, vec![]));
    assert!(
        conv_int(&x2(), &t_i8(&[1, 2, 2, 2], vec![1; 8]), None, None, vec![]).is_err(),
        "C != W[1] * group"
    );
    let x = t_u8(&[1, 4, 3, 3], (0..36).collect());
    assert!(
        conv_int(
            &x,
            &t_i8(&[3, 2, 2, 2], vec![1; 24]),
            None,
            None,
            vec![attr_i("group", 2)]
        )
        .is_err(),
        "M % group != 0"
    );
    assert_shape_err(
        "rank < 3",
        conv_int(
            &t_u8(&[1, 3], vec![1; 3]),
            &t_u8(&[1, 3], vec![1; 3]),
            None,
            None,
            vec![],
        ),
    );
}

const PACKING_CHILD_ENV: &str = "TURBONNX_PACKING_CAP_CHILD";

/// Each case's largest buffer is one int8 packing of `bytes`, so a cap of
/// `bytes - 1` refuses only that packing, on every path: MatMulInteger with
/// B fed and as an initializer (prepacked), and ConvInteger with W fed and
/// as an initializer.
///
/// B's cases: one row (A packs to 8 x 8, 64 bytes) against 24 columns (B
/// packs to 24 x 8, 192 bytes), a 96-byte output. A's: 9 rows (A, or
/// ConvInteger's column matrix, packs to 16 x 8, 128 bytes) against one
/// column (B packs to 64), a 36-byte output. A one-row A (the per-row
/// zero-point path) never packs larger than its B, so it has no case here.
#[test]
fn int8_packings_obey_the_tensor_cap() {
    for cap in ["127", "128", "191", "192"] {
        let out = std::process::Command::new(std::env::current_exe().expect("test binary"))
            .args(["--exact", "packing_cap_child", "--ignored", "--nocapture"])
            .env(PACKING_CHILD_ENV, "1")
            .env("TURBONNX_MAX_TENSOR_BYTES", cap)
            .output()
            .expect("spawn child");
        assert!(
            out.status.success(),
            "cap {cap}: {}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// A no-op unless the parent set `PACKING_CHILD_ENV`.
#[test]
#[ignore = "run by int8_packings_obey_the_tensor_cap"]
fn packing_cap_child() {
    if std::env::var_os(PACKING_CHILD_ENV).is_none() {
        return;
    }
    let cap: usize = std::env::var("TURBONNX_MAX_TENSOR_BYTES")
        .unwrap()
        .parse()
        .unwrap();
    // (op, A or X shape, B or W shape, largest packing's bytes, output values)
    let cases = [
        ("MatMulInteger", vec![1, 1], vec![1, 24], 192, 24),
        ("ConvInteger", vec![1, 1, 1, 1], vec![24, 1, 1, 1], 192, 24),
        ("MatMulInteger", vec![9, 1], vec![1, 1], 128, 9),
        ("ConvInteger", vec![1, 1, 3, 3], vec![1, 1, 1, 1], 128, 9),
    ];
    for (op, sa, sb, bytes, len) in cases {
        for inits in [&[][..], &[1]] {
            let a = t_u8(&sa, vec![3; sa.iter().product()]);
            let b = t_u8(&sb, vec![5; sb.iter().product()]);
            let got = run_node_with_inits(op, 13, vec![], vec![a, b], 1, inits);
            let what = format!("{op} {sa:?} x {sb:?}, initializers {inits:?}, cap {cap}");
            if cap < bytes {
                let err = got.expect_err(&what).to_string();
                assert!(
                    err.contains(&format!("{bytes} bytes exceeds")),
                    "{what}: {err}"
                );
            } else {
                let got = got.expect(&what);
                assert_eq!(got[0].len(), len, "{what}");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ConvIntegerToFloat (the optimiser's ConvInteger -> Cast -> Mul [-> Add])

/// Deterministic bytes.
fn bytes(n: usize, seed: u32) -> Vec<u8> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 24) as u8
        })
        .collect()
}

fn q(signed: bool, shape: &[usize], seed: u32) -> Tensor {
    let v = bytes(shape.iter().product(), seed);
    if signed {
        t_i8(shape, v.into_iter().map(|b| b as i8).collect())
    } else {
        t_u8(shape, v)
    }
}

fn zp(signed: bool, v: u8) -> Tensor {
    if signed { i8s(v as i8) } else { u8s(v) }
}

/// ConvIntegerToFloat over the column-build edges (padding wider than the kernel's reach, an
/// asymmetric pad, a negative head pad, stride 2 over an odd width, dilation 2, tiles that
/// start and end inside an output row, rank 1, batch 2, a 1x1 kernel), U8 and I8 X and W, a
/// non-zero X zero point (the pad value), W zero points per tensor and per channel, scale per
/// tensor and per channel, with and without a bias: each value is the unfused graph's,
/// `ConvInteger` as `f32` times the channel's scale, plus its bias, bit for bit.
#[test]
fn conv_integer_to_float_matches_unfused_bits() {
    let geoms: Vec<Geom> = vec![
        (
            "3x3 pad 1",
            vec![1, 3, 7, 7],
            vec![3, 3],
            pads(vec![1, 1, 1, 1]),
        ),
        (
            "pads past the kernel's reach",
            vec![1, 3, 4, 5],
            vec![2, 2],
            pads(vec![3, 3, 3, 3]),
        ),
        (
            "stride 2, odd width, asymmetric pad",
            vec![1, 3, 6, 9],
            vec![3, 3],
            vec![
                attr_ints("strides", vec![2, 2]),
                attr_ints("pads", vec![1, 0, 0, 1]),
            ],
        ),
        (
            "negative head pad (SAME_UPPER, stride 4 > kernel 1)",
            vec![1, 3, 7, 7],
            vec![1, 1],
            vec![
                attr_s("auto_pad", "SAME_UPPER"),
                attr_ints("strides", vec![4, 4]),
            ],
        ),
        (
            "dilation 2",
            vec![1, 3, 9, 11],
            vec![3, 3],
            vec![
                attr_ints("dilations", vec![2, 2]),
                attr_ints("pads", vec![2, 2, 2, 2]),
            ],
        ),
        ("1x1, batch 2", vec![2, 3, 3, 6], vec![1, 1], vec![]),
        (
            "rank 1, stride 2",
            vec![1, 3, 13],
            vec![3],
            vec![attr_ints("strides", vec![2]), attr_ints("pads", vec![1, 1])],
        ),
        (
            "3x3 pad 1, several packing tiles on a pool",
            vec![1, 16, 30, 30],
            vec![3, 3],
            pads(vec![1, 1, 1, 1]),
        ),
    ];
    for threads in [1, 8] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool");
        pool.install(|| conv_integer_to_float_cases(&geoms));
    }
}

/// A ConvInteger case: label, X shape, W spatial, attributes.
type Geom = (&'static str, Vec<usize>, Vec<usize>, Vec<AttributeProto>);

fn conv_integer_to_float_cases(geoms: &[Geom]) {
    const M: usize = 5;
    for (geom, xs, ks, attrs) in geoms {
        let c = xs[1];
        let mut ws = vec![M, c];
        ws.extend(ks);
        let ones = vec![1; ks.len()];
        let channel_shape = |v: usize| [&[v][..], &ones].concat();
        for (xi, wi) in [(false, true), (false, false), (true, true), (true, false)] {
            let x = q(xi, xs, 1);
            let w = q(wi, &ws, 2);
            let x_zp = zp(xi, 131);
            let w_zps = [
                zp(wi, 7),
                if wi {
                    t_i8(&[M], vec![1, -2, 0, 5, -128])
                } else {
                    t_u8(&[M], vec![1, 200, 0, 128, 255])
                },
            ];
            let acc = conv_int(&x, &w, Some(&x_zp), Some(&w_zps[1]), attrs.clone());
            let acc0 = conv_int(&x, &w, Some(&x_zp), Some(&w_zps[0]), attrs.clone());
            let scales = [
                t_f32(&[], vec![0.0123]),
                t_f32(&channel_shape(M), vec![0.5, -0.031, 1e-3, 7.25, 0.0]),
            ];
            let biases = [
                None,
                Some(t_f32(&channel_shape(M), vec![0.25, -3.5, 0.0, -0.0, 9.0])),
            ];
            for (zi, acc) in [(1, &acc), (0, &acc0)] {
                let acc = acc.as_ref().expect("ConvInteger runs");
                let Tensor::I32(acc) = acc else {
                    panic!("I32 ConvInteger output")
                };
                for scale in &scales {
                    for bias in &biases {
                        let label = format!(
                            "{geom} on {} threads: X signed {xi}, W signed {wi}, w_zp #{zi}, scale {:?}, bias {}",
                            rayon::current_num_threads(),
                            scale.shape(),
                            bias.is_some()
                        );
                        let Tensor::F32(sv) = scale else {
                            unreachable!()
                        };
                        let sv: Vec<f32> = sv.iter().copied().collect();
                        let pick = |v: &[f32], ch: usize| v[if v.len() == 1 { 0 } else { ch }];
                        let per_ch: usize = acc.shape()[2..].iter().product();
                        let want: Vec<u32> = acc
                            .iter()
                            .enumerate()
                            .map(|(i, &a)| {
                                let ch = i / per_ch % M;
                                let y = a as f32 * pick(&sv, ch);
                                match bias {
                                    Some(Tensor::F32(b)) => {
                                        let b: Vec<f32> = b.iter().copied().collect();
                                        (y + b[ch]).to_bits()
                                    }
                                    _ => y.to_bits(),
                                }
                            })
                            .collect();
                        let got = conv_integer_to_float(
                            &x,
                            &w,
                            &x_zp,
                            &w_zps[zi],
                            scale,
                            bias.as_ref(),
                            attrs.clone(),
                        )
                        .unwrap_or_else(|e| panic!("{label}: {e}"));
                        let Tensor::F32(got) = got else {
                            panic!("{label}: F32 output expected")
                        };
                        assert_eq!(got.shape(), acc.shape(), "{label}: shape");
                        let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                        if let Some(k) = got.iter().zip(&want).position(|(g, w)| g != w) {
                            panic!(
                                "{label}: differs at {k}: got {}, want {}",
                                f32::from_bits(got[k]),
                                f32::from_bits(want[k])
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The internal op, run alone (W packed per call): X, W, X's and W's zero points, the scale
/// and an optional bias.
fn conv_integer_to_float(
    x: &Tensor,
    w: &Tensor,
    x_zp: &Tensor,
    w_zp: &Tensor,
    scale: &Tensor,
    bias: Option<&Tensor>,
    attrs: Vec<AttributeProto>,
) -> turbonnx_onnx::Result<Tensor> {
    let inputs = [Some(x), Some(w), Some(x_zp), Some(w_zp), Some(scale), bias];
    let n = if bias.is_some() { 6 } else { 5 };
    let proto = NodeProto {
        input: (0..n).map(|i| format!("in{i}")).collect(),
        output: vec!["out0".to_string()],
        op_type: "ConvIntegerToFloat".to_string(),
        domain: ops::INTERNAL_DOMAIN.to_string(),
        attribute: attrs,
        ..Default::default()
    };
    let node = ops::Node::new("ConvIntegerToFloat", 1, &proto);
    let out = ops::run_op(
        &node,
        inputs[..n]
            .iter()
            .map(|t| t.map(std::borrow::Cow::Borrowed))
            .collect(),
    )?;
    Ok(out.into_iter().next().expect("one output"))
}
