//! Resize and GridSample node tests. Every expected value described as an
//! "ORT 1.32.0" value comes from running the same one-node model through
//! onnxruntime 1.32.0's CPU execution provider.

mod common;

use common::{
    assert_close, run_node, run_node_tests, t_bool, t_f32, t_f64, t_i8, t_i32, t_i64, t_u8,
};
use turbonnx_onnx::__private::onnx::{AttributeProto, NodeProto};
use turbonnx_onnx::__private::ops;
use turbonnx_onnx::{Tensor, TurbonnxError};

const OPS: &[&str] = &["Resize", "GridSample"];

#[test]
fn node_tests_pass() {
    let summary = run_node_tests(Some(OPS));
    println!(
        "resize family: active {}, passed {}, known-gap {}, inactive {}, blocked {}",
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

fn resize(
    opset: i64,
    attrs: Vec<AttributeProto>,
    inputs: &[Option<&Tensor>],
) -> turbonnx_onnx::Result<Tensor> {
    run_op("Resize", opset, attrs, inputs)
}

fn grid_sample(
    opset: i64,
    attrs: Vec<AttributeProto>,
    x: &Tensor,
    grid: &Tensor,
) -> turbonnx_onnx::Result<Tensor> {
    run_op("GridSample", opset, attrs, &[Some(x), Some(grid)])
}

fn scales(v: &[f32]) -> Tensor {
    t_f32(&[v.len()], v.to_vec())
}

fn sizes(v: &[i64]) -> Tensor {
    t_i64(&[v.len()], v.to_vec())
}

fn empty_f32() -> Tensor {
    t_f32(&[0], vec![])
}

/// `(((i * 7 + 3) % 11) - 5) / 2`: a small, irregular, exactly
/// representable test pattern.
fn pattern(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 7 + 3) % 11) as f32 - 5.0) * 0.5)
        .collect()
}

/// Float results: a tight tolerance, since ORT's own build may fuse a
/// multiply-add that this crate performs as two roundings.
fn check(label: &str, got: &Tensor, shape: &[usize], want: Vec<f32>) {
    assert_close(label, got, &t_f32(shape, want), 1e-5, 1e-6);
}

fn check_exact(label: &str, got: &Tensor, want: &Tensor) {
    assert_close(label, got, want, 0.0, 0.0);
}

fn assert_err(label: &str, r: turbonnx_onnx::Result<Tensor>) {
    assert!(
        r.is_err(),
        "{label}: expected Err, got shape {:?}",
        r.ok().map(|t| t.shape().to_vec())
    );
}

fn assert_type_err(label: &str, r: turbonnx_onnx::Result<Tensor>) {
    assert!(
        matches!(r, Err(TurbonnxError::Type(_))),
        "{label}: expected Err(Type), got {r:?}"
    );
}

fn nearest_attrs(ctm: &str, nearest_mode: &str) -> Vec<AttributeProto> {
    vec![
        attr_s("mode", "nearest"),
        attr_s("coordinate_transformation_mode", ctm),
        attr_s("nearest_mode", nearest_mode),
    ]
}

fn mode(m: &str) -> Vec<AttributeProto> {
    vec![attr_s("mode", m)]
}

fn tf_crop(m: &str) -> Vec<AttributeProto> {
    vec![
        attr_s("mode", m),
        attr_s("coordinate_transformation_mode", "tf_crop_and_resize"),
    ]
}

// ---------------------------------------------------------------------------
// Resize: the configurations the M1 models use.

/// Opset 11 input layout `(X, roi = [], scales)` with nearest, asymmetric,
/// `nearest_mode = floor` (YuNet, PP-OCRv6 det): every input pixel becomes
/// a 2x2 block.
#[test]
fn resize_opset11_roi_scales_nearest() {
    let (h, w) = (3usize, 5usize);
    let x_data: Vec<f32> = (0..2 * h * w).map(|i| i as f32).collect();
    let out = run_node(
        "Resize",
        11,
        nearest_attrs("asymmetric", "floor"),
        vec![
            t_f32(&[1, 2, h, w], x_data.clone()),
            empty_f32(),
            scales(&[1.0, 1.0, 2.0, 2.0]),
        ],
        1,
    )
    .expect("opset-11 nearest resize");
    let mut want = Vec::new();
    for c in 0..2 {
        for y in 0..2 * h {
            for x in 0..2 * w {
                want.push(x_data[c * h * w + (y / 2) * w + x / 2]);
            }
        }
    }
    check_exact("2x nearest", &out[0], &t_f32(&[1, 2, 2 * h, 2 * w], want));
}

/// Asymmetric x2 puts every odd output on a .5 source coordinate:
/// `round_prefer_floor` takes the left pixel there, `round_prefer_ceil`
/// the right one.
#[test]
fn resize_nearest_mode_rounding() {
    let x = t_f32(&[1, 1, 1, 2], vec![10.0, 20.0]);
    let s = scales(&[1.0, 1.0, 1.0, 2.0]);
    let floor = resize(
        19,
        nearest_attrs("asymmetric", "round_prefer_floor"),
        &[Some(&x), None, Some(&s)],
    )
    .unwrap();
    let ceil = resize(
        19,
        nearest_attrs("asymmetric", "round_prefer_ceil"),
        &[Some(&x), None, Some(&s)],
    )
    .unwrap();
    check_exact(
        "round_prefer_floor",
        &floor,
        &t_f32(&[1, 1, 1, 4], vec![10.0, 10.0, 20.0, 20.0]),
    );
    check_exact(
        "round_prefer_ceil",
        &ceil,
        &t_f32(&[1, 1, 1, 4], vec![10.0, 20.0, 20.0, 20.0]),
    );
}

/// half_pixel at scale 0.3 gives `4.5 / 0.3 - 0.5 = 14.499999` in f32: the
/// 1e-6 tie tolerance still treats it as .5, so `round_prefer_ceil` picks
/// 15 where a plain round gives 14. ORT 1.32.0 values.
#[test]
fn resize_nearest_mode_tie_tolerance() {
    let x = t_f32(&[1, 1, 1, 50], (0..50).map(|i| i as f32).collect());
    let s = scales(&[1.0, 1.0, 1.0, 0.3]);
    let ceil = resize(
        19,
        nearest_attrs("half_pixel", "round_prefer_ceil"),
        &[Some(&x), None, Some(&s)],
    )
    .unwrap();
    let floor = resize(
        19,
        nearest_attrs("half_pixel", "round_prefer_floor"),
        &[Some(&x), None, Some(&s)],
    )
    .unwrap();
    check_exact(
        "round_prefer_ceil",
        &ceil,
        &t_f32(
            &[1, 1, 1, 15],
            vec![
                1.0, 5.0, 8.0, 11.0, 15.0, 18.0, 21.0, 24.0, 28.0, 31.0, 35.0, 38.0, 41.0, 45.0,
                48.0,
            ],
        ),
    );
    check_exact(
        "round_prefer_floor",
        &floor,
        &t_f32(
            &[1, 1, 1, 15],
            vec![
                1.0, 4.0, 8.0, 11.0, 14.0, 18.0, 21.0, 24.0, 28.0, 31.0, 34.0, 38.0, 41.0, 44.0,
                48.0,
            ],
        ),
    );
}

/// Nearest, asymmetric, floor from `sizes` (opset 13): ORT 1.32.0 values.
#[test]
fn resize_nearest_asymmetric_floor_sizes() {
    let x = t_f32(&[1, 1, 2, 3], pattern(6));
    let sz = sizes(&[1, 1, 5, 7]);
    let out = resize(
        13,
        nearest_attrs("asymmetric", "floor"),
        &[Some(&x), None, None, Some(&sz)],
    )
    .unwrap();
    check_exact(
        "nearest asymmetric floor sizes",
        &out,
        &t_f32(
            &[1, 1, 5, 7],
            vec![
                -1.0, -1.0, -1.0, 2.5, 2.5, 0.5, 0.5, -1.0, -1.0, -1.0, 2.5, 2.5, 0.5, 0.5, -1.0,
                -1.0, -1.0, 2.5, 2.5, 0.5, 0.5, -1.5, -1.5, -1.5, 2.0, 2.0, 0.0, 0.0, -1.5, -1.5,
                -1.5, 2.0, 2.0, 0.0, 0.0,
            ],
        ),
    );
}

/// Cubic, half_pixel, `cubic_coeff_a = -0.75` (RF-DETR), upsampled from
/// `sizes` in the opset-11 layout `(X, roi = [], scales = [], sizes)`.
/// ORT 1.32.0 values.
#[test]
fn resize_cubic_half_pixel_upsample() {
    let x = t_f32(&[1, 1, 3, 4], pattern(12));
    let out = run_node(
        "Resize",
        11,
        vec![
            attr_s("mode", "cubic"),
            attr_s("coordinate_transformation_mode", "half_pixel"),
            attr_f("cubic_coeff_a", -0.75),
        ],
        vec![x, empty_f32(), empty_f32(), sizes(&[1, 1, 5, 7])],
        1,
    )
    .unwrap();
    check(
        "cubic half_pixel up",
        &out[0],
        &[1, 1, 5, 7],
        vec![
            -1.6876448,
            0.20750983,
            2.6019185,
            2.3546252,
            0.5029745,
            -1.0495975,
            -2.038819,
            0.20847079,
            0.9568043,
            1.7425175,
            0.59037423,
            -0.76635116,
            -0.48394334,
            -0.10341495,
            2.1984336,
            1.4415098,
            0.2068156,
            -1.515625,
            -1.892128,
            0.18440223,
            1.8472571,
            0.92372227,
            -0.21442747,
            -1.6360086,
            -1.3013119,
            -0.250577,
            0.089412466,
            0.23858394,
            -0.5415673,
            -1.6692011,
            -2.8116298,
            -0.6765001,
            1.329419,
            -0.13088621,
            -1.490819,
        ],
    );
}

/// Cubic, half_pixel, default `cubic_coeff_a`, downsampled by scales.
/// ORT 1.32.0 values.
#[test]
fn resize_cubic_half_pixel_downsample() {
    let x = t_f32(&[1, 1, 5, 6], pattern(30));
    let s = scales(&[1.0, 1.0, 0.6, 0.7]);
    let out = resize(19, mode("cubic"), &[Some(&x), None, Some(&s)]).unwrap();
    check(
        "cubic half_pixel down",
        &out,
        &[1, 1, 3, 4],
        vec![
            -0.78675306,
            1.4114771,
            -1.9464676,
            1.0975113,
            2.173651,
            -1.3289455,
            2.0543456,
            -1.1875,
            0.33093795,
            -0.16810551,
            0.11890219,
            -0.025462344,
        ],
    );
}

// ---------------------------------------------------------------------------
// Resize: coordinate transforms and the opset-10 layout.

/// Each coordinate transformation mode, three ways on a 1x5 row: nearest
/// upsample x1.6, nearest to a single output pixel, linear downsample
/// x0.7. ORT 1.32.0 values.
#[test]
fn resize_coordinate_transformation_modes() {
    let x = t_f32(&[1, 1, 1, 5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let up = scales(&[1.0, 1.0, 1.0, 1.6]);
    let one = sizes(&[1, 1, 1, 1]);
    let down = scales(&[1.0, 1.0, 1.0, 0.7]);
    let cases: [(&str, [f32; 8], f32, [f32; 3]); 6] = [
        (
            "half_pixel",
            [1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0, 5.0],
            3.0,
            [1.2142857, 2.642857, 4.0714283],
        ),
        (
            "pytorch_half_pixel",
            [1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0, 5.0],
            1.0,
            [1.2142857, 2.642857, 4.0714283],
        ),
        (
            "tf_half_pixel_for_nn",
            [1.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0],
            3.0,
            [1.7142857, 3.142857, 4.5714283],
        ),
        (
            "align_corners",
            [1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0],
            1.0,
            [1.0, 3.0, 5.0],
        ),
        (
            "asymmetric",
            [1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 5.0, 5.0],
            1.0,
            [1.0, 2.4285715, 3.857143],
        ),
        (
            "half_pixel_symmetric",
            [1.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0, 5.0],
            3.0,
            [1.5714285, 3.0, 4.4285717],
        ),
    ];
    for (ctm, want_up, want_one, want_down) in cases {
        let ctm_attr = || attr_s("coordinate_transformation_mode", ctm);
        let got = resize(
            19,
            vec![attr_s("mode", "nearest"), ctm_attr()],
            &[Some(&x), None, Some(&up)],
        )
        .unwrap();
        check_exact(ctm, &got, &t_f32(&[1, 1, 1, 8], want_up.to_vec()));
        let got = resize(
            19,
            vec![attr_s("mode", "nearest"), ctm_attr()],
            &[Some(&x), None, None, Some(&one)],
        )
        .unwrap();
        check_exact(ctm, &got, &t_f32(&[1, 1, 1, 1], vec![want_one]));
        let got = resize(
            19,
            vec![attr_s("mode", "linear"), ctm_attr()],
            &[Some(&x), None, Some(&down)],
        )
        .unwrap();
        check(ctm, &got, &[1, 1, 1, 3], want_down.to_vec());
    }
}

/// tf_crop_and_resize to a single output pixel takes the roi centre
/// (`0.5 * (start + end) * (len - 1)`): ORT 1.32.0 values.
#[test]
fn resize_tf_crop_single_output() {
    let x = t_f32(&[1, 1, 1, 5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let roi = t_f32(&[8], vec![0.0, 0.0, 0.0, 0.3, 1.0, 1.0, 1.0, 0.9]);
    let one = sizes(&[1, 1, 1, 1]);
    let nearest = resize(
        19,
        tf_crop("nearest"),
        &[Some(&x), Some(&roi), None, Some(&one)],
    )
    .unwrap();
    check_exact("nearest", &nearest, &t_f32(&[1, 1, 1, 1], vec![3.0]));
    let linear = resize(
        19,
        tf_crop("linear"),
        &[Some(&x), Some(&roi), None, Some(&one)],
    )
    .unwrap();
    check("linear", &linear, &[1, 1, 1, 1], vec![3.4]);
}

/// Opset 10 takes `(X, scales)` and always uses asymmetric coordinates;
/// its nearest rounding ceils when downsampling, where opset 11's default
/// `round_prefer_floor` rounds. ORT 1.32.0 values.
#[test]
fn resize_opset10_layout_and_rounding() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let up = scales(&[1.0, 1.0, 2.0, 2.0]);
    let linear = resize(10, mode("linear"), &[Some(&x), Some(&up)]).unwrap();
    check(
        "opset 10 linear",
        &linear,
        &[1, 1, 4, 4],
        vec![
            1.0, 1.5, 2.0, 2.0, 2.0, 2.5, 3.0, 3.0, 3.0, 3.5, 4.0, 4.0, 3.0, 3.5, 4.0, 4.0,
        ],
    );
    let row = t_f32(&[1, 1, 1, 5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let down = scales(&[1.0, 1.0, 1.0, 0.6]);
    let op10 = resize(10, mode("nearest"), &[Some(&row), Some(&down)]).unwrap();
    check_exact(
        "opset 10 ceil",
        &op10,
        &t_f32(&[1, 1, 1, 3], vec![1.0, 3.0, 5.0]),
    );
    let op11 = resize(
        11,
        vec![
            attr_s("mode", "nearest"),
            attr_s("coordinate_transformation_mode", "asymmetric"),
        ],
        &[Some(&row), Some(&empty_f32()), Some(&down)],
    )
    .unwrap();
    check_exact(
        "opset 11 round",
        &op11,
        &t_f32(&[1, 1, 1, 3], vec![1.0, 3.0, 4.0]),
    );
}

/// half_pixel_symmetric puts the first output a hair below 0 (about
/// -1e-8), so its fraction `original - floor(original)` rounds to exactly
/// 1.0: that is a real coefficient key (`[0, 0, 1, 0]`), not a miss.
/// ORT 1.32.0 values.
#[test]
fn resize_cubic_fraction_rounding_to_one() {
    let x = t_f32(&[1, 1, 5, 5], (1..=25).map(|v| v as f32).collect());
    let s = scales(&[1.0, 1.0, 1.5, 1.5]);
    let attrs = |exclude: i64| {
        vec![
            attr_s("mode", "cubic"),
            attr_s("coordinate_transformation_mode", "half_pixel_symmetric"),
            attr_i("exclude_outside", exclude),
        ]
    };
    let out = resize(19, attrs(0), &[Some(&x), None, Some(&s)]).unwrap();
    check(
        "cubic",
        &out,
        &[1, 1, 7, 7],
        vec![
            1.0, 1.5740739, 2.3703697, 3.0, 3.6296299, 4.4259267, 5.0, 3.8703701, 4.444443,
            5.2407393, 5.87037, 6.499999, 7.296296, 7.8703685, 7.8518496, 8.425921, 9.222217,
            9.851849, 10.48148, 11.277776, 11.851849, 11.0, 11.574072, 12.370368, 13.0, 13.629631,
            14.425928, 15.0, 14.148148, 14.722221, 15.518516, 16.14815, 16.77778, 17.574078,
            18.148148, 18.129633, 18.703705, 19.5, 20.129633, 20.759262, 21.555561, 22.129633,
            21.0, 21.57407, 22.370367, 23.0, 23.629631, 24.42593, 25.0,
        ],
    );
    let out = resize(19, attrs(1), &[Some(&x), None, Some(&s)]).unwrap();
    check(
        "cubic exclude_outside",
        &out,
        &[1, 1, 7, 7],
        vec![
            1.0, 1.5438595, 2.37037, 3.0, 3.6296294, 4.45614, 5.0, 3.7192984, 4.263158, 5.0896683,
            5.7192984, 6.348927, 7.175438, 7.7192974, 7.8518515, 8.395711, 9.22222, 9.8518505,
            10.48148, 11.307991, 11.85185, 11.0, 11.5438595, 12.37037, 13.0, 13.629629, 14.4561405,
            15.0, 14.148146, 14.692005, 15.518516, 16.148148, 16.777777, 17.604286, 18.148148,
            18.2807, 18.82456, 19.65107, 20.2807, 20.910332, 21.736843, 22.2807, 21.0, 21.543858,
            22.370369, 23.0, 23.62963, 24.45614, 25.0,
        ],
    );
}

/// A fractional align_corners downsample: ORT divides by the integer
/// output length minus 1 (the ONNX reference uses scale * input length
/// minus 1, so its numbers differ). ORT 1.32.0 values.
#[test]
fn resize_align_corners_downsample() {
    let attrs = |m: &str| {
        vec![
            attr_s("mode", m),
            attr_s("coordinate_transformation_mode", "align_corners"),
        ]
    };
    let x = t_f32(&[1, 1, 2, 4], (1..=8).map(|v| v as f32).collect());
    let s = scales(&[1.0, 1.0, 0.6, 0.6]);
    let out = resize(19, attrs("linear"), &[Some(&x), None, Some(&s)]).unwrap();
    check("linear", &out, &[1, 1, 1, 2], vec![1.0, 4.0]);
    let x = t_f32(&[1, 1, 4, 4], (1..=16).map(|v| v as f32).collect());
    let s = scales(&[1.0, 1.0, 0.8, 0.8]);
    let out = resize(19, attrs("cubic"), &[Some(&x), None, Some(&s)]).unwrap();
    check(
        "cubic",
        &out,
        &[1, 1, 3, 3],
        vec![1.0, 2.5, 4.0, 7.0, 8.5, 10.0, 13.0, 14.5, 16.0],
    );
}

/// No `mode` attribute means nearest.
#[test]
fn resize_default_mode_is_nearest() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let s = scales(&[1.0, 1.0, 2.0, 2.0]);
    let out = resize(19, vec![], &[Some(&x), None, Some(&s)]).unwrap();
    check_exact(
        "default mode",
        &out,
        &t_f32(
            &[1, 1, 4, 4],
            vec![
                1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0,
            ],
        ),
    );
}

// ---------------------------------------------------------------------------
// Resize: scales / sizes / roi validation.

#[test]
fn resize_scales_and_sizes_together_is_err() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let s = scales(&[1.0, 1.0, 2.0, 2.0]);
    let sz = sizes(&[1, 1, 4, 4]);
    let empty_sizes = t_i64(&[0], vec![]);
    assert_err(
        "both",
        resize(13, mode("nearest"), &[Some(&x), None, Some(&s), Some(&sz)]),
    );
    // A present-but-empty `sizes` still counts as given next to non-empty
    // `scales` (ORT 1.32.0 rejects it).
    assert_err(
        "scales + empty sizes",
        resize(
            13,
            mode("nearest"),
            &[Some(&x), None, Some(&s), Some(&empty_sizes)],
        ),
    );
}

#[test]
fn resize_neither_scales_nor_sizes_is_err() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let empty_sizes = t_i64(&[0], vec![]);
    assert_err("x only", resize(13, mode("nearest"), &[Some(&x)]));
    assert_err(
        "empty scales",
        resize(13, mode("nearest"), &[Some(&x), None, Some(&empty_f32())]),
    );
    assert_err(
        "empty scales and sizes",
        resize(
            13,
            mode("nearest"),
            &[Some(&x), None, Some(&empty_f32()), Some(&empty_sizes)],
        ),
    );
    assert_err(
        "opset 10 without scales",
        resize(10, mode("nearest"), &[Some(&x)]),
    );
}

#[test]
fn resize_bad_scale_values_are_err() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    for bad in [0.0, -1.0, f32::INFINITY, f32::NAN] {
        let s = scales(&[1.0, 1.0, bad, 2.0]);
        assert_err(
            &format!("scale {bad}"),
            resize(13, mode("nearest"), &[Some(&x), None, Some(&s)]),
        );
    }
    let short = scales(&[2.0, 2.0]);
    assert_err(
        "scales shorter than rank",
        resize(13, mode("nearest"), &[Some(&x), None, Some(&short)]),
    );
    let s64 = t_f64(&[4], vec![1.0, 1.0, 2.0, 2.0]);
    assert_type_err(
        "f64 scales",
        resize(13, mode("nearest"), &[Some(&x), None, Some(&s64)]),
    );
}

#[test]
fn resize_bad_sizes_are_err() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    for bad in [
        vec![1, 1, 4],
        vec![1, 1, 4, 4, 1],
        vec![1, 1, 0, 4],
        vec![1, 1, -2, 4],
    ] {
        let sz = sizes(&bad);
        assert_err(
            &format!("sizes {bad:?}"),
            resize(13, mode("nearest"), &[Some(&x), None, None, Some(&sz)]),
        );
    }
    let sz32 = t_i32(&[4], vec![1, 1, 4, 4]);
    assert_type_err(
        "i32 sizes",
        resize(13, mode("nearest"), &[Some(&x), None, None, Some(&sz32)]),
    );
}

/// A zero-size input dim stays zero under any scale; `sizes` may not ask
/// for a non-zero dim there. A small scale can also floor a dim to zero.
/// Both empty outputs succeed, as in ORT 1.32.0.
#[test]
fn resize_zero_size_dims() {
    let x0 = t_f32(&[1, 1, 0, 2], vec![]);
    let s = scales(&[1.0, 1.0, 2.0, 2.0]);
    let out = resize(13, mode("linear"), &[Some(&x0), None, Some(&s)]).unwrap();
    assert_eq!(out.shape(), &[1, 1, 0, 4]);
    let sz = sizes(&[1, 1, 0, 4]);
    let out = resize(13, mode("linear"), &[Some(&x0), None, None, Some(&sz)]).unwrap();
    assert_eq!(out.shape(), &[1, 1, 0, 4]);
    let sz = sizes(&[1, 1, 3, 4]);
    assert_err(
        "non-zero size from a zero dim",
        resize(13, mode("linear"), &[Some(&x0), None, None, Some(&sz)]),
    );
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let tiny = scales(&[1.0, 1.0, 0.4, 1.0]);
    let out = resize(13, mode("nearest"), &[Some(&x), None, Some(&tiny)]).unwrap();
    assert_eq!(out.shape(), &[1, 1, 0, 2]);
}

/// The roi is only read for tf_crop_and_resize; there it must hold
/// `2 * rank` floats, checked after the zero-size-output early return.
#[test]
fn resize_roi_rules() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let s = scales(&[1.0, 1.0, 2.0, 2.0]);
    let bad = t_f32(&[7], vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let roi64 = t_f64(&[8], vec![0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]);
    assert_err(
        "short roi",
        resize(13, tf_crop("nearest"), &[Some(&x), Some(&bad), Some(&s)]),
    );
    assert_err(
        "empty roi",
        resize(
            13,
            tf_crop("nearest"),
            &[Some(&x), Some(&empty_f32()), Some(&s)],
        ),
    );
    assert_type_err(
        "f64 roi",
        resize(13, tf_crop("nearest"), &[Some(&x), Some(&roi64), Some(&s)]),
    );
    let blocks = t_f32(
        &[1, 1, 4, 4],
        vec![
            1.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 3.0, 3.0, 4.0, 4.0,
        ],
    );
    let absent = resize(13, tf_crop("nearest"), &[Some(&x), None, Some(&s)]).unwrap();
    check_exact("absent roi is the full image", &absent, &blocks);
    let ignored = resize(13, mode("nearest"), &[Some(&x), Some(&bad), Some(&s)]).unwrap();
    check_exact("half_pixel ignores roi", &ignored, &blocks);
    let ignored64 = resize(13, mode("nearest"), &[Some(&x), Some(&roi64), Some(&s)]).unwrap();
    check_exact("half_pixel ignores f64 roi", &ignored64, &blocks);
    let tiny = scales(&[1.0, 1.0, 0.4, 1.0]);
    let empty = resize(13, tf_crop("nearest"), &[Some(&x), Some(&bad), Some(&tiny)]).unwrap();
    assert_eq!(empty.shape(), &[1, 1, 0, 2]);
}

/// tf_crop_and_resize writes `extrapolation_value` wherever the source
/// coordinate falls outside the image. ORT 1.32.0 values.
#[test]
fn resize_tf_crop_extrapolation() {
    let x = t_f32(&[1, 1, 3, 3], (1..=9).map(|v| v as f32).collect());
    let roi = t_f32(&[8], vec![0.0, 0.0, -0.5, -0.5, 1.0, 1.0, 1.5, 1.5]);
    let sz = sizes(&[1, 1, 4, 4]);
    let with_value = |m: &str| {
        let mut a = tf_crop(m);
        a.push(attr_f("extrapolation_value", -7.0));
        a
    };
    let e = -7.0;
    let nearest = resize(
        13,
        with_value("nearest"),
        &[Some(&x), Some(&roi), None, Some(&sz)],
    )
    .unwrap();
    check_exact(
        "nearest",
        &nearest,
        &t_f32(
            &[1, 1, 4, 4],
            vec![e, e, e, e, e, 1.0, 3.0, e, e, 7.0, 9.0, e, e, e, e, e],
        ),
    );
    let linear = resize(
        13,
        with_value("linear"),
        &[Some(&x), Some(&roi), None, Some(&sz)],
    )
    .unwrap();
    check(
        "linear",
        &linear,
        &[1, 1, 4, 4],
        vec![
            e, e, e, e, e, 2.3333335, 3.666667, e, e, 6.3333335, 7.666667, e, e, e, e, e,
        ],
    );
    let cubic = resize(
        13,
        with_value("cubic"),
        &[Some(&x), Some(&roi), None, Some(&sz)],
    )
    .unwrap();
    check(
        "cubic",
        &cubic,
        &[1, 1, 4, 4],
        vec![
            e, e, e, e, e, 2.0370352, 3.5185173, e, e, 6.4814796, 7.9629636, e, e, e, e, e,
        ],
    );
}

/// An axis whose scale is exactly 1 maps output to input one-to-one and
/// ignores that axis's roi, even under tf_crop_and_resize. ORT 1.32.0
/// values.
#[test]
fn resize_unit_scale_axis_ignores_roi() {
    let x = t_f32(&[1, 1, 3, 3], (1..=9).map(|v| v as f32).collect());
    let roi = t_f32(&[8], vec![0.0, 0.0, 0.5, 0.5, 1.0, 1.0, 1.0, 1.0]);
    let s = scales(&[1.0, 1.0, 2.0, 1.0]);
    let run = |m: &str| resize(13, tf_crop(m), &[Some(&x), Some(&roi), Some(&s)]).unwrap();
    check_exact(
        "nearest",
        &run("nearest"),
        &t_f32(
            &[1, 1, 6, 3],
            vec![
                4.0, 5.0, 6.0, 4.0, 5.0, 6.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 7.0, 8.0, 9.0, 7.0,
                8.0, 9.0,
            ],
        ),
    );
    check(
        "linear",
        &run("linear"),
        &[1, 1, 6, 3],
        vec![
            4.0, 5.0, 6.0, 4.6000004, 5.6000004, 6.6, 5.2, 6.2, 7.2, 5.8, 6.8, 7.8, 6.3999996,
            7.3999996, 8.4, 7.0, 8.0, 9.0,
        ],
    );
    check(
        "cubic",
        &run("cubic"),
        &[1, 1, 6, 3],
        vec![
            4.0, 5.0, 6.0, 4.816002, 5.8160024, 6.8160014, 5.488, 6.488, 7.488, 6.0519996, 7.052,
            8.052, 6.5439997, 7.544, 8.544001, 7.0, 8.0, 9.0,
        ],
    );
}

/// When the output shape equals the input shape the input is copied, even
/// if a non-1 scale would move the sample points (1.1 * 2 floors to 2).
#[test]
fn resize_same_output_shape_copies_input() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let s = scales(&[1.0, 1.0, 1.1, 1.1]);
    let out = resize(13, mode("linear"), &[Some(&x), None, Some(&s)]).unwrap();
    check_exact("copy", &out, &x);
}

/// A NaN roi coordinate: nearest and linear clamp it to pixel 0; cubic's
/// coefficient lookup finds no entry for a NaN key and uses zero weights,
/// so it outputs 0 (and NaN once `exclude_outside` divides by their zero
/// sum). ORT 1.32.0 values.
#[test]
fn resize_nan_roi() {
    let row = t_f32(&[1, 1, 1, 5], vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    let roi = t_f32(&[8], vec![0.0, 0.0, 0.0, f32::NAN, 1.0, 1.0, 1.0, 0.9]);
    let sz3 = sizes(&[1, 1, 1, 3]);
    let ones = t_f32(&[1, 1, 1, 3], vec![1.0, 1.0, 1.0]);
    for m in ["nearest", "linear"] {
        let out = resize(19, tf_crop(m), &[Some(&row), Some(&roi), None, Some(&sz3)]).unwrap();
        check_exact(m, &out, &ones);
    }
    let x = t_f32(&[1, 1, 3, 3], (1..=9).map(|v| v as f32).collect());
    let sz = sizes(&[1, 1, 3, 4]);
    let cubic = resize(
        19,
        tf_crop("cubic"),
        &[Some(&x), Some(&roi), None, Some(&sz)],
    )
    .unwrap();
    check_exact("cubic", &cubic, &t_f32(&[1, 1, 3, 4], vec![0.0; 12]));
    let mut excl = tf_crop("cubic");
    excl.push(attr_i("exclude_outside", 1));
    let cubic = resize(19, excl, &[Some(&x), Some(&roi), None, Some(&sz)]).unwrap();
    check_exact(
        "cubic exclude_outside",
        &cubic,
        &t_f32(&[1, 1, 3, 4], vec![f32::NAN; 12]),
    );
}

// ---------------------------------------------------------------------------
// Resize: axes (opset 18+).

#[test]
fn resize_axes() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let s = scales(&[2.0, 3.0]);
    let with_axes = |axes: Vec<i64>| vec![attr_s("mode", "nearest"), attr_ints("axes", axes)];
    let neg = resize(19, with_axes(vec![-2, -1]), &[Some(&x), None, Some(&s)]).unwrap();
    assert_eq!(neg.shape(), &[1, 1, 4, 6]);
    assert_err(
        "duplicate after normalizing",
        resize(19, with_axes(vec![2, -2]), &[Some(&x), None, Some(&s)]),
    );
    assert_err(
        "out of range",
        resize(19, with_axes(vec![2, 4]), &[Some(&x), None, Some(&s)]),
    );
    let s4 = scales(&[1.0, 1.0, 2.0, 3.0]);
    assert_err(
        "scales not matching axes",
        resize(19, with_axes(vec![2, 3]), &[Some(&x), None, Some(&s4)]),
    );
    let sz4 = sizes(&[1, 1, 2, 3]);
    assert_err(
        "sizes not matching axes",
        resize(
            19,
            with_axes(vec![2, 3]),
            &[Some(&x), None, None, Some(&sz4)],
        ),
    );
}

/// With `axes`, the roi may list just those axes (`[starts.., ends..]` in
/// axes order), scattered onto the full rank. ORT 1.32.0 values.
#[test]
fn resize_axes_scatter_roi() {
    let x = t_f32(&[1, 1, 3, 3], (1..=9).map(|v| v as f32).collect());
    let mut attrs = tf_crop("nearest");
    attrs.push(attr_ints("axes", vec![3, 2]));
    let roi = t_f32(&[4], vec![0.0, 0.5, 1.0, 1.0]);
    let s = scales(&[2.0, 2.0]);
    let out = resize(19, attrs.clone(), &[Some(&x), Some(&roi), Some(&s)]).unwrap();
    check_exact(
        "per-axis roi",
        &out,
        &t_f32(
            &[1, 1, 6, 6],
            vec![
                4.0, 4.0, 5.0, 5.0, 6.0, 6.0, 4.0, 4.0, 5.0, 5.0, 6.0, 6.0, 4.0, 4.0, 5.0, 5.0,
                6.0, 6.0, 7.0, 7.0, 8.0, 8.0, 9.0, 9.0, 7.0, 7.0, 8.0, 8.0, 9.0, 9.0, 7.0, 7.0,
                8.0, 8.0, 9.0, 9.0,
            ],
        ),
    );
    let bad = t_f32(&[6], vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    assert_err(
        "roi neither 2*rank nor 2*axes",
        resize(19, attrs, &[Some(&x), Some(&bad), Some(&s)]),
    );
}

// ---------------------------------------------------------------------------
// Resize: per-mode rank rules and attribute validation.

#[test]
fn resize_mode_rank_rules() {
    let x4 = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let row = t_f32(&[2], vec![1.0, 2.0]);
    let s1 = scales(&[2.0]);
    assert_err(
        "linear rank 1",
        resize(13, mode("linear"), &[Some(&row), None, Some(&s1)]),
    );
    let batch = scales(&[2.0, 1.0, 1.0, 1.0]);
    assert_err(
        "linear 4-D outer scale",
        resize(13, mode("linear"), &[Some(&x4), None, Some(&batch)]),
    );
    let x6 = t_f32(&[1, 1, 1, 2, 2, 2], (0..8).map(|v| v as f32).collect());
    let s6 = scales(&[1.0, 1.0, 1.0, 2.0, 1.5, 1.0]);
    assert_err(
        "linear rank 6",
        resize(13, mode("linear"), &[Some(&x6), None, Some(&s6)]),
    );
    let x3 = t_f32(&[2, 2, 2], (0..8).map(|v| v as f32).collect());
    let s3 = scales(&[2.0, 1.5, 1.0]);
    assert_err(
        "cubic rank 3",
        resize(13, mode("cubic"), &[Some(&x3), None, Some(&s3)]),
    );
    let nhwc = t_f32(&[1, 2, 2, 2], (0..8).map(|v| v as f32).collect());
    let nhwc_down = scales(&[1.0, 0.5, 1.5, 1.0]);
    assert_err(
        "cubic NHWC downsample",
        resize(13, mode("cubic"), &[Some(&nhwc), None, Some(&nhwc_down)]),
    );
    let scalar = t_f32(&[], vec![3.0]);
    assert_err(
        "rank 0",
        resize(13, mode("nearest"), &[Some(&scalar), None, Some(&s1)]),
    );
}

/// NHWC cubic upsampling runs ORT's antialias kernel, which this crate does
/// not port: it errors rather than return different numbers.
#[test]
fn resize_cubic_nhwc_is_unsupported() {
    let nhwc = t_f32(&[1, 2, 2, 2], (0..8).map(|v| v as f32).collect());
    let up = scales(&[1.0, 2.0, 1.5, 1.0]);
    let r = resize(13, mode("cubic"), &[Some(&nhwc), None, Some(&up)]);
    assert!(
        matches!(r, Err(TurbonnxError::Unsupported { .. })),
        "got {r:?}"
    );
}

#[test]
fn resize_attribute_rules() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let s = scales(&[1.0, 1.0, 2.0, 2.0]);
    let inputs = [Some(&x), None, Some(&s)];
    for m in ["linear", "nearest"] {
        assert_err(
            &format!("exclude_outside with {m}"),
            resize(
                13,
                vec![attr_s("mode", m), attr_i("exclude_outside", 1)],
                &inputs,
            ),
        );
    }
    assert_err("unknown mode", resize(13, mode("bogus"), &inputs));
    assert_err(
        "unknown coordinate mode",
        resize(
            13,
            vec![attr_s("coordinate_transformation_mode", "bogus")],
            &inputs,
        ),
    );
    assert_err(
        "unknown nearest_mode",
        resize(13, vec![attr_s("nearest_mode", "bogus")], &inputs),
    );
    // nearest_mode is only read for mode = nearest.
    resize(
        13,
        vec![attr_s("mode", "linear"), attr_s("nearest_mode", "bogus")],
        &inputs,
    )
    .expect("nearest_mode is ignored for linear");
    assert_err(
        "unknown keep_aspect_ratio_policy",
        resize(
            19,
            vec![attr_s("keep_aspect_ratio_policy", "bogus")],
            &inputs,
        ),
    );
    assert!(matches!(
        resize(9, mode("nearest"), &[Some(&x), Some(&s)]),
        Err(TurbonnxError::Unsupported { .. })
    ));
}

/// `antialias = 1` and a non-stretch `keep_aspect_ratio_policy` applied to
/// `sizes` are not implemented (ORT 1.32.0 runs both): they error instead
/// of returning stretch/non-antialiased numbers. The policy has no effect
/// with `scales`, as in ORT.
#[test]
fn resize_antialias_and_aspect_policy_are_unsupported() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let half = scales(&[1.0, 1.0, 0.5, 0.5]);
    let r = resize(
        19,
        vec![attr_s("mode", "linear"), attr_i("antialias", 1)],
        &[Some(&x), None, Some(&half)],
    );
    assert!(
        matches!(r, Err(TurbonnxError::Unsupported { .. })),
        "got {r:?}"
    );
    resize(
        19,
        vec![attr_s("mode", "linear"), attr_i("antialias", 0)],
        &[Some(&x), None, Some(&half)],
    )
    .expect("antialias = 0");
    let policy = |p: &str| {
        vec![
            attr_s("mode", "nearest"),
            attr_s("keep_aspect_ratio_policy", p),
        ]
    };
    let sz = sizes(&[1, 1, 4, 6]);
    let r = resize(19, policy("not_larger"), &[Some(&x), None, None, Some(&sz)]);
    assert!(
        matches!(r, Err(TurbonnxError::Unsupported { .. })),
        "got {r:?}"
    );
    let out = resize(19, policy("stretch"), &[Some(&x), None, None, Some(&sz)]).unwrap();
    assert_eq!(out.shape(), &[1, 1, 4, 6]);
    let s = scales(&[1.0, 1.0, 2.0, 3.0]);
    let out = resize(19, policy("not_larger"), &[Some(&x), None, Some(&s)]).unwrap();
    assert_eq!(out.shape(), &[1, 1, 4, 6]);
}

/// Output sizes too large to allocate are `Err(Shape)`, never a panic.
/// 2 * 2^62 elements fits `usize` but not an allocation (the byte count
/// passes `isize::MAX`); 2^80 does not even fit `usize`. A merely huge
/// size (say 2^40) would not do: the OS may reserve it lazily.
#[test]
fn resize_huge_output_is_shape_err() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    for m in ["nearest", "linear", "cubic"] {
        for sz in [sizes(&[1, 1, 2, 1 << 62]), sizes(&[1, 1, 1 << 40, 1 << 40])] {
            let r = resize(13, mode(m), &[Some(&x), None, None, Some(&sz)]);
            assert!(matches!(r, Err(TurbonnxError::Shape(_))), "{m}: got {r:?}");
        }
        let s = scales(&[1.0, 1.0, 1e30, 1e30]);
        let r = resize(13, mode(m), &[Some(&x), None, Some(&s)]);
        assert!(matches!(r, Err(TurbonnxError::Shape(_))), "{m}: got {r:?}");
    }
}

/// Past 2^24 a `sizes` length one longer than the input still has an f32
/// ratio of exactly 1. Nearest maps such an axis one-to-one and repeats
/// the last element; linear's batch/channel axes cannot change length, so
/// it errors.
#[test]
fn resize_unit_ratio_sizes_stay_in_bounds() {
    let n = 1usize << 24;
    let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
    let x = t_u8(&[1, n], data.clone());
    let sz = sizes(&[1, n as i64 + 1]);
    let out = resize(13, mode("nearest"), &[Some(&x), None, None, Some(&sz)]).unwrap();
    let Tensor::U8(y) = out else {
        panic!("u8 output");
    };
    assert_eq!(y.shape(), &[1, n + 1]);
    assert_eq!(y[[0, n]], data[n - 1]);
    assert_eq!(y[[0, n - 1]], data[n - 1]);
    let cases = [
        (vec![1, n, 1, 1], vec![1, n as i64 + 1, 1, 2]),
        (vec![1, 1, 1, n], vec![1, 2, 1, n as i64 + 1]),
    ];
    for (shape, want) in cases {
        let x = t_u8(&shape, data.clone());
        let sz = sizes(&want);
        let r = resize(13, mode("linear"), &[Some(&x), None, None, Some(&sz)]);
        assert!(
            matches!(r, Err(TurbonnxError::Shape(_))),
            "{want:?}: got {r:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Resize: ranks other than 4 and the NHWC layout.

/// Nearest on rank 1 and rank 5. ORT 1.32.0 values.
#[test]
fn resize_nearest_other_ranks() {
    let x1 = t_f32(&[3], vec![1.0, 2.0, 3.0]);
    let s1 = scales(&[1.7]);
    let out = resize(13, mode("nearest"), &[Some(&x1), None, Some(&s1)]).unwrap();
    check_exact("rank 1", &out, &t_f32(&[5], vec![1.0, 1.0, 2.0, 3.0, 3.0]));
    let x5 = t_f32(&[1, 2, 1, 2, 3], (0..12).map(|v| v as f32).collect());
    let s5 = scales(&[1.0, 1.5, 2.0, 1.0, 0.7]);
    let out = resize(13, mode("nearest"), &[Some(&x5), None, Some(&s5)]).unwrap();
    check_exact(
        "rank 5",
        &out,
        &t_f32(
            &[1, 3, 2, 2, 2],
            vec![
                0.0, 2.0, 3.0, 5.0, 0.0, 2.0, 3.0, 5.0, 0.0, 2.0, 3.0, 5.0, 0.0, 2.0, 3.0, 5.0,
                6.0, 8.0, 9.0, 11.0, 6.0, 8.0, 9.0, 11.0,
            ],
        ),
    );
}

/// Linear on an NHWC tensor (`scales = [1, h, w, 1]`). ORT 1.32.0 values.
#[test]
fn resize_linear_nhwc() {
    let x = t_f32(&[1, 2, 3, 2], pattern(12));
    let s = scales(&[1.0, 2.0, 1.5, 1.0]);
    let out = resize(13, mode("linear"), &[Some(&x), None, Some(&s)]).unwrap();
    check(
        "linear NHWC",
        &out,
        &[1, 4, 4, 2],
        vec![
            -1.0,
            2.5,
            -0.25,
            0.5,
            0.74999994,
            -1.25,
            1.7499999,
            -0.25000012,
            -1.25,
            2.25,
            -0.5,
            0.25,
            0.4999999,
            -1.5,
            1.4999998,
            -0.5000001,
            -1.75,
            1.75,
            -1.0,
            -0.25,
            -4.4703484e-08,
            -2.0,
            0.9999999,
            -1.0000001,
            -2.0,
            1.5,
            -1.25,
            -0.5,
            -0.25000006,
            -2.25,
            0.7499999,
            -1.2500001,
        ],
    );
}

/// Trilinear on rank 3 and rank 5 (align_corners). ORT 1.32.0 values.
#[test]
fn resize_trilinear() {
    let x3 = t_f32(&[2, 2, 2], (0..8).map(|v| v as f32).collect());
    let s3 = scales(&[2.0, 1.5, 1.0]);
    let out = resize(13, mode("linear"), &[Some(&x3), None, Some(&s3)]).unwrap();
    check(
        "rank 3",
        &out,
        &[4, 3, 2],
        vec![
            0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 3.0, 4.0, 4.0, 5.0, 5.0,
            6.0, 4.0, 5.0, 5.0, 6.0, 6.0, 7.0,
        ],
    );
    let x5 = t_f32(&[1, 1, 2, 2, 3], pattern(12));
    let sz = sizes(&[1, 1, 3, 3, 4]);
    let out = resize(
        13,
        vec![
            attr_s("mode", "linear"),
            attr_s("coordinate_transformation_mode", "align_corners"),
        ],
        &[Some(&x5), None, None, Some(&sz)],
    )
    .unwrap();
    check(
        "rank 5",
        &out,
        &[1, 1, 3, 3, 4],
        vec![
            -1.0,
            1.3333335,
            1.8333333,
            0.5,
            -1.25,
            1.0833335,
            1.5833333,
            0.25,
            -1.5,
            0.8333334,
            1.3333333,
            0.0,
            -1.5,
            0.83333343,
            1.3333333,
            0.0,
            -1.75,
            0.5833335,
            1.0833333,
            -0.25,
            -2.0,
            0.33333343,
            0.83333313,
            -0.5,
            -2.0,
            0.33333337,
            0.83333325,
            -0.5,
            -2.25,
            0.083333395,
            0.58333325,
            -0.75,
            -2.5,
            -0.16666661,
            0.33333325,
            -1.0,
        ],
    );
}

// ---------------------------------------------------------------------------
// Resize: element types.

/// ORT registers Resize for f32, i32, i8 and u8 only.
#[test]
fn resize_unregistered_dtypes_are_type_err() {
    let s = scales(&[1.0, 1.0, 2.0, 2.0]);
    for x in [
        t_f64(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]),
        t_i64(&[1, 1, 2, 2], vec![1, 2, 3, 4]),
        t_bool(&[1, 1, 2, 2], vec![true, false, true, false]),
    ] {
        assert_type_err(
            &format!("{:?}", x.dtype()),
            resize(13, mode("nearest"), &[Some(&x), None, Some(&s)]),
        );
    }
}

#[test]
fn resize_integer_nearest() {
    let s = scales(&[1.0, 1.0, 2.0, 2.0]);
    let blocks = [1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4];
    let cases = [
        (
            t_i32(&[1, 1, 2, 2], vec![1, 2, 3, 4]),
            t_i32(&[1, 1, 4, 4], blocks.to_vec()),
        ),
        (
            t_i8(&[1, 1, 2, 2], vec![1, 2, 3, 4]),
            t_i8(&[1, 1, 4, 4], blocks.iter().map(|&v| v as i8).collect()),
        ),
        (
            t_u8(&[1, 1, 2, 2], vec![1, 2, 3, 4]),
            t_u8(&[1, 1, 4, 4], blocks.iter().map(|&v| v as u8).collect()),
        ),
    ];
    for (x, want) in cases {
        let out = resize(13, mode("nearest"), &[Some(&x), None, Some(&s)]).unwrap();
        check_exact(&format!("{:?}", x.dtype()), &out, &want);
    }
}

/// Integer linear blends in f32 and truncates toward zero. ORT 1.32.0
/// values.
#[test]
fn resize_integer_linear_truncates() {
    let x = t_i32(&[2, 2], vec![-7, 3, 5, -2]);
    let s = scales(&[1.5, 2.0]);
    let out = resize(13, mode("linear"), &[Some(&x), None, Some(&s)]).unwrap();
    check_exact(
        "i32 2-D linear",
        &out,
        &t_i32(&[3, 4], vec![-7, -4, 0, 3, -1, 0, 0, 0, 5, 3, 0, -2]),
    );
}

/// NHWC int8/uint8 linear blends in 2^-20 fixed point, which differs from
/// the f32 blend NCHW uses by one in a few places (the NCHW results would
/// be 42 and 3/-44/34/68 there). ORT 1.32.0 values.
#[test]
fn resize_nhwc_8bit_linear_fixed_point() {
    let s = scales(&[1.0, 1.5, 2.5, 1.0]);
    let x = t_u8(&[1, 2, 2, 1], vec![240, 0, 19, 249]);
    let out = resize(13, mode("linear"), &[Some(&x), None, Some(&s)]).unwrap();
    check_exact(
        "u8 NHWC",
        &out,
        &t_u8(
            &[1, 3, 5, 1],
            vec![
                240, 216, 120, 24, 0, 129, 129, 127, 125, 124, 19, 41, 134, 225, 249,
            ],
        ),
    );
    let x = t_i8(&[1, 2, 2, 1], vec![113, -52, -93, -48]);
    let out = resize(13, mode("linear"), &[Some(&x), None, Some(&s)]).unwrap();
    check_exact(
        "i8 NHWC",
        &out,
        &t_i8(
            &[1, 3, 5, 1],
            vec![
                113, 96, 30, -35, -52, 10, 4, -20, -43, -50, -93, -88, -70, -52, -48,
            ],
        ),
    );
}

/// Cubic is f32-only in ORT: an integer input errors once it would really
/// resample, but the copy and empty-output paths still succeed.
#[test]
fn resize_integer_cubic() {
    let x = t_i32(&[1, 1, 2, 2], vec![1, 2, 3, 4]);
    let up = scales(&[1.0, 1.0, 2.0, 2.0]);
    assert_type_err(
        "i32 cubic",
        resize(13, mode("cubic"), &[Some(&x), None, Some(&up)]),
    );
    let same = scales(&[1.0, 1.0, 1.2, 1.2]);
    let out = resize(13, mode("cubic"), &[Some(&x), None, Some(&same)]).unwrap();
    check_exact("i32 cubic copy", &out, &x);
    let tiny = scales(&[1.0, 1.0, 0.3, 1.0]);
    let out = resize(13, mode("cubic"), &[Some(&x), None, Some(&tiny)]).unwrap();
    assert_eq!(out.shape(), &[1, 1, 0, 2]);
}

/// `extrapolation_value` converts like ORT's `static_cast<T>(float)` on
/// this platform: f32 -> i32 saturates, i8/u8 keep the low byte of that
/// i32. ORT 1.32.0 values.
#[test]
fn resize_extrapolation_value_integer_cast() {
    let roi = t_f32(&[8], vec![0.0, 0.0, -0.5, -0.5, 1.0, 1.0, 1.5, 1.5]);
    let sz = sizes(&[1, 1, 4, 4]);
    let run = |m: &str, x: &Tensor, v: f32| {
        let mut a = tf_crop(m);
        a.push(attr_f("extrapolation_value", v));
        resize(13, a, &[Some(x), Some(&roi), None, Some(&sz)]).unwrap()
    };
    let frame = |e: i64, inner: [i64; 4]| -> Vec<i64> {
        vec![
            e, e, e, e, e, inner[0], inner[1], e, e, inner[2], inner[3], e, e, e, e, e,
        ]
    };
    let x8: Vec<i8> = (1..=9).collect();
    let i8x = t_i8(&[1, 1, 3, 3], x8.clone());
    let u8x = t_u8(&[1, 1, 3, 3], x8.iter().map(|&v| v as u8).collect());
    let i32x = t_i32(&[1, 1, 3, 3], x8.iter().map(|&v| v as i32).collect());
    let as_i8 = |v: Vec<i64>| t_i8(&[1, 1, 4, 4], v.into_iter().map(|e| e as i8).collect());
    let as_u8 = |v: Vec<i64>| t_u8(&[1, 1, 4, 4], v.into_iter().map(|e| e as u8).collect());
    check_exact(
        "i8 300",
        &run("nearest", &i8x, 300.0),
        &as_i8(frame(44, [1, 3, 7, 9])),
    );
    check_exact(
        "i8 -1.7",
        &run("nearest", &i8x, -1.7),
        &as_i8(frame(-1, [1, 3, 7, 9])),
    );
    check_exact(
        "u8 -1.7",
        &run("nearest", &u8x, -1.7),
        &as_u8(frame(255, [1, 3, 7, 9])),
    );
    check_exact(
        "i32 3e9",
        &run("nearest", &i32x, 3e9),
        &t_i32(
            &[1, 1, 4, 4],
            frame(i64::from(i32::MAX), [1, 3, 7, 9])
                .into_iter()
                .map(|e| e as i32)
                .collect(),
        ),
    );
    check_exact(
        "u8 linear 300",
        &run("linear", &u8x, 300.0),
        &as_u8(frame(44, [2, 3, 6, 7])),
    );
}

// ---------------------------------------------------------------------------
// GridSample.

/// Bilinear, zeros padding, `align_corners = 0` on [[1,2],[3,4]]. With
/// `ix = ((gx + 1) * 2 - 1) / 2`:
/// - (0, 0) samples (0.5, 0.5): the mean, 2.5;
/// - (-1, -1) samples (-0.5, -0.5): only pixel (0,0) is inside, weight
///   0.25, so 0.25;
/// - (1, 1) samples (1.5, 1.5): only pixel (1,1) = 4 at weight 0.25, so 1;
/// - (-2, 0), (1.5, 0) and (0, 3) land a full pixel or more outside, so
///   every neighbour is padding: 0.
#[test]
fn gridsample_bilinear_zeros() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let grid = t_f32(
        &[1, 2, 3, 2],
        vec![
            0.0, 0.0, -1.0, -1.0, 1.0, 1.0, -2.0, 0.0, 1.5, 0.0, 0.0, 3.0,
        ],
    );
    let out = run_node(
        "GridSample",
        16,
        vec![
            attr_s("mode", "bilinear"),
            attr_s("padding_mode", "zeros"),
            attr_i("align_corners", 0),
        ],
        vec![x, grid],
        1,
    )
    .unwrap();
    check_exact(
        "bilinear zeros",
        &out[0],
        &t_f32(&[1, 1, 2, 3], vec![2.5, 0.25, 1.0, 0.0, 0.0, 0.0]),
    );
}

/// Grid points far outside the image, NaN and +-inf (which sample the
/// border's low corner), for every mode/padding/align_corners combination.
/// ORT 1.32.0 values.
#[test]
fn gridsample_modes_and_padding() {
    let x = t_f32(&[1, 1, 3, 4], (1..=12).map(|v| v as f32).collect());
    let grid = t_f32(
        &[1, 3, 4, 2],
        vec![
            0.3,
            -0.2,
            -3.7,
            0.1,
            5.2,
            -4.4,
            1e10,
            0.5,
            -1e30,
            2.0,
            f32::NAN,
            0.1,
            f32::INFINITY,
            0.2,
            0.2,
            f32::NEG_INFINITY,
            0.99,
            1.01,
            -1.13,
            0.77,
            2.6,
            -2.6,
            1e19,
            -1e19,
        ],
    );
    let cases: [(&str, &str, i64, [f32; 12]); 12] = [
        (
            "bilinear",
            "zeros",
            0,
            [
                5.9, 0.0, 0.0, 0.0, 0.0, 2.8000002, 3.1000001, 1.45, 3.0264008, 1.8252002, 0.0,
                0.25,
            ],
        ),
        (
            "bilinear",
            "zeros",
            1,
            [
                6.15, 0.0, 0.0, 0.0, 0.0, 5.4, 5.8, 2.8, 11.86515, 6.5044003, 0.0, 1.0,
            ],
        ),
        (
            "bilinear",
            "border",
            0,
            [
                5.9, 5.6000004, 4.0, 0.0, 9.0, 5.6000004, 6.2000003, 2.9, 12.0, 9.0, 4.0, 1.0,
            ],
        ),
        (
            "bilinear",
            "border",
            1,
            [
                6.15, 5.4, 4.0, 0.0, 9.0, 5.4, 5.8, 2.8, 11.985001, 8.08, 4.0, 1.0,
            ],
        ),
        (
            "bilinear",
            "reflection",
            0,
            [
                5.9, 7.7000003, 5.5999985, 0.0, 5.0, 5.6000004, 6.2000003, 2.9, 12.0, 9.0, 8.9, 1.0,
            ],
        ),
        (
            "bilinear",
            "reflection",
            1,
            [
                6.15, 7.35, 6.1000004, 0.0, 5.0, 5.4, 5.8, 2.8, 11.945001, 8.275, 8.0, 1.0,
            ],
        ),
        (
            "nearest",
            "zeros",
            0,
            [7.0, 0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 3.0, 0.0, 0.0, 0.0, 1.0],
        ),
        (
            "nearest",
            "zeros",
            1,
            [7.0, 0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 3.0, 12.0, 9.0, 0.0, 1.0],
        ),
        (
            "nearest",
            "border",
            0,
            [7.0, 5.0, 4.0, 12.0, 9.0, 5.0, 5.0, 3.0, 12.0, 9.0, 4.0, 1.0],
        ),
        (
            "nearest",
            "border",
            1,
            [7.0, 5.0, 4.0, 12.0, 9.0, 5.0, 5.0, 3.0, 12.0, 9.0, 4.0, 1.0],
        ),
        (
            "nearest",
            "reflection",
            0,
            [7.0, 7.0, 4.0, 12.0, 5.0, 5.0, 5.0, 3.0, 12.0, 9.0, 9.0, 1.0],
        ),
        (
            "nearest",
            "reflection",
            1,
            [7.0, 7.0, 8.0, 9.0, 5.0, 5.0, 5.0, 3.0, 12.0, 9.0, 10.0, 1.0],
        ),
    ];
    for (m, padding, align, want) in cases {
        let out = grid_sample(
            16,
            vec![
                attr_s("mode", m),
                attr_s("padding_mode", padding),
                attr_i("align_corners", align),
            ],
            &x,
            &grid,
        )
        .unwrap();
        check(
            &format!("{m} {padding} align_corners={align}"),
            &out,
            &[1, 1, 3, 4],
            want.to_vec(),
        );
    }
}

/// f64 runs at opset 20+ (ORT registers no f64 kernel for opsets 16-19).
/// Same far-out grid as above. ORT 1.32.0 values.
#[test]
fn gridsample_f64() {
    let x = t_f64(&[1, 1, 3, 4], (1..=12).map(f64::from).collect());
    let grid = t_f64(
        &[1, 3, 4, 2],
        vec![
            0.3,
            -0.2,
            -3.7,
            0.1,
            5.2,
            -4.4,
            1e10,
            0.5,
            -1e30,
            2.0,
            f64::NAN,
            0.1,
            f64::INFINITY,
            0.2,
            0.2,
            f64::NEG_INFINITY,
            0.99,
            1.01,
            -1.13,
            0.77,
            2.6,
            -2.6,
            1e19,
            -1e19,
        ],
    );
    let out = grid_sample(
        20,
        vec![
            attr_s("mode", "linear"),
            attr_s("padding_mode", "reflection"),
        ],
        &x,
        &grid,
    )
    .unwrap();
    assert_close(
        "f64 linear reflection",
        &out,
        &t_f64(
            &[1, 1, 3, 4],
            vec![
                5.9,
                7.7,
                5.599999999999998,
                9.5,
                5.0,
                5.6000000000000005,
                6.199999999999999,
                2.9,
                12.0,
                9.0,
                8.900000000000002,
                1.0,
            ],
        ),
        1e-12,
        1e-12,
    );
    assert_type_err("f64 at opset 16", grid_sample(16, vec![], &x, &grid));
}

/// Nearest rounds half to even: with align_corners on a 6-wide row, grid
/// x = -0.8, -0.4, 0, 0.4 lands on 0.5, 1.5, 2.5, 3.5. ORT 1.32.0 values.
#[test]
fn gridsample_nearest_rounds_half_to_even() {
    let x = t_f32(&[1, 1, 1, 6], (1..=6).map(|v| v as f32).collect());
    let grid = t_f32(
        &[1, 1, 4, 2],
        vec![-0.8, 0.0, -0.4, 0.0, 0.0, 0.0, 0.4, 0.0],
    );
    let out = grid_sample(
        16,
        vec![attr_s("mode", "nearest"), attr_i("align_corners", 1)],
        &x,
        &grid,
    )
    .unwrap();
    check_exact(
        "ties",
        &out,
        &t_f32(&[1, 1, 1, 4], vec![1.0, 3.0, 3.0, 5.0]),
    );
}

/// Far from the image ORT's arm64 build fuses both the denormalise
/// (`(n + 1) * len - 1`) and the reflection remainder; unfused, (-1e10,
/// 1e10) lands on pixel 0 instead. ORT 1.32.0 value.
#[test]
fn gridsample_far_reflection_matches_fused_arithmetic() {
    let x = t_f32(&[1, 1, 3, 4], (0..12).map(|v| v as f32).collect());
    let grid = t_f32(&[1, 1, 1, 2], vec![-1e10, 1e10]);
    let out = grid_sample(
        16,
        vec![
            attr_s("mode", "nearest"),
            attr_s("padding_mode", "reflection"),
        ],
        &x,
        &grid,
    )
    .unwrap();
    check_exact("nearest", &out, &t_f32(&[1, 1, 1, 1], vec![8.0]));
}

/// A one-pixel-wide image under align_corners has a zero reflection range:
/// reflection then pins every sample to the low border. ORT 1.32.0 values.
#[test]
fn gridsample_reflection_zero_range() {
    let x = t_f32(&[1, 1, 2, 1], vec![5.0, 6.0]);
    let grid = t_f32(&[1, 1, 3, 2], vec![0.7, 0.3, -2.5, -0.9, 3.0, 1.0]);
    let attrs = |m: &str| {
        vec![
            attr_s("mode", m),
            attr_s("padding_mode", "reflection"),
            attr_i("align_corners", 1),
        ]
    };
    let out = grid_sample(16, attrs("bilinear"), &x, &grid).unwrap();
    check("bilinear", &out, &[1, 1, 1, 3], vec![5.65, 5.05, 6.0]);
    let out = grid_sample(16, attrs("nearest"), &x, &grid).unwrap();
    check_exact("nearest", &out, &t_f32(&[1, 1, 1, 3], vec![6.0, 5.0, 6.0]));
}

/// Batches and channels: each batch item samples its own grid, every
/// channel shares it. ORT 1.32.0 values.
#[test]
fn gridsample_batches_and_channels() {
    let x = t_f32(&[2, 2, 2, 3], (0..24).map(|v| v as f32).collect());
    let grid = t_f32(
        &[2, 1, 2, 2],
        vec![-0.5, 0.5, 0.25, -0.75, 1.0, 1.0, 0.9, -0.1],
    );
    let out = grid_sample(16, vec![], &x, &grid).unwrap();
    check(
        "N=2 C=2",
        &out,
        &[2, 2, 1, 2],
        vec![
            3.25, 1.03125, 9.25, 5.53125, 4.25, 9.880001, 5.75, 13.780002,
        ],
    );
}

#[test]
fn gridsample_mode_names_follow_opset() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let grid = t_f32(&[1, 1, 1, 2], vec![0.0, 0.0]);
    let mean = t_f32(&[1, 1, 1, 1], vec![2.5]);
    for (opset, m) in [(16, "bilinear"), (20, "linear"), (22, "linear")] {
        let out = grid_sample(opset, vec![attr_s("mode", m)], &x, &grid).unwrap();
        check_exact(&format!("opset {opset} {m}"), &out, &mean);
        let out = grid_sample(opset, vec![], &x, &grid).unwrap();
        check_exact(&format!("opset {opset} default"), &out, &mean);
    }
    assert_err(
        "linear at opset 16",
        grid_sample(16, vec![attr_s("mode", "linear")], &x, &grid),
    );
    assert_err(
        "bilinear at opset 20",
        grid_sample(20, vec![attr_s("mode", "bilinear")], &x, &grid),
    );
    assert_err(
        "unknown mode",
        grid_sample(16, vec![attr_s("mode", "bogus")], &x, &grid),
    );
    assert_err(
        "unknown padding",
        grid_sample(16, vec![attr_s("padding_mode", "bogus")], &x, &grid),
    );
    assert!(matches!(
        grid_sample(15, vec![], &x, &grid),
        Err(TurbonnxError::Unsupported { .. })
    ));
}

/// Any non-zero `align_corners` means true. ORT 1.32.0 values.
#[test]
fn gridsample_align_corners_nonzero_is_true() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let grid = t_f32(
        &[1, 2, 3, 2],
        vec![
            0.0, 0.0, -1.0, -1.0, 1.0, 1.0, -2.0, 0.0, 1.5, 0.0, 0.0, 3.0,
        ],
    );
    let want = t_f32(&[1, 1, 2, 3], vec![2.5, 1.0, 4.0, 1.0, 2.25, 0.0]);
    for v in [2, -1] {
        let out = grid_sample(16, vec![attr_i("align_corners", v)], &x, &grid).unwrap();
        check_exact(&format!("align_corners={v}"), &out, &want);
    }
}

#[test]
fn gridsample_shape_rules() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let grid = |shape: &[usize]| t_f32(shape, vec![0.0; shape.iter().product()]);
    assert_err(
        "batch mismatch",
        grid_sample(16, vec![], &x, &grid(&[2, 2, 3, 2])),
    );
    assert_err(
        "zero spatial dim",
        grid_sample(
            16,
            vec![],
            &t_f32(&[1, 1, 0, 2], vec![]),
            &grid(&[1, 2, 3, 2]),
        ),
    );
    assert_err(
        "grid last dim",
        grid_sample(16, vec![], &x, &grid(&[1, 2, 3, 3])),
    );
    assert_err("grid rank", grid_sample(16, vec![], &x, &grid(&[2, 3, 2])));
    assert_err(
        "input rank 3",
        grid_sample(
            16,
            vec![],
            &t_f32(&[1, 2, 2], vec![0.0; 4]),
            &grid(&[1, 2, 1]),
        ),
    );
    let empty_n = grid_sample(
        16,
        vec![],
        &t_f32(&[0, 1, 2, 2], vec![]),
        &grid(&[0, 2, 3, 2]),
    )
    .unwrap();
    assert_eq!(empty_n.shape(), &[0, 1, 2, 3]);
    let empty_c = grid_sample(
        16,
        vec![],
        &t_f32(&[1, 0, 2, 2], vec![]),
        &grid(&[1, 2, 3, 2]),
    )
    .unwrap();
    assert_eq!(empty_c.shape(), &[1, 0, 2, 3]);
    let empty_h = grid_sample(16, vec![], &x, &grid(&[1, 0, 3, 2])).unwrap();
    assert_eq!(empty_h.shape(), &[1, 1, 0, 3]);
}

#[test]
fn gridsample_dtype_rules() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let grid64 = t_f64(&[1, 1, 1, 2], vec![0.0, 0.0]);
    assert_type_err("mixed dtypes", grid_sample(20, vec![], &x, &grid64));
    let xi = t_i32(&[1, 1, 2, 2], vec![1, 2, 3, 4]);
    let grid = t_f32(&[1, 1, 1, 2], vec![0.0, 0.0]);
    assert_type_err("i32 input", grid_sample(16, vec![], &xi, &grid));
}

/// Cubic mode and 5-D (volumetric) inputs are not implemented.
#[test]
fn gridsample_cubic_and_volumetric_are_unsupported() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let grid = t_f32(&[1, 1, 1, 2], vec![0.0, 0.0]);
    let r = grid_sample(20, vec![attr_s("mode", "cubic")], &x, &grid);
    assert!(
        matches!(r, Err(TurbonnxError::Unsupported { .. })),
        "got {r:?}"
    );
    let r = grid_sample(16, vec![attr_s("mode", "bicubic")], &x, &grid);
    assert!(
        matches!(r, Err(TurbonnxError::Unsupported { .. })),
        "got {r:?}"
    );
    let x5 = t_f32(&[1, 1, 2, 2, 2], vec![0.0; 8]);
    let grid5 = t_f32(&[1, 1, 1, 1, 3], vec![0.0; 3]);
    let r = grid_sample(20, vec![], &x5, &grid5);
    assert!(
        matches!(r, Err(TurbonnxError::Unsupported { .. })),
        "got {r:?}"
    );
}

// Integer linear Resize truncates its float blend, so the blend's
// rounding must match ORT's arm64 build exactly (fused multiply-adds, see
// `linear.rs`'s `fma_blend`). Each case below is one where a plain
// multiply-then-add order is off by one from ORT 1.32.0.

#[test]
fn resize_linear_int8_2d_matches_ort_fma_order() {
    let x = t_i8(&[1, 1, 2, 3], vec![-49, -127, -118, -77, 14, 117]);
    let y = resize(
        19,
        vec![
            attr_s("mode", "linear"),
            attr_s("coordinate_transformation_mode", "half_pixel"),
        ],
        &[Some(&x), None, Some(&scales(&[1.0, 1.0, 0.75, 2.0]))],
    )
    .expect("integer linear Resize");
    let want = t_i8(&[1, 1, 1, 6], vec![-53, -66, -91, -97, -85, -78]);
    check_exact("2d", &y, &want);
}

#[test]
fn resize_linear_int8_trilinear_matches_ort_fma_order() {
    let x = t_i8(
        &[1, 1, 2, 2, 3],
        vec![14, 126, 77, 18, 76, -6, 0, 76, 108, -28, -38, -95],
    );
    let y = resize(
        19,
        vec![
            attr_s("mode", "linear"),
            attr_s("coordinate_transformation_mode", "align_corners"),
        ],
        &[Some(&x), None, Some(&scales(&[1.0, 1.0, 1.5, 1.5, 1.5]))],
    )
    .expect("integer linear Resize");
    let want = t_i8(
        &[1, 1, 3, 3, 4],
        vec![
            14, 88, 109, 77, 16, 72, 79, 35, 18, 56, 48, -6, 7, 69, 98, 92, 1, 40, 46, 21, -5, 10,
            -4, -50, 0, 50, 86, 108, -14, 8, 14, 6, -28, -34, -57, -95,
        ],
    );
    check_exact("tri", &y, &want);
}

#[test]
fn resize_linear_int32_channels_last_matches_ort_fma_order() {
    let x = t_i32(
        &[1, 2, 4, 2],
        vec![
            -76, 52, 39, -69, 66, 7, 57, 47, -116, 86, 61, -53, -14, 2, 124, -112,
        ],
    );
    let y = resize(
        19,
        vec![
            attr_s("mode", "linear"),
            attr_s("coordinate_transformation_mode", "pytorch_half_pixel"),
        ],
        &[Some(&x), None, Some(&scales(&[1.0, 2.5, 2.0, 1.0]))],
    )
    .expect("integer linear Resize");
    let want = t_i32(
        &[1, 5, 8, 2],
        vec![
            -76, 52, -47, 21, 10, -38, 45, -50, 59, -12, 63, 17, 59, 37, 57, 47, -80, 55, -49, 24,
            10, -36, 45, -48, 53, -11, 59, 12, 62, 24, 63, 31, -96, 69, -59, 36, 13, -28, 44, -44,
            32, -11, 42, -4, 74, -23, 90, -32, -112, 82, -69, 48, 16, -20, 42, -40, 10, -11, 24,
            -22, 86, -71, 117, -96, -116, 86, -71, 51, 16, -18, 42, -39, 4, -11, 20, -26, 89, -83,
            124, -112,
        ],
    );
    check_exact("nhwc", &y, &want);
}

#[test]
fn resize_linear_int8_tf_crop_and_resize_matches_ort_fma_order() {
    let x = t_i8(
        &[1, 4, 2, 2],
        vec![
            -5, -102, 54, 100, -115, 101, -110, 93, 79, 62, -16, -96, 122, 101, 88, 115,
        ],
    );
    let roi = t_f32(&[8], vec![0.0, 0.1, 0.2, 0.0, 1.0, 0.9, 0.8, 1.0]);
    let y = resize(
        19,
        tf_crop("linear"),
        &[Some(&x), Some(&roi), Some(&scales(&[1.0, 0.75, 1.5, 1.0]))],
    )
    .expect("integer linear Resize");
    let want = t_i8(
        &[1, 3, 3, 2],
        vec![
            -29, -13, -16, 28, -3, 70, -27, 65, -40, 40, -54, 15, 98, 81, 82, 70, 67, 59,
        ],
    );
    check_exact("tfcrop", &y, &want);
}

/// `B/repro.py`'s case: opset 13, sizes [2, 4], asymmetric.
#[test]
fn resize_linear_uint8_sizes_matches_ort_fma_order() {
    let x = t_u8(&[2, 7], [0, 10, 20, 30, 40, 50, 60].repeat(2));
    let y = resize(
        13,
        vec![
            attr_s("mode", "linear"),
            attr_s("coordinate_transformation_mode", "asymmetric"),
        ],
        &[Some(&x), None, None, Some(&sizes(&[2, 4]))],
    )
    .expect("integer linear Resize");
    check_exact("u8 sizes", &y, &t_u8(&[2, 4], [0, 17, 34, 52].repeat(2)));
}

/// A 1 TiB output from a 1-element input is refused by the per-tensor
/// byte cap before anything is allocated.
#[test]
fn resize_to_a_terabyte_is_refused_by_the_byte_cap() {
    let x = t_f32(&[1, 1, 1, 1], vec![1.0]);
    let start = std::time::Instant::now();
    let err = resize(
        13,
        mode("linear"),
        &[Some(&x), None, None, Some(&sizes(&[1, 1, 524288, 524288]))],
    )
    .expect_err("a 1 TiB Resize output must be refused");
    assert!(
        matches!(
            &err,
            TurbonnxError::Budget {
                kind: turbonnx_onnx::BudgetKind::Tensor,
                ..
            }
        ) && err.to_string().contains("TURBONNX_MAX_TENSOR_BYTES"),
        "{err:?}"
    );
    assert!(start.elapsed().as_secs() < 2, "took {:?}", start.elapsed());
}

/// Found by the fuzz smoke test: scales that make an output of no elements whose other dims
/// multiply past `isize::MAX` (`[0, 1, 2^32, 2^32]`) are an error, not ndarray's panic.
#[test]
fn an_empty_output_with_huge_dims_is_an_error_not_a_panic() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0; 4]);
    let roi = t_f32(&[0], vec![]);
    let big = (1u64 << 31) as f32;
    let scales = t_f32(&[4], vec![0.5, 1.0, big, big]);
    let err = run_node("Resize", 13, vec![], vec![x, roi, scales], 1)
        .expect_err("an output of 2^64 non-zero elements");
    let msg = err.to_string();
    assert!(
        msg.contains("overflow") && !msg.contains("panicked"),
        "{msg}"
    );
}
