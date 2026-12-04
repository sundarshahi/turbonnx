//! Task 8: Conv, ConvTranspose, MaxPool, AveragePool.

mod common;

use common::{assert_close, run_node, run_node_tests, t_f32};
use turbonnx_onnx::onnx::AttributeProto;

/// Every op this task adds, per the task brief.
const OPS: &[&str] = &["Conv", "ConvTranspose", "MaxPool", "AveragePool"];

#[test]
fn node_tests_pass() {
    let summary = run_node_tests(Some(OPS));
    println!(
        "conv family: active {}, passed {}, known-gap {}, inactive {}, blocked {}",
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

/// group = C (depthwise): [1,4,5,5] with weights [4,1,3,3], no padding,
/// matched against a naive direct convolution.
#[test]
fn conv_depthwise_groups() {
    let (c, h, w) = (4usize, 5usize, 5usize);
    let x_data: Vec<f32> = (0..c * h * w).map(|i| (i % 7) as f32 - 3.0).collect();
    let k_data: Vec<f32> = (0..c * 3 * 3).map(|i| (i % 5) as f32 * 0.1 - 0.2).collect();
    let x = t_f32(&[1, c, h, w], x_data.clone());
    let kernel = t_f32(&[c, 1, 3, 3], k_data.clone());

    let out = run_node(
        "Conv",
        13,
        vec![attr_i("group", c as i64)],
        vec![x, kernel],
        1,
    )
    .expect("depthwise Conv");
    let (oh, ow) = (h - 2, w - 2);
    assert_eq!(out[0].shape(), &[1, c, oh, ow]);

    let mut want = vec![0.0f32; c * oh * ow];
    for ch in 0..c {
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = 0.0f32;
                for ky in 0..3 {
                    for kx in 0..3 {
                        let iy = oy + ky;
                        let ix = ox + kx;
                        acc += x_data[ch * h * w + iy * w + ix] * k_data[ch * 9 + ky * 3 + kx];
                    }
                }
                want[ch * oh * ow + oy * ow + ox] = acc;
            }
        }
    }
    assert_close(
        "conv depthwise groups",
        &out[0],
        &t_f32(&[1, c, oh, ow], want),
        1e-4,
        1e-5,
    );
}

/// `auto_pad = SAME_UPPER`: input [1,1,5,5], kernel 2x2, stride 1 gives a
/// 5x5 output, matching the padding split `conv_attributes.h` computes
/// (pad_needed = 1, pad_head = 0, pad_tail = 1 for SAME_UPPER).
#[test]
fn conv_auto_pad_same_upper() {
    let x_data: Vec<f32> = (0..25).map(|i| i as f32).collect();
    let x = t_f32(&[1, 1, 5, 5], x_data.clone());
    let kernel = t_f32(&[1, 1, 2, 2], vec![1.0, 1.0, 1.0, 1.0]);

    let out = run_node(
        "Conv",
        13,
        vec![attr_s("auto_pad", "SAME_UPPER")],
        vec![x, kernel],
        1,
    )
    .expect("Conv SAME_UPPER");
    assert_eq!(out[0].shape(), &[1, 1, 5, 5]);

    // pad_head = 0, pad_tail = 1 on both spatial dims: every output pixel
    // sums the 2x2 window starting at (oy,ox), with a zero contribution for
    // any index that falls past the real 5x5 input (the padded tail row/col).
    let get = |y: i64, x: i64| -> f32 {
        if (0..5).contains(&y) && (0..5).contains(&x) {
            x_data[(y * 5 + x) as usize]
        } else {
            0.0
        }
    };
    let mut want = vec![0.0f32; 25];
    for oy in 0..5i64 {
        for ox in 0..5i64 {
            want[(oy * 5 + ox) as usize] =
                get(oy, ox) + get(oy, ox + 1) + get(oy + 1, ox) + get(oy + 1, ox + 1);
        }
    }
    assert_close(
        "conv auto_pad same_upper",
        &out[0],
        &t_f32(&[1, 1, 5, 5], want),
        1e-4,
        1e-5,
    );
}

/// `ConvTranspose` with stride 2 and `output_padding = [1,1]`: the expected
/// shape and values are built with a naive scatter loop (the inverse of
/// im2col: each input pixel, times the kernel, is added into the output at
/// the strided location).
#[test]
fn conv_transpose_output_padding() {
    let x_data = vec![1.0f32, 2.0, 3.0, 4.0]; // [1,1,2,2]
    let x = t_f32(&[1, 1, 2, 2], x_data.clone());
    let k_data: Vec<f32> = (0..9).map(|i| i as f32 + 1.0).collect(); // [1,1,3,3]
    let kernel = t_f32(&[1, 1, 3, 3], k_data.clone());

    let out = run_node(
        "ConvTranspose",
        13,
        vec![
            attr_ints("strides", vec![2, 2]),
            attr_ints("output_padding", vec![1, 1]),
        ],
        vec![x, kernel],
        1,
    )
    .expect("ConvTranspose output_padding");

    // out = (in-1)*stride + output_padding + kernel = 1*2+1+3 = 6
    assert_eq!(out[0].shape(), &[1, 1, 6, 6]);

    let mut want = vec![0.0f32; 36];
    for iy in 0..2usize {
        for ix in 0..2usize {
            let v = x_data[iy * 2 + ix];
            for ky in 0..3usize {
                for kx in 0..3usize {
                    let oy = iy * 2 + ky;
                    let ox = ix * 2 + kx;
                    want[oy * 6 + ox] += v * k_data[ky * 3 + kx];
                }
            }
        }
    }
    assert_close(
        "conv_transpose output_padding",
        &out[0],
        &t_f32(&[1, 1, 6, 6], want),
        1e-4,
        1e-5,
    );
}

/// [1,1,5,5], kernel 2x2, stride 2, `ceil_mode = 1` gives a 3x3 output
/// (`floor` would give 2x2).
#[test]
fn maxpool_ceil_mode() {
    let x_data: Vec<f32> = (0..25).map(|i| i as f32).collect();
    let x = t_f32(&[1, 1, 5, 5], x_data);

    let out = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_ints("strides", vec![2, 2]),
            attr_i("ceil_mode", 1),
        ],
        vec![x],
        1,
    )
    .expect("MaxPool ceil_mode");
    assert_eq!(out[0].shape(), &[1, 1, 3, 3]);

    // Row/col 4 (the last row/col) only has itself in its "window" (the
    // other 3 cells of a 2x2 kernel starting at 4 fall outside the 5x5
    // input), so e.g. the bottom-right corner is just x[4,4] = 24.
    let want = t_f32(
        &[1, 1, 3, 3],
        vec![6.0, 8.0, 9.0, 16.0, 18.0, 19.0, 21.0, 23.0, 24.0],
    );
    assert_close("maxpool ceil_mode", &out[0], &want, 1e-5, 1e-6);
}

/// The corner value differs between `count_include_pad = 0` and `= 1`, as
/// hand-computed: a 1x1 input, kernel 2x2, pad 1 on every side -- every one
/// of the 4 output windows contains the single real value exactly once
/// (paired with a different corner of the kernel each time), so
/// `count_include_pad = 0` divides by that one real cell (value unchanged,
/// 8.0) while `= 1` divides by the full 2x2 kernel (8.0 / 4 = 2.0).
#[test]
fn averagepool_count_include_pad() {
    let x = t_f32(&[1, 1, 1, 1], vec![8.0]);

    let excl = run_node(
        "AveragePool",
        11,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_ints("pads", vec![1, 1, 1, 1]),
        ],
        vec![x.clone()],
        1,
    )
    .expect("AveragePool exclude pad");
    assert_close(
        "averagepool exclude_pad corner",
        &excl[0],
        &t_f32(&[1, 1, 2, 2], vec![8.0, 8.0, 8.0, 8.0]),
        1e-5,
        1e-6,
    );

    let incl = run_node(
        "AveragePool",
        11,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_ints("pads", vec![1, 1, 1, 1]),
            attr_i("count_include_pad", 1),
        ],
        vec![x],
        1,
    )
    .expect("AveragePool include pad");
    assert_close(
        "averagepool include_pad corner",
        &incl[0],
        &t_f32(&[1, 1, 2, 2], vec![2.0, 2.0, 2.0, 2.0]),
        1e-5,
        1e-6,
    );
}

/// `kernel_shape` inferred from `W` when absent, with a bias input.
#[test]
fn conv_infers_kernel_shape_and_adds_bias() {
    let x = t_f32(&[1, 1, 3, 3], (0..9).map(|i| i as f32).collect());
    let kernel = t_f32(&[1, 1, 3, 3], vec![1.0; 9]);
    let bias = t_f32(&[1], vec![100.0]);

    let out = run_node("Conv", 13, vec![], vec![x, kernel, bias], 1).expect("Conv with bias");
    assert_eq!(out[0].shape(), &[1, 1, 1, 1]);
    // sum(0..9) = 36, plus bias 100 = 136.
    assert_close(
        "conv infers kernel_shape, adds bias",
        &out[0],
        &t_f32(&[1, 1, 1, 1], vec![136.0]),
        1e-5,
        1e-6,
    );
}

/// MaxPool's optional second output (`Indices`), `storage_order = 0`
/// (row-major): the flat index into X (N,C merged with the spatial dims)
/// of the selected maximum.
#[test]
fn maxpool_indices_row_major() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![2, 2])],
        vec![x],
        2,
    )
    .expect("MaxPool with Indices");
    assert_eq!(out[0].shape(), &[1, 1, 1, 1]);
    assert_close(
        "maxpool Y",
        &out[0],
        &t_f32(&[1, 1, 1, 1], vec![4.0]),
        1e-6,
        1e-6,
    );
    // The max (4.0) sits at flat index 3 of the single [1,1,2,2] channel.
    assert_eq!(out[1].shape(), &[1, 1, 1, 1]);
    let turbonnx_onnx::Tensor::I64(idx) = &out[1] else {
        panic!("Indices must be I64");
    };
    assert_eq!(idx.iter().copied().collect::<Vec<_>>(), vec![3]);
}

/// No panics: a stride of 0 is a model error, not a crash.
#[test]
fn conv_zero_stride_is_err_not_panic() {
    let x = t_f32(&[1, 1, 3, 3], vec![0.0; 9]);
    let kernel = t_f32(&[1, 1, 2, 2], vec![0.0; 4]);
    let err = run_node(
        "Conv",
        13,
        vec![attr_ints("strides", vec![0, 1])],
        vec![x, kernel],
        1,
    )
    .expect_err("stride 0 must be Err, not a panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Model(_)));
}

/// No panics: a kernel larger than the (padded) input is a shape error for
/// Conv (ORT errors rather than returning a 0-size output).
#[test]
fn conv_kernel_larger_than_input_is_err_not_panic() {
    let x = t_f32(&[1, 1, 2, 2], vec![0.0; 4]);
    let kernel = t_f32(&[1, 1, 5, 5], vec![0.0; 25]);
    let err = run_node("Conv", 13, vec![], vec![x, kernel], 1)
        .expect_err("kernel larger than input must be Err, not a panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

/// No panics: a negative explicit pad is a model error.
#[test]
fn conv_negative_pad_is_err_not_panic() {
    let x = t_f32(&[1, 1, 3, 3], vec![0.0; 9]);
    let kernel = t_f32(&[1, 1, 2, 2], vec![0.0; 4]);
    let err = run_node(
        "Conv",
        13,
        vec![attr_ints("pads", vec![-1, 0, 0, 0])],
        vec![x, kernel],
        1,
    )
    .expect_err("negative pad must be Err, not a panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Model(_)));
}

/// No panics: a bias whose length doesn't match M is a shape error.
#[test]
fn conv_bad_bias_length_is_err_not_panic() {
    let x = t_f32(&[1, 1, 3, 3], vec![0.0; 9]);
    let kernel = t_f32(&[2, 1, 2, 2], vec![0.0; 8]);
    let bias = t_f32(&[3], vec![0.0; 3]);
    let err = run_node("Conv", 13, vec![], vec![x, kernel, bias], 1)
        .expect_err("bad bias length must be Err, not a panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

/// No panics: W's rank not matching X's is a shape error.
#[test]
fn conv_rank_mismatch_is_err_not_panic() {
    let x = t_f32(&[1, 1, 3, 3], vec![0.0; 9]);
    let kernel = t_f32(&[1, 1, 2], vec![0.0; 2]);
    let err = run_node("Conv", 13, vec![], vec![x, kernel], 1)
        .expect_err("rank mismatch must be Err, not a panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

/// No panics: an unsupported dtype is `Err(Type)`.
#[test]
fn maxpool_unsupported_dtype_is_err_not_panic() {
    let x = common::t_i64(&[1, 1, 2, 2], vec![1, 2, 3, 4]);
    let err = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![2, 2])],
        vec![x],
        1,
    )
    .expect_err("I64 MaxPool must be Err, not a panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Type(_)));
}
