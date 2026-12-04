//! Task 8: Conv, ConvTranspose, MaxPool, AveragePool.

mod common;

use common::{assert_close, run_node, run_node_tests, t_f32};
use turbonnx_onnx::Tensor;
use turbonnx_onnx::onnx::{AttributeProto, NodeProto};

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

// ---------------------------------------------------------------------------
// Fix round 1: I1 -- a crafted model's pads/strides can be in-range as an
// element count but too large to actually allocate.

/// `x=[1,1,1]`, `w=[1,1,1]`, `pads=[2^61, 2^61]`: every shape/overflow check
/// on the element *count* passes (`out_dims` comes out as `2^62`, which
/// fits `usize`), but the resulting `f32` buffer needs ~4.6e18 * 4 bytes --
/// past what any allocator can give out. Before the fix this was
/// `vec![0.0f32; y_len]` panicking with "capacity overflow"; now it must be
/// `Err(Shape)`.
#[test]
fn conv_huge_pad_is_err_not_panic() {
    let huge = 1i64 << 61;
    let x = t_f32(&[1, 1, 1], vec![0.0]);
    let kernel = t_f32(&[1, 1, 1], vec![0.0]);
    let err = run_node(
        "Conv",
        13,
        vec![attr_ints("pads", vec![huge, huge])],
        vec![x, kernel],
        1,
    )
    .expect_err("a too-large output buffer must be Err, not a capacity-overflow panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

/// `x=[1,1,3]`, `w=[1,1,1]`, `strides=[2^61]`: `out_size = (in-1)*stride +
/// kernel = 2*2^61 + 1`, same "fits `usize`, doesn't fit an allocation"
/// shape as the Conv repro above.
#[test]
fn conv_transpose_huge_stride_is_err_not_panic() {
    let huge = 1i64 << 61;
    let x = t_f32(&[1, 1, 3], vec![0.0; 3]);
    let kernel = t_f32(&[1, 1, 1], vec![0.0]);
    let err = run_node(
        "ConvTranspose",
        13,
        vec![attr_ints("strides", vec![huge])],
        vec![x, kernel],
        1,
    )
    .expect_err("a too-large output buffer must be Err, not a capacity-overflow panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

// ---------------------------------------------------------------------------
// Fix round 1: M1 -- Conv's `auto_pad` SAME_UPPER/SAME_LOWER with a kernel
// smaller than the stride computes a negative pad, which ORT runs (not an
// error) -- confirmed against onnxruntime 1.32.0 (see the fix-round-1
// report for the oracle script and output).

/// `in=[0..7)`, kernel 1, stride 4, `SAME_UPPER`: `conv_compute_pad` works
/// out `pad_head=0, pad_tail=-1` (the "+1 legacy fixup" lands exactly on
/// `pad_head`, so only the unused tail goes negative here); ORT's real
/// output is `[0, 4]` -- `x[0]` and `x[4]`, i.e. it runs with the signed
/// pad rather than rejecting it. Oracle: `tools/.venv/bin/python -I` running
/// onnxruntime 1.32.0 on this exact Conv node gives `y = [0., 4.]`.
#[test]
fn conv_same_upper_kernel_smaller_than_stride_matches_oracle() {
    let x = t_f32(&[1, 1, 7], (0..7).map(|i| i as f32).collect());
    let kernel = t_f32(&[1, 1, 1], vec![1.0]);
    let out = run_node(
        "Conv",
        13,
        vec![
            attr_ints("strides", vec![4]),
            attr_s("auto_pad", "SAME_UPPER"),
        ],
        vec![x, kernel],
        1,
    )
    .expect("Conv SAME_UPPER with kernel < stride must run, not Err, matching ORT");
    assert_close(
        "conv SAME_UPPER kernel<stride oracle",
        &out[0],
        &t_f32(&[1, 1, 2], vec![0.0, 4.0]),
        1e-6,
        1e-6,
    );
}

// ---------------------------------------------------------------------------
// Fix round 1: M2 -- ConvTranspose must reject `auto_pad` and `pads`
// together, the same way Conv already does (`conv_attributes.h`'s
// `ORT_ENFORCE`, inherited by `ConvTransposeAttributes`).

#[test]
fn conv_transpose_rejects_auto_pad_and_pads_together() {
    let x = t_f32(&[1, 1, 3, 3], vec![0.0; 9]);
    let kernel = t_f32(&[1, 1, 2, 2], vec![0.0; 4]);
    let err = run_node(
        "ConvTranspose",
        13,
        vec![
            attr_s("auto_pad", "SAME_UPPER"),
            attr_ints("pads", vec![0, 0, 0, 0]),
        ],
        vec![x, kernel],
        1,
    )
    .expect_err("auto_pad + pads together must be Err");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Model(_)));
}

// ---------------------------------------------------------------------------
// Fix round 1: M3 -- a present-but-empty `pads` attribute is ORT's own
// "unset" shorthand for all-zero, not a length-mismatch error.

#[test]
fn conv_empty_pads_defaults_to_zero() {
    let x = t_f32(&[1, 1, 3, 3], (0..9).map(|i| i as f32).collect());
    let kernel = t_f32(&[1, 1, 2, 2], vec![1.0; 4]);
    let out = run_node(
        "Conv",
        13,
        vec![attr_ints("pads", vec![])],
        vec![x, kernel],
        1,
    )
    .expect("an empty (not absent) pads attribute must default to all-zero, not Err");
    // No padding: a 3x3 input with a 2x2 kernel gives a 2x2 output, window
    // sums of 4 adjacent pixels each.
    assert_close(
        "conv empty pads defaults to zero",
        &out[0],
        &t_f32(&[1, 1, 2, 2], vec![8.0, 12.0, 20.0, 24.0]),
        1e-5,
        1e-6,
    );
}

#[test]
fn conv_transpose_empty_pads_defaults_to_zero() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let kernel = t_f32(&[1, 1, 2, 2], vec![1.0; 4]);
    let out = run_node(
        "ConvTranspose",
        13,
        vec![attr_ints("pads", vec![])],
        vec![x, kernel],
        1,
    )
    .expect("an empty (not absent) pads attribute must default to all-zero, not Err");
    assert_eq!(out[0].shape(), &[1, 1, 3, 3]);
}

#[test]
fn pool_empty_pads_defaults_to_zero() {
    let x = t_f32(&[1, 1, 3, 3], (0..9).map(|i| i as f32).collect());
    let out = run_node(
        "AveragePool",
        11,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_ints("pads", vec![]),
        ],
        vec![x],
        1,
    )
    .expect("an empty (not absent) pads attribute must default to all-zero, not Err");
    assert_eq!(out[0].shape(), &[1, 1, 2, 2]);
}

// ---------------------------------------------------------------------------
// Fix round 1: M4 -- the pool negative-pad check on the *raw* `pads`
// attribute only applies when `auto_pad` is NOTSET: when `auto_pad`
// overrides `pads` anyway, ORT never looks at the (possibly nonsensical)
// raw attribute.

#[test]
fn pool_negative_raw_pads_ignored_under_auto_pad() {
    let x = t_f32(&[1, 1, 4, 4], (0..16).map(|i| i as f32).collect());
    let out = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_s("auto_pad", "SAME_UPPER"),
            // Nonsensical under NOTSET (negative, and -5 < -kernel), but
            // auto_pad overrides pads entirely, so this must never be
            // validated at all.
            attr_ints("pads", vec![-5, -5, -5, -5]),
        ],
        vec![x],
        1,
    )
    .expect("a negative raw `pads` attribute must be ignored, not Err, when auto_pad overrides it");
    // SAME_UPPER with stride 1 (default) keeps the spatial size unchanged.
    assert_eq!(out[0].shape(), &[1, 1, 4, 4]);
}

// ---------------------------------------------------------------------------
// Fix round 1: M5 -- MaxPool's `Indices`, when no kernel position is valid
// at all, runs the *same* flat-index formula over each per-axis index
// left at its `-1` default rather than leaving a plain `-1` sentinel.
// Oracle (`tools/.venv/bin/python -I`, onnxruntime 1.32.0): 1-D, in=1, k=2,
// dilation=2, pads=[1,1], C=2 gives `Indices = [-1, 0]` (channel 1's `1 *
// in_spatial + (-1) = 0`), not `[-1, -1]`.
#[test]
fn maxpool_indices_no_valid_position_matches_oracle() {
    let x = t_f32(&[1, 2, 1], vec![7.0, 42.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2]),
            attr_ints("dilations", vec![2]),
            attr_ints("pads", vec![1, 1]),
        ],
        vec![x],
        2,
    )
    .expect("MaxPool with Indices");
    // Y keeps its `lowest()` fill: no kernel position was ever valid.
    let turbonnx_onnx::Tensor::F32(y) = &out[0] else {
        panic!("Y must be F32");
    };
    assert!(y.iter().all(|&v| v == f32::MIN));
    let turbonnx_onnx::Tensor::I64(idx) = &out[1] else {
        panic!("Indices must be I64");
    };
    assert_eq!(idx.iter().copied().collect::<Vec<_>>(), vec![-1, 0]);
}

// ---------------------------------------------------------------------------
// Fix round 1: M6 -- a zero spatial input dimension is always an error,
// not an accidentally-empty output (ORT allows only the batch dim N to be
// zero).

#[test]
fn conv_transpose_zero_input_dim_is_err_not_panic() {
    // kernel=3, output_shape=[1], default stride/output_padding: the
    // derived-input consistency check alone gives `derived_in = (1 + 1 +
    // 0 - 3)/1 + 1 = 0`, i.e. it's satisfied by `in_dim = 0` (`adj` /
    // `output_padding` = 0 throughout) -- so only the explicit zero-dim
    // check (not the pre-existing consistency check) catches this one.
    let x = t_f32(&[1, 1, 0], vec![]);
    let kernel = t_f32(&[1, 1, 3], vec![1.0, 1.0, 1.0]);
    let err = run_node(
        "ConvTranspose",
        13,
        vec![attr_ints("output_shape", vec![1])],
        vec![x, kernel],
        1,
    )
    .expect_err("a zero spatial input dimension must be Err, not an empty output");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

#[test]
fn maxpool_zero_input_dim_is_err_not_panic() {
    let x = t_f32(&[1, 1, 0, 3], vec![]);
    let err = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![1, 1])],
        vec![x],
        1,
    )
    .expect_err("a zero spatial input dimension must be Err, not an empty output");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

// ---------------------------------------------------------------------------
// Fix round 1: M7 -- `ceil_div`'s `in_dim + stride - 1` must be checked:
// an adversarial `stride` can overflow it in a debug build.

#[test]
fn conv_same_pad_huge_stride_is_err_not_panic() {
    let x = t_f32(&[1, 1, 5], vec![0.0; 5]);
    let kernel = t_f32(&[1, 1, 1], vec![0.0]);
    let err = run_node(
        "Conv",
        13,
        vec![
            attr_ints("strides", vec![i64::MAX]),
            attr_s("auto_pad", "SAME_UPPER"),
        ],
        vec![x, kernel],
        1,
    )
    .expect_err("an overflowing ceil_div must be Err, not a debug-build overflow panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

#[test]
fn pool_same_pad_huge_stride_is_err_not_panic() {
    let x = t_f32(&[1, 1, 5], vec![0.0; 5]);
    let err = run_node(
        "AveragePool",
        11,
        vec![
            attr_ints("kernel_shape", vec![1]),
            attr_ints("strides", vec![i64::MAX]),
            attr_s("auto_pad", "SAME_UPPER"),
        ],
        vec![x],
        1,
    )
    .expect_err("an overflowing ceil_div must be Err, not a debug-build overflow panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

// ---------------------------------------------------------------------------
// Fix round 1: M10 -- `want_indices` must check the second output is a
// *real* (non-empty) name, not just that the node declares 2 outputs:
// ONNX's optional-output convention is an empty name in that slot.

#[test]
fn maxpool_empty_second_output_name_skips_indices() {
    // `Session::run` only ever returns the *graph's* declared outputs, so
    // it can't observe whether the op itself computed an extra tensor
    // internally -- this has to call `ops::run_op` directly and check the
    // length of what `max_pool` itself returns.
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let node_proto = NodeProto {
        input: vec!["in0".to_string()],
        // A real "Y" output plus an explicitly-skipped optional "Indices"
        // (empty name) -- `output.len() > 1` alone would wrongly compute
        // Indices for this node.
        output: vec!["out0".to_string(), String::new()],
        op_type: "MaxPool".to_string(),
        attribute: vec![attr_ints("kernel_shape", vec![2, 2])],
        ..Default::default()
    };
    let node = turbonnx_onnx::ops::Node {
        op_type: "MaxPool",
        opset: 12,
        proto: &node_proto,
    };
    let outs = turbonnx_onnx::ops::run_op(&node, &[Some(&x)])
        .expect("MaxPool with an explicitly-skipped Indices output");
    // Only Y comes back: Indices was never requested, so `max_pool` must
    // not have computed it (a plain `output.len() > 1` check would wrongly
    // return 2 tensors here).
    assert_eq!(outs.len(), 1);
    let Tensor::F32(y) = &outs[0] else {
        panic!("Y must be F32");
    };
    assert_eq!(y.iter().copied().collect::<Vec<_>>(), vec![4.0]);
}

// ---------------------------------------------------------------------------
// Fix round 1: M11 -- test gaps the reviewer flagged.

/// The 1x1 fast path (kernel all-1s, stride 1, no padding, dilation 1)
/// with `group > 1` AND `N > 1`: both the fast-path `if` and the grouped
/// batch loop have to agree on indexing, checked against a naive
/// per-group matmul.
#[test]
fn conv_1x1_grouped_fast_path_batch_gt_1() {
    let (n, group, c_per_group, m_per_group, hw) = (2usize, 2usize, 2usize, 1usize, 4usize);
    let c = group * c_per_group;
    let m = group * m_per_group;
    let x_data: Vec<f32> = (0..n * c * hw).map(|i| (i % 11) as f32 - 5.0).collect();
    let w_data: Vec<f32> = (0..m * c_per_group)
        .map(|i| (i % 3) as f32 * 0.5 - 0.5)
        .collect();
    let x = t_f32(&[n, c, 2, 2], x_data.clone());
    let kernel = t_f32(&[m, c_per_group, 1, 1], w_data.clone());

    let out = run_node(
        "Conv",
        13,
        vec![attr_i("group", group as i64)],
        vec![x, kernel],
        1,
    )
    .expect("grouped 1x1 Conv, batch > 1");
    assert_eq!(out[0].shape(), &[n, m, 2, 2]);

    let mut want = vec![0.0f32; n * m * hw];
    for ni in 0..n {
        for g in 0..group {
            for mi in 0..m_per_group {
                let mg = g * m_per_group + mi;
                for p in 0..hw {
                    let mut acc = 0.0f32;
                    for ci in 0..c_per_group {
                        let cg = g * c_per_group + ci;
                        acc += x_data[(ni * c + cg) * hw + p] * w_data[mg * c_per_group + ci];
                    }
                    want[(ni * m + mg) * hw + p] = acc;
                }
            }
        }
    }
    assert_close(
        "conv 1x1 grouped fast path, batch > 1",
        &out[0],
        &t_f32(&[n, m, 2, 2], want),
        1e-4,
        1e-5,
    );
}

/// 3-D Conv with dilation and asymmetric pads (different head/tail per
/// axis), checked against a naive direct convolution -- the N-d window
/// walk's `pads`/`dilations` handling had no 3-D+asymmetric coverage.
#[test]
fn conv_3d_dilated_asymmetric_pads() {
    let (d, h, w) = (4usize, 4usize, 4usize);
    let x_data: Vec<f32> = (0..d * h * w).map(|i| (i % 13) as f32 - 6.0).collect();
    let k_data: Vec<f32> = (0..8).map(|i| i as f32 * 0.25).collect(); // [1,1,2,2,2]
    let x = t_f32(&[1, 1, d, h, w], x_data.clone());
    let kernel = t_f32(&[1, 1, 2, 2, 2], k_data.clone());
    // head = [1,0,0], tail = [0,1,1], dilation = [2,2,2].
    let pads = vec![1, 0, 0, 0, 1, 1];

    let out = run_node(
        "Conv",
        13,
        vec![
            attr_ints("pads", pads),
            attr_ints("dilations", vec![2, 2, 2]),
        ],
        vec![x, kernel],
        1,
    )
    .expect("3-D dilated Conv with asymmetric pads");

    // dkernel = 2*(2-1)+1 = 3; out = in + pad_head + pad_tail - dkernel + 1.
    let (od, oh, ow) = (d + 1 - 3 + 1, h + 1 - 3 + 1, w + 1 - 3 + 1);
    assert_eq!(out[0].shape(), &[1, 1, od, oh, ow]);

    let get = |z: i64, y: i64, x: i64| -> f32 {
        if (0..d as i64).contains(&z) && (0..h as i64).contains(&y) && (0..w as i64).contains(&x) {
            x_data[(z as usize * h + y as usize) * w + x as usize]
        } else {
            0.0
        }
    };
    let mut want = vec![0.0f32; od * oh * ow];
    for oz in 0..od {
        for oy in 0..oh {
            for ox in 0..ow {
                let mut acc = 0.0f32;
                for kz in 0..2i64 {
                    for ky in 0..2i64 {
                        for kx in 0..2i64 {
                            let iz = oz as i64 + kz * 2 - 1;
                            let iy = oy as i64 + ky * 2;
                            let ix = ox as i64 + kx * 2;
                            let kidx = ((kz * 2 + ky) * 2 + kx) as usize;
                            acc += get(iz, iy, ix) * k_data[kidx];
                        }
                    }
                }
                want[(oz * oh + oy) * ow + ox] = acc;
            }
        }
    }
    assert_close(
        "conv 3d dilated asymmetric pads",
        &out[0],
        &t_f32(&[1, 1, od, oh, ow], want),
        1e-4,
        1e-5,
    );
}

/// MaxPool `Indices` with `C > 1`: the channel offset (`ch * in_spatial`)
/// must be folded into the flat index, not just the spatial position
/// within a single channel.
#[test]
fn maxpool_indices_channel_offset() {
    // Channel 0's max is at spatial position 0; channel 1's max is at
    // spatial position 3 -- if the channel offset were dropped, both
    // would report the same (wrong, channel-0-sized) index.
    let x = t_f32(&[1, 2, 2, 2], vec![9.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 9.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![2, 2])],
        vec![x],
        2,
    )
    .expect("MaxPool with Indices, C > 1");
    let turbonnx_onnx::Tensor::I64(idx) = &out[1] else {
        panic!("Indices must be I64");
    };
    // in_spatial = 4: channel 0's max (9.0) is at position 0 -> index 0;
    // channel 1's max (9.0) is at position 3 -> index 1*4 + 3 = 7.
    assert_eq!(idx.iter().copied().collect::<Vec<_>>(), vec![0, 7]);
}

/// No panics: ConvTranspose's filter channel count must equal X's channel
/// count (an error path this family hadn't covered for ConvTranspose).
#[test]
fn conv_transpose_channel_mismatch_is_err_not_panic() {
    let x = t_f32(&[1, 3, 3, 3], vec![0.0; 27]);
    let kernel = t_f32(&[2, 1, 2, 2], vec![0.0; 8]);
    let err = run_node("ConvTranspose", 13, vec![], vec![x, kernel], 1)
        .expect_err("filter/input channel mismatch must be Err, not a panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Model(_)));
}

/// No panics: a pool kernel larger than the (padded) input is a shape
/// error, not a crash or a silently-empty output.
#[test]
fn averagepool_kernel_larger_than_input_is_err_not_panic() {
    let x = t_f32(&[1, 1, 2, 2], vec![0.0; 4]);
    let err = run_node(
        "AveragePool",
        11,
        vec![attr_ints("kernel_shape", vec![5, 5])],
        vec![x],
        1,
    )
    .expect_err("kernel larger than input must be Err, not a panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}
