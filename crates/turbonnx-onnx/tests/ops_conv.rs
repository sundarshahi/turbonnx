//! Conv, ConvTranspose, MaxPool and AveragePool node tests.

mod common;

use common::{assert_close, run_node, run_node_tests, t_f32};
use turbonnx_onnx::__private::onnx::{AttributeProto, NodeProto};
use turbonnx_onnx::Tensor;

/// The ops this file covers.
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

/// A 2x2 stride-2 ConvTranspose (the depth-to-space path: each output one GEMM value plus
/// the bias) gives the bits of the same conv as 3-D with a 1-long depth, which scatter-adds
/// through col2im and adds the bias after: batch 2, one and two groups, with and without bias,
/// NaN, infinities and both zeros in X.
#[test]
fn conv_transpose_kernel_equal_stride_matches_col2im_bits() {
    let (n, c, h, w) = (2usize, 4usize, 5usize, 7usize);
    let mut x: Vec<f32> = (0..n * c * h * w)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0)
        .collect();
    x[..6].copy_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0, 1e-40]);
    let bits = |t: &Tensor| match t {
        Tensor::F32(a) => a.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        _ => panic!("not f32"),
    };
    for group in [1usize, 2] {
        let m_per_group = 3usize;
        let wv: Vec<f32> = (0..c * m_per_group * 4)
            .map(|i| ((i * 13 % 29) as f32 - 14.0) / 9.0)
            .collect();
        let b: Vec<f32> = (0..group * m_per_group)
            .map(|i| i as f32 * 0.25 - 0.5)
            .collect();
        for with_bias in [false, true] {
            let run = |x_shape: &[usize], w_shape: &[usize], k: Vec<i64>| {
                let mut inputs = vec![t_f32(x_shape, x.clone()), t_f32(w_shape, wv.clone())];
                if with_bias {
                    inputs.push(t_f32(&[group * m_per_group], b.clone()));
                }
                run_node(
                    "ConvTranspose",
                    11,
                    vec![
                        attr_ints("kernel_shape", k.clone()),
                        attr_ints("strides", k),
                        attr_i("group", group as i64),
                    ],
                    inputs,
                    1,
                )
                .expect("ConvTranspose")
            };
            let two = run(&[n, c, h, w], &[c, m_per_group, 2, 2], vec![2, 2]);
            let three = run(&[n, c, 1, h, w], &[c, m_per_group, 1, 2, 2], vec![1, 2, 2]);
            assert_eq!(two[0].shape(), &[n, group * m_per_group, 2 * h, 2 * w]);
            assert_eq!(
                bits(&two[0]),
                bits(&three[0]),
                "group {group}, bias {with_bias}"
            );
        }
    }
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
// A crafted model's `pads`/`strides` can be in-range as an element count but
// too large to actually allocate.

/// `x=[1,1,1]`, `w=[1,1,1]`, `pads=[2^61, 2^61]`: every shape/overflow check
/// on the element *count* passes (`out_dims` comes out as `2^62`, which
/// fits `usize`), but the resulting `f32` buffer needs ~4.6e18 * 4 bytes --
/// past what any allocator can give out. A plain `vec![0.0f32; y_len]`
/// panics with "capacity overflow" here; Conv must return `Err(Shape)`.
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
    assert!(
        matches!(
            err,
            turbonnx_onnx::TurbonnxError::Budget {
                kind: turbonnx_onnx::BudgetKind::Tensor,
                ..
            }
        ),
        "{err:?}"
    );
}

/// `x=[1,1,3]`, `w=[1,1,1]`, `strides=[2^61]`: `out_size = (in-1)*stride +
/// kernel = 2*2^61 + 1`, same "fits `usize`, doesn't fit an allocation"
/// shape as `conv_huge_pad_is_err_not_panic` above.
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
    assert!(
        matches!(
            err,
            turbonnx_onnx::TurbonnxError::Budget {
                kind: turbonnx_onnx::BudgetKind::Tensor,
                ..
            }
        ),
        "{err:?}"
    );
}

// ---------------------------------------------------------------------------
// `div_ceil_i64`/`inner_dim_range`'s ceiling division must not overflow
// when the step (stride for Conv/ConvTranspose, dilation for pools) is
// near `i64::MAX`: `(a + b - 1)` overflows even for a small `a`. Values
// confirmed against onnxruntime 1.32.0.

#[test]
fn conv_near_max_stride_is_not_overflow() {
    let x = t_f32(&[1, 1, 4], vec![1.0, 2.0, 3.0, 4.0]);
    let kernel = t_f32(&[1, 1, 1], vec![2.0]);
    let out = run_node(
        "Conv",
        13,
        vec![attr_ints("strides", vec![i64::MAX])],
        vec![x, kernel],
        1,
    )
    .expect("a near-i64::MAX stride must run, not panic or give a wrong range");
    assert_close(
        "conv near-i64::MAX stride",
        &out[0],
        &t_f32(&[1, 1, 1], vec![2.0]),
        1e-6,
        1e-6,
    );
}

/// Pools route the same step-overflow risk through `dilations` instead
/// of `strides`. The single window holds only `x[0]` (the second tap is
/// `i64::MAX - 1` positions away), so the max is 1.0. ORT 1.32.0 returns
/// `f32::MIN` here because of its own `int64` overflow in
/// `pool_functors.h` (`hend = hstart + kernel_shape[0] * dilation_h`
/// wraps negative, so its window loop never runs). 1.0 is the
/// mathematically correct value; this is a deliberate divergence.
#[test]
fn maxpool_near_max_dilation_and_stride_is_not_overflow() {
    let x = t_f32(&[1, 1, 4], vec![1.0, 2.0, 3.0, 4.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2]),
            attr_ints("dilations", vec![i64::MAX - 1]),
            attr_ints("strides", vec![i64::MAX]),
        ],
        vec![x],
        1,
    )
    .expect("a near-i64::MAX dilation/stride must run, not panic");
    assert_close(
        "maxpool near-i64::MAX dilation",
        &out[0],
        &t_f32(&[1, 1, 1], vec![1.0]),
        1e-6,
        1e-6,
    );
}

#[test]
fn conv_transpose_near_max_stride_is_not_overflow() {
    let x = t_f32(&[1, 1, 1], vec![3.0]);
    let kernel = t_f32(&[1, 1, 2], vec![1.0, 10.0]);
    let out = run_node(
        "ConvTranspose",
        13,
        vec![attr_ints("strides", vec![i64::MAX])],
        vec![x, kernel],
        1,
    )
    .expect("a near-i64::MAX stride must run, not panic or give a wrong range");
    assert_close(
        "conv_transpose near-i64::MAX stride",
        &out[0],
        &t_f32(&[1, 1, 2], vec![3.0, 30.0]),
        1e-6,
        1e-6,
    );
}

// ---------------------------------------------------------------------------
// Conv's `auto_pad` SAME_UPPER/SAME_LOWER with a kernel smaller than the
// stride computes a negative pad, which ORT runs (not an error) --
// confirmed against onnxruntime 1.32.0.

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
// The SAME_UPPER test above doesn't actually distinguish a signed
// `pad_head` from one clamped to 0: with `in=7` its own `pad_head` happens
// to land on exactly 0 (only `pad_tail` goes negative, and the gather
// never reads `pad_tail`). These three use a genuinely negative
// `pad_head` (`in=8` instead of `7`), so clamping it to 0 shows up as a
// wrong gathered value, not just a wrong output shape. Oracle:
// `tools/.venv/bin/python -I` running onnxruntime 1.32.0.

/// `in=[0..8)`, kernel 1, stride 4, `SAME_UPPER`: `pad_head=-1` (unlike
/// the `in=7` case above), so the gather reads `x[o*4 - (-1)] = x[o*4+1]`
/// -- `x[1]` and `x[5]`.
#[test]
fn conv_same_upper_negative_pad_head_1d_matches_oracle() {
    let x = t_f32(&[1, 1, 8], (0..8).map(|i| i as f32).collect());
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
    .expect("Conv SAME_UPPER with a negative pad_head must run, not Err");
    assert_close(
        "conv SAME_UPPER negative pad_head 1-D oracle",
        &out[0],
        &t_f32(&[1, 1, 2], vec![1.0, 5.0]),
        1e-6,
        1e-6,
    );
}

/// The same negative-`pad_head` case in 2-D: an 8x8 `arange`, kernel 1x1,
/// stride 4x4, `SAME_UPPER` -- each spatial dim independently gathers
/// `{1, 5}`, so the 4 output positions read `x[1,1], x[1,5], x[5,1],
/// x[5,5]`.
#[test]
fn conv_same_upper_negative_pad_head_2d_matches_oracle() {
    let x = t_f32(&[1, 1, 8, 8], (0..64).map(|i| i as f32).collect());
    let kernel = t_f32(&[1, 1, 1, 1], vec![1.0]);
    let out = run_node(
        "Conv",
        13,
        vec![
            attr_ints("strides", vec![4, 4]),
            attr_s("auto_pad", "SAME_UPPER"),
        ],
        vec![x, kernel],
        1,
    )
    .expect("Conv SAME_UPPER with a negative pad_head must run, not Err");
    assert_close(
        "conv SAME_UPPER negative pad_head 2-D oracle",
        &out[0],
        &t_f32(&[1, 1, 2, 2], vec![9.0, 13.0, 41.0, 45.0]),
        1e-6,
        1e-6,
    );
}

/// `in=[0..12)`, kernel 2 (weight `[1, 10]`), stride 5, `SAME_UPPER`:
/// 3 windows (`[0,1]`, `[5,6]`, `[10,11]`) exactly tile the input with no
/// padding at all -- a non-negative-pad SAME_UPPER case with `kernel > 1`
/// to round out the 3, alongside the two negative-`pad_head` ones above.
#[test]
fn conv_same_upper_kernel_2_stride_5_matches_oracle() {
    let x = t_f32(&[1, 1, 12], (0..12).map(|i| i as f32).collect());
    let kernel = t_f32(&[1, 1, 2], vec![1.0, 10.0]);
    let out = run_node(
        "Conv",
        13,
        vec![
            attr_ints("strides", vec![5]),
            attr_s("auto_pad", "SAME_UPPER"),
        ],
        vec![x, kernel],
        1,
    )
    .expect("Conv SAME_UPPER, kernel 2, stride 5 must run");
    assert_close(
        "conv SAME_UPPER kernel 2 stride 5 oracle",
        &out[0],
        &t_f32(&[1, 1, 3], vec![10.0, 65.0, 120.0]),
        1e-6,
        1e-6,
    );
}

// ---------------------------------------------------------------------------
// ConvTranspose must reject `auto_pad` and `pads` together, the same way
// Conv already does (`conv_attributes.h`'s `ORT_ENFORCE`, inherited by
// `ConvTransposeAttributes`).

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
// A present-but-empty `pads` attribute is ORT's own "unset" shorthand for
// all-zero, not a length-mismatch error.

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
// A negative raw `pads` attribute is rejected unconditionally, even under
// VALID/SAME_* where `auto_pad` is about to overwrite it anyway: ORT
// rejects a negative `pads` end to end, at ONNX shape-inference time,
// before its own op-level `PoolAttributes` constructor (which only checks
// this under NOTSET) ever gets a chance to run. Confirmed against
// onnxruntime 1.32.0 under both VALID and SAME_UPPER ("Attribute pads
// must not contain negative values").

#[test]
fn pool_negative_raw_pads_rejected_under_valid() {
    let x = t_f32(&[1, 1, 8, 8], vec![0.0; 64]);
    let err = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_s("auto_pad", "VALID"),
            attr_ints("pads", vec![-1, -1, -1, -1]),
        ],
        vec![x],
        1,
    )
    .expect_err("a negative raw `pads` attribute must be Err even under VALID");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Model(_)));
}

#[test]
fn pool_negative_raw_pads_rejected_under_same_upper() {
    let x = t_f32(&[1, 1, 4, 4], (0..16).map(|i| i as f32).collect());
    let err = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_s("auto_pad", "SAME_UPPER"),
            attr_ints("pads", vec![-1, -1, -1, -1]),
        ],
        vec![x],
        1,
    )
    .expect_err("a negative raw `pads` attribute must be Err even under SAME_UPPER");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Model(_)));
}

// ---------------------------------------------------------------------------
// MaxPool's `Indices`, when no kernel position is valid at all, runs the
// *same* flat-index formula over each per-axis index left at its `-1`
// default rather than leaving a plain `-1` sentinel.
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
// A zero spatial input dimension with a nonzero batch dim is an error, not
// an accidentally-empty output: ORT only allows a zero-size input through
// when the *batch* dim N is itself zero (see the fuller input-size rule and
// its tests further down this file).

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
// A ceiling-division-based output-size computation must not overflow: an
// adversarial `stride` can push `in_dim + stride - 1` (or similar) past
// `i64::MAX` in a debug build.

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
// `want_indices` must check the second output is a *real* (non-empty)
// name, not just that the node declares 2 outputs: ONNX's optional-output
// convention is an empty name in that slot.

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
    let node = turbonnx_onnx::__private::ops::Node::new("MaxPool", 12, &node_proto);
    let outs =
        turbonnx_onnx::__private::ops::run_op(&node, vec![Some(std::borrow::Cow::Borrowed(&x))])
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
// The 1x1 Conv fast path must only trigger when there is truly no padding
// on either side (`pad_tail == 0` as well as `pad_head == 0`); otherwise
// it feeds the input slice straight to `sgemm` at the wrong (unpadded)
// size.

/// 2-D: `x=[1,2,3,4]` (`[1,1,2,2]`), a 1x1 kernel (weight 2), tail pad
/// `[1,1]` only (no head pad): ORT's real output is `[1,1,3,3] = [2,4,0,
/// 6,8,0,0,0,0]` -- the padded row/column is real zero-fill, not
/// `sgemm` reading past the input.
#[test]
fn conv_1x1_tail_pad_only_is_not_fast_path() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, 2.0, 3.0, 4.0]);
    let kernel = t_f32(&[1, 1, 1, 1], vec![2.0]);
    let out = run_node(
        "Conv",
        13,
        vec![attr_ints("pads", vec![0, 0, 1, 1])],
        vec![x, kernel],
        1,
    )
    .expect("a 1x1 conv with only a tail pad must run, not Err(sgemm operand too small)");
    assert_close(
        "conv 1x1 tail pad only",
        &out[0],
        &t_f32(
            &[1, 1, 3, 3],
            vec![2.0, 4.0, 0.0, 6.0, 8.0, 0.0, 0.0, 0.0, 0.0],
        ),
        1e-6,
        1e-6,
    );
}

/// 1-D: `x=[1,2,3]`, a 1x1 kernel (weight 2), bias 0.5, tail pad `[1]`
/// only: ORT's real output is `[2.5, 4.5, 6.5, 0.5]`.
#[test]
fn conv_1x1_tail_pad_only_1d_with_bias() {
    let x = t_f32(&[1, 1, 3], vec![1.0, 2.0, 3.0]);
    let kernel = t_f32(&[1, 1, 1], vec![2.0]);
    let bias = t_f32(&[1], vec![0.5]);
    let out = run_node(
        "Conv",
        13,
        vec![attr_ints("pads", vec![0, 1])],
        vec![x, kernel, bias],
        1,
    )
    .expect("a 1x1 conv with only a tail pad must run, not Err(sgemm operand too small)");
    assert_close(
        "conv 1x1 tail pad only 1d with bias",
        &out[0],
        &t_f32(&[1, 1, 4], vec![2.5, 4.5, 6.5, 0.5]),
        1e-6,
        1e-6,
    );
}

// ---------------------------------------------------------------------------
// Additional coverage: grouped batching, N-d dilation with asymmetric
// pads, multi-channel Indices, and more error-path shape checks.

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

/// No panics: a pool kernel so large that the computed output dim goes
/// negative (kernel 5 on a 2x2 input; any kernel past `in + 1`) is a
/// shape error, matching ORT 1.32.0's "Calculated output dimension is
/// negative". A kernel of exactly `in + 1` gives an empty output instead,
/// see `averagepool_kernel_larger_than_input_is_empty_not_err`.
#[test]
fn averagepool_negative_output_dim_is_err_not_panic() {
    let x = t_f32(&[1, 1, 2, 2], vec![0.0; 4]);
    let err = run_node(
        "AveragePool",
        11,
        vec![attr_ints("kernel_shape", vec![5, 5])],
        vec![x],
        1,
    )
    .expect_err("a negative output dim must be Err, not a panic");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

// ---------------------------------------------------------------------------
// Pool's real zero-size rule (`pool_attributes.h:124`) is checked on the
// *input* shape: `Size() > 0 || N == 0` -- an empty output is only
// legitimate via a zero *batch* dim, not a zero channel count on its own.
// ConvTranspose's own zero-dim check only applies inside the explicit-
// `output_shape` branch (`conv_transpose_attributes.h:316-319`), not
// unconditionally.

/// N=1, C=0: `Size() == 0` but `N != 0`, so ORT rejects this rather than
/// letting it through as a silently-empty `[1,0,3,3]`.
#[test]
fn maxpool_zero_channels_with_nonzero_batch_is_err() {
    let x = t_f32(&[1, 0, 3, 3], vec![]);
    let err = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![2, 2])],
        vec![x],
        1,
    )
    .expect_err("N=1, C=0 must be Err: only N may be zero");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

/// N=0, H=0 (W unaffected by a 1x1 kernel): `Size() == 0` AND `N == 0`,
/// so ORT allows the empty output through rather than rejecting any zero
/// spatial input dim unconditionally.
#[test]
fn maxpool_zero_batch_and_spatial_dim_is_empty_output() {
    let x = t_f32(&[0, 1, 0, 3], vec![]);
    let out = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![1, 1])],
        vec![x],
        1,
    )
    .expect("N=0 makes an otherwise-zero output legitimate");
    assert_eq!(out[0].shape(), &[0, 1, 0, 3]);
}

/// `x=[1,1,0]`, `w=[1,1,3]`, no `output_shape`: a zero input spatial dim
/// without an explicit `output_shape` is a legitimate (if degenerate)
/// input -- ORT runs the ordinary output-size formula and gives
/// `[1,1,2]`, all zeros (nothing real to scatter). An unconditional
/// zero-dim check would wrongly reject this; the check must only fire
/// inside the explicit-`output_shape` branch (already covered by
/// `conv_transpose_zero_input_dim_is_err_not_panic` above).
#[test]
fn conv_transpose_zero_input_dim_without_output_shape_is_empty_not_err() {
    let x = t_f32(&[1, 1, 0], vec![]);
    let kernel = t_f32(&[1, 1, 3], vec![1.0, 1.0, 1.0]);
    let out = run_node("ConvTranspose", 13, vec![], vec![x, kernel], 1)
        .expect("a zero input dim without output_shape must run, not Err");
    assert_close(
        "conv_transpose zero input dim, no output_shape",
        &out[0],
        &t_f32(&[1, 1, 2], vec![0.0, 0.0]),
        1e-6,
        1e-6,
    );
}

// ---------------------------------------------------------------------------
// Pool's zero-size rule is checked on the *input* shape, before resolving
// the geometry at all (`check_pool_input_size`): `kernel_shape` larger
// than the input, on its own, legitimately produces an empty (not Err)
// output; a zero-size *input* with a nonzero batch dim is Err regardless
// of `kernel_shape`/`pads`/`ceil_mode`. Confirmed against onnxruntime
// 1.32.0 for both MaxPool and AveragePool.

#[test]
fn maxpool_kernel_larger_than_input_is_empty_not_err() {
    let x = t_f32(&[1, 1, 2], vec![1.0, 2.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![3])],
        vec![x],
        1,
    )
    .expect("kernel_shape larger than input must be an empty output, not Err");
    assert_eq!(out[0].shape(), &[1, 1, 0]);
}

#[test]
fn averagepool_kernel_larger_than_input_is_empty_not_err() {
    let x = t_f32(&[1, 1, 2], vec![1.0, 2.0]);
    let out = run_node(
        "AveragePool",
        11,
        vec![attr_ints("kernel_shape", vec![3])],
        vec![x],
        1,
    )
    .expect("kernel_shape larger than input must be an empty output, not Err");
    assert_eq!(out[0].shape(), &[1, 1, 0]);
}

#[test]
fn maxpool_zero_size_input_with_nonzero_n_is_err() {
    let x = t_f32(&[1, 1, 0], vec![]);
    let err = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2]),
            attr_ints("pads", vec![1, 1]),
        ],
        vec![x],
        1,
    )
    .expect_err("a zero-size input with N != 0 must be Err: Only N can be zero");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

#[test]
fn averagepool_zero_size_input_with_nonzero_n_is_err() {
    let x = t_f32(&[1, 1, 0], vec![]);
    let err = run_node(
        "AveragePool",
        11,
        vec![
            attr_ints("kernel_shape", vec![2]),
            attr_ints("pads", vec![1, 1]),
        ],
        vec![x],
        1,
    )
    .expect_err("a zero-size input with N != 0 must be Err: Only N can be zero");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

// ---------------------------------------------------------------------------
// The pool "pad must be smaller than kernel_shape" check runs
// unconditionally (`pool_attributes.h:88-89`), regardless of `auto_pad`.

/// SAME_UPPER with a huge raw `pads` attribute: ORT still validates the
/// raw attribute against `kernel_shape` even though `auto_pad` is about
/// to overwrite it, and fails "Pad should be smaller than kernel".
#[test]
fn maxpool_same_upper_pad_larger_than_kernel_is_err() {
    let x = t_f32(&[1, 1, 8, 8], vec![0.0; 64]);
    let err = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_ints("pads", vec![5, 5, 5, 5]),
            attr_s("auto_pad", "SAME_UPPER"),
        ],
        vec![x],
        1,
    )
    .expect_err("pad >= kernel_shape must be Err even under SAME_UPPER");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Model(_)));
}

/// Same, under VALID.
#[test]
fn maxpool_valid_pad_larger_than_kernel_is_err() {
    let x = t_f32(&[1, 1, 8, 8], vec![0.0; 64]);
    let err = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_ints("pads", vec![2, 2, 2, 2]),
            attr_s("auto_pad", "VALID"),
        ],
        vec![x],
        1,
    )
    .expect_err("pad >= kernel_shape must be Err even under VALID");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Model(_)));
}

// ---------------------------------------------------------------------------
// MaxPool's NaN handling takes one of two paths. The "functor" (scan)
// path -- taken when the node declares 2 outputs (even an empty-named
// 2nd one), `storage_order == 1`, or there's dilation -- is a manual
// first-wins scan where a NaN, once selected, is never beaten; this
// matches ORT exactly. The other path -- declares exactly 1 output,
// `storage_order == 0`, no dilation -- uses a fixed IEEE 754-2019
// `maximum` rule (NaN propagates, seeded at `-inf`) that matches ORT on
// the shapes below but not on every shape/CPU; see `max_pool_core`'s own
// `ponytail:` doc in `pool.rs`. All 5 cases confirmed against onnxruntime
// 1.32.0 via `tools/.venv/bin/python -I`.

#[test]
fn maxpool_nan_1d_global_propagates() {
    let x = t_f32(&[1, 1, 4], vec![f32::NAN, 1.0, 2.0, 3.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![4])],
        vec![x],
        1,
    )
    .expect("MaxPool, 1 declared output");
    let turbonnx_onnx::Tensor::F32(y) = &out[0] else {
        panic!("Y must be F32");
    };
    assert!(y.iter().next().unwrap().is_nan());
}

#[test]
fn maxpool_nan_2d_global_propagates() {
    let x = t_f32(&[1, 1, 2, 2], vec![f32::NAN, 1.0, 2.0, 3.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![2, 2])],
        vec![x],
        1,
    )
    .expect("MaxPool, 1 declared output");
    let turbonnx_onnx::Tensor::F32(y) = &out[0] else {
        panic!("Y must be F32");
    };
    assert!(y.iter().next().unwrap().is_nan());
}

#[test]
fn maxpool_nan_2d_strided_propagates_only_in_its_own_window() {
    let mut data: Vec<f32> = (0..16).map(|i| i as f32).collect();
    data[0] = f32::NAN;
    let x = t_f32(&[1, 1, 4, 4], data);
    let out = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_ints("strides", vec![2, 2]),
        ],
        vec![x],
        1,
    )
    .expect("MaxPool, 1 declared output");
    let turbonnx_onnx::Tensor::F32(y) = &out[0] else {
        panic!("Y must be F32");
    };
    let got: Vec<f32> = y.iter().copied().collect();
    assert!(got[0].is_nan());
    assert_eq!(&got[1..], &[7.0, 13.0, 15.0]);
}

#[test]
fn maxpool_all_neg_inf_window_stays_neg_inf() {
    let x = t_f32(&[1, 1, 4, 4], vec![f32::NEG_INFINITY; 16]);
    let out = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![2, 2]),
            attr_ints("strides", vec![2, 2]),
        ],
        vec![x],
        1,
    )
    .expect("MaxPool, 1 declared output");
    let turbonnx_onnx::Tensor::F32(y) = &out[0] else {
        panic!("Y must be F32");
    };
    assert!(y.iter().all(|v| *v == f32::NEG_INFINITY));
}

/// The gate itself: an empty-named 2nd output still counts as declaring
/// 2 outputs, so this must take the scan path (NaN), not the 1-output
/// path -- `run_node` always gives every declared output a real name, so
/// this builds the node directly, the same way
/// `maxpool_empty_second_output_name_skips_indices` does.
#[test]
fn maxpool_nan_empty_named_second_output_takes_scan_path() {
    let x = t_f32(&[1, 1, 2], vec![f32::NAN, 1.0]);
    let node_proto = NodeProto {
        input: vec!["in0".to_string()],
        output: vec!["out0".to_string(), String::new()],
        op_type: "MaxPool".to_string(),
        attribute: vec![attr_ints("kernel_shape", vec![2])],
        ..Default::default()
    };
    let node = turbonnx_onnx::__private::ops::Node::new("MaxPool", 12, &node_proto);
    let outs =
        turbonnx_onnx::__private::ops::run_op(&node, vec![Some(std::borrow::Cow::Borrowed(&x))])
            .expect("MaxPool with an empty-named 2nd output");
    let Tensor::F32(y) = &outs[0] else {
        panic!("Y must be F32");
    };
    assert!(y.iter().next().unwrap().is_nan());
}

#[test]
fn maxpool_nan_with_indices_matches_oracle_scan_path() {
    let x = t_f32(&[1, 1, 2], vec![f32::NAN, 1.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![2])],
        vec![x],
        2,
    )
    .expect("MaxPool with Indices");
    assert_close(
        "maxpool NaN with Indices oracle (Y)",
        &out[0],
        &t_f32(&[1, 1, 1], vec![f32::NAN]),
        1e-6,
        1e-6,
    );
    let turbonnx_onnx::Tensor::I64(idx) = &out[1] else {
        panic!("Indices must be I64");
    };
    assert_eq!(idx.iter().copied().collect::<Vec<_>>(), vec![0]);
}

// ---------------------------------------------------------------------------
// MaxPool's path gate is the node's declared output count. Both cases use
// a 2x2 `[1, NaN, 2, 3]` window, where the two paths disagree: the scan
// path seeds with the first value (1), and `NaN > 1` is false, so it drops
// a NaN that isn't first; the 1-output path propagates it. Both confirmed
// against onnxruntime 1.32.0.

#[test]
fn maxpool_empty_named_second_output_drops_a_later_nan() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, f32::NAN, 2.0, 3.0]);
    let node_proto = NodeProto {
        input: vec!["in0".to_string()],
        output: vec!["out0".to_string(), String::new()],
        op_type: "MaxPool".to_string(),
        attribute: vec![attr_ints("kernel_shape", vec![2, 2])],
        ..Default::default()
    };
    let node = turbonnx_onnx::__private::ops::Node::new("MaxPool", 12, &node_proto);
    let outs =
        turbonnx_onnx::__private::ops::run_op(&node, vec![Some(std::borrow::Cow::Borrowed(&x))])
            .expect("MaxPool with an empty-named 2nd output");
    assert_close(
        "maxpool [Y, ''] later NaN",
        &outs[0],
        &t_f32(&[1, 1, 1, 1], vec![3.0]),
        1e-6,
        1e-6,
    );
}

#[test]
fn maxpool_one_output_propagates_a_later_nan() {
    let x = t_f32(&[1, 1, 2, 2], vec![1.0, f32::NAN, 2.0, 3.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![2, 2])],
        vec![x],
        1,
    )
    .expect("MaxPool, 1 declared output");
    let Tensor::F32(y) = &out[0] else {
        panic!("Y must be F32");
    };
    assert!(y.iter().next().unwrap().is_nan());
}

/// The 1-output path orders `-0` below `+0`, so a window holding both
/// gives `+0` whichever comes first. ORT 1.32.0's global kernel on arm64
/// gives `+0` for this window too.
#[test]
fn maxpool_signed_zero_window_gives_positive_zero() {
    let x = t_f32(&[1, 1, 2, 2], vec![-0.0, 0.0, -0.0, -0.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![2, 2])],
        vec![x],
        1,
    )
    .expect("MaxPool, 1 declared output");
    let Tensor::F32(y) = &out[0] else {
        panic!("Y must be F32");
    };
    let v = *y.iter().next().unwrap();
    assert_eq!(v, 0.0);
    assert!(v.is_sign_positive(), "expected +0, got -0");
}

// ---------------------------------------------------------------------------
// Huge kernels over a 1-element input. The pool walk visits only the
// in-bounds kernel positions on every axis, so each of these returns at
// once, as onnxruntime 1.32.0 does; the values below are its outputs.

/// `count_include_pad`'s divisor is the product of the per-axis clipped
/// window sizes, 2 * 2^62 here, past `i64::MAX`, so this is `Err(Shape)`.
/// ORT returns `-5.42e-19` here: its `int64` divisor wraps to `-2^63`.
/// Returning an error instead of that wrapped average is deliberate.
#[test]
fn averagepool_count_include_pad_divisor_overflow_is_err() {
    let k = 1i64 << 62;
    let x = t_f32(&[1, 1, 1, 1], vec![5.0]);
    let err = run_node(
        "AveragePool",
        11,
        vec![
            attr_ints("kernel_shape", vec![2, k]),
            attr_ints("pads", vec![1, k - 1, 0, 0]),
            attr_i("count_include_pad", 1),
        ],
        vec![x],
        1,
    )
    .expect_err("an overflowing count_include_pad divisor must be Err");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

/// Kernel `[2^32, 2^32, 1]`: its size overflows `usize`, but only one
/// kernel position lands on the input. ORT returns 5.0; so do we.
#[test]
fn maxpool_huge_kernel_over_one_element_matches_oracle() {
    let k = 1i64 << 32;
    let x = t_f32(&[1, 1, 1, 1, 1], vec![5.0]);
    let out = run_node(
        "MaxPool",
        12,
        vec![
            attr_ints("kernel_shape", vec![k, k, 1]),
            attr_ints("pads", vec![k - 1, k - 1, 0, 0, 0, 0]),
        ],
        vec![x],
        1,
    )
    .expect("a huge kernel over one in-bounds element must run");
    assert_close(
        "maxpool kernel [2^32, 2^32, 1]",
        &out[0],
        &t_f32(&[1, 1, 1, 1, 1], vec![5.0]),
        0.0,
        0.0,
    );
}

/// Same input through AveragePool (`count_include_pad = 0`, so the
/// divisor is the one in-bounds element). ORT returns 5.0; so do we.
#[test]
fn averagepool_huge_kernel_over_one_element_matches_oracle() {
    let k = 1i64 << 32;
    let x = t_f32(&[1, 1, 1, 1, 1], vec![5.0]);
    let out = run_node(
        "AveragePool",
        11,
        vec![
            attr_ints("kernel_shape", vec![k, k, 1]),
            attr_ints("pads", vec![k - 1, k - 1, 0, 0, 0, 0]),
        ],
        vec![x],
        1,
    )
    .expect("a huge kernel over one in-bounds element must run");
    assert_close(
        "averagepool kernel [2^32, 2^32, 1]",
        &out[0],
        &t_f32(&[1, 1, 1, 1, 1], vec![5.0]),
        0.0,
        0.0,
    );
}

/// Kernel `[2^31, 2^31, 1]`: its size, 2^62, fits `usize`, so a walk over
/// every kernel position would take about 2^62 steps. Only one position
/// lands on the input, so this must return at once. ORT returns 5.0.
///
/// Runs on a spawned thread with a 30s deadline: if a future regression
/// turns the pool walk back into a loop over every kernel position, this
/// fails the suite instead of hanging it.
#[test]
fn maxpool_2_pow_62_kernel_returns_at_once() {
    let k = 1i64 << 31;
    let x = t_f32(&[1, 1, 1, 1, 1], vec![5.0]);

    // On a timeout below, this thread is never joined: it's left running
    // and, if the regression this guards against ever happens, dies only
    // when the test process itself exits.
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let out = run_node(
            "MaxPool",
            12,
            vec![
                attr_ints("kernel_shape", vec![k, k, 1]),
                attr_ints("pads", vec![k - 1, k - 1, 0, 0, 0, 0]),
            ],
            vec![x],
            1,
        );
        // The receiver may already be gone if it timed out; ignore that.
        let _ = tx.send(out);
    });

    let out = rx
        .recv_timeout(std::time::Duration::from_secs(30))
        .expect(
            "MaxPool over a [2^31, 2^31, 1] kernel did not return within 30s: \
             the pool walk likely regressed into visiting every kernel position",
        )
        .expect("a huge kernel over one in-bounds element must run");
    assert_close(
        "maxpool kernel [2^31, 2^31, 1]",
        &out[0],
        &t_f32(&[1, 1, 1, 1, 1], vec![5.0]),
        0.0,
        0.0,
    );
}

// ---------------------------------------------------------------------------
// Output-size overflow near i64::MAX. No oracle value here: a tensor with a
// dim this large can't be allocated to run through onnxruntime, so this
// only checks that turbonnx rejects the overflow with `Err`, not a panic.

/// `ceil_mode` on a spatial dim of `i64::MAX - 1` with k=1: the `f32`
/// quotient rounds up to 2^63, past `i64::MAX`, so the output size's
/// `+ 1` must be `Err(Shape)`, not an overflow panic. `N = 0` keeps the
/// input empty, so the shape is real. The helper itself is unit-tested
/// in geometry.rs (`pool_output_size_ceil_mode_near_i64_max_is_err`).
#[test]
fn maxpool_ceil_mode_near_i64_max_dim_is_err() {
    let x = t_f32(&[0, 1, (i64::MAX - 1) as usize], vec![]);
    let err = run_node(
        "MaxPool",
        12,
        vec![attr_ints("kernel_shape", vec![1]), attr_i("ceil_mode", 1)],
        vec![x],
        1,
    )
    .expect_err("an overflowing ceil_mode output size must be Err");
    assert!(matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)));
}

// ---------------------------------------------------------------------------
// SAME padding with a kernel smaller than the stride: the pad comes out
// negative (here (-1, -1)), which shifts each window into the input. Every
// expected value is ORT 1.32.0's.

fn same_k1_s3(extra: Vec<AttributeProto>) -> Vec<AttributeProto> {
    let mut a = vec![
        attr_ints("kernel_shape", vec![1]),
        attr_ints("strides", vec![3]),
        attr_s("auto_pad", "SAME_UPPER"),
    ];
    a.extend(extra);
    a
}

fn one_to_six() -> Vec<f32> {
    (1..=6).map(|v| v as f32).collect()
}

#[test]
fn pools_accept_a_negative_same_pad() {
    let x = t_f32(&[1, 1, 6], one_to_six());
    let want = t_f32(&[1, 1, 2], vec![2., 5.]);

    let y =
        run_node("AveragePool", 22, same_k1_s3(vec![]), vec![x.clone()], 1).expect("AveragePool");
    assert_close("AveragePool", &y[0], &want, 0.0, 0.0);

    let y = run_node(
        "MaxPool",
        22,
        same_k1_s3(vec![attr_ints("dilations", vec![2])]),
        vec![x.clone()],
        1,
    )
    .expect("MaxPool with dilations");
    assert_close("MaxPool dilations", &y[0], &want, 0.0, 0.0);

    let y = run_node("MaxPool", 22, same_k1_s3(vec![]), vec![x.clone()], 2)
        .expect("MaxPool with Indices");
    assert_close("MaxPool Y", &y[0], &want, 0.0, 0.0);
    assert_close(
        "MaxPool Indices",
        &y[1],
        &common::t_i64(&[1, 1, 2], vec![1, 4]),
        0.0,
        0.0,
    );

    let xu = common::t_u8(&[1, 1, 6], (1..=6).collect());
    let y = run_node("MaxPool", 22, same_k1_s3(vec![]), vec![xu], 1).expect("uint8 MaxPool");
    assert_close(
        "uint8 MaxPool",
        &y[0],
        &common::t_u8(&[1, 1, 2], vec![2, 5]),
        0.0,
        0.0,
    );

    // Single-output float MaxPool: ORT refuses this one; turbonnx runs it
    // like the other paths.
    let y = run_node("MaxPool", 22, same_k1_s3(vec![]), vec![x], 1).expect("float MaxPool");
    assert_close("float MaxPool", &y[0], &want, 0.0, 0.0);
}

#[test]
fn average_pool_negative_same_pad_clips_the_include_pad_divisor() {
    // x = 1..7, kernel 2, stride 4: SAME pad (0, -1) upper, (-1, 0) lower.
    let x = t_f32(&[1, 1, 7], (1..=7).map(|v| v as f32).collect());
    for auto_pad in ["SAME_UPPER", "SAME_LOWER"] {
        let y = run_node(
            "AveragePool",
            22,
            vec![
                attr_ints("kernel_shape", vec![2]),
                attr_ints("strides", vec![4]),
                attr_s("auto_pad", auto_pad),
                attr_i("count_include_pad", 1),
            ],
            vec![x.clone()],
            1,
        )
        .expect("AveragePool");
        assert_close(
            auto_pad,
            &y[0],
            &t_f32(&[1, 1, 2], vec![1.5, 5.5]),
            0.0,
            0.0,
        );
    }

    let x = t_f32(&[1, 1, 5, 5], (0..25).map(|v| v as f32).collect());
    let y = run_node(
        "AveragePool",
        22,
        vec![
            attr_ints("kernel_shape", vec![1, 2]),
            attr_ints("strides", vec![3, 4]),
            attr_s("auto_pad", "SAME_LOWER"),
        ],
        vec![x],
        1,
    )
    .expect("2-D AveragePool");
    assert_close(
        "2-D",
        &y[0],
        &t_f32(&[1, 1, 2, 2], vec![0., 3.5, 15., 18.5]),
        0.0,
        0.0,
    );
}

/// A kernel shape inferred from W gets the same "positive" check as an
/// explicit `kernel_shape`: a zero spatial dim is an error, not a
/// bias-filled output.
#[test]
fn conv_w_with_a_zero_spatial_dim_is_err() {
    let x = t_f32(&[1, 2, 5, 5], vec![1.0; 50]);
    let w = t_f32(&[4, 2, 0, 3], vec![]);
    let b = t_f32(&[4], vec![0., 1., 2., 3.]);
    let err = run_node("Conv", 21, vec![], vec![x.clone(), w, b], 1).expect_err("zero kernel dim");
    assert!(
        matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)),
        "{err:?}"
    );

    let w = t_f32(&[2, 4, 3, 0], vec![]);
    let err = run_node("ConvTranspose", 21, vec![], vec![x, w], 1).expect_err("zero kernel dim");
    assert!(
        matches!(err, turbonnx_onnx::TurbonnxError::Shape(_)),
        "{err:?}"
    );
}
