//! Conv's im2col scratch has a fixed size per task, whatever the image: one buffer holds at
//! most 1 MiB (or 256 columns of a kernel deeper than 1024), the 1x1 stride-1 path takes none,
//! and the buffers alive at once stay within a few per worker. Its own test binary, so the
//! process-wide probe sees only these runs.

use std::borrow::Cow;

use ndarray::{ArrayD, IxDyn};
use turbonnx_onnx::Tensor;
use turbonnx_onnx::onnx::{AttributeProto, NodeProto};
use turbonnx_onnx::ops::{Node, conv_scratch_peak, reset_conv_scratch_peak, run_op};

const BUDGET: usize = 1 << 20;

fn ints(name: &str, v: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: 7,
        ints: v.to_vec(),
        ..Default::default()
    }
}

fn f32s(shape: &[usize], seed: u32) -> Tensor {
    let n: usize = shape.iter().product();
    let mut s = seed;
    let v = (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect();
    Tensor::F32(ArrayD::from_shape_vec(IxDyn(shape), v).expect("shape"))
}

/// Runs one Conv on a pool of `threads` and returns `(largest buffer, most alive)` in bytes.
fn conv_peak(
    x: &[usize],
    w: &[usize],
    attrs: Vec<AttributeProto>,
    threads: usize,
) -> (usize, usize) {
    let proto = NodeProto {
        input: vec!["x".into(), "w".into()],
        output: vec!["y".into()],
        op_type: "Conv".into(),
        attribute: attrs,
        ..Default::default()
    };
    let node = Node::new("Conv", 11, &proto);
    let (xt, wt) = (f32s(x, 1), f32s(w, 2));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("pool");
    reset_conv_scratch_peak();
    pool.install(|| {
        run_op(
            &node,
            vec![Some(Cow::Borrowed(&xt)), Some(Cow::Borrowed(&wt))],
        )
    })
    .expect("conv");
    conv_scratch_peak()
}

#[test]
fn conv_scratch_is_bounded() {
    let pad = || vec![ints("pads", &[1, 1, 1, 1])];
    for threads in [1, 8, 3] {
        // 144 x 65536 columns: a 37.7 MB im2col untiled.
        let (one, live) = conv_peak(&[1, 16, 256, 256], &[32, 16, 3, 3], pad(), threads);
        println!("3x3 at {threads} threads: largest {one} B, alive {live} B");
        assert!(
            one > 0 && one <= BUDGET,
            "{threads} threads: one buffer {one} B"
        );
        assert!(
            live <= 2 * threads * BUDGET,
            "{threads} threads: {live} B alive"
        );

        // Grouped (4 groups of 8 channels), strided: the same rule.
        let mut attrs = pad();
        attrs.push(AttributeProto {
            name: "group".into(),
            r#type: 2,
            i: 4,
            ..Default::default()
        });
        attrs.push(ints("strides", &[2, 2]));
        let (one, live) = conv_peak(&[1, 32, 256, 256], &[32, 8, 3, 3], attrs, threads);
        assert!(
            one > 0 && one <= BUDGET,
            "grouped, {threads} threads: one buffer {one} B"
        );
        assert!(
            live <= 2 * threads * BUDGET,
            "grouped, {threads} threads: {live} B alive"
        );

        // A kernel deeper than 1024 (2048 x 9): tiles stay 256 columns wide.
        let (one, live) = conv_peak(&[1, 2048, 20, 20], &[4, 2048, 3, 3], pad(), threads);
        assert!(
            one > 0 && one <= 2048 * 9 * 256 * 4,
            "deep, {threads} threads: one buffer {one} B"
        );
        assert!(
            live <= 2 * threads * 2048 * 9 * 256 * 4,
            "deep, {threads} threads: {live} B alive"
        );

        // 1x1, stride 1, no pad: the gemm reads X itself, no scratch at all.
        assert_eq!(
            conv_peak(&[1, 64, 128, 128], &[32, 64, 1, 1], vec![], threads),
            (0, 0)
        );
    }
}
