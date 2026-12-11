//! Conv's im2col scratch has a fixed size per task, whatever the image: a conv whose pairs'
//! whole column matrices together fit 8 MiB fills them whole (one buffer per pair); otherwise
//! one buffer holds at most 1 MiB (or 130 columns of a kernel deeper than 2016). The 1x1
//! stride-1 path takes none, and a conv allocates at most one buffer per thread.
//! On aarch64 each runs on `turbonnx_cpu::Sgemm`, which reads im2col's row-major tile in place.
//! Its own test binary, so the process-wide probes see only these runs.

use std::borrow::Cow;

use ndarray::{ArrayD, IxDyn};
use turbonnx_onnx::__private::onnx::{AttributeProto, NodeProto};
use turbonnx_onnx::__private::ops::{
    Node, conv_scratch_allocs, conv_scratch_peak, reset_conv_scratch_peak, run_op,
};
use turbonnx_onnx::Tensor;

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

/// What one conv used: the largest buffer, the most bytes in use at once, the buffers
/// allocated, and whether it ran on `Sgemm` wherever that runs (aarch64).
struct Peak {
    one: usize,
    live: usize,
    allocs: usize,
    own: bool,
}

/// Runs one Conv on a pool of `threads`.
fn conv_peak(x: &[usize], w: &[usize], attrs: Vec<AttributeProto>, threads: usize) -> Peak {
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
    let calls = turbonnx_cpu::sgemm_calls();
    pool.install(|| {
        run_op(
            &node,
            vec![Some(Cow::Borrowed(&xt)), Some(Cow::Borrowed(&wt))],
        )
    })
    .expect("conv");
    let (one, live) = conv_scratch_peak();
    Peak {
        one,
        live,
        allocs: conv_scratch_allocs(),
        own: turbonnx_cpu::sgemm_calls() > calls || !cfg!(target_arch = "aarch64"),
    }
}

/// At most `limit` bytes per buffer, and at most one buffer per thread, also when a unit
/// blocked in the gemm's nested `join` runs another task.
fn check(label: &str, p: &Peak, limit: usize, threads: usize) {
    println!(
        "{label} at {threads} threads: largest {} B, in use {} B, {} allocations",
        p.one, p.live, p.allocs
    );
    assert!(p.own, "{label}, {threads} threads: Sgemm never ran");
    assert!(
        p.one > 0 && p.one <= limit,
        "{label}, {threads} threads: one buffer {} B",
        p.one
    );
    assert!(
        (1..=threads).contains(&p.allocs) && p.live <= p.allocs * p.one,
        "{label}, {threads} threads: {} allocations, {} B in use",
        p.allocs,
        p.live
    );
}

#[test]
fn conv_scratch_is_bounded() {
    let pad = || vec![ints("pads", &[1, 1, 1, 1])];
    // At most 8 MiB of column matrix is filled whole, as before tiling.
    let p = conv_peak(&[1, 16, 96, 96], &[32, 16, 3, 3], pad(), 8);
    assert_eq!((p.one, p.allocs), (144 * 9216 * 4, 1), "small conv");
    for threads in [1, 8, 3] {
        // 144 x 65536 columns: a 37.7 MB im2col untiled.
        let p = conv_peak(&[1, 16, 256, 256], &[32, 16, 3, 3], pad(), threads);
        check("3x3", &p, BUDGET, threads);

        // A batch of 4 whose pairs are 5.3 MB each, 21 MB together: tiled, not 4 whole.
        let p = conv_peak(&[4, 16, 96, 96], &[32, 16, 3, 3], pad(), threads);
        check("batch", &p, BUDGET, threads);

        // 4 groups of 2.7 MB each, 10.6 MB together: tiled likewise.
        let mut attrs = pad();
        attrs.push(AttributeProto {
            name: "group".into(),
            r#type: 2,
            i: 4,
            ..Default::default()
        });
        let p = conv_peak(&[1, 32, 96, 96], &[32, 8, 3, 3], attrs, threads);
        check("small groups", &p, BUDGET, threads);

        // Grouped (4 groups of 8 channels), strided: the same rule (72 x 36864 columns per
        // group, 10.6 MB untiled, past the 8 MiB a pair may fill whole).
        let mut attrs = pad();
        attrs.push(AttributeProto {
            name: "group".into(),
            r#type: 2,
            i: 4,
            ..Default::default()
        });
        attrs.push(ints("strides", &[2, 2]));
        let p = conv_peak(&[1, 32, 384, 384], &[32, 8, 3, 3], attrs, threads);
        check("grouped", &p, BUDGET, threads);

        // A kernel deeper than 2015 (2048 x 9): tiles narrow to 130 columns, past the budget
        // but no wider than the bits allow (more than 64 columns).
        let p = conv_peak(&[1, 2048, 20, 20], &[4, 2048, 3, 3], pad(), threads);
        check("deep", &p, 2048 * 9 * 130 * 4, threads);

        // 1x1, stride 1, no pad: the gemm reads X itself, no scratch at all.
        let p = conv_peak(&[1, 64, 128, 128], &[32, 64, 1, 1], vec![], threads);
        assert_eq!((p.one, p.live, p.allocs, p.own), (0, 0, 0, true), "1x1");
    }
}
