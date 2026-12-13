//! The fused int8 ops write their f32 result straight from the GEMM. The
//! count of i32 tensors they build is process-wide, so this file holds one
//! test and no other test drives them in its process.

mod common;
mod opt_models;

use common::{t_f32, t_u8};
use opt_models::*;
use turbonnx_onnx::__private::onnx::ModelProto;
use turbonnx_onnx::__private::ops::i32_intermediates;
use turbonnx_onnx::Tensor;

/// DynamicQuantizeMatMuls (one alone, three sharing one x), and a
/// MatMulIntegerToFloat, U8 and I8 weights, with and without bias, one scale
/// or one per column, B's zero point per tensor or per column, a strided x:
/// no i32 tensor, the unfused graph's bits. Then a per-row A zero point takes
/// `to_float`, which the count shows.
#[test]
fn fused_int8_ops_build_no_i32_tensor() {
    let per_column_scale = |m: ModelProto| with_init(&m, "bs", t_f32(&[N], noise(N, 8, 0.02)));
    let per_column_zp = |m: ModelProto| {
        with_init(
            &m,
            "bzp",
            t_u8(&[N], (0..N).map(|j| 120 + j as u8).collect()),
        )
    };
    for signed in [false, true] {
        for bias in [false, true] {
            for (what, outs, x) in [
                ("one", &["y"][..], &[2, 150, K][..]),
                ("three sharing x", &["y0", "y1", "y2"][..], &[4, K][..]),
            ] {
                let m = dq_model(signed, bias, outs);
                let mut cases = vec![
                    ("", m.clone()),
                    (" per-column scale", per_column_scale(m.clone())),
                ];
                if !signed {
                    cases.push((" per-column zero point", per_column_zp(m)));
                }
                for (case, m) in cases {
                    let label = format!("{what} signed {signed} bias {bias}{case}");
                    check(&label, &m, "dq_matmul", outs.len(), x, 0.0);
                }
            }
        }
    }
    // A strided x (here a feed in another layout) is copied to row-major, not sent to the
    // unfused path.
    let m = dq_model(false, true, &["y"]);
    let strided = || {
        let Tensor::F32(a) = t_f32(&[K, 150, 2], noise(2 * 150 * K, 9, 3.0)) else {
            unreachable!()
        };
        vec![("x".to_string(), Tensor::F32(a.reversed_axes()))]
    };
    let (off, on) = (session(&m, Some("dq_matmul")), session(&m, None));
    assert_bits("strided x", &run(&on, strided()), &run(&off, strided()));
    let mitf = mitf_model(true, t_u8(&[], vec![126]));
    check_fed("MatMulIntegerToFloat", &mitf, 1, || {
        feed_a(&[5, K], false, t_f32(&[], vec![0.031]))
    });
    assert_eq!(
        i32_intermediates(),
        0,
        "a fused int8 op built an i32 tensor"
    );

    let per_row = mitf_model(true, t_u8(&[5], vec![120, 121, 122, 123, 124]));
    check_fed("per-row A zero point", &per_row, 1, || {
        feed_a(&[5, K], false, t_f32(&[], vec![0.031]))
    });
    assert_eq!(i32_intermediates(), 1, "to_float builds one i32 tensor");
}
