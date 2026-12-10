//! The transformer and dynamic-int8 rewrites (GELU, QuickGelu, LayerNorm,
//! DynamicQuantizeMatMul): each gives the unfused graph's outputs, fires
//! where onnxruntime's would, and never on a near miss.

mod common;
mod opt_models;

use common::{t_f32, t_i64, t_u8};
use opt_models::*;
use turbonnx_onnx::onnx::{ModelProto, ValueInfoProto};
use turbonnx_onnx::{Session, Tensor};

// ---------------------------------------------------------------------------
// GELU

/// GELU over `x`: `x {Div c | Mul c}` -> Erf -> Add(one) -> pattern 1
/// (`(x * half) * t`) or pattern 2 (`(x * t) * half`).
fn gelu_model(op: &str, c: f32, one: f32, half: f32, pattern_1: bool) -> ModelProto {
    let mut nodes = vec![
        node(op, &["x", "c"], &["d"], vec![]),
        node("Erf", &["d"], &["e"], vec![]),
        node("Add", &["one", "e"], &["t"], vec![]),
    ];
    if pattern_1 {
        nodes.push(node("Mul", &["half", "x"], &["h"], vec![]));
        nodes.push(node("Mul", &["t", "h"], &["y"], vec![]));
    } else {
        nodes.push(node("Mul", &["x", "t"], &["p"], vec![]));
        nodes.push(node("Mul", &["p", "half"], &["y"], vec![]));
    }
    let init = vec![scalar("c", c), scalar("one", one), scalar("half", half)];
    model(14, nodes, init, &["x"], &["y"])
}

// ---------------------------------------------------------------------------
// LayerNorm

const LN_C: usize = 48;

/// The decomposed LayerNorm over `x`'s last axis, with `axes` as the
/// ReduceMeans' axes (an attribute before opset 18, an input from 18).
fn ln_model(opset: i64, axes: &[i64]) -> ModelProto {
    let mean = |x: &str, out: &str| {
        if opset < 18 {
            node("ReduceMean", &[x], &[out], vec![ints("axes", axes)])
        } else {
            node("ReduceMean", &[x, "axes"], &[out], vec![])
        }
    };
    let nodes = vec![
        mean("x", "m"),
        node("Sub", &["x", "m"], &["d"], vec![]),
        node("Pow", &["d", "two"], &["sq"], vec![]),
        mean("sq", "v"),
        node("Add", &["v", "eps"], &["ve"], vec![]),
        node("Sqrt", &["ve"], &["sd"], vec![]),
        node("Div", &["d", "sd"], &["n"], vec![]),
        node("Mul", &["n", "gamma"], &["g"], vec![]),
        node("Add", &["beta", "g"], &["y"], vec![]),
    ];
    let mut init = vec![
        scalar("two", 2.0),
        scalar("eps", 1e-5),
        t_f32(&[LN_C], noise(LN_C, 3, 1.0)).to_proto("gamma"),
        t_f32(&[LN_C], noise(LN_C, 4, 1.0)).to_proto("beta"),
    ];
    if opset >= 18 {
        init.push(t_i64(&[axes.len()], axes.to_vec()).to_proto("axes"));
    }
    model(opset, nodes, init, &["x"], &["y"])
}

// ---------------------------------------------------------------------------
// Dynamic int8 MatMul

/// The rounded sqrt(2) some BERT exports divide by.
#[allow(clippy::excessive_precision)]
const SQRT_2_APPROX: f32 = 1.4142099618911743;

#[test]
fn fusion_matches_unfused() {
    let x = [3, 7, 200];
    // GELU: both of ORT's patterns, sqrt(2) and its BERT rounding, and the
    // multiply by 1/sqrt(2).
    let sqrt2 = std::f32::consts::SQRT_2;
    for (label, m) in [
        ("gelu p2", gelu_model("Div", sqrt2, 1.0, 0.5, false)),
        ("gelu p1", gelu_model("Div", sqrt2, 1.0, 0.5, true)),
        (
            "gelu approx",
            gelu_model("Div", SQRT_2_APPROX, 1.0, 0.5, false),
        ),
        (
            "gelu mul",
            gelu_model("Mul", std::f32::consts::FRAC_1_SQRT_2, 1.0, 0.5, true),
        ),
    ] {
        check(label, &m, "gelu", 1, &x, 0.0);
    }
    // Above the threaded-split size.
    let big = gelu_model("Div", sqrt2, 1.0, 0.5, false);
    check("gelu threaded", &big, "gelu", 1, &[2, 70_000], 0.0);

    // QuickGelu, either Mul operand order.
    for (label, ins) in [("quick_gelu", ["x", "s"]), ("quick_gelu rev", ["s", "x"])] {
        let m = model(
            13,
            vec![
                node("Sigmoid", &["x"], &["s"], vec![]),
                node("Mul", &ins, &["y"], vec![]),
            ],
            vec![],
            &["x"],
            &["y"],
        );
        check(label, &m, "quick_gelu", 1, &x, 0.0);
    }

    // LayerNorm: opset 13 (before LayerNormalization exists), 17, and 18
    // with axes as an input.
    for opset in [13, 17, 18] {
        let label = format!("layer_norm opset {opset}");
        check(
            &label,
            &ln_model(opset, &[-1]),
            "layer_norm",
            1,
            &[2, 5, LN_C],
            1e-5,
        );
    }

    // DynamicQuantizeMatMul, U8 and I8 weights, with and without bias.
    for signed in [false, true] {
        for bias in [false, true] {
            let label = format!("dq_matmul signed {signed} bias {bias}");
            check(
                &label,
                &dq_model(signed, bias, &["y"]),
                "dq_matmul",
                1,
                &[2, 3, K],
                0.0,
            );
        }
    }
    // One DynamicQuantizeLinear feeding three MatMulIntegers: each becomes a
    // DynamicQuantizeMatMul of x, the DynamicQuantizeLinear goes.
    let shared = dq_model(true, true, &["y0", "y1", "y2"]);
    check("dq_matmul shared", &shared, "dq_matmul", 3, &[4, K], 0.0);
}

#[test]
fn near_miss_gelu_constant_does_not_fuse() {
    let sqrt2 = std::f32::consts::SQRT_2;
    for (label, m) in [
        ("half 0.5001", gelu_model("Div", sqrt2, 1.0, 0.5001, false)),
        ("one 1.0001", gelu_model("Div", sqrt2, 1.0001, 0.5, true)),
        ("divisor 1.4143", gelu_model("Div", 1.4143, 1.0, 0.5, false)),
        (
            "divide by 1/sqrt2",
            gelu_model("Div", std::f32::consts::FRAC_1_SQRT_2, 1.0, 0.5, false),
        ),
        (
            "multiply by sqrt2",
            gelu_model("Mul", sqrt2, 1.0, 0.5, true),
        ),
    ] {
        check(label, &m, "gelu", 0, &[2, 50], 0.0);
    }
}

#[test]
fn gelu_value_read_twice_or_a_graph_output_does_not_fuse() {
    let mut m = gelu_model("Div", std::f32::consts::SQRT_2, 1.0, 0.5, false);
    m.graph.as_mut().unwrap().output.push(ValueInfoProto {
        name: "e".to_string(),
        ..Default::default()
    });
    check("erf output is a graph output", &m, "gelu", 0, &[2, 50], 0.0);

    let mut m = model(
        13,
        vec![
            node("Sigmoid", &["x"], &["s"], vec![]),
            node("Mul", &["x", "s"], &["y"], vec![]),
            node("Relu", &["s"], &["z"], vec![]),
        ],
        vec![],
        &["x"],
        &["y", "z"],
    );
    check("sigmoid read twice", &m, "quick_gelu", 0, &[2, 50], 0.0);
    // Mul(sigmoid(x), w) with another value is not x * sigmoid(x).
    m.graph.as_mut().unwrap().node = vec![
        node("Sigmoid", &["x"], &["s"], vec![]),
        node("Relu", &["x"], &["r"], vec![]),
        node("Mul", &["r", "s"], &["y"], vec![]),
        node("Identity", &["r"], &["z"], vec![]),
    ];
    check("mul by another value", &m, "quick_gelu", 0, &[2, 50], 0.0);
}

#[test]
fn layer_norm_wrong_axis_does_not_fuse() {
    for (label, axes) in [("axis -2", [-2]), ("axis 2", [2]), ("axis 1", [1])] {
        for opset in [13, 18] {
            let label = format!("{label} opset {opset}");
            check(
                &label,
                &ln_model(opset, &axes),
                "layer_norm",
                0,
                &[2, 5, LN_C],
                0.0,
            );
        }
    }
    // keepdims 0 changes what the Sub broadcasts.
    let mut m = ln_model(13, &[-1]);
    for n in &mut m.graph.as_mut().unwrap().node {
        if n.op_type == "ReduceMean" {
            n.attribute.push(int("keepdims", 0));
        }
    }
    let on = session(&m, None);
    assert_eq!(count(&on, "layer_norm"), 0, "keepdims 0");
    // Sub(mean, x) is not x - mean.
    let mut m = ln_model(17, &[-1]);
    m.graph.as_mut().unwrap().node[1].input.reverse();
    check("sub reversed", &m, "layer_norm", 0, &[2, 5, LN_C], 0.0);
}

#[test]
fn dq_matmul_with_non_initializer_b_does_not_fuse() {
    let mut m = dq_model(false, true, &["y"]);
    let g = m.graph.as_mut().unwrap();
    g.input.push(ValueInfoProto {
        name: "B".to_string(),
        ..Default::default()
    });
    let b = g.initializer.iter().position(|t| t.name == "B").unwrap();
    let b = g.initializer.remove(b);
    let on = session(&m, None);
    assert_eq!(count(&on, "dq_matmul"), 0);
    let off = session(&m, Some("dq_matmul"));
    let b = Tensor::from_proto(&b).unwrap();
    let mut f = feed(&[2, K], 3.0);
    f.push(("B".to_string(), b));
    assert_bits("B fed", &run(&on, f.clone()), &run(&off, f));
}

#[test]
fn dq_matmul_holds_b_once() {
    let m = dq_model(true, true, &["y0", "y1"]);
    let on = session(&m, None);
    assert_eq!(count(&on, "dq_matmul"), 2);
    assert_eq!(
        on.prepacked_weights(),
        (2, 0),
        "B packed per node, held once"
    );
    let off = session(&m, Some("dq_matmul"));
    assert_bits(
        "held once",
        &run(&on, feed(&[3, K], 3.0)),
        &run(&off, feed(&[3, K], 3.0)),
    );
}

#[test]
fn dq_matmul_per_column_scale_matches_unfused() {
    // A per-column B scale: one scale per column in the f32 epilogue, the
    // unfused Mul's values.
    let mut m = dq_model(false, true, &["y"]);
    let g = m.graph.as_mut().unwrap();
    let bs = g.initializer.iter_mut().find(|t| t.name == "bs").unwrap();
    *bs = t_f32(&[N], noise(N, 8, 0.02)).to_proto("bs");
    check("per-column scale", &m, "dq_matmul", 1, &[2, 3, K], 0.0);
}

#[test]
fn malformed_neighbours_are_left_alone() {
    let sqrt2 = std::f32::consts::SQRT_2;
    let mut cases = Vec::new();
    let mut m = gelu_model("Div", sqrt2, 1.0, 0.5, false);
    m.graph.as_mut().unwrap().node[1]
        .input
        .push("x".to_string());
    cases.push(("erf with two inputs", m, "gelu", 0));
    let mut m = gelu_model("Div", sqrt2, 1.0, 0.5, false);
    m.graph.as_mut().unwrap().node[2]
        .output
        .push("t2".to_string());
    cases.push(("add with two outputs", m, "gelu", 0));
    let mut m = ln_model(17, &[-1]);
    m.graph.as_mut().unwrap().node[5]
        .input
        .push("x".to_string());
    cases.push(("sqrt with two inputs", m, "layer_norm", 0));
    let mut m = ln_model(17, &[-1]);
    m.graph.as_mut().unwrap().node[0].input.clear();
    cases.push(("mean with no input", m, "layer_norm", 0));
    let mut m = dq_model(false, true, &["y"]);
    m.graph.as_mut().unwrap().node[2].input.clear();
    cases.push(("cast with no input", m, "dq_matmul", 0));
    let mut m = dq_model(false, true, &["y"]);
    m.graph.as_mut().unwrap().node[0]
        .output
        .push("extra".to_string());
    // The MatMul still becomes MatMulIntegerToFloat; the DynamicQuantizeLinear stays.
    cases.push(("dql with four outputs", m, "dq_matmul", 1));
    for (label, m, pass, fires) in cases {
        let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
        let s = Session::new(m).unwrap_or_else(|e| panic!("{label}: {e}"));
        assert_eq!(count(&s, pass), fires, "{label}");
    }
}

/// A copy of `m` where node `k`'s inputs are swapped.
fn swapped(m: &ModelProto, k: usize) -> ModelProto {
    let mut m = m.clone();
    m.graph.as_mut().unwrap().node[k].input.reverse();
    m
}

/// A copy of `m` where initializer `name` is computed from x instead, by a
/// node of `op`: no longer a constant.
fn computed(m: &ModelProto, name: &str, op: &str) -> ModelProto {
    let mut m = m.clone();
    let g = m.graph.as_mut().unwrap();
    g.initializer.retain(|t| t.name != name);
    g.node.insert(0, node(op, &["x"], &[name], vec![]));
    m
}

/// Each LayerNorm condition refuses on its own; each operand order ORT
/// accepts for GELU and for MatMulIntegerToFloat's Mul still fuses; zero
/// points absent or per column go through the fused op; and QuickGelu off
/// F32 takes the unfused path.
#[test]
fn near_misses_refuse_and_accepted_orders_fuse() {
    let x = [2, 5, LN_C];
    let ln = ln_model(17, &[-1]);
    let near: Vec<(&str, ModelProto)> = vec![
        ("pow 3", with_init(&ln, "two", t_f32(&[], vec![3.0]))),
        ("eps not constant", computed(&ln, "eps", "Sigmoid")),
        (
            "beta another shape",
            with_init(&ln, "beta", t_f32(&[1], vec![0.25])),
        ),
        ("gamma not constant", computed(&ln, "gamma", "Sigmoid")),
    ];
    for (label, m) in near {
        check(label, &m, "layer_norm", 0, &x, 0.0);
    }

    let sqrt2 = std::f32::consts::SQRT_2;
    let half = std::f32::consts::FRAC_1_SQRT_2;
    let p2 = gelu_model("Div", sqrt2, 1.0, 0.5, false);
    for (label, m) in [
        (
            "gelu Mul(c, x)",
            swapped(&gelu_model("Mul", half, 1.0, 0.5, true), 0),
        ),
        ("gelu Add(erf, 1)", swapped(&p2, 2)),
        ("gelu Mul(0.5, p)", swapped(&p2, 4)),
    ] {
        check(label, &m, "gelu", 1, &[2, 50], 0.0);
    }

    let dq = dq_model(false, true, &["y"]);
    let no_bzp = {
        let mut m = dq.clone();
        let g = m.graph.as_mut().unwrap();
        g.node[1].input.truncate(3);
        g.initializer.retain(|t| t.name != "bzp");
        m
    };
    let per_column = with_init(
        &dq,
        "bzp",
        t_u8(&[N], (0..N).map(|j| 120 + j as u8).collect()),
    );
    for (label, m) in [
        ("mitf Mul(scale, cast)", swapped(&dq, 4)),
        ("dq zp_B absent", no_bzp),
        ("dq zp_B per column", per_column),
    ] {
        check(label, &m, "dq_matmul", 1, &[2, 3, K], 0.0);
    }

    // QuickGelu fuses whatever x's type; off F32 it runs the unfused ops.
    let m = model(
        13,
        vec![
            node("Sigmoid", &["x"], &["s"], vec![]),
            node("Mul", &["x", "s"], &["y"], vec![]),
        ],
        vec![],
        &["x"],
        &["y"],
    );
    let (off, on) = (session(&m, Some("quick_gelu")), session(&m, None));
    assert_eq!(count(&on, "quick_gelu"), 1);
    let feed = || {
        let v = noise(100, 9, 3.0).into_iter().map(f64::from).collect();
        vec![("x".to_string(), common::t_f64(&[2, 50], v))]
    };
    let (got, want) = (on.run(feed()), off.run(feed()));
    match (got, want) {
        (Ok(g), Ok(w)) => assert_eq!(format!("{g:?}"), format!("{w:?}"), "F64 QuickGelu"),
        (Err(g), Err(w)) => assert_eq!(g.to_string(), w.to_string(), "F64 QuickGelu"),
        (g, w) => panic!("F64 QuickGelu: fused {g:?}, unfused {w:?}"),
    }
}

/// x's last dim 1 with gamma `[48]`, and x's last dim 0 with gamma `[1]`:
/// the decomposed graph runs (broadcasting, or giving an empty tensor), the
/// fused LayerNormalization returns `Err`, never a panic. A known gap,
/// named in `match_ln`'s doc.
#[test]
fn degenerate_layer_norm_shapes_err_once_fused() {
    let ln = ln_model(17, &[-1]);
    let one = with_init(
        &with_init(&ln, "gamma", t_f32(&[1], vec![0.5])),
        "beta",
        t_f32(&[1], vec![0.25]),
    );
    for (label, m, x) in [("last dim 1", &ln, [2, 1]), ("last dim 0", &one, [2, 0])] {
        let (off, on) = (session(m, Some("layer_norm")), session(m, None));
        assert_eq!(count(&on, "layer_norm"), 1, "{label}");
        off.run(feed(&x, 1.0))
            .unwrap_or_else(|e| panic!("{label}: unfused must run: {e}"));
        assert!(on.run(feed(&x, 1.0)).is_err(), "{label}: fused gives Err");
    }
}

/// Operands `qgemm_f32` doesn't take go through `to_float`'s unfused steps,
/// and give the unfused graph's bits: a per-row A zero point or scale, an A
/// that is a strided view, and a bias of a higher rank than the output (ORT's
/// `CheckBiasShape` fuses it), for MatMulIntegerToFloat and, after its own
/// DynamicQuantizeLinear, for DynamicQuantizeMatMul. A scalar bias fails
/// `CheckBiasShape`, so its Add stays outside the fused op.
#[test]
fn fused_int8_fallbacks_match_unfused() {
    const M: usize = 5;
    let scale = || t_f32(&[], vec![0.031]);
    let zero = || t_u8(&[], vec![126]);
    let per_row_zero = t_u8(&[M], (0..M).map(|i| 120 + i as u8).collect());
    let deep_bias = |m: &ModelProto| with_init(m, "bias", t_f32(&[1, 1, N], noise(N, 6, 1.0)));
    let plain = mitf_model(true, zero());
    for (label, m, strided, a_scale) in [
        (
            "per-row A zero point",
            mitf_model(true, per_row_zero),
            false,
            scale(),
        ),
        (
            "per-row A scale",
            plain.clone(),
            false,
            t_f32(&[M, 1], noise(M, 12, 0.05)),
        ),
        ("strided A", plain.clone(), true, scale()),
        ("bias [1, 1, N]", deep_bias(&plain), false, scale()),
    ] {
        check_fed(&format!("MatMulIntegerToFloat {label}"), &m, 1, || {
            feed_a(&[M, K], strided, a_scale.clone())
        });
    }
    let dq = dq_model(false, true, &["y"]);
    check(
        "DynamicQuantizeMatMul bias [1, 1, N]",
        &deep_bias(&dq),
        "dq_matmul",
        1,
        &[M, K],
        0.0,
    );
    let scalar_bias = with_init(&dq, "bias", t_f32(&[], vec![0.5]));
    check(
        "scalar bias stays an Add",
        &scalar_bias,
        "dq_matmul",
        1,
        &[2, 3, K],
        0.0,
    );
}

/// The DynamicQuantizeMatMuls sharing one x share its packed A within a run
/// only: a second run of other values gives the unfused graph's bits too.
#[test]
fn shared_a_is_per_run() {
    let m = dq_model(true, true, &["y0", "y1", "y2"]);
    let (off, on) = (session(&m, Some("dq_matmul")), session(&m, None));
    assert_eq!(count(&on, "dq_matmul"), 3);
    for scale in [3.0, 0.5] {
        let label = format!("x scale {scale}");
        assert_bits(
            &label,
            &run(&on, feed(&[4, K], scale)),
            &run(&off, feed(&[4, K], scale)),
        );
    }
}

/// A DynamicQuantizeLinear whose A or zero point another node reads too
/// stays (were it folded, the Cast would read a value nothing writes), and
/// its readers stay MatMulIntegerToFloats.
#[test]
fn dql_read_elsewhere_is_not_folded() {
    for value in ["q", "qz"] {
        let mut m = dq_model(false, true, &["y0", "y1"]);
        let g = m.graph.as_mut().unwrap();
        g.node
            .push(node("Cast", &[value], &["qf"], vec![int("to", 1)]));
        g.output.push(ValueInfoProto {
            name: "qf".to_string(),
            ..Default::default()
        });
        check(
            &format!("{value} read by a Cast"),
            &m,
            "dq_matmul",
            2,
            &[4, K],
            0.0,
        );
    }
}

/// LayerNorm over a non-last axis: x `[2, C, C]` normalised over axis 1 (or -2), gamma and beta
/// rank-1 `[C]` as in the fusable form, so only the axis differs. A valid graph that is not
/// `LayerNormalization(axis -1)`: it must not fuse, and the outputs stay the unfused bits.
#[test]
fn layer_norm_non_last_axis_does_not_fuse() {
    for axis in [1, -2] {
        for opset in [13, 17, 18] {
            let label = format!("axis {axis} opset {opset}");
            let m = ln_model(opset, &[axis]);
            check(&label, &m, "layer_norm", 0, &[2, LN_C, LN_C], 0.0);
        }
    }
}

/// PP-OCRv5 rec's five decomposed LayerNorms (`x - ReduceMean(x)`, `Pow 2`, `ReduceMean`,
/// `Add eps`, `Sqrt`, `Div`, `Mul gamma`, `Add beta`, each between Identity nodes) all fuse:
/// 5 rewrites, the count of the Pow-form patterns onnxruntime 1.32's `LayerNormFusion` matches
/// in this model. ORT's optimised graph holds 3 `LayerNormalization` and 1
/// `SkipLayerNormalization` for them (its TransposeOptimizer first pushes the encoder's input
/// Transpose through the first pattern's ReduceMean and Sub, so that one no longer matches; the
/// last becomes SkipLayerNormalization with its residual Add). turbonnx emits a standard
/// `LayerNormalization` for each and leaves every residual Add separate (G-R15). The outputs
/// meet the f32 bars (rtol 1e-3, atol 1e-4) against the fixture's ORT outputs.
#[test]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn ppocr_rec_layer_norms_fuse() {
    let root = std::env::var_os("TURBONNX_FIXTURES").expect("TURBONNX_FIXTURES is unset");
    let dir = std::path::Path::new(&root).join("ppocr_v5_rec_deva");
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    let s = Session::from_path(&dir.join("model.onnx")).expect("session");
    assert_eq!(count(&s, "layer_norm"), 5, "layer_norm rewrites");
    let set = dir.join("test_data_set_0");
    let x = common::read_pb(set.join("input_0.pb"));
    let got = s.run(vec![(s.input_names()[0].clone(), x)]).expect("run");
    let want = common::read_pb(set.join("output_0.pb"));
    common::assert_close("ppocr_v5_rec_deva", &got[0].1, &want, 1e-3, 1e-4);
}
