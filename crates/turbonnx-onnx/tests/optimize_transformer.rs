//! The transformer and dynamic-int8 rewrites (GELU, QuickGelu, LayerNorm,
//! DynamicQuantizeMatMul): each gives the unfused graph's outputs, fires
//! where onnxruntime's would, and never on a near miss.

mod common;

use std::sync::Mutex;

use common::{assert_close, t_f32, t_i8, t_i64, t_u8};
use turbonnx_onnx::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    ValueInfoProto,
};
use turbonnx_onnx::{DISABLE_OPT_ENV, Session, Tensor};

/// Every test here sets `DISABLE_OPT_ENV` and builds a session under this
/// lock, so no two touch the environment at once.
static ENV: Mutex<()> = Mutex::new(());

fn session(model: &ModelProto, disabled: Option<&str>) -> Session {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the environment is only read or written under `ENV` in this
    // test binary, and `Session::new` reads it on this thread.
    unsafe {
        match disabled {
            Some(v) => std::env::set_var(DISABLE_OPT_ENV, v),
            None => std::env::remove_var(DISABLE_OPT_ENV),
        }
    }
    let s = Session::new(model.clone());
    unsafe { std::env::remove_var(DISABLE_OPT_ENV) };
    s.expect("session")
}

fn node(op: &str, inputs: &[&str], outputs: &[&str], attribute: Vec<AttributeProto>) -> NodeProto {
    NodeProto {
        op_type: op.to_string(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        attribute,
        ..Default::default()
    }
}

fn ints(name: &str, v: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        ints: v.to_vec(),
        r#type: 7, // INTS
        ..Default::default()
    }
}

fn int(name: &str, v: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        i: v,
        r#type: 2, // INT
        ..Default::default()
    }
}

/// Deterministic values in [-scale, scale).
fn noise(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

fn scalar(name: &str, v: f32) -> TensorProto {
    t_f32(&[], vec![v]).to_proto(name)
}

fn model(
    opset: i64,
    nodes: Vec<NodeProto>,
    init: Vec<TensorProto>,
    inputs: &[&str],
    outputs: &[&str],
) -> ModelProto {
    let vi = |n: &&str| ValueInfoProto {
        name: n.to_string(),
        ..Default::default()
    };
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: opset,
        }],
        graph: Some(GraphProto {
            node: nodes,
            initializer: init,
            input: inputs.iter().map(vi).collect(),
            output: outputs.iter().map(vi).collect(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn feed(shape: &[usize], scale: f32) -> Vec<(String, Tensor)> {
    let n = shape.iter().product();
    vec![("x".to_string(), t_f32(shape, noise(n, 9, scale)))]
}

fn run(s: &Session, feed: Vec<(String, Tensor)>) -> Vec<(String, Tensor)> {
    s.run(feed).expect("run")
}

fn count(s: &Session, pass: &str) -> usize {
    s.opt_stats().0.get(pass).copied().unwrap_or(0)
}

/// Every output equal bit for bit.
fn assert_bits(label: &str, got: &[(String, Tensor)], want: &[(String, Tensor)]) {
    assert_eq!(got.len(), want.len(), "{label}: output count");
    for ((gn, g), (wn, w)) in got.iter().zip(want) {
        assert_eq!(gn, wn, "{label}: output order");
        let (Tensor::F32(g), Tensor::F32(w)) = (g, w) else {
            panic!("{label}: F32 outputs expected");
        };
        assert_eq!(g.shape(), w.shape(), "{label} {gn}: shape");
        let diff = g
            .iter()
            .zip(w.iter())
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        assert_eq!(diff, 0, "{label} {gn}: {diff} elements differ");
    }
}

/// Builds the session with `pass` on and off; checks it fired `fires`
/// times and that the outputs agree (bit for bit, or within rtol for
/// `rtol > 0`).
fn check(label: &str, m: &ModelProto, pass: &str, fires: usize, x: &[usize], rtol: f64) {
    let off = session(m, Some(pass));
    let on = session(m, None);
    assert_eq!(count(&off, pass), 0, "{label}: {pass} is off");
    assert_eq!(count(&on, pass), fires, "{label}: {pass} rewrites");
    let (want, got) = (run(&off, feed(x, 3.0)), run(&on, feed(x, 3.0)));
    if rtol == 0.0 {
        assert_bits(label, &got, &want);
    } else {
        for ((n, g), (_, w)) in got.iter().zip(&want) {
            assert_close(&format!("{label} {n}"), g, w, rtol, 1e-6);
        }
    }
}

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

const K: usize = 24;
const N: usize = 10;

/// A weight of `[K, N]` as U8 (`signed` false) or I8, with its zero point.
fn weight(signed: bool) -> Vec<TensorProto> {
    let raw = noise(K * N, 5, 127.0);
    if signed {
        vec![
            t_i8(&[K, N], raw.iter().map(|&v| v as i8).collect()).to_proto("B"),
            t_i8(&[], vec![0]).to_proto("bzp"),
        ]
    } else {
        vec![
            t_u8(&[K, N], raw.iter().map(|&v| (v + 128.0) as u8).collect()).to_proto("B"),
            t_u8(&[], vec![131]).to_proto("bzp"),
        ]
    }
}

/// `x` -> DynamicQuantizeLinear -> one MatMulInteger per entry of `outs`
/// (all reading B) -> Cast -> Mul(Mul(x_scale, b_scale)) -> Add(bias) when
/// `bias`, writing that entry.
fn dq_model(signed: bool, bias: bool, outs: &[&str]) -> ModelProto {
    let mut nodes = vec![node(
        "DynamicQuantizeLinear",
        &["x"],
        &["q", "qs", "qz"],
        vec![],
    )];
    for (k, out) in outs.iter().enumerate() {
        let v = |s: &str| format!("{s}{k}");
        let (acc, f, s, m) = (v("acc"), v("f"), v("s"), v("m"));
        let (acc, f, s, m) = (acc.as_str(), f.as_str(), s.as_str(), m.as_str());
        let mul_out = if bias { m } else { out };
        nodes.extend([
            node("MatMulInteger", &["q", "B", "qz", "bzp"], &[acc], vec![]),
            node("Cast", &[acc], &[f], vec![int("to", 1)]),
            node("Mul", &["qs", "bs"], &[s], vec![]),
            node("Mul", &[f, s], &[mul_out], vec![]),
        ]);
        if bias {
            nodes.push(node("Add", &["bias", m], &[out], vec![]));
        }
    }
    let mut init = weight(signed);
    init.push(scalar("bs", 0.0123));
    init.push(t_f32(&[N], noise(N, 6, 1.0)).to_proto("bias"));
    model(14, nodes, init, &["x"], outs)
}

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
    // One DynamicQuantizeLinear feeding three MatMulIntegers: each becomes
    // a MatMulIntegerToFloat, the DynamicQuantizeLinear stays.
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

/// A copy of `m` with initializer `name` replaced by `t`.
fn with_init(m: &ModelProto, name: &str, t: Tensor) -> ModelProto {
    let mut m = m.clone();
    let g = m.graph.as_mut().unwrap();
    let i = g.initializer.iter().position(|t| t.name == name).unwrap();
    g.initializer[i] = t.to_proto(name);
    m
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

/// The fused int8 ops write their f32 result straight from the GEMM: a DynamicQuantizeMatMul
/// (one reader of its DynamicQuantizeLinear) and MatMulIntegerToFloats (three readers share
/// it), U8 and I8 weights, with and without bias, one scale or one per column, B's zero point
/// per tensor or per column, build no i32 tensor and give the unfused graph's bits.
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
            for (op, outs, x) in [
                ("DynamicQuantizeMatMul", &["y"][..], &[2, 150, K][..]),
                ("MatMulIntegerToFloat", &["y0", "y1", "y2"][..], &[4, K][..]),
            ] {
                let m = dq_model(signed, bias, outs);
                let mut cases = vec![
                    ("", m.clone()),
                    (" per-column scale", per_column_scale(m.clone())),
                ];
                if !signed {
                    cases.push((" per-column zero point", per_column_zp(m)));
                }
                for (what, m) in cases {
                    let label = format!("{op} signed {signed} bias {bias}{what}");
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
    assert_eq!(
        turbonnx_onnx::ops::i32_intermediates(),
        0,
        "a fused int8 op built an i32 tensor"
    );
}
