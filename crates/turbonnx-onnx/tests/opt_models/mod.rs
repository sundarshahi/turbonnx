//! The models and checks the int8 and transformer rewrite tests share:
//! `optimize_transformer.rs` and `fused_int8_counter.rs`, which counts i32
//! tensors in a process of its own.
#![allow(dead_code)]

use std::sync::Mutex;

use crate::common::{assert_close, t_f32, t_i8, t_u8};
use turbonnx_onnx::__private::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    ValueInfoProto,
};
use turbonnx_onnx::{DISABLE_OPT_ENV, Session, Tensor};

/// Every test here sets `DISABLE_OPT_ENV` and builds a session under this
/// lock, so no two touch the environment at once.
pub static ENV: Mutex<()> = Mutex::new(());

pub fn session(model: &ModelProto, disabled: Option<&str>) -> Session {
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

pub fn node(
    op: &str,
    inputs: &[&str],
    outputs: &[&str],
    attribute: Vec<AttributeProto>,
) -> NodeProto {
    NodeProto {
        op_type: op.to_string(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        attribute,
        ..Default::default()
    }
}

pub fn ints(name: &str, v: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        ints: v.to_vec(),
        r#type: 7, // INTS
        ..Default::default()
    }
}

pub fn int(name: &str, v: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        i: v,
        r#type: 2, // INT
        ..Default::default()
    }
}

/// Deterministic values in [-scale, scale).
pub fn noise(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * scale
        })
        .collect()
}

pub fn scalar(name: &str, v: f32) -> TensorProto {
    t_f32(&[], vec![v]).to_proto(name)
}

pub fn model(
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

pub fn feed(shape: &[usize], scale: f32) -> Vec<(String, Tensor)> {
    let n = shape.iter().product();
    vec![("x".to_string(), t_f32(shape, noise(n, 9, scale)))]
}

pub fn run(s: &Session, feed: Vec<(String, Tensor)>) -> Vec<(String, Tensor)> {
    s.run(feed).expect("run")
}

pub fn count(s: &Session, pass: &str) -> usize {
    s.opt_stats().0.get(pass).copied().unwrap_or(0)
}

/// Every output equal bit for bit.
pub fn assert_bits(label: &str, got: &[(String, Tensor)], want: &[(String, Tensor)]) {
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
pub fn check(label: &str, m: &ModelProto, pass: &str, fires: usize, x: &[usize], rtol: f64) {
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

pub const K: usize = 24;
pub const N: usize = 10;

/// A weight of `[K, N]` as U8 (`signed` false) or I8, with its zero point.
pub fn weight(signed: bool) -> Vec<TensorProto> {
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
pub fn dq_model(signed: bool, bias: bool, outs: &[&str]) -> ModelProto {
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

/// A copy of `m` with initializer `name` replaced by `t`.
pub fn with_init(m: &ModelProto, name: &str, t: Tensor) -> ModelProto {
    let mut m = m.clone();
    let g = m.graph.as_mut().unwrap();
    let i = g.initializer.iter().position(|t| t.name == name).unwrap();
    g.initializer[i] = t.to_proto(name);
    m
}

/// `dq_model(false, bias, ["y"])` with A fed instead of quantised: the U8
/// input `q` and the F32 input `qs` its scale (an input, so the scales' Mul
/// isn't folded away), the initializer `qz` its zero point. The MatMul fuses
/// to a MatMulIntegerToFloat.
pub fn mitf_model(bias: bool, a_zero: Tensor) -> ModelProto {
    let mut m = dq_model(false, bias, &["y"]);
    let g = m.graph.as_mut().unwrap();
    g.node.remove(0);
    g.input = ["q", "qs"]
        .iter()
        .map(|n| ValueInfoProto {
            name: n.to_string(),
            ..Default::default()
        })
        .collect();
    g.initializer.push(a_zero.to_proto("qz"));
    m
}

/// A U8 `q` of `shape`, row-major, or (`strided`) a view of its transpose's
/// buffer, and its scale `qs`.
pub fn feed_a(shape: &[usize], strided: bool, a_scale: Tensor) -> Vec<(String, Tensor)> {
    let n = shape.iter().product();
    let v: Vec<u8> = noise(n, 11, 127.0)
        .iter()
        .map(|&v| (v + 128.0) as u8)
        .collect();
    let a = if strided {
        let rev: Vec<usize> = shape.iter().rev().copied().collect();
        let Tensor::U8(a) = t_u8(&rev, v) else {
            unreachable!()
        };
        Tensor::U8(a.reversed_axes())
    } else {
        t_u8(shape, v)
    };
    vec![("q".to_string(), a), ("qs".to_string(), a_scale)]
}

/// `check` for `dq_matmul` with a feed of its own: `fires` rewrites, and the
/// unfused graph's bits.
pub fn check_fed(
    label: &str,
    m: &ModelProto,
    fires: usize,
    feed: impl Fn() -> Vec<(String, Tensor)>,
) {
    let (off, on) = (session(m, Some("dq_matmul")), session(m, None));
    assert_eq!(
        count(&on, "dq_matmul"),
        fires,
        "{label}: dq_matmul rewrites"
    );
    assert_bits(label, &run(&on, feed()), &run(&off, feed()));
}
