//! The direct 2-D depthwise conv and pool kernels against the general N-d
//! paths. Each case runs once as a 4-D op (the direct kernel, when it covers
//! the case) and once as the same op over `[n, c, 1, h, w]` with a depth-1
//! window, which only the general path (im2col + sgemm, or the N-d window
//! walk) takes. `ops::direct_window_runs` shows which runs took a direct
//! kernel.

mod common;

use std::cell::Cell;
use std::sync::Mutex;

use common::{assert_close, run_node, run_node_with_inits, t_f32, vi_dims};
use turbonnx_onnx::__private::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    ValueInfoProto,
};
use turbonnx_onnx::__private::ops::{direct_window_runs, winograd_packed_in_w, winograd_runs};
use turbonnx_onnx::{DISABLE_OPT_ENV, Session, SessionOptions, Tensor};

thread_local! {
    static HITS: Cell<u64> = const { Cell::new(0) };
}

/// Runs of `both` on this thread whose 4-D run took a direct kernel.
fn hits() -> u64 {
    HITS.get()
}

/// Fewest sweep cases that must take the direct kernels, a little under
/// today's 544 of 624, 278 of 332 and 386 of 430.
const DW_DIRECT: u64 = 530;
const MAX_DIRECT: u64 = 270;
const AVG_DIRECT: u64 = 380;

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// `noise` with NaNs (two payloads), infinities and both zeros mixed in.
fn awkward(n: usize, seed: u32) -> Vec<f32> {
    let specials = [
        f32::NAN,
        f32::from_bits(0xffc0_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
    ];
    noise(n, seed)
        .into_iter()
        .enumerate()
        .map(|(i, v)| if i % 11 == 3 { specials[i / 11 % 6] } else { v })
        .collect()
}

fn ints(name: &str, v: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        ints: v.to_vec(),
        r#type: 7,
        ..Default::default()
    }
}

fn int(name: &str, v: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        i: v,
        r#type: 2,
        ..Default::default()
    }
}

fn string(name: &str, v: &str) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        s: v.as_bytes().to_vec(),
        r#type: 3,
        ..Default::default()
    }
}

/// A 2-D window's attributes.
#[derive(Clone)]
struct Win {
    kernel: Option<[i64; 2]>,
    strides: [i64; 2],
    dilations: Option<[i64; 2]>,
    /// `[top, left, bottom, right]`, or an `auto_pad` value.
    pads: Result<[i64; 4], &'static str>,
    extra: Vec<AttributeProto>,
}

impl Win {
    /// The 2-D attributes, or the depth-1 3-D ones.
    fn attrs(&self, depth: bool) -> Vec<AttributeProto> {
        let d = |v: [i64; 2], one: i64| -> Vec<i64> {
            if depth {
                vec![one, v[0], v[1]]
            } else {
                v.to_vec()
            }
        };
        let mut a = self.extra.clone();
        if let Some(k) = self.kernel {
            a.push(ints("kernel_shape", &d(k, 1)));
        }
        a.push(ints("strides", &d(self.strides, 1)));
        if let Some(dl) = self.dilations {
            a.push(ints("dilations", &d(dl, 1)));
        }
        match self.pads {
            Ok([t, l, b, r]) if depth => a.push(ints("pads", &[0, t, l, 0, b, r])),
            Ok(p) => a.push(ints("pads", &p)),
            Err(auto) => a.push(string("auto_pad", auto)),
        }
        a
    }
}

/// `t` with a size-1 axis inserted at 2 (a bias stays as it is).
fn add_depth(t: &Tensor) -> Tensor {
    let Tensor::F32(a) = t else {
        panic!("f32 only")
    };
    let mut shape = a.shape().to_vec();
    if shape.len() < 3 {
        return t.clone();
    }
    shape.insert(2, 1);
    t_f32(&shape, a.iter().copied().collect())
}

/// `t` with axis 2 (size 1) removed.
fn drop_depth(t: &Tensor) -> Tensor {
    let Tensor::F32(a) = t else {
        panic!("f32 only")
    };
    let mut shape = a.shape().to_vec();
    assert_eq!(shape.remove(2), 1);
    t_f32(&shape, a.iter().copied().collect())
}

/// The op as 4-D (direct kernel when covered) and as depth-1 5-D (general
/// path), with `inputs` 4-D; `Err` when either run errors, and the two must
/// agree on erroring.
fn both(op: &str, opset: i64, win: &Win, inputs: &[Tensor]) -> Result<(Tensor, Tensor), String> {
    let before = direct_window_runs();
    let fast = run_node(op, opset, win.attrs(false), inputs.to_vec(), 1);
    let direct = direct_window_runs() - before;
    HITS.set(HITS.get() + direct);
    let general = run_node(
        op,
        opset,
        win.attrs(true),
        inputs.iter().map(add_depth).collect(),
        1,
    );
    let general_direct = direct_window_runs() - before - direct;
    assert_eq!(
        general_direct, 0,
        "{op}: the depth-1 run took a direct kernel"
    );
    match (fast, general) {
        (Ok(f), Ok(g)) => Ok((f[0].clone(), drop_depth(&g[0]))),
        (Err(a), Err(b)) => Err(format!("{a} / {b}")),
        (f, g) => panic!("{op}: one path errored: 4-D {f:?}, general {g:?}"),
    }
}

fn bits(t: &Tensor) -> Vec<u32> {
    let Tensor::F32(a) = t else {
        panic!("f32 only")
    };
    a.iter().map(|v| v.to_bits()).collect()
}

/// Pads to try for a `k`-tap window of dilation `d`: none, centred,
/// lopsided, and the two SAME modes (Conv allows them only undilated).
fn pad_cases(k: i64, d: i64, conv: bool) -> Vec<Result<[i64; 4], &'static str>> {
    let ext = (k - 1) * d + 1;
    let half = ext / 2;
    let mut v = vec![
        Ok([0, 0, 0, 0]),
        Ok([half, half, half, half]),
        Ok([(ext - 1).min(1), 0, 0, (ext - 1).min(2)]),
    ];
    if !conv || d == 1 {
        v.extend([Err("SAME_UPPER"), Err("SAME_LOWER")]);
    }
    v
}

#[test]
fn depthwise_matches_general_conv() {
    let (mut ran, mut seed, h0) = (0, 0u32, hits());
    for k in [1i64, 3, 5, 9] {
        for s in [1i64, 2] {
            for d in [1i64, 2] {
                for pads in pad_cases(k, d, true) {
                    for c in [1usize, 4, 17, 256] {
                        for hw in [1usize, 7, 33] {
                            seed += 1;
                            let n = if c == 1 { 2 } else { 1 };
                            let win = Win {
                                kernel: None,
                                strides: [s, s],
                                dilations: Some([d, d]),
                                pads,
                                extra: vec![int("group", c as i64)],
                            };
                            let ku = k as usize;
                            // Weights at a trained conv's scale (~1/sqrt(fan-in)):
                            // at full scale an 81-tap sum's rounding alone, in
                            // either order, passes 1e-6 near zero.
                            let wv = noise(c * ku * ku, seed + 7);
                            let wv = wv.into_iter().map(|v| v / k as f32).collect();
                            let mut inputs = vec![
                                t_f32(&[n, c, hw, hw], noise(n * c * hw * hw, seed)),
                                t_f32(&[c, 1, ku, ku], wv),
                            ];
                            if seed % 2 == 0 {
                                inputs.push(t_f32(&[c], noise(c, seed + 9)));
                            }
                            let Ok((fast, general)) = both("Conv", 13, &win, &inputs) else {
                                continue;
                            };
                            let label = format!("k{k} s{s} d{d} {pads:?} c{c} {hw}x{hw}");
                            assert_close(&label, &fast, &general, 1e-5, 1e-6);
                            ran += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(ran > 500, "only {ran} cases ran");
    let direct = hits() - h0;
    assert!(
        direct > DW_DIRECT,
        "only {direct} of {ran} took the direct kernel"
    );
}

#[test]
fn depthwise_multiplier_2_falls_back() {
    let (c, k) = (6usize, 3usize);
    let win = Win {
        kernel: None,
        strides: [1, 1],
        dilations: None,
        pads: Ok([1, 1, 1, 1]),
        extra: vec![int("group", c as i64)],
    };
    let inputs = [
        t_f32(&[1, c, 9, 9], noise(c * 81, 1)),
        t_f32(&[2 * c, 1, k, k], noise(2 * c * k * k, 2)),
        t_f32(&[2 * c], noise(2 * c, 3)),
    ];
    let (fast, general) = both("Conv", 13, &win, &inputs).expect("multiplier-2 conv runs");
    assert_eq!(fast.shape(), &[1, 2 * c, 9, 9]);
    assert_close("multiplier 2", &fast, &general, 1e-5, 1e-6);
}

#[test]
fn max_pool_bit_identical_with_nan() {
    let (mut ran, mut seed, h0) = (0, 100u32, hits());
    for k in [1i64, 2, 3, 5, 9, 13] {
        for s in [1i64, 2, 3] {
            for pads in pad_cases(k, 1, false) {
                for (h, w) in [(1usize, 1usize), (7, 7), (8, 6), (33, 70)] {
                    seed += 1;
                    let win = Win {
                        kernel: Some([k, k]),
                        strides: [s, s],
                        dilations: None,
                        pads,
                        extra: vec![],
                    };
                    let x = t_f32(&[1, 5, h, w], awkward(5 * h * w, seed));
                    let Ok((fast, general)) = both("MaxPool", 12, &win, &[x]) else {
                        continue;
                    };
                    let label = format!("k{k} s{s} {pads:?} {h}x{w}");
                    assert_eq!(bits(&fast), bits(&general), "MaxPool {label}");
                    ran += 1;
                }
            }
        }
    }
    assert!(ran > 150, "only {ran} cases ran");
    let direct = hits() - h0;
    assert!(
        direct > MAX_DIRECT,
        "only {direct} of {ran} took the direct kernel"
    );
}

#[test]
fn avg_pool_matches_general() {
    let (mut ran, mut seed, h0) = (0, 200u32, hits());
    for k in [1i64, 2, 3, 5] {
        for s in [1i64, 2] {
            for d in [1i64, 2] {
                for pads in pad_cases(k, d, false) {
                    for include in [0, 1] {
                        for (h, w) in [(1usize, 1usize), (7, 7), (12, 40)] {
                            seed += 1;
                            let win = Win {
                                kernel: Some([k, k]),
                                strides: [s, s],
                                dilations: Some([d, d]),
                                pads,
                                extra: vec![int("count_include_pad", include)],
                            };
                            let x = t_f32(&[2, 3, h, w], awkward(6 * h * w, seed));
                            let Ok((fast, general)) = both("AveragePool", 19, &win, &[x]) else {
                                continue;
                            };
                            let label = format!("k{k} s{s} d{d} {pads:?} pad{include} {h}x{w}");
                            // A NaN's payload through a sum depends on which
                            // NaN comes first; any NaN matches any NaN.
                            let (Tensor::F32(f), Tensor::F32(g)) = (&fast, &general) else {
                                panic!("f32 only")
                            };
                            assert_eq!(f.shape(), g.shape(), "AveragePool {label}");
                            for (i, (a, b)) in f.iter().zip(g).enumerate() {
                                assert!(
                                    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                                    "AveragePool {label} at {i}: {a} vs {b}"
                                );
                            }
                            ran += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(ran > 150, "only {ran} cases ran");
    let direct = hits() - h0;
    assert!(
        direct > AVG_DIRECT,
        "only {direct} of {ran} took the direct kernel"
    );
}

/// A stride far past the input: one output column, which the direct kernels
/// must run in a plane the size of the input, not of the stride.
const HUGE: i64 = 1_000_000_000_000_000;

/// Shapes the direct kernels must leave to the general path, or handle as
/// it does: an empty batch, pads past the kernel, negative SAME pads,
/// `ceil_mode`, a dilated MaxPool, a stride far past the input, MaxPool's
/// `Indices`. `direct` is whether the 4-D run (with a batch) takes a direct
/// kernel.
#[test]
fn odd_shapes_fall_back_or_match() {
    let conv = |n: usize, (h, w): (usize, usize), k: usize, s: [i64; 2], pads, direct: bool| {
        let c = 3;
        let win = Win {
            kernel: None,
            strides: s,
            dilations: None,
            pads,
            extra: vec![int("group", c as i64)],
        };
        let inputs = [
            t_f32(&[n, c, h, w], noise(n * c * h * w, 5)),
            t_f32(&[c, 1, k, k], noise(c * k * k, 6)),
            t_f32(&[c], noise(c, 7)),
        ];
        let h0 = hits();
        let (fast, general) = both("Conv", 13, &win, &inputs).expect("conv runs");
        let label = format!("odd conv n{n} {h}x{w} k{k} {s:?} {pads:?}");
        assert_close(&label, &fast, &general, 1e-5, 1e-6);
        if n > 0 {
            assert_eq!(hits() - h0, u64::from(direct), "{label}: direct kernel");
        }
    };
    conv(0, (5, 5), 3, [1, 1], Ok([1, 1, 1, 1]), true);
    conv(1, (5, 5), 3, [1, 1], Ok([5, 4, 3, 6]), false);
    conv(1, (6, 6), 1, [3, 3], Err("SAME_UPPER"), false);
    conv(1, (6, 6), 1, [3, 3], Err("SAME_LOWER"), false);
    conv(1, (6, 1), 1, [1, HUGE], Ok([0, 0, 0, 0]), true);
    conv(1, (6, 7), 1, [HUGE, 2], Ok([0, 0, 0, 0]), true);

    let pool = |op: &str, k: i64, s: [i64; 2], pads, extra: Vec<AttributeProto>, dil, direct| {
        let win = Win {
            kernel: Some([k, k]),
            strides: s,
            dilations: dil,
            pads,
            extra,
        };
        for n in [0usize, 1] {
            let x = t_f32(&[n, 2, 9, 7], awkward(n * 2 * 63, 9));
            let h0 = hits();
            let (fast, general) = both(op, 19, &win, &[x]).expect("pool runs");
            let label = format!("{op} n{n} k{k} {s:?} {pads:?} {dil:?}");
            assert_eq!(bits(&fast), bits(&general), "{label}");
            if n > 0 {
                assert_eq!(hits() - h0, u64::from(direct), "{label}: direct kernel");
            }
        }
    };
    for op in ["MaxPool", "AveragePool"] {
        pool(op, 1, [3, 3], Err("SAME_UPPER"), vec![], None, false);
        let ceil = || vec![int("ceil_mode", 1)];
        pool(op, 3, [2, 2], Ok([1, 1, 1, 1]), ceil(), None, false);
        pool(op, 2, [2, 2], Ok([0, 0, 1, 1]), ceil(), None, false);
        // MaxPool's direct kernel is undilated only.
        let dilated = op == "AveragePool";
        pool(
            op,
            3,
            [1, 1],
            Ok([1, 1, 1, 1]),
            vec![],
            Some([2, 2]),
            dilated,
        );
        pool(op, 1, [1, HUGE], Ok([0, 0, 0, 0]), vec![], None, true);
        pool(op, 2, [HUGE, 1], Ok([0, 0, 0, 0]), vec![], None, true);
    }

    // MaxPool with a real `Indices` output takes the scan path; its values
    // match the general path, its indices count the 4-D layout.
    let x = t_f32(&[1, 2, 6, 6], noise(72, 11));
    let attrs = vec![ints("kernel_shape", &[2, 2]), ints("strides", &[2, 2])];
    let out = run_node("MaxPool", 12, attrs, vec![x], 2).expect("MaxPool with indices");
    assert_eq!(out[0].shape(), &[1, 2, 3, 3]);
    assert_eq!(out[1].shape(), &[1, 2, 3, 3]);
}

static ENV: Mutex<()> = Mutex::new(());

fn vi(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    }
}

fn node(op: &str, inputs: &[&str], output: &str, attribute: Vec<AttributeProto>) -> NodeProto {
    NodeProto {
        op_type: op.to_string(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: vec![output.to_string()],
        attribute,
        ..Default::default()
    }
}

/// A depthwise Conv (with bias) + Add(z) + activation, the same without the
/// Add (inputs with NaNs, infinities and both zeros: Relu then runs in the
/// kernel's store), and Conv + Add alone, run with the optimiser on and off
/// (separate nodes): the same bits. The optimiser folds Relu, Sigmoid,
/// HardSigmoid, Clip, HardSwish and the Add into one FusedConv, a HardSwish
/// after the Add included (G1 Task 7). (No ONNX graph reaches
/// FusedConv's LeakyRelu: LeakyRelu is not a supported op; the kernel's
/// every epilogue is checked in turbonnx-cpu's `depthwise_matches_reference`.)
#[test]
fn fused_depthwise_matches_unfused() {
    let c = 8usize;
    let alpha = |v: f32| AttributeProto {
        name: "alpha".into(),
        f: v,
        r#type: 1,
        ..Default::default()
    };
    let acts: Vec<(Option<NodeProto>, Vec<TensorProto>)> = vec![
        (Some(node("Relu", &["s"], "y", vec![])), vec![]),
        (Some(node("Sigmoid", &["s"], "y", vec![])), vec![]),
        (
            Some(node("HardSigmoid", &["s"], "y", vec![alpha(0.3)])),
            vec![],
        ),
        (
            Some(node("Clip", &["s", "lo", "hi"], "y", vec![])),
            vec![
                t_f32(&[], vec![-0.2]).to_proto("lo"),
                t_f32(&[], vec![0.4]).to_proto("hi"),
            ],
        ),
        (Some(node("HardSwish", &["s"], "y", vec![])), vec![]),
        (None, vec![]),
    ];
    for ((act, consts), with_z) in acts
        .into_iter()
        .flat_map(|a| [(a.clone(), true), (a, false)])
        .filter(|((act, _), with_z)| act.is_some() || *with_z)
    {
        let mut act = act;
        if let Some(act) = act.as_mut().filter(|_| !with_z) {
            act.input[0] = "conv".into();
        }
        let mut nodes = vec![
            node(
                "Conv",
                &["x", "w", "b"],
                "conv",
                vec![int("group", c as i64), ints("pads", &[2, 2, 2, 2])],
            ),
            node("Add", &["conv", "z"], "s", vec![]),
        ];
        if !with_z {
            nodes.pop();
        }
        nodes.extend(act.clone());
        nodes.last_mut().expect("a Conv").output[0] = "y".into();
        let mut init = vec![
            t_f32(&[c, 1, 5, 5], noise(c * 25, 1)).to_proto("w"),
            t_f32(&[c], noise(c, 2)).to_proto("b"),
        ];
        init.extend(consts);
        let model = ModelProto {
            ir_version: 8,
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            }],
            graph: Some(GraphProto {
                node: nodes.clone(),
                initializer: init,
                input: [vi("x"), vi("z")]
                    .into_iter()
                    .take(1 + usize::from(with_z))
                    .collect(),
                output: vec![vi("y")],
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut x = noise(c * 900, 3);
        if !with_z {
            // A NaN's payload through an Add depends on operand order, so
            // the awkward values go in only without one.
            let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0];
            for (i, v) in x.iter_mut().enumerate().filter(|(i, _)| i % 97 == 13) {
                *v = specials[i / 97 % specials.len()];
            }
        }
        let mut feed = vec![("x".to_string(), t_f32(&[1, c, 20, 45], x))];
        if with_z {
            feed.push(("z".to_string(), t_f32(&[1, c, 20, 45], noise(c * 900, 4))));
        }
        let run = |disabled: Option<&str>| {
            let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
            // SAFETY: only this test writes the environment in this binary,
            // under `ENV`, and `Session::new` reads it on this thread.
            unsafe {
                match disabled {
                    Some(v) => std::env::set_var(DISABLE_OPT_ENV, v),
                    None => std::env::remove_var(DISABLE_OPT_ENV),
                }
            }
            let s = Session::new(model.clone());
            unsafe { std::env::remove_var(DISABLE_OPT_ENV) };
            let before = direct_window_runs();
            let (mut out, timings) = s.expect("session").run_profiled(feed.clone()).expect("run");
            let direct = direct_window_runs() - before;
            let ops: Vec<String> = timings.into_iter().map(|t| t.op_type).collect();
            (ops, direct, out.remove(0).1)
        };
        let (fused_ops, fused_direct, fused) = run(None);
        let (plain_ops, plain_direct, plain) = run(Some("all"));
        let op = act.as_ref().map_or("Add", |a| a.op_type.as_str());
        let label = format!("{op} z={with_z}");
        assert_eq!(fused_ops, ["FusedConv"], "{label}");
        let plain_want: Vec<&str> = nodes.iter().map(|n| n.op_type.as_str()).collect();
        assert_eq!(plain_ops, plain_want, "{label}");
        assert_eq!(
            (fused_direct, plain_direct),
            (1, 1),
            "{label}: direct kernel"
        );
        assert_eq!(bits(&fused), bits(&plain), "{label}");
    }
}

/// A dense 3x3 conv with 32 or more channels takes Winograd (`winograd` pass) from U alone, W
/// dropped (one copy, in W's own buffer), unless its output is known at load to be under 7x7:
/// as a Conv, a FusedConv with an activation and with a residual, in a batch of two, at 7x7,
/// and with an undeclared input size (run at 5x6, partial tiles), each within rtol 1e-5 /
/// atol 1e-6 of im2col (`TURBONNX_DISABLE_OPT=winograd`). A declared 7x6 output, a stride-2
/// conv and a conv a DynamicQuantizeLinear reads keep W and take im2col with its exact bits.
/// (Winograd runs on aarch64 only.)
#[test]
fn winograd_conv_matches_im2col() {
    let (c, m) = (32usize, 40usize);
    let model = |nodes: Vec<NodeProto>, inputs: &[&str], conv_attrs: Vec<AttributeProto>| {
        let mut nodes = nodes;
        nodes[0].attribute = conv_attrs;
        ModelProto {
            ir_version: 8,
            opset_import: vec![OperatorSetIdProto {
                domain: String::new(),
                version: 17,
            }],
            graph: Some(GraphProto {
                node: nodes,
                initializer: vec![
                    t_f32(
                        &[m, c, 3, 3],
                        noise(m * c * 9, 1).iter().map(|v| v / 17.0).collect(),
                    )
                    .to_proto("w"),
                    t_f32(&[m], noise(m, 2)).to_proto("b"),
                ],
                input: inputs.iter().map(|n| vi(n)).collect(),
                output: vec![vi("y")],
                ..Default::default()
            }),
            ..Default::default()
        }
    };
    let pad1 = || vec![ints("pads", &[1, 1, 1, 1])];
    let conv = |out: &str| node("Conv", &["x", "w", "b"], out, vec![]);
    let session = |m: &ModelProto, disabled: Option<&str>| {
        let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: as in `fused_depthwise_matches_unfused`.
        unsafe {
            match disabled {
                Some(v) => std::env::set_var(DISABLE_OPT_ENV, v),
                None => std::env::remove_var(DISABLE_OPT_ENV),
            }
        }
        let s = Session::new(m.clone()).expect("session");
        unsafe { std::env::remove_var(DISABLE_OPT_ENV) };
        s
    };
    let feed = |n: usize, h: usize, w: usize, z: bool| {
        let mut f = vec![(
            "x".to_string(),
            t_f32(&[n, c, h, w], noise(n * c * h * w, 3)),
        )];
        if z {
            f.push((
                "z".to_string(),
                t_f32(&[n, m, h, w], noise(n * m * h * w, 4)),
            ));
        }
        f
    };
    let aarch64 = cfg!(target_arch = "aarch64");
    let cases = [
        (
            "Conv",
            model(vec![conv("y")], &["x"], pad1()),
            (1, 16, 16, false),
            1,
            true,
        ),
        (
            "Conv + Relu",
            model(
                vec![conv("c"), node("Relu", &["c"], "y", vec![])],
                &["x"],
                pad1(),
            ),
            (2, 13, 20, false),
            1,
            true,
        ),
        (
            "Conv + Add + Relu",
            model(
                vec![
                    conv("c"),
                    node("Add", &["c", "z"], "s", vec![]),
                    node("Relu", &["s"], "y", vec![]),
                ],
                &["x", "z"],
                pad1(),
            ),
            (1, 16, 9, true),
            1,
            true,
        ),
        (
            "7x7 output",
            model(vec![conv("y")], &["x"], pad1()),
            (1, 7, 7, false),
            1,
            true,
        ),
        (
            "7x6 output",
            model(vec![conv("y")], &["x"], pad1()),
            (1, 7, 6, false),
            0,
            false,
        ),
        (
            "undeclared input size",
            model(vec![conv("y")], &["x"], pad1()),
            (1, 5, 6, false),
            1,
            true,
        ),
        (
            "stride 2",
            model(
                vec![conv("y")],
                &["x"],
                vec![ints("pads", &[1, 1, 1, 1]), ints("strides", &[2, 2])],
            ),
            (1, 32, 32, false),
            0,
            false,
        ),
        (
            "read by a DynamicQuantizeLinear",
            model(
                vec![
                    conv("y"),
                    NodeProto {
                        op_type: "DynamicQuantizeLinear".into(),
                        input: vec!["y".into()],
                        output: vec!["q".into(), "qs".into(), "qz".into()],
                        ..Default::default()
                    },
                ],
                &["x"],
                pad1(),
            ),
            (1, 16, 16, false),
            0,
            false,
        ),
    ];
    for (label, m, (n, h, w, z), packed, takes_it) in cases {
        let in_w = winograd_packed_in_w();
        let mut m = m;
        let graph = m.graph.as_mut().expect("graph");
        if !label.starts_with("undeclared") {
            graph.input[0] = vi_dims("x", 1, &[n, c, h, w]);
        }
        let on = session(&m, None);
        let off = session(&m, Some("winograd"));
        assert_eq!(
            on.opt_stats().0["winograd"],
            packed * usize::from(aarch64),
            "{label}"
        );
        assert_eq!(off.opt_stats().0["winograd"], 0, "{label}");
        assert_eq!(
            on.prepacked_winograd_weights(),
            (packed * usize::from(aarch64), 0),
            "{label}: W held beside its packing"
        );
        assert_eq!(
            winograd_packed_in_w() - in_w,
            (packed * usize::from(aarch64)) as u64,
            "{label}: U not in W's buffer"
        );
        let before = winograd_runs();
        let got = on.run(feed(n, h, w, z)).expect("run");
        let ran = winograd_runs() - before;
        let want = off.run(feed(n, h, w, z)).expect("run");
        assert_eq!(
            winograd_runs() - before,
            ran,
            "{label}: im2col ran Winograd"
        );
        assert_eq!(
            ran,
            u64::from(takes_it && aarch64),
            "{label}: Winograd runs"
        );
        if ran == 0 {
            assert_eq!(bits(&got[0].1), bits(&want[0].1), "{label}");
        } else {
            assert_close(label, &got[0].1, &want[0].1, 1e-5, 1e-6);
        }
    }
}

/// A 3x3 conv with dilation 2, two groups or 31 input channels is outside Winograd's class:
/// the Conv op (weights as initializers, so packing could reach them) takes the general conv,
/// never Winograd, and matches a direct f64 reference. The 32-channel conv beside them, the
/// control, takes Winograd on aarch64.
#[test]
fn conv_outside_winograd_class_runs_general_conv() {
    let (h, wd, m) = (16usize, 16usize, 32usize);
    for (label, c, group, dil, in_class) in [
        ("in class", 32usize, 1usize, 1usize, true),
        ("dilation 2", 32, 1, 2, false),
        ("group 2", 32, 2, 1, false),
        ("C_in 31", 31, 1, 1, false),
    ] {
        let cg = c / group;
        let x = noise(c * h * wd, 5);
        let w: Vec<f32> = noise(m * cg * 9, 6).iter().map(|v| v / 17.0).collect();
        let b = noise(m, 7);
        let pad = dil as i64;
        let attrs = vec![
            ints("pads", &[pad, pad, pad, pad]),
            ints("dilations", &[dil as i64, dil as i64]),
            int("group", group as i64),
        ];
        let inputs = vec![
            t_f32(&[1, c, h, wd], x.clone()),
            t_f32(&[m, cg, 3, 3], w.clone()),
            t_f32(&[m], b.clone()),
        ];
        let before = winograd_runs();
        let got = run_node_with_inits("Conv", 17, attrs, inputs, 1, &[1, 2]).expect(label);
        let ran = winograd_runs() - before;
        assert_eq!(
            ran,
            u64::from(in_class && cfg!(target_arch = "aarch64")),
            "{label}: Winograd runs"
        );
        // Stride 1 with pads == dilation keeps the h x w plane.
        let mut want = vec![0.0f32; m * h * wd];
        for o in 0..m {
            let g = o / (m / group);
            for (y, row) in want[o * h * wd..][..h * wd].chunks_mut(wd).enumerate() {
                for (xo, out) in row.iter_mut().enumerate() {
                    let mut s = f64::from(b[o]);
                    for ci in 0..cg {
                        for ky in 0..3 {
                            for kx in 0..3 {
                                let iy = (y + ky * dil).checked_sub(dil).filter(|&v| v < h);
                                let ix = (xo + kx * dil).checked_sub(dil).filter(|&v| v < wd);
                                if let (Some(iy), Some(ix)) = (iy, ix) {
                                    let xv = x[((g * cg + ci) * h + iy) * wd + ix];
                                    let wv = w[((o * cg + ci) * 3 + ky) * 3 + kx];
                                    s += f64::from(xv) * f64::from(wv);
                                }
                            }
                        }
                    }
                    *out = s as f32;
                }
            }
        }
        assert_close(label, &got[0], &t_f32(&[1, m, h, wd], want), 1e-5, 1e-5);
    }
}

/// `winograd_budget_is_first_fit_and_the_rest_im2col`'s graph: five 256 -> 512 3x3 convs of
/// `x` (weights `w0`..`w4`) and a sixth of `x2` reading `w0`, outputs `y0`..`y5`, all 8x8.
fn budget_model() -> ModelProto {
    let (c, m, hw) = (BUDGET_C, 512usize, BUDGET_HW);
    let mut nodes = Vec::new();
    let mut initializer = Vec::new();
    for k in 0..5 {
        let (w, b) = (format!("w{k}"), format!("b{k}"));
        let vals = noise(m * c * 9, 10 + k as u32)
            .iter()
            .map(|v| v / 48.0)
            .collect();
        initializer.push(t_f32(&[m, c, 3, 3], vals).to_proto(&w));
        initializer.push(t_f32(&[m], noise(m, 20 + k as u32)).to_proto(&b));
        let y = format!("y{k}");
        nodes.push(node(
            "Conv",
            &["x", &w, &b],
            &y,
            vec![ints("pads", &[1, 1, 1, 1])],
        ));
    }
    nodes.push(node(
        "Conv",
        &["x2", "w0", "b0"],
        "y5",
        vec![ints("pads", &[1, 1, 1, 1])],
    ));
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(GraphProto {
            node: nodes,
            initializer,
            input: vec![
                vi_dims("x", 1, &[1, c, hw, hw]),
                vi_dims("x2", 1, &[1, c, hw, hw]),
            ],
            output: (0..6).map(|k| vi(&format!("y{k}"))).collect(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

const BUDGET_C: usize = 256;
const BUDGET_HW: usize = 8;

/// The Winograd budget is first-fit in graph order and counts what holding U instead of W adds
/// (7 values a filter), and a weight two convs share is packed once and charged a full U (16
/// values a filter): its first reader packs a copy, so W and U are both held until its last
/// reader. Five 256 -> 512 convs (917,504 values each, 2,097,152 for the shared first) over the
/// floor budget of 4 Mi values: the first three fit (3,932,160) and drop W, and run Winograd at
/// 8x8 and at 5x5; the fourth and fifth do not, keep W and take im2col. A sixth conv reading
/// the first's weight shares its packing and gives the first's bits on the same input. Every
/// output is within rtol 1e-5 / atol 1e-6 of im2col's.
#[test]
fn winograd_budget_is_first_fit_and_the_rest_im2col() {
    let (c, hw) = (BUDGET_C, BUDGET_HW);
    let model = budget_model();
    let session = |disabled: Option<&str>| {
        let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: as in `fused_depthwise_matches_unfused`.
        unsafe {
            match disabled {
                Some(v) => std::env::set_var(DISABLE_OPT_ENV, v),
                None => std::env::remove_var(DISABLE_OPT_ENV),
            }
        }
        let s = Session::new(model.clone()).expect("session");
        unsafe { std::env::remove_var(DISABLE_OPT_ENV) };
        s
    };
    let in_w = winograd_packed_in_w();
    let (s, off) = (session(None), session(Some("winograd")));
    let aarch64 = cfg!(target_arch = "aarch64");
    assert_eq!(s.opt_stats().0["winograd"], 4 * usize::from(aarch64));
    // w1 and w2 packed in their own buffers; w0, read again later, packed into a new one.
    assert_eq!(winograd_packed_in_w() - in_w, 2 * u64::from(aarch64));
    // Three packed weights read by four nodes, none held beside its packing; w3 and w4 kept.
    assert_eq!(
        s.prepacked_winograd_weights(),
        (4 * usize::from(aarch64), 0)
    );
    let x = t_f32(&[1, c, hw, hw], noise(c * hw * hw, 30));
    let feed = || vec![("x".to_string(), x.clone()), ("x2".to_string(), x.clone())];
    let before = winograd_runs();
    let out = s.run(feed()).expect("run");
    assert_eq!(winograd_runs() - before, 4 * u64::from(aarch64));
    let want = off.run(feed()).expect("run");
    let y = |out: &[(String, Tensor)], k: usize| {
        out.iter()
            .find(|(n, _)| *n == format!("y{k}"))
            .expect("output")
            .1
            .clone()
    };
    for k in 0..6 {
        assert_close(&format!("y{k}"), &y(&out, k), &y(&want, k), 1e-5, 1e-6);
    }
    assert_eq!(bits(&y(&out, 5)), bits(&y(&out, 0)), "shared weight");
    // A 5x5 output: the one-copy nodes have no W to fall back to and run Winograd.
    let x = t_f32(&[1, c, 5, 5], noise(c * 25, 31));
    let feed = || vec![("x".to_string(), x.clone()), ("x2".to_string(), x.clone())];
    let before = winograd_runs();
    let out = s.run(feed()).expect("run");
    assert_eq!(winograd_runs() - before, 4 * u64::from(aarch64));
    let want = off.run(feed()).expect("run");
    for k in 0..6 {
        assert_close(&format!("5x5 y{k}"), &y(&out, k), &y(&want, k), 1e-5, 1e-6);
    }
}

/// A session of `model` with `opts`, the optimiser on.
fn session_with(model: &ModelProto, opts: SessionOptions) -> Session {
    session_disabling(model, opts, None)
}

/// A session of `model` with `opts` and `TURBONNX_DISABLE_OPT` set to `disabled` (unset for
/// `None`) while it loads.
fn session_disabling(model: &ModelProto, opts: SessionOptions, disabled: Option<&str>) -> Session {
    let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: as in `fused_depthwise_matches_unfused`: `ENV` serialises every env write here.
    unsafe {
        match disabled {
            Some(v) => std::env::set_var(DISABLE_OPT_ENV, v),
            None => std::env::remove_var(DISABLE_OPT_ENV),
        }
    }
    let s = Session::with_options(model.clone(), opts).expect("session");
    // SAFETY: as above.
    unsafe { std::env::remove_var(DISABLE_OPT_ENV) };
    s
}

fn sorted(mut v: Vec<String>) -> Vec<String> {
    v.sort();
    v
}

/// With default options, a session holds U for the same convs as `Session::new`: the four
/// within the budget (`winograd_budget_is_first_fit_and_the_rest_im2col`), on aarch64.
#[test]
fn prefer_speed_off_is_default_plan() {
    let model = budget_model();
    let new = session_with(&model, SessionOptions::default());
    let plain = {
        let _guard = ENV.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: as in `session_disabling`.
        unsafe { std::env::remove_var(DISABLE_OPT_ENV) };
        Session::new(model.clone()).expect("session")
    };
    let want: Vec<String> = if cfg!(target_arch = "aarch64") {
        ["y0", "y1", "y2", "y5"].map(String::from).to_vec()
    } else {
        Vec::new()
    };
    assert_eq!(sorted(plain.winograd_outputs()), want, "Session::new");
    assert_eq!(sorted(new.winograd_outputs()), want, "default options");
    let off = SessionOptions::default().prefer_speed(false);
    assert_eq!(sorted(session_with(&model, off).winograd_outputs()), want);
}

/// `prefer_speed(true)` holds U for every conv Winograd may take, past the budget: all five
/// weights, read by six convs, none held beside its packing. Its other rules still hold: a
/// seventh conv whose static output is 5x5 (7x7 input, no pads) keeps W and takes im2col.
/// Every output is within rtol 1e-5 / atol 1e-6 of im2col's and the same bits on 1 thread as
/// on 8.
#[test]
fn prefer_speed_stores_every_eligible_conv_past_the_budget() {
    let (c, hw) = (BUDGET_C, BUDGET_HW);
    let mut model = budget_model();
    let graph = model.graph.as_mut().expect("graph");
    let w6 = noise(512 * c * 9, 16).iter().map(|v| v / 48.0).collect();
    graph
        .initializer
        .push(t_f32(&[512, c, 3, 3], w6).to_proto("w6"));
    graph
        .node
        .push(node("Conv", &["x3", "w6", "b4"], "y6", vec![]));
    graph.input.push(vi_dims("x3", 1, &[1, c, 7, 7]));
    graph.output.push(vi("y6"));
    let s = session_with(&model, SessionOptions::default().prefer_speed(true));
    let aarch64 = cfg!(target_arch = "aarch64");
    let want: Vec<String> = if aarch64 {
        (0..6).map(|k| format!("y{k}")).collect()
    } else {
        Vec::new()
    };
    assert_eq!(sorted(s.winograd_outputs()), want);
    assert_eq!(
        s.prepacked_winograd_weights(),
        (6 * usize::from(aarch64), 0)
    );
    let off = session_disabling(&model, SessionOptions::default(), Some("winograd"));
    let feed = || {
        let x = t_f32(&[1, c, hw, hw], noise(c * hw * hw, 30));
        vec![
            ("x".to_string(), x.clone()),
            ("x2".to_string(), x),
            ("x3".to_string(), t_f32(&[1, c, 7, 7], noise(c * 49, 32))),
        ]
    };
    let in_pool = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("pool")
            .install(|| s.run(feed()).expect("run"))
    };
    let (one, eight) = (in_pool(1), in_pool(8));
    let want = off.run(feed()).expect("run");
    for (k, ((name, got), (_, w))) in one.iter().zip(&want).enumerate() {
        assert_close(name, got, w, 1e-5, 1e-6);
        assert_eq!(bits(got), bits(&eight[k].1), "{name}: 1 and 8 threads");
    }
}
