//! The load-time optimiser: each rewrite gives the unfused graph's outputs,
//! fires exactly where onnxruntime's would, and never on a near miss.

mod common;

use std::sync::Mutex;

use common::{assert_close, t_bool, t_f32, t_i64};
use turbonnx_onnx::__private::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    ValueInfoProto,
};
use turbonnx_onnx::{DISABLE_OPT_ENV, Session, Tensor, TurbonnxError};

const PASSES: [&str; 6] = [
    "const_fold",
    "identity",
    "bn_into_conv",
    "conv_bias_add",
    "conv_activation",
    "conv_residual_add",
];

/// Every test here sets `DISABLE_OPT_ENV` and builds a session under this
/// lock, so no two touch the environment at once.
static ENV: Mutex<()> = Mutex::new(());

fn session(model: &ModelProto, disabled: Option<&str>) -> turbonnx_onnx::Result<Session> {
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
    s
}

fn vi(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    }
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

fn tensor_attr(name: &str, t: &Tensor) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        t: Some(t.to_proto("")),
        r#type: 4, // TENSOR
        ..Default::default()
    }
}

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

fn f32_init(name: &str, shape: &[usize], data: Vec<f32>) -> TensorProto {
    t_f32(shape, data).to_proto(name)
}

fn model(
    nodes: Vec<NodeProto>,
    init: Vec<TensorProto>,
    inputs: &[&str],
    outputs: &[&str],
) -> ModelProto {
    ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(GraphProto {
            node: nodes,
            initializer: init,
            input: inputs.iter().map(|n| vi(n)).collect(),
            output: outputs.iter().map(|n| vi(n)).collect(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

const C: usize = 4;

fn conv(x: &str, w: &str, b: Option<&str>, out: &str) -> NodeProto {
    let mut ins = vec![x, w];
    ins.extend(b);
    node("Conv", &ins, &[out], vec![ints("pads", &[1, 1, 1, 1])])
}

/// The conv weights, BN parameters and per-channel constants every model
/// below reads.
fn weights() -> Vec<TensorProto> {
    let k = C * C * 9;
    vec![
        f32_init("w1", &[C, C, 3, 3], noise(k, 1)),
        f32_init("w2", &[C, C, 3, 3], noise(k, 2)),
        f32_init("b2", &[C], noise(C, 3)),
        f32_init(
            "bn_s",
            &[C],
            noise(C, 4).iter().map(|v| 1.0 + v / 2.0).collect(),
        ),
        f32_init("bn_b", &[C], noise(C, 5)),
        f32_init("bn_m", &[C], noise(C, 6)),
        f32_init("bn_v", &[C], noise(C, 7).iter().map(|v| 1.5 + v).collect()),
    ]
}

fn bn(x: &str, out: &str, attribute: Vec<AttributeProto>) -> NodeProto {
    node(
        "BatchNormalization",
        &[x, "bn_s", "bn_b", "bn_m", "bn_v"],
        &[out],
        attribute,
    )
}

/// One of every rewrite: a Constant (const_fold), Conv -> BN
/// (bn_into_conv) -> per-channel Add (conv_bias_add) -> Relu
/// (conv_activation) -> Identity (identity) -> Conv -> Add(residual x)
/// -> Relu (conv_residual_add).
fn every_pass() -> ModelProto {
    let cb = t_f32(&[1, C, 1, 1], noise(C, 8));
    model(
        vec![
            node("Constant", &[], &["cb"], vec![tensor_attr("value", &cb)]),
            conv("x", "w1", None, "c1"),
            bn("c1", "n1", vec![]),
            node("Add", &["n1", "cb"], &["a1"], vec![]),
            node("Relu", &["a1"], &["r1"], vec![]),
            node("Identity", &["r1"], &["i1"], vec![]),
            conv("i1", "w2", Some("b2"), "c2"),
            node("Add", &["c2", "x"], &["s2"], vec![]),
            node("Relu", &["s2"], &["y"], vec![]),
        ],
        weights(),
        &["x"],
        &["y"],
    )
}

fn x_feed(shape: &[usize]) -> Vec<(String, Tensor)> {
    let n = shape.iter().product();
    vec![("x".to_string(), t_f32(shape, noise(n, 9)))]
}

fn run(s: &Session, feed: Vec<(String, Tensor)>) -> Vec<(String, Tensor)> {
    s.run(feed).expect("run")
}

fn assert_same(label: &str, got: &[(String, Tensor)], want: &[(String, Tensor)]) {
    assert_eq!(got.len(), want.len(), "{label}: output count");
    for ((gn, g), (wn, w)) in got.iter().zip(want) {
        assert_eq!(gn, wn, "{label}: output order");
        assert_close(&format!("{label} {gn}"), g, w, 1e-5, 1e-6);
    }
}

fn counts(s: &Session) -> Vec<(&'static str, usize)> {
    PASSES
        .iter()
        .map(|&p| (p, s.opt_stats().0.get(p).copied().unwrap_or(0)))
        .collect()
}

#[test]
fn fused_graph_matches_unfused() {
    let m = every_pass();
    let feed = || x_feed(&[1, C, 6, 6]);
    let unfused = session(&m, Some("all")).expect("unfused session");
    assert!(
        counts(&unfused).iter().all(|&(_, n)| n == 0),
        "{:?}",
        counts(&unfused)
    );
    let want = run(&unfused, feed());

    let fused = session(&m, None).expect("fused session");
    assert_eq!(counts(&fused), PASSES.map(|p| (p, 1)).to_vec());
    assert_same("all passes", &run(&fused, feed()), &want);

    // Each pass switched off alone still gives the same answer.
    for p in PASSES {
        let s = session(&m, Some(p)).expect("session");
        assert_eq!(
            s.opt_stats().0.get(p).copied().unwrap_or(0),
            0,
            "{p} is off"
        );
        assert_same(&format!("without {p}"), &run(&s, feed()), &want);
    }
}

/// `(label, model, input shape)` for each near miss.
fn near_misses() -> Vec<(&'static str, ModelProto, Vec<usize>)> {
    let mut cases = Vec::new();

    // The conv output feeds a Relu and a residual Add.
    cases.push((
        "conv output has a second consumer",
        model(
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Relu", &["c"], &["r"], vec![]),
                node("Add", &["c", "x"], &["s"], vec![]),
            ],
            weights(),
            &["x"],
            &["r", "s"],
        ),
        vec![1, C, 6, 6],
    ));

    // [C, 1] lines up with H, not with the channels.
    let mut w = weights();
    w.push(f32_init("k", &[C, 1], noise(C, 10)));
    cases.push((
        "Add operand [C,1] is not per-channel",
        model(
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Add", &["c", "k"], &["y"], vec![]),
            ],
            w,
            &["x"],
            &["y"],
        ),
        vec![1, C, C, C],
    ));

    cases.push((
        "BN in training mode",
        model(
            vec![
                conv("x", "w1", None, "c"),
                bn("c", "y", vec![int("training_mode", 1)]),
            ],
            weights(),
            &["x"],
            &["y"],
        ),
        vec![2, C, 6, 6],
    ));

    // The value between Conv and Relu is itself a graph output.
    cases.push((
        "conv output is a graph output",
        model(
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Relu", &["c"], &["y"], vec![]),
            ],
            weights(),
            &["x"],
            &["c", "y"],
        ),
        vec![1, C, 6, 6],
    ));

    // An Identity writing a graph output, whose input another node also
    // reads: the producer can't write the graph output in its place.
    cases.push((
        "Identity to a graph output from a shared value",
        model(
            vec![
                node("Relu", &["x"], &["r"], vec![]),
                node("Identity", &["r"], &["y"], vec![]),
                node("Sigmoid", &["r"], &["g"], vec![]),
            ],
            vec![],
            &["x"],
            &["y", "g"],
        ),
        vec![1, C, 6, 6],
    ));

    // ORT fuses a residual Add only into a conv that has a bias.
    cases.push((
        "residual Add into an unbiased conv",
        model(
            vec![
                conv("x", "w1", None, "c"),
                node("Add", &["c", "x"], &["s"], vec![]),
                node("Relu", &["s"], &["y"], vec![]),
            ],
            weights(),
            &["x"],
            &["y"],
        ),
        vec![1, C, 6, 6],
    ));

    cases
}

/// The value between the residual Add and the Relu is a graph output: the
/// conv takes the Add, but the Relu stays its own node.
#[test]
fn relu_after_a_graph_output_stays_unfused() {
    let m = model(
        vec![
            conv("x", "w2", Some("b2"), "c"),
            node("Add", &["c", "x"], &["s"], vec![]),
            node("Relu", &["s"], &["y"], vec![]),
        ],
        weights(),
        &["x"],
        &["s", "y"],
    );
    let fused = session(&m, None).expect("fused");
    assert_eq!(fused.opt_stats().0["conv_residual_add"], 1);
    let want = run(&session(&m, Some("all")).unwrap(), x_feed(&[1, C, 6, 6]));
    let got = run(&fused, x_feed(&[1, C, 6, 6]));
    assert_same("s and y", &got, &want);
    // A Relu folded into the conv would leave `s` clamped at zero.
    let Tensor::F32(s) = &got[0].1 else { panic!() };
    assert!(s.iter().any(|&v| v < 0.0), "s lost its negative values");
}

#[test]
fn near_miss_patterns_do_not_fuse() {
    for (label, m, shape) in near_misses() {
        let unfused = session(&m, Some("all")).expect(label);
        let fused = session(&m, None).expect(label);
        let total: usize = fused.opt_stats().0.values().sum();
        assert_eq!(total, 0, "{label}: {:?}", counts(&fused));
        let want = run(&unfused, x_feed(&shape));
        assert_same(label, &run(&fused, x_feed(&shape)), &want);
    }
}

/// A residual operand whose shape only broadcasts to the conv output is
/// fused at load (its shape is unknown there) but takes the unfused Add at
/// run time: the same bits as the separate nodes.
#[test]
fn residual_that_only_broadcasts_falls_back_exactly() {
    let m = model(
        vec![
            conv("x", "w2", Some("b2"), "c"),
            node("Add", &["c", "z"], &["s"], vec![]),
            node("Relu", &["s"], &["y"], vec![]),
        ],
        weights(),
        &["x", "z"],
        &["y"],
    );
    let mut feed = x_feed(&[1, C, 6, 6]);
    feed.push(("z".to_string(), t_f32(&[1, C, 1, 6], noise(C * 6, 11))));
    let unfused = session(&m, Some("all")).expect("unfused");
    let fused = session(&m, None).expect("fused");
    assert_eq!(fused.opt_stats().0["conv_residual_add"], 1);
    let want = run(&unfused, feed.clone());
    let got = run(&fused, feed);
    assert_close("y", &got[0].1, &want[0].1, 0.0, 0.0);
}

#[test]
fn internal_domain_in_file_is_refused() {
    let mut m = model(
        vec![NodeProto {
            domain: "turbonnx.internal".to_string(),
            ..conv("x", "w2", Some("b2"), "y")
        }],
        weights(),
        &["x"],
        &["y"],
    );
    m.graph.as_mut().unwrap().node[0].op_type = "FusedConv".to_string();
    m.opset_import.push(OperatorSetIdProto {
        domain: "turbonnx.internal".to_string(),
        version: 1,
    });
    for disabled in [None, Some("all")] {
        match session(&m, disabled) {
            Err(TurbonnxError::Unsupported { op, domain, .. }) => {
                assert_eq!(op, "turbonnx.internal::FusedConv is internal");
                assert_eq!(domain, "turbonnx.internal");
            }
            other => panic!("a file naming an internal op must be refused, got {other:?}"),
        }
    }
    let listed = turbonnx_onnx::session::unsupported_nodes(&m);
    assert_eq!(listed.len(), 1, "{listed:?}");
}

/// ConstantOfShape -> Add(x): folded when its output is at most 64 MiB,
/// left to run when it would be larger.
#[test]
fn const_fold_respects_size_cap() {
    let fill = |len: usize| {
        model(
            vec![
                node("ConstantOfShape", &["shape"], &["k"], vec![]),
                node("Add", &["x", "k"], &["y"], vec![]),
            ],
            vec![t_i64(&[1], vec![len as i64]).to_proto("shape")],
            &["x"],
            &["y"],
        )
    };
    let cap = 64 << 20;
    let small = session(&fill(cap / 4), None).expect("small");
    assert_eq!(small.opt_stats().0["const_fold"], 1);
    let big = session(&fill(cap / 4 + 1), None).expect("big");
    assert_eq!(big.opt_stats().0["const_fold"], 0);

    let m = fill(8);
    let feed = vec![("x".to_string(), t_f32(&[8], noise(8, 12)))];
    let want = run(&session(&m, Some("all")).unwrap(), feed.clone());
    assert_same("folded", &run(&session(&m, None).unwrap(), feed), &want);
}

#[test]
fn unknown_pass_name_is_an_error() {
    let m = every_pass();
    match session(&m, Some("const_fold,bogus")) {
        Err(TurbonnxError::Model(msg)) => assert!(msg.contains("bogus"), "{msg}"),
        other => panic!("expected Model error, got {other:?}"),
    }
}

/// Nodes after a conv with the wrong number of inputs or outputs: each
/// pattern refuses them and leaves the graph as it is, so the session loads
/// (or fails) exactly as it does with the optimiser off, and never panics.
#[test]
fn malformed_neighbours_are_left_alone() {
    let mut w = weights();
    w.push(f32_init("k", &[1, C, 1, 1], noise(C, 13)));
    let tail = || node("Sigmoid", &["x"], &["g"], vec![]);
    let cases: Vec<(&str, Vec<NodeProto>)> = vec![
        (
            "Relu with no output",
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Relu", &["c"], &[], vec![]),
                tail(),
            ],
        ),
        (
            "Relu with two outputs",
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Relu", &["c"], &["r", "r2"], vec![]),
                tail(),
            ],
        ),
        (
            "Relu with two inputs",
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Relu", &["c", "x"], &["r"], vec![]),
                tail(),
            ],
        ),
        (
            "BN with no output",
            vec![conv("x", "w1", None, "c"), bn("c", "", vec![]), tail()],
        ),
        (
            "per-channel Add with no output",
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Add", &["c", "k"], &[], vec![]),
                tail(),
            ],
        ),
        (
            "per-channel Add with three inputs",
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Add", &["c", "k", "k"], &["r"], vec![]),
                tail(),
            ],
        ),
        (
            "residual Add with no output",
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Add", &["c", "x"], &[], vec![]),
                tail(),
            ],
        ),
        (
            "conv with four inputs",
            vec![
                node(
                    "Conv",
                    &["x", "w2", "b2", "k"],
                    &["c"],
                    vec![ints("pads", &[1, 1, 1, 1])],
                ),
                node("Relu", &["c"], &["r"], vec![]),
                tail(),
            ],
        ),
        (
            "conv with two outputs",
            vec![
                node(
                    "Conv",
                    &["x", "w2", "b2"],
                    &["c", "c2"],
                    vec![ints("pads", &[1, 1, 1, 1])],
                ),
                node("Relu", &["c"], &["r"], vec![]),
                tail(),
            ],
        ),
    ];
    for (label, nodes) in cases {
        let m = model(nodes, w.clone(), &["x"], &["g"]);
        let fused = session(&m, None);
        let unfused = session(&m, Some("all"));
        match (&fused, &unfused) {
            (Ok(f), Ok(u)) => {
                let total: usize = f.opt_stats().0.values().sum();
                assert_eq!(total, 0, "{label}: {:?}", counts(f));
                let feed = || x_feed(&[1, C, 6, 6]);
                if let (Ok(g), Ok(w)) = (f.run(feed()), u.run(feed())) {
                    assert_same(label, &g, &w);
                }
            }
            (Err(_), Err(_)) => {}
            _ => panic!(
                "{label}: on {:?} vs off {:?}",
                fused.is_ok(),
                unfused.is_ok()
            ),
        }
    }
}

fn float(name: &str, v: f32) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        f: v,
        r#type: 1, // FLOAT
        ..Default::default()
    }
}

/// Conv -> `act` at `opset`, fused (`conv_activation` fires `fuses` times)
/// against the unfused graph.
fn check_activation(
    label: &str,
    opset: i64,
    act: NodeProto,
    extra: Vec<TensorProto>,
    inputs: &[&str],
    fuses: usize,
) {
    let mut w = weights();
    w.extend(extra);
    let mut m = model(
        vec![conv("x", "w2", Some("b2"), "c"), act],
        w,
        inputs,
        &["y"],
    );
    m.opset_import[0].version = opset;
    let mut feed = x_feed(&[1, C, 6, 6]);
    for &name in &inputs[1..] {
        feed.push((name.to_string(), t_f32(&[], vec![-0.25])));
    }
    let fused = session(&m, None).expect(label);
    assert_eq!(fused.opt_stats().0["conv_activation"], fuses, "{label}");
    let want = run(&session(&m, Some("all")).expect(label), feed.clone());
    assert_same(label, &run(&fused, feed), &want);
}

#[test]
fn each_activation_fuses_with_its_parameters() {
    let scalar = |name: &str, v: f32| t_f32(&[], vec![v]).to_proto(name);
    // Clip before opset 11: bounds are attributes, an absent one unbounded.
    check_activation(
        "Clip attrs",
        10,
        node("Clip", &["c"], &["y"], vec![float("min", -0.3)]),
        vec![],
        &["x"],
        1,
    );
    // From opset 11: constant inputs, an absent one unbounded.
    check_activation(
        "Clip inputs",
        13,
        node("Clip", &["c", "lo", "hi"], &["y"], vec![]),
        vec![scalar("lo", -0.3), scalar("hi", 0.4)],
        &["x"],
        1,
    );
    check_activation(
        "Clip max only",
        13,
        node("Clip", &["c", "", "hi"], &["y"], vec![]),
        vec![scalar("hi", 0.4)],
        &["x"],
        1,
    );
    // A bound a feed supplies is not a constant: the Clip stays a node.
    check_activation(
        "Clip with a fed bound",
        13,
        node("Clip", &["c", "lo"], &["y"], vec![]),
        vec![],
        &["x", "lo"],
        0,
    );
    // HardSigmoid with its defaults, alpha 0.2 and beta 0.5.
    check_activation(
        "HardSigmoid",
        17,
        node("HardSigmoid", &["c"], &["y"], vec![]),
        vec![],
        &["x"],
        1,
    );
    check_activation(
        "Sigmoid",
        17,
        node("Sigmoid", &["c"], &["y"], vec![]),
        vec![],
        &["x"],
        1,
    );
}

/// A constant Tile that would make 1 GiB is skipped on its estimate, before
/// it runs: loading never touches that memory.
#[test]
fn const_fold_estimates_before_running() {
    let m = model(
        vec![
            node("Tile", &["one", "reps"], &["k"], vec![]),
            node("Add", &["x", "k"], &["y"], vec![]),
        ],
        vec![
            f32_init("one", &[1], vec![1.0]),
            t_i64(&[1], vec![1 << 28]).to_proto("reps"),
        ],
        &["x"],
        &["y"],
    );
    let s = session(&m, None).expect("session");
    assert_eq!(s.opt_stats().0["const_fold"], 0);
    common::assert_peak_under(common::peak_rss_bytes(), 512 << 20, "the Tile ran at load");
}

/// A constant MatMul of two 4096 x 4096 matrices (each 64 MiB, the fold limit) is about 7e10
/// multiply-adds: it stays a node. Folding it would take minutes on one thread, so a load
/// under 10 s shows it was not folded, with room for an unoptimised build on a shared CI runner
/// (1.3 s there, 2.5 s on a busy laptop).
#[test]
fn const_fold_bounds_its_work() {
    let shape = || t_i64(&[2], vec![4096, 4096]);
    let m = model(
        vec![
            node("ConstantOfShape", &["s1"], &["a"], vec![]),
            node("ConstantOfShape", &["s2"], &["b"], vec![]),
            node("MatMul", &["a", "b"], &["k"], vec![]),
            node("Add", &["x", "k"], &["y"], vec![]),
        ],
        vec![shape().to_proto("s1"), shape().to_proto("s2")],
        &["x"],
        &["y"],
    );
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("pool");
    let start = std::time::Instant::now();
    let s = one.install(|| session(&m, None)).expect("session");
    let took = start.elapsed();
    assert_eq!(
        s.opt_stats().0["const_fold"],
        2,
        "the two fills fold, the MatMul does not"
    );
    assert!(took.as_secs_f64() < 10.0, "load took {took:?}");
}

/// Sixteen constant 512 x 512 MatMuls, each 2^27 multiply-adds (under the per-node bound),
/// come to 2^31 together: the first eight fold (2^30, the bound for a whole load), the rest
/// stay nodes, and the model still runs.
#[test]
fn const_fold_bounds_its_work_across_nodes() {
    let mut nodes = vec![
        node("ConstantOfShape", &["s"], &["a"], vec![]),
        node("ConstantOfShape", &["s"], &["b"], vec![]),
    ];
    let names: Vec<(String, String)> = (0..16)
        .map(|i| (format!("k{i}"), format!("y{i}")))
        .collect();
    for (k, _) in &names {
        nodes.push(node("MatMul", &["a", "b"], &[k], vec![]));
    }
    for (k, y) in &names {
        nodes.push(node("Add", &["x", k], &[y], vec![]));
    }
    let outputs: Vec<&str> = names.iter().map(|(_, y)| y.as_str()).collect();
    let shape = t_i64(&[2], vec![512, 512]);
    let m = model(nodes, vec![shape.to_proto("s")], &["x"], &outputs);
    let s = session(&m, None).expect("session");
    assert_eq!(
        s.opt_stats().0["const_fold"],
        2 + 8,
        "the two fills and eight MatMuls fold, the other eight do not"
    );
    assert_eq!(run(&s, x_feed(&[512, 512])).len(), 16);
}

/// `(conv_activation, conv_residual_add)` counts and exact outputs against the unfused graph.
fn check_exact(label: &str, m: &ModelProto, fuses: (usize, usize)) {
    let fused = session(m, None).expect(label);
    let st = &fused.opt_stats().0;
    let got_counts = (
        st.get("conv_activation").copied().unwrap_or(0),
        st.get("conv_residual_add").copied().unwrap_or(0),
    );
    assert_eq!(got_counts, fuses, "{label}");
    let want = run(
        &session(m, Some("all")).expect(label),
        x_feed(&[1, C, 6, 6]),
    );
    let got = run(&fused, x_feed(&[1, C, 6, 6]));
    assert_eq!(got.len(), want.len(), "{label}");
    for ((gn, g), (_, w)) in got.iter().zip(&want) {
        assert_close(&format!("{label} {gn}"), g, w, 0.0, 0.0);
    }
}

/// Conv -> HardSwish fuses into the conv (as ORT's NCHWc pass fuses the inlined
/// HardSigmoid-Mul diamond), with the separate nodes' bits. It stays a node when the conv
/// output has another reader or is a graph output, before opset 14, after a conv that
/// already took an activation, and after a residual Add (ORT's Conv+Add fusion takes no
/// HardSwish).
#[test]
fn hardswish_fuses() {
    let hs = |x: &str, y: &str| node("HardSwish", &[x], &[y], vec![]);
    let conv_hs = |nodes: Vec<NodeProto>, outs: &[&str]| model(nodes, weights(), &["x"], outs);
    check_exact(
        "Conv -> HardSwish",
        &conv_hs(vec![conv("x", "w2", Some("b2"), "c"), hs("c", "y")], &["y"]),
        (1, 0),
    );
    check_exact(
        "unbiased Conv -> HardSwish",
        &conv_hs(vec![conv("x", "w1", None, "c"), hs("c", "y")], &["y"]),
        (1, 0),
    );
    // Near misses.
    check_exact(
        "conv output has a second reader",
        &conv_hs(
            vec![
                conv("x", "w2", Some("b2"), "c"),
                hs("c", "y"),
                node("Sigmoid", &["c"], &["g"], vec![]),
            ],
            &["y", "g"],
        ),
        (0, 0),
    );
    check_exact(
        "conv output is a graph output",
        &conv_hs(
            vec![conv("x", "w2", Some("b2"), "c"), hs("c", "y")],
            &["c", "y"],
        ),
        (0, 0),
    );
    let mut old = conv_hs(vec![conv("x", "w2", Some("b2"), "c"), hs("c", "y")], &["y"]);
    old.opset_import[0].version = 13;
    check_exact("opset 13", &old, (0, 0));
    check_exact(
        "conv already has a Relu",
        &conv_hs(
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Relu", &["c"], &["r"], vec![]),
                hs("r", "y"),
            ],
            &["y"],
        ),
        (1, 0),
    );
    check_exact(
        "Conv -> residual Add -> HardSwish",
        &conv_hs(
            vec![
                conv("x", "w2", Some("b2"), "c"),
                node("Add", &["c", "x"], &["s"], vec![]),
                hs("s", "y"),
            ],
            &["y"],
        ),
        (0, 1),
    );
}

/// The op types a run of `s` executed, in order.
fn ops_run(s: &Session, feed: Vec<(String, Tensor)>) -> Vec<String> {
    let (_, t) = s.run_profiled(feed).expect("run");
    t.into_iter().map(|t| t.op_type).collect()
}

/// `(pass, model, input shape, rewrites the pass makes)` for each new conv epilogue: PRelu
/// with `[C, 1, 1]` and `[1, C, 1, 1]` slopes, the Swish gate, and Add then HardSwish.
fn epilogue_models() -> Vec<(&'static str, ModelProto, Vec<usize>, usize)> {
    let mut w = weights();
    w.push(f32_init("s3", &[C, 1, 1], noise(C, 20)));
    w.push(f32_init("s4", &[1, C, 1, 1], noise(C, 21)));
    let prelu = model(
        vec![
            conv("x", "w1", None, "c1"),
            node("PRelu", &["c1", "s3"], &["p1"], vec![]),
            conv("p1", "w2", Some("b2"), "c2"),
            node("PRelu", &["c2", "s4"], &["y"], vec![]),
        ],
        w,
        &["x"],
        &["y"],
    );
    let swish = model(
        vec![
            conv("x", "w2", Some("b2"), "c"),
            node("Sigmoid", &["c"], &["g"], vec![]),
            node("Mul", &["c", "g"], &["m"], vec![]),
            conv("m", "w1", None, "c2"),
            node("Sigmoid", &["c2"], &["g2"], vec![]),
            node("Mul", &["g2", "c2"], &["y"], vec![]),
        ],
        weights(),
        &["x"],
        &["y"],
    );
    let hard_swish = model(
        vec![
            conv("x", "w2", Some("b2"), "c"),
            node("Add", &["c", "x"], &["s"], vec![]),
            node("HardSwish", &["s"], &["y"], vec![]),
        ],
        weights(),
        &["x"],
        &["y"],
    );
    vec![
        ("conv_prelu", prelu, vec![2, C, 6, 6], 2),
        ("conv_swish", swish, vec![1, C, 6, 6], 2),
        ("conv_residual_add", hard_swish, vec![1, C, 6, 6], 1),
    ]
}

/// Each new epilogue fuses where it should, as many times as it should, and gives the unfused
/// graph's outputs (the pass switched off by name) at rtol 1e-5; the fused activation no
/// longer runs as its own node.
#[test]
fn fused_prelu_swish_hardswish_match_unfused() {
    for (pass, m, shape, rewrites) in epilogue_models() {
        let fused = session(&m, None).expect(pass);
        assert_eq!(fused.opt_stats().0[pass], rewrites, "{pass}");
        let unfused = session(&m, Some(pass)).expect(pass);
        assert_eq!(unfused.opt_stats().0[pass], 0, "{pass} off");
        let want = run(&unfused, x_feed(&shape));
        assert_same(pass, &run(&fused, x_feed(&shape)), &want);
        let ran = ops_run(&fused, x_feed(&shape));
        for op in ["PRelu", "Sigmoid", "Mul", "HardSwish", "Add"] {
            assert!(
                !ran.iter().any(|o| o == op),
                "{pass}: {op} still ran: {ran:?}"
            );
        }
        let all_off = session(&m, Some("all")).expect(pass);
        assert_same(pass, &run(&all_off, x_feed(&shape)), &want);
    }
}

/// Near misses for the new epilogues: a PRelu slope that is not per channel (`[1]`, the same
/// slope everywhere, and `[C, 1]`, which broadcasts over H), a Swish whose Mul reads another
/// value or whose Sigmoid has a second reader, and a HardSwish whose Add has a second
/// consumer. None fuses its activation, and the outputs do not change.
#[test]
fn near_miss_epilogues_do_not_fuse() {
    let mut w = weights();
    w.push(f32_init("s1", &[1], vec![0.25]));
    w.push(f32_init("sh", &[C, 1], noise(C, 22)));
    let cases = [
        (
            "PRelu slope [1]",
            model(
                vec![
                    conv("x", "w2", Some("b2"), "c"),
                    node("PRelu", &["c", "s1"], &["y"], vec![]),
                ],
                w.clone(),
                &["x"],
                &["y"],
            ),
            vec![1, C, 6, 6],
            "PRelu",
        ),
        (
            "PRelu slope [C, 1] broadcast over H",
            model(
                vec![
                    conv("x", "w2", Some("b2"), "c"),
                    node("PRelu", &["c", "sh"], &["y"], vec![]),
                ],
                w.clone(),
                &["x"],
                &["y"],
            ),
            vec![1, C, C, 6],
            "PRelu",
        ),
        (
            "Swish whose Mul reads another value",
            model(
                vec![
                    conv("x", "w2", Some("b2"), "c"),
                    node("Relu", &["c"], &["r"], vec![]),
                    node("Sigmoid", &["c"], &["g"], vec![]),
                    node("Mul", &["r", "g"], &["y"], vec![]),
                ],
                weights(),
                &["x"],
                &["y"],
            ),
            vec![1, C, 6, 6],
            "Sigmoid",
        ),
        (
            "Swish whose Sigmoid has a second reader",
            model(
                vec![
                    conv("x", "w2", Some("b2"), "c"),
                    node("Sigmoid", &["c"], &["g"], vec![]),
                    node("Mul", &["c", "g"], &["y"], vec![]),
                    node("Relu", &["g"], &["r"], vec![]),
                ],
                weights(),
                &["x"],
                &["y", "r"],
            ),
            vec![1, C, 6, 6],
            "Sigmoid",
        ),
        (
            "HardSwish whose Add has a second consumer",
            model(
                vec![
                    conv("x", "w2", Some("b2"), "c"),
                    node("Add", &["c", "x"], &["s"], vec![]),
                    node("HardSwish", &["s"], &["y"], vec![]),
                    node("Relu", &["s"], &["r"], vec![]),
                ],
                weights(),
                &["x"],
                &["y", "r"],
            ),
            vec![1, C, 6, 6],
            "HardSwish",
        ),
    ];
    for (label, m, shape, act) in cases {
        let fused = session(&m, None).expect(label);
        let stats = &fused.opt_stats().0;
        for pass in ["conv_activation", "conv_prelu", "conv_swish", "quick_gelu"] {
            assert_eq!(stats[pass], 0, "{label}: {pass}");
        }
        // The Add alone may still fuse as a plain residual (ORT's rule, as in O2); the
        // activation must not.
        if act == "HardSwish" {
            assert_eq!(stats["conv_residual_add"], 1, "{label}: conv_residual_add");
        }
        let ran = ops_run(&fused, x_feed(&shape));
        assert!(
            ran.iter().any(|o| o == act),
            "{label}: {act} was fused: {ran:?}"
        );
        let want = run(&session(&m, Some("all")).expect(label), x_feed(&shape));
        assert_same(label, &run(&fused, x_feed(&shape)), &want);
    }
}

/// MatMul + bias Add (`matmul_bias_add`): a constant 2-D B and a constant finite `[n]` bias,
/// on either side of the Add, fuse for a 2-D and a 3-D A and give the unfused pair's bytes
/// (with B packed, the bias is added in Sgemm's epilogue); one whose output reaches a
/// DynamicQuantizeLinear fuses, keeps the gemm crate (B unpacked) and its bytes. Near misses
/// stay unfused, outputs unchanged: a `[1, n]` bias, a non-finite one, a second reader of the
/// MatMul, the MatMul a graph output.
#[test]
fn matmul_bias_add_fuses_with_the_pairs_bytes() {
    let (k, n) = (40, 24);
    let mut inf = noise(n, 5);
    inf[3] = f32::INFINITY;
    let init = || {
        vec![
            f32_init("w", &[k, n], noise(k * n, 3)),
            f32_init("b", &[n], noise(n, 4)),
            f32_init("b2", &[1, n], noise(n, 4)),
            f32_init("bi", &[n], inf.clone()),
        ]
    };
    let mm = || node("MatMul", &["x", "w"], &["y"], vec![]);
    let add = |l: &str, r: &str| node("Add", &[l, r], &["z"], vec![]);
    let dql = node("DynamicQuantizeLinear", &["z"], &["q", "s", "zp"], vec![]);
    let relu = node("Relu", &["y"], &["r"], vec![]);
    type Case<'a> = (&'a str, Vec<NodeProto>, Vec<&'a str>, usize, Vec<usize>);
    let cases: Vec<Case> = vec![
        (
            "bias second, 3-D A",
            vec![mm(), add("y", "b")],
            vec!["z"],
            1,
            vec![2, 7, k],
        ),
        (
            "bias first, 3-D A",
            vec![mm(), add("b", "y")],
            vec!["z"],
            1,
            vec![3, 5, k],
        ),
        (
            "bias second, 2-D A",
            vec![mm(), add("y", "b")],
            vec!["z"],
            1,
            vec![9, k],
        ),
        (
            "feeds a DQL",
            vec![mm(), add("y", "b"), dql],
            vec!["q", "s", "zp"],
            1,
            vec![2, 7, k],
        ),
        (
            "[1, n] bias",
            vec![mm(), add("y", "b2")],
            vec!["z"],
            0,
            vec![2, 7, k],
        ),
        (
            "non-finite bias",
            vec![mm(), add("y", "bi")],
            vec!["z"],
            0,
            vec![2, 7, k],
        ),
        (
            "second reader",
            vec![mm(), add("y", "b"), relu],
            vec!["z", "r"],
            0,
            vec![2, 7, k],
        ),
        (
            "MatMul output",
            vec![mm(), add("y", "b")],
            vec!["z", "y"],
            0,
            vec![2, 7, k],
        ),
    ];
    let bytes = |out: Vec<(String, Tensor)>| -> Vec<Vec<u8>> {
        out.iter().map(|(n, t)| t.to_pb_bytes(n)).collect()
    };
    for (label, nodes, outputs, fuses, xshape) in cases {
        let m = model(nodes, init(), &["x"], &outputs);
        let on = session(&m, None).expect("session");
        let off = session(&m, Some("matmul_bias_add")).expect("session");
        assert_eq!(on.opt_stats().0["matmul_bias_add"], fuses, "{label}");
        if label == "feeds a DQL" {
            assert_eq!(on.gemm_crate_nodes(), 1, "{label}");
            assert_eq!(on.prepacked_f32_weights().0, 0, "{label}");
        } else if fuses == 1 && cfg!(target_arch = "aarch64") {
            assert_eq!(on.prepacked_f32_weights(), (1, 0), "{label}");
        }
        let (got, want) = (run(&on, x_feed(&xshape)), run(&off, x_feed(&xshape)));
        assert!(bytes(got) == bytes(want), "{label}: fused bytes differ");
    }
}

/// ORT's `EliminateDropout`, in the `identity` pass: a Dropout whose mask no
/// node or graph output reads goes, as an Identity does, so it never copies
/// at run time. One whose mask is read stays, and so does one in training
/// mode, which then fails to run rather than pass X through.
#[test]
fn dropout_goes_when_its_mask_is_unused() {
    let graph = |dropout: NodeProto, init: Vec<TensorProto>, outputs: &[&str]| {
        model(
            vec![
                node("Relu", &["x"], &["r"], vec![]),
                dropout,
                node("Sigmoid", &["d"], &["y"], vec![]),
            ],
            init,
            &["x"],
            outputs,
        )
    };
    let flag = |v: bool| vec![t_bool(&[], vec![v]).to_proto("tm")];
    let cases = [
        (
            "no mask",
            graph(node("Dropout", &["r"], &["d"], vec![]), vec![], &["y"]),
            1,
        ),
        (
            "mask nothing reads",
            graph(node("Dropout", &["r"], &["d", "m"], vec![]), vec![], &["y"]),
            1,
        ),
        (
            "training_mode a constant false",
            graph(
                node("Dropout", &["r", "", "tm"], &["d"], vec![]),
                flag(false),
                &["y"],
            ),
            1,
        ),
        (
            // As for an Identity: Relu can't write `d` while Sigmoid reads it.
            "Y a graph output a node reads",
            graph(node("Dropout", &["r"], &["d"], vec![]), vec![], &["d", "y"]),
            0,
        ),
        (
            "mask a graph output",
            graph(
                node("Dropout", &["r"], &["d", "m"], vec![]),
                vec![],
                &["y", "m"],
            ),
            0,
        ),
    ];
    let feed = || x_feed(&[1, C, 6, 6]);
    for (label, m, removed) in cases {
        let want = run(&session(&m, Some("all")).expect(label), feed());
        let s = session(&m, None).expect(label);
        assert_eq!(s.opt_stats().0.get("identity"), Some(&removed), "{label}");
        assert_same(label, &run(&s, feed()), &want);
    }

    let training = graph(
        node("Dropout", &["r", "", "tm"], &["d"], vec![]),
        flag(true),
        &["y"],
    );
    let s = session(&training, None).expect("training-mode session");
    assert_eq!(s.opt_stats().0.get("identity"), Some(&0), "training mode");
    assert!(
        matches!(s.run(feed()), Err(TurbonnxError::Unsupported { .. })),
        "training mode must not run as an identity"
    );

    // A constant ratio outside [0, 1) keeps the node, which then fails to
    // run: stricter than ORT's default session, which removes the node
    // before checking; matches ORT with optimisations off. So the optimiser
    // on and off give one result. A ratio inside [0, 1) goes.
    for (r, removed) in [(1.0, 0), (-0.1, 0), (0.25, 1)] {
        let m = graph(
            node("Dropout", &["r", "ratio"], &["d"], vec![]),
            vec![t_f32(&[], vec![r]).to_proto("ratio")],
            &["y"],
        );
        let s = session(&m, None).expect("ratio session");
        assert_eq!(s.opt_stats().0.get("identity"), Some(&removed), "ratio {r}");
        assert_eq!(s.run(feed()).is_ok(), removed == 1, "ratio {r}");
    }
}

/// Where `fmadd` fuses (aarch64, x86_64 with `+fma`), the guarded and fused Erf bodies differ
/// on the test's values, so each bit check tells them apart. Elsewhere `fmadd` is a multiply
/// then an add and the two bodies give the same bits.
fn bodies_tell_apart(guarded: &[u32], fused: &[u32]) {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        assert_ne!(
            guarded, fused,
            "the inputs do not tell the two bodies apart"
        );
    } else {
        assert_eq!(
            guarded, fused,
            "without a fused multiply-add the bodies are one"
        );
    }
}

/// G2-R4's Erf split (`NodeCache::reaches_quantize`): an Erf a DynamicQuantizeLinear reads,
/// alone or beside another reader, keeps `erf_f32`'s bits; an Erf none reads takes MLAS's
/// fused body (`erf_fused_in_place`). Where `fmadd` fuses, the two differ on these values, so
/// each assertion tells the bodies apart (`bodies_tell_apart`). Run with the optimiser on and
/// off, and folded as a constant at load.
#[test]
fn erf_on_a_dql_path_keeps_the_guarded_body() {
    let x: Vec<f32> = noise(4096, 41).iter().map(|v| v * 5.0).collect();
    let guarded: Vec<u32> = x
        .iter()
        .map(|&v| turbonnx_cpu::erf_f32(v).to_bits())
        .collect();
    let mut fused = x.clone();
    turbonnx_cpu::erf_fused_in_place(&mut fused);
    let fused: Vec<u32> = fused.iter().map(|v| v.to_bits()).collect();
    bodies_tell_apart(&guarded, &fused);

    let erf = || node("Erf", &["x"], &["e"], vec![]);
    let mul = || node("Mul", &["e", "two"], &["m"], vec![]);
    let dql = || node("DynamicQuantizeLinear", &["m"], &["q", "s", "z"], vec![]);
    let add = || node("Add", &["e", "two"], &["a"], vec![]);
    // (label, nodes, graph outputs, the Erf output's bits)
    type Case<'a> = (&'a str, Vec<NodeProto>, &'a [&'a str], &'a [u32]);
    let cases: [Case; 3] = [
        (
            "Erf -> Mul -> DQL",
            vec![erf(), mul(), dql()],
            &["e", "q"],
            &guarded,
        ),
        (
            "Erf -> {Mul -> DQL, Add -> output}",
            vec![erf(), mul(), dql(), add()],
            &["e", "q", "a"],
            &guarded,
        ),
        ("Erf -> output", vec![erf()], &["e"], &fused),
    ];
    let x_t = t_f32(&[x.len()], x.clone());
    for (label, nodes, outputs, want) in cases {
        for constant in [false, true] {
            let mut init = vec![f32_init("two", &[1], vec![2.0])];
            let (inputs, feed): (&[&str], _) = if constant {
                init.push(x_t.to_proto("x"));
                (&[], vec![])
            } else {
                (&["x"], vec![("x".to_string(), x_t.clone())])
            };
            let m = model(nodes.clone(), init, inputs, outputs);
            for disabled in [None, Some("all")] {
                let at = format!("{label}, constant {constant}, disabled {disabled:?}");
                let s = session(&m, disabled).expect("session");
                if constant && disabled.is_none() {
                    assert!(
                        s.opt_stats().0["const_fold"] >= 1,
                        "{at}: the Erf did not fold"
                    );
                }
                let out = run(&s, feed.clone());
                let Some((_, Tensor::F32(e))) = out.into_iter().find(|(n, _)| n == "e") else {
                    panic!("{at}: no F32 e")
                };
                let got: Vec<u32> = e.iter().map(|v| v.to_bits()).collect();
                if let Some(k) = got.iter().zip(want.iter()).position(|(g, w)| g != w) {
                    panic!(
                        "{at}: differs at {k} (x {}): got {:#x}, want {:#x}",
                        x[k], got[k], want[k]
                    );
                }
            }
        }
    }
}

/// The optimiser's fused Gelu takes the split of the Erf it absorbs: guarded (`erf_f32`'s
/// bits) where a DynamicQuantizeLinear reads it, MLAS's fused erf where none does, so the
/// optimiser on and off give the same bits.
#[test]
fn gelu_on_a_dql_path_keeps_the_guarded_erf() {
    let x: Vec<f32> = noise(4096, 43).iter().map(|v| v * 6.0).collect();
    let fused_one = |v: f32| {
        let mut a = [v];
        turbonnx_cpu::erf_fused_in_place(&mut a);
        a[0]
    };
    let gelu = |erf: &dyn Fn(f32) -> f32| -> Vec<u32> {
        x.iter()
            .map(|&v| (v * (erf(v / std::f32::consts::SQRT_2) + 1.0) * 0.5).to_bits())
            .collect()
    };
    let guarded = gelu(&turbonnx_cpu::erf_f32);
    let fused = gelu(&fused_one);
    bodies_tell_apart(&guarded, &fused);

    let mut nodes = vec![
        node("Div", &["x", "c"], &["d"], vec![]),
        node("Erf", &["d"], &["e"], vec![]),
        node("Add", &["e", "one"], &["a"], vec![]),
        node("Mul", &["x", "a"], &["p"], vec![]),
        node("Mul", &["p", "half"], &["g"], vec![]),
    ];
    let init = || {
        vec![
            f32_init("c", &[], vec![std::f32::consts::SQRT_2]),
            f32_init("one", &[], vec![1.0]),
            f32_init("half", &[], vec![0.5]),
            f32_init("two", &[1], vec![2.0]),
        ]
    };
    let plain = model(nodes.clone(), init(), &["x"], &["g"]);
    nodes.push(node("Mul", &["g", "two"], &["m"], vec![]));
    nodes.push(node(
        "DynamicQuantizeLinear",
        &["m"],
        &["q", "s", "z"],
        vec![],
    ));
    let quantised = model(nodes, init(), &["x"], &["g", "q"]);
    let feed = vec![("x".to_string(), t_f32(&[x.len()], x.clone()))];
    for (label, m, want) in [
        ("Gelu -> output", &plain, &fused),
        ("Gelu -> Mul -> DQL", &quantised, &guarded),
    ] {
        for disabled in [None, Some("all")] {
            let at = format!("{label}, disabled {disabled:?}");
            let s = session(m, disabled).expect("session");
            let fused_nodes = s.opt_stats().0.get("gelu").copied().unwrap_or(0);
            assert_eq!(
                fused_nodes,
                usize::from(disabled.is_none()),
                "{at}: gelu fusions"
            );
            let out = run(&s, feed.clone());
            let Some((_, Tensor::F32(g))) = out.into_iter().find(|(n, _)| n == "g") else {
                panic!("{at}: no F32 g")
            };
            let got: Vec<u32> = g.iter().map(|v| v.to_bits()).collect();
            if let Some(k) = got.iter().zip(want.iter()).position(|(g, w)| g != w) {
                panic!(
                    "{at}: differs at {k} (x {}): got {:#x}, want {:#x}",
                    x[k], got[k], want[k]
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// ConvInteger -> Cast -> Mul(scale) [-> Add(bias)]

const CI: usize = 128;
const CI_HW: usize = 10;

/// x `[1, CI, 10, 10]` (F32) -> DynamicQuantizeLinear -> ConvInteger (W `[CI, CI / group, k,
/// k]`, U8 or I8 with a non-zero zero point, pads k / 2) -> Cast -> Mul by `qs * ws` [-> Add
/// `[1, CI, 1, 1]`] -> y, as ORT's dynamic quantiser writes a Conv.
fn ci_model(k: usize, signed: bool, bias: bool, group: usize, ws: Tensor) -> ModelProto {
    let p = (k / 2) as i64;
    let mut conv = node(
        "ConvInteger",
        &["q", "w", "qz", "wz"],
        &["acc"],
        vec![ints("pads", &[p, p, p, p])],
    );
    if group > 1 {
        conv.attribute.push(int("group", group as i64));
    }
    let mul_out = if bias { "m" } else { "y" };
    let mut nodes = vec![
        node("DynamicQuantizeLinear", &["x"], &["q", "qs", "qz"], vec![]),
        conv,
        node("Cast", &["acc"], &["f"], vec![int("to", 1)]),
        node("Mul", &["qs", "ws"], &["s"], vec![]),
        node("Mul", &["f", "s"], &[mul_out], vec![]),
    ];
    if bias {
        nodes.push(node("Add", &["m", "bias"], &["y"], vec![]));
    }
    let wn = CI * (CI / group) * k * k;
    let w = noise(wn, 21);
    let (w, wz) = if signed {
        let w = w.iter().map(|v| (v * 127.0) as i8).collect();
        (
            common::t_i8(&[CI, CI / group, k, k], w),
            common::t_i8(&[], vec![3]),
        )
    } else {
        let w = w.iter().map(|v| (v * 127.0 + 128.0) as u8).collect();
        (
            common::t_u8(&[CI, CI / group, k, k], w),
            common::t_u8(&[], vec![131]),
        )
    };
    let init = vec![
        w.to_proto("w"),
        wz.to_proto("wz"),
        ws.to_proto("ws"),
        f32_init("bias", &[1, CI, 1, 1], noise(CI, 22)),
    ];
    model(nodes, init, &["x"], &["y"])
}

fn ci_feed() -> Vec<(String, Tensor)> {
    let n = CI * CI_HW * CI_HW;
    let x = noise(n, 23).iter().map(|v| v * 3.0).collect();
    vec![("x".to_string(), t_f32(&[1, CI, CI_HW, CI_HW], x))]
}

fn assert_bits(label: &str, got: &[(String, Tensor)], want: &[(String, Tensor)]) {
    assert_eq!(got.len(), want.len(), "{label}: output count");
    for ((gn, g), (wn, w)) in got.iter().zip(want) {
        assert_eq!(gn, wn, "{label}: output order");
        let (g, w) = match (g, w) {
            (Tensor::F32(g), Tensor::F32(w)) => (g, w),
            (Tensor::I32(g), Tensor::I32(w)) => {
                assert_eq!(g, w, "{label} {gn}: I32 values");
                continue;
            }
            _ => panic!("{label}: F32 or I32 outputs expected"),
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

/// ConvInteger -> Cast -> Mul(scale) [-> Add(bias)] becomes one ConvIntegerToFloat (counted
/// in `dq_matmul`) for a 128 -> 128 3x3 and 1x1 conv, U8 x I8 and U8 x U8, with and without a
/// bias, a per-tensor and a per-channel weight scale, and gives the unfused graph's bits. Near
/// misses do not fuse and keep their bits: a Cast whose output a graph output or a second node
/// also reads, a ConvInteger whose output is a graph output, a Mul by a scale that is neither
/// one value nor one per channel, and group > 1. A Mul whose output is a graph output fuses
/// with the conv but leaves its Add alone.
#[test]
fn conv_integer_to_float_fuses_and_keeps_bits() {
    let scalar = || t_f32(&[], vec![0.0123]);
    let per_channel = || {
        let v = noise(CI, 24)
            .iter()
            .map(|v| 0.01 + v.abs() / 50.0)
            .collect();
        t_f32(&[CI, 1, 1], v)
    };
    // The fused session's op types, in run order.
    let check = |label: &str, m: &ModelProto, fires: usize| -> Vec<String> {
        let off = session(m, Some("dq_matmul")).expect("unfused session");
        let on = session(m, None).expect("fused session");
        let fused = on.opt_stats().0.get("dq_matmul").copied().unwrap_or(0);
        assert_eq!(fused, fires, "{label}: ConvInteger fusions");
        let (got, timings) = on.run_profiled(ci_feed()).expect("run");
        assert_bits(label, &got, &run(&off, ci_feed()));
        timings.into_iter().map(|t| t.op_type).collect()
    };
    for k in [3, 1] {
        for signed in [true, false] {
            for bias in [false, true] {
                for (scale, ws) in [("scalar", scalar()), ("per-channel", per_channel())] {
                    let label = format!("{k}x{k} signed {signed} bias {bias} {scale} scale");
                    check(&label, &ci_model(k, signed, bias, 1, ws), 1);
                }
            }
        }
    }

    let mut graph_output = ci_model(3, true, true, 1, scalar());
    graph_output.graph.as_mut().unwrap().output.push(vi("f"));
    check("Cast output also a graph output", &graph_output, 0);
    let mut second_node = ci_model(3, true, true, 1, scalar());
    let g = second_node.graph.as_mut().unwrap();
    g.node.push(node("Relu", &["f"], &["nf"], vec![]));
    g.output.push(vi("nf"));
    check("Cast output read by a second node", &second_node, 0);
    let mut acc_output = ci_model(3, true, true, 1, scalar());
    acc_output.graph.as_mut().unwrap().output.push(vi("acc"));
    check("ConvInteger output a graph output", &acc_output, 0);
    let mut mul_output = ci_model(3, true, true, 1, scalar());
    mul_output.graph.as_mut().unwrap().output.push(vi("m"));
    let ops = check("Mul output a graph output", &mul_output, 1);
    let count = |op: &str| ops.iter().filter(|o| *o == op).count();
    assert_eq!(
        (count("ConvIntegerToFloat"), count("Add"), count("Cast")),
        (1, 1, 0),
        "Mul output a graph output: the conv, Cast and Mul fuse, the Add stays: {ops:?}"
    );
    let per_column = t_f32(&[1, 1, 1, CI_HW], noise(CI_HW, 25));
    check(
        "Mul by a per-column scale",
        &ci_model(3, true, false, 1, per_column),
        0,
    );
    check("group 2", &ci_model(3, true, true, 2, scalar()), 0);
}
