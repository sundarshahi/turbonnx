//! `SessionOptions::max_session_bytes`: a model that asks for more memory than its session's
//! budget gets an error before the memory is allocated, at load and at run time, and the
//! session stays usable.

mod common;

use std::process::Command;

use common::{t_f32, t_i8, t_i64, vi_dims};
use turbonnx_onnx::__private::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, SparseTensorProto,
    TensorProto, ValueInfoProto,
};
use turbonnx_onnx::{Session, SessionOptions, Tensor, TurbonnxError};

const MIB: u64 = 1 << 20;

fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> NodeProto {
    NodeProto {
        op_type: op.to_string(),
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

fn vi(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    }
}

fn model(nodes: Vec<NodeProto>, inputs: Vec<ValueInfoProto>, outputs: &[&str]) -> ModelProto {
    ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(GraphProto {
            node: nodes,
            input: inputs,
            output: outputs.iter().map(|o| vi(o)).collect(),
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn budget(bytes: u64) -> SessionOptions {
    SessionOptions::default().max_session_bytes(Some(bytes))
}

fn feeds(list: Vec<(&str, Tensor)>) -> Vec<(String, Tensor)> {
    list.into_iter().map(|(n, t)| (n.to_string(), t)).collect()
}

/// `err` is the budget's refusal, and what asked names `names`; returns the budget's limit.
fn assert_over_budget(err: TurbonnxError, names: &str) -> u64 {
    match err {
        TurbonnxError::Budget {
            what,
            limit,
            kind: turbonnx_onnx::BudgetKind::Session,
            ..
        } => {
            assert!(
                what.contains(names),
                "expected a budget refusal naming {names:?}, got: {what:?}"
            );
            limit
        }
        other => panic!("expected a Budget error naming {names:?}, got: {other:?}"),
    }
}

/// A run that goes over the budget fails, leaves the session's charge where it was after load,
/// and the same session then runs `small` within the budget.
fn refuses_then_recovers(
    m: ModelProto,
    big: Vec<(&str, Tensor)>,
    small: Vec<(&str, Tensor)>,
    names: &str,
) {
    let s = Session::with_options(m, budget(16 * MIB)).expect("load");
    let at_load = s.budget_used();
    let err = s
        .run(feeds(big))
        .expect_err("a 64 MiB tensor under a 16 MiB budget");
    assert_over_budget(err, names);
    assert_eq!(
        s.budget_used(),
        at_load,
        "the failed run left bytes charged"
    );
    s.run(feeds(small))
        .expect("a small run after the refused one");
    assert_eq!(s.budget_used(), at_load);
}

/// 1 << 24 f32 values: 64 MiB, under the 4 GiB per-tensor cap.
const BIG: i64 = 1 << 24;

#[test]
fn constant_of_shape_over_the_budget_is_refused() {
    let m = model(
        vec![node("ConstantOfShape", &["shape"], &["y"])],
        vec![vi_dims("shape", 7, &[1])],
        &["y"],
    );
    refuses_then_recovers(
        m,
        vec![("shape", t_i64(&[1], vec![BIG]))],
        vec![("shape", t_i64(&[1], vec![1024]))],
        "ConstantOfShape",
    );
}

#[test]
fn expand_over_the_budget_is_refused() {
    let m = model(
        vec![node("Expand", &["x", "shape"], &["y"])],
        vec![vi_dims("x", 1, &[1]), vi_dims("shape", 7, &[1])],
        &["y"],
    );
    refuses_then_recovers(
        m,
        vec![
            ("x", t_f32(&[1], vec![1.0])),
            ("shape", t_i64(&[1], vec![BIG])),
        ],
        vec![
            ("x", t_f32(&[1], vec![1.0])),
            ("shape", t_i64(&[1], vec![1024])),
        ],
        "Expand",
    );
}

#[test]
fn tile_over_the_budget_is_refused() {
    let m = model(
        vec![node("Tile", &["x", "reps"], &["y"])],
        vec![vi_dims("x", 1, &[1]), vi_dims("reps", 7, &[1])],
        &["y"],
    );
    refuses_then_recovers(
        m,
        vec![
            ("x", t_f32(&[1], vec![1.0])),
            ("reps", t_i64(&[1], vec![BIG])),
        ],
        vec![
            ("x", t_f32(&[1], vec![1.0])),
            ("reps", t_i64(&[1], vec![1024])),
        ],
        "Tile",
    );
}

#[test]
fn range_over_the_budget_is_refused() {
    let m = model(
        vec![node("Range", &["start", "limit", "delta"], &["y"])],
        vec![
            vi_dims("start", 1, &[]),
            vi_dims("limit", 1, &[]),
            vi_dims("delta", 1, &[]),
        ],
        &["y"],
    );
    let scalars = |limit: f32| {
        vec![
            ("start", t_f32(&[], vec![0.0])),
            ("limit", t_f32(&[], vec![limit])),
            ("delta", t_f32(&[], vec![1.0])),
        ]
    };
    refuses_then_recovers(m, scalars(BIG as f32), scalars(1024.0), "Range");
}

#[test]
fn gather_over_the_budget_is_refused() {
    // 4096 rows of 4096 f32s gathered from a 2-row table: 64 MiB out of 32 KiB in.
    let m = model(
        vec![node("Gather", &["data", "idx"], &["y"])],
        vec![vi_dims("data", 1, &[2, 4096]), vi_dims("idx", 7, &[4096])],
        &["y"],
    );
    let data = || t_f32(&[2, 4096], vec![0.5; 2 * 4096]);
    refuses_then_recovers(
        m,
        vec![("data", data()), ("idx", t_i64(&[4096], vec![1; 4096]))],
        vec![("data", data()), ("idx", t_i64(&[4], vec![1; 4]))],
        "Gather",
    );
}

/// Two 10 MiB values alive at once under a 16 MiB budget: each fits alone, the second does not
/// fit beside the first.
#[test]
fn values_alive_at_once_count_together() {
    let m = model(
        vec![
            node("ConstantOfShape", &["shape"], &["a"]),
            node("ConstantOfShape", &["shape"], &["b"]),
        ],
        vec![vi_dims("shape", 7, &[1])],
        &["a", "b"],
    );
    let s = Session::with_options(m, budget(16 * MIB)).expect("load");
    let ten_mib = vec![("shape", t_i64(&[1], vec![10 << 18]))];
    let err = s
        .run(feeds(ten_mib))
        .expect_err("20 MiB alive under 16 MiB");
    assert_over_budget(err, "ConstantOfShape");
    assert_eq!(s.budget_used(), Some(0));
    let five_mib = vec![("shape", t_i64(&[1], vec![5 << 18]))];
    let out = s.run(feeds(five_mib)).expect("10 MiB alive under 16 MiB");
    assert_eq!(out.len(), 2);
}

/// Runs at once, on one session and on two, some refused and some not: when all are done,
/// each session's count is back to what its load left (no weights here: 0).
#[test]
fn runs_at_once_leave_the_count_balanced() {
    let m = || {
        model(
            vec![
                node("ConstantOfShape", &["shape"], &["a"]),
                node("ConstantOfShape", &["shape"], &["b"]),
            ],
            vec![vi_dims("shape", 7, &[1])],
            &["a", "b"],
        )
    };
    let one = Session::with_options(m(), budget(16 * MIB)).expect("load");
    let two = Session::with_options(m(), budget(16 * MIB)).expect("load");
    let (mut ok, mut refused) = (0, 0);
    std::thread::scope(|scope| {
        let runs: Vec<_> = (0..8)
            .map(|t| {
                let s = if t % 4 == 3 { &two } else { &one };
                scope.spawn(move || {
                    (0..20)
                        .map(|i| {
                            // 2 x 4 MiB or 2 x 10 MiB: the first fit two at once, the second not one.
                            let n = if (t + i) % 3 == 0 { 10 << 18 } else { 4 << 18 };
                            s.run(feeds(vec![("shape", t_i64(&[1], vec![n]))])).is_ok()
                        })
                        .collect::<Vec<bool>>()
                })
            })
            .collect();
        for r in runs {
            for done in r.join().expect("no panic") {
                if done { ok += 1 } else { refused += 1 }
            }
        }
    });
    assert!(ok > 0 && refused > 0, "ok {ok}, refused {refused}");
    assert_eq!(one.budget_used(), Some(0));
    assert_eq!(two.budget_used(), Some(0));
}

/// `None` turns the budget off: the per-tensor cap is the only limit.
#[test]
fn no_budget_runs_what_a_budget_refuses() {
    let m = model(
        vec![node("ConstantOfShape", &["shape"], &["y"])],
        vec![vi_dims("shape", 7, &[1])],
        &["y"],
    );
    let s =
        Session::with_options(m, SessionOptions::default().max_session_bytes(None)).expect("load");
    assert_eq!(s.budget_used(), None);
    let out = s
        .run(feeds(vec![("shape", t_i64(&[1], vec![BIG]))]))
        .expect("64 MiB without a budget");
    assert_eq!(out[0].1.len(), BIG as usize);
}

/// The weights count from load: beside a 1 MiB initializer, a 2.5 MiB budget has room for a
/// 1 MiB value, not a 2 MiB one.
#[test]
fn the_weights_count_against_the_runs() {
    let w = t_f32(&[1, 1 << 18], vec![1.0; 1 << 18]);
    let mut m = model(
        vec![node("Expand", &["w", "shape"], &["y"])],
        vec![vi_dims("shape", 7, &[2])],
        &["y"],
    );
    m.graph.as_mut().expect("graph").initializer = vec![w.to_proto("w")];
    let s = Session::with_options(m, budget(5 * MIB / 2)).expect("load");
    assert_eq!(s.budget_used(), Some(1 << 20));
    let err = s
        .run(feeds(vec![("shape", t_i64(&[2], vec![2, 1 << 18]))]))
        .expect_err("1 MiB of weights + 2 MiB out under 2.5 MiB");
    assert_eq!(assert_over_budget(err, "Expand"), 5 * MIB / 2);
    s.run(feeds(vec![("shape", t_i64(&[2], vec![1, 1 << 18]))]))
        .expect("1 MiB of weights + 1 MiB out");
}

/// The packed forms a load builds count too: a load whose weights fit but whose weights and
/// packed forms together do not is an error, not a session over its budget. The int8 packing
/// is built on every arch (the f32 one on aarch64 only), and `w`'s second reader also takes a
/// feed, so no fold can stand in for the packed copy: the session keeps `w` beside the first
/// MatMulInteger's packing of it, and nothing optional is left for a tight budget to skip.
#[test]
fn packed_forms_count_at_load() {
    let k = 256;
    let w = t_i8(&[k, k], vec![1; k * k]);
    let mut m = model(
        vec![
            node("MatMulInteger", &["x", "w"], &["y"]),
            node("MatMulInteger", &["w", "v"], &["z"]),
        ],
        vec![vi_dims("x", 3, &[1, k]), vi_dims("v", 3, &[k, 1])],
        &["y", "z"],
    );
    m.graph.as_mut().expect("graph").initializer = vec![w.to_proto("w")];
    let w_bytes = (k * k) as u64;
    let s = Session::with_options(m.clone(), budget(64 * MIB)).expect("load");
    assert_eq!(
        s.prepacked_weights(),
        (1, 1),
        "one packing, w held beside it"
    );
    let held = s.budget_used().expect("a budget") as u64;
    assert!(
        held > 2 * w_bytes,
        "w and its packed copy both count: {held} <= 2 x {w_bytes}"
    );
    let err = Session::with_options(m, budget(held - 1)).expect_err("packed form over budget");
    assert_over_budget(err, "the weights and their packed forms");
}

/// `packed_forms_count_at_load` for MatMul's f32 packing, as `w`'s second reader takes a feed
/// so nothing folds. Only aarch64 packs f32 weights (`Sgemm`); elsewhere the session holds no
/// f32 packing, says so, and `w` alone is held, so there is no refusal to check.
#[test]
fn f32_packed_forms_count_at_load() {
    let k = 256;
    let w = t_f32(&[k, k], vec![0.5; k * k]);
    let mut m = model(
        vec![
            node("MatMul", &["x", "w"], &["y"]),
            node("MatMul", &["w", "v"], &["z"]),
        ],
        vec![vi_dims("x", 1, &[1, k]), vi_dims("v", 1, &[k, 1])],
        &["y", "z"],
    );
    m.graph.as_mut().expect("graph").initializer = vec![w.to_proto("w")];
    let w_bytes = (k * k * 4) as u64;
    let s = Session::with_options(m.clone(), budget(64 * MIB)).expect("load");
    let held = s.budget_used().expect("a budget") as u64;
    if !cfg!(target_arch = "aarch64") {
        // Only aarch64 builds f32 packings; elsewhere w alone is held.
        assert_eq!(s.prepacked_f32_weights(), (0, 0));
        assert_eq!(held, w_bytes, "w alone is held");
        return;
    }
    assert_eq!(
        s.prepacked_f32_weights(),
        (1, 1),
        "one packing, w held beside it"
    );
    assert!(
        held >= 2 * w_bytes,
        "w and its packed copy both count: {held} < 2 x {w_bytes}"
    );
    let err = Session::with_options(m, budget(held - 1)).expect_err("packed form over budget");
    assert_over_budget(err, "the weights and their packed forms");
}

/// A ~30-byte sparse initializer: dense shape [1 << 30] of F32 (4 GiB, just within
/// the per-tensor cap) with no values and no indices.
fn huge_sparse(name: &str) -> SparseTensorProto {
    let empty = |name: &str, data_type: i32| TensorProto {
        name: name.to_string(),
        dims: vec![0],
        data_type,
        ..Default::default()
    };
    SparseTensorProto {
        values: Some(empty(name, 1)),
        indices: Some(empty("", 7)),
        dims: vec![1 << 30],
    }
}

fn sparse_model(copies: usize) -> ModelProto {
    let mut m = model(
        vec![node("Add", &["x", "s0"], &["y"])],
        vec![vi_dims("x", 1, &[1])],
        &["y"],
    );
    m.graph.as_mut().expect("graph").sparse_initializer =
        (0..copies).map(|i| huge_sparse(&format!("s{i}"))).collect();
    m
}

/// Set by `huge_sparse_initializer_fails_at_load` for the child it spawns: how many copies of
/// the sparse initializer, and the budget (empty: the default).
const SPARSE_CHILD_ENV: &str = "TURBONNX_BUDGET_SPARSE_CHILD";

/// The child half: loads the model and prints the error and its peak RSS.
#[test]
#[ignore = "spawned by huge_sparse_initializer_fails_at_load"]
fn huge_sparse_child() {
    let Ok(spec) = std::env::var(SPARSE_CHILD_ENV) else {
        return;
    };
    let (copies, limit) = spec.split_once(',').expect("copies,budget");
    let mut opts = SessionOptions::default();
    if !limit.is_empty() {
        opts = opts.max_session_bytes(Some(limit.parse().expect("bytes")));
    }
    let got = Session::with_options(sparse_model(copies.parse().expect("copies")), opts);
    println!("LOAD_OK={}", got.is_ok());
    if let Err(e) = got {
        println!("LOAD_ERR={e:?}");
    }
    common::print_peak_rss();
}

fn sparse_child(copies: usize, budget: Option<u64>) -> (String, Option<u64>) {
    let spec = format!(
        "{copies},{}",
        budget.map_or(String::new(), |b| b.to_string())
    );
    let out = Command::new(std::env::current_exe().expect("test binary path"))
        .args(["--exact", "huge_sparse_child", "--ignored", "--nocapture"])
        .env(SPARSE_CHILD_ENV, spec)
        .env_remove("TURBONNX_MAX_SESSION_BYTES")
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    assert!(out.status.success(), "child failed: {stdout}");
    let peak = common::child_peak_rss(&stdout);
    (stdout, peak)
}

fn assert_refused_small(copies: usize, budget: Option<u64>) {
    let (stdout, peak) = sparse_child(copies, budget);
    assert!(
        stdout.contains("LOAD_OK=false")
            && stdout.contains("LOAD_ERR=Budget {")
            && stdout.contains("kind: Session")
            && stdout.contains("sparse initializer 's"),
        "{copies} x 4 GiB under {budget:?}: {stdout}"
    );
    common::assert_peak_under(
        peak,
        64 * MIB,
        &format!("{copies} x 4 GiB under {budget:?}"),
    );
}

/// One such initializer under a 1 GiB budget: the load is an error naming the tensor, and the
/// process never grows past 64 MiB.
#[test]
fn huge_sparse_initializer_fails_at_load() {
    assert_refused_small(1, Some(1 << 30));
}

/// 64 of them (256 GiB, more than any host) under the default budget, the host's memory: the
/// same. Each is charged before any is decoded.
#[test]
fn huge_sparse_initializers_fail_under_the_default_budget() {
    assert_refused_small(64, None);
}

/// Set by `run_time_refusal_comes_before_the_allocation` for the child it spawns.
const RUN_CHILD_ENV: &str = "TURBONNX_BUDGET_RUN_CHILD";

/// The child half: a 1 GiB ConstantOfShape under a 16 MiB budget; prints the error and the
/// peak RSS.
#[test]
#[ignore = "spawned by run_time_refusal_comes_before_the_allocation"]
fn big_run_child() {
    if std::env::var_os(RUN_CHILD_ENV).is_none() {
        return;
    }
    // Filled with ones, so every page would be written.
    let mut fill = node("ConstantOfShape", &["shape"], &["y"]);
    fill.attribute = vec![AttributeProto {
        name: "value".to_string(),
        t: Some(t_f32(&[1], vec![1.0]).to_proto("")),
        r#type: 4,
        ..Default::default()
    }];
    let m = model(vec![fill], vec![vi_dims("shape", 7, &[1])], &["y"]);
    let s = Session::with_options(m, budget(16 * MIB)).expect("load");
    let got = s.run(feeds(vec![("shape", t_i64(&[1], vec![1 << 28]))]));
    println!("RUN_OK={}", got.is_ok());
    if let Err(e) = got {
        println!("RUN_ERR={e:?}");
    }
    common::print_peak_rss();
}

/// An op's own allocation is refused before it is made, not found over the budget after: the
/// run never grows past 64 MiB.
#[test]
fn run_time_refusal_comes_before_the_allocation() {
    let out = Command::new(std::env::current_exe().expect("test binary path"))
        .args(["--exact", "big_run_child", "--ignored", "--nocapture"])
        .env(RUN_CHILD_ENV, "1")
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success()
            && stdout.contains("RUN_OK=false")
            && stdout.contains("RUN_ERR=Budget {")
            && stdout.contains("kind: Session"),
        "{stdout}"
    );
    common::assert_peak_under(common::child_peak_rss(&stdout), 64 * MIB, "the refused run");
}

/// A constant that does not fit the budget is not folded at load: the load succeeds, and the
/// node runs (and is refused) at run time.
#[test]
fn a_fold_over_the_budget_stays_unfolded() {
    let mut m = model(
        vec![
            node("ConstantOfShape", &["shape"], &["c"]),
            node("Add", &["x", "c"], &["y"]),
        ],
        vec![vi_dims("x", 1, &[1])],
        &["y"],
    );
    m.graph.as_mut().expect("graph").initializer =
        vec![t_i64(&[1], vec![1 << 21]).to_proto("shape")];
    let s = Session::with_options(m.clone(), budget(64 * MIB)).expect("8 MiB fits");
    assert_eq!(s.opt_stats().0["const_fold"], 1);
    let s = Session::with_options(m, budget(4 * MIB)).expect("load without folding");
    assert_eq!(s.opt_stats().0["const_fold"], 0);
    assert_eq!(
        s.budget_used(),
        Some(8),
        "only the shape initializer is held"
    );
    let err = s
        .run(feeds(vec![("x", t_f32(&[1], vec![1.0]))]))
        .expect_err("8 MiB under 4 MiB");
    assert_over_budget(err, "ConstantOfShape");
}

/// A load whose folds fit but whose packed forms then go over the budget is loaded again
/// without folding, by `from_bytes` and `from_path_with_options`. Folded, the session holds two
/// 8 MiB constants, `c` and `d`, and has no room left for `w`'s int8 packing; unfolded it holds
/// neither, and a run computes `c` and `d` one after the other (each freed by its Gather), so
/// the retried session runs within the budget the folded load went over. A budget that the
/// unfolded load does not fit either is still refused.
#[test]
fn a_load_over_the_budget_after_folding_is_retried_unfolded() {
    let k = 256;
    let mut m = model(
        vec![
            node("MatMulInteger", &["x", "w"], &["y"]),
            node("ConstantOfShape", &["shape"], &["c"]),
            node("Gather", &["c", "i"], &["yc"]),
            node("ConstantOfShape", &["shape"], &["d"]),
            node("Gather", &["d", "i"], &["yd"]),
        ],
        vec![vi_dims("x", 3, &[1, k]), vi_dims("i", 7, &[1])],
        &["y", "yc", "yd"],
    );
    m.graph.as_mut().expect("graph").initializer = vec![
        t_i8(&[k, k], vec![1; k * k]).to_proto("w"),
        t_i64(&[1], vec![1 << 21]).to_proto("shape"),
    ];
    let bytes = prost::Message::encode_to_vec(&m);
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir.path().join("model.onnx");
    std::fs::write(&path, &bytes).expect("write model");
    let run = |s: &Session| {
        s.run(feeds(vec![
            ("x", t_i8(&[1, k], vec![1; k])),
            ("i", t_i64(&[1], vec![3])),
        ]))
    };

    let s = Session::from_bytes(&bytes, budget(64 * MIB)).expect("all of it fits");
    assert_eq!(s.opt_stats().0["const_fold"], 2);
    assert_eq!(s.prepacked_weights().0, 1);
    let folded = s.budget_used().expect("a budget") as u64;
    assert!(
        folded > 16 * MIB,
        "both folded constants are held: {folded}"
    );

    let tight = budget(folded - 1);
    let err = Session::with_options(m, tight.clone()).expect_err("folded, the packing is over");
    assert_over_budget(err, "the weights and their packed forms");
    let loads = [
        Session::from_bytes(&bytes, tight.clone()).expect("from_bytes, unfolded"),
        Session::from_path_with_options(&path, tight).expect("from_path, unfolded"),
    ];
    for s in loads {
        assert_eq!(s.opt_stats().0["const_fold"], 0);
        assert_eq!(s.prepacked_weights().0, 1, "w is still packed");
        let held = s.budget_used().expect("a budget") as u64;
        assert!(held < MIB, "only w, its packing and shape are held: {held}");
        let out = run(&s).expect("one 8 MiB constant at a time fits");
        assert_eq!(out.len(), 3);
    }

    // c alone at run time is over 4 MiB: the run is refused naming the op.
    let s = Session::from_bytes(&bytes, budget(4 * MIB)).expect("folding skipped");
    assert_eq!(s.opt_stats().0["const_fold"], 0);
    assert_over_budget(run(&s).expect_err("8 MiB under 4 MiB"), "ConstantOfShape");

    let err = Session::from_bytes(&bytes, budget(MIB / 16)).expect_err("fits neither way");
    assert_over_budget(err, "initializer");
}

/// A Winograd-held weight's U is charged at load, so a budget the weights fit but U does not
/// is refused naming the weight (aarch64 only: elsewhere no conv takes Winograd).
#[cfg(target_arch = "aarch64")]
#[test]
fn winograd_form_is_charged_at_load() {
    let (c, side) = (64usize, 16usize);
    let w = t_f32(&[c, c, 3, 3], vec![0.01; c * c * 9]);
    let ints = |name: &str, v: &[i64]| AttributeProto {
        name: name.to_string(),
        ints: v.to_vec(),
        r#type: 7,
        ..Default::default()
    };
    let mut conv = node("Conv", &["x", "w"], &["y"]);
    conv.attribute = vec![ints("pads", &[1, 1, 1, 1]), ints("kernel_shape", &[3, 3])];
    let mut m = model(
        vec![conv],
        vec![vi_dims("x", 1, &[1, c, side, side])],
        &["y"],
    );
    let g = m.graph.as_mut().expect("graph");
    g.initializer = vec![w.to_proto("w")];
    g.output = vec![vi_dims("y", 1, &[1, c, side, side])];
    let w_bytes = (c * c * 9 * 4) as u64;
    let fast = SessionOptions::default().prefer_speed(true);
    let s = Session::with_options(m.clone(), fast.clone().max_session_bytes(Some(4 * w_bytes)))
        .expect("W and U fit");
    assert_eq!(s.prepacked_winograd_weights().0, 1, "the conv holds U");
    let err = Session::with_options(m, fast.max_session_bytes(Some(w_bytes + w_bytes / 2)))
        .expect_err("U grows W by 7/9");
    assert_over_budget(err, "Winograd form of weight 'w'");
}
