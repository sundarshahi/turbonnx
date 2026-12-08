//! The session's activation arena: buffers over 8 MiB freed in a run are reused by later
//! allocations in it and in later runs, the outputs keep their bits, no reused block is read
//! before it is written, and what the arena keeps is capped and freed by `trim`.
//!
//! The arena's cap is read once per process (`TURBONNX_ARENA_BYTES`), so the runs with no
//! arena or a small cap happen in a child process: this test binary run again on the ignored
//! `arena_child`.
#![cfg(unix)]

use std::process::Command;
use std::sync::Mutex;

use ndarray::{ArrayD, IxDyn};
use turbonnx_onnx::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, ValueInfoProto,
};
use turbonnx_onnx::ops::{ARENA_BYTES_ENV, set_arena_poison};
use turbonnx_onnx::{Session, Tensor};

/// `set_arena_poison` is process-wide.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Set by a parent test in the child it spawns: where the child writes its outputs.
const CHILD_OUT: &str = "TURBONNX_ARENA_CHILD_OUT";

/// One activation of the model, `[1, 16, 384, 384]` f32: 9.4 MiB, over the arena's 8 MiB floor.
const SHAPE: [usize; 4] = [1, 16, 384, 384];
const MIB: usize = 1 << 20;

fn ints(name: &str, v: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: 7,
        ints: v.to_vec(),
        ..Default::default()
    }
}

fn node(op: &str, inputs: &[&str], outputs: &[&str], attribute: Vec<AttributeProto>) -> NodeProto {
    NodeProto {
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        op_type: op.to_string(),
        attribute,
        ..Default::default()
    }
}

/// Deterministic values in `[-1, 1)`.
fn f32s(shape: &[usize], seed: u64) -> Tensor {
    let mut s = seed;
    let v = (0..shape.iter().product())
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect();
    Tensor::F32(ArrayD::from_shape_vec(IxDyn(shape), v).expect("shape"))
}

/// x -> Conv 3x3 (pad 1) -> c -> Transpose `[0, 1, 3, 2]` -> t -> Conv 3x3 -> d, and
/// Concat(d, x) on axis 1 -> y `[1, 32, 384, 384]`. Each run asks the arena for c, t, d and y;
/// c is free (last read by the Transpose) by the time d is made, and t and d are free at the end.
fn session() -> Session {
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let conv = || vec![ints("kernel_shape", &[3, 3]), ints("pads", &[1, 1, 1, 1])];
    let graph = GraphProto {
        node: vec![
            node("Conv", &["x", "w1", "b1"], &["c"], conv()),
            node(
                "Transpose",
                &["c"],
                &["t"],
                vec![ints("perm", &[0, 1, 3, 2])],
            ),
            node("Conv", &["t", "w2", "b2"], &["d"], conv()),
            node("Concat", &["d", "x"], &["y"], vec![ints("axis", &[1])]),
        ],
        input: vec![vi("x")],
        output: vec![vi("y")],
        initializer: vec![
            f32s(&[16, 16, 3, 3], 3).to_proto("w1"),
            f32s(&[16], 4).to_proto("b1"),
            f32s(&[16, 16, 3, 3], 5).to_proto("w2"),
            f32s(&[16], 6).to_proto("b2"),
        ],
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(graph),
        ..Default::default()
    };
    Session::new(model).expect("valid model")
}

fn run_bytes(session: &Session) -> Vec<u8> {
    let out = session
        .run(vec![("x".to_string(), f32s(&SHAPE, 1))])
        .expect("run");
    out.iter()
        .flat_map(|(name, t)| t.to_pb_bytes(name))
        .collect()
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
}

/// Three runs of the model; writes the last one's outputs to `CHILD_OUT` and prints the
/// arena's counters. A no-op unless a parent set `CHILD_OUT`.
#[test]
#[ignore = "spawned by the tests below"]
fn arena_child() {
    let Some(path) = std::env::var_os(CHILD_OUT) else {
        return;
    };
    let s = session();
    let mut bytes = Vec::new();
    for _ in 0..3 {
        bytes = run_bytes(&s);
    }
    std::fs::write(path, bytes).expect("write outputs");
    let st = s.arena_stats().unwrap_or_default();
    println!("HELD={}", st.held);
    println!("OVER_CAP={}", st.over_cap);
    println!("REUSED={}", st.reused);
}

/// The child's outputs and its counters (held bytes, blocks over the cap, reuses), with the
/// arena cap `cap` (`"0"`: no arena).
fn child(cap: &str) -> (Vec<u8>, usize, u64, u64) {
    let path = std::env::temp_dir().join(format!("turbonnx-arena-{}-{cap}", std::process::id()));
    let out = Command::new(std::env::current_exe().expect("test binary path"))
        .args(["--exact", "arena_child", "--ignored", "--nocapture"])
        .env(CHILD_OUT, &path)
        .env(ARENA_BYTES_ENV, cap)
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "child failed: {stdout}");
    let field = |key: &str| -> u64 {
        stdout
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .unwrap_or_else(|| panic!("no {key} in {stdout}"))
            .trim()
            .parse()
            .expect("integer")
    };
    let bytes = std::fs::read(&path).expect("child outputs");
    let _ = std::fs::remove_file(&path);
    (
        bytes,
        field("HELD=") as usize,
        field("OVER_CAP="),
        field("REUSED="),
    )
}

/// Run 1 makes c, t and y and reuses c's block for d. Every later run takes c, t and d from
/// the blocks the run before freed (the same sizes in the same order), so it makes only y,
/// which the caller keeps.
#[test]
fn arena_reuses_buffers() {
    let _serial = serial();
    let s = session();
    run_bytes(&s);
    let one = s.arena_stats().expect("an arena after a run");
    println!("run 1: {one:?}");
    assert_eq!((one.fresh, one.reused), (3, 1), "run 1");
    for run in 2..=4 {
        let before = s.arena_stats().expect("arena");
        run_bytes(&s);
        let now = s.arena_stats().expect("arena");
        println!("run {run}: {now:?}");
        assert_eq!(
            now.fresh - before.fresh,
            1,
            "run {run} makes only the output"
        );
        assert_eq!(now.reused - before.reused, 3, "run {run} reuses c, t and d");
    }
}

/// The same bytes with the arena as with none (a child with a cap of 0), on every run, from a
/// plain thread and inside pools of 1, 8 and 3 threads.
#[test]
fn arena_outputs_byte_identical() {
    let _serial = serial();
    let (want, held, _, reused) = child("0");
    assert_eq!((held, reused), (0, 0), "a cap of 0 keeps nothing");
    let s = session();
    for run in 0..3 {
        assert!(run_bytes(&s) == want, "run {run} differs");
    }
    for threads in [1, 8, 3] {
        let got = pool(threads).install(|| run_bytes(&s));
        assert!(got == want, "outputs differ at {threads} threads");
    }
    assert!(
        s.arena_stats().expect("arena").reused > 0,
        "the arena was used"
    );
    // Four callers on the one session at once: each run has an arena of its own.
    std::thread::scope(|scope| {
        let callers: Vec<_> = (0..4)
            .map(|k| {
                let (s, want) = (&s, &want);
                scope.spawn(move || {
                    for run in 0..3 {
                        assert!(run_bytes(s) == *want, "caller {k} run {run} differs");
                    }
                })
            })
            .collect();
        for c in callers {
            c.join().expect("caller");
        }
    });
}

/// Every block given to the arena is filled with NaN first: a kernel that read a reused block
/// before writing it would change the outputs.
#[test]
fn arena_stale_data_never_read() {
    let _serial = serial();
    let (want, ..) = child("0");
    set_arena_poison(true);
    let s = session();
    let got: Vec<Vec<u8>> = (0..3).map(|_| run_bytes(&s)).collect();
    let threaded = pool(3).install(|| run_bytes(&s));
    set_arena_poison(false);
    for (run, g) in got.iter().enumerate() {
        assert!(*g == want, "run {run} read a poisoned block");
    }
    assert!(threaded == want, "a run on 3 threads read a poisoned block");
    assert!(
        s.arena_stats().expect("arena").reused >= 9,
        "blocks were reused"
    );
}

/// With a 12 MiB cap the arena keeps one 9.4 MiB block and frees the next it is given, with
/// the same outputs. `trim` frees what the session holds; the next run starts afresh.
#[test]
fn arena_capped_and_trim_releases() {
    let _serial = serial();
    let (want, ..) = child("0");
    let (got, held, over_cap, _) = child(&(12 * MIB).to_string());
    assert!(got == want, "a capped arena changed the outputs");
    assert!(held <= 12 * MIB, "held {held} B over the 12 MiB cap");
    assert!(held > 0, "the capped arena kept a block");
    assert!(over_cap > 0, "no block met the cap");

    let s = session();
    run_bytes(&s);
    let st = s.arena_stats().expect("an arena after a run");
    assert!(
        st.held >= 2 * 9 * MIB,
        "t and d are kept: held {} B",
        st.held
    );
    s.trim();
    assert!(s.arena_stats().is_none(), "trim frees the arena");
    assert!(run_bytes(&s) == want, "a run after trim");
    let st = s.arena_stats().expect("a new arena");
    assert_eq!(
        (st.fresh, st.reused),
        (3, 1),
        "the run after trim starts afresh"
    );
}

/// Every fixture model (`TURBONNX_FIXTURES`): runs 2 and 3 reuse run 1's blocks, filled with
/// NaN when given back, and give run 1's bytes.
#[test]
#[ignore = "needs TURBONNX_FIXTURES"]
fn arena_real_models_repeat_runs_identical() {
    let _serial = serial();
    let dir = std::env::var_os("TURBONNX_FIXTURES").expect("TURBONNX_FIXTURES is unset");
    let mut models: Vec<_> = std::fs::read_dir(dir)
        .expect("fixtures dir")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.join("model.onnx").exists())
        .collect();
    models.sort();
    assert!(!models.is_empty(), "no fixture models");
    for m in models {
        let s = Session::from_path(&m.join("model.onnx")).expect("load");
        let feeds: Vec<(String, Tensor)> = s
            .input_names()
            .into_iter()
            .enumerate()
            .map(|(i, n)| {
                let pb = m.join(format!("test_data_set_0/input_{i}.pb"));
                let bytes = std::fs::read(pb).expect("input");
                (
                    n.to_string(),
                    Tensor::from_pb_bytes(&bytes).expect("tensor"),
                )
            })
            .collect();
        let run = || -> Vec<u8> {
            let out = s.run(feeds.clone()).expect("run");
            out.iter().flat_map(|(n, t)| t.to_pb_bytes(n)).collect()
        };
        let first = run();
        set_arena_poison(true);
        let later = [run(), run()];
        set_arena_poison(false);
        let st = s.arena_stats().unwrap_or_default();
        println!("{}: {st:?}", m.display());
        for (k, l) in later.iter().enumerate() {
            assert!(
                *l == first,
                "{} run {} differs from run 1",
                m.display(),
                k + 2
            );
        }
    }
}

/// x `[1, 2400, 1024]` (9.4 MiB) -> Relu (in place in the caller's x) -> r -> Cast to float -> c
/// -> LayerNormalization -> y. The copy Cast makes and LayerNormalization's output come from the
/// arena too: a site that allocated around it would need new memory while the arena holds
/// blocks it could have used (stt_int8 was +41 MiB before they did).
#[test]
fn arena_serves_cast_and_layer_norm() {
    let _serial = serial();
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let to_float = AttributeProto {
        name: "to".to_string(),
        r#type: 2,
        i: 1,
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![
            node("Relu", &["x"], &["r"], vec![]),
            node("Cast", &["r"], &["c"], vec![to_float]),
            node("LayerNormalization", &["c", "s"], &["y"], vec![]),
        ],
        input: vec![vi("x")],
        output: vec![vi("y")],
        initializer: vec![f32s(&[1024], 9).to_proto("s")],
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(graph),
        ..Default::default()
    };
    let s = Session::new(model).expect("valid model");
    let run = || -> Vec<u8> {
        let out = s
            .run(vec![("x".to_string(), f32s(&[1, 2400, 1024], 8))])
            .expect("run");
        out.iter().flat_map(|(n, t)| t.to_pb_bytes(n)).collect()
    };
    // Run 1: c and y are new; c's block is free once y is made.
    let want = run();
    let one = s.arena_stats().expect("arena");
    assert_eq!(
        (one.fresh, one.reused, one.kept),
        (2, 0, 1),
        "run 1: {one:?}"
    );
    // Run 2: c takes its block from run 1; y, which the caller keeps, is new.
    assert!(run() == want, "run 2 differs");
    let two = s.arena_stats().expect("arena");
    assert_eq!(
        (two.fresh - one.fresh, two.reused - one.reused),
        (1, 1),
        "run 2: {two:?}"
    );
}
