//! The session's activation arena: buffers over 8 MiB freed in a run that replays the last
//! one are reused by later allocations, the outputs keep their bits, no reused block is read
//! before it is written, what the arena keeps is capped and freed by `trim`, a kernel that
//! allocates around the arena never costs memory over plain allocation, and
//! `TURBONNX_ARENA_BYTES=0` makes no arena call at all.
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
use turbonnx_onnx::ops::{ARENA_BYTES_ENV, arena_calls, set_arena_poison};
use turbonnx_onnx::{Session, Tensor};

/// `set_arena_poison` is process-wide.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Set by a parent test in the child it spawns: where the child writes its outputs.
const CHILD_OUT: &str = "TURBONNX_ARENA_CHILD_OUT";
/// Set with `CHILD_OUT`: the child's model, `conv` (`session`) or `tile` (`tile_session`).
const CHILD_MODEL: &str = "TURBONNX_ARENA_CHILD_MODEL";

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

/// x `[1, 6, 1024, 1024]` (24 MiB) -> Transpose -> a -> Transpose -> b -> Tile (repeats all 1:
/// a copy made around the arena, with ndarray's own constructor) -> f -> Transpose -> g ->
/// Transpose -> y.
fn tile_session() -> Session {
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let perm = || vec![ints("perm", &[0, 1, 3, 2])];
    let repeats =
        Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[4]), vec![1, 1, 1, 1]).expect("shape"));
    let graph = GraphProto {
        node: vec![
            node("Transpose", &["x"], &["a"], perm()),
            node("Transpose", &["a"], &["b"], perm()),
            node("Tile", &["b", "r"], &["f"], vec![]),
            node("Transpose", &["f"], &["g"], perm()),
            node("Transpose", &["g"], &["y"], perm()),
        ],
        input: vec![vi("x")],
        output: vec![vi("y")],
        initializer: vec![repeats.to_proto("r")],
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

const TILE_SHAPE: [usize; 4] = [1, 6, 1024, 1024];

/// Peak resident bytes of this process so far.
fn max_rss() -> u64 {
    // SAFETY: getrusage only writes the plain-integer struct handed to it.
    let mut u: libc::rusage = unsafe { std::mem::zeroed() };
    unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut u) };
    let v = u64::try_from(u.ru_maxrss).unwrap_or(0);
    if cfg!(target_os = "macos") {
        v
    } else {
        v * 1024
    }
}

/// Six runs of the `CHILD_MODEL` model; writes the last one's outputs to `CHILD_OUT` and prints
/// the arena's counters, the arena calls and the peak RSS. A no-op unless a parent set
/// `CHILD_OUT`.
#[test]
#[ignore = "spawned by the tests below"]
fn arena_child() {
    let Some(path) = std::env::var_os(CHILD_OUT) else {
        return;
    };
    let tile = std::env::var(CHILD_MODEL).is_ok_and(|m| m == "tile");
    let s = if tile { tile_session() } else { session() };
    let feed = if tile {
        f32s(&TILE_SHAPE, 2)
    } else {
        f32s(&SHAPE, 1)
    };
    let mut out = Vec::new();
    for _ in 0..6 {
        drop(out);
        out = s.run(vec![("x".to_string(), feed.clone())]).expect("run");
    }
    // Read before the outputs are serialised, which allocates on its own.
    let rss = max_rss();
    let bytes: Vec<u8> = out.iter().flat_map(|(n, t)| t.to_pb_bytes(n)).collect();
    std::fs::write(path, bytes).expect("write outputs");
    let st = s.arena_stats().unwrap_or_default();
    println!("HELD={}", st.held);
    println!("OVER_CAP={}", st.over_cap);
    println!("REUSED={}", st.reused);
    println!("FOREIGN={}", st.foreign);
    println!("CALLS={}", arena_calls());
    println!("MAXRSS={rss}");
}

/// What a child reported.
struct Child {
    bytes: Vec<u8>,
    held: usize,
    over_cap: u64,
    reused: u64,
    foreign: u64,
    calls: u64,
    max_rss: u64,
}

/// Runs `arena_child` on `model` with the arena cap `cap` (`"0"`: no arena).
fn child(model: &str, cap: &str) -> Child {
    let path = std::env::temp_dir().join(format!(
        "turbonnx-arena-{}-{model}-{cap}",
        std::process::id()
    ));
    let out = Command::new(std::env::current_exe().expect("test binary path"))
        .args(["--exact", "arena_child", "--ignored", "--nocapture"])
        .env(CHILD_OUT, &path)
        .env(CHILD_MODEL, model)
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
    Child {
        bytes,
        held: field("HELD=") as usize,
        over_cap: field("OVER_CAP="),
        reused: field("REUSED="),
        foreign: field("FOREIGN="),
        calls: field("CALLS="),
        max_rss: field("MAXRSS="),
    }
}

/// (made, reused) by the run `f` does.
fn delta(s: &Session, f: impl FnOnce()) -> (u64, u64) {
    let before = s.arena_stats().unwrap_or_default();
    f();
    let now = s.arena_stats().unwrap_or_default();
    (now.fresh - before.fresh, now.reused - before.reused)
}

/// Run 1 has no plan, so it keeps nothing: c, t, d and y are all new, as with plain
/// allocation. Run 2 replays it: c and t are new, d takes c's block. From run 3 on, c and t
/// take run 2's t and d, d takes c's: only y, which the caller keeps, is new.
#[test]
fn arena_reuses_buffers() {
    let _serial = serial();
    let s = session();
    assert_eq!(delta(&s, || drop(run_bytes(&s))), (4, 0), "run 1");
    assert_eq!(
        s.arena_stats().expect("arena").kept,
        0,
        "run 1 keeps nothing"
    );
    assert_eq!(delta(&s, || drop(run_bytes(&s))), (3, 1), "run 2");
    for run in 3..=5 {
        assert_eq!(delta(&s, || drop(run_bytes(&s))), (1, 3), "run {run}");
    }
}

/// The same bytes with the arena as with none (a child with a cap of 0, which makes no arena
/// call at all), on every run, from a plain thread and inside pools of 1, 8 and 3 threads, and
/// from 4 callers at once.
#[test]
fn arena_outputs_byte_identical() {
    let _serial = serial();
    let off = child("conv", "0");
    assert_eq!(
        (off.held, off.reused, off.calls),
        (0, 0, 0),
        "a cap of 0 is no arena"
    );
    let on = child("conv", &DEFAULT_CAP.to_string());
    assert!(
        on.calls > 0 && on.reused > 0,
        "the default cap uses the arena"
    );
    assert!(on.bytes == off.bytes, "the child with an arena differs");
    let want = off.bytes;
    let s = session();
    for run in 0..4 {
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

const DEFAULT_CAP: usize = turbonnx_onnx::ops::DEFAULT_ARENA_CAP;

/// Every block given to the arena is filled with NaN first: a kernel that read a reused block
/// before writing it would change the outputs.
#[test]
fn arena_stale_data_never_read() {
    let _serial = serial();
    let want = child("conv", "0").bytes;
    set_arena_poison(true);
    let s = session();
    let got: Vec<Vec<u8>> = (0..4).map(|_| run_bytes(&s)).collect();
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
    let want = child("conv", "0").bytes;
    let capped = child("conv", &(12 * MIB).to_string());
    assert!(capped.bytes == want, "a capped arena changed the outputs");
    assert!(
        capped.held <= 12 * MIB,
        "held {} B over the 12 MiB cap",
        capped.held
    );
    assert!(capped.held > 0, "the capped arena kept a block");
    assert!(capped.over_cap > 0, "no block met the cap");

    let s = session();
    run_bytes(&s);
    run_bytes(&s);
    let st = s.arena_stats().expect("an arena after a run");
    assert!(
        st.held >= 2 * 9 * MIB,
        "t and d are kept: held {} B",
        st.held
    );
    s.trim();
    assert!(s.arena_stats().is_none(), "trim frees the arena");
    assert_eq!(
        delta(&s, || assert!(run_bytes(&s) == want, "a run after trim")),
        (4, 0),
        "the run after trim starts afresh"
    );
}

/// A kernel that allocates around the arena (Tile here) never costs memory over plain
/// allocation: the peak RSS of six runs with the arena is at most that of six runs without
/// one (plus 4 MiB of noise; one block is 24 MiB). The Tile output is counted as foreign, and
/// from run 3 the arena frees a held block before Tile runs, so Tile's own allocation reuses it
/// through libmalloc instead of taking a new region (a block held across it measured +24 MiB).
#[test]
fn arena_foreign_output_never_costs_memory() {
    let _serial = serial();
    let off = child("tile", "0");
    let on = child("tile", &DEFAULT_CAP.to_string());
    println!(
        "max RSS: no arena {:.1} MiB, arena {:.1} MiB; foreign {}",
        off.max_rss as f64 / MIB as f64,
        on.max_rss as f64 / MIB as f64,
        on.foreign
    );
    assert!(on.bytes == off.bytes, "the arena changed the outputs");
    assert!(on.foreign >= 6, "the Tile output is foreign in every run");
    assert!(
        on.max_rss <= off.max_rss + 4 * MIB as u64,
        "arena peak {} B over no-arena {} B",
        on.max_rss,
        off.max_rss
    );
}

/// A foreign output frees the smallest held block at least as large. Runs 1 and 2 of the Tile
/// model: run 2 keeps a's block when b is made, and frees it before Tile runs (planned from
/// run 1's foreign output).
#[test]
fn arena_foreign_output_evicts_a_block() {
    let _serial = serial();
    let s = tile_session();
    let run = || {
        drop(
            s.run(vec![("x".to_string(), f32s(&TILE_SHAPE, 2))])
                .expect("run"),
        )
    };
    run();
    let one = s.arena_stats().expect("arena");
    assert_eq!(
        (one.foreign, one.kept, one.evicted),
        (1, 0, 0),
        "run 1: {one:?}"
    );
    run();
    let two = s.arena_stats().expect("arena");
    assert_eq!(two.foreign, 2, "run 2: {two:?}");
    assert!(two.kept >= 1, "run 2 keeps a's block: {two:?}");
    assert!(
        two.evicted >= 1,
        "Tile's output evicts a held block: {two:?}"
    );
}

/// Every fixture model (`TURBONNX_FIXTURES`): runs 2 to 4 reuse blocks, filled with NaN when
/// given back, and give run 1's bytes; no large output is made around the arena.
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
        let later = [run(), run(), run()];
        set_arena_poison(false);
        let st = s.arena_stats().unwrap_or_default();
        println!("{}: {st:?}", m.display());
        assert_eq!(
            st.foreign,
            0,
            "{}: a kernel allocated around the arena",
            m.display()
        );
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
    // Run 1 keeps nothing; run 2 keeps c's block once y is made; run 3 takes it for c, and only
    // y, which the caller keeps, is new. Nothing is made around the arena.
    let want = run();
    assert_eq!(
        delta(&s, || assert!(run() == want, "run 2 differs")),
        (2, 0),
        "run 2"
    );
    assert_eq!(
        delta(&s, || assert!(run() == want, "run 3 differs")),
        (1, 1),
        "run 3"
    );
    let st = s.arena_stats().expect("arena");
    assert_eq!(
        st.foreign, 0,
        "a large output made around the arena: {st:?}"
    );
}
