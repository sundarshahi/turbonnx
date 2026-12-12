//! The session's activation slots (G1 spec G-R6): buffers of 64 KiB and more live in slots
//! that a key's first run learns, its end plans and later runs replay; the outputs keep their
//! bits under a new input shape, a data-dependent size, a failed run, concurrent runs and
//! `trim`; no reused block is read before it is written; what the slots hold is capped and freed
//! by `trim`; a kernel that allocates around them costs at most one block and only in the first
//! run; and `TURBONNX_ARENA_BYTES=0` makes no slot call at all.
//!
//! The cap is read once per process (`TURBONNX_ARENA_BYTES`), so the runs with no slots or a
//! small cap happen in a child process: this test binary run again on the ignored
//! `arena_child`.
#![cfg(unix)]

mod common;

use std::path::Path;
use std::process::Command;
use std::sync::Mutex;

use ndarray::{ArrayD, IxDyn};
use turbonnx_onnx::__private::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto,
    ValueInfoProto,
};
use turbonnx_onnx::__private::ops::{ARENA_BYTES_ENV, arena_calls, set_arena_poison};
use turbonnx_onnx::{Session, Tensor};

/// `set_arena_poison` is process-wide.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Set by a parent test in the child it spawns: where the child writes its outputs.
const CHILD_OUT: &str = "TURBONNX_ARENA_CHILD_OUT";
/// Set with `CHILD_OUT`: the child's model, `conv` (`session`), `foreign` (`foreign_session`),
/// `mixed` (`mixed_session`), `range` (`range_session`, two runs of different lengths) or
/// `fixture:<dir>` (a fixture model, thirty runs).
const CHILD_MODEL: &str = "TURBONNX_ARENA_CHILD_MODEL";

/// One activation of the model, `[1, 16, 384, 384]` f32: 9.4 MiB.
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

/// x `[1, 6, 1024, 1024]` (24 MiB) -> Transpose -> a -> Transpose -> b -> Expand (to b's own
/// shape: a copy made around the slots, with ndarray's own `to_owned`; no fixture model runs
/// Expand) -> f -> Transpose -> g -> Transpose -> y.
fn foreign_session() -> Session {
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let perm = || vec![ints("perm", &[0, 1, 3, 2])];
    let repeats = Tensor::I64(
        ArrayD::from_shape_vec(IxDyn(&[4]), FOREIGN_SHAPE.map(|d| d as i64).to_vec())
            .expect("shape"),
    );
    let graph = GraphProto {
        node: vec![
            node("Transpose", &["x"], &["a"], perm()),
            node("Transpose", &["a"], &["b"], perm()),
            node("Expand", &["b", "r"], &["f"], vec![]),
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

const FOREIGN_SHAPE: [usize; 4] = [1, 6, 1024, 1024];

/// x and x2 (64 MiB each), z and z2 (9 MiB each): A = Mul(x, x2) and its ReduceSum, B =
/// Mul(z, z), C = Add(x, x2) and its ReduceSum, then ReduceSum(Mul(B, z2)); x, x2 and z are
/// read again last, so no op runs in place on a feed. A's 64 MiB block is free when B, 9 MiB,
/// is made: taking it would leave C, 64 MiB again, to allocate beside it.
fn mixed_session() -> Session {
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![
            node("Mul", &["x", "x2"], &["a"], vec![]),
            node("ReduceSum", &["a"], &["ra"], vec![]),
            node("Mul", &["z", "z"], &["b"], vec![]),
            node("Add", &["x", "x2"], &["c"], vec![]),
            node("ReduceSum", &["c"], &["rc"], vec![]),
            node("Mul", &["b", "z2"], &["bm"], vec![]),
            node("ReduceSum", &["bm"], &["rbm"], vec![]),
            node("ReduceSum", &["x"], &["sx"], vec![]),
            node("ReduceSum", &["x2"], &["sx2"], vec![]),
            node("ReduceSum", &["z"], &["sz"], vec![]),
        ],
        input: ["x", "x2", "z", "z2"].map(vi).to_vec(),
        output: ["ra", "rc", "rbm", "sx", "sx2", "sz"].map(vi).to_vec(),
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(graph),
        ..Default::default()
    };
    Session::new(model).expect("valid model")
}

fn mixed_feeds() -> Vec<(String, Tensor)> {
    let (big, small) = ([16, 1024, 1024], [9, 256, 1024]);
    vec![
        ("x".to_string(), f32s(&big, 11)),
        ("x2".to_string(), f32s(&big, 12)),
        ("z".to_string(), f32s(&small, 13)),
        ("z2".to_string(), f32s(&small, 14)),
    ]
}

/// Runs of the `CHILD_MODEL` model (six, unless it says otherwise); writes the last one's
/// outputs (`range`: both runs') to `CHILD_OUT` and prints the slots' counters, the slot calls
/// and the peak RSS. A no-op unless a parent set `CHILD_OUT`.
/// The peak RSS; measured on every Unix, which is all this file runs on.
fn peak_rss() -> u64 {
    common::peak_rss_bytes().expect("measured on Unix")
}

#[test]
#[ignore = "spawned by the tests below"]
fn arena_child() {
    let Some(path) = std::env::var_os(CHILD_OUT) else {
        return;
    };
    let rss0 = peak_rss();
    let model = std::env::var(CHILD_MODEL).unwrap_or_default();
    // Distinct feed sets, cloned per run in turn (holding a clone per run would dwarf the runs).
    let (s, feeds, runs): (Session, Vec<Vec<(String, Tensor)>>, usize) = match model.as_str() {
        "foreign" => (
            foreign_session(),
            vec![vec![("x".to_string(), f32s(&FOREIGN_SHAPE, 2))]],
            6,
        ),
        "mixed" => (mixed_session(), vec![mixed_feeds()], 6),
        "range" => (
            range_session(),
            vec![range_feeds(RANGE_A), range_feeds(RANGE_B)],
            2,
        ),
        m if m.starts_with("fixture:") => {
            let dir = Path::new(&m["fixture:".len()..]);
            let s = Session::from_path(&dir.join("model.onnx")).expect("load");
            let feeds = fixture_feeds(&s, dir);
            (s, vec![feeds], 30)
        }
        _ => (session(), vec![vec![("x".to_string(), f32s(&SHAPE, 1))]], 6),
    };
    let mut out = Vec::new();
    let mut bytes = Vec::new();
    let (mut rss1, mut rss10, mut rss20) = (0, 0, 0);
    let in_use = || common::malloc_in_use_bytes().unwrap_or(0);
    let (mut use10, mut use20) = (0, 0);
    for run in 0..runs {
        drop(out);
        out = s.run(feeds[run % feeds.len()].clone()).expect("run");
        if run == 0 {
            rss1 = peak_rss();
        }
        if run == 9 {
            rss10 = peak_rss();
            use10 = in_use();
        }
        if run == 19 {
            rss20 = peak_rss();
            use20 = in_use();
        }
        if model == "range" {
            bytes.extend(out.iter().flat_map(|(n, t)| t.to_pb_bytes(n)));
        }
    }
    // Read before the outputs are serialised, which allocates on its own.
    let rss = peak_rss();
    let use_end = in_use();
    if model != "range" {
        bytes = out.iter().flat_map(|(n, t)| t.to_pb_bytes(n)).collect();
    }
    std::fs::write(path, bytes).expect("write outputs");
    println!("NONE={}", u8::from(s.arena_stats().is_none()));
    println!("MAXRSS0={rss0}");
    let st = s.arena_stats().unwrap_or_default();
    println!("REPLANS={}", st.replans);
    println!("HELD={}", st.held);
    println!("SLOT_BYTES={}", st.slot_bytes);
    println!("OVER_CAP={}", st.over_cap);
    println!("REUSED={}", st.reused);
    println!("FOREIGN={}", st.foreign);
    println!("FOREIGN_HELD={}", st.foreign_held);
    println!("CALLS={}", arena_calls());
    println!("MAXRSS={rss}");
    println!("MAXRSS1={rss1}");
    println!("MAXRSS10={rss10}");
    println!("MAXRSS20={rss20}");
    println!("INUSE10={use10}");
    println!("INUSE20={use20}");
    println!("INUSE={use_end}");
}

/// What a child reported.
struct Child {
    bytes: Vec<u8>,
    held: usize,
    slot_bytes: usize,
    over_cap: u64,
    reused: u64,
    foreign: u64,
    foreign_held: u64,
    calls: u64,
    /// Peak RSS when the child started, after run 1, after runs 10 and 20 (0 for a child of
    /// fewer runs), and after all its runs.
    max_rss0: u64,
    max_rss1: u64,
    max_rss10: u64,
    max_rss20: u64,
    max_rss: u64,
    /// Bytes the allocator had handed out after runs 10 and 20 and after all the runs (0 where
    /// `common::malloc_in_use_bytes` reads nothing, or for fewer runs).
    in_use10: u64,
    in_use20: u64,
    in_use: u64,
    /// No slots were parked (`arena_stats()` is `None`).
    none: bool,
    replans: u64,
}

/// Runs `arena_child` on `model` with the arena cap `cap` (`"0"`: no arena).
fn child(model: &str, cap: &str) -> Child {
    child_on(model, cap, None)
}

/// `child`, on `threads` rayon threads when given (else rayon's default).
fn child_on(model: &str, cap: &str, threads: Option<usize>) -> Child {
    let tag: String = model
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    let path =
        std::env::temp_dir().join(format!("turbonnx-arena-{}-{tag}-{cap}", std::process::id()));
    let mut cmd = Command::new(std::env::current_exe().expect("test binary path"));
    cmd.args(["--exact", "arena_child", "--ignored", "--nocapture"])
        .env(CHILD_OUT, &path)
        .env(CHILD_MODEL, model)
        .env(ARENA_BYTES_ENV, cap)
        .env_remove("RAYON_NUM_THREADS");
    if let Some(n) = threads {
        cmd.env("RAYON_NUM_THREADS", n.to_string());
    }
    let out = cmd.output().expect("spawn child");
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
        slot_bytes: field("SLOT_BYTES=") as usize,
        over_cap: field("OVER_CAP="),
        reused: field("REUSED="),
        foreign: field("FOREIGN="),
        foreign_held: field("FOREIGN_HELD="),
        calls: field("CALLS="),
        max_rss0: field("MAXRSS0="),
        max_rss1: field("MAXRSS1="),
        max_rss10: field("MAXRSS10="),
        max_rss20: field("MAXRSS20="),
        max_rss: field("MAXRSS="),
        in_use10: field("INUSE10="),
        in_use20: field("INUSE20="),
        in_use: field("INUSE="),
        none: field("NONE=") == 1,
        replans: field("REPLANS="),
    }
}

/// (made, reused) by the run `f` does.
fn delta(s: &Session, f: impl FnOnce()) -> (u64, u64) {
    let before = s.arena_stats().unwrap_or_default();
    f();
    let now = s.arena_stats().unwrap_or_default();
    (now.fresh - before.fresh, now.reused - before.reused)
}

/// Run 1 makes c, t and y and reuses c's block for d. Every later run takes c, t and d from
/// the blocks the run before freed (the same sizes in the same order), so it makes only y,
/// which the caller keeps.
#[test]
fn arena_reuses_buffers() {
    let _serial = serial();
    let s = session();
    assert_eq!(delta(&s, || drop(run_bytes(&s))), (3, 1), "run 1");
    for run in 2..=5 {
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

const DEFAULT_CAP: usize = turbonnx_onnx::__private::ops::DEFAULT_ARENA_CAP;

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
        capped.slot_bytes <= 12 * MIB,
        "slots of {} B over the 12 MiB cap",
        capped.slot_bytes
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
        (3, 1),
        "the run after trim starts afresh"
    );
}

/// A kernel that allocates around the arena (Expand here) costs at most one block, and only in
/// the first run: Expand's output is counted as foreign every run, but only run 1 makes it while
/// the arena holds a block it could have reused (`foreign_held`). From run 2 the arena frees
/// that block just before Expand runs, so Expand's allocation reuses it through libmalloc. The peak
/// RSS after run 1 is at most one 24 MiB block over plain allocation's, and runs 2-6 add no
/// more than they do without an arena (4 MiB of noise allowed).
///
/// The RSS bounds are checked on macOS only, where O2's memory bars are measured. On glibc,
/// plain allocation itself adds 0, 48 or 96 MiB over runs 2-6 of this model (Kaggle x86,
/// 15 children), so a 4 MiB bound there tests the allocator, not the arena.
#[test]
fn arena_foreign_output_costs_one_first_run_block_at_most() {
    let _serial = serial();
    let off = child("foreign", "0");
    let on = child("foreign", &DEFAULT_CAP.to_string());
    let mib = |b: u64| b as f64 / MIB as f64;
    println!(
        "max RSS after run 1 / 6: no arena {:.1} / {:.1} MiB, arena {:.1} / {:.1} MiB; \
         foreign {}, held at the time {}",
        mib(off.max_rss1),
        mib(off.max_rss),
        mib(on.max_rss1),
        mib(on.max_rss),
        on.foreign,
        on.foreign_held
    );
    assert!(on.bytes == off.bytes, "the arena changed the outputs");
    assert_eq!(on.foreign, 6, "the Expand output is foreign in every run");
    assert_eq!(
        on.foreign_held, 1,
        "only run 1 makes it while a block is held"
    );
    if !cfg!(target_os = "macos") {
        return;
    }
    let (block, noise) = (24 * MIB as u64, 4 * MIB as u64);
    assert!(
        on.max_rss1 <= off.max_rss1 + block + noise,
        "run 1: arena {} B over no-arena {} B by more than a block",
        on.max_rss1,
        off.max_rss1
    );
    assert!(
        on.max_rss - on.max_rss1 <= off.max_rss - off.max_rss1 + noise,
        "runs 2-6 grew the arena's peak"
    );
}

/// A free block far larger than a request is not handed to it: on the mixed model the arena's
/// peak RSS is no more than plain allocation's, where serving B from A's 64 MiB block cost
/// 46-64 MiB more every run (macOS and glibc). Allowed: 4 MiB of noise plus one 9 MiB block,
/// since glibc alone puts plain allocation at either 444 or 453 MiB here, and the arena too.
#[test]
fn arena_peak_never_exceeds_plain_allocation() {
    let _serial = serial();
    let off = child("mixed", "0");
    let on = child("mixed", &DEFAULT_CAP.to_string());
    let mib = |b: u64| b as f64 / MIB as f64;
    println!(
        "max RSS after 6 runs: no arena {:.1} MiB, arena {:.1} MiB; reused {}",
        mib(off.max_rss),
        mib(on.max_rss),
        on.reused
    );
    assert!(on.bytes == off.bytes, "the arena changed the outputs");
    assert!(on.reused > 0, "the arena was used");
    let noise = (4 + 9) * MIB as u64;
    assert!(
        on.max_rss <= off.max_rss + noise,
        "arena peak {:.1} MiB over no-arena {:.1} MiB",
        mib(on.max_rss),
        mib(off.max_rss)
    );
}

/// A foreign output frees the smallest held block at least as large. Run 1 of the Expand model
/// holds a's block when Expand runs and frees it after; every later run frees it before Expand
/// runs (planned from the run before), so no later Expand output is made while it is held.
#[test]
fn arena_foreign_output_evicts_a_block() {
    let _serial = serial();
    let s = foreign_session();
    let run = || {
        drop(
            s.run(vec![("x".to_string(), f32s(&FOREIGN_SHAPE, 2))])
                .expect("run"),
        )
    };
    run();
    let one = s.arena_stats().expect("arena");
    assert_eq!((one.foreign, one.foreign_held), (1, 1), "run 1: {one:?}");
    assert!(
        one.evicted >= 1,
        "Expand's output evicts a's block: {one:?}"
    );
    let mut last = one;
    for k in 2..=5 {
        run();
        let now = s.arena_stats().expect("arena");
        assert_eq!((now.foreign, now.foreign_held), (k, 1), "run {k}: {now:?}");
        assert!(
            now.evicted > last.evicted,
            "run {k} frees a block ahead: {now:?}"
        );
        last = now;
    }
}

/// Every fixture model (`TURBONNX_FIXTURES`): runs 2 to 4 replay the plan, reuse blocks filled
/// with NaN when given back, and give run 1's bytes; no large output is made around the slots,
/// and no slot block is lost but the graph outputs'.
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
        let one = s.run(feeds.clone()).expect("run 1");
        let outputs = one.len();
        let first: Vec<u8> = one.iter().flat_map(|(n, t)| t.to_pb_bytes(n)).collect();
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
        assert_eq!(
            (st.replays, st.replans),
            (3, 0),
            "{}: runs 2-4 replay",
            m.display()
        );
        assert!(
            st.lost <= outputs,
            "{}: {} slot blocks never came back, more than the {outputs} graph outputs",
            m.display(),
            st.lost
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
    // Run 1: c and y are new, and c's block is kept once y is made. Run 2 takes it for c, and
    // only y, which the caller keeps, is new. Nothing is made around the arena.
    let mut want = Vec::new();
    assert_eq!(delta(&s, || want = run()), (2, 0), "run 1");
    assert_eq!(
        s.arena_stats().expect("arena").kept,
        1,
        "run 1 keeps c's block"
    );
    for k in 2..=3 {
        assert_eq!(
            delta(&s, || assert!(run() == want, "run {k} differs")),
            (1, 1),
            "run {k}"
        );
    }
    let st = s.arena_stats().expect("arena");
    assert_eq!(
        st.foreign, 0,
        "a large output made around the arena: {st:?}"
    );
}

fn model(
    nodes: Vec<NodeProto>,
    inputs: &[&str],
    outputs: &[&str],
    init: Vec<TensorProto>,
) -> Session {
    let vi = |name: &&str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: nodes,
        input: inputs.iter().map(vi).collect(),
        output: outputs.iter().map(vi).collect(),
        initializer: init,
        ..Default::default()
    };
    Session::new(ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(graph),
        ..Default::default()
    })
    .expect("valid model")
}

fn i64s(v: &[i64]) -> Tensor {
    Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[v.len()]), v.to_vec()).expect("shape"))
}

fn scalar(v: f32) -> Tensor {
    Tensor::F32(ArrayD::from_elem(IxDyn(&[]), v))
}

fn bytes(out: &[(String, Tensor)]) -> Vec<u8> {
    out.iter().flat_map(|(n, t)| t.to_pb_bytes(n)).collect()
}

/// Range(0, limit, 1) -> r -> Mul(r, r) -> m -> Sqrt -> q, and ReduceSum(m) -> y; outputs y
/// and q. r's and m's lengths come from `limit`'s value, not from any input shape: the same
/// key can ask for other sizes. (NonZero, the brief's example, is not an op turbonnx runs;
/// Range has the same property.)
fn range_session() -> Session {
    model(
        vec![
            node("Range", &["s", "l", "d"], &["r"], vec![]),
            node("Mul", &["r", "r"], &["m"], vec![]),
            node("ReduceSum", &["m"], &["y"], vec![]),
            node("Sqrt", &["m"], &["q"], vec![]),
        ],
        &["s", "l", "d"],
        &["y", "q"],
        vec![],
    )
}

const RANGE_A: f32 = 100_000.0;
const RANGE_B: f32 = 300_000.0;

fn range_feeds(limit: f32) -> Vec<(String, Tensor)> {
    vec![
        ("s".to_string(), scalar(0.0)),
        ("l".to_string(), scalar(limit)),
        ("d".to_string(), scalar(1.0)),
    ]
}

/// A fixture's `test_data_set_0` inputs, by graph-input order.
fn fixture_feeds(s: &Session, dir: &Path) -> Vec<(String, Tensor)> {
    s.input_names()
        .into_iter()
        .enumerate()
        .map(|(i, n)| {
            let pb = dir.join(format!("test_data_set_0/input_{i}.pb"));
            let bytes = std::fs::read(pb).expect("input");
            (n, Tensor::from_pb_bytes(&bytes).expect("tensor"))
        })
        .collect()
}

/// The fixture model dirs (`TURBONNX_FIXTURES`), sorted.
fn fixture_models() -> Vec<std::path::PathBuf> {
    let dir = std::env::var_os("TURBONNX_FIXTURES").expect("TURBONNX_FIXTURES is unset");
    let mut models: Vec<_> = std::fs::read_dir(dir)
        .expect("fixtures dir")
        .map(|e| e.expect("entry").path())
        .filter(|p| p.join("model.onnx").exists())
        .collect();
    models.sort();
    assert!(!models.is_empty(), "no fixture models");
    models
}

/// 40 Slice nodes over x (4 Mi f32, 16 MiB), each cutting a seeded length of 64 KiB to 16 MiB
/// out of x or out of the latest earlier slice long enough (a chain with branches), and a
/// ReduceSum of each slice placed a seeded number of nodes later, so the values' lifetimes
/// overlap in many ways.
fn chain_session() -> Session {
    chain_session_seeded(7)
}

/// `chain_session` with the lengths and lifetimes drawn from `seed`.
fn chain_session_seeded(seed: u64) -> Session {
    let mut seed = seed;
    let mut next = |n: u64| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) % n
    };
    let (min, max) = (16 << 10, 4 << 20);
    let mut nodes = Vec::new();
    let mut init = vec![i64s(&[0]).to_proto("zero")];
    let mut lens: Vec<(String, u64)> = vec![("x".to_string(), max)];
    let mut pending: Vec<(usize, String)> = Vec::new();
    let mut outs = Vec::new();
    for i in 0..40 {
        let len = min + next(max - min);
        let src = lens
            .iter()
            .rev()
            .find(|(_, l)| *l >= len)
            .map(|(n, _)| n.clone())
            .expect("x is long enough");
        let (v, end) = (format!("v{i}"), format!("end{i}"));
        init.push(i64s(&[len as i64]).to_proto(&end));
        nodes.push(node("Slice", &[&src, "zero", &end], &[&v], vec![]));
        lens.push((v.clone(), len));
        pending.push((i + 1 + next(6) as usize, v));
        pending.sort();
        while pending.first().is_some_and(|(at, _)| *at <= i + 1) {
            let (_, v) = pending.remove(0);
            let r = format!("r_{v}");
            nodes.push(node("ReduceSum", &[&v], &[&r], vec![]));
            outs.push(r);
        }
    }
    for (_, v) in pending {
        let r = format!("r_{v}");
        nodes.push(node("ReduceSum", &[&v], &[&r], vec![]));
        outs.push(r);
    }
    let outs: Vec<&str> = outs.iter().map(String::as_str).collect();
    model(nodes, &["x"], &outs, init)
}

/// The plan packs the values into the learned slots, or keeps the learned assignment: its bytes
/// never exceed the learned bytes. Run 2 replays it, with run 1's bits.
#[test]
fn planned_bytes_never_exceed_learned_bytes() {
    let _serial = serial();
    let s = chain_session();
    let feeds = vec![("x".to_string(), f32s(&[4 << 20], 3))];
    let first = bytes(&s.run(feeds.clone()).expect("run 1"));
    let st = s.arena_stats().expect("slots");
    println!("{st:?}");
    assert!(st.learned_bytes > 0 && st.planned_bytes > 0, "{st:?}");
    assert!(st.planned_bytes <= st.learned_bytes, "{st:?}");
    assert_eq!(
        st.slot_bytes, st.planned_bytes,
        "slots no plan uses are freed: {st:?}"
    );
    assert!(
        bytes(&s.run(feeds).expect("run 2")) == first,
        "run 2 differs"
    );
    let st = s.arena_stats().expect("slots");
    assert_eq!((st.replays, st.replans), (1, 0), "{st:?}");
}

/// One Slice of x per value, in order, each `units` x 64 KiB long, and a ReduceSum of each
/// right after the Slice numbered `dies`: value `k` is alive for requests `k..dies`.
fn lifetimes_session(values: &[(usize, usize)]) -> Session {
    let unit = 16 << 10;
    let mut nodes = Vec::new();
    let mut init = vec![i64s(&[0]).to_proto("zero")];
    let mut outs = Vec::new();
    for (k, &(units, _)) in values.iter().enumerate() {
        let end = format!("end{k}");
        init.push(i64s(&[(units * unit) as i64]).to_proto(&end));
        nodes.push(node(
            "Slice",
            &["x", "zero", &end],
            &[&format!("v{k}")],
            vec![],
        ));
        for (j, _) in values.iter().enumerate().filter(|(_, v)| v.1 == k + 1) {
            let r = format!("r{j}");
            nodes.push(node("ReduceSum", &[&format!("v{j}")], &[&r], vec![]));
            outs.push(r);
        }
    }
    let outs: Vec<&str> = outs.iter().map(String::as_str).collect();
    model(nodes, &["x"], &outs, init)
}

/// Lifetimes where packing afresh takes more than the learned assignment (packed 56 units,
/// learned 44: the learn rule lets value 3 reuse value 0's larger slot, which largest-first
/// packing has given to value 4). The plan keeps the learned assignment, and run 2 replays it.
#[test]
fn plan_keeps_learned_assignment_when_packing_is_larger() {
    let _serial = serial();
    let s = lifetimes_session(&[(16, 3), (12, 4), (16, 4), (12, 5), (16, 5)]);
    let feeds = vec![("x".to_string(), f32s(&[256 << 10], 9))];
    let first = bytes(&s.run(feeds.clone()).expect("run 1"));
    let st = s.arena_stats().expect("slots");
    let unit = 64 << 10;
    assert_eq!(
        (st.learned_bytes, st.packed_bytes),
        (44 * unit, 56 * unit),
        "{st:?}"
    );
    assert_eq!(st.planned_bytes, st.learned_bytes, "{st:?}");
    assert_eq!(st.slot_bytes, st.learned_bytes, "{st:?}");
    assert!(
        bytes(&s.run(feeds).expect("run 2")) == first,
        "run 2 differs"
    );
    let st = s.arena_stats().expect("slots");
    assert_eq!((st.replays, st.replans), (1, 0), "{st:?}");
}

/// A learn run serves a request from a free slot up to 4x its size rather than make a new one:
/// a 1 MiB value, then a 256 KiB one after it is gone, learn one 1 MiB slot. (At 2x the second
/// made a slot of its own; on STT int8 that left the learn run 76 MiB of slots for 37.5 MiB
/// alive at once, 10-16 MiB over plain allocation.)
#[test]
fn learn_reuses_a_free_slot_up_to_four_times_the_request() {
    let _serial = serial();
    let s = lifetimes_session(&[(16, 1), (4, 2)]);
    let feeds = vec![("x".to_string(), f32s(&[256 << 10], 4))];
    s.run(feeds).expect("run 1");
    let st = s.arena_stats().expect("slots");
    assert_eq!(st.learned_bytes, 16 * (64 << 10), "{st:?}");
}

/// Runs 2-5 replay the plan run 1 made: each takes every value from its planned slot, so the
/// slots stay as run 2 left them and only the graph output (planned plain) is new.
#[test]
fn replay_serves_every_value_from_its_slot() {
    let _serial = serial();
    let s = session();
    let want = run_bytes(&s);
    assert!(run_bytes(&s) == want, "run 2 differs");
    let two = s.arena_stats().expect("slots");
    for run in 3..=5 {
        let (fresh, _) = delta(&s, || assert!(run_bytes(&s) == want, "run {run} differs"));
        assert_eq!(fresh, 1, "run {run}: only the graph output is allocated");
    }
    let five = s.arena_stats().expect("slots");
    assert_eq!((five.replays, five.replans), (4, 0), "{five:?}");
    assert_eq!(
        (five.slots, five.slot_bytes),
        (two.slots, two.slot_bytes),
        "{two:?} -> {five:?}"
    );
}

/// The same input shapes, other contents and so other sizes: run 2's first request differs from
/// the plan, so it learns and its key is planned again, and both runs give plain allocation's
/// bits. Running the second contents again replays the new plan.
#[test]
fn data_dependent_size_relearns_never_misallocates() {
    let _serial = serial();
    let plain = child("range", "0").bytes;
    set_arena_poison(true);
    let s = range_session();
    let mut got = bytes(&s.run(range_feeds(RANGE_A)).expect("run A"));
    got.extend(bytes(&s.run(range_feeds(RANGE_B)).expect("run B")));
    let st = s.arena_stats().expect("slots");
    let again = bytes(&s.run(range_feeds(RANGE_B)).expect("run B again"));
    set_arena_poison(false);
    assert!(got == plain, "outputs differ from plain allocation");
    assert_eq!((st.keys, st.replays, st.replans), (1, 0, 1), "{st:?}");
    let st = s.arena_stats().expect("slots");
    assert_eq!((st.replays, st.replans), (1, 1), "{st:?}");
    assert!(plain.ends_with(&again), "the replay differs");
}

/// x -> Transpose -> a -> Transpose -> y: any 4-D shape.
fn transpose_session() -> Session {
    let perm = || vec![ints("perm", &[0, 1, 3, 2])];
    model(
        vec![
            node("Transpose", &["x"], &["a"], perm()),
            node("Transpose", &["a"], &["y"], perm()),
        ],
        &["x"],
        &["y"],
        vec![],
    )
}

fn transpose_run(s: &Session, h: usize) -> Vec<u8> {
    bytes(
        &s.run(vec![("x".to_string(), f32s(&[1, 4, h, 256], h as u64))])
            .expect("run"),
    )
}

/// A second input shape learns a plan of its own, packed into the first's slots first: its
/// smaller values fit there, so it adds no slot; either key then replays.
#[test]
fn new_input_shape_learns_a_second_key() {
    let _serial = serial();
    let s = transpose_session();
    let a = transpose_run(&s, 128);
    assert!(transpose_run(&s, 128) == a);
    let one = s.arena_stats().expect("slots");
    let b = transpose_run(&s, 64);
    let two = s.arena_stats().expect("slots");
    assert_eq!((one.keys, two.keys), (1, 2), "{two:?}");
    assert_eq!((two.replays, two.replans), (1, 0), "{two:?}");
    assert_eq!(
        (two.slots, two.slot_bytes),
        (one.slots, one.slot_bytes),
        "the 64-row a fits the 128-row a's slot"
    );
    assert!(transpose_run(&s, 128) == a && transpose_run(&s, 64) == b);
    let st = s.arena_stats().expect("slots");
    assert_eq!((st.keys, st.replays, st.replans), (2, 3, 0), "{st:?}");
}

/// Four keys at most: a fifth evicts the least recent, which then learns again, while the
/// others still replay.
#[test]
fn fifth_key_evicts_least_recent() {
    let _serial = serial();
    let s = transpose_session();
    let heights = [128, 112, 96, 80, 64];
    let want: Vec<Vec<u8>> = heights.iter().map(|&h| transpose_run(&s, h)).collect();
    let st = s.arena_stats().expect("slots");
    assert_eq!((st.keys, st.replays), (4, 0), "{st:?}");
    // 112 is still planned: it replays.
    assert!(transpose_run(&s, 112) == want[1]);
    assert_eq!(s.arena_stats().expect("slots").replays, 1);
    // 128 was evicted by 64: it learns (no replay) and becomes a key again.
    assert!(transpose_run(&s, 128) == want[0]);
    let st = s.arena_stats().expect("slots");
    assert_eq!((st.keys, st.replays, st.replans), (4, 1, 0), "{st:?}");
}

/// A run's graph outputs belong to the caller: the slots never hand their buffers out again,
/// whatever later runs and `trim` do.
#[test]
fn graph_output_never_stays_slot_backed() {
    let _serial = serial();
    set_arena_poison(true);
    let s = session();
    let held = s
        .run(vec![("x".to_string(), f32s(&SHAPE, 1))])
        .expect("run 1");
    let want = bytes(&held);
    run_bytes(&s);
    run_bytes(&s);
    s.trim();
    run_bytes(&s);
    set_arena_poison(false);
    assert!(bytes(&held) == want, "run 1's outputs changed");
}

/// x -> Transpose -> a -> Transpose -> b -> Reshape(b, shape) -> y: a bad `shape` fails the
/// third node.
fn failing_session() -> Session {
    let perm = || vec![ints("perm", &[0, 1, 3, 2])];
    model(
        vec![
            node("Transpose", &["x"], &["a"], perm()),
            node("Transpose", &["a"], &["b"], perm()),
            node("Reshape", &["b", "shape"], &["y"], vec![]),
        ],
        &["x", "shape"],
        &["y"],
        vec![],
    )
}

fn failing_feeds(shape: &[i64]) -> Vec<(String, Tensor)> {
    vec![
        ("x".to_string(), f32s(&[1, 4, 128, 256], 5)),
        ("shape".to_string(), i64s(shape)),
    ]
}

/// A run whose third node fails gives its values back to their slots and plans nothing; the
/// next good run has a clean run's bits and holds no more slot bytes than a clean run.
#[test]
fn failed_run_returns_its_slots() {
    let _serial = serial();
    let clean = transpose_clean_reference();
    let s = failing_session();
    assert!(
        s.run(failing_feeds(&[7, 7, 7, 7])).is_err(),
        "a bad shape fails"
    );
    let st = s.arena_stats().expect("slots");
    assert_eq!(
        (st.keys, st.held, st.slots),
        (0, 0, 0),
        "a failed run plans nothing: {st:?}"
    );
    let good = bytes(&s.run(failing_feeds(&[1, 4, 256, 128])).expect("good run"));
    let st = s.arena_stats().expect("slots");
    assert!(good == clean.0, "the good run differs");
    assert!(
        st.slot_bytes <= clean.1,
        "{} > {} slot bytes",
        st.slot_bytes,
        clean.1
    );
}

/// A clean session's first good run: its bits and slot bytes.
fn transpose_clean_reference() -> (Vec<u8>, usize) {
    let s = failing_session();
    let out = bytes(&s.run(failing_feeds(&[1, 4, 256, 128])).expect("clean run"));
    (out, s.arena_stats().expect("slots").slot_bytes)
}

/// Four callers, 20 runs each, on one session: one run at a time holds the slots and the
/// others allocate plainly, every one with plain allocation's bits.
#[test]
fn concurrent_runs_get_plain_allocation_and_same_bits() {
    let _serial = serial();
    let want = child("conv", "0").bytes;
    let s = session();
    std::thread::scope(|scope| {
        let callers: Vec<_> = (0..4)
            .map(|k| {
                let (s, want) = (&s, &want);
                scope.spawn(move || {
                    for run in 0..20 {
                        assert!(run_bytes(s) == *want, "caller {k} run {run} differs");
                    }
                })
            })
            .collect();
        for c in callers {
            c.join().expect("caller");
        }
    });
    let st = s.arena_stats().expect("slots");
    assert_eq!(st.replans, 0, "{st:?}");
    // Each run that held the slots took 4 slot requests (c, t, d and y, as in
    // `arena_reuses_buffers`); at most all 80 did. On 2 CPUs up to 64 of the 80
    // held them (G1 Task 9c), past the 3 a run this bound once allowed.
    assert!(st.reused + st.fresh <= 4 * 80, "{st:?}");
    assert!(run_bytes(&s) == want);
}

/// A run that finds the slots out (another run has them) allocates plainly: it makes no slot
/// call, gives the bits of a run with them, and leaves them as it found them.
#[test]
fn busy_slots_mean_plain_allocation() {
    let _serial = serial();
    let s = session();
    let want = run_bytes(&s);
    let before = s.arena_stats().expect("slots");
    {
        let _held = s.hold_slots();
        let calls = arena_calls();
        assert!(run_bytes(&s) == want, "the busy run differs");
        assert_eq!(arena_calls(), calls, "the busy run made slot calls");
    }
    assert_eq!(
        s.arena_stats().expect("slots"),
        before,
        "the busy run touched the slots"
    );
}

/// `TURBONNX_ARENA_BYTES=0`: no slots are ever parked.
#[test]
fn arena_off_is_plain() {
    let _serial = serial();
    let off = child("conv", "0");
    assert!(off.none, "a cap of 0 parks no slots");
    assert!(!child("conv", &DEFAULT_CAP.to_string()).none);
}

/// A conv whose units run as rayon tasks on 8 threads: only the one-by-one path's buffer is a
/// slot, so whichever thread runs which task, every run asks the slots for the same buffers and
/// replays the plan.
#[test]
fn parallel_conv_tiles_keep_the_plan() {
    let _serial = serial();
    let s = session();
    let want = run_bytes(&s);
    let pool = pool(8);
    for run in 2..=6 {
        assert!(pool.install(|| run_bytes(&s)) == want, "run {run} differs");
    }
    let st = s.arena_stats().expect("slots");
    assert_eq!((st.replays, st.replans), (5, 0), "{st:?}");
}

/// Set to run the memory targets the slots do not meet yet (`yunet_load_plus_one_run_within_bar`).
const TARGETS_ENV: &str = "TURBONNX_ARENA_TARGETS";

/// YuNet's load + 1 run in a fresh child on 2 rayon threads, MiB over the child's start.
fn yunet_load_plus_one_mib() -> f64 {
    let dir = fixture_models()
        .into_iter()
        .find(|m| m.ends_with("yunet"))
        .expect("yunet fixture");
    let c = child_on(
        &format!("fixture:{}", dir.display()),
        &DEFAULT_CAP.to_string(),
        Some(2),
    );
    let mib = (c.max_rss1 - c.max_rss0) as f64 / MIB as f64;
    println!("yunet 2T: load + 1 run {mib:.1} MiB over the child's start");
    mib
}

/// The G-R6 bar, a target and not part of the gate: YuNet's load + 1 run at most 1.2x ONNX
/// Runtime's net figure, 24 MiB in `docs/bench/o2.md` ("Peak RSS"): 29 MiB. Unmet, and not by
/// the slots: plain allocation (no slots) and the O2 arena measure the same 37-39 MiB at 2T
/// (G1 Task 4, `target/g1-t4/step6-*.md`). The rest is the binary and process baseline, the
/// feeds and outputs the run holds, and the rayon workers' own buffers (sgemm packing,
/// depthwise planes), which ORT's net figure (raw minus a Python process) has no counterpart
/// for. Runs only with `TURBONNX_ARENA_TARGETS` set; macOS only, as the bar is set against
/// ORT's figure on macOS (glibc measures 28.4 MiB here, G1 Task 9c).
#[test]
#[ignore = "needs TURBONNX_FIXTURES"]
fn yunet_load_plus_one_run_within_bar() {
    let _serial = serial();
    if !cfg!(target_os = "macos") || std::env::var_os(TARGETS_ENV).is_none() {
        println!("skipped: a target, run with {TARGETS_ENV}=1");
        return;
    }
    let mib = yunet_load_plus_one_mib();
    assert!(mib <= 29.0, "YuNet load + 1 run: {mib:.1} MiB, bar 29 MiB");
}

/// YuNet's measured load + 1 run (G1 Task 4 fix round 1, 2T, over the child's start, 8 samples
/// at load 3.0: 32.5-32.6 MiB) plus 2 MiB on the largest: what the gate holds until the 29 MiB
/// bar is met. The 2x learn rule measured 35.3-36.9 MiB here. The RSS tests take `serial()`:
/// beside the other fixture tests the same child measured up to 34.6. On Linux with glibc the
/// pin is its own measurement, 28.4 MiB in 8 of 8 samples (G1 Task 9c, 2-CPU arm64), plus the
/// same 2 MiB. Other allocators are unmeasured (G-R10).
const YUNET_PINNED_MIB: f64 = if cfg!(target_os = "macos") {
    34.6
} else {
    30.4
};

#[test]
#[ignore = "needs TURBONNX_FIXTURES"]
fn yunet_load_plus_one_run_does_not_regress() {
    let _serial = serial();
    if !cfg!(any(
        target_os = "macos",
        all(target_os = "linux", target_env = "gnu")
    )) {
        return;
    }
    let mib = yunet_load_plus_one_mib();
    assert!(
        mib <= YUNET_PINNED_MIB,
        "YuNet load + 1 run: {mib:.1} MiB, pinned at {YUNET_PINNED_MIB} MiB"
    );
}

/// Every fixture model, in a fresh child on 1 rayon thread: memory reaches its plateau by run
/// 10. A model fails on either of two reads after runs 10, 20 and 30:
/// - On macOS and on Linux with glibc, the bytes the allocator has handed out and not had back
///   (`common::malloc_in_use_bytes`) grow by more than 64 KiB in both windows, 10 to 20 and 20 to
///   30; a one-off step shows in one window only and passes, as for the peak. One thread makes the
///   same allocations in the same order every run, so a clean tree measures exactly 0 B on all ten
///   models (macOS, G1 Task 9d3; glibc unmeasured until G1 Task 10c); a lost block shows in full
///   even where the peak RSS hides it under the run's own high-water mark. A planted 64 KiB/run
///   leak failed all ten models in each of 4 runs at load 2.8-5.9, and a 32 KiB/run leak all ten in
///   each of 2 runs at load 2.8-4.1 (G1 Task 9d3), where the peak rule below alone failed 1 to 3
///   models per run at 64 KiB/run and at most 1 at 32 KiB/run.
/// - Peak RSS: both windows grow by more than 0.5 MiB, or run 30 ends more than 3 MiB above run
///   10. A one-off step (the allocator or the page cache, seen up to +1.7 MiB in one window at
///   load 3-5) shows in one window only and passes the first. Where bytes in use are read, the
///   3 MiB clause fails a model only when they also grew by more than 64 KiB from run 10 to 30:
///   a clean rfdetr_nano on macOS stepped +3.2 MiB between runs 10 and 20, then stayed flat,
///   with 0 B more in use (G1 Task 9d3), which is the allocator or the page cache, not a leak.
///   Elsewhere the clause stands alone. On glibc the peak read alone was flat on every model
///   from run 10 to 30 (G1 Task 9c, with or without `MALLOC_ARENA_MAX=2`); its in-use read
///   (`mallinfo2`) is new and runs first in G1 Task 10c's glibc container.
///
/// One thread, as on more the workers' own buffers (sgemm packing, depthwise planes) land on
/// whichever thread runs them and lift the high-water mark between runs 10 and 20 with no slots
/// at all (G1 Task 4 round 0, default threads: PP-OCRv5 det plain +3.0 MiB, BASE +5.1; 2
/// threads: up to +1.8 with slots; 1 thread: +0.5 at most). Not on other allocators, which are
/// unmeasured (G-R10).
#[test]
#[ignore = "needs TURBONNX_FIXTURES"]
fn rss_plateaus_by_ten_runs() {
    let _serial = serial();
    if !cfg!(any(
        target_os = "macos",
        all(target_os = "linux", target_env = "gnu")
    )) {
        return;
    }
    let mib = |b: u64| b as f64 / MIB as f64;
    let (half, three) = (MIB as u64 / 2, 3 * MIB as u64);
    let slack = MIB as u64 / 16;
    let mut bad = Vec::new();
    for m in fixture_models() {
        let c = child_on(
            &format!("fixture:{}", m.display()),
            &DEFAULT_CAP.to_string(),
            Some(1),
        );
        let [a, b, z] = [c.max_rss10, c.max_rss20, c.max_rss];
        let line = format!(
            "{}: load + 1 run {:.1} MiB, after runs 10, 20, 30: {:.1} {:.1} {:.1} \
             (in use {} {} {} KiB), replans {}",
            m.display(),
            mib(c.max_rss1),
            mib(a),
            mib(b),
            mib(z),
            c.in_use10 >> 10,
            c.in_use20 >> 10,
            c.in_use >> 10,
            c.replans
        );
        println!("{line}");
        let [u10, u20, u30] = [c.in_use10, c.in_use20, c.in_use];
        let leaks = u10 > 0 && u20 > u10 + slack && u30 > u20 + slack;
        // Where bytes in use are read, a 3 MiB peak step with them flat is not a leak.
        let grew = u10 == 0 || u30 > u10 + slack;
        if (b > a + half && z > b + half) || (z > a + three && grew) || leaks {
            bad.push(line);
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Set by `trim_returns_parked_memory_to_the_os` in the child it spawns.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const TRIM_CHILD: &str = "TURBONNX_ARENA_TRIM_CHILD";

/// Resident bytes of this process now (`/proc/self/statm`), not its peak.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn rss_now() -> u64 {
    let statm = std::fs::read_to_string("/proc/self/statm").expect("statm");
    let pages: u64 = statm
        .split_whitespace()
        .nth(1)
        .and_then(|p| p.parse().ok())
        .expect("resident pages");
    // SAFETY: sysconf only reads a system constant.
    pages * unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as u64
}

/// glibc settings of a host that keeps freed memory: every block under 32 MiB from its heaps,
/// and no trimming of a heap's free top on `free`.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
const KEEPING_GLIBC: &str =
    "glibc.malloc.mmap_threshold=33554432:glibc.malloc.trim_threshold=4294967296";

/// On glibc, `trim` gives the slots' memory back to the OS: after one run, RSS falls by at
/// least half the parked bytes across `trim`, in a fresh child per case so no other test moves
/// its RSS.
/// - PP-OCRv6 det (about 100 MiB parked) on default glibc, which maps each slot block on its
///   own and unmaps it when freed (G1 Task 9c, 2-CPU arm64: RSS 185.5 -> 85.5 MiB for 102.4
///   MiB parked, even without `malloc_trim`).
/// - STT int8 (about 40 MiB parked) on a glibc that keeps freed memory (`KEEPING_GLIBC`), where
///   freeing the slots alone moved RSS by 0 MiB: only `trim`'s `malloc_trim` gives it back.
#[test]
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[ignore = "needs TURBONNX_FIXTURES"]
fn trim_returns_parked_memory_to_the_os() {
    let Some(model) = std::env::var_os(TRIM_CHILD) else {
        let _serial = serial();
        let mut failed = Vec::new();
        for (model, tunables) in [("ppocr_v6_det", None), ("stt_int8", Some(KEEPING_GLIBC))] {
            let mut cmd = Command::new(std::env::current_exe().expect("test binary path"));
            cmd.args(["--exact", "trim_returns_parked_memory_to_the_os"])
                .args(["--ignored", "--nocapture"])
                .env(TRIM_CHILD, model);
            match tunables {
                Some(t) => cmd.env("GLIBC_TUNABLES", t),
                None => cmd.env_remove("GLIBC_TUNABLES"),
            };
            let out = cmd.output().expect("spawn child");
            let stdout = String::from_utf8_lossy(&out.stdout);
            println!("{model} (GLIBC_TUNABLES {tunables:?}): {stdout}");
            if !out.status.success() {
                failed.push(format!(
                    "{model}: {stdout}{}",
                    String::from_utf8_lossy(&out.stderr)
                ));
            }
        }
        // Both cases are measured before failing, so a revert shows both.
        assert!(failed.is_empty(), "{}", failed.join("\n"));
        return;
    };
    let dir =
        Path::new(&std::env::var_os("TURBONNX_FIXTURES").expect("TURBONNX_FIXTURES")).join(model);
    let s = Session::from_path(&dir.join("model.onnx")).expect("load");
    drop(s.run(fixture_feeds(&s, &dir)).expect("run"));
    let parked = s.arena_stats().expect("slots parked").held as u64;
    assert!(parked >= 30 * MIB as u64, "parked only {parked} bytes");
    let before = rss_now();
    s.trim();
    let after = rss_now();
    let mib = |b: u64| b as f64 / MIB as f64;
    println!(
        "parked {:.1} MiB; RSS {:.1} -> {:.1} MiB across trim",
        mib(parked),
        mib(before),
        mib(after)
    );
    assert!(
        before.saturating_sub(after) >= parked / 2,
        "RSS fell {:.1} MiB across trim, under half the {:.1} MiB parked",
        mib(before.saturating_sub(after)),
        mib(parked)
    );
}
