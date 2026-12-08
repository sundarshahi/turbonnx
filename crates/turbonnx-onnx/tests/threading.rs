//! A session's threading: its outputs are the same bits at any thread count, a session on one
//! thread runs on that thread alone, and a run on a multi-thread pool leaves no work behind.
//!
//! The model touches every path Task 8b threads or moved: Conv (the threaded im2col and
//! gemm), MaxPool read in place, a batched MatMul (rayon tasks) and DynamicQuantizeLinear (the
//! threaded range and quantise passes).

use std::process::Command;

use ndarray::{ArrayD, IxDyn};
use turbonnx_onnx::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, ValueInfoProto,
};
use turbonnx_onnx::{Session, Tensor};

/// Set by the parent test in the child it spawns: the child's own `RAYON_NUM_THREADS`.
const CHILD_ENV: &str = "TURBONNX_THREADING_CHILD";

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
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn f32s(shape: &[usize], seed: u64) -> Tensor {
    let n = shape.iter().product();
    Tensor::F32(ArrayD::from_shape_vec(IxDyn(shape), values(n, seed)).expect("shape"))
}

/// x `[1, 16, 64, 64]` -> Conv 3x3 (32 filters, pad 1) -> MaxPool 2x2 stride 1 with only
/// trailing pads -> `[32, 64, 64]` -> MatMul with itself (32 batched 64x64x64) -> mm, and
/// DynamicQuantizeLinear(mm) -> q, q_scale, q_zero.
fn session() -> Session {
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let shape = Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[3]), vec![32, 64, 64]).expect("shape"));
    let graph = GraphProto {
        node: vec![
            node(
                "Conv",
                &["x", "w", "b"],
                &["c"],
                vec![ints("kernel_shape", &[3, 3]), ints("pads", &[1, 1, 1, 1])],
            ),
            node(
                "MaxPool",
                &["c"],
                &["p"],
                vec![ints("kernel_shape", &[2, 2]), ints("pads", &[0, 0, 1, 1])],
            ),
            node("Reshape", &["p", "shape"], &["r"], vec![]),
            node("MatMul", &["r", "r"], &["mm"], vec![]),
            node(
                "DynamicQuantizeLinear",
                &["mm"],
                &["q", "q_scale", "q_zero"],
                vec![],
            ),
        ],
        input: vec![vi("x")],
        output: ["mm", "q", "q_scale", "q_zero"].map(vi).to_vec(),
        initializer: vec![
            f32s(&[32, 16, 3, 3], 2).to_proto("w"),
            f32s(&[32], 3).to_proto("b"),
            shape.to_proto("shape"),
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

/// Every output's bytes, in graph-output order.
fn run_bytes(session: &Session) -> Vec<Vec<u8>> {
    let out = session
        .run(vec![("x".to_string(), f32s(&[1, 16, 64, 64], 1))])
        .expect("run");
    out.iter().map(|(name, t)| t.to_pb_bytes(name)).collect()
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
}

/// The same bytes from a plain thread (the session hands the run to the global pool) and from
/// inside pools of 1, 8 and 3 threads (the run stays on the calling worker).
#[test]
fn threads_do_not_change_bits() {
    let session = session();
    let want = run_bytes(&session);
    for threads in [1, 8, 3] {
        let got = pool(threads).install(|| run_bytes(&session));
        assert!(got == want, "outputs differ at {threads} threads");
    }
    let from_thread =
        std::thread::scope(|s| s.spawn(|| run_bytes(&session)).join()).expect("thread");
    assert!(from_thread == want, "outputs differ from a fresh thread");
}

/// Microseconds of CPU: the whole process's (every thread) and the calling thread's.
fn cpu_us() -> (i64, i64) {
    // SAFETY: both calls only write the plain-integer C structs handed to them, and an
    // all-zero value is valid for each.
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, &mut usage), 0);
        let mut ts: libc::timespec = std::mem::zeroed();
        assert_eq!(
            libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts),
            0
        );
        // `tv_usec` is i32 on macOS and i64 on Linux.
        #[allow(clippy::useless_conversion)]
        let tv = |t: libc::timeval| t.tv_sec * 1_000_000 + i64::from(t.tv_usec);
        (
            tv(usage.ru_utime) + tv(usage.ru_stime),
            ts.tv_sec * 1_000_000 + ts.tv_nsec / 1000,
        )
    }
}

/// The child half of the thread tests: with the parent's `RAYON_NUM_THREADS`, runs the model
/// and prints the CPU time this thread spent in the runs, the CPU time every other thread
/// spent meanwhile, and the CPU time every thread spent in the 200 ms after the last run
/// returned. A no-op unless the parent set `CHILD_ENV`.
#[test]
#[ignore = "spawned by one_thread_means_one_thread"]
fn thread_cpu_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let session = session();
    run_bytes(&session);
    // Let the pool's workers park after the warm-up.
    std::thread::sleep(std::time::Duration::from_millis(200));
    let (proc0, own0) = cpu_us();
    for _ in 0..10 {
        run_bytes(&session);
    }
    let (proc1, own1) = cpu_us();
    std::thread::sleep(std::time::Duration::from_millis(200));
    let (proc2, own2) = cpu_us();
    println!("OWN_US={}", own1 - own0);
    println!("OTHER_US={}", (proc1 - proc0) - (own1 - own0));
    println!("AFTER_US={}", (proc2 - proc1) - (own2 - own1).max(0));
}

/// CPU microseconds the child reported: (own, other threads during the runs, every other
/// thread after them).
fn child_cpu(threads: &str) -> (i64, i64, i64) {
    let exe = std::env::current_exe().expect("test binary path");
    let out = Command::new(exe)
        .args(["--exact", "thread_cpu_child", "--ignored", "--nocapture"])
        .env(CHILD_ENV, "1")
        .env("RAYON_NUM_THREADS", threads)
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "child failed: {stdout}");
    let field = |key: &str| -> i64 {
        stdout
            .lines()
            .find_map(|l| l.strip_prefix(key))
            .unwrap_or_else(|| panic!("no {key} in {stdout}"))
            .trim()
            .parse()
            .expect("integer")
    };
    (field("OWN_US="), field("OTHER_US="), field("AFTER_US="))
}

/// `RAYON_NUM_THREADS=1`: every op runs on the calling thread, none on the pool's one worker,
/// so the other threads' CPU time during ten runs is noise next to the runs'. The same probe
/// at 4 threads must see the workers' time, so it can see a leak. After a run returns, no
/// thread keeps working: at 4 threads, the 200 ms after the last run cost under 20 ms of CPU
/// (rayon's own idle workers spin briefly before they sleep; nothing in turbonnx spins).
#[test]
fn one_thread_means_one_thread() {
    let (own, other, _) = child_cpu("1");
    println!("1 thread: own {own} us, other threads {other} us");
    assert!(
        own > 20_000,
        "the runs took too little CPU to judge: {own} us"
    );
    assert!(
        other * 50 < own,
        "with one thread, other threads spent {other} us beside the runs' {own} us"
    );

    let (own, other, after) = child_cpu("4");
    println!("4 threads: own {own} us, other threads {other} us, after the runs {after} us");
    assert!(
        other > own,
        "at 4 threads the workers should do most of the work: own {own} us, other {other} us"
    );
    assert!(
        after < 20_000,
        "threads kept working after the run returned: {after} us in 200 ms"
    );
}
