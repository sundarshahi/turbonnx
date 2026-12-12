//! A session's threading: its outputs are the same bits at any thread count, a session on one
//! thread runs on that thread alone, and a run on a multi-thread pool leaves no work behind.
//!
//! The model touches every path Task 8b threads or moved: Conv (the threaded im2col and
//! gemm), MaxPool read in place, a batched MatMul (rayon tasks) and DynamicQuantizeLinear (the
//! threaded range and quantise passes).
//!
//! The tests take `SERIAL` so the process-wide counters they read (`handed_off_runs`,
//! `copied_elements`, the in-flight run count behind the hand-off) see only their own runs.
#![cfg(unix)]

#[cfg(unix)]
use std::process::Command;
use std::sync::Mutex;

use ndarray::{ArrayD, IxDyn};
use turbonnx_onnx::__private::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, ValueInfoProto,
};
use turbonnx_onnx::__private::ops::{copied_elements, direct_window_runs};
use turbonnx_onnx::session::handed_off_runs;
use turbonnx_onnx::{Session, Tensor};

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Set by the parent test in the child it spawns: the child's own `RAYON_NUM_THREADS`.
#[cfg(unix)]
const CHILD_ENV: &str = "TURBONNX_THREADING_CHILD";

/// CPU microseconds the child's calling thread spends in its runs.
#[cfg(unix)]
const CPU_TARGET_US: i64 = 50_000;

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
/// DynamicQuantizeLinear(mm) -> q, q_scale, q_zero. `seed` picks the weights.
fn session_seeded(seed: u64) -> Session {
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
            f32s(&[32, 16, 3, 3], seed).to_proto("w"),
            f32s(&[32], seed + 1).to_proto("b"),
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

fn session() -> Session {
    session_seeded(2)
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
    let _serial = serial();
    let session = session();
    let handed = handed_off_runs();
    let want = run_bytes(&session);
    // A lone run from a plain thread goes to a pool worker when the pool has more than one.
    let lone = u64::from(rayon::current_num_threads() > 1);
    assert_eq!(handed_off_runs() - handed, lone, "lone run hand-off");
    for threads in [1, 8, 3] {
        let handed = handed_off_runs();
        let got = pool(threads).install(|| run_bytes(&session));
        assert!(got == want, "outputs differ at {threads} threads");
        assert_eq!(handed_off_runs(), handed, "a run on a worker stays there");
    }
    // Every run before has ended, so this one is lone again and goes to a worker too.
    let handed = handed_off_runs();
    let from_thread =
        std::thread::scope(|s| s.spawn(|| run_bytes(&session)).join()).expect("thread");
    assert!(from_thread == want, "outputs differ from a fresh thread");
    assert_eq!(
        handed_off_runs() - handed,
        lone,
        "a later lone run hand-off"
    );
}

/// Microseconds of CPU: the whole process's (every thread) and the calling thread's.
/// Unix only (`getrusage`, `CLOCK_THREAD_CPUTIME_ID`), as are the tests that read it.
#[cfg(unix)]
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
#[cfg(unix)]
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
    let (handed0, (proc0, own0)) = (handed_off_runs(), cpu_us());
    // Enough runs for the calling thread to spend `CPU_TARGET_US`, on any machine.
    let mut runs = 0;
    while runs < 10 || (cpu_us().1 - own0 < CPU_TARGET_US && runs < 10_000) {
        run_bytes(&session);
        runs += 1;
    }
    let (proc1, own1) = cpu_us();
    println!("RUNS={runs}");
    println!("HANDED={}", handed_off_runs() - handed0);
    std::thread::sleep(std::time::Duration::from_millis(200));
    let (proc2, own2) = cpu_us();
    println!("OWN_US={}", own1 - own0);
    println!("OTHER_US={}", (proc1 - proc0) - (own1 - own0));
    println!("AFTER_US={}", (proc2 - proc1) - (own2 - own1).max(0));
}

/// What the child reported: CPU microseconds (own, other threads during the runs, every
/// other thread after them), and its runs and how many of them went to a pool worker.
#[cfg(unix)]
struct Child {
    own: i64,
    other: i64,
    after: i64,
    runs: i64,
    handed: i64,
}

#[cfg(unix)]
fn child(threads: &str) -> Child {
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
    Child {
        own: field("OWN_US="),
        other: field("OTHER_US="),
        after: field("AFTER_US="),
        runs: field("RUNS="),
        handed: field("HANDED="),
    }
}

/// `RAYON_NUM_THREADS=1`: every op runs on the calling thread and no run is handed to the
/// pool's one worker; while the caller spends `CPU_TARGET_US` in its runs, every other thread
/// together spends under 1 ms (measured: single-digit us). The same probe at 4 threads must
/// see the workers' time, so it can see a leak, and every lone run goes to a worker. After a
/// run returns, no thread keeps working: at 4 threads, the 200 ms after the last run cost
/// under 20 ms of CPU (rayon's own idle workers spin briefly before they sleep; nothing in
/// turbonnx spins).
#[cfg(unix)]
#[test]
fn one_thread_means_one_thread() {
    let c = child("1");
    println!(
        "1 thread: {} runs, own {} us, other threads {} us",
        c.runs, c.own, c.other
    );
    assert!(
        c.own >= CPU_TARGET_US,
        "the runs took too little CPU to judge: {} us",
        c.own
    );
    // On Linux too, `getrusage`'s utime + stime sum to the scheduler's exact runtime
    // (`cputime_adjust` rescales only the split between them), as precise as
    // CLOCK_THREAD_CPUTIME_ID, so `other` carries microseconds of rounding there as well.
    // Not yet run on Linux (no local Linux host; CI's ubuntu row runs it).
    assert!(
        c.other < 1_000,
        "with one thread, other threads spent {} us beside the runs' {} us",
        c.other,
        c.own
    );
    assert_eq!(c.handed, 0, "with one thread no run goes to a worker");

    let c = child("4");
    println!(
        "4 threads: {} runs, own {} us, other threads {} us, after the runs {} us",
        c.runs, c.own, c.other, c.after
    );
    assert!(
        c.other > c.own,
        "at 4 threads the workers should do most of the work: own {} us, other {} us",
        c.own,
        c.other
    );
    assert_eq!(
        c.handed, c.runs,
        "at 4 threads every lone run goes to a worker"
    );
    assert!(
        c.after < 20_000,
        "threads kept working after the run returned: {} us in 200 ms",
        c.after
    );
}

/// Several callers at once: one session shared by two threads and a second session shared by
/// two more, all running together. Every caller gets the serial run's bytes, and its own
/// `direct_window_runs` count (per calling thread, even when its nodes ran on a pool worker),
/// and the copies all of them make add up to the serial runs' copies. Runs that overlap
/// another stay on their callers' threads.
#[test]
fn concurrent_runs_match_serial() {
    let _serial = serial();
    let sessions = [session_seeded(2), session_seeded(7)];
    // Serial: bytes, direct-kernel runs and copied elements per run of each session.
    let serial: Vec<(Vec<Vec<u8>>, u64, u64)> = sessions
        .iter()
        .map(|s| {
            let (direct, copied) = (direct_window_runs(), copied_elements());
            let bytes = run_bytes(s);
            (
                bytes,
                direct_window_runs() - direct,
                copied_elements() - copied,
            )
        })
        .collect();
    assert!(serial[0].0 != serial[1].0, "the two sessions must differ");
    assert!(
        serial.iter().all(|s| s.1 > 0),
        "the model must count a direct kernel"
    );
    const RUNS: u64 = 6;
    let (copied, handed) = (copied_elements(), handed_off_runs());
    let start = std::sync::Barrier::new(4);
    std::thread::scope(|scope| {
        let callers: Vec<_> = [0, 0, 1, 1]
            .into_iter()
            .map(|k| {
                let (session, want, start) = (&sessions[k], &serial[k], &start);
                scope.spawn(move || {
                    start.wait();
                    let direct = direct_window_runs();
                    for i in 0..RUNS {
                        assert!(run_bytes(session) == want.0, "session {k} run {i} differs");
                    }
                    assert_eq!(direct_window_runs() - direct, RUNS * want.1, "session {k}");
                })
            })
            .collect();
        for c in callers {
            c.join().expect("caller");
        }
    });
    let want_copied = 2 * RUNS * (serial[0].2 + serial[1].2);
    assert_eq!(copied_elements() - copied, want_copied, "copied elements");
    // A run that overlaps another stays on its caller's thread, so four callers started
    // together cannot all have handed every run to a worker.
    let handed = handed_off_runs() - handed;
    println!("{handed} of {} concurrent runs handed off", 4 * RUNS);
    assert!(handed < 4 * RUNS, "every overlapping run was handed off");
}

/// The paths Task 8c threads or tiles, past their thresholds: x `[1, 16, 128, 128]` -> Conv
/// 3x3 (32 filters, pad 1; several im2col tiles run in parallel) -> HardSwish (fused into the
/// conv) -> BatchNormalization (the fast kernel) -> Transpose `[0, 2, 3, 1]` (tiled) -> Slice
/// with step -1 on axis 1 -> y; and k `[1, 1024, 4, 4]` -> Conv 3x3 (8 filters, pad 1; a
/// k-bound gemm) -> z. The same bytes on pools of 1, 8 and 3 threads and from a plain thread.
#[test]
fn tiled_paths_do_not_change_bits() {
    let _serial = serial();
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let i64s = |v: &[i64]| {
        Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[v.len()]), v.to_vec()).expect("shape"))
    };
    let conv_attrs = || vec![ints("kernel_shape", &[3, 3]), ints("pads", &[1, 1, 1, 1])];
    let positive = |shape: &[usize], seed| {
        let Tensor::F32(a) = f32s(shape, seed) else {
            unreachable!()
        };
        Tensor::F32(a.mapv(|v| v.abs() + 0.5))
    };
    let graph = GraphProto {
        node: vec![
            node("Conv", &["x", "w", "b"], &["c"], conv_attrs()),
            node("HardSwish", &["c"], &["h"], vec![]),
            node(
                "BatchNormalization",
                &["h", "s", "bb", "m", "v"],
                &["n"],
                vec![],
            ),
            node(
                "Transpose",
                &["n"],
                &["t"],
                vec![ints("perm", &[0, 2, 3, 1])],
            ),
            node("Slice", &["t", "st", "en", "ax", "sp"], &["y"], vec![]),
            node("Conv", &["k", "wk"], &["z"], conv_attrs()),
        ],
        input: vec![vi("x"), vi("k")],
        output: vec![vi("y"), vi("z")],
        initializer: vec![
            f32s(&[32, 16, 3, 3], 11).to_proto("w"),
            f32s(&[32], 12).to_proto("b"),
            f32s(&[32], 13).to_proto("s"),
            f32s(&[32], 14).to_proto("bb"),
            f32s(&[32], 15).to_proto("m"),
            positive(&[32], 16).to_proto("v"),
            i64s(&[-1]).to_proto("st"),
            i64s(&[i64::MIN]).to_proto("en"),
            i64s(&[1]).to_proto("ax"),
            i64s(&[-1]).to_proto("sp"),
            f32s(&[8, 1024, 3, 3], 17).to_proto("wk"),
        ],
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 14,
        }],
        graph: Some(graph),
        ..Default::default()
    };
    let session = Session::new(model).expect("valid model");
    let run = || -> Vec<Vec<u8>> {
        let feed = vec![
            ("x".to_string(), f32s(&[1, 16, 128, 128], 18)),
            ("k".to_string(), f32s(&[1, 1024, 4, 4], 19)),
        ];
        let out = session.run(feed).expect("run");
        out.iter().map(|(name, t)| t.to_pb_bytes(name)).collect()
    };
    let want = run();
    for threads in [1, 8, 3] {
        assert!(
            pool(threads).install(run) == want,
            "outputs differ at {threads} threads"
        );
    }
    let from_thread = std::thread::scope(|s| s.spawn(run).join()).expect("thread");
    assert!(from_thread == want, "outputs differ from a fresh thread");
}

/// `w` as three factors, as even as its primes allow, largest first.
fn three_factors(mut w: usize) -> [usize; 3] {
    let mut primes = Vec::new();
    let mut p = 2;
    while p * p <= w {
        while w.is_multiple_of(p) {
            primes.push(p);
            w /= p;
        }
        p += 1;
    }
    if w > 1 {
        primes.push(w);
    }
    let mut bins = [1usize; 3];
    for &p in primes.iter().rev() {
        *bins.iter_mut().min().expect("three bins") *= p;
    }
    bins.sort_unstable_by(|a, b| b.cmp(a));
    bins
}

/// Work just below, at and above `floor`, either side of the first split (`2 * floor`: 1 part
/// below it, 2 at it) and a size that splits in 4.
fn boundary(floor: usize) -> [usize; 6] {
    [
        floor - 1,
        floor,
        floor + 1,
        2 * floor - 1,
        2 * floor,
        4 * floor + 1,
    ]
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// `f`'s result on a 1-thread pool and on an 8-thread pool, which must be equal.
fn same_at_1_and_8<T: PartialEq + std::fmt::Debug + Send>(what: &str, f: impl Fn() -> T + Sync) {
    let one = pool(1).install(&f);
    let eight = pool(8).install(&f);
    assert!(one == eight, "{what}: 1 and 8 threads differ");
}

/// Every kernel the floor gates, at work just below, at and above its kind's floor (and at
/// two sizes that split): the same bits at 1 and 8 threads.
#[test]
fn floor_boundary_bits_identical() {
    use turbonnx_cpu::par::{Work, floor};
    use turbonnx_cpu::{
        BinOp, Conv2dGeom, Epilogue, MatA, MatB, QA, Sgemm, best_isa, binary_f32,
        classify_broadcast, depthwise_conv2d_f32, dynamic_quantize_linear, layer_norm_welford,
        matmul_f32, pack_b, qgemm,
    };
    let _serial = serial();
    for w in boundary(floor(Work::Macs)) {
        let [m, n, k] = three_factors(w);
        let (a, b) = (values(m * k, 1), values(k * n, 2));
        same_at_1_and_8(&format!("Sgemm {m}x{n}x{k}"), || {
            let mut c = vec![0.0f32; m * n];
            Sgemm {
                m,
                n,
                k,
                alpha: 1.0,
                a: MatA {
                    data: &a,
                    ld: k,
                    trans: false,
                },
                b: MatB::Plain {
                    data: &b,
                    ld: n,
                    trans: false,
                },
                beta: 0.0,
                epilogue: None,
                parallel: true,
            }
            .run(&mut c, n)
            .expect("sgemm");
            bits(&c)
        });
        let qa: Vec<u8> = (0..m * k).map(|i| (i * 37 % 251) as u8).collect();
        let qb: Vec<i8> = (0..k * n).map(|i| (i * 53 % 255) as u8 as i8).collect();
        let packed = pack_b(QA::I8(&qb), k, n).expect("pack");
        same_at_1_and_8(&format!("qgemm {m}x{n}x{k}"), || {
            let mut out = vec![0i32; m * n];
            qgemm(best_isa(), m, QA::U8(&qa), 3, &packed, &[-2], &mut out).expect("qgemm");
            out
        });
        let [c, h, wd] = three_factors(w);
        let g = Conv2dGeom {
            n: 1,
            c,
            h,
            w: wd,
            kh: 1,
            kw: 1,
            sh: 1,
            sw: 1,
            dh: 1,
            dw: 1,
            pad_top: 0,
            pad_left: 0,
            oh: h,
            ow: wd,
        };
        let (x, wt, bias) = (values(w, 3), values(c, 4), values(c, 5));
        same_at_1_and_8(&format!("depthwise {c}x{h}x{wd}"), || {
            let mut y = vec![0.0f32; w];
            depthwise_conv2d_f32(&x, &wt, Some(&bias), None, &g, &Epilogue::Relu, &mut y)
                .expect("depthwise");
            bits(&y)
        });
    }
    // The broadcast Add (a byte-bound pass): the floor in f32 elements.
    let fb = floor(Work::Bytes) / 4;
    for len in boundary(fb) {
        let (a, b) = (values(len, 6), [0.25f32]);
        let bc = classify_broadcast(&[len], &[1], &[len]).expect("broadcast");
        same_at_1_and_8(&format!("Add of {len}"), || {
            let mut out = vec![0.0f32; len];
            binary_f32(BinOp::Add, &a, &b, &bc, &mut out).expect("add");
            bits(&out)
        });
    }
    // The one-row MatMul (decode): column blocks of at least 512, one per floor of n * k.
    for w in boundary(floor(Work::Macs)) {
        for k in [1, 64] {
            let n = w / k;
            let (a, b_t) = (values(k, 10), values(n * k, 11));
            same_at_1_and_8(&format!("matmul 1x{n}x{k}"), || {
                let mut out = vec![0.0f32; n];
                matmul_f32(&a, &b_t, 1, k, n, &mut out).expect("matmul");
                bits(&out)
            });
        }
    }
    // DynamicQuantizeLinear: its min/max is a reduction over thread-dependent blocks.
    for len in boundary(fb) {
        let x = values(len, 12);
        same_at_1_and_8(&format!("DynamicQuantizeLinear of {len}"), || {
            let mut y = vec![0u8; len];
            let (scale, zero) = dynamic_quantize_linear(&x, &mut y).expect("dql");
            (y, scale.to_bits(), zero)
        });
    }
    for w in boundary(floor(Work::Elements)) {
        let [rows, r1, r2] = three_factors(w);
        let row_len = r1 * r2;
        let x = values(w, 7);
        let (scale, bias) = (values(row_len, 8), values(row_len, 9));
        same_at_1_and_8(&format!("LayerNorm {rows}x{row_len}"), || {
            let (mut out, mut mean, mut inv) =
                (vec![0.0f32; w], vec![0.0f32; rows], vec![0.0f32; rows]);
            layer_norm_welford(&x, &scale, Some(&bias), 1e-5, &mut out, &mut mean, &mut inv)
                .expect("layer norm");
            (bits(&out), bits(&mean), bits(&inv))
        });
        let session = softmax_session();
        let feed = Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[rows, row_len]), x.clone()).unwrap());
        same_at_1_and_8(&format!("Softmax {rows}x{row_len}"), || {
            let out = session
                .run(vec![("x".to_string(), feed.clone())])
                .expect("softmax");
            out[0].1.to_pb_bytes("y")
        });
    }
}

/// One Softmax over the last axis (opset 13) of `x` into `y`.
fn softmax_session() -> Session {
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![node("Softmax", &["x"], &["y"], vec![])],
        input: vec![vi("x")],
        output: vec![vi("y")],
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

fn rust_files(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    for entry in std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{dir:?}: {e}")) {
        let path = entry.expect("dir entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
}

/// Every split floor lives in `turbonnx_cpu::par`: no other source declares a const named
/// like one (`*PAR_MIN*`, `*SERIAL_*`, `*TASK_MIN*`, `PAR_WORK`, or `MACS` as a word anywhere
/// in the name, as in `SMALL_GEMM_MACS` or `GEMM_MACS_FLOOR`: a threshold counted in
/// multiply-adds is split policy). A per-unit count named `MACS_PER_*`, such as
/// `MACS_PER_TILE`, is not a threshold and passes, as does `MACS` inside a word (`HMACS`).
#[test]
fn no_split_constant_outside_par() {
    let crates = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut files = Vec::new();
    for dir in ["turbonnx-cpu/src", "turbonnx-onnx/src", "turbonnx-llm/src"] {
        rust_files(&crates.join(dir), &mut files);
    }
    let par_rs = crates.join("turbonnx-cpu/src/par.rs");
    assert!(par_rs.is_file(), "{par_rs:?}");
    assert!(files.len() > 20, "scanned only {} files", files.len());
    let mut bad = Vec::new();
    for file in files
        .iter()
        .filter(|f| !f.ends_with("turbonnx-cpu/src/par.rs"))
    {
        let src = std::fs::read_to_string(file).expect("read source");
        for (i, line) in src.lines().enumerate() {
            let mut l = line.trim_start();
            for vis in ["pub(crate) ", "pub(super) ", "pub "] {
                l = l.strip_prefix(vis).unwrap_or(l);
            }
            let Some(rest) = l.strip_prefix("const ") else {
                continue;
            };
            let name = rest.split(':').next().unwrap_or("").trim();
            let words: Vec<&str> = name.split('_').collect();
            let macs_threshold = words
                .iter()
                .enumerate()
                .any(|(i, w)| *w == "MACS" && words.get(i + 1) != Some(&"PER"));
            let floor_like = ["PAR_MIN", "SERIAL_", "TASK_MIN"]
                .iter()
                .any(|p| name.contains(p))
                || macs_threshold
                || name == "PAR_WORK";
            if floor_like {
                bad.push(format!("{file:?}:{}: const {name}", i + 1));
            }
        }
    }
    assert!(
        bad.is_empty(),
        "split floors outside par.rs (move each into turbonnx_cpu::par; a const that is not \
         split policy must not have MACS as a word unless it is MACS_PER_*, nor contain PAR_MIN, \
         SERIAL_ or TASK_MIN):\n{}",
        bad.join("\n")
    );
}
