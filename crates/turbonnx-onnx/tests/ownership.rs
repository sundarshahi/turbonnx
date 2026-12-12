//! The executor moves a value into its last consumer, shape ops relabel an
//! owned buffer instead of copying it, and a model loads without extra
//! copies of its weights.
//!
//! `ops::copied_elements()` counts every element an op copies out of a whole
//! input tensor. Identity copies exactly when its input was lent, not moved,
//! so it doubles as the probe for which values the executor moved.

mod common;

use std::path::PathBuf;
use std::process::Command;
use std::sync::Mutex;

use ndarray::{ArrayD, IxDyn};
use turbonnx_onnx::__private::onnx::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorProto, ValueInfoProto,
};
use turbonnx_onnx::__private::ops;
use turbonnx_onnx::{Session, SessionOptions, Tensor};

/// The copy counter is process-wide: tests that read it run one at a time.
static COUNTER: Mutex<()> = Mutex::new(());

fn node(op: &str, inputs: &[&str], outputs: &[&str]) -> NodeProto {
    NodeProto {
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        op_type: op.to_string(),
        ..Default::default()
    }
}

fn value_info(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    }
}

fn session(
    nodes: Vec<NodeProto>,
    inputs: &[&str],
    outputs: &[&str],
    initializers: Vec<TensorProto>,
) -> Session {
    let graph = GraphProto {
        node: nodes,
        input: inputs.iter().map(|n| value_info(n)).collect(),
        output: outputs.iter().map(|n| value_info(n)).collect(),
        initializer: initializers,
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
    Session::new(model).expect("valid model")
}

fn f32s(shape: &[usize], data: Vec<f32>) -> Tensor {
    Tensor::F32(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data"))
}

fn ramp(shape: &[usize]) -> Tensor {
    let n: usize = shape.iter().product();
    f32s(shape, (0..n).map(|i| i as f32 - 5.0).collect())
}

fn values(t: &Tensor) -> (Vec<usize>, Vec<f32>) {
    match t {
        Tensor::F32(a) => (a.shape().to_vec(), a.iter().copied().collect()),
        other => panic!("expected F32, got {other:?}"),
    }
}

/// Runs `session` once and returns its outputs plus the elements ops copied.
fn run_counted(session: &Session, feeds: Vec<(&str, Tensor)>) -> (Vec<Tensor>, u64) {
    let feeds = feeds.into_iter().map(|(n, t)| (n.to_string(), t)).collect();
    let before = ops::copied_elements();
    let out = session.run(feeds).expect("run");
    let copied = ops::copied_elements() - before;
    (out.into_iter().map(|(_, t)| t).collect(), copied)
}

#[test]
fn identity_and_reshape_reuse_the_buffer() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    let shape = Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[2]), vec![6, 4]).unwrap());
    let s = session(
        vec![
            node("Identity", &["x"], &["a"]),
            node("Reshape", &["a", "shape"], &["b"]),
            node("Relu", &["b"], &["y"]),
        ],
        &["x"],
        &["y"],
        vec![shape.to_proto("shape")],
    );
    let x = ramp(&[2, 3, 4]);
    let (_, want) = values(&x);
    let (out, copied) = run_counted(&s, vec![("x", x)]);
    assert_eq!(copied, 0, "Identity and Reshape must move, not copy");
    let (got_shape, got) = values(&out[0]);
    assert_eq!(got_shape, vec![6, 4]);
    let want: Vec<f32> = want.iter().map(|v| v.max(0.0)).collect();
    assert_eq!(got, want);
}

#[test]
fn shared_value_is_not_moved() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    // `x` feeds two nodes: the first must borrow it (one copy), the last
    // may take it (no copy). Taking it early would starve the second node.
    let s = session(
        vec![
            node("Identity", &["x"], &["a"]),
            node("Identity", &["x"], &["b"]),
        ],
        &["x"],
        &["a", "b"],
        vec![],
    );
    let x = ramp(&[3, 5]);
    let want = values(&x);
    let (out, copied) = run_counted(&s, vec![("x", x)]);
    assert_eq!(
        copied, 15,
        "borrowed by the first Identity, moved into the last"
    );
    assert_eq!(values(&out[0]), want);
    assert_eq!(values(&out[1]), want);
}

/// Sets `DISABLE_OPT_ENV=all` until dropped, a panic included. Hold
/// `COUNTER` while it lives: every test here that builds a session holds it,
/// so none of them sees the variable, and so does
/// `load_peak_rss_is_near_weight_size`, whose children inherit the
/// environment.
struct OptimiserOff;

impl OptimiserOff {
    fn new() -> Self {
        // SAFETY: the variable is only written under `COUNTER`, and every
        // test here that builds or spawns a session holds `COUNTER` too. The
        // one unlocked read is `load_rss_child`'s `var_os(CHILD_ENV)` (run in
        // this binary only under `--ignored`): it goes through std's own
        // environment lock and never reaches a session.
        unsafe { std::env::set_var(turbonnx_onnx::DISABLE_OPT_ENV, "all") };
        OptimiserOff
    }
}

impl Drop for OptimiserOff {
    fn drop(&mut self) {
        // SAFETY: as in `new`.
        unsafe { std::env::remove_var(turbonnx_onnx::DISABLE_OPT_ENV) };
    }
}

#[test]
fn optimiser_off_is_undone_on_panic() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    let r = std::panic::catch_unwind(|| {
        let _off = OptimiserOff::new();
        panic!("session build failed");
    });
    assert!(r.is_err());
    assert_eq!(std::env::var_os(turbonnx_onnx::DISABLE_OPT_ENV), None);
}

#[test]
fn initializer_and_graph_output_never_owned() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    // `w` is an initializer and `t` a graph output that is also read later:
    // both must be lent (each Identity on them copies); `x` is neither, so
    // its one consumer takes it. The optimiser is off for this session, so
    // constant folding leaves `Identity(w)` to run.
    let w = ramp(&[2, 2]);
    let s = {
        let _off = OptimiserOff::new();
        session(
            vec![
                node("Identity", &["w"], &["p"]),
                node("Identity", &["x"], &["t"]),
                node("Identity", &["t"], &["u"]),
            ],
            &["x"],
            &["p", "t", "u"],
            vec![w.to_proto("w")],
        )
    };
    for _ in 0..2 {
        let x = ramp(&[3]);
        let (out, copied) = run_counted(&s, vec![("x", x.clone())]);
        assert_eq!(copied, 4 + 3, "w and t lent, x moved");
        assert_eq!(values(&out[0]), values(&w));
        assert_eq!(values(&out[1]), values(&x));
        assert_eq!(values(&out[2]), values(&x));
    }
}

#[test]
fn same_input_twice_is_borrowed() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    let s = session(
        vec![node("Add", &["x", "x"], &["y"])],
        &["x"],
        &["y"],
        vec![],
    );
    let x = ramp(&[4]);
    let (_, xs) = values(&x);
    let (out, _) = run_counted(&s, vec![("x", x)]);
    let want: Vec<f32> = xs.iter().map(|v| 2.0 * v).collect();
    assert_eq!(values(&out[0]), (vec![4], want));
}

#[test]
fn transpose_output_is_standard_layout() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    // A non-standard Transpose output would force the Reshape after it to
    // copy; a standard one is relabeled in place.
    let shape = Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[1]), vec![6]).unwrap());
    let s = session(
        vec![
            node("Transpose", &["x"], &["t"]),
            node("Reshape", &["t", "shape"], &["y"]),
        ],
        &["x"],
        &["y"],
        vec![shape.to_proto("shape")],
    );
    let (out, copied) = run_counted(&s, vec![("x", ramp(&[2, 3]))]);
    assert_eq!(copied, 0);
    // [[-5,-4,-3],[-2,-1,0]] transposed, row-major.
    assert_eq!(
        values(&out[0]),
        (vec![6], vec![-5.0, -2.0, -4.0, -1.0, -3.0, 0.0])
    );
}

#[test]
fn matmul_and_gemm_never_copy_an_initializer() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    let w = ramp(&[3, 2]);
    let mut gemm = node("Gemm", &["x", "w2"], &["g"]);
    gemm.attribute
        .push(turbonnx_onnx::__private::onnx::AttributeProto {
            name: "transB".to_string(),
            r#type: 2, // INT
            i: 1,
            ..Default::default()
        });
    let s = session(
        vec![node("MatMul", &["x", "w"], &["m"]), gemm],
        &["x"],
        &["m", "g"],
        vec![w.to_proto("w"), ramp(&[2, 3]).to_proto("w2")],
    );
    let (out, copied) = run_counted(&s, vec![("x", ramp(&[1, 3]))]);
    assert_eq!(copied, 0);
    // x = [-5,-4,-3]; w = [[-5,-4],[-3,-2],[-1,0]]; w2^T = w2 = [[-5,-4,-3],[-2,-1,0]]^T.
    assert_eq!(values(&out[0]), (vec![1, 2], vec![40.0, 28.0]));
    assert_eq!(values(&out[1]), (vec![1, 2], vec![50.0, 14.0]));
}

#[test]
fn unsqueeze_squeeze_flatten_reuse_the_buffer() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    let axes = Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[1]), vec![0]).unwrap());
    let s = session(
        vec![
            node("Unsqueeze", &["x", "axes"], &["u"]),
            node("Squeeze", &["u", "axes"], &["q"]),
            node("Flatten", &["q"], &["f"]),
            node("Relu", &["f"], &["y"]),
        ],
        &["x"],
        &["y"],
        vec![axes.to_proto("axes")],
    );
    let x = ramp(&[2, 3, 4]);
    let (_, xs) = values(&x);
    let (out, copied) = run_counted(&s, vec![("x", x)]);
    assert_eq!(
        copied, 0,
        "Unsqueeze, Squeeze and Flatten must move, not copy"
    );
    let want: Vec<f32> = xs.iter().map(|v| v.max(0.0)).collect();
    assert_eq!(values(&out[0]), (vec![2, 12], want));
}

/// A unary op on a value a later node still reads copies it whole first,
/// and that copy is counted; the last reader takes the value and copies
/// nothing.
#[test]
fn unary_on_a_lent_input_counts_its_copy() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    let s = session(
        vec![node("Relu", &["x"], &["r"]), node("Sqrt", &["x"], &["q"])],
        &["x"],
        &["r", "q"],
        vec![],
    );
    let x = ramp(&[2, 3, 4]);
    let (_, xs) = values(&x);
    let (out, copied) = run_counted(&s, vec![("x", x)]);
    assert_eq!(copied, 24, "Relu copies the lent x once; Sqrt owns it");
    let relu: Vec<f32> = xs.iter().map(|v| v.max(0.0)).collect();
    let sqrt: Vec<f32> = xs.iter().map(|v| v.sqrt()).collect();
    assert_eq!(values(&out[0]).1, relu);
    assert_eq!(
        values(&out[1])
            .1
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>(),
        sqrt.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
}

#[test]
fn from_path_closes_the_mapping_before_it_returns() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    // An initializer and a Constant both live in the file; neither may keep
    // the mapping open once the session exists.
    let w = ramp(&[64, 64]);
    let mut constant = node("Constant", &[], &["c"]);
    constant
        .attribute
        .push(turbonnx_onnx::__private::onnx::AttributeProto {
            name: "value".to_string(),
            r#type: 4, // TENSOR
            t: Some(ramp(&[3]).to_proto("")),
            ..Default::default()
        });
    let graph = GraphProto {
        node: vec![
            constant,
            node("Add", &["c", "x"], &["y"]),
            node("Identity", &["w"], &["z"]),
        ],
        input: vec![value_info("x")],
        output: vec![value_info("y"), value_info("z")],
        initializer: vec![w.to_proto("w")],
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
    let dir = tempfile::tempdir().expect("temp dir");
    let path = dir.path().join("model.onnx");
    std::fs::write(&path, prost::Message::encode_to_vec(&model)).expect("write model");

    let s = Session::from_path(&path).expect("from_path");
    assert_eq!(
        turbonnx_onnx::__private::onnx::live_mappings(),
        0,
        "the file is still mapped"
    );

    // The session never reads the file again: it runs after the file is gone.
    std::fs::write(&path, b"").expect("truncate");
    let out = s
        .run(vec![("x".to_string(), ramp(&[3]))])
        .expect("run after truncation");
    assert_eq!(values(&out[0].1), (vec![3], vec![-10.0, -8.0, -6.0]));
    assert_eq!(values(&out[1].1), values(&w));
}

/// Set by `load_peak_rss_is_near_weight_size` for the child it spawns.
const CHILD_ENV: &str = "TURBONNX_OWNERSHIP_LOAD_CHILD";
/// Set beside `CHILD_ENV`: the child loads with `SessionOptions::prefer_speed(true)`.
const PREFER_SPEED_ENV: &str = "TURBONNX_OWNERSHIP_LOAD_PREFER_SPEED";

/// The child half of the load test: loads one model and prints its peak.
/// A no-op unless the parent set `CHILD_ENV`.
#[test]
#[ignore = "spawned by load_peak_rss_is_near_weight_size"]
fn load_rss_child() {
    let Some(path) = std::env::var_os(CHILD_ENV) else {
        return;
    };
    let fast = std::env::var_os(PREFER_SPEED_ENV).is_some();
    let opts = SessionOptions::default().prefer_speed(fast);
    let session = Session::from_path_with_options(&PathBuf::from(path), opts).expect("load");
    println!(
        "LOAD_MAX_RSS={}",
        common::peak_rss_bytes().expect("the load-peak bar is measured on Unix only")
    );
    drop(session);
}

/// `$TURBONNX_FIXTURES`.
fn fixtures_root() -> PathBuf {
    std::env::var_os("TURBONNX_FIXTURES")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect("TURBONNX_FIXTURES is unset or empty")
}

/// The load peak of `model` in a fresh child process, with `prefer_speed` as given.
fn child_load_peak(model: &std::path::Path, prefer_speed: bool) -> u64 {
    let mut cmd = Command::new(std::env::current_exe().expect("test binary path"));
    cmd.args(["--exact", "load_rss_child", "--ignored", "--nocapture"])
        .env(CHILD_ENV, model);
    if prefer_speed {
        cmd.env(PREFER_SPEED_ENV, "1");
    } else {
        cmd.env_remove(PREFER_SPEED_ENV);
    }
    let out = cmd.output().expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{model:?} child failed: {stdout}");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("LOAD_MAX_RSS="))
        .unwrap_or_else(|| panic!("{model:?}: no LOAD_MAX_RSS in {stdout}"))
        .trim()
        .parse()
        .expect("integer")
}

/// The load bar over `weights` bytes: the weights, and 0.3x them + 30 MiB of slack.
fn load_bar(weights: u64) -> u64 {
    weights * 13 / 10 + (30 << 20)
}

fn mib(b: u64) -> f64 {
    b as f64 / 1048576.0
}

#[test]
#[ignore = "needs TURBONNX_FIXTURES (auraface, stt_int8); run with --release"]
fn load_peak_rss_is_near_weight_size() {
    // Held so the children it spawns never inherit `OptimiserOff`'s variable.
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    let root = fixtures_root();
    let mut over = Vec::new();
    for name in ["auraface", "stt_int8"] {
        let model = root.join(name).join("model.onnx");
        // The file holds the weights plus a little protobuf framing, so
        // its size is a (slightly generous) stand-in for the weight bytes.
        let weights = std::fs::metadata(&model).expect("fixture model").len();
        let rss = child_load_peak(&model, false);
        let bar = load_bar(weights);
        println!(
            "{name}: load peak {:.1} MiB, weights {:.1} MiB, bar {:.1} MiB",
            mib(rss),
            mib(weights),
            mib(bar)
        );
        if rss > bar {
            over.push(format!(
                "{name}: load peak {:.1} MiB > 1.3 x {:.1} MiB + 30 MiB",
                mib(rss),
                mib(weights)
            ));
        }
    }
    // Both models are measured before failing, so a revert shows both.
    assert!(over.is_empty(), "{over:?}");
}

/// AuraFace with `prefer_speed` loads and runs under a memory budget of 1.2x its own load peak
/// (`SessionOptions::max_session_bytes`).
#[test]
#[ignore = "needs TURBONNX_FIXTURES (auraface); run with --release"]
fn auraface_prefer_speed_fits_a_budget_of_its_load_peak() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    let dir = fixtures_root().join("auraface");
    let model = dir.join("model.onnx");
    let peak = child_load_peak(&model, true);
    let limit = peak * 12 / 10;
    let opts = SessionOptions::default()
        .prefer_speed(true)
        .max_session_bytes(Some(limit));
    let s = Session::from_path_with_options(&model, opts).expect("load within the budget");
    let held = s.budget_used().expect("a budget");
    let input = common::read_pb(dir.join("test_data_set_0").join("input_0.pb"));
    let name = s.input_names().remove(0);
    s.run(vec![(name, input)]).expect("run within the budget");
    println!(
        "auraface prefer_speed: load peak {:.1} MiB, budget {:.1} MiB, held after load {:.1} MiB",
        mib(peak),
        mib(limit),
        mib(held as u64)
    );
}

/// AuraFace with `prefer_speed(true)` loads within `load_peak_rss_is_near_weight_size`'s bar
/// plus what prefer_speed adds over the default plan: 7/9 of the f32 weight bytes of the convs
/// it holds in Winograd's form and the default plan does not (both sets from the real plans,
/// `Session::winograd_weights`), since U's first nine planes take W's own buffer and only
/// planes 9-15 are new. The default plan's own U is already inside the default bar.
/// Winograd runs on aarch64 only: elsewhere both plans hold no U.
#[test]
#[cfg(target_arch = "aarch64")]
#[ignore = "needs TURBONNX_FIXTURES (auraface); run with --release"]
fn prefer_speed_load_peak_is_near_weights_and_u() {
    use std::collections::HashSet;
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    let model = fixtures_root().join("auraface").join("model.onnx");
    let weights = std::fs::metadata(&model).expect("fixture model").len();
    let held = |fast: bool| {
        let opts = SessionOptions::default().prefer_speed(fast);
        Session::from_path_with_options(&model, opts)
            .expect("load auraface")
            .winograd_weights()
    };
    let default: HashSet<String> = held(false).into_iter().map(|(w, _)| w).collect();
    let added: Vec<(String, usize)> = held(true)
        .into_iter()
        .filter(|(w, _)| !default.contains(w))
        .collect();
    assert!(
        !added.is_empty(),
        "prefer_speed holds no conv the default plan does not"
    );
    let added_bytes = added.iter().map(|(_, n)| *n as u64 * 4).sum::<u64>();
    let u_beyond_w = added_bytes / 9 * 7;
    let rss = child_load_peak(&model, true);
    let bar = load_bar(weights) + u_beyond_w;
    println!(
        "auraface prefer_speed: load peak {:.1} MiB, bar {:.1} MiB (1.3 x {:.1} MiB + 30 MiB + \
         7/9 of {} added convs' {:.1} MiB)",
        mib(rss),
        mib(bar),
        mib(weights),
        added.len(),
        mib(added_bytes)
    );
    assert!(
        rss <= bar,
        "auraface prefer_speed: load peak {:.1} MiB > bar {:.1} MiB",
        mib(rss),
        mib(bar)
    );
}

/// A binary op copies a strided F32 operand to standard layout once and takes the run kernel,
/// instead of the per-element general path: one copy of that operand's elements, lent or owned.
/// A broadcast the run kernel cannot take copies nothing.
#[test]
fn strided_binary_operand_is_copied_once() {
    let _guard = COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    let base = ArrayD::from_shape_vec(IxDyn(&[5, 3, 8]), (0..120).map(|v| v as f32).collect())
        .expect("shape");
    let strided = Tensor::F32(base.view().permuted_axes(IxDyn(&[1, 0, 2])).to_owned());
    let row = f32s(&[8], vec![0.5; 8]);
    let proto = node("Add", &["a", "b"], &["y"]);
    let add = ops::Node::new("Add", 13, &proto);
    for owned in [false, true] {
        let a = if owned {
            std::borrow::Cow::Owned(strided.clone())
        } else {
            std::borrow::Cow::Borrowed(&strided)
        };
        let before = ops::copied_elements();
        let y =
            ops::run_op(&add, vec![Some(a), Some(std::borrow::Cow::Borrowed(&row))]).expect("add");
        assert_eq!(ops::copied_elements() - before, 120, "owned {owned}");
        let (shape, v) = values(&y[0]);
        assert_eq!(shape, [3, 5, 8]);
        assert_eq!(v[..3], [0.5, 1.5, 2.5]);
        assert_eq!(v[8], 24.5, "owned {owned}: row 1 of the permuted operand");
    }
    // A broadcast with more than three runs takes the general path, which reads the strided
    // operand as it is: no copy.
    let base = ArrayD::from_shape_vec(IxDyn(&[8, 1, 3, 2]), (0..48).map(|v| v as f32).collect())
        .expect("shape");
    let strided = Tensor::F32(base.view().permuted_axes(IxDyn(&[2, 1, 0, 3])).to_owned());
    let other = f32s(&[1, 5, 8, 1], vec![0.5; 40]);
    let before = ops::copied_elements();
    let y = ops::run_op(
        &add,
        vec![
            Some(std::borrow::Cow::Borrowed(&strided)),
            Some(std::borrow::Cow::Borrowed(&other)),
        ],
    )
    .expect("add");
    assert_eq!(ops::copied_elements() - before, 0, "general broadcast");
    assert_eq!(values(&y[0]).0, [3, 5, 8, 2]);
}
