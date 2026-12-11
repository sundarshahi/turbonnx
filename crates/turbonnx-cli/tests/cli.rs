//! Black-box CLI tests: every test shells out to the real `turbonnx` binary
//! (never calls `main.rs` functions directly), so they exercise exactly what
//! a user running the CLI would see -- stdout, stderr and the exit code.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

/// `crates/turbonnx-onnx/tests/data/node/test_add`: a vendored ONNX node
/// test for the `Add` op, with `test_data_set_0/{input_0,input_1,output_0}.pb`.
/// Its graph inputs are named `x` and `y`; its sole output is `sum`.
const TEST_ADD_MODEL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../turbonnx-onnx/tests/data/node/test_add/model.onnx"
);
const TEST_ADD_DATA: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../turbonnx-onnx/tests/data/node/test_add/test_data_set_0"
);

fn test_add_input(i: usize) -> PathBuf {
    Path::new(TEST_ADD_DATA).join(format!("input_{i}.pb"))
}

fn test_add_output(i: usize) -> PathBuf {
    Path::new(TEST_ADD_DATA).join(format!("output_{i}.pb"))
}

/// A fresh, empty temp dir for one test, under `std::env::temp_dir()`,
/// namespaced by pid and test name so parallel `cargo test` runs never
/// collide. Removed by `Drop`, so a test still cleans up on an early
/// `assert!` panic.
struct TempDir(PathBuf);

impl TempDir {
    fn new(test_name: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!(
            "turbonnx-cli-test-{}-{test_name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("create {dir:?}: {e}"));
        TempDir(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn turbonnx(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_turbonnx"))
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("spawning turbonnx {args:?}: {e}"))
}

/// `turbonnx` with extra environment variables and, optionally, a working
/// directory.
fn turbonnx_in(args: &[&str], env: &[(&str, &str)], cwd: Option<&Path>) -> Output {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_turbonnx"));
    cmd.args(args).envs(env.iter().copied());
    if let Some(dir) = cwd {
        cmd.current_dir(dir);
    }
    cmd.output()
        .unwrap_or_else(|e| panic!("spawning turbonnx {args:?}: {e}"))
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

#[test]
fn version_prints_semver() {
    let output = turbonnx(&["--version"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    assert!(
        stdout(&output).starts_with("turbonnx 0.3.0"),
        "got stdout: {:?}",
        stdout(&output)
    );
}

#[test]
fn info_json_lists_ops() {
    let output = turbonnx(&["info", TEST_ADD_MODEL, "--json"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap_or_else(|e| {
        panic!("invalid JSON ({e}): {:?}", stdout(&output));
    });
    assert_eq!(json["ops"], serde_json::json!({"Add": 1}));
}

#[test]
fn run_writes_output_pb() {
    let tmp = TempDir::new("run_writes_output_pb");
    let input_x = format!("x={}", test_add_input(0).display());
    let input_y = format!("y={}", test_add_input(1).display());
    let output = turbonnx(&[
        "run",
        TEST_ADD_MODEL,
        "--input",
        &input_x,
        "--input",
        &input_y,
        "--out",
        &tmp.path().display().to_string(),
    ]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));

    let written = tmp.path().join("sum.pb");
    let got_bytes = std::fs::read(&written).unwrap_or_else(|e| panic!("read {written:?}: {e}"));
    let want_bytes = std::fs::read(test_add_output(0)).expect("vendored output_0.pb exists");
    // Not a raw byte comparison: prost encodes repeated scalar fields
    // packed (proto3's default), while the vendored fixture was written
    // unpacked -- both are valid wire encodings of the same dims, so the
    // bytes differ even on a correct run. Decode both through the engine's
    // own `TensorProto` round-trip and compare values instead.
    let got = turbonnx_onnx::Tensor::from_pb_bytes(&got_bytes).expect("written file decodes");
    let want = turbonnx_onnx::Tensor::from_pb_bytes(&want_bytes).expect("fixture file decodes");
    assert_eq!(got.shape(), want.shape());
    match (&got, &want) {
        (turbonnx_onnx::Tensor::F32(g), turbonnx_onnx::Tensor::F32(w)) => {
            for (i, (gv, wv)) in g.iter().zip(w.iter()).enumerate() {
                assert!((gv - wv).abs() <= 1e-5, "element {i}: got {gv}, want {wv}");
            }
        }
        other => panic!("expected two F32 tensors, got {other:?}"),
    }
}

#[test]
fn unsupported_op_exits_3() {
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/unsupported_foo.onnx"
    );
    // Generated once with:
    //   tools/.venv/bin/python -I -c "
    //   import onnx
    //   from onnx import helper, TensorProto
    //   node = helper.make_node('Foo', ['x'], ['y'])
    //   graph = helper.make_graph(
    //       [node], 'foo_graph',
    //       [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
    //       [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])],
    //   )
    //   model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 14)])
    //   model.ir_version = 10
    //   onnx.save(model, 'crates/turbonnx-cli/tests/data/unsupported_foo.onnx')
    //   "
    // A one-node, one-input, one-output synthetic model naming an op
    // ("Foo") turbonnx never supports, so `run` always exits 3 on it --
    // a few hundred bytes, no real model content.
    let output = turbonnx(&["run", model]);
    assert_eq!(output.status.code(), Some(3), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("Foo"),
        "stderr does not name the unsupported op: {}",
        stderr(&output)
    );
}

#[test]
fn bench_unsupported_op_exits_3() {
    // Same synthetic model as `unsupported_op_exits_3` (see its comment
    // for the generating snippet): `bench` rejects an unsupported op the
    // same way `run` does, before it ever gets to timing anything.
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/unsupported_foo.onnx"
    );
    let output = turbonnx(&["bench", model]);
    assert_eq!(output.status.code(), Some(3), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("Foo"),
        "stderr does not name the unsupported op: {}",
        stderr(&output)
    );
}

#[test]
fn bad_args_exit_2() {
    let output = turbonnx(&["run"]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
}

#[test]
fn bench_iters_zero_exits_2() {
    // `--iters 0` is a usage error (clap rejects it via a ranged value
    // parser), not a runtime error: nothing valid to time with zero
    // iterations.
    let output = turbonnx(&["bench", TEST_ADD_MODEL, "--iters", "0"]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
}

#[test]
fn bench_json_has_median() {
    let output = turbonnx(&["bench", TEST_ADD_MODEL, "--iters", "3", "--json"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).unwrap_or_else(|e| {
        panic!("invalid JSON ({e}): {:?}", stdout(&output));
    });
    let median = json["median_ms"].as_f64().expect("median_ms is a number");
    assert!(median >= 0.0, "median_ms {median} is negative");
    assert_eq!(json["iters"], 3);
    assert!(json["p90_ms"].is_number());
    assert!(json["warmup"].is_number());
}

fn bench_json(args: &[&str]) -> serde_json::Value {
    let output = turbonnx(args);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    serde_json::from_str(&stdout(&output))
        .unwrap_or_else(|e| panic!("invalid JSON ({e}): {:?}", stdout(&output)))
}

/// `--prefer-speed` builds the session with `SessionOptions::prefer_speed(true)` and times it;
/// `--json` reports the option the session was built with.
#[test]
fn bench_prefer_speed_runs() {
    let json = bench_json(&[
        "bench",
        TEST_ADD_MODEL,
        "--iters",
        "2",
        "--prefer-speed",
        "--json",
    ]);
    assert!(json["median_ms"].as_f64().expect("median_ms") >= 0.0);
    assert_eq!(json["prefer_speed"], true);
    let json = bench_json(&["bench", TEST_ADD_MODEL, "--iters", "2", "--json"]);
    assert_eq!(json["prefer_speed"], false);
}

#[test]
fn bench_profile_json_has_op_table_and_rss() {
    let json = bench_json(&[
        "bench",
        TEST_ADD_MODEL,
        "--iters",
        "3",
        "--profile",
        "--json",
    ]);
    let profile = json["profile"].as_array().expect("profile is an array");
    let add = profile
        .iter()
        .find(|row| row["op_type"] == "Add")
        .unwrap_or_else(|| panic!("no Add row in {profile:?}"));
    assert_eq!(add["nodes"], 1);
    assert!(add["median_ms"].as_f64().expect("median_ms") >= 0.0);
    assert!(add["percent"].is_number());
    // One row per executed node, in run order.
    let nodes = json["node_profile"]
        .as_array()
        .expect("node_profile is an array");
    assert_eq!(nodes.len(), 1, "{nodes:?}");
    assert_eq!(nodes[0]["op_type"], "Add");
    assert!(nodes[0]["name"].is_string());
    assert!(nodes[0]["median_ms"].as_f64().expect("median_ms") >= 0.0);
    assert!(json["max_rss_bytes"].as_u64().expect("max_rss_bytes") > 0);
    assert!(
        json["load_max_rss_bytes"]
            .as_u64()
            .expect("load_max_rss_bytes")
            > 0
    );
    assert_eq!(json["inputs"], "noise");
}

#[test]
fn bench_inputs_dir_feeds_fixture_tensors() {
    let relu = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../turbonnx-onnx/tests/data/node/test_relu"
    );
    let model = format!("{relu}/model.onnx");
    let dir = TempDir::new("bench_inputs_dir");
    let inputs = dir.path().to_str().expect("utf-8 temp path");

    // An empty dir is an error naming the missing file, never a silent
    // fall-back to noise.
    let output = turbonnx(&["bench", &model, "--iters", "1", "--inputs", inputs]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("input_0.pb"),
        "{}",
        stderr(&output)
    );

    std::fs::copy(
        format!("{relu}/test_data_set_0/input_0.pb"),
        dir.path().join("input_0.pb"),
    )
    .expect("copy input_0.pb");
    let json = bench_json(&[
        "bench", &model, "--iters", "1", "--inputs", inputs, "--json",
    ]);
    assert_eq!(json["inputs"], "fixture");
}

#[test]
fn bench_dims_with_inputs_is_a_usage_error() {
    // `--dims` only sizes noise inputs; with `--inputs` it would be silently
    // ignored, so the two flags conflict (exit 2, naming both).
    let relu = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../turbonnx-onnx/tests/data/node/test_relu"
    );
    let model = format!("{relu}/model.onnx");
    let inputs = format!("{relu}/test_data_set_0");
    let output = turbonnx(&[
        "bench", &model, "--iters", "1", "--inputs", &inputs, "--dims", "n=1",
    ]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    let err = stderr(&output);
    assert!(err.contains("--inputs") && err.contains("--dims"), "{err}");
}

// --- Output-name filesystem safety -----------------------------------------

#[test]
fn run_maps_hostile_output_name_and_stays_inside_out_dir() {
    let tmp = TempDir::new("run_maps_hostile_output_name");
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/hostile_output_name.onnx"
    );
    // Generated once with:
    //   tools/.venv/bin/python -I -c "
    //   import onnx
    //   from onnx import helper, TensorProto
    //   node = helper.make_node('Identity', ['x'], ['../evil/output'])
    //   graph = helper.make_graph(
    //       [node], 'hostile_name_graph',
    //       [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
    //       [helper.make_tensor_value_info('../evil/output', TensorProto.FLOAT, [1])],
    //   )
    //   model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 14)])
    //   model.ir_version = 10
    //   onnx.save(model, 'crates/turbonnx-cli/tests/data/hostile_output_name.onnx')
    //   "
    // One Identity node whose output name is `../evil/output`: every
    // character outside [A-Za-z0-9._-] must map to '_' before the file is
    // written, so this can never escape `--out` (and can't collide with the
    // literal ".." component either).
    let input = format!(
        "x={}",
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/scalar_input.pb")
    );
    let out_arg = tmp.path().display().to_string();
    let output = turbonnx(&["run", model, "--input", &input, "--out", &out_arg]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));

    let mapped = tmp.path().join(".._evil_output.pb");
    assert!(
        mapped.is_file(),
        "expected mapped output file at {mapped:?}; dir contents: {:?}",
        std::fs::read_dir(tmp.path()).map(|rd| rd
            .filter_map(|e| e.ok().map(|e| e.file_name()))
            .collect::<Vec<_>>())
    );

    // No file escaped `--out`: nothing written one level up either.
    let escaped = tmp
        .path()
        .parent()
        .expect("tmp has a parent")
        .join("evil")
        .join("output.pb");
    assert!(
        !escaped.exists(),
        "output escaped the --out dir to {escaped:?}"
    );
}

#[test]
fn run_errors_on_output_name_collision_without_overwriting() {
    let tmp = TempDir::new("run_errors_on_output_name_collision");
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/colliding_output_names.onnx"
    );
    // Generated once with:
    //   tools/.venv/bin/python -I -c "
    //   import onnx
    //   from onnx import helper, TensorProto
    //   n1 = helper.make_node('Identity', ['x'], ['a/b'])
    //   n2 = helper.make_node('Identity', ['x'], ['a_b'])
    //   graph = helper.make_graph(
    //       [n1, n2], 'colliding_names_graph',
    //       [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
    //       [helper.make_tensor_value_info('a/b', TensorProto.FLOAT, [1]),
    //        helper.make_tensor_value_info('a_b', TensorProto.FLOAT, [1])],
    //   )
    //   model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 14)])
    //   model.ir_version = 10
    //   onnx.save(model, 'crates/turbonnx-cli/tests/data/colliding_output_names.onnx')
    //   "
    // Two Identity nodes, outputs "a/b" and "a_b": both map to the
    // filesystem name "a_b", so writing them must error (exit 1) rather
    // than let one silently overwrite the other.
    let input = format!(
        "x={}",
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/scalar_input.pb")
    );
    let out_arg = tmp.path().display().to_string();
    let output = turbonnx(&["run", model, "--input", &input, "--out", &out_arg]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    let err = stderr(&output);
    assert!(
        err.contains("a/b") && err.contains("a_b"),
        "expected both colliding output names on stderr: {err}"
    );

    let entries: Vec<String> = std::fs::read_dir(tmp.path())
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
                .collect()
        })
        .unwrap_or_default();
    assert!(
        entries.is_empty(),
        "expected no output written on a collision, found {entries:?}"
    );
}

#[test]
fn run_rejects_empty_output_name() {
    let tmp = TempDir::new("run_rejects_empty_output_name");
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/empty_output_name.onnx"
    );
    // Generated once with:
    //   tools/.venv/bin/python -I -c "
    //   import onnx
    //   from onnx import helper, TensorProto, numpy_helper
    //   import numpy as np
    //   init = numpy_helper.from_array(np.array([1.0], dtype=np.float32), name='')
    //   graph = helper.make_graph(
    //       [], 'empty_output_name_graph',
    //       [],
    //       [helper.make_tensor_value_info('', TensorProto.FLOAT, [1])],
    //       initializer=[init],
    //   )
    //   model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 14)])
    //   model.ir_version = 10
    //   onnx.save(model, 'crates/turbonnx-cli/tests/data/empty_output_name.onnx')
    //   "
    // No nodes: the graph output is named "" and fed directly from an
    // initializer also named "" (an empty node-output name means "unused"
    // in the engine, so a node can't produce this case -- an initializer
    // can). `map_output_filename("")` is `""`, so without a guard this
    // would silently write a hidden `<out>/.pb` file; `run` must reject it
    // before writing anything instead.
    let out_arg = tmp.path().display().to_string();
    let output = turbonnx(&["run", model, "--out", &out_arg]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        !stderr(&output).is_empty(),
        "expected an error message on stderr"
    );

    let entries: Vec<String> = std::fs::read_dir(tmp.path())
        .map(|rd| {
            rd.filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
                .collect()
        })
        .unwrap_or_default();
    assert!(
        entries.is_empty(),
        "expected no output written for an empty output name, found {entries:?}"
    );
}

#[test]
fn run_errors_on_output_names_differing_only_in_case() {
    let tmp = TempDir::new("run_errors_on_output_names_differing_only_in_case");
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/case_colliding_output_names.onnx"
    );
    // Generated once with:
    //   tools/.venv/bin/python -I -c "
    //   import onnx
    //   from onnx import helper, TensorProto
    //   n1 = helper.make_node('Identity', ['x'], ['Y'])
    //   n2 = helper.make_node('Relu', ['x'], ['y'])
    //   graph = helper.make_graph(
    //       [n1, n2], 'case_colliding_graph',
    //       [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1])],
    //       [helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1]),
    //        helper.make_tensor_value_info('y', TensorProto.FLOAT, [1])],
    //   )
    //   model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 14)])
    //   model.ir_version = 10
    //   onnx.save(model, 'crates/turbonnx-cli/tests/data/case_colliding_output_names.onnx')
    //   "
    // `Y.pb` and `y.pb` are one file on a case-insensitive filesystem
    // (macOS APFS by default), so this must error on every platform.
    let input = format!(
        "x={}",
        concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/scalar_input.pb")
    );
    let out_arg = tmp.path().display().to_string();
    let output = turbonnx(&["run", model, "--input", &input, "--out", &out_arg]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("'Y' and 'y'"),
        "{}",
        stderr(&output)
    );
    assert_eq!(
        std::fs::read_dir(tmp.path())
            .map(|rd| rd.count())
            .unwrap_or(0),
        0
    );
}

#[test]
fn info_lists_unsupported_attributes_and_custom_domains() {
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/unsupported_attrs.onnx"
    );
    // Generated once with:
    //   tools/.venv/bin/python -I -c "
    //   import onnx
    //   from onnx import helper, TensorProto
    //   r = helper.make_node('Resize', ['x', '', 's'], ['r'], mode='linear', antialias=1)
    //   g = helper.make_node('GridSample', ['x', 'g'], ['q'], mode='cubic')
    //   e = helper.make_node('Gelu', ['x'], ['e'], domain='com.microsoft')
    //   graph = helper.make_graph(
    //       [r, g, e], 'unsupported_attrs_graph',
    //       [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 1, 2, 2]),
    //        helper.make_tensor_value_info('s', TensorProto.FLOAT, [4]),
    //        helper.make_tensor_value_info('g', TensorProto.FLOAT, [1, 2, 2, 2])],
    //       [helper.make_tensor_value_info(n, TensorProto.FLOAT, None) for n in ['r', 'q', 'e']],
    //   )
    //   model = helper.make_model(graph, opset_imports=[
    //       helper.make_opsetid('', 20), helper.make_opsetid('com.microsoft', 1)])
    //   model.ir_version = 10
    //   onnx.save(model, 'crates/turbonnx-cli/tests/data/unsupported_attrs.onnx')
    //   "
    let output = turbonnx(&["info", model, "--json"]);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let json: serde_json::Value = serde_json::from_str(&stdout(&output)).expect("JSON");
    assert_eq!(
        json["unsupported"],
        serde_json::json!([
            "Resize (antialias)",
            "GridSample (cubic)",
            "com.microsoft::Gelu"
        ])
    );
    assert_eq!(
        json["ops"],
        serde_json::json!({"GridSample": 1, "Resize": 1, "com.microsoft::Gelu": 1})
    );
    // `run` refuses the same model as unsupported.
    let output = turbonnx(&["run", model]);
    assert_eq!(output.status.code(), Some(3), "stderr: {}", stderr(&output));
}

#[test]
fn info_on_a_missing_model_exits_1() {
    let output = turbonnx(&["info", "/nonexistent/turbonnx/model.onnx"]);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
}

#[test]
fn a_bare_model_file_name_resolves_against_the_working_directory() {
    let tmp = TempDir::new("a_bare_model_file_name");
    std::fs::copy(TEST_ADD_MODEL, tmp.path().join("model.onnx")).expect("copy model");
    let output = turbonnx_in(&["info", "model.onnx"], &[], Some(tmp.path()));
    assert!(output.status.success(), "stderr: {}", stderr(&output));
}

#[test]
fn malformed_input_and_dims_values_are_usage_errors() {
    let output = turbonnx(&["run", TEST_ADD_MODEL, "--input", "x"]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    let output = turbonnx(&["bench", TEST_ADD_MODEL, "--dims", "batch"]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
    let output = turbonnx(&["bench", TEST_ADD_MODEL, "--dims", "batch=two"]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
}

#[test]
fn run_checks_input_names() {
    let x = format!("x={}", test_add_input(0).display());
    let y = format!("y={}", test_add_input(1).display());
    let z = format!("z={}", test_add_input(1).display());
    let cases: [(&[&str], &str); 3] = [
        (
            &["--input", &x, "--input", &y, "--input", &z],
            "invalid input name: z",
        ),
        (
            &["--input", &x, "--input", &x, "--input", &y],
            "input 'x' is fed more than once",
        ),
        (&["--input", &x], "missing input: y"),
    ];
    for (inputs, want) in cases {
        let tmp = TempDir::new("run_checks_input_names");
        let out_arg = tmp.path().display().to_string();
        let mut args = vec!["run", TEST_ADD_MODEL, "--out", &out_arg];
        args.extend_from_slice(inputs);
        let output = turbonnx(&args);
        assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
        assert!(
            stderr(&output).contains(want),
            "want {want:?}: {}",
            stderr(&output)
        );
    }
}

#[test]
fn max_tensor_bytes_env_overrides_the_cap() {
    let tmp = TempDir::new("max_tensor_bytes_env");
    let x = format!("x={}", test_add_input(0).display());
    let y = format!("y={}", test_add_input(1).display());
    let out_arg = tmp.path().display().to_string();
    let args = [
        "run",
        TEST_ADD_MODEL,
        "--input",
        &x,
        "--input",
        &y,
        "--out",
        &out_arg,
    ];
    // test_add's output is 3x4x5 f32 = 240 bytes.
    let output = turbonnx_in(&args, &[("TURBONNX_MAX_TENSOR_BYTES", "64")], None);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("240 bytes exceeds the per-tensor limit of 64 bytes"),
        "{}",
        stderr(&output)
    );
    let output = turbonnx_in(&args, &[("TURBONNX_MAX_TENSOR_BYTES", "240")], None);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
    let output = turbonnx_in(&args, &[("TURBONNX_MAX_TENSOR_BYTES", "lots")], None);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("positive byte count"),
        "{}",
        stderr(&output)
    );
}

/// An int8 packing counts against the cap too, through the CLI:
/// test_matmulinteger's A ([4, 3], 12 bytes) and B ([3, 2]) each pack to 8 x
/// 8, 64 bytes, more than the 32-byte output, so cap 63 refuses a packing
/// (B's is checked first). Which packing is refused, A's alone included, is
/// pinned by ops_quant's `int8_packings_obey_the_tensor_cap`.
#[test]
fn max_tensor_bytes_caps_int8_packings() {
    let tmp = TempDir::new("max_tensor_bytes_packing");
    let dir = Path::new(TEST_ADD_MODEL)
        .parent()
        .and_then(Path::parent)
        .expect("node dir")
        .join("test_matmulinteger");
    let model = dir.join("model.onnx").display().to_string();
    let feeds: Vec<String> = ["A", "B", "a_zero_point", "b_zero_point"]
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let pb = dir.join(format!("test_data_set_0/input_{i}.pb"));
            format!("{name}={}", pb.display())
        })
        .collect();
    let out_arg = tmp.path().display().to_string();
    let mut args = vec!["run", model.as_str(), "--out", out_arg.as_str()];
    for f in &feeds {
        args.extend(["--input", f.as_str()]);
    }
    let output = turbonnx_in(&args, &[("TURBONNX_MAX_TENSOR_BYTES", "63")], None);
    assert_eq!(output.status.code(), Some(1), "stderr: {}", stderr(&output));
    assert!(
        stderr(&output).contains("64 bytes exceeds the per-tensor limit of 63 bytes"),
        "{}",
        stderr(&output)
    );
    let output = turbonnx_in(&args, &[("TURBONNX_MAX_TENSOR_BYTES", "64")], None);
    assert!(output.status.success(), "stderr: {}", stderr(&output));
}

#[test]
fn fetch_bad_layer_ranges_are_usage_errors() {
    for layers in ["1..3", "0..0", "0..x", "3", "-1..2"] {
        let output = turbonnx(&["fetch", "acme/x", "--layers", layers]);
        assert_eq!(
            output.status.code(),
            Some(2),
            "{layers}: {}",
            stderr(&output)
        );
    }
    let output = turbonnx(&["fetch", "acme/x", "--layers", "0..2", "--no-weights"]);
    assert_eq!(output.status.code(), Some(2), "stderr: {}", stderr(&output));
}

#[test]
fn fetch_refuses_a_bad_repo_id_before_touching_disk() {
    let tmp = TempDir::new("fetch_bad_repo");
    let home = tmp.path().to_str().unwrap();
    for repo in ["../evil", "/etc", "acme/../../x"] {
        let output = turbonnx_in(
            &["fetch", repo, "--layers", "0..1"],
            &[("TURBONNX_HOME", home)],
            None,
        );
        assert_eq!(output.status.code(), Some(1), "{repo}: {}", stderr(&output));
        assert!(
            stderr(&output).contains("invalid repo id"),
            "{}",
            stderr(&output)
        );
    }
    assert!(!tmp.path().join("models").exists());
}

/// `--greedy` overrides generation_config.json as a whole, so it cannot be mixed with the
/// sampling flags it would ignore.
#[test]
fn greedy_refuses_sampling_flags() {
    for flag in ["--temperature", "--top-k", "--top-p"] {
        let out = turbonnx(&["generate", "m", "--prompt", "x", "--greedy", flag, "1"]);
        assert_eq!(out.status.code(), Some(2), "{flag}");
    }
}
