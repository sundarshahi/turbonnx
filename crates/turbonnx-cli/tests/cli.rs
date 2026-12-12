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
        stdout(&output).starts_with(concat!("turbonnx ", env!("CARGO_PKG_VERSION"))),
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
    // a measured peak on Unix; null where the OS gives none, never a 0 that reads as one.
    for key in ["max_rss_bytes", "load_max_rss_bytes"] {
        if cfg!(unix) {
            assert!(json[key].as_u64().expect(key) > 0, "{key}: {}", json[key]);
        } else {
            assert!(json[key].is_null(), "{key}: {}", json[key]);
        }
    }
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

/// A tiny random Llama (hidden 8, one layer, vocab 16, words `w0`..`w15`, no end-of-sequence
/// id) with a chat template that prints `enable_thinking` and the tool names.
/// A typo in `TURBONNX_ISA` is an error for the LLM commands too, as for ONNX sessions and
/// `turbonnx isa`, instead of a silent run at `scalar`.
#[test]
fn generate_refuses_a_bad_isa_value() {
    let tmp = TempDir::new("generate_refuses_a_bad_isa_value");
    tiny_llm(tmp.path());
    let m = tmp.path().to_str().unwrap();
    let args = [
        "generate",
        m,
        "--prompt",
        "w7",
        "--max-tokens",
        "2",
        "--greedy",
    ];
    assert!(turbonnx(&args).status.success(), "the model itself runs");
    let out = turbonnx_in(&args, &[("TURBONNX_ISA", "dotprd")], None);
    assert_eq!(out.status.code(), Some(1), "stderr: {}", stderr(&out));
    assert!(
        stderr(&out).contains("TURBONNX_ISA=dotprd"),
        "{}",
        stderr(&out)
    );
}

fn tiny_llm(dir: &Path) {
    use safetensors::{Dtype, tensor::TensorView};
    let (h, v, inter) = (8usize, 16usize, 12usize);
    let mut seed = 11u64;
    let mut values = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|_| {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.8).to_le_bytes()
            })
            .collect()
    };
    let shapes = [
        ("model.embed_tokens.weight", vec![v, h]),
        ("model.norm.weight", vec![h]),
        ("lm_head.weight", vec![v, h]),
        ("model.layers.0.input_layernorm.weight", vec![h]),
        ("model.layers.0.post_attention_layernorm.weight", vec![h]),
        ("model.layers.0.self_attn.q_proj.weight", vec![8, h]),
        ("model.layers.0.self_attn.k_proj.weight", vec![4, h]),
        ("model.layers.0.self_attn.v_proj.weight", vec![4, h]),
        ("model.layers.0.self_attn.o_proj.weight", vec![h, 8]),
        ("model.layers.0.mlp.gate_proj.weight", vec![inter, h]),
        ("model.layers.0.mlp.up_proj.weight", vec![inter, h]),
        ("model.layers.0.mlp.down_proj.weight", vec![h, inter]),
    ];
    let data: Vec<(&str, Vec<usize>, Vec<u8>)> = shapes
        .into_iter()
        .map(|(n, s)| {
            let bytes = values(s.iter().product());
            (n, s, bytes)
        })
        .collect();
    let views: Vec<(&str, TensorView)> = data
        .iter()
        .map(|(n, s, b)| (*n, TensorView::new(Dtype::F32, s.clone(), b).unwrap()))
        .collect();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
    let config = serde_json::json!({
        "architectures": ["LlamaForCausalLM"], "hidden_size": h, "intermediate_size": inter,
        "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        "vocab_size": v, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "max_position_embeddings": 256, "rope_theta": 10000.0, "tie_word_embeddings": false
    });
    let vocab: serde_json::Map<String, serde_json::Value> =
        (0..v).map(|i| (format!("w{i}"), i.into())).collect();
    let tokenizer = serde_json::json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null, "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"}
    });
    let files = [
        ("config.json", config.to_string()),
        ("tokenizer.json", tokenizer.to_string()),
        (
            "tokenizer_config.json",
            r#"{"tokenizer_class": "TokenizersBackend"}"#.into(),
        ),
        ("generation_config.json", r#"{"eos_token_id": []}"#.into()),
        (
            "chat_template.jinja",
            "{% if enable_thinking is defined and enable_thinking is false %}w9 {% endif %}\
             {% for t in tools or [] %}{{ t.name }} {% endfor %}\
             {% for m in messages %}w2 {{ m.content }} {% endfor %}w3"
                .into(),
        ),
    ];
    for (name, text) in files {
        std::fs::write(dir.join(name), text).unwrap();
    }
}

fn generate_json(args: &[&str]) -> serde_json::Value {
    let out = turbonnx(args);
    assert!(out.status.success(), "{args:?}: {}", stderr(&out));
    serde_json::from_str(&stdout(&out)).unwrap()
}

/// `--template-arg` and `--tools` reach the chat template; `--stop` ends generation on the
/// token that completes the text and cuts the text after it, with `stop_reason` naming it,
/// streamed or in `--json`.
#[test]
fn generate_controls_reach_the_template_and_the_loop() {
    let tmp = TempDir::new("generate_controls");
    tiny_llm(tmp.path());
    let m = tmp.path().to_str().unwrap();
    let tools = tmp.path().join("tools.json");
    std::fs::write(&tools, r#"[{"name": "w5"}, {"name": "w6"}]"#).unwrap();
    let base = [
        "generate",
        m,
        "--chat",
        "w7 w8",
        "--max-tokens",
        "24",
        "--greedy",
        "--json",
    ];
    let plain = generate_json(&base);
    assert_eq!(plain["prompt_ids"], serde_json::json!([2, 7, 8, 3]));
    assert_eq!(
        (&plain["stop"], &plain["stop_reason"]),
        (&"max_tokens".into(), &serde_json::Value::Null)
    );
    let with = generate_json(
        &[
            &base[..],
            &[
                "--template-arg",
                "enable_thinking=false",
                "--tools",
                tools.to_str().unwrap(),
            ],
        ]
        .concat(),
    );
    assert_eq!(with["prompt_ids"], serde_json::json!([9, 5, 6, 2, 7, 8, 3]));

    // a stop string from the end of the 3rd generated token (`<id> w`) through the first digit
    // of the 4th: it ends inside the 4th when that id has two digits, at its end when one.
    let ids: Vec<u64> = (plain["ids"].as_array().unwrap().iter())
        .map(|x| x.as_u64().unwrap())
        .collect();
    let (a, b) = (ids[2], ids[3]);
    let stop = format!("{a} w{}", &b.to_string()[..1]);
    let text = plain["text"].as_str().unwrap();
    let end = text.find(&stop).unwrap() + stop.len();
    let stopped = generate_json(&[&base[..], &["--stop", &stop, "--stop", "never"]].concat());
    assert_eq!(stopped["text"].as_str().unwrap(), &text[..end]);
    assert_eq!(stopped["stop"], "stop_string");
    assert_eq!(stopped["stop_reason"], stop.as_str());
    let n = stopped["ids"].as_array().unwrap().len();
    assert!(n <= 4, "{stopped}");
    // streamed text stops at the same place.
    let streamed = turbonnx(&[
        "generate",
        m,
        "--chat",
        "w7 w8",
        "--max-tokens",
        "24",
        "--greedy",
        "--stop",
        &stop,
    ]);
    assert!(streamed.status.success(), "{}", stderr(&streamed));
    assert_eq!(stdout(&streamed), format!("{}\n", &text[..end]));
}

/// `--template-arg` reads Python's `True`, `False` and `None` as JSON's `true`, `false` and
/// `null`, so `enable_thinking=False` turns thinking off as it does in Python, where the string
/// `"False"` would be truthy and leave it on.
#[test]
fn template_args_read_python_spellings() {
    let tmp = TempDir::new("python_spellings");
    tiny_llm(tmp.path());
    let m = tmp.path().to_str().unwrap();
    let prompt = |arg: &str| {
        generate_json(&[
            "generate",
            m,
            "--chat",
            "w7",
            "--max-tokens",
            "1",
            "--greedy",
            "--json",
            "--template-arg",
            arg,
        ])["prompt_ids"]
            .clone()
    };
    let off = serde_json::json!([9, 2, 7, 3]);
    let on = serde_json::json!([2, 7, 3]);
    assert_eq!(prompt("enable_thinking=false"), off);
    assert_eq!(prompt("enable_thinking=False"), off);
    assert_eq!(prompt("enable_thinking=True"), on);
    assert_eq!(prompt("enable_thinking=None"), on);
    // only the exact spellings: `FALSE` stays a (truthy) string.
    assert_eq!(prompt("enable_thinking=FALSE"), on);
}

/// Malformed controls fail with a clear message and never a panic: a `--template-arg` without
/// `=` or with an empty name (a usage error, exit 2); a `--tools` file that is missing, not
/// JSON, nested past serde_json's limit or not an array of objects; a template variable named
/// like one of `apply_chat_template`'s own parameters; template controls on a raw `--prompt`;
/// an empty `--stop`; a zero `--think-budget`; and a thinking budget for a family without a
/// known format (exit 3).
#[test]
fn malformed_controls_fail_cleanly() {
    let tmp = TempDir::new("malformed_controls");
    tiny_llm(tmp.path());
    let m = tmp.path().to_str().unwrap();
    let chat = |extra: &[&str]| {
        turbonnx(
            &[
                &["generate", m, "--chat", "w7", "--max-tokens", "2"][..],
                extra,
            ]
            .concat(),
        )
    };
    let check = |out: Output, code: i32, says: &str| {
        let err = stderr(&out);
        assert_eq!(out.status.code(), Some(code), "{err}");
        assert!(err.contains(says), "{says:?} not in {err}");
        assert!(!err.contains("panicked"), "{err}");
    };
    check(
        chat(&["--template-arg", "enable_thinking"]),
        2,
        "NAME=VALUE",
    );
    check(chat(&["--template-arg", "=1"]), 2, "NAME=VALUE");
    check(chat(&["--think-budget", "0"]), 2, "think-budget");
    let file = |name: &str, text: &str| {
        let p = tmp.path().join(name);
        std::fs::write(&p, text).unwrap();
        p.to_str().unwrap().to_string()
    };
    let missing = tmp.path().join("nope.json");
    check(chat(&["--tools", missing.to_str().unwrap()]), 1, "--tools");
    check(
        chat(&["--tools", &file("a.json", "[{\"name\": ")]),
        1,
        "not JSON",
    );
    check(
        chat(&["--tools", &file("b.json", &"[".repeat(100_000))]),
        1,
        "not JSON",
    );
    check(
        chat(&["--tools", &file("c.json", r#"{"name": "w5"}"#)]),
        1,
        "array of tool objects",
    );
    check(
        chat(&["--tools", &file("d.json", r#"["w5"]"#)]),
        1,
        "array of tool objects",
    );
    check(chat(&["--template-arg", "messages=[]"]), 1, "messages");
    check(
        turbonnx(&["generate", m, "--prompt", "w7", "--template-arg", "x=1"]),
        1,
        "--chat only",
    );
    check(chat(&["--stop", ""]), 1, "stop string is empty");
    check(chat(&["--think-budget", "64"]), 3, "LlamaForCausalLM");
    // a value that is not JSON is a string; one nested past serde_json's limit is one too.
    let deep = format!("x={}", "[".repeat(200));
    let out = chat(&["--template-arg", &deep, "--template-arg", "y=not json"]);
    assert!(out.status.success(), "{}", stderr(&out));
}

/// `chat` with `input` on stdin.
fn chat_with(args: &[&str], input: &str) -> Output {
    use std::io::Write;
    let mut child = Command::new(env!("CARGO_BIN_EXE_turbonnx"))
        .arg("chat")
        .args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // A chat that refuses its flags or its cache exits before it reads stdin, so the write can
    // fail with BrokenPipe; the caller's checks on the exit status and output then decide.
    match child.stdin.take().unwrap().write_all(input.as_bytes()) {
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
        r => r.unwrap(),
    }
    child.wait_with_output().unwrap()
}

/// `--prompt-cache`: the first run writes the file, through a temp file that does not stay; the
/// next run reuses all of the prompt but its last token and generates the same ids, greedy and
/// seeded, as a run without the flag; `--json` reports `reused` and `ttft_ms`. A file for another
/// model, a damaged file and a file that is not a cache each exit 1 naming the file, and are left
/// as they were; a file that cannot be written exits 1 after the output. `chat` reads and writes
/// the file too.
#[test]
fn prompt_cache_reuses_a_prompt_across_runs() {
    let tmp = TempDir::new("prompt_cache");
    let model = tmp.path().join("model");
    std::fs::create_dir(&model).unwrap();
    tiny_llm(&model);
    let m = model.to_str().unwrap();
    let cache = tmp.path().join("p.cache");
    let c = cache.to_str().unwrap();
    for sampling in [&["--greedy"][..], &["--temperature", "1", "--seed", "3"]] {
        let _ = std::fs::remove_file(&cache);
        let args = [
            &[
                "generate",
                m,
                "--chat",
                "w7 w8 w9 w10",
                "--max-tokens",
                "24",
                "--json",
            ][..],
            sampling,
        ]
        .concat();
        let plain = generate_json(&args);
        assert_eq!(plain["reused"], 0);
        assert!(plain["ttft_ms"].as_f64().unwrap() > 0.0, "{plain}");
        let with = [&args[..], &["--prompt-cache", c]].concat();
        let cold = generate_json(&with);
        assert_eq!((&cold["ids"], &cold["reused"]), (&plain["ids"], &0.into()));
        let names: Vec<_> = std::fs::read_dir(tmp.path())
            .unwrap()
            .map(|e| e.unwrap().file_name().into_string().unwrap())
            .collect();
        assert_eq!(names.len(), 2, "{names:?}");
        let warm = generate_json(&with);
        let prompt_len = plain["prompt_ids"].as_array().unwrap().len();
        assert_eq!(
            (&warm["ids"], &warm["reused"]),
            (&plain["ids"], &(prompt_len - 1).into())
        );
        assert!(warm["ttft_ms"].as_f64().unwrap() > 0.0, "{warm}");
    }

    let check = |out: Output, says: &str| {
        let err = stderr(&out);
        assert_eq!(out.status.code(), Some(1), "{err}");
        assert!(
            err.contains(says) && err.contains(c),
            "{says:?} not in {err}"
        );
        assert!(!err.contains("panicked"), "{err}");
    };
    let run = |m: &str| turbonnx(&["generate", m, "--prompt", "w7", "--prompt-cache", c]);
    let good = std::fs::read(&cache).unwrap();
    // another model: one weight value changed.
    let other = tmp.path().join("other");
    std::fs::create_dir(&other).unwrap();
    tiny_llm(&other);
    let weights = other.join("model.safetensors");
    let mut bytes = std::fs::read(&weights).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&weights, bytes).unwrap();
    check(run(other.to_str().unwrap()), "another model");
    assert_eq!(std::fs::read(&cache).unwrap(), good);
    check(
        chat_with(&[other.to_str().unwrap(), "--prompt-cache", c], "w7\n"),
        "another model",
    );
    let mut damaged = good.clone();
    damaged[good.len() / 2] ^= 4;
    std::fs::write(&cache, &damaged).unwrap();
    check(run(m), "damaged");
    assert_eq!(std::fs::read(&cache).unwrap(), damaged);
    std::fs::write(&cache, "not a cache").unwrap();
    check(run(m), "not a turbonnx prompt cache");
    // a cache that cannot be written exits 1, after the output is printed.
    let nowhere = tmp.path().join("missing").join("p.cache");
    let out = turbonnx(&[
        "generate",
        m,
        "--prompt",
        "w7",
        "--max-tokens",
        "3",
        "--json",
        "--prompt-cache",
        nowhere.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(1), "{}", stderr(&out));
    let printed: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(printed["ids"].as_array().unwrap().len(), 3);
    assert!(stderr(&out).contains("missing"), "{}", stderr(&out));

    std::fs::remove_file(&cache).unwrap();
    let chat = |input: &str| {
        let out = chat_with(
            &[m, "--greedy", "--max-tokens", "6", "--prompt-cache", c],
            input,
        );
        assert!(out.status.success(), "{}", stderr(&out));
        stdout(&out)
    };
    let first = chat("w7 w8\n");
    assert!(cache.is_file());
    assert_eq!(chat("w7 w8\n"), first);
    // the cache is used, not just read: the same file with every key and value changed (its
    // checksum made right) changes the reply, and the file as written gives the first reply again.
    let good = std::fs::read(&cache).unwrap();
    std::fs::write(&cache, with_rows_set(&good, 5.0)).unwrap();
    assert_ne!(chat("w7 w8\n"), first);
    std::fs::write(&cache, &good).unwrap();
    assert_eq!(chat("w7 w8\n"), first);
}

/// A prompt cache file with every key and value set to `x` and its sha256 made right.
fn with_rows_set(file: &[u8], x: f32) -> Vec<u8> {
    use sha2::Digest;
    // magic, format, turbonnx version (length byte + text), fingerprint, layer count, shapes.
    let version = usize::from(file[12]);
    let layers_at = 13 + version + 32;
    let layers = u32::from_le_bytes(file[layers_at..layers_at + 4].try_into().unwrap()) as usize;
    let n_at = layers_at + 4 + layers * 8;
    let n = u64::from_le_bytes(file[n_at..n_at + 8].try_into().unwrap()) as usize;
    let rows = n_at + 8 + 4 * n;
    let body = file.len() - 32;
    let mut out = file.to_vec();
    for v in out[rows..body].as_chunks_mut::<4>().0 {
        v.copy_from_slice(&x.to_le_bytes());
    }
    let sum = sha2::Sha256::digest(&out[..body]);
    out[body..].copy_from_slice(&sum);
    out
}

/// The fingerprint a cache is saved under is the one taken when the model loaded: weights
/// replaced while `chat` runs do not get the old weights' keys and values saved as theirs, so
/// the new weights refuse the file.
#[test]
fn prompt_cache_is_saved_under_the_fingerprint_taken_at_load() {
    use std::io::{Read, Write};
    let tmp = TempDir::new("prompt_cache_mid_run");
    let model = tmp.path().join("model");
    std::fs::create_dir(&model).unwrap();
    tiny_llm(&model);
    let m = model.to_str().unwrap();
    let cache = tmp.path().join("p.cache");
    let c = cache.to_str().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_turbonnx"))
        .args([
            "chat",
            m,
            "--greedy",
            "--max-tokens",
            "4",
            "--prompt-cache",
            c,
        ])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(b"w7 w8\n").unwrap();
    stdin.flush().unwrap();
    // the turn is done once the second prompt is printed.
    let mut stdout = child.stdout.take().unwrap();
    let mut seen = Vec::new();
    let mut byte = [0u8; 1];
    while seen.windows(2).filter(|w| w == b"> ").count() < 2 {
        assert_eq!(stdout.read(&mut byte).unwrap(), 1, "{seen:?}");
        seen.push(byte[0]);
    }
    let weights = model.join("model.safetensors");
    let mut bytes = std::fs::read(&weights).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    let staged = model.join("staged.bin");
    std::fs::write(&staged, bytes).unwrap();
    std::fs::rename(&staged, &weights).unwrap();
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(cache.is_file());
    let run = turbonnx(&["generate", m, "--prompt", "w7", "--prompt-cache", c]);
    let err = stderr(&run);
    assert_eq!(run.status.code(), Some(1), "{err}");
    assert!(err.contains("another model"), "{err}");
}

/// The fingerprint is taken before the model loads: weights replaced between the two (held
/// open by the test pause) get their keys and values saved under the old fingerprint, which
/// the weights now on disk refuse. Needs `--features test-hooks` for the pause.
#[cfg(feature = "test-hooks")]
#[test]
fn prompt_cache_fingerprint_is_taken_before_the_model_loads() {
    use std::io::{Read, Write};
    let tmp = TempDir::new("prompt_cache_before_load");
    let model = tmp.path().join("model");
    std::fs::create_dir(&model).unwrap();
    tiny_llm(&model);
    let m = model.to_str().unwrap();
    let cache = tmp.path().join("p.cache");
    let c = cache.to_str().unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_turbonnx"))
        .args(["generate", m, "--prompt", "w7 w8", "--max-tokens", "4"])
        .args(["--prompt-cache", c])
        .env("TURBONNX_TEST_PAUSE_BEFORE_LOAD", "1")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut err = child.stderr.take().unwrap();
    let mut seen = Vec::new();
    let mut byte = [0u8; 1];
    while !seen.ends_with(b"fingerprinted\n") {
        assert_eq!(err.read(&mut byte).unwrap(), 1, "{seen:?}");
        seen.push(byte[0]);
    }
    let weights = model.join("model.safetensors");
    let mut bytes = std::fs::read(&weights).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    let staged = model.join("staged.bin");
    std::fs::write(&staged, bytes).unwrap();
    std::fs::rename(&staged, &weights).unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(b"\n").unwrap();
    drop(stdin);
    let out = child.wait_with_output().unwrap();
    err.read_to_end(&mut seen).unwrap();
    let said = String::from_utf8_lossy(&seen);
    assert!(out.status.success(), "{said}");
    assert!(cache.is_file());
    let run = turbonnx(&["generate", m, "--prompt", "w7", "--prompt-cache", c]);
    let err = stderr(&run);
    assert_eq!(run.status.code(), Some(1), "{err}");
    assert!(err.contains("another model"), "{err}");
}

/// `bench` on a model directory times one forward per row count after `--context` positions
/// and reports each count's median and its ratio to the first. The cache is rolled back to
/// `--context` after every call, so each count is timed after the same positions.
#[test]
fn bench_on_a_model_dir_times_forward_per_row_count() {
    let tmp = TempDir::new("bench_rows");
    tiny_llm(tmp.path());
    let m = tmp.path().to_str().unwrap();
    let json = bench_json(&[
        "bench",
        m,
        "--rows",
        "1,3",
        "--context",
        "5",
        "--iters",
        "2",
        "--warmup",
        "1",
        "--json",
    ]);
    assert_eq!(json["context"], 5);
    let rows = json["forward"].as_array().unwrap();
    let counts: Vec<_> = rows.iter().map(|r| r["rows"].as_u64().unwrap()).collect();
    assert_eq!(counts, [1, 3]);
    assert_eq!(rows[0]["ratio"], 1.0);
    assert!(rows.iter().all(|r| r["median_ms"].as_f64().unwrap() > 0.0));
    assert_eq!(json["context_after"], 5, "the cache was not rolled back");
    // the load average is a number on Unix and null where the OS gives none, never a 0.
    for key in ["load_before", "load_after"] {
        assert_eq!(json[key].is_number(), cfg!(unix), "{key}: {}", json[key]);
        assert_eq!(json[key].is_null(), !cfg!(unix), "{key}: {}", json[key]);
    }
    assert_eq!(json["all_logits"], false);
    let json = bench_json(&[
        "bench",
        m,
        "--rows",
        "4",
        "--context",
        "5",
        "--iters",
        "1",
        "--all-logits",
        "--json",
    ]);
    assert_eq!(
        (&json["all_logits"], &json["context_after"]),
        (&true.into(), &5.into())
    );
}

/// A row count of 0, alone or in a list, is a usage error, as `--iters 0` is.
#[test]
fn bench_rows_zero_is_a_usage_error() {
    let tmp = TempDir::new("bench_rows_zero");
    tiny_llm(tmp.path());
    let m = tmp.path().to_str().unwrap();
    for rows in ["0", "1,0,2"] {
        let out = turbonnx(&["bench", m, "--rows", rows]);
        let err = stderr(&out);
        assert_eq!(out.status.code(), Some(2), "{rows}: {err}");
        assert!(err.contains("--rows"), "{rows}: {err}");
    }
}

/// Each ONNX-only flag on a model directory is a usage error naming the flag and what it
/// applies to, never silently ignored.
#[test]
fn bench_on_a_model_dir_refuses_onnx_only_flags() {
    let tmp = TempDir::new("bench_rows_onnx_flags");
    tiny_llm(tmp.path());
    let m = tmp.path().to_str().unwrap();
    for flag in [
        &["--dims", "n=1"][..],
        &["--inputs", m],
        &["--profile"],
        &["--prefer-speed"],
    ] {
        let out = turbonnx(&[&["bench", m, "--iters", "1"][..], flag].concat());
        let err = stderr(&out);
        assert_eq!(out.status.code(), Some(2), "{flag:?}: {err}");
        assert!(
            err.contains(flag[0]) && err.contains("applies only to an .onnx file"),
            "{flag:?}: {err}"
        );
    }
}

/// `--rows`, `--context` or `--all-logits` on an .onnx file is a usage error naming the flag,
/// never silently ignored.
#[test]
fn bench_on_an_onnx_file_refuses_model_dir_flags() {
    for flag in [
        &["--rows", "1,2"][..],
        &["--context", "8"],
        &["--all-logits"],
    ] {
        let out = turbonnx(&[&["bench", TEST_ADD_MODEL, "--iters", "1"][..], flag].concat());
        let err = stderr(&out);
        assert_eq!(out.status.code(), Some(2), "{flag:?}: {err}");
        assert!(
            err.contains(flag[0]) && err.contains("applies only to a model directory"),
            "{flag:?}: {err}"
        );
        assert!(err.contains("Usage: turbonnx bench "), "{flag:?}: {err}");
    }
}

/// `--lookup K`: off by default (`lookup` null in `--json`). With it, a greedy run counts its
/// drafts in `lookup`, and on aarch64 (where each verify row keeps a plain step's bits) gives the
/// plain run's ids, text and stop, with a stop string too, streams the same text, and leaves a
/// prompt cache file byte for byte the plain run's. 0 or 16 is a usage error; with sampling
/// (flags, or a generation_config.json that samples) it exits 1 saying greedy is needed.
#[test]
fn generate_lookup_gives_the_plain_greedy_run() {
    let tmp = TempDir::new("generate_lookup");
    let model = tmp.path().join("model");
    std::fs::create_dir(&model).unwrap();
    tiny_llm(&model);
    let m = model.to_str().unwrap();
    let base = [
        "generate",
        m,
        "--prompt",
        "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w1 w2 w3",
        "--max-tokens",
        "40",
        "--greedy",
    ];
    let json = |extra: &[&str]| generate_json(&[&base[..], &["--json"], extra].concat());
    let plain = json(&[]);
    assert!(plain["lookup"].is_null(), "{plain}");
    let with = json(&["--lookup", "8"]);
    let l = &with["lookup"];
    assert_eq!(l["k"], 8);
    let (drafted, accepted) = (
        l["drafted"].as_u64().unwrap(),
        l["accepted"].as_u64().unwrap(),
    );
    assert!(
        accepted > 0 && accepted < drafted,
        "needs accepts and misses: {with}"
    );
    assert_eq!(
        l["acceptance"].as_f64().unwrap(),
        accepted as f64 / drafted as f64
    );
    assert!(
        l["verifies"].as_u64().unwrap() > 0 && l["cool_downs"].is_u64(),
        "{with}"
    );
    assert!(with["decode_ms"].as_f64().unwrap() >= 0.0, "{with}");
    #[cfg(target_arch = "aarch64")]
    {
        for key in ["ids", "text", "stop"] {
            assert_eq!(with[key], plain[key], "{key}");
        }
        // a stop string from the 12th generated token.
        let ids = plain["ids"].as_array().unwrap();
        let stop = format!("w{} w", ids[11]);
        let stopped = json(&["--stop", &stop]);
        assert_eq!(stopped["stop"], "stop_string");
        let stopped_with = json(&["--stop", &stop, "--lookup", "8"]);
        for key in ["ids", "text", "stop", "stop_reason"] {
            assert_eq!(stopped_with[key], stopped[key], "{key}");
        }
        let streamed = |extra: &[&str]| {
            let out = turbonnx(&[&base[..], extra].concat());
            assert!(out.status.success(), "{}", stderr(&out));
            stdout(&out)
        };
        assert_eq!(streamed(&["--lookup", "8"]), streamed(&[]));
        // Task 9g: the prompt cache holds only the positions taken, as after a plain run.
        for extra in [&[][..], &["--stop", &stop]] {
            let (a, b) = (tmp.path().join("a.cache"), tmp.path().join("b.cache"));
            json(&[extra, &["--prompt-cache", a.to_str().unwrap()]].concat());
            json(
                &[
                    extra,
                    &["--prompt-cache", b.to_str().unwrap(), "--lookup", "8"],
                ]
                .concat(),
            );
            assert!(
                std::fs::read(&a).unwrap() == std::fs::read(&b).unwrap(),
                "{extra:?}"
            );
            std::fs::remove_file(a).unwrap();
            std::fs::remove_file(b).unwrap();
        }
    }

    for k in ["0", "16"] {
        let out = turbonnx(&[&base[..], &["--lookup", k]].concat());
        assert_eq!(out.status.code(), Some(2), "{k}: {}", stderr(&out));
    }
    let refused = |args: &[&str], what: &str| {
        let out = turbonnx(args);
        let err = stderr(&out);
        assert_eq!(out.status.code(), Some(1), "{what}: {err}");
        assert!(err.contains("--lookup needs greedy"), "{what}: {err}");
    };
    let sampled = ["generate", m, "--prompt", "w7", "--lookup", "4"];
    refused(
        &[&sampled[..], &["--temperature", "1"]].concat(),
        "temperature",
    );
    refused(
        &[&sampled[..], &["--temperature", "0", "--top-k", "5"]].concat(),
        "top-k",
    );
    refused(
        &[&sampled[..], &["--temperature", "1", "--seed", "3"]].concat(),
        "seed",
    );
    std::fs::write(
        model.join("generation_config.json"),
        r#"{"eos_token_id": [], "do_sample": true}"#,
    )
    .unwrap();
    refused(&sampled, "generation_config.json");
}

/// A `chat --json` session over stdin `input`, greedy, at most 40 tokens per turn.
fn chat_json(m: &str, input: &[u8], extra: &[&str]) -> Output {
    use std::io::Write;
    let mut child = Command::new(env!("CARGO_BIN_EXE_turbonnx"))
        .args(["chat", m, "--max-tokens", "40", "--json"])
        .args(extra)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    // A chat that refuses its flags exits before it reads stdin, so the write can fail with
    // BrokenPipe; the caller's checks on the exit status and output then decide.
    match stdin.write_all(input) {
        Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => {}
        r => r.unwrap(),
    }
    drop(stdin);
    child.wait_with_output().unwrap()
}

/// Every stdout line of a `chat --json` session parsed, after asserting it succeeded.
fn chat_turns(m: &str, input: &[u8], extra: &[&str]) -> Vec<serde_json::Value> {
    let out = chat_json(m, input, &[&["--greedy"][..], extra].concat());
    assert!(out.status.success(), "{}", stderr(&out));
    (stdout(&out).lines())
        .map(|l| serde_json::from_str(l).unwrap_or_else(|e| panic!("{e}: {l:?}")))
        .collect()
}

/// `chat --lookup K --json`: one object per turn, `lookup` counting drafts; on aarch64 each
/// turn's ids, text, stop and reused prompt equal the plain greedy chat's, and the prompt cache
/// saved at the end is byte for byte the plain chat's, also when a stop string ends a turn
/// inside an accepted run (rejected draft rows left past the last token). With sampling it
/// exits 1 saying greedy is needed, before the first turn.
#[test]
fn chat_lookup_gives_the_plain_greedy_turns() {
    let tmp = TempDir::new("chat_lookup");
    tiny_llm(tmp.path());
    let m = tmp.path().to_str().unwrap();
    let input = b"w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w1 w2 w3\nw4 w5 w6 w4 w5\n";
    let turns = |extra: &[&str]| {
        let t = chat_turns(m, input, extra);
        assert_eq!(t.len(), 2, "{t:?}");
        t
    };
    let plain = turns(&[]);
    let with = turns(&["--lookup", "8"]);
    assert!(plain.iter().all(|t| t["lookup"].is_null()), "{plain:?}");
    assert!(with.iter().all(|t| t["lookup"]["k"] == 8), "{with:?}");
    let drafted: u64 = (with.iter())
        .map(|t| t["lookup"]["drafted"].as_u64().unwrap())
        .sum();
    assert!(drafted > 0, "{with:?}");
    #[cfg(target_arch = "aarch64")]
    {
        let same = |plain: &[serde_json::Value], with: &[serde_json::Value]| {
            for (p, w) in plain.iter().zip(with) {
                for key in ["prompt_ids", "ids", "text", "stop", "reused"] {
                    assert_eq!(w[key], p[key], "{key}");
                }
            }
        };
        same(&plain, &with);
        // a stop string from the first turn's 12th token, inside an accepted run.
        let ids = plain[0]["ids"].as_array().unwrap();
        let stop = format!("w{} w", ids[11]);
        // the cache saved at the end holds only the positions taken, as after a plain chat.
        let (a, b) = (tmp.path().join("a.cache"), tmp.path().join("b.cache"));
        for extra in [&[][..], &["--stop", &stop]] {
            let p = turns(&[extra, &["--prompt-cache", a.to_str().unwrap()]].concat());
            let w = turns(
                &[
                    extra,
                    &["--prompt-cache", b.to_str().unwrap(), "--lookup", "8"],
                ]
                .concat(),
            );
            same(&p, &w);
            assert!(
                std::fs::read(&a).unwrap() == std::fs::read(&b).unwrap(),
                "{extra:?}"
            );
            std::fs::remove_file(&a).unwrap();
            std::fs::remove_file(&b).unwrap();
            if !extra.is_empty() {
                assert_eq!(p[0]["stop"], "stop_string", "{p:?}");
            }
        }
    }

    let out = chat_json(m, input, &["--lookup", "4", "--temperature", "1"]);
    let err = stderr(&out);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("--lookup needs greedy"), "{err}");
    assert!(stdout(&out).is_empty(), "{}", stdout(&out));
}

/// A `chat --json` turn that fails (a prompt past the model's 256 positions) prints nothing
/// on stdout, as `generate --json` does, and its error on stderr: every stdout line is still
/// one JSON object, one per turn that ran, and the chat goes on after it.
#[test]
fn a_failed_chat_json_turn_prints_no_stdout_line() {
    let tmp = TempDir::new("chat_json_error");
    tiny_llm(tmp.path());
    let m = tmp.path().to_str().unwrap();
    let long = vec!["w5"; 300].join(" ");
    let input = format!("w1 w2\n{long}\nw3 w4\n");
    let out = chat_json(m, input.as_bytes(), &["--greedy"]);
    assert!(out.status.success(), "{}", stderr(&out));
    assert!(stderr(&out).contains("error: "), "{}", stderr(&out));
    let text = stdout(&out);
    let lines: Vec<&str> = text.split_terminator('\n').collect();
    assert_eq!(lines.len(), 2, "{text:?}");
    for line in lines {
        let turn: serde_json::Value = serde_json::from_str(line).unwrap();
        assert!(turn["ids"].is_array(), "{line}");
    }
}

/// `turbonnx info`'s text and `--json` output, pinned on a model built here: a fixed, a
/// symbolic and a valueless dim, a tensor with no shape, a scalar, a sequence input, an element
/// type turbonnx can't hold, both spellings of the default domain, a custom domain, and an
/// unsupported op seen twice.
#[test]
fn info_output_is_pinned() {
    use prost::Message;
    use turbonnx_onnx::__private::onnx::tensor_shape_proto::{Dimension, dimension::Value as Dim};
    use turbonnx_onnx::__private::onnx::{
        GraphProto, ModelProto, NodeProto, OperatorSetIdProto, TensorShapeProto, TypeProto,
        ValueInfoProto, type_proto,
    };

    let tensor = |name: &str, elem_type: i32, dims: Option<Vec<Option<Dim>>>| ValueInfoProto {
        name: name.to_string(),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::TensorType(type_proto::Tensor {
                elem_type,
                shape: dims.map(|d| TensorShapeProto {
                    dim: d
                        .into_iter()
                        .map(|value| Dimension {
                            value,
                            ..Default::default()
                        })
                        .collect(),
                }),
            })),
            ..Default::default()
        }),
        ..Default::default()
    };
    let sequence = ValueInfoProto {
        name: "seq".to_string(),
        r#type: Some(TypeProto {
            value: Some(type_proto::Value::SequenceType(Box::default())),
            ..Default::default()
        }),
        ..Default::default()
    };
    let node = |domain: &str, op: &str| NodeProto {
        domain: domain.to_string(),
        op_type: op.to_string(),
        input: vec!["x".to_string()],
        output: vec![format!("{op}_{domain}")],
        ..Default::default()
    };
    let opset = |domain: &str, version: i64| OperatorSetIdProto {
        domain: domain.to_string(),
        version,
    };
    let model = ModelProto {
        ir_version: 9,
        opset_import: vec![
            opset("", 17),
            opset("com.microsoft", 1),
            opset("ai.onnx.ml", 3),
        ],
        graph: Some(GraphProto {
            node: vec![
                node("", "Relu"),
                node("ai.onnx", "Relu"),
                node("com.microsoft", "Gelu"),
                node("", "Foo"),
                node("ai.onnx", "Foo"),
                node("ai.onnx.ml", "Bar"),
            ],
            input: vec![
                tensor(
                    "x",
                    1,
                    Some(vec![
                        Some(Dim::DimValue(1)),
                        Some(Dim::DimParam("batch".to_string())),
                        None,
                    ]),
                ),
                tensor("half", 10, Some(vec![Some(Dim::DimValue(2))])),
                tensor("ids", 7, None),
                sequence,
            ],
            output: vec![
                tensor("y", 1, Some(vec![Some(Dim::DimParam("batch".to_string()))])),
                tensor("flag", 9, Some(vec![])),
            ],
            ..Default::default()
        }),
        ..Default::default()
    };
    let tmp = TempDir::new("info_pinned");
    let path = tmp.path().join("model.onnx");
    std::fs::write(&path, model.encode_to_vec()).unwrap();
    let path = path.to_str().unwrap();

    let text = turbonnx(&["info", path]);
    assert!(text.status.success(), "{}", stderr(&text));
    let json = turbonnx(&["info", path, "--json"]);
    assert!(json.status.success(), "{}", stderr(&json));
    let want_text = "\
IR version: 9
Opsets:
  ai.onnx: 17
  com.microsoft: 1
  ai.onnx.ml: 3
Inputs:
  x: f32 [1, batch, ?]
  half: onnx_dtype_10 [2]
  ids: i64 []
  seq: unknown []
Outputs:
  y: f32 [batch]
  flag: bool []
Ops:
  Foo: 2
  Relu: 2
  ai.onnx.ml::Bar: 1
  com.microsoft::Gelu: 1
Unsupported ops: com.microsoft::Gelu, Foo, ai.onnx.ml::Bar
";
    assert_eq!(stdout(&text), want_text);
    let want_json = concat!(
        r#"{"ir_version":9,"opsets":[{"domain":"","version":17},"#,
        r#"{"domain":"com.microsoft","version":1},{"domain":"ai.onnx.ml","version":3}],"#,
        r#""inputs":[{"name":"x","dtype":"f32","dims":[1,"batch",null]},"#,
        r#"{"name":"half","dtype":"onnx_dtype_10","dims":[2]},"#,
        r#"{"name":"ids","dtype":"i64","dims":[]},{"name":"seq","dtype":"unknown","dims":[]}],"#,
        r#""outputs":[{"name":"y","dtype":"f32","dims":["batch"]},"#,
        r#"{"name":"flag","dtype":"bool","dims":[]}],"#,
        r#""ops":{"Foo":2,"Relu":2,"ai.onnx.ml::Bar":1,"com.microsoft::Gelu":1},"#,
        r#""unsupported":["com.microsoft::Gelu","Foo","ai.onnx.ml::Bar"]}"#,
        "\n"
    );
    assert_eq!(stdout(&json), want_json);
}
