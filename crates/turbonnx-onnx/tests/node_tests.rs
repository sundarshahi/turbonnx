mod common;

use std::collections::HashSet;
use std::path::Path;

use common::{run_node_tests, run_node_tests_in, t_f32};
use prost::Message;
use turbonnx_onnx::__private::onnx::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, ValueInfoProto,
};
use turbonnx_onnx::Tensor;

#[test]
fn all_active_node_tests_pass() {
    let summary = run_node_tests(None);
    println!(
        "node tests: active {}, passed {}, known-gap {}, inactive {}, blocked {}",
        summary.active,
        summary.passed,
        summary.known_gap,
        summary.inactive.len(),
        summary.blocked.len(),
    );

    // With `only_ops: None` every non-active candidate lands in `inactive`
    // and `blocked` stays empty -- so this is purely a sanity
    // check on `run_node_tests`, not something every op family is on the
    // hook for (a dedicated test elsewhere asserts `inactive.is_empty()`
    // per family once its ops are all implemented).
    assert!(
        summary.blocked.is_empty(),
        "blocked must stay empty when only_ops is None: {:#?}",
        summary.blocked
    );
    assert!(
        summary.failed.is_empty(),
        "node test failures: {:#?}",
        summary.failed
    );
    assert!(summary.active > 0, "expected at least one active node test");

    // Pinned, so a test that silently stops running (or a new vendored one)
    // shows up here.
    assert_eq!(
        (
            summary.active,
            summary.passed,
            summary.known_gap,
            summary.inactive.len(),
            summary.blocked.len()
        ),
        (485, 468, 17, 0, 0),
        "node test counts changed; inactive: {:#?}",
        summary.inactive
    );

    // A known gap must be refused as unsupported, never answered with wrong
    // numbers -- except the two align_corners tests where ORT 1.32.0 (which
    // turbonnx matches) differs from the ONNX reference.
    const REFERENCE_DIFFERS: &[&str] = &[
        "test_resize_downsample_scales_cubic_align_corners",
        "test_resize_downsample_scales_linear_align_corners",
    ];
    for (name, msg) in &summary.known_gap_errors {
        if REFERENCE_DIFFERS.contains(&name.as_str()) {
            assert!(msg.contains("mismatch"), "{name}: {msg}");
        } else {
            assert!(msg.contains("unsupported op"), "{name}: {msg}");
        }
    }
}

fn value_info(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    }
}

fn write_model(root: &Path, test_name: &str, graph: GraphProto) {
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 14,
        }],
        graph: Some(graph),
        ..Default::default()
    };
    let test_dir = root.join(test_name);
    std::fs::create_dir_all(&test_dir).unwrap();
    std::fs::write(test_dir.join("model.onnx"), model.encode_to_vec()).unwrap();
}

fn write_data_set(root: &Path, test_name: &str, inputs: &[Tensor], outputs: &[Tensor]) {
    let data_set = root.join(test_name).join("test_data_set_0");
    std::fs::create_dir_all(&data_set).unwrap();
    for (i, t) in inputs.iter().enumerate() {
        std::fs::write(
            data_set.join(format!("input_{i}.pb")),
            t.to_proto("").encode_to_vec(),
        )
        .unwrap();
    }
    for (i, t) in outputs.iter().enumerate() {
        std::fs::write(
            data_set.join(format!("output_{i}.pb")),
            t.to_proto("").encode_to_vec(),
        )
        .unwrap();
    }
}

/// Identity(x) -> y: a minimal, fully-supported one-node graph.
fn identity_graph() -> GraphProto {
    GraphProto {
        node: vec![NodeProto {
            input: vec!["x".to_string()],
            output: vec!["y".to_string()],
            op_type: "Identity".to_string(),
            ..Default::default()
        }],
        input: vec![value_info("x")],
        output: vec![value_info("y")],
        ..Default::default()
    }
}

/// A single node using an op that is never in `SUPPORTED`.
fn unsupported_graph(op: &str) -> GraphProto {
    GraphProto {
        node: vec![NodeProto {
            output: vec!["y".to_string()],
            op_type: op.to_string(),
            ..Default::default()
        }],
        output: vec![value_info("y")],
        ..Default::default()
    }
}

/// Identity(x) -> t ; FakeOp2(t) -> y: one supported node and one
/// unsupported node, so `used_ops` straddles `only_ops` depending on
/// whether `FakeOp2` is in it.
fn mixed_graph() -> GraphProto {
    GraphProto {
        node: vec![
            NodeProto {
                input: vec!["x".to_string()],
                output: vec!["t".to_string()],
                op_type: "Identity".to_string(),
                ..Default::default()
            },
            NodeProto {
                input: vec!["t".to_string()],
                output: vec!["y".to_string()],
                op_type: "FakeOp2".to_string(),
                ..Default::default()
            },
        ],
        input: vec![value_info("x")],
        output: vec![value_info("y")],
        ..Default::default()
    }
}

#[test]
fn known_gap_that_now_passes_is_reported_as_a_failure() {
    // A test listed in node_known_gaps.txt that actually passes must land
    // in `failed` -- it's stale bookkeeping, not a free pass.
    let dir = tempfile::tempdir().unwrap();
    let test_name = "test_known_gap_now_passing";
    write_model(dir.path(), test_name, identity_graph());
    write_data_set(
        dir.path(),
        test_name,
        &[t_f32(&[1], vec![1.0])],
        &[t_f32(&[1], vec![1.0])],
    );
    let mut known_gaps = HashSet::new();
    known_gaps.insert(test_name.to_string());

    let summary = run_node_tests_in(dir.path(), &known_gaps, None);

    assert_eq!(summary.active, 1);
    assert_eq!(summary.passed, 0);
    assert_eq!(summary.known_gap, 0);
    assert_eq!(summary.failed.len(), 1, "failed: {:#?}", summary.failed);
    assert!(
        summary.failed[0].contains("remove from node_known_gaps.txt"),
        "unexpected message: {}",
        summary.failed[0]
    );
}

#[test]
fn known_gap_that_still_fails_is_counted_as_known_gap() {
    let dir = tempfile::tempdir().unwrap();
    let test_name = "test_known_gap_still_failing";
    write_model(dir.path(), test_name, identity_graph());
    // Identity(1.0) is 1.0, not 2.0: this test data set is wrong on
    // purpose, so the run fails.
    write_data_set(
        dir.path(),
        test_name,
        &[t_f32(&[1], vec![1.0])],
        &[t_f32(&[1], vec![2.0])],
    );
    let mut known_gaps = HashSet::new();
    known_gaps.insert(test_name.to_string());

    let summary = run_node_tests_in(dir.path(), &known_gaps, None);

    assert_eq!(summary.active, 1);
    assert_eq!(summary.known_gap, 1);
    assert!(summary.failed.is_empty(), "failed: {:#?}", summary.failed);
}

#[test]
fn only_ops_with_unsupported_op_inside_it_is_inactive() {
    let dir = tempfile::tempdir().unwrap();
    let test_name = "test_fake_op_within_family";
    write_model(dir.path(), test_name, unsupported_graph("FakeOp"));

    let summary = run_node_tests_in(dir.path(), &HashSet::new(), Some(&["FakeOp"]));

    assert_eq!(summary.inactive, vec![format!("{test_name}: FakeOp")]);
    assert!(summary.blocked.is_empty());
}

#[test]
fn only_ops_with_unsupported_op_outside_it_is_blocked() {
    let dir = tempfile::tempdir().unwrap();
    let test_name = "test_fake_op_outside_family";
    write_model(dir.path(), test_name, mixed_graph());

    let summary = run_node_tests_in(dir.path(), &HashSet::new(), Some(&["Identity"]));

    assert_eq!(summary.blocked, vec![test_name.to_string()]);
    assert!(summary.inactive.is_empty());
}

/// `SUPPORTED` is the single source of truth for "M1 implements this op";
/// `tools/m1_ops.txt` lists the ops turbonnx commits to (M1's 61, then more). They
/// must name exactly the same set, or one of them is stale.
#[test]
fn supported_matches_m1_ops() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/m1_ops.txt");
    let content = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let want: HashSet<&str> = content
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    let got: HashSet<&str> = turbonnx_onnx::__private::ops::SUPPORTED
        .iter()
        .copied()
        .collect();

    let missing: Vec<&&str> = want.iter().filter(|op| !got.contains(*op)).collect();
    let extra: Vec<&&str> = got.iter().filter(|op| !want.contains(*op)).collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "SUPPORTED vs tools/m1_ops.txt mismatch -- missing from SUPPORTED: {missing:?}, extra in SUPPORTED: {extra:?}"
    );
}

/// Every vendored node test whose ops are all in `SUPPORTED` must actually
/// run and pass (or be an approved `node_known_gaps.txt` entry); none may be
/// silently skipped. With `only_ops: None`, `inactive` lists every
/// non-active test and `blocked` stays empty.
#[test]
fn no_inactive_node_tests() {
    let summary = run_node_tests(None);
    assert!(
        summary.inactive.is_empty(),
        "inactive node tests (test: unsupported op(s)):\n{}",
        summary.inactive.join("\n")
    );
}
