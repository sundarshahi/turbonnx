mod common;

use common::{assert_close, run_node, t_f32, t_i8, t_i32, t_u8};
use turbonnx_onnx::__private::onnx::{
    AttributeProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto, SparseTensorProto,
    TensorProto, ValueInfoProto,
};
use turbonnx_onnx::{Session, Tensor, TurbonnxError};

fn value_info(name: &str) -> ValueInfoProto {
    ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    }
}

#[test]
fn unknown_op_is_unsupported_error() {
    let err = run_node("Foo", 1, vec![], vec![], 1).expect_err("unknown op must be unsupported");
    match err {
        TurbonnxError::Unsupported { op, .. } => assert_eq!(op, "Foo"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn custom_domain_is_unsupported() {
    let node = NodeProto {
        input: vec!["a".to_string(), "b".to_string()],
        output: vec!["c".to_string()],
        op_type: "Add".to_string(),
        domain: "com.microsoft".to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![node],
        input: vec![value_info("a"), value_info("b")],
        output: vec![value_info("c")],
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![
            OperatorSetIdProto {
                domain: String::new(),
                version: 14,
            },
            OperatorSetIdProto {
                domain: "com.microsoft".to_string(),
                version: 7,
            },
        ],
        graph: Some(graph),
        ..Default::default()
    };

    let err = Session::new(model).expect_err("a non-ai.onnx domain must be unsupported");
    match err {
        // The imported version is 7, not 1: the error must carry it
        // through rather than default to a made-up opset.
        TurbonnxError::Unsupported { opset, .. } => assert_eq!(opset, 7),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn onnx_domain_without_opset_import_is_model_error() {
    // The node is otherwise perfectly valid (Identity is supported), but
    // the model never declares an opset_import entry for the ONNX domain
    // at all -- an invalid model, not something to silently default to
    // opset 1 for.
    let node = NodeProto {
        input: vec!["a".to_string()],
        output: vec!["b".to_string()],
        op_type: "Identity".to_string(),
        domain: "ai.onnx".to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![node],
        input: vec![value_info("a")],
        output: vec![value_info("b")],
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![],
        graph: Some(graph),
        ..Default::default()
    };

    let err = Session::new(model)
        .expect_err("a missing opset_import entry for the ONNX domain must be a model error");
    match err {
        TurbonnxError::Model(msg) => assert!(
            msg.contains("ai.onnx"),
            "expected the error to name the domain, got: {msg}"
        ),
        other => panic!("expected Model, got {other:?}"),
    }
}

#[test]
fn dangling_input_is_model_error() {
    let node = NodeProto {
        input: vec!["ghost".to_string()],
        output: vec!["y".to_string()],
        op_type: "Identity".to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![node],
        output: vec![value_info("y")],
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

    let err = Session::new(model).expect_err("a node reading an unresolvable value must error");
    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Model, got {err:?}"
    );
}

#[test]
fn duplicate_output_name_is_model_error() {
    let node_a = NodeProto {
        output: vec!["y".to_string()],
        op_type: "Constant".to_string(),
        attribute: vec![AttributeProto {
            name: "value_int".to_string(),
            i: 1,
            ..Default::default()
        }],
        ..Default::default()
    };
    let node_b = NodeProto {
        output: vec!["y".to_string()],
        op_type: "Constant".to_string(),
        attribute: vec![AttributeProto {
            name: "value_int".to_string(),
            i: 2,
            ..Default::default()
        }],
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![node_a, node_b],
        output: vec![value_info("y")],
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

    let err = Session::new(model).expect_err("two nodes sharing an output name must error");
    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Model, got {err:?}"
    );
}

#[test]
fn cycle_is_model_error() {
    // Two nodes that each read the other's output: every input is
    // structurally "known" (something produces it), but no execution order
    // can ever satisfy both, so the topological sort must fail.
    let node_a = NodeProto {
        input: vec!["b".to_string()],
        output: vec!["a".to_string()],
        op_type: "Identity".to_string(),
        ..Default::default()
    };
    let node_b = NodeProto {
        input: vec!["a".to_string()],
        output: vec!["b".to_string()],
        op_type: "Identity".to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![node_a, node_b],
        output: vec![value_info("a")],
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

    let err = Session::new(model).expect_err("a cyclic graph must error");
    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Model, got {err:?}"
    );
}

#[test]
fn missing_feed_is_model_error() {
    let model = turbonnx_onnx::__private::onnx::load_model(std::path::Path::new(
        "tests/data/node/test_add/model.onnx",
    ))
    .expect("vendored Add model should load");
    let session = Session::new(model).expect("Add is supported");
    let input_names = session.input_names();
    assert_eq!(input_names.len(), 2, "test_add has two graph inputs");

    let only_one = vec![(input_names[0].clone(), t_f32(&[1], vec![1.0]))];
    let err = session
        .run(only_one)
        .expect_err("running with only one of two feeds must error");
    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Model, got {err:?}"
    );
}

#[test]
fn empty_input_name_is_none() {
    // Clip(x, "", max): the empty middle name means "min" is absent, so this
    // is min(x, max) -- proves optional inputs are threaded through as None.
    let node = NodeProto {
        input: vec!["x".to_string(), String::new(), "max".to_string()],
        output: vec!["y".to_string()],
        op_type: "Clip".to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![node],
        input: vec![value_info("x"), value_info("max")],
        output: vec![value_info("y")],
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

    let session = Session::new(model).expect("Clip with an absent min is supported");
    let outputs = session
        .run(vec![
            ("x".to_string(), t_f32(&[3], vec![-1.0, 0.0, 5.0])),
            ("max".to_string(), t_f32(&[], vec![2.0])),
        ])
        .expect("run should succeed");

    assert_eq!(outputs.len(), 1);
    let (name, got) = &outputs[0];
    assert_eq!(name, "y");
    assert_close(
        "clip_min_absent",
        got,
        &t_f32(&[3], vec![-1.0, 0.0, 2.0]),
        1e-3,
        1e-5,
    );
}

/// A sparse initializer named "w" densifying to dense dims [2,2] with
/// non-zero values 5.0 at (0,1) and 7.0 at (1,0) -- flattened (row-major)
/// that's dense [0, 5, 7, 0] -- using whichever index encoding the caller
/// supplies.
fn sparse_w(indices_dims: Vec<i64>, indices_data: Vec<i64>) -> SparseTensorProto {
    SparseTensorProto {
        values: Some(TensorProto {
            name: "w".to_string(),
            data_type: 1, // FLOAT
            dims: vec![2],
            float_data: vec![5.0, 7.0],
            ..Default::default()
        }),
        indices: Some(TensorProto {
            data_type: 7, // INT64
            dims: indices_dims,
            int64_data: indices_data,
            ..Default::default()
        }),
        dims: vec![2, 2],
    }
}

fn run_sparse_add(sparse: SparseTensorProto) -> turbonnx_onnx::Result<turbonnx_onnx::Tensor> {
    let add = NodeProto {
        input: vec!["x".to_string(), "w".to_string()],
        output: vec!["y".to_string()],
        op_type: "Add".to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![add],
        sparse_initializer: vec![sparse],
        input: vec![value_info("x")],
        output: vec![value_info("y")],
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
    let session = Session::new(model)?;
    let outputs = session.run(vec![("x".to_string(), t_f32(&[2, 2], vec![0.0; 4]))])?;
    Ok(outputs.into_iter().next().expect("one output").1)
}

#[test]
fn sparse_initializer_with_linear_indices_feeds_add() {
    // Indices shape [NNZ] = [2]: linear (flattened) indices 1 and 2 into
    // the [2,2] dense tensor.
    let sparse = sparse_w(vec![2], vec![1, 2]);
    let got = run_sparse_add(sparse).expect("sparse initializer with linear indices must run");
    assert_close(
        "sparse_linear",
        &got,
        &t_f32(&[2, 2], vec![0.0, 5.0, 7.0, 0.0]),
        1e-6,
        1e-6,
    );
}

#[test]
fn sparse_initializer_with_coordinate_indices_feeds_add() {
    // Indices shape [NNZ, rank] = [2, 2]: coordinates (0,1) and (1,0).
    let sparse = sparse_w(vec![2, 2], vec![0, 1, 1, 0]);
    let got = run_sparse_add(sparse).expect("sparse initializer with coordinate indices must run");
    assert_close(
        "sparse_coord",
        &got,
        &t_f32(&[2, 2], vec![0.0, 5.0, 7.0, 0.0]),
        1e-6,
        1e-6,
    );
}

#[test]
fn sparse_initializer_with_i8_indices_feeds_add() {
    // Same [2,2] dense tensor as sparse_w, but with I8 linear indices
    // (ORT accepts I8 sparse indices, not just I64/I32).
    let sparse = SparseTensorProto {
        values: Some(TensorProto {
            name: "w".to_string(),
            data_type: 1, // FLOAT
            dims: vec![2],
            float_data: vec![5.0, 7.0],
            ..Default::default()
        }),
        indices: Some(TensorProto {
            data_type: 3, // INT8
            dims: vec![2],
            int32_data: vec![1, 2],
            ..Default::default()
        }),
        dims: vec![2, 2],
    };
    let got = run_sparse_add(sparse).expect("sparse initializer with I8 indices must run");
    assert_close(
        "sparse_i8",
        &got,
        &t_f32(&[2, 2], vec![0.0, 5.0, 7.0, 0.0]),
        1e-6,
        1e-6,
    );
}

#[test]
fn sparse_initializer_out_of_range_index_is_model_error() {
    // The [2,2] dense tensor has 4 elements (valid linear indices 0..=3);
    // 4 is out of range.
    let sparse = sparse_w(vec![2], vec![1, 4]);
    let err = run_sparse_add(sparse).expect_err("an out-of-range sparse index must error");
    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Model, got {err:?}"
    );
}

#[test]
fn sparse_initializer_oversized_dims_is_model_error_not_a_panic() {
    // i64::MAX * 3 overflows usize. This must be caught -- as Err(Model)
    // -- before any allocation sized by the (wrapped/wrong) product; a
    // oneshot test can't directly observe "nothing was allocated", but a
    // clean Err (rather than a debug-build overflow panic, or hanging/
    // OOMing on a huge allocation) is proof the checked multiply ran
    // first.
    let sparse = SparseTensorProto {
        values: Some(TensorProto {
            name: "w".to_string(),
            data_type: 1, // FLOAT
            dims: vec![1],
            float_data: vec![5.0],
            ..Default::default()
        }),
        indices: Some(TensorProto {
            data_type: 7, // INT64
            dims: vec![1],
            int64_data: vec![0],
            ..Default::default()
        }),
        dims: vec![i64::MAX, 3],
    };
    let err = run_sparse_add(sparse).expect_err("an overflowing dense shape must error");
    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Model, got {err:?}"
    );
}

#[test]
fn sparse_initializer_oversized_coordinate_strides_is_model_error_not_a_panic() {
    // dense_dims [0, i64::MAX, 3]: the *full* product is 0 (no overflow),
    // but computing row-major strides multiplies the trailing dims
    // (i64::MAX * 3) before the leading 0 ever applies -- a distinct
    // overflow from the dense_len one above, on the dims::iter().rev()
    // stride computation itself. nnz is 0 (no actual sparse entries;
    // the dense tensor is empty anyway), so this exercises only the
    // strides multiply, not the index-range checks.
    let sparse = SparseTensorProto {
        values: Some(TensorProto {
            name: "w".to_string(),
            data_type: 1, // FLOAT
            dims: vec![0],
            float_data: vec![],
            ..Default::default()
        }),
        indices: Some(TensorProto {
            data_type: 7, // INT64
            dims: vec![0, 3],
            int64_data: vec![],
            ..Default::default()
        }),
        dims: vec![0, i64::MAX, 3],
    };
    let err = run_sparse_add(sparse).expect_err("overflowing strides must error, not panic");
    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Model, got {err:?}"
    );
}

#[test]
fn sparse_initializer_duplicate_index_is_model_error() {
    // Linear index 1 appears twice: ambiguous which value (5.0 or 7.0)
    // should land there.
    let sparse = sparse_w(vec![2], vec![1, 1]);
    let err = run_sparse_add(sparse).expect_err("a duplicate sparse index must error");
    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Model, got {err:?}"
    );
}

#[test]
fn sparse_initializer_unsorted_unique_indices_are_accepted() {
    // Indices 2 then 1, i.e. descending -- not ascending as onnx.proto3
    // suggests, but unique, so unambiguous and accepted.
    let sparse = sparse_w(vec![2], vec![2, 1]);
    let got = run_sparse_add(sparse).expect("unsorted but unique sparse indices must run");
    assert_close(
        "sparse_unsorted",
        &got,
        &t_f32(&[2, 2], vec![0.0, 7.0, 5.0, 0.0]),
        1e-6,
        1e-6,
    );
}

#[test]
fn initializer_returned_directly_as_graph_output() {
    // No node at all: the graph output "w" resolves straight to an
    // initializer. Run the same Session twice to prove the initializer
    // isn't consumed/moved out on the first run.
    let w = t_f32(&[2], vec![3.0, 4.0]).to_proto("w");
    let graph = GraphProto {
        initializer: vec![w],
        output: vec![value_info("w")],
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

    let session = Session::new(model).expect("a graph with only an initializer output is valid");

    for _ in 0..2 {
        let outputs = session.run(vec![]).expect("run should succeed");
        assert_eq!(outputs.len(), 1);
        let (name, got) = &outputs[0];
        assert_eq!(name, "w");
        assert_close(
            "initializer_as_output",
            got,
            &t_f32(&[2], vec![3.0, 4.0]),
            1e-6,
            1e-6,
        );
    }
}

/// A graph output listed twice comes back twice, with the same value, both
/// for a node's output and for an initializer.
#[test]
fn graph_output_listed_twice_is_returned_twice() {
    let graph = GraphProto {
        node: vec![NodeProto {
            input: vec!["x".to_string()],
            output: vec!["y".to_string()],
            op_type: "Relu".to_string(),
            ..Default::default()
        }],
        input: vec![value_info("x")],
        initializer: vec![t_f32(&[1], vec![5.0]).to_proto("w")],
        output: ["y", "w", "y", "w"].map(value_info).to_vec(),
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 14,
        }],
        graph: Some(graph),
        ..Default::default()
    };
    let session = Session::new(model).expect("valid model");
    let x = t_f32(&[2], vec![1.0, -2.0]);
    let out = session.run(vec![("x".to_string(), x)]).expect("run");
    let names: Vec<&str> = out.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, ["y", "w", "y", "w"]);
    for (k, want) in [(0, vec![1.0, 0.0]), (2, vec![1.0, 0.0]), (3, vec![5.0])] {
        let len = want.len();
        assert_close("twice", &out[k].1, &t_f32(&[len], want), 0.0, 0.0);
    }
}

/// A one-node `op` session reading `x` and the weight `w`, which is an
/// initializer and, when `feedable`, also a graph input a feed can replace.
fn int8_weight_session(op: &str, w: &Tensor, feedable: bool) -> Session {
    int8_model(op, w, feedable, vec![], &["y"]).expect("a valid one-node int8 model")
}

/// `int8_weight_session`'s model plus the `extra` nodes, with `outputs` as
/// the graph outputs.
fn int8_model(
    op: &str,
    w: &Tensor,
    feedable: bool,
    extra: Vec<NodeProto>,
    outputs: &[&str],
) -> turbonnx_onnx::Result<Session> {
    let node = NodeProto {
        input: vec!["x".to_string(), "w".to_string()],
        output: vec!["y".to_string()],
        op_type: op.to_string(),
        ..Default::default()
    };
    let mut input = vec![value_info("x")];
    if feedable {
        input.push(value_info("w"));
    }
    let mut nodes = vec![node];
    nodes.extend(extra);
    let graph = GraphProto {
        node: nodes,
        initializer: vec![w.to_proto("w")],
        input,
        output: outputs.iter().map(|o| value_info(o)).collect(),
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 10,
        }],
        graph: Some(graph),
        ..Default::default()
    };
    Session::new(model)
}

/// A prepacked weight is held once: the session drops the decoded
/// initializer, unless a graph output or a reader that is not prepacked
/// still needs it.
#[test]
fn prepacked_int8_weight_is_held_once() {
    let x = t_u8(&[2, 3], vec![1, 2, 3, 4, 5, 6]);
    let w = t_i8(&[3, 2], vec![1, -1, 2, -2, 3, -3]);
    let want = t_i32(&[2, 2], vec![14, -14, 32, -32]);
    // A reader that takes `w` as is: Reshape(w, Shape(x)). It reads a value
    // computed from the feed, so it doesn't fold away at load.
    let node = |op: &str, input: &[&str], output: &str| NodeProto {
        input: input.iter().map(|s| s.to_string()).collect(),
        output: vec![output.to_string()],
        op_type: op.to_string(),
        ..Default::default()
    };
    let reader = vec![
        node("Shape", &["x"], "xs"),
        node("Reshape", &["w", "xs"], "wf"),
    ];
    // (extra nodes, graph outputs, expected `prepacked_weights()`)
    type Case<'a> = (Vec<NodeProto>, &'a [&'a str], (usize, usize));
    let cases: [Case; 4] = [
        (vec![], &["y"], (1, 0)),
        (vec![], &["y", "w"], (1, 1)),
        (reader, &["y", "wf"], (1, 1)),
        (vec![], &["y"], (0, 0)),
    ];
    for (i, (extra, outputs, want_counts)) in cases.into_iter().enumerate() {
        let feedable = i == 3;
        let s = int8_model("MatMulInteger", &w, feedable, extra, outputs).expect("valid model");
        assert_eq!(s.prepacked_weights(), want_counts, "case {i}");
        let got = s
            .run(vec![("x".to_string(), x.clone())])
            .expect("run")
            .remove(0)
            .1;
        assert_close(&format!("case {i}"), &got, &want, 0.0, 0.0);
    }
}

/// A zero-size weight with a huge other dim (`k = 0`): loading and running
/// either succeed or return `Err`, never panic.
#[test]
fn degenerate_int8_weight_does_not_panic() {
    let huge = 1usize << 61;
    let w = t_u8(&[0, huge], vec![]);
    if let Ok(s) = int8_model("MatMulInteger", &w, false, vec![], &["y"])
        && let Ok(mut out) = s.run(vec![("x".to_string(), t_u8(&[0, 0], vec![]))])
    {
        assert_eq!(out.remove(0).1.shape(), &[0, huge]);
    }
    let cw = t_u8(&[huge, 0, 1, 1], vec![]);
    if let Ok(s) = int8_model("ConvInteger", &cw, false, vec![], &["y"])
        && let Ok(mut out) = s.run(vec![("x".to_string(), t_u8(&[0, 0, 1, 1], vec![]))])
    {
        assert_eq!(out.remove(0).1.shape(), &[0, huge, 1, 1]);
    }
}

/// `Session::new` packs an int8 weight once; a weight that is also a graph
/// input must not be prepacked, or a fed replacement would be ignored.
#[test]
fn int8_prepacked_weight_matches_and_a_fed_weight_replaces_it() {
    // MatMulInteger: x [2, 3] u8 times w [3, 2] i8.
    let x = t_u8(&[2, 3], vec![1, 2, 3, 4, 5, 6]);
    let w = t_i8(&[3, 2], vec![1, -1, 2, -2, 3, -3]);
    let fed = t_i8(&[3, 2], vec![0, 1, 0, 1, 0, 1]);
    // ConvInteger: a 1x1 conv of x [1, 1, 2, 2] u8 into 2 channels.
    let cx = t_u8(&[1, 1, 2, 2], vec![1, 2, 3, 4]);
    let cw = t_i8(&[2, 1, 1, 1], vec![2, -1]);
    let cfed = t_i8(&[2, 1, 1, 1], vec![1, 0]);
    let cases = [
        (
            "MatMulInteger",
            &x,
            &w,
            &fed,
            t_i32(&[2, 2], vec![14, -14, 32, -32]),
            t_i32(&[2, 2], vec![0, 6, 0, 15]),
        ),
        (
            "ConvInteger",
            &cx,
            &cw,
            &cfed,
            t_i32(&[1, 2, 2, 2], vec![2, 4, 6, 8, -1, -2, -3, -4]),
            t_i32(&[1, 2, 2, 2], vec![1, 2, 3, 4, 0, 0, 0, 0]),
        ),
    ];
    for (op, x, w, fed, want, want_fed) in cases {
        let run = |s: &Session, feeds: Vec<(&str, &Tensor)>| {
            let feeds = feeds
                .into_iter()
                .map(|(n, t)| (n.to_string(), t.clone()))
                .collect();
            s.run(feeds).expect("run").remove(0).1
        };
        for feedable in [false, true] {
            let s = int8_weight_session(op, w, feedable);
            let got = run(&s, vec![("x", x)]);
            assert_close(&format!("{op} feedable={feedable}"), &got, &want, 0.0, 0.0);
        }
        let s = int8_weight_session(op, w, true);
        let got = run(&s, vec![("x", x), ("w", fed)]);
        assert_close(&format!("{op} with w fed"), &got, &want_fed, 0.0, 0.0);
    }
}

#[test]
fn clip_min_shape_1_1_is_rejected() {
    // [1,1] has exactly one element but is not a scalar by ORT's
    // TensorShape::IsScalar (shape [] or [1] only).
    let x = t_f32(&[2], vec![-1.0, 5.0]);
    let min = turbonnx_onnx::Tensor::F32(
        ndarray::ArrayD::from_shape_vec(ndarray::IxDyn(&[1, 1]), vec![0.0]).unwrap(),
    );
    let err =
        run_node("Clip", 14, vec![], vec![x, min], 1).expect_err("[1,1] min must be rejected");
    assert!(
        matches!(err, TurbonnxError::Shape(_)),
        "expected Shape, got {err:?}"
    );
}

#[test]
fn clip_min_shape_1_is_accepted() {
    let x = t_f32(&[2], vec![-1.0, 5.0]);
    let min = t_f32(&[1], vec![0.0]);
    let outputs = run_node("Clip", 14, vec![], vec![x, min], 1).expect("[1] min must be accepted");
    assert_close(
        "clip_shape1",
        &outputs[0],
        &t_f32(&[2], vec![0.0, 5.0]),
        1e-6,
        1e-6,
    );
}

#[test]
fn constant_value_float_is_a_scalar_f32() {
    let attrs = vec![AttributeProto {
        name: "value_float".to_string(),
        f: 3.5,
        ..Default::default()
    }];
    let outputs = run_node("Constant", 14, attrs, vec![], 1).expect("value_float is supported");
    assert_close(
        "constant_value_float",
        &outputs[0],
        &t_f32(&[], vec![3.5]),
        0.0,
        0.0,
    );
}

#[test]
fn constant_without_a_supported_value_attr_is_unsupported() {
    // `sparse_value` is a real Constant attribute turbonnx does not
    // implement: it must error, never panic.
    let attrs = vec![AttributeProto {
        name: "sparse_value".to_string(),
        ..Default::default()
    }];
    let err =
        run_node("Constant", 14, attrs, vec![], 1).expect_err("sparse_value is not implemented");
    assert!(matches!(err, TurbonnxError::Unsupported { .. }));
}

#[test]
fn add_dtype_mismatch_is_type_error() {
    let a = t_f32(&[1], vec![1.0]);
    let b = common::t_i64(&[1], vec![1]);
    let err = run_node("Add", 14, vec![], vec![a, b], 1).expect_err("dtype mismatch must error");
    assert!(
        matches!(err, TurbonnxError::Type(_)),
        "expected Type, got {err:?}"
    );
}

#[test]
fn add_incompatible_shapes_is_shape_error() {
    let a = t_f32(&[2], vec![1.0, 2.0]);
    let b = t_f32(&[3], vec![1.0, 2.0, 3.0]);
    let err =
        run_node("Add", 14, vec![], vec![a, b], 1).expect_err("incompatible shapes must error");
    assert!(
        matches!(err, TurbonnxError::Shape(_)),
        "expected Shape, got {err:?}"
    );
}

#[test]
fn initializer_survives_dropping_across_repeated_runs() {
    // Add(x, w) -> t ; Identity(t) -> y, with `w` an initializer. `w` is
    // consumed once (by the Add) and is also not a graph output, so it is
    // exactly the kind of value `compute_drop_plan` must *not* schedule
    // for eviction -- and `Session::run` must not re-decode it either.
    // Running twice with different `x` proves both: a stale/dropped or
    // re-decoded-wrong initializer would corrupt the second run.
    let w = t_f32(&[2], vec![10.0, 20.0]).to_proto("w");
    let add = NodeProto {
        input: vec!["x".to_string(), "w".to_string()],
        output: vec!["t".to_string()],
        op_type: "Add".to_string(),
        ..Default::default()
    };
    let id = NodeProto {
        input: vec!["t".to_string()],
        output: vec!["y".to_string()],
        op_type: "Identity".to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![add, id],
        initializer: vec![w],
        input: vec![value_info("x")],
        output: vec![value_info("y")],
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

    let session = Session::new(model).expect("Add+Identity with an initializer is supported");

    let first = session
        .run(vec![("x".to_string(), t_f32(&[2], vec![1.0, 2.0]))])
        .expect("first run should succeed");
    assert_eq!(first.len(), 1);
    assert_close(
        "first_run",
        &first[0].1,
        &t_f32(&[2], vec![11.0, 22.0]),
        1e-6,
        1e-6,
    );

    let second = session
        .run(vec![("x".to_string(), t_f32(&[2], vec![5.0, 5.0]))])
        .expect("second run should succeed");
    assert_eq!(second.len(), 1);
    assert_close(
        "second_run",
        &second[0].1,
        &t_f32(&[2], vec![15.0, 25.0]),
        1e-6,
        1e-6,
    );
}

#[test]
fn add_i8_wraps_on_overflow_without_panicking() {
    let a = common::t_i8(&[1], vec![120]);
    let b = common::t_i8(&[1], vec![10]);
    let outputs = run_node("Add", 14, vec![], vec![a, b], 1).expect("wrapping add must not panic");
    match &outputs[0] {
        turbonnx_onnx::Tensor::I8(arr) => assert_eq!(arr[[0]], 120i8.wrapping_add(10)),
        other => panic!("expected I8, got {other:?}"),
    }
}

fn identity(input: &str, output: &str) -> NodeProto {
    NodeProto {
        input: vec![input.to_string()],
        output: vec![output.to_string()],
        op_type: "Identity".to_string(),
        ..Default::default()
    }
}

fn model_of(
    nodes: Vec<NodeProto>,
    inputs: &[&str],
    outputs: &[&str],
    inits: Vec<TensorProto>,
) -> ModelProto {
    ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 14,
        }],
        graph: Some(GraphProto {
            node: nodes,
            input: inputs.iter().map(|n| value_info(n)).collect(),
            output: outputs.iter().map(|n| value_info(n)).collect(),
            initializer: inits,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn f32_init(name: &str, v: f32) -> TensorProto {
    TensorProto {
        name: name.to_string(),
        data_type: 1,
        dims: vec![1],
        float_data: vec![v],
        ..Default::default()
    }
}

fn model_err(model: ModelProto) -> String {
    match Session::new(model) {
        Err(TurbonnxError::Model(m)) => m,
        other => panic!("expected Err(Model), got {:?}", other.map(|_| "a session")),
    }
}

/// The graph must be SSA, as ORT requires: a node output may not reuse an
/// initializer's, a graph input's or another node's name.
#[test]
fn a_node_output_that_redefines_a_name_is_rejected() {
    let m = model_of(
        vec![identity("x", "w")],
        &["x"],
        &["w"],
        vec![f32_init("w", 1.0)],
    );
    assert!(model_err(m).contains("redefines a graph input or initializer"));

    let m = model_of(
        vec![identity("w", "x")],
        &["x"],
        &["x"],
        vec![f32_init("w", 1.0)],
    );
    assert!(model_err(m).contains("redefines a graph input or initializer"));

    let m = model_of(
        vec![identity("x", "y"), identity("x", "y")],
        &["x"],
        &["y"],
        vec![],
    );
    assert!(model_err(m).contains("duplicate output name 'y'"));
}

fn one_f32(v: f32) -> turbonnx_onnx::Tensor {
    t_f32(&[1], vec![v])
}

#[test]
fn feeds_are_checked_against_the_graph_inputs() {
    let model = || {
        model_of(
            vec![identity("x", "y")],
            &["x"],
            &["y"],
            vec![f32_init("w", 1.0)],
        )
    };
    let session = Session::new(model()).expect("valid model");
    let run_err = |feed: Vec<(&str, f32)>| {
        let feed = feed
            .into_iter()
            .map(|(n, v)| (n.to_string(), one_f32(v)))
            .collect();
        match session.run(feed) {
            Err(TurbonnxError::Model(m)) => m,
            other => panic!("expected Err(Model), got {other:?}"),
        }
    };
    assert_eq!(
        run_err(vec![("x", 1.0), ("z", 2.0)]),
        "invalid input name: z"
    );
    // An initializer is not a graph input, so it can't be replaced by a feed.
    assert_eq!(
        run_err(vec![("x", 1.0), ("w", 2.0)]),
        "invalid input name: w"
    );
    assert_eq!(
        run_err(vec![("x", 1.0), ("x", 2.0)]),
        "input 'x' is fed more than once"
    );
    assert_eq!(run_err(vec![]), "missing input: x");
}

/// 50,000 Identity nodes in reverse dependency order: the sort is linear,
/// so building the session is fast.
#[test]
fn a_long_reversed_chain_sorts_quickly() {
    const N: usize = 50_000;
    let name = |i: usize| {
        if i == 0 {
            "x".to_string()
        } else {
            format!("v{i}")
        }
    };
    let nodes: Vec<NodeProto> = (1..=N)
        .rev()
        .map(|i| identity(&name(i - 1), &name(i)))
        .collect();
    let last = name(N);
    let model = model_of(nodes, &["x"], &[&last], vec![]);
    let start = std::time::Instant::now();
    let session = Session::new(model).expect("a valid chain");
    let elapsed = start.elapsed();
    assert!(elapsed.as_secs_f64() < 1.0, "Session::new took {elapsed:?}");
    let out = session
        .run(vec![("x".to_string(), one_f32(3.0))])
        .expect("runs");
    assert_close("chain", &out[0].1, &one_f32(3.0), 0.0, 0.0);
}

/// `turbonnx info` and `Session::new` share one per-node check, which
/// refuses attributes turbonnx doesn't implement up front.
#[test]
fn unsupported_attributes_are_refused_at_session_new() {
    let attr_i = |name: &str, i: i64| AttributeProto {
        name: name.to_string(),
        i,
        ..Default::default()
    };
    let attr_s = |name: &str, s: &str| AttributeProto {
        name: name.to_string(),
        s: s.as_bytes().to_vec(),
        ..Default::default()
    };
    let node = |op: &str, inputs: &[&str], attrs: Vec<AttributeProto>| NodeProto {
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: vec!["y".to_string()],
        op_type: op.to_string(),
        attribute: attrs,
        ..Default::default()
    };
    let cases = [
        (
            node(
                "Resize",
                &["x", "", "s"],
                vec![attr_s("mode", "linear"), attr_i("antialias", 1)],
            ),
            "Resize (antialias)",
        ),
        (
            node(
                "Resize",
                &["x", "", "", "s"],
                vec![attr_s("keep_aspect_ratio_policy", "not_larger")],
            ),
            "Resize (keep_aspect_ratio_policy)",
        ),
        (
            node("GridSample", &["x", "s"], vec![attr_s("mode", "cubic")]),
            "GridSample (cubic)",
        ),
        (
            node("Constant", &[], vec![attr_s("value_string", "a")]),
            "Constant",
        ),
    ];
    for (n, want) in cases {
        let mut m = model_of(vec![n], &["x", "s"], &["y"], vec![]);
        m.opset_import[0].version = 20;
        match Session::new(m) {
            Err(TurbonnxError::Unsupported { op, .. }) => assert_eq!(op, want),
            other => panic!(
                "{want}: expected Unsupported, got {:?}",
                other.map(|_| "a session")
            ),
        }
    }
    // The policy only matters with `sizes`; with `scales` the node runs.
    let n = node(
        "Resize",
        &["x", "", "s"],
        vec![attr_s("keep_aspect_ratio_policy", "not_larger")],
    );
    let mut m = model_of(vec![n], &["x", "s"], &["y"], vec![]);
    m.opset_import[0].version = 20;
    Session::new(m).expect("keep_aspect_ratio_policy without sizes is accepted");
}

/// An opset-13 session of `nodes` fed `x`, with the initializers `inits`
/// and the graph outputs `outputs`.
fn f32_model(nodes: Vec<NodeProto>, inits: &[(&str, &Tensor)], outputs: &[&str]) -> Session {
    let graph = GraphProto {
        node: nodes,
        initializer: inits.iter().map(|(n, t)| t.to_proto(n)).collect(),
        input: vec![value_info("x")],
        output: outputs.iter().map(|o| value_info(o)).collect(),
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
    .expect("a valid model")
}

/// `op(inputs) -> output` with the attributes `ints` and `floats`.
fn op_node(
    op: &str,
    inputs: &[&str],
    output: &str,
    ints: &[(&str, i64)],
    floats: &[(&str, f32)],
) -> NodeProto {
    let ints = ints.iter().map(|&(name, i)| AttributeProto {
        name: name.to_string(),
        i,
        ..Default::default()
    });
    let floats = floats.iter().map(|&(name, f)| AttributeProto {
        name: name.to_string(),
        f,
        ..Default::default()
    });
    NodeProto {
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: vec![output.to_string()],
        op_type: op.to_string(),
        attribute: ints.chain(floats).collect(),
        ..Default::default()
    }
}

/// A constant f32 B with k = 0 (`[0, n]`, or `[n, 0]` under transB) loads
/// and runs as the empty sum: MatMul gives zeros, Gemm `beta * C`, as
/// before the weight was packed at load.
#[test]
fn zero_depth_constant_b_loads_and_runs() {
    let x = t_f32(&[2, 0], vec![]);
    let c = t_f32(&[3], vec![1.0, -2.0, 4.0]);
    let cases = [
        ("MatMul", t_f32(&[0, 3], vec![]), 0, vec![0.0; 6]),
        (
            "Gemm",
            t_f32(&[0, 3], vec![]),
            0,
            [0.5, -1.0, 2.0].repeat(2),
        ),
        (
            "Gemm",
            t_f32(&[3, 0], vec![]),
            1,
            [0.5, -1.0, 2.0].repeat(2),
        ),
    ];
    for (op, w, trans_b, want) in cases {
        let node = if op == "MatMul" {
            op_node(op, &["x", "w"], "y", &[], &[])
        } else {
            op_node(
                op,
                &["x", "w", "c"],
                "y",
                &[("transB", trans_b)],
                &[("beta", 0.5)],
            )
        };
        let s = f32_model(vec![node], &[("w", &w), ("c", &c)], &["y"]);
        let got = s
            .run(vec![("x".to_string(), x.clone())])
            .expect("run")
            .remove(0)
            .1;
        assert_close(op, &got, &t_f32(&[2, 3], want), 0.0, 0.0);
    }
}

/// A weight several nodes read the same way is packed once, f32 and int8,
/// and the decoded initializer is dropped.
#[test]
fn shared_weight_is_packed_once() {
    let w = t_f32(&[3, 2], vec![1.0, -1.0, 2.0, 0.5, 3.0, -3.0]);
    let x = t_f32(&[2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let want = t_f32(&[2, 2], vec![14.0, -9.0, 32.0, -19.5]);
    let wt = t_f32(&[2, 3], vec![1.0, 2.0, 3.0, -1.0, 0.5, -3.0]);
    let models = [
        (
            vec![
                op_node("MatMul", &["x", "w"], "y1", &[], &[]),
                op_node("MatMul", &["x", "w"], "y2", &[], &[]),
            ],
            ("w", &w),
        ),
        (
            vec![
                op_node("Gemm", &["x", "w"], "y1", &[("transB", 1)], &[]),
                op_node("Gemm", &["x", "w"], "y2", &[("transB", 1)], &[]),
            ],
            ("w", &wt),
        ),
    ];
    for (i, (nodes, init)) in models.into_iter().enumerate() {
        let s = f32_model(nodes, &[init], &["y1", "y2"]);
        if cfg!(target_arch = "aarch64") {
            assert_eq!(s.prepacked_f32_weights(), (2, 0), "model {i}");
            assert_eq!(s.distinct_packings(), (0, 1), "model {i}");
        }
        for (name, got) in s.run(vec![("x".to_string(), x.clone())]).expect("run") {
            assert_close(&format!("model {i} {name}"), &got, &want, 0.0, 0.0);
        }
    }
    let wi = t_i8(&[3, 2], vec![1, -1, 2, -2, 3, -3]);
    let extra = vec![op_node("MatMulInteger", &["x", "w"], "y2", &[], &[])];
    let s = int8_model("MatMulInteger", &wi, false, extra, &["y", "y2"]).expect("valid model");
    assert_eq!(s.prepacked_weights(), (2, 0));
    assert_eq!(s.distinct_packings(), (1, 0));
}

/// Only a weight layer whose output a DynamicQuantizeLinear reads keeps the
/// gemm crate: not a product of two activations feeding one, nor a weight
/// layer feeding none.
#[test]
fn only_weight_layers_feeding_a_dynamic_quantize_keep_the_gemm_crate() {
    let w = t_f32(&[3, 3], (0..9).map(|v| v as f32).collect());
    let dql = |input: &str, tag: &str| NodeProto {
        input: vec![input.to_string()],
        output: ["q", "s", "z"]
            .iter()
            .map(|o| format!("{o}{tag}"))
            .collect(),
        op_type: "DynamicQuantizeLinear".to_string(),
        ..Default::default()
    };
    let nodes = vec![
        op_node("MatMul", &["x", "w1"], "a", &[], &[]),
        op_node("Relu", &["a"], "ar", &[], &[]),
        dql("ar", "1"),
        op_node("Transpose", &["x"], "xt", &[], &[]),
        op_node("MatMul", &["x", "xt"], "b", &[], &[]),
        dql("b", "2"),
        op_node("MatMul", &["x", "w2"], "y", &[], &[]),
        // A weight read by a non-GEMM op feeding a quantize: no f32 product
        // to place, so not counted.
        op_node("Add", &["x", "w3"], "c", &[], &[]),
        dql("c", "3"),
    ];
    let s = f32_model(
        nodes,
        &[("w1", &w), ("w2", &w), ("w3", &w)],
        &["q1", "q2", "y", "q3"],
    );
    assert_eq!(s.gemm_crate_nodes(), 1);
    if cfg!(target_arch = "aarch64") {
        assert_eq!(s.prepacked_f32_weights(), (1, 0), "only w2's reader packs");
    }
}

/// A ConvTranspose's constant W is transposed once at load and the decoded W dropped, so one
/// copy is held, and nodes reading it with the same group share it. Each gives the bits of the
/// same op with W fed (transposed per run): the 2x2 stride-2 direct path, and the grouped
/// col2im one.
#[test]
fn conv_transpose_holds_w_transposed_once() {
    let w = t_f32(
        &[4, 3, 2, 2],
        (0..48).map(|v| (v as f32 * 0.37).sin()).collect(),
    );
    let x = t_f32(
        &[1, 4, 3, 5],
        (0..60).map(|v| (v as f32 * 0.21).cos()).collect(),
    );
    let strides = AttributeProto {
        name: "strides".to_string(),
        ints: vec![2, 2],
        ..Default::default()
    };
    let mut nodes = Vec::new();
    for y in ["y1", "y2"] {
        let mut n = op_node("ConvTranspose", &["x", "w"], y, &[], &[]);
        n.attribute.push(strides.clone());
        nodes.push(n);
    }
    nodes.push(op_node(
        "ConvTranspose",
        &["x", "w"],
        "y3",
        &[("group", 2)],
        &[],
    ));
    let s = f32_model(nodes.clone(), &[("w", &w)], &["y1", "y2", "y3"]);
    assert_eq!(s.prepacked_conv_t_weights(), (3, 0));
    let got = s.run(vec![("x".to_string(), x.clone())]).expect("run");
    for (node, (name, y)) in nodes.into_iter().zip(got) {
        let fed = run_node(
            "ConvTranspose",
            13,
            node.attribute,
            vec![x.clone(), w.clone()],
            1,
        )
        .expect("fed W")
        .remove(0);
        assert_close(&name, &y, &fed, 0.0, 0.0);
    }
}

/// x -> Relu -> Mul(2) named `name` -> Add(x) -> y, on 256 KiB values (so the arena holds
/// slots), and a constant `c = Add(k, k)` that the optimiser folds at load.
fn panic_model(name: &str, fold_name: &str) -> ModelProto {
    let node = |op: &str, ins: &[&str], out: &str, node_name: &str| NodeProto {
        op_type: op.to_string(),
        input: ins.iter().map(|s| s.to_string()).collect(),
        output: vec![out.to_string()],
        name: node_name.to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![
            node("Add", &["k", "k"], "c", fold_name),
            node("Relu", &["x"], "r", "relu"),
            node("Mul", &["r", "c"], "m", name),
            node("Add", &["m", "x"], "y", "add"),
        ],
        initializer: vec![t_f32(&[1], vec![1.0]).to_proto("k")],
        input: vec![value_info("x")],
        output: vec![value_info("y")],
        ..Default::default()
    };
    ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(graph),
        ..Default::default()
    }
}

fn panic_feed() -> Vec<(String, Tensor)> {
    let n = 64 * 32 * 32;
    let x = (0..n).map(|i| (i % 97) as f32 - 48.0).collect();
    vec![("x".to_string(), t_f32(&[1, 64, 32, 32], x))]
}

fn f32_bits(t: &Tensor) -> Vec<u32> {
    match t {
        Tensor::F32(a) => a.iter().map(|v| v.to_bits()).collect(),
        other => panic!("expected F32, got {other:?}"),
    }
}

/// A panic inside an op, on a pool worker, is an `Err` from `run`; the same session's next run
/// gives a fresh session's bits, its slots and budget charge are back as they were, and `trim`
/// still works.
#[test]
fn a_panic_inside_an_op_is_an_error_and_the_session_recovers() {
    const NODE: &str = "forced_panic_in_a_run";
    let s = Session::new(panic_model(NODE, "fold")).expect("load");
    let want = f32_bits(
        &Session::new(panic_model(NODE, "fold"))
            .unwrap()
            .run(panic_feed())
            .unwrap()[0]
            .1,
    );
    s.run(panic_feed()).expect("a run before the panic");
    assert!(s.arena_stats().is_some(), "the slots are parked");
    let held = s.budget_used();

    turbonnx_onnx::__private::ops::set_panic_node(NODE, true);
    let got = s.run(panic_feed());
    turbonnx_onnx::__private::ops::set_panic_node(NODE, false);
    let msg = got.expect_err("the forced panic").to_string();
    assert!(
        msg.contains("panicked") && msg.contains("forced panic in node"),
        "{msg}"
    );
    assert!(
        s.arena_stats().is_none(),
        "the panicked run's slots were not freed"
    );
    assert_eq!(s.budget_used(), held, "the panicked run left bytes charged");

    for round in ["after the panic", "again"] {
        let out = s
            .run(panic_feed())
            .unwrap_or_else(|e| panic!("{round}: {e}"));
        assert_eq!(f32_bits(&out[0].1), want, "{round}");
    }
    assert!(s.arena_stats().is_some());
    s.trim();
    assert!(s.arena_stats().is_none(), "trim freed the slots");
    let out = s.run(panic_feed()).expect("after trim");
    assert_eq!(f32_bits(&out[0].1), want, "after trim");
}

/// A panic while the load prepares a node is an `Err` from `Session::new`.
#[test]
fn a_panic_while_loading_is_an_error() {
    const NODE: &str = "forced_panic_at_load";
    const HOOK: &str = "prepare:forced_panic_at_load";
    turbonnx_onnx::__private::ops::set_panic_node(HOOK, true);
    let got = Session::new(panic_model(NODE, "fold"));
    turbonnx_onnx::__private::ops::set_panic_node(HOOK, false);
    let msg = got.expect_err("the forced panic").to_string();
    assert!(msg.contains("loading the model panicked"), "{msg}");
}

/// A panic in an op constant folding runs at load leaves that node unfolded: the load
/// succeeds, the node runs with the graph, and the outputs are a fresh session's.
#[test]
fn a_panic_while_folding_leaves_the_node_unfolded() {
    const NODE: &str = "forced_panic_in_a_fold";
    let want = Session::new(panic_model("mul", NODE)).expect("load");
    assert_eq!(want.opt_stats().0["const_fold"], 1, "the constant folds");
    let want = f32_bits(&want.run(panic_feed()).expect("run")[0].1);
    turbonnx_onnx::__private::ops::set_panic_node(NODE, true);
    let got = Session::new(panic_model("mul", NODE));
    turbonnx_onnx::__private::ops::set_panic_node(NODE, false);
    let s = got.expect("a fold that panics is skipped, not an error");
    assert_eq!(
        s.opt_stats().0["const_fold"],
        0,
        "the panicking fold stays a node"
    );
    let out = s.run(panic_feed()).expect("run");
    assert_eq!(f32_bits(&out[0].1), want);
}

/// Two initializers of one name, dense or sparse, are a model error: neither silently wins
/// (ORT refuses such a file too).
#[test]
fn a_duplicate_initializer_name_is_a_model_error() {
    let dense = |v: f32| t_f32(&[2, 2], vec![v; 4]).to_proto("w");
    let sparse = || sparse_w(vec![2], vec![1, 2]);
    let cases: [(&str, Vec<TensorProto>, Vec<SparseTensorProto>); 3] = [
        ("dense twice", vec![dense(1.0), dense(2.0)], vec![]),
        ("dense and sparse", vec![dense(1.0)], vec![sparse()]),
        ("sparse twice", vec![], vec![sparse(), sparse()]),
    ];
    for (label, initializer, sparse_initializer) in cases {
        let graph = GraphProto {
            node: vec![NodeProto {
                input: vec!["x".to_string(), "w".to_string()],
                output: vec!["y".to_string()],
                op_type: "Add".to_string(),
                ..Default::default()
            }],
            initializer,
            sparse_initializer,
            input: vec![value_info("x")],
            output: vec![value_info("y")],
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
        match Session::new(model) {
            Err(TurbonnxError::Model(msg)) => {
                assert!(
                    msg.contains("'w'") && msg.contains("more than once"),
                    "{label}: {msg}"
                )
            }
            Err(other) => panic!("{label}: expected Model, got {other:?}"),
            Ok(_) => panic!("{label}: loaded"),
        }
    }
}
