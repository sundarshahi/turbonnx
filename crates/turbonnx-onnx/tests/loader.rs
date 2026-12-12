use std::io::Write;

use prost::Message;
use turbonnx_onnx::__private::onnx::{
    GraphProto, ModelProto, SparseTensorProto, StringStringEntryProto, TensorProto, load_model,
};
use turbonnx_onnx::TurbonnxError;

fn external_data_entry(key: &str, value: &str) -> StringStringEntryProto {
    StringStringEntryProto {
        key: key.to_string(),
        value: value.to_string(),
    }
}

fn model_with_one_external_initializer(location: &str) -> ModelProto {
    let tensor = TensorProto {
        name: "w".to_string(),
        data_type: 1,     // FLOAT
        data_location: 1, // EXTERNAL
        external_data: vec![external_data_entry("location", location)],
        ..Default::default()
    };
    let graph = GraphProto {
        name: "g".to_string(),
        initializer: vec![tensor],
        ..Default::default()
    };
    ModelProto {
        ir_version: 10,
        graph: Some(graph),
        ..Default::default()
    }
}

#[test]
fn loads_vendored_add_model() {
    let model = load_model(std::path::Path::new("tests/data/node/test_add/model.onnx"))
        .expect("vendored Add model should load");
    let graph = model.graph.expect("model has a graph");
    assert_eq!(graph.node.len(), 1);
    assert_eq!(graph.node[0].op_type, "Add");
}

#[test]
fn rejects_external_data_outside_model_dir() {
    let dir = tempfile::tempdir().unwrap();
    let model = model_with_one_external_initializer("../outside.bin");
    let model_path = dir.path().join("model.onnx");
    std::fs::write(&model_path, model.encode_to_vec()).unwrap();

    let err = load_model(&model_path).expect_err("escaping external_data must be rejected");
    match err {
        TurbonnxError::Model(m) => assert!(
            m.contains("outside the model directory"),
            "unexpected error message: {m}"
        ),
        other => panic!("expected Model error, got {other:?}"),
    }
}

#[test]
fn rejects_absolute_external_data_path() {
    let dir = tempfile::tempdir().unwrap();
    let model = model_with_one_external_initializer("/etc/passwd");
    let model_path = dir.path().join("model.onnx");
    std::fs::write(&model_path, model.encode_to_vec()).unwrap();

    let err = load_model(&model_path).expect_err("absolute external_data path must be rejected");
    assert!(matches!(err, TurbonnxError::Model(_)));
}

#[test]
fn reads_external_data_with_offset_and_length() {
    let dir = tempfile::tempdir().unwrap();
    let weights: Vec<u8> = (0..16u8).collect();
    std::fs::write(dir.path().join("weights.bin"), &weights).unwrap();

    let tensor = TensorProto {
        name: "w".to_string(),
        data_type: 1,
        data_location: 1,
        external_data: vec![
            external_data_entry("location", "weights.bin"),
            external_data_entry("offset", "4"),
            external_data_entry("length", "8"),
        ],
        ..Default::default()
    };
    let graph = GraphProto {
        name: "g".to_string(),
        initializer: vec![tensor],
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        graph: Some(graph),
        ..Default::default()
    };
    let model_path = dir.path().join("model.onnx");
    std::fs::write(&model_path, model.encode_to_vec()).unwrap();

    let loaded = load_model(&model_path).expect("offset/length external data should load");
    let graph = loaded.graph.expect("model has a graph");
    assert_eq!(
        graph.initializer[0].raw_data,
        vec![4, 5, 6, 7, 8, 9, 10, 11]
    );
    assert_eq!(graph.initializer[0].data_location, 0 /* DEFAULT */);
}

#[test]
fn empty_external_data_location_is_model_error() {
    // The problem here is a malformed model (an external_data entry that
    // names no file), not an I/O failure, so this must not surface as
    // TurbonnxError::Io.
    let dir = tempfile::tempdir().unwrap();
    let model = model_with_one_external_initializer("");
    let model_path = dir.path().join("model.onnx");
    std::fs::write(&model_path, model.encode_to_vec()).unwrap();

    let err =
        load_model(&model_path).expect_err("an empty external_data location must be rejected");
    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Model, got {err:?}"
    );
}

#[test]
fn sparse_initializer_external_data_is_inlined() {
    let dir = tempfile::tempdir().unwrap();
    let values_bytes: Vec<u8> = 5.0f32.to_le_bytes().to_vec();
    std::fs::write(dir.path().join("values.bin"), &values_bytes).unwrap();

    let values_tensor = TensorProto {
        name: "w_values".to_string(),
        data_type: 1, // FLOAT
        dims: vec![1],
        data_location: 1, // EXTERNAL
        external_data: vec![external_data_entry("location", "values.bin")],
        ..Default::default()
    };
    let indices_tensor = TensorProto {
        name: "w_indices".to_string(),
        data_type: 7, // INT64
        dims: vec![1],
        int64_data: vec![0],
        ..Default::default()
    };
    let sparse = SparseTensorProto {
        values: Some(values_tensor),
        indices: Some(indices_tensor),
        dims: vec![1],
    };
    let graph = GraphProto {
        name: "g".to_string(),
        sparse_initializer: vec![sparse],
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        graph: Some(graph),
        ..Default::default()
    };
    let model_path = dir.path().join("model.onnx");
    std::fs::write(&model_path, model.encode_to_vec()).unwrap();

    let loaded = load_model(&model_path).expect("sparse initializer external data should load");
    let graph = loaded.graph.expect("model has a graph");
    let values = graph.sparse_initializer[0]
        .values
        .as_ref()
        .expect("values present");
    assert_eq!(values.raw_data, values_bytes);
    assert_eq!(values.data_location, 0 /* DEFAULT */);
}

#[test]
fn truncated_file_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let full = std::fs::read("tests/data/node/test_add/model.onnx").unwrap();
    let truncated = &full[..10];
    let model_path = dir.path().join("model.onnx");
    let mut f = std::fs::File::create(&model_path).unwrap();
    f.write_all(truncated).unwrap();
    drop(f);

    let result = load_model(&model_path);
    assert!(result.is_err());
}

/// Writes a one-initializer model whose external data is `target` (made by
/// `make`) and loads it.
fn load_with_external_target(make: impl FnOnce(&std::path::Path)) -> TurbonnxError {
    let dir = tempfile::tempdir().unwrap();
    make(&dir.path().join("weights.bin"));
    let model = model_with_one_external_initializer("weights.bin");
    let model_path = dir.path().join("model.onnx");
    std::fs::write(&model_path, model.encode_to_vec()).unwrap();
    load_model(&model_path).expect_err("a non-regular external data file must be rejected")
}

#[test]
fn rejects_a_directory_as_external_data() {
    let err = load_with_external_target(|p| std::fs::create_dir(p).unwrap());
    assert!(
        matches!(&err, TurbonnxError::Model(m) if m.contains("not a regular file")),
        "{err:?}"
    );
}

/// A FIFO would block the reader forever; it must be refused before any
/// read. Made with the system `mkfifo` (std has no binding); skipped where
/// that tool is missing.
#[cfg(unix)]
#[test]
fn rejects_a_fifo_as_external_data_without_blocking() {
    let probe = tempfile::tempdir().unwrap();
    if std::process::Command::new("mkfifo")
        .arg(probe.path().join("p"))
        .status()
        .map_or(true, |s| !s.success())
    {
        eprintln!("mkfifo unavailable; skipping");
        return;
    }
    let err = load_with_external_target(|p| {
        assert!(
            std::process::Command::new("mkfifo")
                .arg(p)
                .status()
                .unwrap()
                .success()
        );
    });
    assert!(
        matches!(&err, TurbonnxError::Model(m) if m.contains("not a regular file")),
        "{err:?}"
    );
}

/// `Session::from_path` (the CLI's mapped load) reads external data too: two
/// tensors from one external file, at their offsets, run through a node; and
/// a range past the file's end is refused, not read.
#[test]
fn from_path_reads_external_data_through_the_mapping() {
    use turbonnx_onnx::__private::onnx::{NodeProto, OperatorSetIdProto, ValueInfoProto};
    use turbonnx_onnx::{Session, Tensor};

    let dir = tempfile::tempdir().unwrap();
    let values = [1.5f32, -2.0, 0.25, 8.0];
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(dir.path().join("weights.bin"), &bytes).unwrap();
    let external = |name: &str, offset: &str, length: &str| TensorProto {
        name: name.to_string(),
        data_type: 1,
        dims: vec![2],
        data_location: 1,
        external_data: vec![
            external_data_entry("location", "weights.bin"),
            external_data_entry("offset", offset),
            external_data_entry("length", length),
        ],
        ..Default::default()
    };
    let model = |w2_length: &str| ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(GraphProto {
            name: "g".to_string(),
            node: vec![NodeProto {
                op_type: "Add".to_string(),
                input: vec!["w1".to_string(), "w2".to_string()],
                output: vec!["y".to_string()],
                ..Default::default()
            }],
            initializer: vec![external("w1", "0", "8"), external("w2", "8", w2_length)],
            output: vec![ValueInfoProto {
                name: "y".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    };
    let model_path = dir.path().join("model.onnx");
    std::fs::write(&model_path, model("8").encode_to_vec()).unwrap();
    let session = Session::from_path(&model_path).expect("mapped external data should load");
    let out = session.run(vec![]).expect("run");
    let Tensor::F32(y) = &out[0].1 else {
        panic!("F32 output expected");
    };
    let want = [values[0] + values[2], values[1] + values[3]];
    assert_eq!(y.iter().copied().collect::<Vec<_>>(), want);

    std::fs::write(&model_path, model("12").encode_to_vec()).unwrap();
    let err = Session::from_path(&model_path).expect_err("a range past the file's end");
    assert!(
        matches!(&err, TurbonnxError::Model(m) if m.contains("out of bounds")),
        "{err}"
    );
}

/// A hard link inside the model's directory to a file outside it passes a path check, so the
/// loader refuses an external data file with more than one link (checked on the opened file).
#[cfg(any(unix, windows))]
#[test]
fn rejects_a_hard_link_as_external_data() {
    let root = tempfile::tempdir().unwrap();
    let outside = root.path().join("secret.bin");
    std::fs::write(&outside, [0u8; 16]).unwrap();
    let dir = root.path().join("model");
    std::fs::create_dir(&dir).unwrap();
    std::fs::hard_link(&outside, dir.join("weights.bin")).unwrap();
    let model = model_with_one_external_initializer("weights.bin");
    let model_path = dir.join("model.onnx");
    std::fs::write(&model_path, model.encode_to_vec()).unwrap();
    let err = load_model(&model_path).expect_err("a hard-linked external file");
    assert!(
        matches!(&err, TurbonnxError::Model(m) if m.contains("hard link")
            && m.contains("copy the file into the model directory")),
        "{err:?}"
    );
}

/// A symlink to a file outside the model's directory is refused before that file is opened:
/// the outside file here cannot be opened at all, and the error is still the directory check's,
/// not the open's.
#[cfg(unix)]
#[test]
fn an_outside_symlink_is_refused_before_it_is_opened() {
    use std::os::unix::fs::PermissionsExt;
    let root = tempfile::tempdir().unwrap();
    let outside = root.path().join("secret.bin");
    std::fs::write(&outside, [0u8; 16]).unwrap();
    std::fs::set_permissions(&outside, std::fs::Permissions::from_mode(0o000)).unwrap();
    if std::fs::File::open(&outside).is_ok() {
        eprintln!("running with rights past file modes; skipping");
        return;
    }
    let dir = root.path().join("model");
    std::fs::create_dir(&dir).unwrap();
    std::os::unix::fs::symlink(&outside, dir.join("weights.bin")).unwrap();
    let model = model_with_one_external_initializer("weights.bin");
    let model_path = dir.join("model.onnx");
    std::fs::write(&model_path, model.encode_to_vec()).unwrap();
    let err = load_model(&model_path).expect_err("a symlink out of the model directory");
    assert!(
        matches!(&err, TurbonnxError::Model(m) if m.contains("outside the model directory")),
        "{err:?}"
    );
}

/// A Constant's value tensor stored as external data is read like an initializer's, by both
/// loaders, from beside the model or from a nested directory (`a/b/const.bin`).
#[test]
fn constant_attribute_external_data_is_inlined() {
    use turbonnx_onnx::{Session, Tensor};

    for location in ["const.bin", "a/b/const.bin"] {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(dir.path().join("a/b")).unwrap();
        std::fs::write(dir.path().join(location), constant_bytes()).unwrap();
        let model_path = constant_model_at(dir.path(), location);
        let heap = Session::new(load_model(&model_path).expect("load")).expect("session");
        let mapped = Session::from_path(&model_path).expect("mapped session");
        for s in [heap, mapped] {
            let out = s.run(vec![]).expect("run");
            let Tensor::F32(y) = &out[0].1 else {
                panic!("F32 output expected");
            };
            assert_eq!(
                y.iter().copied().collect::<Vec<_>>(),
                CONSTANT,
                "{location}"
            );
        }
    }
}

/// A tensor still marked as external data (a model built in memory, never through a loader)
/// is an error that says so, not a length mismatch.
#[test]
fn an_unloaded_external_tensor_is_named_as_such() {
    let t = TensorProto {
        name: "w".to_string(),
        data_type: 1,
        dims: vec![2],
        data_location: 1,
        external_data: vec![external_data_entry("location", "w.bin")],
        ..Default::default()
    };
    let err = turbonnx_onnx::Tensor::from_proto(&t).expect_err("no data was loaded");
    assert!(
        matches!(&err, TurbonnxError::Model(m) if m.contains("external data")),
        "{err:?}"
    );
}

/// A model whose one node is a Constant of `[3.0, -1.25]`, stored as external data at
/// `location`, written as `dir/model.onnx`; returns that path.
fn constant_model_at(dir: &std::path::Path, location: &str) -> std::path::PathBuf {
    use turbonnx_onnx::__private::onnx::{
        AttributeProto, NodeProto, OperatorSetIdProto, ValueInfoProto,
    };
    let value = TensorProto {
        data_type: 1,
        dims: vec![2],
        data_location: 1,
        external_data: vec![external_data_entry("location", location)],
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 8,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(GraphProto {
            node: vec![NodeProto {
                op_type: "Constant".to_string(),
                output: vec!["y".to_string()],
                attribute: vec![AttributeProto {
                    name: "value".to_string(),
                    t: Some(value),
                    r#type: 4,
                    ..Default::default()
                }],
                ..Default::default()
            }],
            output: vec![ValueInfoProto {
                name: "y".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    };
    let path = dir.join("model.onnx");
    std::fs::write(&path, model.encode_to_vec()).unwrap();
    path
}

const CONSTANT: [f32; 2] = [3.0, -1.25];

fn constant_bytes() -> Vec<u8> {
    CONSTANT.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// A directory on the external data path that is a symbolic link is refused by both loaders,
/// whether it points within the model directory (the file it reaches is a plain one there) or
/// out of it.
#[cfg(unix)]
#[test]
fn a_symlinked_directory_on_the_external_data_path_is_refused() {
    use turbonnx_onnx::Session;
    let root = tempfile::tempdir().unwrap();
    let (model, out) = (root.path().join("model"), root.path().join("out"));
    for d in [model.join("real"), out.clone()] {
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("const.bin"), constant_bytes()).unwrap();
    }
    std::os::unix::fs::symlink(model.join("real"), model.join("inside")).unwrap();
    std::os::unix::fs::symlink(&out, model.join("outside")).unwrap();

    for (location, says) in [
        ("inside/const.bin", "symbolic link"),
        ("outside/const.bin", "outside the model directory"),
    ] {
        let model_path = constant_model_at(&model, location);
        let heap = load_model(&model_path).map(|_| ());
        let mapped = Session::from_path(&model_path).map(|_| ());
        for got in [heap, mapped] {
            assert!(
                matches!(&got, Err(TurbonnxError::Model(m)) if m.contains(says)),
                "{location}: {got:?}"
            );
        }
    }
    let model_path = constant_model_at(&model, "real/const.bin");
    Session::from_path(&model_path).expect("the same file, without the link");
}

/// A model held in memory loads with `Session::from_bytes` and runs as from a file: here the
/// Constant model, once its external data has been read in and the model saved inline.
#[test]
fn from_bytes_loads_a_model_held_in_memory() {
    use turbonnx_onnx::{Session, SessionOptions, Tensor};

    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("const.bin"), constant_bytes()).unwrap();
    let inline = load_model(&constant_model_at(dir.path(), "const.bin"))
        .expect("load")
        .encode_to_vec();
    let session = Session::from_bytes(&inline, SessionOptions::default()).expect("from_bytes");
    let out = session.run(vec![]).expect("run");
    let Tensor::F32(y) = &out[0].1 else {
        panic!("F32 output expected");
    };
    assert_eq!(y.iter().copied().collect::<Vec<_>>(), CONSTANT);
}

/// A model loaded from bytes has no directory to read external data from: any tensor stored
/// that way (an initializer, a Constant's value) is a `Model` error that says so and points
/// at `from_path`, not a missing-file or length error.
#[test]
fn from_bytes_refuses_external_data() {
    use turbonnx_onnx::{Session, SessionOptions};

    let dir = tempfile::tempdir().unwrap();
    let constant = std::fs::read(constant_model_at(dir.path(), "const.bin")).unwrap();
    let initializer = model_with_one_external_initializer("w.bin").encode_to_vec();
    for (case, bytes) in [("constant", constant), ("initializer", initializer)] {
        let err = Session::from_bytes(&bytes, SessionOptions::default()).expect_err(case);
        assert!(
            matches!(&err, TurbonnxError::Model(m)
                if m.contains("loaded from bytes") && m.contains("Session::from_path")),
            "{case}: {err:?}"
        );
    }
}
