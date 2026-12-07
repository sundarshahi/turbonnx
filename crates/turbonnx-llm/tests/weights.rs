use std::borrow::Cow;
use std::path::{Path, PathBuf};

use safetensors::{Dtype, View};
use turbonnx_core::TurbonnxError;
use turbonnx_llm::Weights;

struct Fixture {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for Fixture {
    fn dtype(&self) -> Dtype {
        self.dtype
    }

    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }

    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn f32_fixture(values: &[f32]) -> Fixture {
    let mut data = Vec::with_capacity(values.len() * 4);
    for v in values {
        data.extend_from_slice(&v.to_le_bytes());
    }
    Fixture {
        dtype: Dtype::F32,
        shape: vec![values.len()],
        data,
    }
}

fn write_safetensors(path: &Path, tensors: Vec<(String, Fixture)>) {
    let bytes = safetensors::serialize(tensors, None).unwrap();
    std::fs::write(path, bytes).unwrap();
}

fn unique_dir(tag: &str) -> PathBuf {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "turbonnx-llm-test-{tag}-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn single_file_roundtrip() {
    let dir = unique_dir("single");
    write_safetensors(
        &dir.join("model.safetensors"),
        vec![("weight".to_string(), f32_fixture(&[1.0, 2.0, 3.0, 4.0]))],
    );

    let weights = Weights::open(&dir).unwrap();
    assert_eq!(weights.names(), vec!["weight"]);

    let tensor = weights.get("weight").unwrap();
    assert_eq!(tensor.shape(), &[4]);
    assert_eq!(tensor.to_f32_vec().unwrap(), vec![1.0, 2.0, 3.0, 4.0]);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn sharded_index_resolves_each_tensor() {
    let dir = unique_dir("sharded");
    write_safetensors(
        &dir.join("shard0.safetensors"),
        vec![("a".to_string(), f32_fixture(&[1.0, 2.0]))],
    );
    write_safetensors(
        &dir.join("shard1.safetensors"),
        vec![("b".to_string(), f32_fixture(&[3.0]))],
    );
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"shard0.safetensors","b":"shard1.safetensors"}}"#,
    )
    .unwrap();

    let weights = Weights::open(&dir).unwrap();
    assert_eq!(weights.names(), vec!["a", "b"]);
    assert_eq!(
        weights.get("a").unwrap().to_f32_vec().unwrap(),
        vec![1.0, 2.0]
    );
    assert_eq!(weights.get("b").unwrap().to_f32_vec().unwrap(), vec![3.0]);

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn pickle_only_dir_is_refused() {
    let dir = unique_dir("pickle");
    std::fs::write(dir.join("pytorch_model.bin"), b"not actually read").unwrap();

    let err = Weights::open(&dir).unwrap_err();
    assert!(
        err.to_string()
            .contains("pickle checkpoints are not supported")
    );

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn missing_tensor_error_names_it() {
    let dir = unique_dir("missing-tensor");
    write_safetensors(
        &dir.join("model.safetensors"),
        vec![("weight".to_string(), f32_fixture(&[1.0]))],
    );

    let weights = Weights::open(&dir).unwrap();
    let err = weights.get("ghost").unwrap_err();
    assert_eq!(err.to_string(), "missing tensor ghost");

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn index_path_rejects_parent_traversal() {
    let dir = unique_dir("traversal");
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"../evil.safetensors"}}"#,
    )
    .unwrap();

    let err = Weights::open(&dir).unwrap_err();
    assert!(matches!(err, TurbonnxError::Model(_)));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn index_path_rejects_absolute_path() {
    let dir = unique_dir("absolute");
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"/etc/passwd"}}"#,
    )
    .unwrap();

    let err = Weights::open(&dir).unwrap_err();
    assert!(matches!(err, TurbonnxError::Model(_)));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn truncated_safetensors_file_is_refused() {
    let dir = unique_dir("truncated");
    let path = dir.join("model.safetensors");
    write_safetensors(
        &path,
        vec![("weight".to_string(), f32_fixture(&[1.0, 2.0, 3.0, 4.0]))],
    );

    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() - 4]).unwrap();

    let err = Weights::open(&dir).unwrap_err();
    assert!(matches!(err, TurbonnxError::Model(_)));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn missing_shard_file_is_refused() {
    let dir = unique_dir("missing-shard");
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"ghost.safetensors"}}"#,
    )
    .unwrap();

    let err = Weights::open(&dir).unwrap_err();
    assert!(matches!(err, TurbonnxError::Model(_)));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn indexed_tensor_absent_from_shard_is_refused() {
    let dir = unique_dir("absent-from-shard");
    write_safetensors(
        &dir.join("shard0.safetensors"),
        vec![("a".to_string(), f32_fixture(&[1.0]))],
    );
    std::fs::write(
        dir.join("model.safetensors.index.json"),
        r#"{"weight_map":{"ghost":"shard0.safetensors"}}"#,
    )
    .unwrap();

    let err = Weights::open(&dir).unwrap_err();
    assert!(matches!(err, TurbonnxError::Model(_)));
    assert!(err.to_string().contains("ghost"));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn no_safetensors_weights_errors() {
    let dir = unique_dir("empty");

    let err = Weights::open(&dir).unwrap_err();
    assert!(err.to_string().contains("no safetensors weights in"));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn duplicate_tensor_without_index_is_refused() {
    let dir = unique_dir("duplicate");
    write_safetensors(
        &dir.join("a.safetensors"),
        vec![("dup".to_string(), f32_fixture(&[1.0]))],
    );
    write_safetensors(
        &dir.join("b.safetensors"),
        vec![("dup".to_string(), f32_fixture(&[2.0]))],
    );

    let err = Weights::open(&dir).unwrap_err();
    assert!(matches!(err, TurbonnxError::Model(_)));

    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn names_are_sorted() {
    let dir = unique_dir("sorted");
    write_safetensors(
        &dir.join("model.safetensors"),
        vec![
            ("zeta".to_string(), f32_fixture(&[1.0])),
            ("alpha".to_string(), f32_fixture(&[2.0])),
            ("mid".to_string(), f32_fixture(&[3.0])),
        ],
    );

    let weights = Weights::open(&dir).unwrap();
    assert_eq!(weights.names(), vec!["alpha", "mid", "zeta"]);

    std::fs::remove_dir_all(&dir).unwrap();
}

/// An FP8 checkpoint is refused by tensor, not blamed on the config.
#[test]
fn unsupported_dtype_names_the_tensor() {
    let dir = unique_dir("fp8");
    write_safetensors(
        &dir.join("model.safetensors"),
        vec![(
            "model.layers.0.mlp.up_proj.weight".to_string(),
            Fixture {
                dtype: Dtype::F8_E4M3,
                shape: vec![4],
                data: vec![0; 4],
            },
        )],
    );
    let err = Weights::open(&dir).unwrap_err();
    assert_eq!(
        err.to_string(),
        "unsupported: dtype F8_E4M3 in tensor model.layers.0.mlp.up_proj.weight"
    );
    std::fs::remove_dir_all(&dir).unwrap();
}
