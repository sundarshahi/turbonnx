//! `ModelInfo::from_path` describes a model without reading its weights into memory.

mod common;

use std::process::Command;

use prost::Message;
use turbonnx_onnx::__private::onnx::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, StringStringEntryProto, TensorProto,
    ValueInfoProto,
};
use turbonnx_onnx::ModelInfo;

const MIB: u64 = 1 << 20;
/// The inline initializer's size, and the external one's.
const INLINE_BYTES: usize = 64 << 20;
const EXTERNAL_BYTES: u64 = 256 << 20;

/// Set by `describing_a_model_reads_no_weights` for the child it spawns: the model's path.
const CHILD_ENV: &str = "TURBONNX_MODEL_INFO_CHILD";

/// `dir/model.onnx`: Add of two f32 initializers, one inline (`INLINE_BYTES` in `raw_data`)
/// and one in a sparse `weights.bin` of `EXTERNAL_BYTES`, so the files hold 320 MiB of
/// weights while the disk holds the inline 64 MiB.
fn write_model(dir: &std::path::Path) -> std::path::PathBuf {
    let tensor = |name: &str, len: u64| TensorProto {
        name: name.to_string(),
        data_type: 1,
        dims: vec![(len / 4) as i64],
        ..Default::default()
    };
    let inline = TensorProto {
        raw_data: vec![1u8; INLINE_BYTES].into(),
        ..tensor("a", INLINE_BYTES as u64)
    };
    let external = TensorProto {
        data_location: 1,
        external_data: vec![StringStringEntryProto {
            key: "location".to_string(),
            value: "weights.bin".to_string(),
        }],
        ..tensor("b", EXTERNAL_BYTES)
    };
    std::fs::File::create(dir.join("weights.bin"))
        .and_then(|f| f.set_len(EXTERNAL_BYTES))
        .expect("weights.bin");
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 17,
        }],
        graph: Some(GraphProto {
            node: vec![NodeProto {
                op_type: "Add".to_string(),
                input: vec!["a".to_string(), "b".to_string()],
                output: vec!["y".to_string()],
                ..Default::default()
            }],
            initializer: vec![inline, external],
            output: vec![ValueInfoProto {
                name: "y".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    };
    let path = dir.join("model.onnx");
    std::fs::write(&path, model.encode_to_vec()).expect("model.onnx");
    path
}

/// The child half: describes the model and prints the op count and the peak RSS.
#[test]
#[ignore = "spawned by describing_a_model_reads_no_weights"]
fn model_info_child() {
    let Some(path) = std::env::var_os(CHILD_ENV) else {
        return;
    };
    let info = ModelInfo::from_path(path.as_ref()).expect("describe");
    println!("OPS={}", info.ops.values().sum::<u64>());
    println!("PEAK_RSS={}", common::peak_rss_bytes());
}

/// Describing a model with 320 MiB of weights (64 MiB inline, 256 MiB external) peaks under
/// 48 MiB: the weights are mapped, never copied.
#[test]
fn describing_a_model_reads_no_weights() {
    let dir = tempfile::tempdir().expect("tempdir");
    let path = write_model(dir.path());
    let out = Command::new(std::env::current_exe().expect("test binary path"))
        .args(["--exact", "model_info_child", "--ignored", "--nocapture"])
        .env(CHILD_ENV, &path)
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("OPS=1"),
        "{stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let peak: u64 = stdout
        .lines()
        .find_map(|l| l.strip_prefix("PEAK_RSS="))
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or_else(|| panic!("no PEAK_RSS in {stdout}"));
    println!("describing peaked at {} KiB", peak / 1024);
    assert!(peak < 48 * MIB, "peak RSS {} MiB", peak / MIB);
}
