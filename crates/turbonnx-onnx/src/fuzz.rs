//! The bodies of the cargo-fuzz targets under `fuzz/`, kept here so the test suite runs them
//! too (`tests/fuzz_smoke.rs`). Each takes any bytes and must return, never panic or abort,
//! whatever the bytes hold.

use prost::Message;

use crate::onnx::{ModelProto, ValueInfoProto, type_proto};
use crate::session::{Session, SessionOptions, unsupported_nodes};
use crate::tensor::{DType, Tensor};
use ndarray::{ArrayD, IxDyn};

/// The memory budget a fuzzed session runs under.
const BUDGET: u64 = 64 << 20;

/// The most values a fed input may have.
const MAX_FEED: usize = 4096;

/// Model bytes -> `ModelProto` -> its unsupported nodes and each initializer decoded. Whether
/// the bytes were a model at all.
pub fn parse(data: &[u8]) -> bool {
    let Ok(model) = ModelProto::decode(data) else {
        return false;
    };
    let _ = unsupported_nodes(&model);
    if let Some(graph) = &model.graph {
        for t in &graph.initializer {
            let _ = Tensor::from_proto(t);
        }
    }
    true
}

/// Model bytes -> `Session::with_options` under a 64 MiB budget -> one run on zero-filled
/// inputs of each input's declared type and shape (an unknown, zero or large dim taken as 1,
/// at most `MAX_FEED` values). `None` when the bytes do not load, else whether the run
/// succeeded.
pub fn load_and_run(data: &[u8]) -> Option<bool> {
    let model = ModelProto::decode(data).ok()?;
    let opts = SessionOptions::default().max_session_bytes(Some(BUDGET));
    let session = Session::with_options(model, opts).ok()?;
    let feeds = session
        .input_names()
        .into_iter()
        .map(|name| {
            let vi = session.graph_inputs().iter().find(|vi| vi.name == name);
            let t = zeros(vi);
            (name, t)
        })
        .collect();
    Some(session.run(feeds).is_ok())
}

fn zeros(vi: Option<&ValueInfoProto>) -> Tensor {
    let tensor = vi
        .and_then(|vi| vi.r#type.as_ref()?.value.as_ref())
        .and_then(|v| match v {
            type_proto::Value::TensorType(t) => Some(t),
            _ => None,
        });
    let dtype = tensor
        .and_then(|t| DType::from_onnx(t.elem_type).ok())
        .unwrap_or(DType::F32);
    let mut shape: Vec<usize> = tensor
        .and_then(|t| t.shape.as_ref())
        .map(|s| {
            s.dim
                .iter()
                .map(|d| match d.value {
                    Some(crate::onnx::tensor_shape_proto::dimension::Value::DimValue(v)) => {
                        usize::try_from(v)
                            .ok()
                            .filter(|v| (1..=64).contains(v))
                            .unwrap_or(1)
                    }
                    _ => 1,
                })
                .collect()
        })
        .unwrap_or_default();
    shape.truncate(8);
    if shape.iter().product::<usize>() > MAX_FEED {
        shape.fill(1);
    }
    let dims = IxDyn(&shape);
    match dtype {
        DType::F32 => Tensor::F32(ArrayD::zeros(dims)),
        DType::F64 => Tensor::F64(ArrayD::zeros(dims)),
        DType::I64 => Tensor::I64(ArrayD::zeros(dims)),
        DType::I32 => Tensor::I32(ArrayD::zeros(dims)),
        DType::I8 => Tensor::I8(ArrayD::zeros(dims)),
        DType::U8 => Tensor::U8(ArrayD::zeros(dims)),
        DType::Bool => Tensor::Bool(ArrayD::from_elem(dims, false)),
    }
}
