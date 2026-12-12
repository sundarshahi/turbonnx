//! `ModelInfo`: what a model file declares (its inputs, outputs, opsets and ops), read
//! without building a session.

use std::collections::BTreeMap;
use std::path::Path;

use crate::error::{Result, TurbonnxError};
use crate::onnx::{self, ModelProto, ValueInfoProto, tensor_shape_proto::dimension, type_proto};
use crate::ops;
use crate::session::unsupported_nodes;

/// A model's declared interface and the ops its nodes use, from `ModelInfo::from_path`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ModelInfo {
    /// The ONNX IR version the file declares.
    pub ir_version: i64,
    /// Each opset import as `(domain, version)`, in file order, with the domain spelled as in
    /// the file (`""` is the default ONNX domain).
    pub opsets: Vec<(String, i64)>,
    /// The graph's declared inputs, initializer-backed ones included, in file order.
    pub inputs: Vec<ValueInfo>,
    /// The graph's declared outputs, in file order.
    pub outputs: Vec<ValueInfo>,
    /// How many nodes use each `(domain, op_type)`. The default ONNX domain is `""` here,
    /// whether the file spells it `""` or `"ai.onnx"`.
    pub ops: BTreeMap<(String, String), u64>,
    /// Each `(domain, op_type)` this build of turbonnx can't run (an op it doesn't implement,
    /// or attributes that ask for something it doesn't), once, in the order nodes first use
    /// it, with domains as in `ops`. A node whose domain has no opset import is not listed:
    /// `Session::from_path` refuses that as a model error.
    pub unsupported: Vec<(String, String)>,
}

/// A graph input or output as the model declares it.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ValueInfo {
    pub name: String,
    /// The element type's ONNX code (ONNX's `DataType` enum; `DType::from_onnx` maps the ones
    /// turbonnx holds), `None` when the value is not a plain tensor (a sequence, map or
    /// optional) or declares no type.
    pub elem_type: Option<i32>,
    /// The declared shape, `None` when the tensor declares none (or is not a tensor).
    /// `Some(vec![])` is a scalar.
    pub dims: Option<Vec<Dim>>,
}

/// One dimension of a declared shape.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Dim {
    /// A fixed size (`dim_value`).
    Fixed(i64),
    /// A named size (`dim_param`), such as `"batch"`.
    Symbolic(String),
    /// Neither: a dimension of the rank about which nothing is known.
    Unknown,
}

impl ModelInfo {
    /// Reads the model at `path` (and checks its external data, as `Session::from_path`
    /// does) and describes it. The file is mapped, not read: the weights are never copied,
    /// and the mapping is gone once this returns (while it decodes, a file truncated under it
    /// faults the process, as in `Session::from_path`). Unlike `Session::from_path` it does not
    /// fail on an op turbonnx can't run: those are listed in `unsupported`. A file that can't
    /// be read or decoded, or a model with no graph, is an error.
    pub fn from_path(path: &Path) -> Result<ModelInfo> {
        // The mapped model is dropped before this returns; while it decodes, the file is as
        // exposed to truncation as `Session::from_path`'s.
        ModelInfo::of(&onnx::load_model_mapped(path)?)
    }

    fn of(model: &ModelProto) -> Result<ModelInfo> {
        let graph = model
            .graph
            .as_ref()
            .ok_or_else(|| TurbonnxError::Model("model has no graph".to_string()))?;
        let mut ops = BTreeMap::new();
        for node in &graph.node {
            *ops.entry(op_key(&node.domain, &node.op_type)).or_insert(0) += 1;
        }
        let mut unsupported = Vec::new();
        for e in unsupported_nodes(model) {
            if let TurbonnxError::Unsupported { op, domain, .. } = e {
                let key = op_key(&domain, &op);
                if !unsupported.contains(&key) {
                    unsupported.push(key);
                }
            }
        }
        Ok(ModelInfo {
            ir_version: model.ir_version,
            opsets: model
                .opset_import
                .iter()
                .map(|o| (o.domain.clone(), o.version))
                .collect(),
            inputs: graph.input.iter().map(value_info).collect(),
            outputs: graph.output.iter().map(value_info).collect(),
            ops,
            unsupported,
        })
    }
}

/// `(domain, op)`, with the default ONNX domain as `""`.
fn op_key(domain: &str, op: &str) -> (String, String) {
    let domain = if ops::is_onnx_domain(domain) {
        ""
    } else {
        domain
    };
    (domain.to_string(), op.to_string())
}

pub(crate) fn value_info(vi: &ValueInfoProto) -> ValueInfo {
    let tensor = match vi.r#type.as_ref().and_then(|t| t.value.as_ref()) {
        Some(type_proto::Value::TensorType(t)) => Some(t),
        _ => None,
    };
    ValueInfo {
        name: vi.name.clone(),
        elem_type: tensor.map(|t| t.elem_type),
        dims: tensor.and_then(|t| t.shape.as_ref()).map(|s| {
            s.dim
                .iter()
                .map(|d| match &d.value {
                    Some(dimension::Value::DimValue(v)) => Dim::Fixed(*v),
                    Some(dimension::Value::DimParam(p)) => Dim::Symbolic(p.clone()),
                    None => Dim::Unknown,
                })
                .collect()
        }),
    }
}
