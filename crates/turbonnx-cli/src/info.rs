//! `turbonnx info`: inspect a model without running it -- IR version,
//! opsets, every input/output, an op histogram, and any op the model uses
//! that this build of turbonnx doesn't support. Always exits 0 (`main`
//! never maps a `CliError` from this command to exit 3): `info` is where
//! to look for unsupported ops *before* `run` or `bench` reject them.

use std::path::Path;

use turbonnx_onnx::DType;
use turbonnx_onnx::onnx::{self, tensor_shape_proto, type_proto};

use crate::CliError;

pub(crate) fn info_cmd(model_path: &Path, json: bool) -> Result<(), CliError> {
    let model = onnx::load_model(model_path)?;
    let graph = model
        .graph
        .as_ref()
        .ok_or_else(|| CliError::Runtime("model has no graph".to_string()))?;

    let opsets: Vec<(String, i64)> = model
        .opset_import
        .iter()
        .map(|o| (o.domain.clone(), o.version))
        .collect();

    let mut ops: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut unsupported: Vec<String> = Vec::new();
    for node in &graph.node {
        *ops.entry(node.op_type.clone()).or_insert(0) += 1;
        if !turbonnx_onnx::ops::is_supported(&node.domain, &node.op_type)
            && !unsupported.contains(&node.op_type)
        {
            unsupported.push(node.op_type.clone());
        }
    }

    if json {
        let to_json = |vis: &[onnx::ValueInfoProto]| -> serde_json::Value {
            serde_json::Value::Array(
                vis.iter()
                    .map(|vi| {
                        let (dtype, dims) = tensor_type_info(vi);
                        serde_json::json!({"name": vi.name, "dtype": dtype, "dims": dims})
                    })
                    .collect(),
            )
        };
        let payload = serde_json::json!({
            "ir_version": model.ir_version,
            "opsets": opsets.iter().map(|(d, v)| serde_json::json!({"domain": d, "version": v})).collect::<Vec<_>>(),
            "inputs": to_json(&graph.input),
            "outputs": to_json(&graph.output),
            "ops": ops,
            "unsupported": unsupported,
        });
        println!("{payload}");
    } else {
        println!("IR version: {}", model.ir_version);
        println!("Opsets:");
        for (domain, version) in &opsets {
            let name = if domain.is_empty() {
                "ai.onnx"
            } else {
                domain.as_str()
            };
            println!("  {name}: {version}");
        }
        println!("Inputs:");
        for vi in &graph.input {
            println!("  {}", describe_value_info(vi));
        }
        println!("Outputs:");
        for vi in &graph.output {
            println!("  {}", describe_value_info(vi));
        }
        println!("Ops:");
        for (op, count) in &ops {
            println!("  {op}: {count}");
        }
        if unsupported.is_empty() {
            println!("Unsupported ops: none");
        } else {
            println!("Unsupported ops: {}", unsupported.join(", "));
        }
    }
    Ok(())
}

/// `(dtype name, dims)` for an input/output's declared tensor type; `dims`
/// entries are a number (`dim_value`), a string (`dim_param`), or `null`
/// (a dimension with neither -- an unusual but legal, fully unknown rank
/// position). Anything that isn't a plain tensor type (sequence, map,
/// optional, or no type at all) reports `"unknown"`/no dims: `info` is an
/// inspection tool, not a validator.
fn tensor_type_info(vi: &onnx::ValueInfoProto) -> (String, Vec<serde_json::Value>) {
    let tensor = match vi.r#type.as_ref().and_then(|t| t.value.as_ref()) {
        Some(type_proto::Value::TensorType(t)) => t,
        _ => return ("unknown".to_string(), Vec::new()),
    };
    let dims = tensor
        .shape
        .as_ref()
        .map(|s| s.dim.iter().map(dim_to_json).collect())
        .unwrap_or_default();
    (dtype_name(tensor.elem_type), dims)
}

fn dim_to_json(d: &tensor_shape_proto::Dimension) -> serde_json::Value {
    match &d.value {
        Some(tensor_shape_proto::dimension::Value::DimValue(v)) => serde_json::json!(v),
        Some(tensor_shape_proto::dimension::Value::DimParam(p)) => serde_json::json!(p),
        None => serde_json::Value::Null,
    }
}

fn dtype_name(code: i32) -> String {
    match DType::from_onnx(code) {
        Ok(DType::F32) => "f32".to_string(),
        Ok(DType::F64) => "f64".to_string(),
        Ok(DType::I64) => "i64".to_string(),
        Ok(DType::I32) => "i32".to_string(),
        Ok(DType::I8) => "i8".to_string(),
        Ok(DType::U8) => "u8".to_string(),
        Ok(DType::Bool) => "bool".to_string(),
        Err(_) => format!("onnx_dtype_{code}"),
    }
}

fn describe_value_info(vi: &onnx::ValueInfoProto) -> String {
    let (dtype, dims) = tensor_type_info(vi);
    let dims: Vec<String> = dims
        .iter()
        .map(|d| match d {
            serde_json::Value::Null => "?".to_string(),
            other => other.to_string().trim_matches('"').to_string(),
        })
        .collect();
    format!("{}: {dtype} [{}]", vi.name, dims.join(", "))
}
