//! `turbonnx info`: inspect a model without running it -- IR version,
//! opsets, every input/output, an op histogram, and every node this build
//! of turbonnx can't run (an op it doesn't implement, or an attribute it
//! doesn't). An unsupported op never fails `info` (exit 0): it is where to
//! look for them *before* `run` or `bench` reject them. A model that can't
//! be read or decoded exits 1.

use std::collections::BTreeMap;
use std::path::Path;

use turbonnx_onnx::{DType, Dim, ModelInfo, ValueInfo};

use crate::CliError;

pub(crate) fn info_cmd(model_path: &Path, json: bool) -> Result<(), CliError> {
    let model = ModelInfo::from_path(model_path)?;
    let opsets = &model.opsets;
    let mut ops: BTreeMap<String, u64> = BTreeMap::new();
    for ((domain, op), n) in &model.ops {
        *ops.entry(op_key(domain, op)).or_insert(0) += n;
    }
    let unsupported: Vec<String> = model
        .unsupported
        .iter()
        .map(|(domain, op)| op_key(domain, op))
        .collect();

    if json {
        let to_json = |vis: &[ValueInfo]| -> serde_json::Value {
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
            "inputs": to_json(&model.inputs),
            "outputs": to_json(&model.outputs),
            "ops": ops,
            "unsupported": unsupported,
        });
        println!("{payload}");
    } else {
        println!("IR version: {}", model.ir_version);
        println!("Opsets:");
        for (domain, version) in opsets {
            let name = if domain.is_empty() {
                "ai.onnx"
            } else {
                domain.as_str()
            };
            println!("  {name}: {version}");
        }
        println!("Inputs:");
        for vi in &model.inputs {
            println!("  {}", describe_value_info(vi));
        }
        println!("Outputs:");
        for vi in &model.outputs {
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

/// An op's name, prefixed `domain::` outside the default ONNX domain
/// (`ModelInfo` spells that `""`), so `com.microsoft::Gelu` and `Gelu` are
/// counted apart.
fn op_key(domain: &str, op: &str) -> String {
    if domain.is_empty() {
        op.to_string()
    } else {
        format!("{domain}::{op}")
    }
}

/// `(dtype name, dims)` for an input/output's declared tensor type; `dims`
/// entries are a number (fixed), a string (symbolic), or `null` (a
/// dimension with neither -- an unusual but legal, fully unknown rank
/// position). Anything that isn't a plain tensor type (sequence, map,
/// optional, or no type at all) reports `"unknown"`/no dims: `info` is an
/// inspection tool, not a validator.
fn tensor_type_info(vi: &ValueInfo) -> (String, Vec<serde_json::Value>) {
    let Some(code) = vi.elem_type else {
        return ("unknown".to_string(), Vec::new());
    };
    let dims = vi
        .dims
        .iter()
        .flatten()
        .map(|d| match d {
            Dim::Fixed(v) => serde_json::json!(v),
            Dim::Symbolic(p) => serde_json::json!(p),
            _ => serde_json::Value::Null,
        })
        .collect();
    (dtype_name(code), dims)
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

fn describe_value_info(vi: &ValueInfo) -> String {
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
