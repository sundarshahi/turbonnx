//! Generated ONNX protobuf types, plus a path-safe model loader.

// The generated code below carries over onnx.proto3's doc comments verbatim;
// some of their list-item indentation trips this lint. Not ours to reformat.
#![allow(clippy::doc_overindented_list_items)]

include!(concat!(env!("OUT_DIR"), "/onnx.rs"));

use crate::error::{Result, TurbonnxError};
use prost::Message;
use std::path::{Component, Path};

/// Loads an ONNX model from `path`.
///
/// Any initializer tensor stored with `data_location == EXTERNAL` has its
/// bytes read from the referenced external file and inlined into
/// `raw_data`, with `data_location` reset to `DEFAULT`. The external file's
/// `location` must be a relative path, with no `..` component and no root,
/// that stays inside the model's own directory once canonicalized. The same
/// inlining applies to a sparse initializer's `values` and `indices`
/// tensors.
pub fn load_model(path: &Path) -> Result<ModelProto> {
    let bytes = std::fs::read(path)?;
    let mut model = ModelProto::decode(bytes.as_slice())
        .map_err(|e| TurbonnxError::Model(format!("invalid ONNX model: {e}")))?;

    // A bare file name has an empty parent, which `canonicalize` rejects.
    let model_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let canonical_model_dir = model_dir.canonicalize()?;

    if let Some(graph) = model.graph.as_mut() {
        inline_external_data_in_graph(graph, model_dir, &canonical_model_dir)?;
    }

    Ok(model)
}

fn inline_external_data_in_graph(
    graph: &mut GraphProto,
    model_dir: &Path,
    canonical_model_dir: &Path,
) -> Result<()> {
    for tensor in &mut graph.initializer {
        inline_external_data_in_tensor(tensor, model_dir, canonical_model_dir)?;
    }
    for sparse in &mut graph.sparse_initializer {
        if let Some(values) = sparse.values.as_mut() {
            inline_external_data_in_tensor(values, model_dir, canonical_model_dir)?;
        }
        if let Some(indices) = sparse.indices.as_mut() {
            inline_external_data_in_tensor(indices, model_dir, canonical_model_dir)?;
        }
    }
    for node in &mut graph.node {
        for attr in &mut node.attribute {
            if let Some(subgraph) = attr.g.as_mut() {
                inline_external_data_in_graph(subgraph, model_dir, canonical_model_dir)?;
            }
            for subgraph in &mut attr.graphs {
                inline_external_data_in_graph(subgraph, model_dir, canonical_model_dir)?;
            }
        }
    }
    Ok(())
}

fn inline_external_data_in_tensor(
    tensor: &mut TensorProto,
    model_dir: &Path,
    canonical_model_dir: &Path,
) -> Result<()> {
    if tensor.data_location() != tensor_proto::DataLocation::External {
        return Ok(());
    }

    let mut location: Option<&str> = None;
    let mut offset: u64 = 0;
    let mut length: Option<u64> = None;
    for kv in &tensor.external_data {
        match kv.key.as_str() {
            "location" => location = Some(kv.value.as_str()),
            "offset" => {
                offset = kv.value.parse().map_err(|_| {
                    TurbonnxError::Model(format!("invalid external_data offset: {}", kv.value))
                })?
            }
            "length" => {
                length = Some(kv.value.parse().map_err(|_| {
                    TurbonnxError::Model(format!("invalid external_data length: {}", kv.value))
                })?)
            }
            _ => {}
        }
    }

    let location = location
        .ok_or_else(|| TurbonnxError::Model("external_data is missing 'location'".to_string()))?;
    if location.is_empty() {
        return Err(TurbonnxError::Model(
            "external_data 'location' is empty".to_string(),
        ));
    }
    let canonical_target = resolve_external_data_path(location, model_dir, canonical_model_dir)?;

    let file_bytes = std::fs::read(&canonical_target)?;
    let start = offset as usize;
    let end = match length {
        Some(len) => start.saturating_add(len as usize),
        None => file_bytes.len(),
    };
    if start > end || end > file_bytes.len() {
        return Err(TurbonnxError::Model(format!(
            "external_data range {start}..{end} out of bounds for '{location}' ({} bytes)",
            file_bytes.len()
        )));
    }

    tensor.raw_data = file_bytes[start..end].to_vec();
    tensor.data_location = tensor_proto::DataLocation::Default as i32;
    tensor.external_data.clear();

    Ok(())
}

/// Resolves `location` relative to `model_dir`, rejecting any path that
/// escapes the model's directory, and returns the canonicalized target path.
fn resolve_external_data_path(
    location: &str,
    model_dir: &Path,
    canonical_model_dir: &Path,
) -> Result<std::path::PathBuf> {
    let rel_path = Path::new(location);
    for component in rel_path.components() {
        if matches!(
            component,
            Component::ParentDir | Component::RootDir | Component::Prefix(_)
        ) {
            return Err(TurbonnxError::Model(format!(
                "external_data location '{location}' is outside the model directory"
            )));
        }
    }

    let resolved = model_dir.join(rel_path);
    let canonical_target = resolved.canonicalize()?;
    if !canonical_target.starts_with(canonical_model_dir) {
        return Err(TurbonnxError::Model(format!(
            "external_data location '{location}' is outside the model directory"
        )));
    }
    // Reading a FIFO would block forever, and a directory or device is
    // never tensor data.
    if !canonical_target.metadata()?.is_file() {
        return Err(TurbonnxError::Model(format!(
            "external_data location '{location}' is not a regular file"
        )));
    }

    Ok(canonical_target)
}
