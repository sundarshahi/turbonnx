use std::collections::{BTreeMap, HashMap};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use memmap2::Mmap;
use safetensors::SafeTensors;
use safetensors::tensor::Metadata;
use turbonnx_core::tensor::mmap_readonly;
use turbonnx_core::{DType, Result, Storage, Tensor, TurbonnxError};

/// safetensors files start with an 8-byte little-endian u64 giving the JSON
/// header's length; the tensor data follows immediately after the header.
const HEADER_LEN_PREFIX: usize = 8;

/// Weights loaded from a directory of safetensors files: a single
/// `*.safetensors` file, or several shards named by a
/// `model.safetensors.index.json`. Every file is mmapped once.
#[derive(Debug)]
pub struct Weights {
    tensors: BTreeMap<String, Tensor>,
}

impl Weights {
    pub fn open(dir: &Path) -> Result<Weights> {
        let index_path = dir.join(INDEX_FILE);
        let tensors = if index_path.is_file() {
            open_sharded(dir, &index_path)?
        } else {
            let paths: Vec<PathBuf> = weight_files(dir)?.into_iter().map(|(_, p)| p).collect();
            open_unsharded(&paths)?
        };
        Ok(Weights { tensors })
    }

    pub fn get(&self, name: &str) -> Result<Tensor> {
        self.tensors
            .get(name)
            .cloned()
            .ok_or_else(|| TurbonnxError::Model(format!("missing tensor {name}")))
    }

    pub fn names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }
}

const INDEX_FILE: &str = "model.safetensors.index.json";

/// The files [`Weights::open`] reads from `dir`, as `(name, path)` sorted by name: each shard
/// the index names, resolved as the loader resolves it, else every `*.safetensors` file.
pub(crate) fn weight_files(dir: &Path) -> Result<Vec<(String, PathBuf)>> {
    let index_path = dir.join(INDEX_FILE);
    if index_path.is_file() {
        let mut names: Vec<String> = (index_entries(&index_path)?.into_iter())
            .map(|(_, shard)| shard)
            .collect();
        names.sort();
        names.dedup();
        return names
            .into_iter()
            .map(|name| {
                let path = resolve_shard_path(dir, &name)?;
                Ok((name, path))
            })
            .collect();
    }
    let mut paths = safetensors_files(dir)?;
    if paths.is_empty() {
        return Err(no_safetensors_error(dir));
    }
    paths.sort();
    Ok(paths
        .into_iter()
        .map(|p| {
            (
                p.file_name()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned(),
                p,
            )
        })
        .collect())
}

fn safetensors_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("safetensors") {
            paths.push(path);
        }
    }
    Ok(paths)
}

fn no_safetensors_error(dir: &Path) -> TurbonnxError {
    let has_pickle = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.ok())
        .any(|entry| {
            matches!(
                entry.path().extension().and_then(|ext| ext.to_str()),
                Some("bin") | Some("pt") | Some("pth")
            )
        });
    if has_pickle {
        TurbonnxError::Model("pickle checkpoints are not supported".to_string())
    } else {
        TurbonnxError::Model(format!("no safetensors weights in {}", dir.display()))
    }
}

/// Resolves a `weight_map` shard file name against `dir`, refusing anything
/// that is not a single, plain, relative file name contained in `dir`.
fn resolve_shard_path(dir: &Path, name: &str) -> Result<PathBuf> {
    let unsafe_path = || TurbonnxError::Model(format!("unsafe shard path in index: {name:?}"));

    if name.contains('\\') {
        return Err(unsafe_path());
    }
    let rel = Path::new(name);
    let mut components = rel.components();
    let first = components.next();
    if components.next().is_some() || !matches!(first, Some(Component::Normal(_))) {
        return Err(unsafe_path());
    }

    let joined = dir.join(rel);
    if !joined.is_file() {
        return Err(TurbonnxError::Model(format!("missing shard file {name}")));
    }

    let canonical_dir = dir.canonicalize()?;
    let canonical_joined = joined.canonicalize()?;
    if !canonical_joined.starts_with(&canonical_dir) {
        return Err(TurbonnxError::Model(format!(
            "shard path escapes model directory: {name:?}"
        )));
    }
    // ponytail: mmap the canonicalized path, not `joined`, so a symlink swapped in after this
    // check can't slip through; a concurrent writer replacing a directory component between
    // canonicalize and the mmap open below is still possible (TOCTOU), fine for local model dirs.
    Ok(canonical_joined)
}

/// Reads a safetensors file's header and returns its metadata plus the byte
/// offset where tensor data begins in the mmapped file.
fn read_shard_header(map: &Mmap, path: &Path) -> Result<(Metadata, usize)> {
    let (header_len, metadata) = SafeTensors::read_metadata(map).map_err(|e| {
        TurbonnxError::Model(format!("corrupt safetensors file {}: {e}", path.display()))
    })?;
    let data_start = HEADER_LEN_PREFIX.checked_add(header_len).ok_or_else(|| {
        TurbonnxError::Model(format!(
            "safetensors header length overflows in {}",
            path.display()
        ))
    })?;
    Ok((metadata, data_start))
}

fn tensor_from_shard(
    map: &Arc<Mmap>,
    metadata: &Metadata,
    data_start: usize,
    name: &str,
    shard_label: &str,
) -> Result<Tensor> {
    let info = metadata.info(name).ok_or_else(|| {
        TurbonnxError::Model(format!("tensor {name} not found in shard {shard_label}"))
    })?;
    let dtype = DType::from_safetensors(info.dtype, name)?;
    let (start_rel, end_rel) = info.data_offsets;
    let len = end_rel.checked_sub(start_rel).ok_or_else(|| {
        TurbonnxError::Model(format!(
            "tensor {name} has invalid offsets in {shard_label}"
        ))
    })?;
    let start = data_start.checked_add(start_rel).ok_or_else(|| {
        TurbonnxError::Model(format!("tensor {name} offset overflows in {shard_label}"))
    })?;
    Tensor::new(
        dtype,
        info.shape.clone(),
        Storage::Mapped {
            map: map.clone(),
            start,
            len,
        },
    )
}

/// `(tensor, shard)` for each entry of the index's `weight_map`, sorted.
fn index_entries(index_path: &Path) -> Result<Vec<(String, String)>> {
    let raw = std::fs::read_to_string(index_path)?;
    let index: serde_json::Value = serde_json::from_str(&raw).map_err(|e| {
        TurbonnxError::Model(format!(
            "invalid safetensors index {}: {e}",
            index_path.display()
        ))
    })?;
    let weight_map = index
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or_else(|| {
            TurbonnxError::Model(format!(
                "safetensors index {} has no weight_map",
                index_path.display()
            ))
        })?;

    let mut entries: Vec<(String, String)> = Vec::with_capacity(weight_map.len());
    for (tensor_name, shard_value) in weight_map {
        let shard_name = shard_value.as_str().ok_or_else(|| {
            TurbonnxError::Model(format!(
                "weight_map entry for {tensor_name} is not a string"
            ))
        })?;
        entries.push((tensor_name.clone(), shard_name.to_string()));
    }
    entries.sort();
    Ok(entries)
}

fn open_sharded(dir: &Path, index_path: &Path) -> Result<BTreeMap<String, Tensor>> {
    let entries = index_entries(index_path)?;

    struct Shard {
        map: Arc<Mmap>,
        metadata: Metadata,
        data_start: usize,
    }
    let mut shards: HashMap<String, Shard> = HashMap::new();
    let mut tensors = BTreeMap::new();

    for (tensor_name, shard_name) in entries {
        if !shards.contains_key(&shard_name) {
            let shard_path = resolve_shard_path(dir, &shard_name)?;
            let map = mmap_readonly(&shard_path)?;
            let (metadata, data_start) = read_shard_header(&map, &shard_path)?;
            shards.insert(
                shard_name.clone(),
                Shard {
                    map,
                    metadata,
                    data_start,
                },
            );
        }

        let shard = &shards[&shard_name];
        let tensor = tensor_from_shard(
            &shard.map,
            &shard.metadata,
            shard.data_start,
            &tensor_name,
            &shard_name,
        )?;
        tensors.insert(tensor_name, tensor);
    }

    Ok(tensors)
}

fn open_unsharded(shard_paths: &[PathBuf]) -> Result<BTreeMap<String, Tensor>> {
    let mut tensors = BTreeMap::new();
    for shard_path in shard_paths {
        let map = mmap_readonly(shard_path)?;
        let (metadata, data_start) = read_shard_header(&map, shard_path)?;
        let shard_label = shard_path.display().to_string();

        for (name, _) in metadata.tensors() {
            if tensors.contains_key(&name) {
                return Err(TurbonnxError::Model(format!(
                    "tensor {name} appears in multiple files without an index"
                )));
            }
            let tensor = tensor_from_shard(&map, &metadata, data_start, &name, &shard_label)?;
            tensors.insert(name, tensor);
        }
    }
    Ok(tensors)
}
