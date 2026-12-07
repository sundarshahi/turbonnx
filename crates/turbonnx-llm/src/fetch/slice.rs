//! Layer slices: remote shard headers, tensor selection, and the sliced
//! `model.safetensors`.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use serde_json::{Map, Value, json};
use turbonnx_core::{Result, TurbonnxError};

use super::config::slice_config;
use super::hub::HubClient;
use super::paths::{check_free_space, claim, create_new, prepare_dest};
use super::{
    FetchSummary, RemoteFile, checked_sum, download, sha256_bytes, sha256_file, weight_files,
};
use crate::Weights;

const SLICE_FILE: &str = "model.safetensors";
const SLICE_STAGING_DIR: &str = ".slice.part";
/// A safetensors header bigger than this is refused before it is fetched.
const MAX_HEADER_LEN: u64 = 100 * 1024 * 1024;

/// One tensor of a remote shard, located by absolute byte offsets in that shard.
struct Piece {
    name: String,
    dtype: Value,
    shape: Value,
    shard: usize,
    start: u64,
    end: u64,
}

pub(super) fn fetch_slice(
    repo: &str,
    revision: &str,
    dest: &Path,
    n: usize,
    listing: &[RemoteFile],
    non_weights: &[RemoteFile],
    client: &HubClient,
) -> Result<FetchSummary> {
    let config_file = non_weights
        .iter()
        .find(|f| f.path == "config.json")
        .ok_or_else(|| TurbonnxError::Model(format!("{repo} has no config.json to slice")))?;
    let raw = client.small_file(
        &client.file_url(repo, revision, "config.json"),
        config_file.size,
    )?;
    let mut config: Value = serde_json::from_slice(&raw)
        .map_err(|e| TurbonnxError::Model(format!("invalid config.json in {repo}: {e}")))?;
    let reduced = slice_config(&mut config, n)?;

    let shards = weight_files(repo, revision, listing, client)?;
    let mut pieces = Vec::new();
    for (index, shard) in shards.iter().enumerate() {
        let url = client.file_url(repo, revision, &shard.path);
        pieces.extend(shard_pieces(client, &url, shard, index)?);
    }
    let total = pieces.len();
    let mut selected: Vec<Piece> = pieces
        .into_iter()
        .filter(|p| layer_index(&p.name).is_none_or(|i| i < n))
        .collect();
    if reduced && selected.len() == total {
        return Err(TurbonnxError::Unsupported(
            "unsupported: layer naming for slicing in config".to_string(),
        ));
    }
    selected.sort_by(|a, b| a.name.cmp(&b.name));
    if let Some(pair) = selected.windows(2).find(|w| w[0].name == w[1].name) {
        return Err(TurbonnxError::Model(format!(
            "tensor {} appears in more than one shard",
            pair[0].name
        )));
    }
    if selected.is_empty() {
        return Err(TurbonnxError::Model(format!(
            "{repo} has no tensors to slice"
        )));
    }
    selected.sort_by_key(|p| (p.shard, p.start));

    let header = slice_header(&selected)?;
    let planned = checked_sum(
        [8, header.len() as u64]
            .into_iter()
            .chain(selected.iter().map(|p| p.end - p.start))
            .chain(non_weights.iter().map(|f| f.size)),
    )?;

    check_free_space(dest, planned, client.min_free_bytes)?;
    let (dest, _lock) = prepare_dest(dest)?;
    let keep: Vec<&str> = [SLICE_FILE]
        .into_iter()
        .chain(non_weights.iter().map(|f| f.path.as_str()))
        .collect();
    // ponytail: no listing sha for the slice or its rewritten config; every file is written again.
    let writes: Vec<(&str, Option<&str>)> = keep.iter().map(|n| (*n, None)).collect();
    let mut record = claim(&dest, &keep, &writes)?;
    let staging = dest.join(SLICE_STAGING_DIR);
    // The slice is hashed in staging, so it is recorded before it is in place.
    let written = write_slice(
        repo, revision, &staging, &header, &selected, &shards, client,
    )
    .and_then(|written| {
        let sliced = staging.join(SLICE_FILE);
        record.place(&sliced, SLICE_FILE, sha256_file(&sliced)?)?;
        Ok(written)
    });
    let _ = fs::remove_dir_all(&staging);
    let mut downloaded_bytes = written?;

    let pretty = serde_json::to_vec_pretty(&config)
        .map_err(|e| TurbonnxError::Model(format!("cannot write sliced config.json: {e}")))?;
    let config_part = dest.join("config.json.part");
    create_new(&config_part)?.write_all(&pretty)?;
    record.place(&config_part, "config.json", sha256_bytes(&pretty))?;
    downloaded_bytes = downloaded_bytes.saturating_add(pretty.len() as u64);

    let mut files = vec![SLICE_FILE.to_string(), "config.json".to_string()];
    for file in non_weights.iter().filter(|f| f.path != "config.json") {
        let written = download(repo, revision, &dest, file, client, &mut record)?;
        downloaded_bytes = downloaded_bytes.saturating_add(written);
        files.push(file.path.clone());
    }
    Ok(FetchSummary {
        dir: dest,
        files,
        downloaded_bytes,
    })
}

/// Writes the slice into `staging/model.safetensors` and checks it re-opens
/// as [`Weights`]; adjacent tensors are fetched with one range request.
fn write_slice(
    repo: &str,
    revision: &str,
    staging: &Path,
    header: &[u8],
    selected: &[Piece],
    shards: &[RemoteFile],
    client: &HubClient,
) -> Result<u64> {
    if staging.exists() {
        fs::remove_dir_all(staging)?;
    }
    fs::create_dir_all(staging)?;
    let path = staging.join(SLICE_FILE);
    let mut out = BufWriter::new(File::create(&path)?);
    out.write_all(&(header.len() as u64).to_le_bytes())?;
    out.write_all(header)?;

    let mut runs: Vec<(usize, u64, u64)> = Vec::new();
    for p in selected {
        match runs.last_mut() {
            Some((shard, _, end)) if *shard == p.shard && *end == p.start => *end = p.end,
            _ => runs.push((p.shard, p.start, p.end)),
        }
    }
    for (shard, start, end) in runs.into_iter().filter(|(_, s, e)| e > s) {
        let file = &shards[shard];
        let url = client.file_url(repo, revision, &file.path);
        let mut reader = client.open(&url, Some((start, end - 1, file.size)))?;
        client.copy_exact(&mut reader, &mut out, end - start, &url)?;
    }
    out.into_inner().map_err(|e| e.into_error())?.sync_all()?;

    Weights::open(staging)
        .map_err(|e| TurbonnxError::Model(format!("sliced weights do not re-open: {e}")))?;
    Ok(fs::metadata(&path)?.len())
}

/// The safetensors header for `selected`, laid out back to back in order,
/// padded with spaces to a multiple of 8 bytes.
fn slice_header(selected: &[Piece]) -> Result<Vec<u8>> {
    let mut header = Map::new();
    header.insert("__metadata__".to_string(), json!({"format": "pt"}));
    let mut offset = 0u64;
    for p in selected {
        let next = checked_sum([offset, p.end - p.start])?;
        header.insert(
            p.name.clone(),
            json!({"dtype": p.dtype, "shape": p.shape, "data_offsets": [offset, next]}),
        );
        offset = next;
    }
    let mut bytes = serde_json::to_vec(&Value::Object(header))
        .map_err(|e| TurbonnxError::Model(format!("cannot write slice header: {e}")))?;
    while bytes.len() % 8 != 0 {
        bytes.push(b' ');
    }
    Ok(bytes)
}

/// Reads one remote shard's header through two range requests and returns
/// its tensors, checked to lie inside the file without overlapping.
fn shard_pieces(
    client: &HubClient,
    url: &str,
    shard: &RemoteFile,
    index: usize,
) -> Result<Vec<Piece>> {
    let name = &shard.path;
    let model_err = |what: String| TurbonnxError::Model(format!("{name}: {what}"));
    if shard.size < 8 {
        return Err(model_err(format!(
            "{} bytes is too short for safetensors",
            shard.size
        )));
    }
    let prefix = client.range_bytes(url, 0, 8, shard.size)?;
    let header_len = u64::from_le_bytes(
        prefix
            .try_into()
            .map_err(|_| model_err("short header length".to_string()))?,
    );
    let data_start = 8u64.checked_add(header_len).filter(|s| *s <= shard.size);
    let data_start = match data_start {
        Some(start) if header_len > 0 && header_len <= MAX_HEADER_LEN => start,
        _ => {
            return Err(model_err(format!(
                "safetensors header length {header_len} is out of range"
            )));
        }
    };
    let raw = client.range_bytes(url, 8, header_len, shard.size)?;
    let header: Value = serde_json::from_slice(&raw)
        .map_err(|e| model_err(format!("invalid safetensors header: {e}")))?;
    let header = header
        .as_object()
        .ok_or_else(|| model_err("safetensors header is not an object".to_string()))?;
    let data_len = shard.size - data_start;

    let mut pieces = Vec::with_capacity(header.len());
    for (tensor, info) in header.iter().filter(|(k, _)| *k != "__metadata__") {
        let bad = |what: &str| model_err(format!("tensor {tensor}: {what}"));
        let offsets: Vec<u64> = info
            .get("data_offsets")
            .and_then(Value::as_array)
            .and_then(|a| a.iter().map(Value::as_u64).collect::<Option<Vec<u64>>>())
            .unwrap_or_default();
        let [begin, end] = offsets[..] else {
            return Err(bad("data_offsets is not two integers"));
        };
        if begin > end || end > data_len {
            return Err(bad("data_offsets out of range"));
        }
        let dtype = info
            .get("dtype")
            .filter(|v| v.is_string())
            .ok_or_else(|| bad("no dtype"))?;
        let shape = info
            .get("shape")
            .filter(|v| {
                v.as_array()
                    .is_some_and(|dims| dims.iter().all(Value::is_u64))
            })
            .ok_or_else(|| bad("no shape"))?;
        pieces.push(Piece {
            name: tensor.clone(),
            dtype: dtype.clone(),
            shape: shape.clone(),
            shard: index,
            start: data_start + begin,
            end: data_start + end,
        });
    }
    pieces.sort_by_key(|p| (p.start, p.end));
    if let Some(pair) = pieces.windows(2).find(|w| w[1].start < w[0].end) {
        return Err(model_err(format!(
            "tensors {} and {} overlap",
            pair[0].name, pair[1].name
        )));
    }
    Ok(pieces)
}

/// `Some(i)` when the tensor belongs to decoder layer `i`: a `layers.<i>`
/// or `h.<i>` pair of name segments anywhere in the name.
fn layer_index(name: &str) -> Option<usize> {
    let segments: Vec<&str> = name.split('.').collect();
    segments.windows(2).find_map(|w| {
        let numeric = !w[1].is_empty() && w[1].bytes().all(|b| b.is_ascii_digit());
        if (w[0] == "layers" || w[0] == "h") && numeric {
            w[1].parse().ok()
        } else {
            None
        }
    })
}
