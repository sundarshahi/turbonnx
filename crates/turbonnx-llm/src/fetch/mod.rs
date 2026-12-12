//! Downloads safetensors models from the Hugging Face hub: a whole repo, its
//! config and tokenizer files only, or the first `N` decoder layers cut out
//! of the shards with HTTP range requests.
//!
//! Only files named in [`NON_WEIGHT_FILES`], the safetensors index and the
//! safetensors shards at the repo root are ever requested. Every name the
//! server lists must be a plain relative path, or the fetch fails before
//! anything is written.
//!
//! A fetch records each file it writes in the destination, with its size and
//! sha256, before moving it into place. It refuses a destination holding a
//! managed name it did not record (see `paths::claim`), and replaces or
//! removes a recorded file only while it still matches the record, checked
//! again right before each replace or remove (`paths::Record::check`); only a
//! write between that check and the rename or unlink can be lost. On the next
//! fetch it removes the recorded files it does not write again (another
//! model's shards, an index a slice must not have). It holds an OS lock on a
//! lock file there while it runs.

mod config;
mod hub;
mod paths;
mod slice;

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::Read;
use std::ops::Range;
use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};
use turbonnx_core::{Result, TurbonnxError};

pub use hub::HubClient;

use config::check_layer_range;
use paths::{
    Record, check_free_space, check_repo_id, claim, create_new, is_own_file, is_own_open_file,
    no_follow, prepare_dest,
};

pub const DEFAULT_HUB: &str = "https://huggingface.co";

/// Config, generation and tokenizer files, fetched whenever the repo has them.
pub const NON_WEIGHT_FILES: [&str; 8] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tiktoken.model",
    "tokenizer_config.json",
    "chat_template.jinja",
    "special_tokens_map.json",
];

const INDEX_FILE: &str = "model.safetensors.index.json";
const COPY_BUF_LEN: usize = 1 << 20;

pub enum FetchSelect {
    /// Every safetensors shard, the index, and the non-weight files.
    All,
    /// Layers `0..N` sliced into one `model.safetensors`, a rewritten
    /// `config.json`, and the other non-weight files.
    Layers(Range<usize>),
    /// Only the non-weight files.
    NoWeights,
}

#[derive(Debug)]
pub struct FetchSummary {
    pub dir: PathBuf,
    /// Files now in `dir` from this fetch, downloaded or already verified.
    pub files: Vec<String>,
    /// Bytes written to disk by this call.
    pub downloaded_bytes: u64,
}

#[derive(Clone)]
struct RemoteFile {
    path: String,
    size: u64,
    sha256: Option<String>,
}

pub fn fetch(
    repo: &str,
    revision: &str,
    dest: &Path,
    select: FetchSelect,
    client: &HubClient,
) -> Result<FetchSummary> {
    check_repo_id(repo)?;
    let layers = match &select {
        FetchSelect::Layers(range) => Some(check_layer_range(range)?),
        _ => None,
    };
    let listing = client.list_files(repo, revision)?;
    let non_weights: Vec<RemoteFile> = NON_WEIGHT_FILES
        .iter()
        .filter_map(|name| listing.iter().find(|f| f.path == *name).cloned())
        .collect();

    match (select, layers) {
        (FetchSelect::Layers(_), Some(n)) => {
            slice::fetch_slice(repo, revision, dest, n, &listing, &non_weights, client)
        }
        (FetchSelect::NoWeights, _) => {
            // weights the listing names stay for a later full fetch to verify.
            let weights = listing
                .iter()
                .filter(|f| f.path == INDEX_FILE || is_root_safetensors(&f.path))
                .map(|f| f.path.as_str());
            let keep = non_weights.iter().map(|f| f.path.as_str()).chain(weights);
            download_all(repo, revision, dest, &non_weights, keep.collect(), client)
        }
        _ => {
            let mut files = non_weights;
            if let Some(index) = listing.iter().find(|f| f.path == INDEX_FILE) {
                files.push(index.clone());
            }
            files.extend(weight_files(repo, revision, &listing, client)?);
            let keep = files.iter().map(|f| f.path.as_str()).collect();
            download_all(repo, revision, dest, &files, keep, client)
        }
    }
}

fn download_all(
    repo: &str,
    revision: &str,
    dest: &Path,
    files: &[RemoteFile],
    keep: Vec<&str>,
    client: &HubClient,
) -> Result<FetchSummary> {
    let planned = checked_sum(
        files
            .iter()
            .filter(|f| {
                f.sha256.is_none()
                    || fs::metadata(dest.join(&f.path)).map(|m| m.len()).ok() != Some(f.size)
            })
            .map(|f| f.size),
    )?;
    check_free_space(dest, planned, client.min_free_bytes)?;
    let (dest, _lock) = prepare_dest(dest)?;
    let writes: Vec<(&str, Option<&str>)> = files
        .iter()
        .map(|f| (f.path.as_str(), f.sha256.as_deref()))
        .collect();
    let mut record = claim(&dest, &keep, &writes)?;

    let mut downloaded_bytes = 0u64;
    for file in files {
        let written = download(repo, revision, &dest, file, client, &mut record)?;
        downloaded_bytes = downloaded_bytes.saturating_add(written);
    }
    Ok(FetchSummary {
        dir: dest,
        files: files.iter().map(|f| f.path.clone()).collect(),
        downloaded_bytes,
    })
}

/// Downloads one file into `dest`, resuming a `.part` through Range, and
/// moves it into place through `record` only once its size and sha256 match.
/// A recorded file the listing's sha256 already matches is skipped; returns
/// the bytes written.
///
/// Only files with a sha256 are resumed: without one an older `.part` of the
/// same size could not be told apart from the real one, so these small files
/// are always downloaded again. A `.part` that is a symlink, has another hard
/// link or is not a regular file is removed and started again, never written
/// through. A server that ignores the resume Range gets one restart from byte 0.
fn download(
    repo: &str,
    revision: &str,
    dest: &Path,
    file: &RemoteFile,
    client: &HubClient,
    record: &mut Record,
) -> Result<u64> {
    if fs::symlink_metadata(dest.join(&file.path)).is_ok() {
        record.check(&file.path)?;
        if record.is_known_good(&file.path) {
            return Ok(0);
        }
        record.remove(&file.path)?;
    }
    let part = dest.join(format!("{}.part", file.path));
    let mut have = match fs::symlink_metadata(&part) {
        Ok(meta)
            if is_own_file(&part, &meta) && meta.len() <= file.size && file.sha256.is_some() =>
        {
            meta.len()
        }
        Ok(_) => {
            fs::remove_file(&part)?;
            0
        }
        Err(_) => 0,
    };

    check_free_space(dest, file.size - have, client.min_free_bytes)?;
    let mut written = 0;
    if have < file.size || have == 0 {
        let url = client.file_url(repo, revision, &file.path);
        let resumed = match have {
            0 => None,
            _ => client.try_open(&url, Some((have, file.size - 1, file.size)))?,
        };
        let mut reader = match resumed {
            Some(reader) => reader,
            None => {
                have = 0;
                client.open(&url, None)?
            }
        };
        let mut out = if have == 0 {
            create_new(&part)?
        } else {
            let out = no_follow(OpenOptions::new().append(true)).open(&part)?;
            if !is_own_open_file(&out)? || out.metadata()?.len() != have {
                return Err(TurbonnxError::Model(format!(
                    "{} changed during the fetch",
                    part.display()
                )));
            }
            out
        };
        written = file.size - have;
        client.copy_exact(&mut reader, &mut out, written, &url)?;
        out.sync_all()?;
    }

    if let Some(problem) = mismatch(&part, file)? {
        fs::remove_file(&part)?;
        return Err(TurbonnxError::Model(format!("{}: {problem}", file.path)));
    }
    let sha256 = match &file.sha256 {
        Some(sha) => sha.clone(),
        None => sha256_file(&part)?,
    };
    record.place(&part, &file.path, sha256)?;
    Ok(written)
}

/// The safetensors shards to fetch: those named by the index when there is
/// one, otherwise every `*.safetensors` at the repo root.
fn weight_files(
    repo: &str,
    revision: &str,
    listing: &[RemoteFile],
    client: &HubClient,
) -> Result<Vec<RemoteFile>> {
    let listed = |name: &str| listing.iter().find(|f| f.path == name);
    let shards: Vec<RemoteFile> = if let Some(index) = listed(INDEX_FILE) {
        let raw = client.small_file(&client.file_url(repo, revision, INDEX_FILE), index.size)?;
        let index: Value = serde_json::from_slice(&raw)
            .map_err(|e| TurbonnxError::Model(format!("invalid {INDEX_FILE} in {repo}: {e}")))?;
        let weight_map = index
            .get("weight_map")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                TurbonnxError::Model(format!("{INDEX_FILE} in {repo} has no weight_map"))
            })?;
        let mut names: Vec<&str> = Vec::new();
        for shard in weight_map.values() {
            let shard = shard.as_str().ok_or_else(|| {
                TurbonnxError::Model(format!("{INDEX_FILE} in {repo} has a non-string shard"))
            })?;
            if !names.contains(&shard) {
                names.push(shard);
            }
        }
        names.sort_unstable();
        names
            .into_iter()
            .map(|name| match listed(name) {
                Some(f) if is_root_safetensors(name) => Ok(f.clone()),
                _ => Err(TurbonnxError::Model(format!(
                    "{INDEX_FILE} in {repo} names {name:?}, which is not a listed root safetensors file"
                ))),
            })
            .collect::<Result<_>>()?
    } else {
        listing
            .iter()
            .filter(|f| is_root_safetensors(&f.path))
            .cloned()
            .collect()
    };

    if shards.is_empty() {
        let pickle = listing.iter().any(|f| {
            !f.path.contains('/')
                && [".bin", ".pt", ".pth"]
                    .iter()
                    .any(|ext| f.path.ends_with(ext))
        });
        return Err(TurbonnxError::Model(if pickle {
            "pickle checkpoints are not supported".to_string()
        } else {
            format!("{repo} has no safetensors weights")
        }));
    }
    Ok(shards)
}

pub(crate) fn is_root_safetensors(path: &str) -> bool {
    !path.contains('/') && path.ends_with(".safetensors")
}

/// `None` when `path` has the listed size and, for LFS files, sha256.
fn mismatch(path: &Path, file: &RemoteFile) -> Result<Option<String>> {
    let len = fs::metadata(path)?.len();
    if len != file.size {
        return Ok(Some(format!("size {len}, expected {}", file.size)));
    }
    if let Some(want) = &file.sha256 {
        let got = sha256_file(path)?;
        if got != *want {
            return Ok(Some(format!("sha256 {got}, expected {want}")));
        }
    }
    Ok(None)
}

pub(super) fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; COPY_BUF_LEN];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex(&hasher.finalize()))
}

/// Besides the weights, what a model's keys and values or its token ids depend on.
pub const FINGERPRINT_FILES: [&str; 7] = [
    INDEX_FILE,
    "config.json",
    "tokenizer.json",
    "tokenizer.model",
    "tiktoken.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
];

/// A sha256 over every file a model's keys and values or its token ids depend on: each weight
/// file the loader opens, the index, `config.json` and the tokenizer files. Changing any weight
/// value, the config or the tokenizer changes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelFingerprint(pub [u8; 32]);

impl ModelFingerprint {
    /// Hashes `dir`'s files, whole: the weight files exactly as [`crate::Weights::open`] finds
    /// them (the shards the index names, else every `*.safetensors`), and each of
    /// [`FINGERPRINT_FILES`] that exists. A weight file whose sha256 a fetch recorded is not read
    /// again while it keeps the size, device, inode and ctime recorded with it: a file copied,
    /// moved or written over it changes its inode or ctime, and ctime cannot be set back. A
    /// recorded weight file without a stamp (an older record) is hashed, and its stamp is
    /// added to the record when its sha256 is the recorded one. Where the platform has no
    /// inode or ctime, every file is hashed.
    pub fn of_dir(dir: &Path) -> Result<ModelFingerprint> {
        // an unreadable record only means every file is hashed.
        let recorded = paths::read_record(dir).unwrap_or_default();
        let mut files = crate::weights::weight_files(dir)?;
        for name in FINGERPRINT_FILES {
            let path = dir.join(name);
            if path.exists() && !files.iter().any(|(n, _)| n == name) {
                files.push((name.to_string(), path));
            }
        }
        files.sort();
        let mut all = Sha256::new();
        all.update(b"turbonnx model fingerprint 2\n");
        let mut stamped = Vec::new();
        for (name, path) in &files {
            let path = path.as_path();
            let meta = fs::metadata(path).map_err(|e| crate::path_error(path, e))?;
            let now = paths::stamp(&meta);
            let record = recorded
                .get(name)
                .filter(|e| is_root_safetensors(name) && e.size == meta.len());
            let sha = match record {
                Some(e) if now.is_some() && e.stamp == now => e.sha256.clone(),
                _ => {
                    let sha = sha256_file(path).map_err(|e| match e {
                        TurbonnxError::Io(e) => crate::path_error(path, e),
                        e => e,
                    })?;
                    // stamped only when the file did not change while it was hashed.
                    let after = fs::metadata(path).ok();
                    if let (Some(e), Some(st)) = (record, now)
                        && e.sha256 == sha
                        && after.is_some_and(|m| m.len() == e.size && paths::stamp(&m) == now)
                    {
                        stamped.push((name.clone(), e.size, sha.clone(), st));
                    }
                    sha
                }
            };
            all.update(format!("{name}\0{sha}\n").as_bytes());
        }
        if !stamped.is_empty() {
            paths::add_stamps(dir, &stamped);
        }
        Ok(ModelFingerprint(all.finalize().into()))
    }
}

pub(super) fn sha256_bytes(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn hex(digest: &[u8]) -> String {
    let mut hex = String::with_capacity(64);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

fn checked_sum(sizes: impl IntoIterator<Item = u64>) -> Result<u64> {
    sizes
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .ok_or_else(|| TurbonnxError::Model("file sizes from the server overflow".to_string()))
}
