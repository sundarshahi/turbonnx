//! Downloads safetensors models from the Hugging Face hub: a whole repo, its
//! config and tokenizer files only, or the first `N` decoder layers cut out
//! of the shards with HTTP range requests.
//!
//! Only files named in [`NON_WEIGHT_FILES`], the safetensors index and the
//! safetensors shards at the repo root are ever requested. Every name the
//! server lists must be a plain relative path, or the fetch fails before
//! anything is written.

use std::fmt::Write as _;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Read, Write};
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use turbonnx_core::{Result, TurbonnxError};
use ureq::http::Uri;
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

use crate::Weights;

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
const SLICE_FILE: &str = "model.safetensors";
const SLICE_STAGING_DIR: &str = ".slice.part";
const USER_AGENT: &str = concat!("turbonnx/", env!("CARGO_PKG_VERSION"));
const MAX_REDIRECTS: usize = 5;
/// A safetensors header bigger than this is refused before it is fetched.
const MAX_HEADER_LEN: u64 = 100 * 1024 * 1024;
/// Cap on any JSON document (listing, config, index) read into memory.
const MAX_JSON_LEN: u64 = 64 * 1024 * 1024;
/// Free space that must remain after a download.
const DEFAULT_MIN_FREE_BYTES: u64 = 20 * 1024 * 1024 * 1024;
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

#[derive(Clone, PartialEq)]
struct Origin {
    scheme: String,
    host: String,
    port: u16,
}

impl Origin {
    fn of(uri: &Uri) -> Option<Origin> {
        let scheme = uri.scheme_str()?.to_ascii_lowercase();
        let host = uri.host()?.to_ascii_lowercase();
        let port = match (uri.port_u16(), scheme.as_str()) {
            (Some(p), _) => p,
            (None, "https") => 443,
            (None, "http") => 80,
            _ => return None,
        };
        Some(Origin { scheme, host, port })
    }

    fn is_loopback_http(&self) -> bool {
        self.scheme == "http"
            && matches!(
                self.host.as_str(),
                "127.0.0.1" | "localhost" | "[::1]" | "::1"
            )
    }

    fn is_hub_https(&self) -> bool {
        self.scheme == "https"
            && (self.host == "huggingface.co"
                || self.host.ends_with(".huggingface.co")
                || self.host.ends_with(".hf.co"))
    }
}

/// An HTTP client for the hub. It follows redirects itself so every hop is
/// checked: https to `huggingface.co`, `*.huggingface.co` or `*.hf.co` only
/// (plain http is allowed only between loopback hosts, for tests). The
/// `HF_TOKEN` goes only to the base origin, and only when that is
/// `huggingface.co` itself or a loopback test server.
pub struct HubClient {
    agent: ureq::Agent,
    base: String,
    base_origin: Origin,
    token: Option<String>,
    min_free_bytes: u64,
}

impl HubClient {
    pub fn new(base_url: &str) -> Result<HubClient> {
        let base = base_url.trim_end_matches('/').to_string();
        let refused = || {
            TurbonnxError::Network(format!(
                "hub URL must be https on huggingface.co, *.huggingface.co or *.hf.co (http only on loopback): {base_url:?}"
            ))
        };
        let uri: Uri = base.parse().map_err(|_| refused())?;
        let base_origin = Origin::of(&uri).ok_or_else(refused)?;
        let loopback = base_origin.is_loopback_http();
        if !loopback && !base_origin.is_hub_https() {
            return Err(refused());
        }

        let tls = TlsConfig::builder()
            .provider(TlsProvider::Rustls)
            .root_certs(RootCerts::WebPki)
            .unversioned_rustls_crypto_provider(Arc::new(rustls_rustcrypto::provider()))
            .build();
        let mut config = ureq::Agent::config_builder()
            .tls_config(tls)
            .max_redirects(0)
            .http_status_as_error(false)
            .user_agent(USER_AGENT)
            .timeout_connect(Some(Duration::from_secs(30)))
            .timeout_recv_response(Some(Duration::from_secs(60)))
            .timeout_per_read(Some(Duration::from_secs(120)));
        if loopback {
            config = config.proxy(None);
        }

        Ok(HubClient {
            agent: config.build().new_agent(),
            base,
            base_origin,
            token: std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty()),
            min_free_bytes: DEFAULT_MIN_FREE_BYTES,
        })
    }

    /// Replaces the token read from `HF_TOKEN`.
    pub fn with_token(mut self, token: Option<String>) -> HubClient {
        self.token = token;
        self
    }

    /// Free space that must remain after a download (default 20 GiB).
    pub fn with_min_free_bytes(mut self, bytes: u64) -> HubClient {
        self.min_free_bytes = bytes;
        self
    }

    fn sends_token_to(&self, origin: &Origin) -> bool {
        *origin == self.base_origin
            && (self.base_origin.host == "huggingface.co" || self.base_origin.is_loopback_http())
    }

    fn redirect_allowed(&self, origin: &Origin) -> bool {
        origin.is_hub_https() || (self.base_origin.is_loopback_http() && origin.is_loopback_http())
    }

    fn file_url(&self, repo: &str, revision: &str, path: &str) -> String {
        format!(
            "{}/{repo}/resolve/{}/{}",
            self.base,
            url_encode(revision, false),
            url_encode(path, true)
        )
    }

    /// GET `url`, following up to [`MAX_REDIRECTS`] checked redirects.
    fn get(&self, url: &str, range: Option<&str>) -> Result<ureq::http::Response<ureq::Body>> {
        let what = without_query(url);
        let mut current = url.to_string();
        for hop in 0..=MAX_REDIRECTS {
            let uri: Uri = current.parse().map_err(|_| {
                TurbonnxError::Network(format!("{what}: invalid URL {:?}", without_query(&current)))
            })?;
            let origin = Origin::of(&uri).ok_or_else(|| {
                TurbonnxError::Network(format!(
                    "{what}: unsupported URL {:?}",
                    without_query(&current)
                ))
            })?;
            if hop > 0 && !self.redirect_allowed(&origin) {
                return Err(TurbonnxError::Network(format!(
                    "{what}: refused redirect to {}://{}",
                    origin.scheme, origin.host
                )));
            }
            let mut request = self.agent.get(&current);
            if let Some(range) = range {
                request = request.header("Range", range);
            }
            if let Some(token) = self
                .token
                .as_deref()
                .filter(|_| self.sends_token_to(&origin))
            {
                request = request.header("Authorization", format!("Bearer {token}"));
            }
            let response = request
                .call()
                .map_err(|e| TurbonnxError::Network(format!("{what}: {e}")))?;
            if !matches!(response.status().as_u16(), 301 | 302 | 303 | 307 | 308) {
                return Ok(response);
            }
            let location = response
                .headers()
                .get("location")
                .and_then(|v| v.to_str().ok())
                .ok_or_else(|| {
                    TurbonnxError::Network(format!("{what}: redirect without a Location"))
                })?;
            current = resolve_location(&uri, location).ok_or_else(|| {
                TurbonnxError::Network(format!("{what}: unsupported redirect {location:?}"))
            })?;
        }
        Err(TurbonnxError::Network(format!(
            "{what}: more than {MAX_REDIRECTS} redirects"
        )))
    }

    /// A body reader for `url`. With `range = (start, end_inclusive, total)`
    /// the server must answer 206 with exactly that `Content-Range`; a 200
    /// would be the whole file, so it is an error.
    fn open(&self, url: &str, range: Option<(u64, u64, u64)>) -> Result<impl Read + use<>> {
        let header = range.map(|(a, b, _)| format!("bytes={a}-{b}"));
        let response = self.get(url, header.as_deref())?;
        let status = response.status().as_u16();
        let what = without_query(url);
        match (range, status) {
            (None, 200) => {}
            (Some(_), 200) => {
                return Err(TurbonnxError::Network(format!(
                    "{what}: server ignored the Range request (HTTP 200)"
                )));
            }
            (Some((a, b, total)), 206) => {
                let want = format!("bytes {a}-{b}/{total}");
                let got = response
                    .headers()
                    .get("content-range")
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("");
                if got != want {
                    return Err(TurbonnxError::Network(format!(
                        "{what}: Content-Range {got:?}, expected {want:?}"
                    )));
                }
            }
            (_, 401 | 403) => {
                return Err(TurbonnxError::Network(format!(
                    "{what}: HTTP {status} (gated or private repo: accept its terms on huggingface.co and set HF_TOKEN)"
                )));
            }
            (_, 404) => {
                return Err(TurbonnxError::Network(format!(
                    "{what}: HTTP 404 (no such repo, revision or file)"
                )));
            }
            _ => return Err(TurbonnxError::Network(format!("{what}: HTTP {status}"))),
        }
        Ok(response.into_body().into_reader())
    }

    /// Exactly `len` bytes of `url` starting at `start`, from a file of `total` bytes.
    fn range_bytes(&self, url: &str, start: u64, len: u64, total: u64) -> Result<Vec<u8>> {
        let end = start
            .checked_add(len)
            .and_then(|e| e.checked_sub(1))
            .ok_or_else(|| {
                TurbonnxError::Model(format!(
                    "{}: empty or overflowing range",
                    without_query(url)
                ))
            })?;
        let mut reader = self.open(url, Some((start, end, total)))?;
        let mut buf = Vec::with_capacity(to_usize(len)?);
        copy_exact(&mut reader, &mut buf, len, url)?;
        Ok(buf)
    }

    /// A whole small file (at most [`MAX_JSON_LEN`]) of known size.
    fn small_file(&self, url: &str, size: u64) -> Result<Vec<u8>> {
        if size > MAX_JSON_LEN {
            return Err(TurbonnxError::Model(format!(
                "{}: {size} bytes is too large",
                without_query(url)
            )));
        }
        let mut reader = self.open(url, None)?;
        let mut buf = Vec::with_capacity(to_usize(size)?);
        copy_exact(&mut reader, &mut buf, size, url)?;
        Ok(buf)
    }

    fn list_files(&self, repo: &str, revision: &str) -> Result<Vec<RemoteFile>> {
        let url = format!(
            "{}/api/models/{repo}/revision/{}?blobs=true",
            self.base,
            url_encode(revision, false)
        );
        let mut body = Vec::new();
        self.open(&url, None)?
            .take(MAX_JSON_LEN + 1)
            .read_to_end(&mut body)
            .map_err(|e| TurbonnxError::Network(format!("{}: {e}", without_query(&url))))?;
        if body.len() as u64 > MAX_JSON_LEN {
            return Err(TurbonnxError::Network(format!(
                "file listing for {repo} is too large"
            )));
        }
        let listing: Value = serde_json::from_slice(&body)
            .map_err(|e| TurbonnxError::Model(format!("invalid file listing for {repo}: {e}")))?;
        let siblings = listing
            .get("siblings")
            .and_then(Value::as_array)
            .ok_or_else(|| {
                TurbonnxError::Model(format!("file listing for {repo} has no siblings"))
            })?;
        siblings
            .iter()
            .map(|entry| {
                let path = entry
                    .get("rfilename")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        TurbonnxError::Model(format!(
                            "file listing for {repo} has an entry without rfilename"
                        ))
                    })?;
                check_remote_path(path)?;
                let size = entry.get("size").and_then(Value::as_u64).ok_or_else(|| {
                    TurbonnxError::Model(format!("file listing for {repo} has no size for {path}"))
                })?;
                let lfs = entry.get("lfs");
                let sha256 = lfs
                    .and_then(|l| l.get("sha256").or_else(|| l.get("oid")))
                    .and_then(Value::as_str)
                    .map(str::to_ascii_lowercase);
                Ok(RemoteFile {
                    path: path.to_string(),
                    size,
                    sha256,
                })
            })
            .collect()
    }
}

#[derive(Clone)]
struct RemoteFile {
    path: String,
    size: u64,
    sha256: Option<String>,
}

/// One tensor of a remote shard, located by absolute byte offsets in that shard.
struct Piece {
    name: String,
    dtype: Value,
    shape: Value,
    shard: usize,
    start: u64,
    end: u64,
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
            fetch_slice(repo, revision, dest, n, &listing, &non_weights, client)
        }
        (FetchSelect::NoWeights, _) => download_all(repo, revision, dest, &non_weights, client),
        _ => {
            let mut files = non_weights;
            if let Some(index) = listing.iter().find(|f| f.path == INDEX_FILE) {
                files.push(index.clone());
            }
            files.extend(weight_files(repo, revision, &listing, client)?);
            download_all(repo, revision, dest, &files, client)
        }
    }
}

fn download_all(
    repo: &str,
    revision: &str,
    dest: &Path,
    files: &[RemoteFile],
    client: &HubClient,
) -> Result<FetchSummary> {
    let dest = prepare_dest(dest)?;
    let planned = checked_sum(
        files
            .iter()
            .filter(|f| fs::metadata(dest.join(&f.path)).map(|m| m.len()).ok() != Some(f.size))
            .map(|f| f.size),
    )?;
    check_free_space(&dest, planned, client.min_free_bytes)?;

    let mut downloaded_bytes = 0u64;
    for file in files {
        downloaded_bytes =
            downloaded_bytes.saturating_add(download(repo, revision, &dest, file, client)?);
    }
    Ok(FetchSummary {
        dir: dest,
        files: files.iter().map(|f| f.path.clone()).collect(),
        downloaded_bytes,
    })
}

/// Downloads one file into `dest`, resuming a `.part` through Range, and
/// renames it into place only once its size and sha256 match. A file
/// already present and verified is skipped; returns the bytes written.
fn download(
    repo: &str,
    revision: &str,
    dest: &Path,
    file: &RemoteFile,
    client: &HubClient,
) -> Result<u64> {
    let target = dest.join(&file.path);
    if target.is_file() {
        if mismatch(&target, file)?.is_none() {
            return Ok(0);
        }
        fs::remove_file(&target)?;
    }
    let part = dest.join(format!("{}.part", file.path));
    let mut have = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if have > file.size {
        fs::remove_file(&part)?;
        have = 0;
    }

    let mut written = 0;
    if !(part.is_file() && have == file.size) {
        let url = client.file_url(repo, revision, &file.path);
        let range = (have > 0).then(|| (have, file.size - 1, file.size));
        let mut reader = client.open(&url, range)?;
        let mut out = OpenOptions::new().create(true).append(true).open(&part)?;
        written = file.size - have;
        copy_exact(&mut reader, &mut out, written, &url)?;
        out.sync_all()?;
    }

    if let Some(problem) = mismatch(&part, file)? {
        fs::remove_file(&part)?;
        return Err(TurbonnxError::Model(format!("{}: {problem}", file.path)));
    }
    fs::rename(&part, &target)?;
    Ok(written)
}

fn fetch_slice(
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
    slice_config(&mut config, n)?;

    let shards = weight_files(repo, revision, listing, client)?;
    let mut pieces = Vec::new();
    for (index, shard) in shards.iter().enumerate() {
        let url = client.file_url(repo, revision, &shard.path);
        pieces.extend(shard_pieces(client, &url, shard, index)?);
    }
    let mut selected: Vec<Piece> = pieces
        .into_iter()
        .filter(|p| layer_index(&p.name).is_none_or(|i| i < n))
        .collect();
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

    let dest = prepare_dest(dest)?;
    check_free_space(&dest, planned, client.min_free_bytes)?;
    let staging = dest.join(SLICE_STAGING_DIR);
    let written = write_slice(
        repo, revision, &staging, &header, &selected, &shards, client,
    )
    .and_then(|written| {
        fs::rename(staging.join(SLICE_FILE), dest.join(SLICE_FILE))?;
        Ok(written)
    });
    let _ = fs::remove_dir_all(&staging);
    let mut downloaded_bytes = written?;

    let pretty = serde_json::to_vec_pretty(&config)
        .map_err(|e| TurbonnxError::Model(format!("cannot write sliced config.json: {e}")))?;
    let config_part = dest.join("config.json.part");
    fs::write(&config_part, &pretty)?;
    fs::rename(&config_part, dest.join("config.json"))?;
    downloaded_bytes = downloaded_bytes.saturating_add(pretty.len() as u64);

    let mut files = vec![SLICE_FILE.to_string(), "config.json".to_string()];
    for file in non_weights.iter().filter(|f| f.path != "config.json") {
        downloaded_bytes =
            downloaded_bytes.saturating_add(download(repo, revision, &dest, file, client)?);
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
        copy_exact(&mut reader, &mut out, end - start, &url)?;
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

fn checked_sum(sizes: impl IntoIterator<Item = u64>) -> Result<u64> {
    sizes
        .into_iter()
        .try_fold(0u64, u64::checked_add)
        .ok_or_else(|| TurbonnxError::Model("file sizes from the server overflow".to_string()))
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
            .map(|a| a.iter().filter_map(Value::as_u64).collect())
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

fn is_root_safetensors(path: &str) -> bool {
    !path.contains('/') && path.ends_with(".safetensors")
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

/// Sets `num_hidden_layers = n` in the config and in every nested object
/// that has it, truncating that object's per-layer lists (any array as long
/// as its original layer count) to `n`. `mlp_only_layers` holds layer
/// indices, so it keeps the ones below `n` instead.
fn slice_config(config: &mut Value, n: usize) -> Result<()> {
    let mut sliced = 0;
    slice_object(config, n, &mut sliced)?;
    if sliced == 0 {
        return Err(TurbonnxError::Model(
            "config.json has no num_hidden_layers".to_string(),
        ));
    }
    Ok(())
}

fn slice_object(value: &mut Value, n: usize, sliced: &mut usize) -> Result<()> {
    match value {
        Value::Object(map) => {
            if let Some(layers) = map.get("num_hidden_layers") {
                let layers = layers
                    .as_u64()
                    .and_then(|l| usize::try_from(l).ok())
                    .ok_or_else(|| {
                        TurbonnxError::Model("num_hidden_layers is not an integer".to_string())
                    })?;
                if n > layers {
                    return Err(TurbonnxError::Model(format!(
                        "cannot slice {n} layers from a model with {layers}"
                    )));
                }
                for (key, item) in map.iter_mut() {
                    let Value::Array(list) = item else { continue };
                    if key == "mlp_only_layers" {
                        list.retain(|i| i.as_u64().is_some_and(|i| i < n as u64));
                    } else if list.len() == layers {
                        list.truncate(n);
                    }
                }
                map.insert("num_hidden_layers".to_string(), json!(n));
                *sliced += 1;
            }
            for item in map.values_mut() {
                slice_object(item, n, sliced)?;
            }
        }
        Value::Array(list) => {
            for item in list {
                slice_object(item, n, sliced)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn check_layer_range(range: &Range<usize>) -> Result<usize> {
    if range.start != 0 || range.end == 0 {
        return Err(TurbonnxError::Model(format!(
            "layer slice {}..{} must be 0..N with N >= 1",
            range.start, range.end
        )));
    }
    Ok(range.end)
}

/// `owner/name`, each part `[A-Za-z0-9._-]+`, not starting with `.` or `-`,
/// and no `..` anywhere.
fn check_repo_id(repo: &str) -> Result<()> {
    let ok_part = |part: &str| {
        !part.is_empty()
            && !part.starts_with(['.', '-'])
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
    };
    match repo.split_once('/') {
        Some((owner, name)) if ok_part(owner) && ok_part(name) && !repo.contains("..") => Ok(()),
        _ => Err(TurbonnxError::Model(format!(
            "invalid repo id {repo:?}: expected owner/name"
        ))),
    }
}

/// A server-listed path must be relative and made only of plain names, so
/// joined onto the destination it stays inside it.
fn check_remote_path(path: &str) -> Result<()> {
    let plain = !path.is_empty()
        && !path.contains('\\')
        && Path::new(path)
            .components()
            .all(|c| matches!(c, Component::Normal(_)));
    if plain {
        Ok(())
    } else {
        Err(TurbonnxError::Model(format!(
            "unsafe file path from server: {path:?}"
        )))
    }
}

fn prepare_dest(dest: &Path) -> Result<PathBuf> {
    fs::create_dir_all(dest)?;
    Ok(dest.canonicalize()?)
}

fn check_free_space(dir: &Path, planned: u64, min_free: u64) -> Result<()> {
    let free = free_bytes(dir)?;
    if free.saturating_sub(planned) < min_free {
        return Err(TurbonnxError::Io(io::Error::other(format!(
            "not enough disk space in {}: {free} bytes free, {planned} bytes planned, {min_free} bytes must stay free",
            dir.display()
        ))));
    }
    Ok(())
}

#[cfg(unix)]
#[allow(clippy::useless_conversion)] // statvfs field widths differ across platforms
fn free_bytes(dir: &Path) -> Result<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(dir.as_os_str().as_bytes())
        .map_err(|_| io::Error::other("path contains a NUL byte"))?;
    // SAFETY: an all-zero statvfs is a valid value for this plain C struct.
    let mut stat: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: `path` is NUL-terminated and `stat` is a valid out-pointer.
    if unsafe { libc::statvfs(path.as_ptr(), &mut stat) } != 0 {
        return Err(io::Error::last_os_error().into());
    }
    Ok(u64::from(stat.f_bavail).saturating_mul(u64::from(stat.f_frsize)))
}

#[cfg(not(unix))]
fn free_bytes(_dir: &Path) -> Result<u64> {
    // ponytail: no free-space query off unix; the guard never trips there.
    Ok(u64::MAX)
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

fn sha256_file(path: &Path) -> Result<String> {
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
    let mut hex = String::with_capacity(64);
    for b in hasher.finalize() {
        let _ = write!(hex, "{b:02x}");
    }
    Ok(hex)
}

/// Copies exactly `len` bytes; a short or long body is a network error.
fn copy_exact(reader: &mut impl Read, out: &mut impl Write, len: u64, url: &str) -> Result<()> {
    let what = without_query(url);
    let mut buf = vec![0u8; COPY_BUF_LEN];
    let mut left = len;
    loop {
        let n = reader.read(&mut buf).map_err(|e| {
            TurbonnxError::Network(format!("{what}: {e} after {} of {len} bytes", len - left))
        })?;
        if n == 0 {
            break;
        }
        let n64 = n as u64;
        if n64 > left {
            return Err(TurbonnxError::Network(format!(
                "{what}: body longer than {len} bytes"
            )));
        }
        out.write_all(&buf[..n])?;
        left -= n64;
    }
    if left != 0 {
        return Err(TurbonnxError::Network(format!(
            "{what}: body ended after {} of {len} bytes",
            len - left
        )));
    }
    Ok(())
}

fn to_usize(n: u64) -> Result<usize> {
    usize::try_from(n)
        .map_err(|_| TurbonnxError::Model(format!("{n} bytes does not fit in memory")))
}

/// Percent-encodes everything but unreserved characters (and `/` when asked).
fn url_encode(s: &str, keep_slash: bool) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) || (keep_slash && b == b'/') {
            out.push(char::from(b));
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
}

/// Resolves a `Location` header: absolute, scheme-relative or root-relative.
fn resolve_location(current: &Uri, location: &str) -> Option<String> {
    if location.starts_with("https://") || location.starts_with("http://") {
        Some(location.to_string())
    } else if let Some(rest) = location.strip_prefix("//") {
        Some(format!("{}://{rest}", current.scheme_str()?))
    } else if location.starts_with('/') {
        Some(format!(
            "{}://{}{location}",
            current.scheme_str()?,
            current.authority()?
        ))
    } else {
        None
    }
}

/// A URL for error messages: signed CDN query strings are dropped.
fn without_query(url: &str) -> &str {
    url.split('?').next().unwrap_or(url)
}
