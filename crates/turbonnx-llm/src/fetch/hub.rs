//! The hub HTTP client: checked redirects, range requests and exact-length
//! body copies.

use std::fmt::Write as _;
use std::io::{Read, Write};
use std::time::{Duration, Instant};

use serde_json::Value;
use turbonnx_core::{Result, TurbonnxError};
use ureq::BodyReader;
use ureq::http::Uri;
use ureq::tls::TlsConfig;

use super::paths::check_remote_path;
use super::{COPY_BUF_LEN, RemoteFile};

const USER_AGENT: &str = concat!("turbonnx/", env!("CARGO_PKG_VERSION"));
const MAX_REDIRECTS: usize = 5;
/// Cap on any JSON document (listing, config, index) read into memory.
const MAX_JSON_LEN: u64 = 64 * 1024 * 1024;
/// Free space that must remain after a download, in GiB; `TURBONNX_MIN_FREE_GIB` overrides it.
const DEFAULT_MIN_FREE_GIB: u64 = 20;
/// A transfer averaging under this many bytes/s after [`DEFAULT_RATE_GRACE`]
/// is abandoned; its `.part` file resumes on the next run.
const DEFAULT_MIN_RATE: u64 = 64 * 1024;
const DEFAULT_RATE_GRACE: Duration = Duration::from_secs(60);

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
/// `HF_TOKEN` is sent to the base origin, including on same-origin redirect
/// hops, and only when that is `huggingface.co` itself or a loopback test
/// server; it is never sent to a different origin.
pub struct HubClient {
    agent: ureq::Agent,
    base: String,
    base_origin: Origin,
    token: Option<String>,
    pub(super) min_free_bytes: u64,
    min_rate: u64,
    rate_grace: Duration,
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

        let mut config = ureq::Agent::config_builder()
            .tls_config(tls_config()?)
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
            token: clean_token(std::env::var("HF_TOKEN").ok()),
            min_free_bytes: min_free_bytes(std::env::var("TURBONNX_MIN_FREE_GIB").ok().as_deref())?,
            min_rate: DEFAULT_MIN_RATE,
            rate_grace: DEFAULT_RATE_GRACE,
        })
    }

    /// Replaces the token read from `HF_TOKEN`.
    pub fn with_token(mut self, token: Option<String>) -> HubClient {
        self.token = token;
        self
    }

    /// Free space that must remain after a download (default 20 GiB, or
    /// `TURBONNX_MIN_FREE_GIB`).
    pub fn with_min_free_bytes(mut self, bytes: u64) -> HubClient {
        self.min_free_bytes = bytes;
        self
    }

    /// Abandon a transfer whose average rate is under `bytes_per_sec` once
    /// it has run for `grace` (default 64 KiB/s after 60 s).
    pub fn with_min_rate(mut self, bytes_per_sec: u64, grace: Duration) -> HubClient {
        self.min_rate = bytes_per_sec;
        self.rate_grace = grace;
        self
    }

    fn sends_token_to(&self, origin: &Origin) -> bool {
        *origin == self.base_origin
            && (self.base_origin.host == "huggingface.co" || self.base_origin.is_loopback_http())
    }

    fn redirect_allowed(&self, origin: &Origin) -> bool {
        origin.is_hub_https() || (self.base_origin.is_loopback_http() && origin.is_loopback_http())
    }

    pub(super) fn file_url(&self, repo: &str, revision: &str, path: &str) -> String {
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
                TurbonnxError::Network(format!(
                    "{what}: unsupported redirect {:?}",
                    without_query(location)
                ))
            })?;
        }
        Err(TurbonnxError::Network(format!(
            "{what}: more than {MAX_REDIRECTS} redirects"
        )))
    }

    /// A body reader for `url`. With `range = (start, end_inclusive, total)`
    /// the server must answer 206 with exactly that `Content-Range`; a 200
    /// would be the whole file, so it is an error.
    pub(super) fn open(
        &self,
        url: &str,
        range: Option<(u64, u64, u64)>,
    ) -> Result<BodyReader<'static>> {
        self.try_open(url, range)?.ok_or_else(|| {
            TurbonnxError::Network(format!(
                "{}: server ignored the Range request (HTTP 200)",
                without_query(url)
            ))
        })
    }

    /// Like [`HubClient::open`], but `Ok(None)` when the server answered a
    /// Range request with the whole file (HTTP 200).
    pub(super) fn try_open(
        &self,
        url: &str,
        range: Option<(u64, u64, u64)>,
    ) -> Result<Option<BodyReader<'static>>> {
        let header = range.map(|(a, b, _)| format!("bytes={a}-{b}"));
        let response = self.get(url, header.as_deref())?;
        let status = response.status().as_u16();
        let what = without_query(url);
        match (range, status) {
            (None, 200) => {}
            (Some(_), 200) => return Ok(None),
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
        Ok(Some(response.into_body().into_reader()))
    }

    /// Exactly `len` bytes of `url` starting at `start`, from a file of `total` bytes.
    pub(super) fn range_bytes(
        &self,
        url: &str,
        start: u64,
        len: u64,
        total: u64,
    ) -> Result<Vec<u8>> {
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
        self.copy_exact(&mut reader, &mut buf, len, url)?;
        Ok(buf)
    }

    /// A whole small file (at most [`MAX_JSON_LEN`]) of known size.
    pub(super) fn small_file(&self, url: &str, size: u64) -> Result<Vec<u8>> {
        if size > MAX_JSON_LEN {
            return Err(TurbonnxError::Model(format!(
                "{}: {size} bytes is too large",
                without_query(url)
            )));
        }
        let mut reader = self.open(url, None)?;
        let mut buf = Vec::with_capacity(to_usize(size)?);
        self.copy_exact(&mut reader, &mut buf, size, url)?;
        Ok(buf)
    }

    pub(super) fn list_files(&self, repo: &str, revision: &str) -> Result<Vec<RemoteFile>> {
        let url = format!(
            "{}/api/models/{repo}/revision/{}?blobs=true",
            self.base,
            url_encode(revision, false)
        );
        let mut body = Vec::new();
        let mut reader = self.open(&url, None)?.take(MAX_JSON_LEN + 1);
        self.copy(&mut reader, &mut body, MAX_JSON_LEN + 1, false, &url)?;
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

    /// Copies exactly `len` bytes; a short or long body, or one arriving
    /// slower than the minimum rate after the grace period, is a network
    /// error. Bytes already written stay written, so a `.part` resumes.
    pub(super) fn copy_exact(
        &self,
        reader: &mut impl Read,
        out: &mut impl Write,
        len: u64,
        url: &str,
    ) -> Result<()> {
        self.copy(reader, out, len, true, url)
    }

    /// Copies at most `len` bytes (exactly `len` when `exact`) under the minimum rate.
    fn copy(
        &self,
        reader: &mut impl Read,
        out: &mut impl Write,
        len: u64,
        exact: bool,
        url: &str,
    ) -> Result<()> {
        let what = without_query(url);
        let started = Instant::now();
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
            let elapsed = started.elapsed();
            let done = len - left;
            if elapsed >= self.rate_grace
                && u128::from(done) * 1000 < u128::from(self.min_rate) * elapsed.as_millis()
            {
                return Err(TurbonnxError::Network(format!(
                    "{what}: too slow: {done} of {len} bytes in {elapsed:.0?}, under {} bytes/s; run again to resume",
                    self.min_rate
                )));
            }
        }
        if exact && left != 0 {
            return Err(TurbonnxError::Network(format!(
                "{what}: body ended after {} of {len} bytes",
                len - left
            )));
        }
        Ok(())
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
fn tls_config() -> Result<TlsConfig> {
    use std::sync::Arc;
    use ureq::tls::{RootCerts, TlsProvider};

    // graviola asserts these CPU features on first use; check them here so
    // an older CPU gets an error instead of a panic.
    #[cfg(target_arch = "aarch64")]
    let cpu_ok = std::arch::is_aarch64_feature_detected!("neon")
        && std::arch::is_aarch64_feature_detected!("aes")
        && std::arch::is_aarch64_feature_detected!("pmull")
        && std::arch::is_aarch64_feature_detected!("sha2");
    #[cfg(target_arch = "x86_64")]
    let cpu_ok = std::arch::is_x86_feature_detected!("aes")
        && std::arch::is_x86_feature_detected!("pclmulqdq")
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("adx")
        && std::arch::is_x86_feature_detected!("avx")
        && std::arch::is_x86_feature_detected!("avx2");
    if !cpu_ok {
        return Err(TurbonnxError::Network(
            "fetch is not supported on this CPU: its TLS needs AES, carry-less multiply and SHA2 or AVX2 support".to_string(),
        ));
    }
    Ok(TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .root_certs(RootCerts::WebPki)
        .unversioned_rustls_crypto_provider(Arc::new(rustls_graviola::default_provider()))
        .build())
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn tls_config() -> Result<TlsConfig> {
    Err(TurbonnxError::Network(
        "fetch is not supported on this CPU architecture".to_string(),
    ))
}

/// `HF_TOKEN` without the surrounding whitespace a pasted token often carries.
fn clean_token(token: Option<String>) -> Option<String> {
    token
        .map(|t| t.trim().to_string())
        .filter(|t| !t.is_empty())
}

/// Bytes that must stay free: `TURBONNX_MIN_FREE_GIB` when set, else 20 GiB.
fn min_free_bytes(gib: Option<&str>) -> Result<u64> {
    let Some(gib) = gib else {
        return Ok(DEFAULT_MIN_FREE_GIB << 30);
    };
    gib.trim()
        .parse::<u64>()
        .ok()
        .and_then(|g| g.checked_mul(1 << 30))
        .ok_or_else(|| {
            TurbonnxError::Model(format!(
                "TURBONNX_MIN_FREE_GIB must be a whole number of GiB, not {gib:?}"
            ))
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_token_is_trimmed() {
        assert_eq!(clean_token(Some(" hf_x\r\n".into())), Some("hf_x".into()));
        assert_eq!(clean_token(Some(" \n".into())), None);
    }

    #[test]
    fn the_free_space_floor_can_be_set_in_gib() {
        assert_eq!(min_free_bytes(None).unwrap(), 20 << 30);
        assert_eq!(min_free_bytes(Some(" 0 ")).unwrap(), 0);
        assert_eq!(min_free_bytes(Some("3")).unwrap(), 3 << 30);
        assert!(min_free_bytes(Some("1.5")).is_err());
    }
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
