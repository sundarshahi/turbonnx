use std::borrow::Cow;
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use safetensors::{Dtype, SafeTensors, View};
use sha2::{Digest, Sha256};
use turbonnx_core::TurbonnxError;
use turbonnx_llm::fetch::{FetchSelect, HubClient, fetch};

mod common;

const REPO: &str = "acme/tiny";

// ---------------------------------------------------------------- fixtures

struct Fixture {
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for Fixture {
    fn dtype(&self) -> Dtype {
        Dtype::F32
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn tensor(seed: f32, len: usize) -> Fixture {
    let data = (0..len)
        .flat_map(|i| (seed + i as f32).to_le_bytes())
        .collect();
    Fixture {
        shape: vec![len],
        data,
    }
}

fn safetensors_bytes(names: &[(&str, f32, usize)]) -> Vec<u8> {
    let tensors: Vec<(String, Fixture)> = names
        .iter()
        .map(|(name, seed, len)| (name.to_string(), tensor(*seed, *len)))
        .collect();
    safetensors::serialize(tensors, None).unwrap()
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// A safetensors file with a hand-written header, for headers the
/// serializer would never produce.
fn raw_safetensors(header: &str, data_len: usize) -> Vec<u8> {
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out.extend(std::iter::repeat_n(0u8, data_len));
    out
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "turbonnx-fetch-test-{tag}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn names_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|name| !name.starts_with(".turbonnx-fetch."))
        .collect();
    names.sort();
    names
}

// ------------------------------------------------------------- test server

#[derive(Clone, Debug)]
struct Req {
    path: String,
    headers: Vec<(String, String)>,
}

impl Req {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }
}

struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    /// Send only this many body bytes, then drop the connection.
    cut_at: Option<usize>,
    /// Send the body this many bytes at a time, pausing between chunks.
    trickle: Option<(usize, Duration)>,
}

impl Reply {
    fn new(status: u16, body: Vec<u8>) -> Reply {
        Reply {
            status,
            headers: Vec::new(),
            body,
            cut_at: None,
            trickle: None,
        }
    }

    fn redirect(location: &str) -> Reply {
        let mut r = Reply::new(302, Vec::new());
        r.headers.push(("Location".into(), location.into()));
        r
    }
}

struct Server {
    url: String,
    log: Arc<Mutex<Vec<Req>>>,
}

impl Server {
    fn start(handler: impl Fn(&Req) -> Reply + Send + 'static) -> Server {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let log = Arc::new(Mutex::new(Vec::new()));
        let thread_log = log.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(stream) = stream else { continue };
                let Some(req) = read_request(&stream) else {
                    continue;
                };
                thread_log.lock().unwrap().push(req.clone());
                write_reply(stream, handler(&req));
            }
        });
        Server { url, log }
    }

    fn requests(&self) -> Vec<Req> {
        self.log.lock().unwrap().clone()
    }

    fn paths(&self) -> Vec<String> {
        self.requests().into_iter().map(|r| r.path).collect()
    }
}

fn read_request(stream: &TcpStream) -> Option<Req> {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line).ok()?;
    let path = line.split_whitespace().nth(1)?.to_string();
    let mut headers = Vec::new();
    loop {
        let mut h = String::new();
        reader.read_line(&mut h).ok()?;
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        let (k, v) = h.split_once(':')?;
        headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
    }
    Some(Req { path, headers })
}

fn write_reply(mut stream: TcpStream, reply: Reply) {
    let mut head = format!(
        "HTTP/1.1 {} X\r\nContent-Length: {}\r\nConnection: close\r\n",
        reply.status,
        reply.body.len()
    );
    for (k, v) in &reply.headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");
    let body = match reply.cut_at {
        Some(n) => &reply.body[..n],
        None => &reply.body[..],
    };
    let _ = stream.write_all(head.as_bytes());
    match reply.trickle {
        Some((chunk, pause)) => {
            for part in body.chunks(chunk) {
                if stream.write_all(part).and_then(|_| stream.flush()).is_err() {
                    break;
                }
                std::thread::sleep(pause);
            }
        }
        None => {
            let _ = stream.write_all(body);
        }
    }
    let _ = stream.flush();
    let _ = stream.shutdown(std::net::Shutdown::Both);
}

/// What a fake hub serves and how it misbehaves.
#[derive(Clone, Default)]
struct HubOpts {
    /// Answer `Range` requests with 200 and the whole file.
    ignore_range: bool,
    /// Drop this file's first full download halfway through.
    cut_first: Option<String>,
    /// Drop every full download of `cut_first`, not just the first.
    cut_every: bool,
    /// Send this file's first full download slowly.
    trickle_first: Option<String>,
    /// Advertise a wrong sha256 for every LFS file.
    bad_sha: bool,
    /// Listed with this size, but never served.
    listed_only: Vec<String>,
    /// Answer every range with the file's first bytes, labelled as such.
    ranges_from_start: bool,
    /// Send the file listing slowly.
    trickle_listing: bool,
}

fn hub(files: Vec<(&str, Vec<u8>)>, opts: HubOpts) -> impl Fn(&Req) -> Reply + Send + 'static {
    let files: BTreeMap<String, Vec<u8>> =
        files.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    let cut_done = Mutex::new(false);
    let trickle_done = Mutex::new(false);
    move |req: &Req| {
        if req.path == format!("/api/models/{REPO}/revision/main?blobs=true") {
            let mut siblings: Vec<serde_json::Value> = files
                .iter()
                .map(|(name, bytes)| {
                    let mut entry = serde_json::json!({"rfilename": name, "size": bytes.len()});
                    if name.ends_with(".safetensors") {
                        let sha = if opts.bad_sha {
                            sha256_hex(b"something else")
                        } else {
                            sha256_hex(bytes)
                        };
                        entry["lfs"] =
                            serde_json::json!({"sha256": sha, "size": bytes.len(), "pointerSize": 134});
                    }
                    entry
                })
                .collect();
            for name in &opts.listed_only {
                siblings.push(serde_json::json!({"rfilename": name, "size": 10}));
            }
            let body = serde_json::json!({"id": REPO, "siblings": siblings});
            let mut r = Reply::new(200, body.to_string().into_bytes());
            if opts.trickle_listing {
                r.trickle = Some((32, Duration::from_millis(20)));
            }
            return r;
        }
        let prefix = format!("/{REPO}/resolve/main/");
        let Some(name) = req.path.strip_prefix(&prefix) else {
            return Reply::new(404, Vec::new());
        };
        let Some(bytes) = files.get(name) else {
            return Reply::new(404, Vec::new());
        };
        let total = bytes.len();
        if let (Some(range), false) = (req.header("range"), opts.ignore_range) {
            let spec = range.strip_prefix("bytes=").unwrap();
            let (a, b) = spec.split_once('-').unwrap();
            let mut a: usize = a.parse().unwrap();
            let mut b: usize = if b.is_empty() {
                total - 1
            } else {
                b.parse::<usize>().unwrap().min(total - 1)
            };
            if opts.ranges_from_start {
                (a, b) = (0, b - a);
            }
            let mut r = Reply::new(206, bytes[a..=b].to_vec());
            r.headers
                .push(("Content-Range".into(), format!("bytes {a}-{b}/{total}")));
            return r;
        }
        let mut r = Reply::new(200, bytes.clone());
        if opts.cut_first.as_deref() == Some(name) {
            let mut done = cut_done.lock().unwrap();
            if !*done || opts.cut_every {
                *done = true;
                r.cut_at = Some(total / 2);
            }
        }
        if opts.trickle_first.as_deref() == Some(name) {
            let mut done = trickle_done.lock().unwrap();
            if !*done {
                *done = true;
                r.trickle = Some((1024, Duration::from_millis(10)));
            }
        }
        r
    }
}

fn client(url: &str) -> HubClient {
    HubClient::new(url)
        .unwrap()
        .with_token(None)
        .with_min_free_bytes(0)
}

fn qwen_like_config(layers: usize) -> Vec<u8> {
    let layer_types: Vec<&str> = (0..layers).map(|_| "full_attention").collect();
    serde_json::json!({
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 4,
        "num_hidden_layers": layers,
        "layer_types": layer_types,
        "mlp_only_layers": [0, 2],
        "eos_token_id": [1, 2],
    })
    .to_string()
    .into_bytes()
}

fn three_layer_shards() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let shard1 = safetensors_bytes(&[
        ("model.embed_tokens.weight", 100.0, 8),
        ("model.layers.0.w", 0.0, 4),
    ]);
    let shard2 = safetensors_bytes(&[
        ("model.layers.1.w", 10.0, 4),
        ("model.layers.2.w", 20.0, 4),
        ("model.norm.weight", 30.0, 4),
    ]);
    let index = serde_json::json!({
        "metadata": {"total_size": 96},
        "weight_map": {
            "model.embed_tokens.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.w": "model-00001-of-00002.safetensors",
            "model.layers.1.w": "model-00002-of-00002.safetensors",
            "model.layers.2.w": "model-00002-of-00002.safetensors",
            "model.norm.weight": "model-00002-of-00002.safetensors",
        }
    })
    .to_string()
    .into_bytes();
    (shard1, shard2, index)
}

fn sharded_repo() -> Vec<(&'static str, Vec<u8>)> {
    let (shard1, shard2, index) = three_layer_shards();
    vec![
        ("config.json", qwen_like_config(3)),
        ("tokenizer.json", b"{\"model\":{}}".to_vec()),
        ("model-00001-of-00002.safetensors", shard1),
        ("model-00002-of-00002.safetensors", shard2),
        ("model.safetensors.index.json", index),
    ]
}

// ------------------------------------------------------------------ slices

#[test]
fn slice_keeps_only_first_n_layers_and_globals() {
    let (shard1, shard2, _) = three_layer_shards();
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = TempDir::new("slice");

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..2),
        &client(&server.url),
    )
    .unwrap();

    let bytes = std::fs::read(out.path().join("model.safetensors")).unwrap();
    let sliced = SafeTensors::deserialize(&bytes).unwrap();
    let mut names = sliced.names();
    names.sort();
    assert_eq!(
        names,
        vec![
            "model.embed_tokens.weight",
            "model.layers.0.w",
            "model.layers.1.w",
            "model.norm.weight"
        ]
    );
    let src1 = SafeTensors::deserialize(&shard1).unwrap();
    let src2 = SafeTensors::deserialize(&shard2).unwrap();
    for name in ["model.embed_tokens.weight", "model.layers.0.w"] {
        assert_eq!(
            sliced.tensor(name).unwrap().data(),
            src1.tensor(name).unwrap().data()
        );
    }
    for name in ["model.layers.1.w", "model.norm.weight"] {
        assert_eq!(
            sliced.tensor(name).unwrap().data(),
            src2.tensor(name).unwrap().data()
        );
    }
    assert!(turbonnx_llm::Weights::open(out.path()).is_ok());
    assert_eq!(
        names_in(out.path()),
        vec!["config.json", "model.safetensors", "tokenizer.json"]
    );
    assert!(
        !server
            .requests()
            .iter()
            .any(|r| r.header("range").is_none() && r.path.ends_with(".safetensors")),
        "a slice must never download a whole shard"
    );
}

#[test]
fn slice_of_a_single_file_keeps_globals_and_first_layer() {
    let model = safetensors_bytes(&[
        ("model.embed_tokens.weight", 100.0, 8),
        ("model.layers.0.w", 0.0, 4),
        ("model.layers.1.w", 10.0, 4),
        ("model.layers.2.w", 20.0, 4),
    ]);
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(3)),
            ("model.safetensors", model),
        ],
        HubOpts::default(),
    ));
    let out = TempDir::new("slice-single");

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..1),
        &client(&server.url),
    )
    .unwrap();

    let weights = turbonnx_llm::Weights::open(out.path()).unwrap();
    assert_eq!(
        weights.names(),
        vec!["model.embed_tokens.weight", "model.layers.0.w"]
    );
}

#[test]
fn slice_rewrites_config_layers() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = TempDir::new("slice-config");

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..2),
        &client(&server.url),
    )
    .unwrap();

    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.path().join("config.json")).unwrap()).unwrap();
    assert_eq!(config["num_hidden_layers"], 2);
    assert_eq!(
        config["layer_types"],
        serde_json::json!(["full_attention", "full_attention"])
    );
    assert_eq!(config["mlp_only_layers"], serde_json::json!([0]));
    assert_eq!(config["eos_token_id"], serde_json::json!([1, 2]));
}

/// Only per-layer keys are cut: eos_token_id is as long as the layer count here and stays.
#[test]
fn slice_keeps_lists_that_only_happen_to_be_layer_long() {
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(2)),
            (
                "model.safetensors",
                safetensors_bytes(&[("model.layers.0.w", 0.0, 4), ("model.layers.1.w", 1.0, 4)]),
            ),
        ],
        HubOpts::default(),
    ));
    let out = TempDir::new("slice-eos");
    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..1),
        &client(&server.url),
    )
    .unwrap();
    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.path().join("config.json")).unwrap()).unwrap();
    assert_eq!(config["eos_token_id"], serde_json::json!([1, 2]));
    assert_eq!(config["layer_types"], serde_json::json!(["full_attention"]));
}

#[test]
fn slice_rewrites_nested_text_config() {
    let config = serde_json::json!({
        "architectures": ["Gemma4ForConditionalGeneration"],
        "text_config": {
            "num_hidden_layers": 6,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "sliding_attention", "full_attention"],
            "hidden_size": 4,
        },
        "vision_config": {"hidden_size": 8, "patch_size": [14, 14]},
    });
    let model = safetensors_bytes(&[
        ("model.language_model.embed_tokens.weight", 1.0, 4),
        ("model.language_model.layers.0.w", 2.0, 4),
        ("model.language_model.layers.1.w", 3.0, 4),
        ("model.language_model.layers.5.w", 4.0, 4),
    ]);
    let server = Server::start(hub(
        vec![
            ("config.json", config.to_string().into_bytes()),
            ("model.safetensors", model),
        ],
        HubOpts::default(),
    ));
    let out = TempDir::new("slice-nested");

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..2),
        &client(&server.url),
    )
    .unwrap();

    let got: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.path().join("config.json")).unwrap()).unwrap();
    assert_eq!(got["text_config"]["num_hidden_layers"], 2);
    assert_eq!(
        got["text_config"]["layer_types"],
        serde_json::json!(["sliding_attention", "sliding_attention"])
    );
    assert_eq!(
        got["vision_config"]["patch_size"],
        serde_json::json!([14, 14])
    );
    let weights = turbonnx_llm::Weights::open(out.path()).unwrap();
    assert_eq!(
        weights.names(),
        vec![
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.w",
            "model.language_model.layers.1.w"
        ]
    );
}

#[test]
fn slice_leaves_smaller_sub_models_whole() {
    let config = serde_json::json!({
        "text_config": {
            "num_hidden_layers": 6,
            "layer_types": ["a", "b", "c", "d", "e", "f"],
        },
        "vision_config": {"num_hidden_layers": 2, "layer_scales": [1.0, 2.0]},
    });
    let model = safetensors_bytes(&[
        ("model.language_model.layers.3.w", 1.0, 4),
        ("model.language_model.layers.4.w", 2.0, 4),
        ("model.vision_tower.layers.0.w", 3.0, 4),
        ("model.vision_tower.layers.1.w", 4.0, 4),
    ]);
    let server = Server::start(hub(
        vec![
            ("config.json", config.to_string().into_bytes()),
            ("model.safetensors", model),
        ],
        HubOpts::default(),
    ));
    let out = TempDir::new("slice-sub-models");

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..4),
        &client(&server.url),
    )
    .unwrap();

    let got: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.path().join("config.json")).unwrap()).unwrap();
    assert_eq!(got["text_config"]["num_hidden_layers"], 4);
    assert_eq!(
        got["text_config"]["layer_types"],
        serde_json::json!(["a", "b", "c", "d"])
    );
    assert_eq!(got["vision_config"], config["vision_config"]);
    let weights = turbonnx_llm::Weights::open(out.path()).unwrap();
    assert_eq!(
        weights.names(),
        vec![
            "model.language_model.layers.3.w",
            "model.vision_tower.layers.0.w",
            "model.vision_tower.layers.1.w"
        ]
    );
}

#[test]
fn slice_that_drops_nothing_is_unsupported() {
    let model = safetensors_bytes(&[
        ("model.embed_tokens.weight", 1.0, 4),
        ("model.blocks.0.w", 2.0, 4),
        ("model.blocks.1.w", 3.0, 4),
    ]);
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(2)),
            ("model.safetensors", model),
        ],
        HubOpts::default(),
    ));
    let out = TempDir::new("slice-no-op");

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..1),
        &client(&server.url),
    )
    .unwrap_err();

    assert!(
        matches!(&err, TurbonnxError::Unsupported(m) if m == "unsupported: layer naming for slicing in config"),
        "{err:?}"
    );
    assert!(!out.path().join("model.safetensors").exists());
}

#[test]
fn slice_of_all_layers_keeps_everything() {
    let model = safetensors_bytes(&[
        ("model.embed_tokens.weight", 1.0, 4),
        ("model.blocks.0.w", 2.0, 4),
    ]);
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            ("model.safetensors", model),
        ],
        HubOpts::default(),
    ));
    let out = TempDir::new("slice-all");

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..1),
        &client(&server.url),
    )
    .unwrap();

    let weights = turbonnx_llm::Weights::open(out.path()).unwrap();
    assert_eq!(weights.names().len(), 2);
}

#[test]
fn slice_refuses_bad_layer_ranges() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = TempDir::new("slice-range");
    for layers in [1..2, 0..0, 0..4] {
        let err = fetch(
            REPO,
            "main",
            out.path(),
            FetchSelect::Layers(layers.clone()),
            &client(&server.url),
        )
        .unwrap_err();
        assert!(
            matches!(err, TurbonnxError::Model(_)),
            "{layers:?}: {err:?}"
        );
    }
    assert!(!out.path().join("model.safetensors").exists());
}

#[test]
fn server_ignoring_range_is_error() {
    let server = Server::start(hub(
        sharded_repo(),
        HubOpts {
            ignore_range: true,
            ..HubOpts::default()
        },
    ));
    let out = TempDir::new("ignore-range");

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..2),
        &client(&server.url),
    )
    .unwrap_err();

    assert!(
        matches!(&err, TurbonnxError::Network(m) if m.contains("ignored the Range")),
        "{err:?}"
    );
    assert!(!out.path().join("model.safetensors").exists());
}

#[test]
fn wrong_content_range_is_error() {
    let server = Server::start(hub(
        sharded_repo(),
        HubOpts {
            ranges_from_start: true,
            ..HubOpts::default()
        },
    ));
    let out = TempDir::new("content-range");

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..2),
        &client(&server.url),
    )
    .unwrap_err();

    assert!(
        matches!(&err, TurbonnxError::Network(m) if m.contains("Content-Range")),
        "{err:?}"
    );
    assert!(!out.path().join("model.safetensors").exists());
}

#[test]
fn slice_refuses_oversized_header_before_fetching_it() {
    const LISTED: u64 = 300 * 1024 * 1024;
    let prefix = (200u64 * 1024 * 1024).to_le_bytes().to_vec();
    let server = Server::start(move |req: &Req| {
        if req.path.starts_with("/api/") {
            let body = serde_json::json!({"siblings": [
                {"rfilename": "config.json", "size": qwen_like_config(1).len()},
                {"rfilename": "model.safetensors", "size": LISTED},
            ]});
            return Reply::new(200, body.to_string().into_bytes());
        }
        if req.path.ends_with("config.json") {
            return Reply::new(200, qwen_like_config(1));
        }
        if req.header("range") == Some("bytes=0-7") {
            let mut r = Reply::new(206, prefix.clone());
            r.headers
                .push(("Content-Range".into(), format!("bytes 0-7/{LISTED}")));
            return r;
        }
        Reply::new(500, Vec::new())
    });
    let out = TempDir::new("huge-header");

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..1),
        &client(&server.url),
    )
    .unwrap_err();

    assert!(matches!(err, TurbonnxError::Model(_)), "{err:?}");
    let ranges: Vec<String> = server
        .requests()
        .iter()
        .filter_map(|r| r.header("range").map(str::to_string))
        .collect();
    assert_eq!(ranges, vec!["bytes=0-7"]);
}

#[test]
fn slice_refuses_sizes_that_overflow() {
    const LISTED: u64 = 1 << 63;
    let shard = |tensor: &str| {
        let header = format!(
            r#"{{"{tensor}":{{"dtype":"U8","shape":[1],"data_offsets":[0,{}]}}}}"#,
            LISTED - 8 - 128
        );
        let mut header = header.into_bytes();
        header.resize(128, b' ');
        let mut bytes = 128u64.to_le_bytes().to_vec();
        bytes.extend_from_slice(&header);
        bytes
    };
    let shards = [shard("a.w"), shard("b.w"), shard("c.w")];
    let server = Server::start(move |req: &Req| {
        if req.path.starts_with("/api/") {
            let body = serde_json::json!({"siblings": [
                {"rfilename": "config.json", "size": qwen_like_config(1).len()},
                {"rfilename": "a.safetensors", "size": LISTED},
                {"rfilename": "b.safetensors", "size": LISTED},
                {"rfilename": "c.safetensors", "size": LISTED},
            ]});
            return Reply::new(200, body.to_string().into_bytes());
        }
        if req.path.ends_with("config.json") {
            return Reply::new(200, qwen_like_config(1));
        }
        let which = ["a", "b", "c"]
            .iter()
            .position(|s| req.path.ends_with(&format!("{s}.safetensors")))
            .unwrap_or(0);
        let bytes = &shards[which];
        match req.header("range") {
            Some("bytes=0-7") | Some("bytes=8-135") => {
                let (a, b) = if req.header("range") == Some("bytes=0-7") {
                    (0, 7)
                } else {
                    (8, 135)
                };
                let mut r = Reply::new(206, bytes[a..=b].to_vec());
                r.headers
                    .push(("Content-Range".into(), format!("bytes {a}-{b}/{LISTED}")));
                r
            }
            _ => Reply::new(500, Vec::new()),
        }
    });
    let out = TempDir::new("overflow");

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..1),
        &client(&server.url),
    )
    .unwrap_err();

    assert!(matches!(err, TurbonnxError::Model(_)), "{err:?}");
}

#[test]
fn slice_refuses_bad_shard_headers() {
    let past_end = raw_safetensors(
        r#"{"a.w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
        8,
    );
    let overlapping = raw_safetensors(
        r#"{"a.w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},"b.w":{"dtype":"F32","shape":[4],"data_offsets":[8,24]}}"#,
        24,
    );
    let backwards = raw_safetensors(
        r#"{"a.w":{"dtype":"F32","shape":[0],"data_offsets":[8,0]}}"#,
        8,
    );
    let negative_offset = raw_safetensors(
        r#"{"a.w":{"dtype":"F32","shape":[4],"data_offsets":[0,-1,16]}}"#,
        16,
    );
    let string_offset = raw_safetensors(
        r#"{"a.w":{"dtype":"F32","shape":[4],"data_offsets":[0,"x",16]}}"#,
        16,
    );
    let float_offset = raw_safetensors(
        r#"{"a.w":{"dtype":"F32","shape":[4],"data_offsets":[0,16,1.5]}}"#,
        16,
    );
    for (label, model) in [
        ("offsets past the end", past_end),
        ("overlapping", overlapping),
        ("backwards", backwards),
        ("three offsets, one negative", negative_offset),
        ("three offsets, one a string", string_offset),
        ("three offsets, one a float", float_offset),
    ] {
        let server = Server::start(hub(
            vec![
                ("config.json", qwen_like_config(3)),
                ("model.safetensors", model),
            ],
            HubOpts::default(),
        ));
        let out = TempDir::new("bad-header");
        let err = fetch(
            REPO,
            "main",
            out.path(),
            FetchSelect::Layers(0..1),
            &client(&server.url),
        )
        .unwrap_err();
        assert!(matches!(err, TurbonnxError::Model(_)), "{label}: {err:?}");
        assert!(!out.path().join("model.safetensors").exists(), "{label}");
    }
}

#[test]
fn slice_short_range_is_error() {
    let model = safetensors_bytes(&[("model.layers.0.w", 0.0, 64)]);
    let total = model.len();
    let served = model.clone();
    let server = Server::start(move |req: &Req| {
        if req.path.starts_with("/api/") {
            let body = serde_json::json!({"siblings": [
                {"rfilename": "config.json", "size": qwen_like_config(1).len()},
                {"rfilename": "model.safetensors", "size": total},
            ]});
            return Reply::new(200, body.to_string().into_bytes());
        }
        if req.path.ends_with("config.json") {
            return Reply::new(200, qwen_like_config(1));
        }
        let range = req.header("range").unwrap().strip_prefix("bytes=").unwrap();
        let (a, b) = range.split_once('-').unwrap();
        let (a, b): (usize, usize) = (a.parse().unwrap(), b.parse().unwrap());
        let mut r = Reply::new(206, served[a..=b].to_vec());
        r.headers
            .push(("Content-Range".into(), format!("bytes {a}-{b}/{total}")));
        if b - a > 100 {
            r.cut_at = Some(10);
        }
        r
    });
    let out = TempDir::new("short-range");

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..1),
        &client(&server.url),
    )
    .unwrap_err();

    assert!(matches!(err, TurbonnxError::Network(_)), "{err:?}");
    assert!(!out.path().join("model.safetensors").exists());
}

// ------------------------------------------------------------- full fetch

#[test]
fn full_fetch_downloads_only_wanted_files() {
    let model = safetensors_bytes(&[("model.layers.0.w", 0.0, 4)]);
    let files = vec![
        ("config.json", qwen_like_config(1)),
        ("generation_config.json", b"{}".to_vec()),
        ("tokenizer.json", b"{}".to_vec()),
        ("tokenizer_config.json", b"{}".to_vec()),
        ("special_tokens_map.json", b"{}".to_vec()),
        ("chat_template.jinja", b"{{ x }}".to_vec()),
        ("model.safetensors", model.clone()),
        ("pytorch_model.bin", b"pickle".to_vec()),
        ("model.pt", b"pickle".to_vec()),
        ("consolidated.00.pth", b"pickle".to_vec()),
        ("metal/model.bin", b"metal".to_vec()),
        ("original/consolidated.safetensors", model.clone()),
        ("onnx/model.onnx", b"onnx".to_vec()),
        ("README.md", b"# readme".to_vec()),
    ];
    let server = Server::start(hub(files, HubOpts::default()));
    let out = TempDir::new("full");

    let summary = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap();

    assert_eq!(
        names_in(out.path()),
        vec![
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
        ]
    );
    assert_eq!(
        std::fs::read(out.path().join("model.safetensors")).unwrap(),
        model
    );
    assert_eq!(summary.files.len(), 7);
    for path in server.paths() {
        assert!(
            !path.contains(".bin")
                && !path.contains(".pt")
                && !path.contains("original/")
                && !path.contains("onnx/")
                && !path.contains("README"),
            "fetched {path}"
        );
    }
}

#[test]
fn full_fetch_of_a_sharded_repo_opens_as_weights() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = TempDir::new("full-sharded");

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap();

    let weights = turbonnx_llm::Weights::open(out.path()).unwrap();
    assert_eq!(weights.names().len(), 5);
}

/// A fetch records each weight file's device, inode and ctime after moving it into place, so
/// the model fingerprint takes the recorded sha256s instead of hashing the weights again.
#[cfg(unix)]
#[test]
fn a_fetch_records_the_stamps_the_model_fingerprint_trusts() {
    use std::os::unix::fs::MetadataExt;
    use turbonnx_llm::ModelFingerprint;
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = TempDir::new("full-stamps");
    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap();
    let manifest = out.path().join(".turbonnx-fetch.json");
    let mut rec: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
    let mut weights = 0;
    for (name, entry) in rec["files"].as_object().unwrap() {
        if !name.ends_with(".safetensors") {
            continue;
        }
        weights += 1;
        let meta = std::fs::metadata(out.path().join(name)).unwrap();
        assert_eq!(entry["ino"], meta.ino(), "{name}");
        assert_eq!(entry["dev"], meta.dev(), "{name}");
        let ctime = serde_json::json!([meta.ctime(), meta.ctime_nsec()]);
        assert_eq!(entry["ctime"], ctime, "{name}");
    }
    assert!(weights >= 2, "{rec}");
    let recorded = ModelFingerprint::of_dir(out.path()).unwrap();
    for entry in rec["files"].as_object_mut().unwrap().values_mut() {
        entry["sha256"] = "0".repeat(64).into();
    }
    std::fs::write(&manifest, rec.to_string()).unwrap();
    assert_ne!(ModelFingerprint::of_dir(out.path()).unwrap(), recorded);
}

#[test]
fn pickle_only_repo_is_refused() {
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            ("pytorch_model.bin", b"pickle".to_vec()),
        ],
        HubOpts::default(),
    ));
    let out = TempDir::new("pickle");

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap_err();

    assert!(
        matches!(&err, TurbonnxError::Model(m) if m == "pickle checkpoints are not supported"),
        "{err:?}"
    );
    assert!(!server.paths().iter().any(|p| p.ends_with(".bin")));
}

#[test]
fn no_weights_fetches_only_config_and_tokenizer() {
    let mut files = sharded_repo();
    files.push(("metal/model.bin", b"metal".to_vec()));
    let server = Server::start(hub(files, HubOpts::default()));
    let out = TempDir::new("no-weights");

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client(&server.url),
    )
    .unwrap();

    assert_eq!(names_in(out.path()), vec!["config.json", "tokenizer.json"]);
    assert!(!server.paths().iter().any(|p| p.contains("safetensors")));
}

#[test]
fn refetch_skips_verified_files() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = TempDir::new("refetch");
    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client(&server.url),
    )
    .unwrap();
    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap();
    let before = server.paths().len();

    let summary = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap();

    let new_paths = &server.paths()[before..];
    assert!(
        new_paths.iter().all(|p| !p.ends_with(".safetensors")),
        "re-downloaded: {new_paths:?}"
    );
    let small: usize = sharded_repo()
        .iter()
        .filter(|(name, _)| !name.ends_with(".safetensors"))
        .map(|(_, bytes)| bytes.len())
        .sum();
    assert_eq!(summary.downloaded_bytes, small as u64);
}

/// A file without a sha256 is downloaded again, so an upstream edit that keeps its size is
/// not missed.
#[test]
fn refetch_replaces_a_same_size_file_without_sha() {
    let gen_a = br#"{"eos_token_id":[1,2],"temperature":0.6}"#.to_vec();
    let gen_b = br#"{"eos_token_id":[1,3],"temperature":0.7}"#.to_vec();
    assert_eq!(gen_a.len(), gen_b.len());
    let out = TempDir::new("same-size");
    for generation in [gen_a, gen_b.clone()] {
        let server = Server::start(hub(
            vec![
                ("config.json", qwen_like_config(1)),
                ("generation_config.json", generation),
            ],
            HubOpts::default(),
        ));
        fetch(
            REPO,
            "main",
            out.path(),
            FetchSelect::NoWeights,
            &client(&server.url),
        )
        .unwrap();
    }
    assert_eq!(
        std::fs::read(out.path().join("generation_config.json")).unwrap(),
        gen_b
    );
}

/// A full fetch into a directory holding another model's shards leaves only the new model.
#[test]
fn refetch_of_another_model_removes_the_old_weights() {
    let out = TempDir::new("other-model");
    let sharded = Server::start(hub(sharded_repo(), HubOpts::default()));
    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&sharded.url),
    )
    .unwrap();
    let single = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            (
                "model.safetensors",
                safetensors_bytes(&[("model.layers.0.w", 900.0, 4)]),
            ),
        ],
        HubOpts::default(),
    ));
    std::fs::write(out.path().join("notes.txt"), "mine").unwrap();

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&single.url),
    )
    .unwrap();

    assert_eq!(
        names_in(out.path()),
        vec!["config.json", "model.safetensors", "notes.txt"]
    );
    let w = turbonnx_llm::Weights::open(out.path()).unwrap();
    let t = w.get("model.layers.0.w").unwrap().to_f32_vec().unwrap();
    assert_eq!(t, vec![900.0, 901.0, 902.0, 903.0]);
}

/// A slice into a full fetch's directory drops the shards and index it must not sit beside;
/// a no-weights fetch keeps the weights its listing names and drops the rest.
#[test]
fn slices_and_no_weight_fetches_remove_files_their_listing_does_not_give() {
    let out = TempDir::new("slice-over-full");
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap();

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client(&server.url),
    )
    .unwrap();
    assert_eq!(
        names_in(out.path()),
        vec![
            "config.json",
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
            "model.safetensors.index.json",
            "tokenizer.json"
        ]
    );

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..1),
        &client(&server.url),
    )
    .unwrap();
    assert_eq!(
        names_in(out.path()),
        vec!["config.json", "model.safetensors", "tokenizer.json"]
    );
}

/// The reviewer's repro: a user's adapter and special-tokens file in a directory no fetch
/// wrote. The fetch refuses rather than removing them.
#[test]
fn a_fetch_never_removes_files_it_did_not_write() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = TempDir::new("foreign");
    std::fs::write(out.path().join("adapter_model.safetensors"), "lora").unwrap();
    std::fs::write(out.path().join("special_tokens_map.json"), "{}").unwrap();

    for select in [
        FetchSelect::NoWeights,
        FetchSelect::All,
        FetchSelect::Layers(0..1),
    ] {
        let err = fetch(REPO, "main", out.path(), select, &client(&server.url)).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(&out.path().canonicalize().unwrap().display().to_string())
                && msg.contains("adapter_model.safetensors, special_tokens_map.json")
                && msg.contains("did not write"),
            "{msg}"
        );
    }
    assert_eq!(
        names_in(out.path()),
        vec!["adapter_model.safetensors", "special_tokens_map.json"]
    );
}

/// Files with model-file names that a user adds beside a fetched model are never the fetch's to
/// remove: the next fetch is refused and they stay as they are.
#[test]
fn files_added_beside_a_fetch_survive_the_next_one() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = TempDir::new("beside");
    let get = |select| fetch(REPO, "main", out.path(), select, &client(&server.url));
    get(FetchSelect::All).unwrap();
    std::fs::write(out.path().join("adapter_model.safetensors"), "lora").unwrap();
    std::fs::write(out.path().join("special_tokens_map.json"), "{}").unwrap();
    let before = names_in(out.path());

    for select in [FetchSelect::NoWeights, FetchSelect::Layers(0..1)] {
        let err = get(select).unwrap_err();
        assert!(
            err.to_string()
                .contains("adapter_model.safetensors, special_tokens_map.json"),
            "{err}"
        );
    }
    assert_eq!(names_in(out.path()), before);
    assert_eq!(
        std::fs::read(out.path().join("adapter_model.safetensors")).unwrap(),
        b"lora"
    );
}

/// The reviewer's repros: a user's config and tokenizer (`--out .` in a project), a user's
/// `model.safetensors` under a slice, and `Config.json`, which a case-insensitive disk treats
/// as `config.json`. Each fetch is refused, naming dest and the file, and the file is unchanged.
#[test]
fn a_fetch_never_overwrites_files_it_did_not_write() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let cases: [(&[&str], FetchSelect); 3] = [
        (&["config.json", "tokenizer.json"], FetchSelect::NoWeights),
        (&["model.safetensors"], FetchSelect::Layers(0..1)),
        (&["Config.json"], FetchSelect::NoWeights),
    ];
    for (names, select) in cases {
        let out = TempDir::new("overwrite");
        for name in names {
            std::fs::write(out.path().join(name), "MINE").unwrap();
        }
        let err = fetch(REPO, "main", out.path(), select, &client(&server.url)).unwrap_err();
        let msg = err.to_string();
        let dest = out.path().canonicalize().unwrap().display().to_string();
        assert!(
            msg.contains(&dest) && msg.contains(names[0]) && msg.contains("did not write"),
            "{msg}"
        );
        for name in names {
            assert_eq!(
                std::fs::read(out.path().join(name)).unwrap(),
                b"MINE",
                "{name}"
            );
        }
        assert_eq!(names_in(out.path()).len(), names.len(), "{names:?}");
    }
}

/// With a record present, a file the record does not name is still not the fetch's, even when
/// the new listing gives that name.
#[test]
fn an_unrecorded_file_beside_a_fetch_is_not_overwritten() {
    let out = TempDir::new("unrecorded");
    let first = Server::start(hub(sharded_repo(), HubOpts::default()));
    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client(&first.url),
    )
    .unwrap();
    std::fs::write(out.path().join("special_tokens_map.json"), "MINE").unwrap();
    let mut files = sharded_repo();
    files.push(("special_tokens_map.json", b"{}".to_vec()));
    let second = Server::start(hub(files, HubOpts::default()));

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client(&second.url),
    )
    .unwrap_err();
    assert!(err.to_string().contains("special_tokens_map.json"), "{err}");
    assert_eq!(
        std::fs::read(out.path().join("special_tokens_map.json")).unwrap(),
        b"MINE"
    );
}

/// The record holds each file's size and sha256: a recorded file the user changed (a shard
/// saved over, an edited config) or a record naming a file the fetch never wrote is refused,
/// and the file is left as it is.
#[test]
fn a_recorded_file_that_changed_is_refused_not_touched() {
    let out = TempDir::new("changed");
    let sharded = Server::start(hub(sharded_repo(), HubOpts::default()));
    let get = |select, url: &str| fetch(REPO, "main", out.path(), select, &client(url));
    get(FetchSelect::All, &sharded.url).unwrap();

    let shard = out.path().join("model-00001-of-00002.safetensors");
    let mine = safetensors_bytes(&[("model.layers.0.w", 7.0, 4)]);
    std::fs::write(&shard, &mine).unwrap();
    let single = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            (
                "model.safetensors",
                safetensors_bytes(&[("model.layers.0.w", 900.0, 4)]),
            ),
        ],
        HubOpts::default(),
    ));
    let err = get(FetchSelect::All, &single.url).unwrap_err();
    assert!(
        err.to_string().contains("model-00001-of-00002.safetensors"),
        "{err}"
    );
    assert_eq!(std::fs::read(&shard).unwrap(), mine);
    assert!(!out.path().join("model.safetensors").exists());

    std::fs::write(&shard, sharded_repo()[2].1.clone()).unwrap();
    std::fs::write(out.path().join("config.json"), "EDITED").unwrap();
    let err = get(FetchSelect::NoWeights, &sharded.url).unwrap_err();
    assert!(err.to_string().contains("config.json"), "{err}");
    assert_eq!(
        std::fs::read(out.path().join("config.json")).unwrap(),
        b"EDITED"
    );

    let adapter = TempDir::new("copied-record");
    std::fs::write(adapter.path().join("adapter_model.safetensors"), "lora").unwrap();
    std::fs::write(
        adapter.path().join(".turbonnx-fetch.json"),
        serde_json::json!({"files": {"adapter_model.safetensors":
            {"size": 4, "sha256": "0".repeat(64)}}})
        .to_string(),
    )
    .unwrap();
    let err = fetch(
        REPO,
        "main",
        adapter.path(),
        FetchSelect::NoWeights,
        &client(&sharded.url),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("adapter_model.safetensors"),
        "{err}"
    );
    assert_eq!(
        std::fs::read(adapter.path().join("adapter_model.safetensors")).unwrap(),
        b"lora"
    );
}

/// A record naming anything but a plain file name fetch writes is refused before any file is
/// touched, and the error says what to do.
#[test]
fn a_bad_record_is_refused() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let entry = serde_json::json!({"size": 1, "sha256": "0".repeat(64)});
    let records = [
        serde_json::json!(["config.json"]),
        serde_json::json!({"files": {"..\\victim.safetensors": entry}}),
        serde_json::json!({"files": {"C:\\x\\victim.safetensors": entry}}),
        serde_json::json!({"files": {"/tmp/victim.safetensors": entry}}),
        serde_json::json!({"files": {"../victim.safetensors": entry}}),
        serde_json::json!({"files": {"sub/victim.safetensors": entry}}),
        serde_json::json!({"files": {"notes.txt": entry}}),
        serde_json::json!({"files": {"config.json": {"size": 1}}}),
    ];
    for record in records {
        let out = TempDir::new("bad-record");
        std::fs::write(out.path().join(".turbonnx-fetch.json"), record.to_string()).unwrap();
        let err = fetch(
            REPO,
            "main",
            out.path(),
            FetchSelect::NoWeights,
            &client(&server.url),
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("remove it, or fetch into another directory"),
            "{record}: {err}"
        );
        assert!(names_in(out.path()).is_empty(), "{record}");
    }
}

/// Planted symlinks at the record's `.part` and at the lock file are never followed.
#[cfg(unix)]
#[test]
fn planted_symlinks_are_not_followed() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let root = TempDir::new("symlinks");
    let precious = root.path().join("precious.txt");
    std::fs::write(&precious, "keep me").unwrap();
    let out = root.path().join("out");
    std::fs::create_dir(&out).unwrap();
    std::os::unix::fs::symlink(&precious, out.join(".turbonnx-fetch.json.part")).unwrap();
    fetch(
        REPO,
        "main",
        &out,
        FetchSelect::NoWeights,
        &client(&server.url),
    )
    .unwrap();
    assert_eq!(std::fs::read(&precious).unwrap(), b"keep me");

    let out = root.path().join("out2");
    std::fs::create_dir(&out).unwrap();
    let target = root.path().join("created-by-lock");
    std::os::unix::fs::symlink(&target, out.join(".turbonnx-fetch.lock")).unwrap();
    assert!(
        fetch(
            REPO,
            "main",
            &out,
            FetchSelect::NoWeights,
            &client(&server.url)
        )
        .is_err()
    );
    assert!(!target.exists());
}

/// Names a case-folding disk (APFS, NTFS) treats as a managed name, with a Kelvin sign or a
/// long s, are found through the disk's own lookup: the fetch is refused there, and the user's
/// file is unchanged everywhere.
#[test]
fn names_the_disk_folds_onto_a_fetched_name_are_not_overwritten() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let cases = [
        (
            "to\u{212A}enizer.json",
            "tokenizer.json",
            FetchSelect::NoWeights,
        ),
        (
            "model-00001-of-00002.\u{17F}afetensors",
            "model-00001-of-00002.safetensors",
            FetchSelect::All,
        ),
        (
            "model.\u{17F}afetensors",
            "model.safetensors",
            FetchSelect::Layers(0..1),
        ),
    ];
    for (mine, fetched, select) in cases {
        let out = TempDir::new("folded");
        std::fs::write(out.path().join(mine), "MINE").unwrap();
        let folds = out.path().join(fetched).exists();
        let result = fetch(REPO, "main", out.path(), select, &client(&server.url));
        if folds {
            let err = result.unwrap_err();
            assert!(err.to_string().contains(fetched), "{mine}: {err}");
        }
        assert_eq!(
            std::fs::read(out.path().join(mine)).unwrap(),
            b"MINE",
            "{mine}"
        );
    }
}

/// A file that appears at a managed name while the fetch runs (here while shard 1 trickles in)
/// is found right before the fetch would replace it, and the fetch is refused.
#[test]
fn a_file_written_during_the_fetch_is_not_overwritten() {
    let files = vec![
        ("config.json", qwen_like_config(2)),
        (
            "model-00001-of-00002.safetensors",
            safetensors_bytes(&[("model.layers.0.w", 0.0, 16 * 1024)]),
        ),
        (
            "model-00002-of-00002.safetensors",
            safetensors_bytes(&[("model.layers.1.w", 10.0, 4)]),
        ),
    ];
    let server = Server::start(hub(
        files,
        HubOpts {
            trickle_first: Some("model-00001-of-00002.safetensors".into()),
            ..HubOpts::default()
        },
    ));
    let out = TempDir::new("mid-fetch");
    let late = out.path().join("model-00002-of-00002.safetensors");
    let writer = {
        let late = late.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            std::fs::write(late, "MINE").unwrap();
        })
    };
    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap_err();
    writer.join().unwrap();
    assert!(
        err.to_string().contains("model-00002-of-00002.safetensors"),
        "{err}"
    );
    assert_eq!(std::fs::read(&late).unwrap(), b"MINE");
}

/// A `.part` that is a symlink or a hard link to another file is never written through: the
/// download starts it again instead. The slice's `config.json.part` is the same.
#[cfg(unix)]
#[test]
fn partial_files_are_never_written_through_links() {
    let model = safetensors_bytes(&[("model.layers.0.w", 900.0, 4)]);
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            ("model.safetensors", model.clone()),
        ],
        HubOpts::default(),
    ));
    let root = TempDir::new("part-links");
    let precious = root.path().join("precious.txt");
    for i in 0..2 {
        std::fs::write(&precious, "keep me").unwrap();
        let out = root.path().join(format!("out{i}"));
        std::fs::create_dir(&out).unwrap();
        let part = out.join("model.safetensors.part");
        if i == 0 {
            std::os::unix::fs::symlink(&precious, &part).unwrap();
        } else {
            std::fs::hard_link(&precious, &part).unwrap();
        }
        fetch(REPO, "main", &out, FetchSelect::All, &client(&server.url)).unwrap();
        assert_eq!(std::fs::read(&precious).unwrap(), b"keep me", "link {i}");
        assert_eq!(std::fs::read(out.join("model.safetensors")).unwrap(), model);
    }

    let sharded = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = root.path().join("slice");
    std::fs::create_dir(&out).unwrap();
    std::os::unix::fs::symlink(&precious, out.join("config.json.part")).unwrap();
    fetch(
        REPO,
        "main",
        &out,
        FetchSelect::Layers(0..1),
        &client(&sharded.url),
    )
    .unwrap();
    assert_eq!(std::fs::read(&precious).unwrap(), b"keep me");
}

/// `partial_files_are_never_written_through_links` for a hard link on Windows, where the link
/// count comes from the file's handle (symbolic links need a privilege there).
#[cfg(windows)]
#[test]
fn a_hard_linked_part_is_never_written_through_on_windows() {
    let model = safetensors_bytes(&[("model.layers.0.w", 900.0, 4)]);
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            ("model.safetensors", model.clone()),
        ],
        HubOpts::default(),
    ));
    let root = TempDir::new("part-hard-link");
    let precious = root.path().join("precious.txt");
    std::fs::write(&precious, "keep me").unwrap();
    let out = root.path().join("out");
    std::fs::create_dir(&out).unwrap();
    std::fs::hard_link(&precious, out.join("model.safetensors.part")).unwrap();
    fetch(REPO, "main", &out, FetchSelect::All, &client(&server.url)).unwrap();
    assert_eq!(std::fs::read(&precious).unwrap(), b"keep me");
    assert_eq!(std::fs::read(out.join("model.safetensors")).unwrap(), model);
}

/// A slice big enough that hashing it takes a while; its layer 0 is 64 MiB.
fn big_slice_repo() -> Vec<(&'static str, Vec<u8>)> {
    vec![
        ("config.json", qwen_like_config(2)),
        (
            "model.safetensors",
            safetensors_bytes(&[
                ("model.embed_tokens.weight", 100.0, 8),
                ("model.layers.0.w", 0.0, 16 << 20),
                ("model.layers.1.w", 10.0, 4),
                ("model.norm.weight", 30.0, 4),
            ]),
        ),
    ]
}

/// Run by `a_slice_killed_as_it_lands_leaves_a_dir_fetch_still_owns` in a child process; does
/// nothing in a normal run.
#[test]
fn helper_slices_into_a_dir_when_asked() {
    let Some(dir) = std::env::var_os("TURBONNX_TEST_SLICE_INTO") else {
        return;
    };
    let server = Server::start(hub(big_slice_repo(), HubOpts::default()));
    let _ = fetch(
        REPO,
        "main",
        Path::new(&dir),
        FetchSelect::Layers(0..1),
        &client(&server.url),
    );
}

/// A slice fetch killed the moment its `model.safetensors` appears leaves a directory the next
/// fetch still owns: the slice is hashed and recorded before it is renamed into place.
#[test]
fn a_slice_killed_as_it_lands_leaves_a_dir_fetch_still_owns() {
    let out = TempDir::new("killed-slice");
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "helper_slices_into_a_dir_when_asked"])
        .env("TURBONNX_TEST_SLICE_INTO", out.path())
        .stdout(std::process::Stdio::null())
        .spawn()
        .unwrap();
    let landed = out.path().join("model.safetensors");
    let start = std::time::Instant::now();
    while !landed.exists() {
        assert!(
            start.elapsed() < Duration::from_secs(60),
            "the slice never landed"
        );
        std::thread::sleep(Duration::from_micros(200));
    }
    let _ = child.kill();
    child.wait().unwrap();

    let server = Server::start(hub(big_slice_repo(), HubOpts::default()));
    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::Layers(0..1),
        &client(&server.url),
    )
    .unwrap();
}

/// Run by `a_live_lock_blocks_and_a_dead_one_does_not` in a child process; does nothing
/// in a normal run.
#[test]
fn helper_holds_a_fetch_lock_when_asked() {
    let Some(path) = std::env::var_os("TURBONNX_TEST_HOLD_FETCH_LOCK") else {
        return;
    };
    let file = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .unwrap();
    file.lock().unwrap();
    println!("locked");
    std::io::stdout().flush().unwrap();
    std::thread::sleep(Duration::from_secs(60));
}

#[test]
fn a_live_lock_blocks_and_a_dead_one_does_not() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = TempDir::new("locked");
    let mut holder = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "helper_holds_a_fetch_lock_when_asked",
            "--nocapture",
        ])
        .env(
            "TURBONNX_TEST_HOLD_FETCH_LOCK",
            out.path().join(".turbonnx-fetch.lock"),
        )
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(holder.stdout.take().unwrap()).lines();
    assert!(lines.any(|line| line.unwrap() == "locked"));

    for select in [FetchSelect::NoWeights, FetchSelect::Layers(0..1)] {
        let err = fetch(REPO, "main", out.path(), select, &client(&server.url)).unwrap_err();
        assert!(err.to_string().contains("another turbonnx fetch"), "{err}");
    }

    holder.kill().unwrap();
    holder.wait().unwrap();
    assert!(out.path().join(".turbonnx-fetch.lock").exists());
    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client(&server.url),
    )
    .unwrap();
    assert_eq!(names_in(out.path()), vec!["config.json", "tokenizer.json"]);
}

/// A process spawned while a fetch holds its lock shares the lock until it execs, so the lock
/// can outlive the fetch by that moment; the next fetch waits it out instead of failing.
#[cfg(unix)]
#[test]
fn a_lock_held_into_a_spawned_child_until_exec_does_not_fail_the_next_fetch() {
    use std::io::Read;
    use std::os::unix::process::CommandExt;
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let out = TempDir::new("fork-window");
    let lock = std::fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(out.path().join(".turbonnx-fetch.lock"))
        .unwrap();
    lock.lock().unwrap();
    let (mut forked, mut tell) = std::io::pipe().unwrap();
    // Another thread spawns, as a library user's would; its child holds every open file of
    // this process, the lock included, from the fork until its exec 300 ms later.
    let spawner = std::thread::spawn(move || {
        let mut command = std::process::Command::new("true");
        // SAFETY: the closure only writes to a pipe and sleeps, both async-signal-safe.
        unsafe {
            command.pre_exec(move || {
                tell.write_all(b"f")?;
                std::thread::sleep(Duration::from_millis(300));
                Ok(())
            })
        };
        command.status().unwrap()
    });
    forked.read_exact(&mut [0]).unwrap();
    drop(lock);
    let fetched = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client(&server.url),
    );
    assert!(spawner.join().unwrap().success());
    fetched.unwrap();
}

#[test]
fn trickling_listing_is_error() {
    let server = Server::start(hub(
        sharded_repo(),
        HubOpts {
            trickle_listing: true,
            ..HubOpts::default()
        },
    ));
    let out = TempDir::new("trickle-listing");
    let impatient = client(&server.url).with_min_rate(10 * 1024 * 1024, Duration::from_millis(100));
    let err = fetch(REPO, "main", out.path(), FetchSelect::NoWeights, &impatient).unwrap_err();
    assert!(
        matches!(&err, TurbonnxError::Network(m) if m.contains("too slow")),
        "{err:?}"
    );
}

#[test]
fn resume_after_interrupt_is_byte_identical() {
    let model = safetensors_bytes(&[("model.layers.0.w", 0.0, 4096)]);
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            ("model.safetensors", model.clone()),
        ],
        HubOpts {
            cut_first: Some("model.safetensors".into()),
            ..HubOpts::default()
        },
    ));
    let out = TempDir::new("resume");

    let first = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    );
    assert!(matches!(first, Err(TurbonnxError::Network(_))), "{first:?}");
    let part = out.path().join("model.safetensors.part");
    let have = std::fs::metadata(&part).unwrap().len();
    assert!(
        have > 0 && (have as usize) < model.len(),
        "part has {have} bytes"
    );
    assert!(!out.path().join("model.safetensors").exists());

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap();

    let got = std::fs::read(out.path().join("model.safetensors")).unwrap();
    assert_eq!(sha256_hex(&got), sha256_hex(&model));
    assert_eq!(got, model);
    assert!(!part.exists());
    let resumed = server
        .requests()
        .into_iter()
        .rfind(|r| r.path.ends_with("model.safetensors"))
        .unwrap();
    assert_eq!(
        resumed.header("range"),
        Some(format!("bytes={have}-{}", model.len() - 1).as_str())
    );
}

/// The `Range` header of every request for `file`, in order.
fn ranges_for(server: &Server, file: &str) -> Vec<Option<String>> {
    server
        .requests()
        .into_iter()
        .filter(|r| r.path.ends_with(file))
        .map(|r| r.header("range").map(str::to_string))
        .collect()
}

#[test]
fn resume_against_server_ignoring_range_restarts_the_file_once() {
    let model = safetensors_bytes(&[("model.layers.0.w", 0.0, 4096)]);
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            ("model.safetensors", model.clone()),
        ],
        HubOpts {
            cut_first: Some("model.safetensors".into()),
            ignore_range: true,
            ..HubOpts::default()
        },
    ));
    let out = TempDir::new("resume-ignore");
    let first = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    );
    assert!(matches!(first, Err(TurbonnxError::Network(_))), "{first:?}");

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap();

    assert_eq!(
        std::fs::read(out.path().join("model.safetensors")).unwrap(),
        model
    );
    assert!(!out.path().join("model.safetensors.part").exists());
    let ranges = ranges_for(&server, "model.safetensors");
    assert_eq!(ranges.len(), 3, "{ranges:?}");
    assert!(ranges[0].is_none() && ranges[1].is_some() && ranges[2].is_none());
}

#[test]
fn server_ignoring_range_twice_is_error() {
    let model = safetensors_bytes(&[("model.layers.0.w", 0.0, 4096)]);
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            ("model.safetensors", model.clone()),
        ],
        HubOpts {
            cut_first: Some("model.safetensors".into()),
            cut_every: true,
            ignore_range: true,
            ..HubOpts::default()
        },
    ));
    let out = TempDir::new("resume-ignore-twice");
    assert!(
        fetch(
            REPO,
            "main",
            out.path(),
            FetchSelect::All,
            &client(&server.url)
        )
        .is_err()
    );
    let before = ranges_for(&server, "model.safetensors").len();

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap_err();

    assert!(matches!(err, TurbonnxError::Network(_)), "{err:?}");
    assert!(!out.path().join("model.safetensors").exists());
    let ranges = ranges_for(&server, "model.safetensors");
    assert_eq!(
        &ranges[before..],
        &[
            Some(format!("bytes={}-{}", model.len() / 2, model.len() - 1)),
            None
        ],
        "one resume, one restart, no more"
    );
}

#[test]
fn stale_part_of_a_file_without_sha_is_restarted() {
    let config = qwen_like_config(1);
    let server = Server::start(hub(
        vec![("config.json", config.clone())],
        HubOpts::default(),
    ));
    let out = TempDir::new("stale-part");
    let stale = vec![b'#'; config.len() / 2];
    std::fs::write(out.path().join("config.json.part"), &stale).unwrap();

    fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client(&server.url),
    )
    .unwrap();

    assert_eq!(
        std::fs::read(out.path().join("config.json")).unwrap(),
        config
    );
    assert_eq!(ranges_for(&server, "config.json"), vec![None]);
}

#[test]
fn trickling_download_is_error_and_resumes_later() {
    let model = safetensors_bytes(&[("model.layers.0.w", 0.0, 16384)]);
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            ("model.safetensors", model.clone()),
        ],
        HubOpts {
            trickle_first: Some("model.safetensors".into()),
            ..HubOpts::default()
        },
    ));
    let out = TempDir::new("trickle");
    let impatient = client(&server.url).with_min_rate(10 * 1024 * 1024, Duration::from_millis(100));

    let err = fetch(REPO, "main", out.path(), FetchSelect::All, &impatient).unwrap_err();

    assert!(
        matches!(&err, TurbonnxError::Network(m) if m.contains("too slow")),
        "{err:?}"
    );
    let have = std::fs::metadata(out.path().join("model.safetensors.part"))
        .unwrap()
        .len();
    assert!(
        have > 0 && (have as usize) < model.len(),
        "part has {have} bytes"
    );

    fetch(REPO, "main", out.path(), FetchSelect::All, &impatient).unwrap();

    assert_eq!(
        std::fs::read(out.path().join("model.safetensors")).unwrap(),
        model
    );
    let ranges = ranges_for(&server, "model.safetensors");
    assert_eq!(
        ranges.last().unwrap().as_deref(),
        Some(format!("bytes={have}-{}", model.len() - 1).as_str())
    );
}

#[test]
fn sha_mismatch_is_error() {
    let model = safetensors_bytes(&[("model.layers.0.w", 0.0, 4)]);
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            ("model.safetensors", model),
        ],
        HubOpts {
            bad_sha: true,
            ..HubOpts::default()
        },
    ));
    let out = TempDir::new("sha");

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    )
    .unwrap_err();

    assert!(
        matches!(&err, TurbonnxError::Model(m) if m.contains("sha256")),
        "{err:?}"
    );
    assert!(!out.path().join("model.safetensors").exists());
    assert!(!out.path().join("model.safetensors.part").exists());
}

/// The free-space check reads a destination whose path is longer than Windows' MAX_PATH (260
/// characters) instead of failing with an OS error.
#[cfg(windows)]
#[test]
fn low_disk_is_checked_past_max_path_on_windows() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let parent = TempDir::new("long");
    let deep = ["a", "b", "c"]
        .iter()
        .fold(parent.path().to_path_buf(), |p, c| p.join(c.repeat(100)));
    std::fs::create_dir_all(&deep).unwrap();
    let out = deep.join("new");
    assert!(out.as_os_str().len() > 260);
    let tight = HubClient::new(&server.url)
        .unwrap()
        .with_token(None)
        .with_min_free_bytes(u64::MAX);
    let err = fetch(REPO, "main", &out, FetchSelect::All, &tight).unwrap_err();
    assert!(
        matches!(&err, TurbonnxError::Io(e) if e.to_string().contains("bytes free")),
        "{err:?}"
    );
}

#[test]
fn low_disk_is_refused_before_downloading_weights() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let parent = TempDir::new("disk");
    let out = TempDir(parent.path().join("new"));
    let tight = HubClient::new(&server.url)
        .unwrap()
        .with_token(None)
        .with_min_free_bytes(u64::MAX);

    for select in [FetchSelect::All, FetchSelect::Layers(0..1)] {
        let err = fetch(REPO, "main", out.path(), select, &tight).unwrap_err();
        assert!(
            matches!(&err, TurbonnxError::Io(e) if e.to_string().contains("bytes free")),
            "{err:?}"
        );
        let message = err.to_string();
        let free: u64 = message
            .split(": ")
            .nth(1)
            .and_then(|s| s.split(' ').next())
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| panic!("no free-byte count in {message:?}"));
        assert!(
            free > 0 && free < u64::MAX,
            "implausible free bytes: {message}"
        );
    }
    for r in server.requests() {
        if r.path.ends_with(".safetensors") {
            let range = r.header("range").unwrap_or("none");
            assert!(
                range.starts_with("bytes=0-") || range.starts_with("bytes=8-"),
                "fetched weights despite the disk guard: {} {range}",
                r.path
            );
        }
    }
    assert!(
        !out.path().exists(),
        "a refused fetch created its destination"
    );
}

// ------------------------------------------------------------ path safety

#[test]
fn server_path_traversal_is_refused() {
    let parent = TempDir::new("traversal");
    let dest = parent.path().join("dest");
    let server = Server::start(hub(
        vec![
            ("config.json", qwen_like_config(1)),
            ("model.safetensors", safetensors_bytes(&[("w", 0.0, 4)])),
        ],
        HubOpts {
            listed_only: vec!["../evil.safetensors".into()],
            ..HubOpts::default()
        },
    ));

    for select in [
        FetchSelect::All,
        FetchSelect::NoWeights,
        FetchSelect::Layers(0..1),
    ] {
        let err = fetch(REPO, "main", &dest, select, &client(&server.url)).unwrap_err();
        assert!(matches!(err, TurbonnxError::Model(_)), "{err:?}");
    }
    assert!(!parent.path().join("evil.safetensors").exists());
    assert!(!server.paths().iter().any(|p| p.contains("evil")));
}

#[test]
fn unsafe_server_paths_are_refused() {
    for bad in [
        "/etc/passwd",
        "a\\b.json",
        "./config.json",
        "a/../../x.json",
        "",
        "a:b.safetensors",
        "config.json:stream",
    ] {
        let server = Server::start(hub(
            vec![("config.json", qwen_like_config(1))],
            HubOpts {
                listed_only: vec![bad.into()],
                ..HubOpts::default()
            },
        ));
        let out = TempDir::new("unsafe-path");
        let err = fetch(
            REPO,
            "main",
            out.path(),
            FetchSelect::NoWeights,
            &client(&server.url),
        )
        .unwrap_err();
        assert!(matches!(err, TurbonnxError::Model(_)), "{bad:?}: {err:?}");
    }
}

#[test]
fn bad_repo_id_is_refused() {
    let server = Server::start(hub(sharded_repo(), HubOpts::default()));
    let parent = TempDir::new("repo-id");
    for bad in [
        "noslash",
        "../evil",
        "acme/../x",
        "acme/..x",
        "acme/.hidden",
        "-acme/x",
        "acme/-x",
        ".acme/x",
        "acme/x/y",
        "acme/x y",
        "acme/",
        "/x",
        "acme\\x",
    ] {
        let dest = parent.path().join("d");
        let err = fetch(bad, "main", &dest, FetchSelect::All, &client(&server.url)).unwrap_err();
        assert!(matches!(err, TurbonnxError::Model(_)), "{bad:?}: {err:?}");
        assert!(!dest.exists(), "{bad:?} created the destination");
    }
    assert!(server.paths().is_empty());
}

#[test]
fn revision_is_url_encoded() {
    let server = Server::start(|_req: &Req| Reply::new(404, Vec::new()));
    let out = TempDir::new("revision");

    let _ = fetch(
        REPO,
        "refs/pr/1 x?y#z",
        out.path(),
        FetchSelect::All,
        &client(&server.url),
    );

    assert_eq!(
        server.paths(),
        vec![format!(
            "/api/models/{REPO}/revision/refs%2Fpr%2F1%20x%3Fy%23z?blobs=true"
        )]
    );
}

// ---------------------------------------------------------------- network

#[test]
fn base_url_must_be_https_hub_or_loopback_http() {
    for ok in [
        "https://huggingface.co",
        "https://huggingface.co/",
        "https://hub.huggingface.co",
        "https://cdn.hf.co",
        "http://127.0.0.1:9",
        "http://localhost:9",
        "http://[::1]:9",
    ] {
        assert!(HubClient::new(ok).is_ok(), "{ok}");
    }
    for bad in [
        "http://huggingface.co",
        "https://evil.example.com",
        "https://huggingface.co.evil.com",
        "https://evilhuggingface.co",
        "http://10.0.0.1",
        "ftp://huggingface.co",
        "not a url",
    ] {
        assert!(
            matches!(HubClient::new(bad), Err(TurbonnxError::Network(_))),
            "{bad}"
        );
    }
}

#[test]
fn redirect_to_disallowed_host_is_network_error() {
    for target in [
        "https://evil.invalid/model.safetensors",
        "https://huggingface.co.invalid/model.safetensors",
        "http://huggingface.co/model.safetensors",
        "http://example.invalid/model.safetensors",
    ] {
        let location = target.to_string();
        let inner = hub(sharded_repo(), HubOpts::default());
        let server = Server::start(move |req: &Req| {
            if req.path.contains("/resolve/") {
                Reply::redirect(&location)
            } else {
                inner(req)
            }
        });
        let out = TempDir::new("redirect");
        let err = fetch(
            REPO,
            "main",
            out.path(),
            FetchSelect::NoWeights,
            &client(&server.url),
        )
        .unwrap_err();
        assert!(
            matches!(&err, TurbonnxError::Network(m) if m.contains("refused redirect")),
            "{target}: {err:?}"
        );
    }
}

#[test]
fn redirect_loop_is_network_error() {
    let inner = hub(sharded_repo(), HubOpts::default());
    let server = Server::start(move |req: &Req| {
        if req.path.contains("/resolve/") {
            Reply::redirect(&req.path)
        } else {
            inner(req)
        }
    });
    let out = TempDir::new("redirect-loop");

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client(&server.url),
    )
    .unwrap_err();

    assert!(matches!(err, TurbonnxError::Network(_)), "{err:?}");
    let hops = server
        .paths()
        .iter()
        .filter(|p| p.contains("/resolve/"))
        .count();
    assert_eq!(hops, 6, "one request plus five redirects");
}

#[test]
fn token_goes_to_base_origin_only() {
    let cdn = Server::start(hub(sharded_repo(), HubOpts::default()));
    let cdn_url = cdn.url.clone();
    let inner = hub(sharded_repo(), HubOpts::default());
    let base = Server::start(move |req: &Req| {
        if req.path.contains("/resolve/") {
            Reply::redirect(&format!("{cdn_url}{}", req.path))
        } else {
            inner(req)
        }
    });
    let out = TempDir::new("token");
    let client = HubClient::new(&base.url)
        .unwrap()
        .with_token(Some("hf_secret".into()))
        .with_min_free_bytes(0);

    fetch(REPO, "main", out.path(), FetchSelect::NoWeights, &client).unwrap();

    let base_reqs = base.requests();
    assert!(!base_reqs.is_empty());
    for r in &base_reqs {
        assert_eq!(
            r.header("authorization"),
            Some("Bearer hf_secret"),
            "{}",
            r.path
        );
        assert_eq!(
            r.header("user-agent"),
            Some(concat!("turbonnx/", env!("CARGO_PKG_VERSION")))
        );
    }
    let cdn_reqs = cdn.requests();
    assert!(!cdn_reqs.is_empty());
    for r in &cdn_reqs {
        assert_eq!(r.header("authorization"), None, "{}", r.path);
    }
    assert_eq!(names_in(out.path()), vec!["config.json", "tokenizer.json"]);
}

#[test]
fn token_follows_same_origin_redirects_but_not_other_origins() {
    let cdn = Server::start(hub(sharded_repo(), HubOpts::default()));
    let cdn_url = cdn.url.clone();
    let inner = hub(sharded_repo(), HubOpts::default());
    let base = Server::start(move |req: &Req| {
        if let Some(rest) = req.path.strip_prefix("/cache") {
            let mut moved = req.clone();
            moved.path = rest.to_string();
            inner(&moved)
        } else if req.path.ends_with("/config.json") {
            Reply::redirect(&format!("/cache{}", req.path))
        } else if req.path.ends_with("/tokenizer.json") {
            Reply::redirect(&format!("{cdn_url}{}", req.path))
        } else {
            inner(req)
        }
    });
    let out = TempDir::new("token-same-origin");
    let client = HubClient::new(&base.url)
        .unwrap()
        .with_token(Some("hf_secret".into()))
        .with_min_free_bytes(0);

    fetch(REPO, "main", out.path(), FetchSelect::NoWeights, &client).unwrap();

    let cached: Vec<Req> = base
        .requests()
        .into_iter()
        .filter(|r| r.path.starts_with("/cache"))
        .collect();
    assert_eq!(cached.len(), 1);
    assert_eq!(cached[0].header("authorization"), Some("Bearer hf_secret"));
    let cdn_reqs = cdn.requests();
    assert_eq!(cdn_reqs.len(), 1);
    assert_eq!(cdn_reqs[0].header("authorization"), None);
}

#[test]
fn unsupported_redirect_error_hides_the_query() {
    let inner = hub(sharded_repo(), HubOpts::default());
    let server = Server::start(move |req: &Req| {
        if req.path.contains("/resolve/") {
            Reply::redirect("relative/config.json?X-Amz-Signature=sekret")
        } else {
            inner(req)
        }
    });
    let out = TempDir::new("redirect-query");

    let err = fetch(
        REPO,
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client(&server.url),
    )
    .unwrap_err();

    let message = err.to_string();
    assert!(
        matches!(err, TurbonnxError::Network(_)) && message.contains("unsupported redirect"),
        "{message}"
    );
    assert!(!message.contains("sekret"), "{message}");
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[test]
fn fetch_is_refused_on_unsupported_architectures() {
    assert!(matches!(
        HubClient::new("https://huggingface.co"),
        Err(TurbonnxError::Network(m)) if m == "fetch is not supported on this CPU architecture"
    ));
}

// ------------------------------------------------------------ real hub

// ------------------------------------------------------------ nested JSON

/// Each JSON document a fetch parses (the listing, `config.json`, the index, a shard header and
/// the local fetch record) refuses 100 000 levels of nesting with a clean `Err`. Each fetch runs
/// on `common::SMALL_STACK`, so a parser that recursed once per level would abort the test
/// binary.
#[test]
fn deeply_nested_json_is_refused_by_every_fetch_parse() {
    const DEPTH: usize = 100_000;
    let docs = [
        format!("{{\"a\":{}{}}}", "[".repeat(DEPTH), "]".repeat(DEPTH)),
        format!("{}1{}", "{\"a\":".repeat(DEPTH), "}".repeat(DEPTH)),
    ];
    for doc in docs {
        let deep = doc.into_bytes();
        let layer = || safetensors_bytes(&[("model.layers.0.w", 0.0, 4)]);
        let listing = deep.clone();
        let cases: Vec<(&str, Server, FetchSelect, Option<Vec<u8>>)> = vec![
            (
                "file listing",
                Server::start(move |_: &Req| Reply::new(200, listing.clone())),
                FetchSelect::NoWeights,
                None,
            ),
            (
                "config.json",
                Server::start(hub(
                    vec![
                        ("config.json", deep.clone()),
                        ("model.safetensors", layer()),
                    ],
                    HubOpts::default(),
                )),
                FetchSelect::Layers(0..1),
                None,
            ),
            (
                "index",
                Server::start(hub(
                    vec![
                        ("config.json", qwen_like_config(3)),
                        ("model.safetensors.index.json", deep.clone()),
                    ],
                    HubOpts::default(),
                )),
                FetchSelect::Layers(0..1),
                None,
            ),
            (
                "shard header",
                Server::start(hub(
                    vec![
                        ("config.json", qwen_like_config(3)),
                        (
                            "model.safetensors",
                            raw_safetensors(std::str::from_utf8(&deep).unwrap(), 0),
                        ),
                    ],
                    HubOpts::default(),
                )),
                FetchSelect::Layers(0..1),
                None,
            ),
            (
                "fetch record",
                Server::start(hub(
                    vec![("config.json", qwen_like_config(3))],
                    HubOpts::default(),
                )),
                FetchSelect::NoWeights,
                Some(deep.clone()),
            ),
        ];
        for (label, server, select, record) in cases {
            let out = TempDir::new("deep-json");
            if let Some(record) = record {
                std::fs::write(out.path().join(".turbonnx-fetch.json"), record).unwrap();
            }
            let dest = out.path().to_path_buf();
            let err = std::thread::Builder::new()
                .stack_size(common::SMALL_STACK)
                .spawn(move || {
                    fetch(REPO, "main", &dest, select, &client(&server.url))
                        .unwrap_err()
                        .to_string()
                })
                .unwrap()
                .join()
                .unwrap_or_else(|_| panic!("{label}: fetch panicked"));
            assert!(err.contains("recursion limit"), "{label}: {err}");
        }
    }
}

/// Run with `cargo test -p turbonnx-llm --test fetch -- --ignored`; fetches
/// Qwen3-0.6B's config and tokenizer files (about 10 MB) under `$TMPDIR`
/// and removes them afterwards.
#[test]
#[ignore = "downloads from huggingface.co"]
fn real_hub_no_weights_qwen3_0_6b() {
    let out = TempDir::new("real-qwen3");
    let client = HubClient::new("https://huggingface.co").unwrap();

    let summary = fetch(
        "Qwen/Qwen3-0.6B",
        "main",
        out.path(),
        FetchSelect::NoWeights,
        &client,
    )
    .unwrap();
    println!("{summary:?}");

    let config: serde_json::Value =
        serde_json::from_slice(&std::fs::read(out.path().join("config.json")).unwrap()).unwrap();
    assert_eq!(config["num_hidden_layers"], 28);
    assert!(out.path().join("tokenizer.json").is_file());
    assert!(
        !names_in(out.path())
            .iter()
            .any(|n| n.ends_with(".safetensors"))
    );
}
