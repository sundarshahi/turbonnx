//! Every loader that parses JSON from a model directory refuses a deeply nested document with
//! a clean `Err`, never a stack overflow. Each case runs on a small stack, so any loader that
//! recursed once per nesting level would abort the test binary instead of passing.

use std::path::Path;

use turbonnx_llm::{ChatTemplate, Decoder, Tokenizer, Weights, verify};

const DEPTH: usize = 100_000;
// Room for serde_json's 128-level limit in an unoptimised build (256 KiB is not), far short of
// what 100 000 levels of recursion would need.
const SMALL_STACK: usize = 512 * 1024;

/// Top-level objects (a safetensors header must start with `{`) holding 100 000 levels of
/// arrays and of objects.
fn deep_docs() -> [(&'static str, String); 2] {
    [
        (
            "arrays",
            format!("{{\"a\":{}{}}}", "[".repeat(DEPTH), "]".repeat(DEPTH)),
        ),
        (
            "objects",
            format!("{}1{}", "{\"a\":".repeat(DEPTH), "}".repeat(DEPTH)),
        ),
    ]
}

fn safetensors_with_header(header: &str) -> Vec<u8> {
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header.as_bytes());
    out
}

/// Writes `files` into a fresh directory and runs `load` on it on a small stack.
fn load_on_small_stack(
    files: Vec<(&'static str, Vec<u8>)>,
    load: fn(&Path) -> Result<(), String>,
) -> Result<(), String> {
    std::thread::Builder::new()
        .stack_size(SMALL_STACK)
        .spawn(move || {
            let dir = tempfile::tempdir().unwrap();
            for (name, bytes) in files {
                std::fs::write(dir.path().join(name), bytes).unwrap();
            }
            load(dir.path())
        })
        .unwrap()
        .join()
        .expect("loader panicked")
}

fn assert_depth_refused(label: &str, result: Result<(), String>) {
    let err = result.expect_err(label);
    assert!(err.contains("recursion limit"), "{label}: {err}");
}

type Case = (
    &'static str,
    fn(&str) -> Vec<(&'static str, Vec<u8>)>,
    fn(&Path) -> Result<(), String>,
);

fn decoder(dir: &Path) -> Result<(), String> {
    Decoder::load(dir).map(drop).map_err(|e| e.to_string())
}

fn tokenizer(dir: &Path) -> Result<(), String> {
    Tokenizer::from_dir(dir)
        .map(drop)
        .map_err(|e| e.to_string())
}

fn chat_template(dir: &Path) -> Result<(), String> {
    ChatTemplate::from_dir(dir)
        .map(drop)
        .map_err(|e| e.to_string())
}

fn weights(dir: &Path) -> Result<(), String> {
    Weights::open(dir).map(drop).map_err(|e| e.to_string())
}

fn oracle(dir: &Path) -> Result<(), String> {
    verify::compare_layers(&[], &dir.join("oracle.safetensors"))
        .map(drop)
        .map_err(|e| e.to_string())
}

const CASES: [Case; 8] = [
    (
        "Decoder::load config.json",
        |d| vec![("config.json", d.into())],
        decoder,
    ),
    (
        "Tokenizer::from_dir tokenizer.json",
        |d| vec![("tokenizer.json", d.into())],
        tokenizer,
    ),
    (
        "Tokenizer::from_dir tokenizer_config.json",
        |d| vec![("tokenizer_config.json", d.into())],
        tokenizer,
    ),
    (
        "Tokenizer::from_dir config.json",
        |d| vec![("config.json", d.into())],
        tokenizer,
    ),
    (
        "ChatTemplate::from_dir tokenizer_config.json",
        |d| vec![("tokenizer_config.json", d.into())],
        chat_template,
    ),
    (
        "Weights::open safetensors header",
        |d| vec![("model.safetensors", safetensors_with_header(d))],
        weights,
    ),
    (
        "Weights::open model.safetensors.index.json",
        |d| vec![("model.safetensors.index.json", d.into())],
        weights,
    ),
    (
        "verify::compare_layers oracle header",
        |d| vec![("oracle.safetensors", safetensors_with_header(d))],
        oracle,
    ),
];

#[test]
fn deeply_nested_json_is_refused_by_every_loader() {
    for (label, files, load) in CASES {
        for (shape, doc) in deep_docs() {
            let label = format!("{label}, {shape}");
            assert_depth_refused(&label, load_on_small_stack(files(&doc), load));
        }
    }
}
