use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use turbonnx_core::TurbonnxError;
use turbonnx_llm::Tokenizer;

const MODELS: [&str; 5] = [
    "Qwen/Qwen3-0.6B",
    "google/gemma-4-12B-it",
    "ibm-granite/granite-4.2-3b",
    "ByteDance-Seed/Seed-OSS-36B-Instruct",
    "openai/gpt-oss-20b",
];

fn home() -> PathBuf {
    turbonnx_llm::turbonnx_home().expect("set TURBONNX_HOME or HOME")
}

fn tools() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools")
}

/// Same sample list as `tools/llm_oracle.py`: every corpus line, then blocks of five
/// lines joined by LF, with every fourth block joined by CRLF.
fn samples() -> Vec<String> {
    let corpus = fs::read_to_string(tools().join("tokenizer_corpus.txt")).unwrap();
    let lines: Vec<&str> = corpus
        .strip_suffix('\n')
        .unwrap_or(&corpus)
        .split('\n')
        .collect();
    assert_eq!(
        lines.len(),
        2000,
        "tools/tokenizer_corpus.txt must have 2,000 lines"
    );
    let mut out: Vec<String> = lines.iter().map(|s| s.to_string()).collect();
    for (block, chunk) in lines.chunks(5).enumerate() {
        out.push(chunk.join(if block % 4 == 3 { "\r\n" } else { "\n" }));
    }
    out
}

fn model_and_oracle(repo: &str) -> (Tokenizer, Value) {
    let oracle = home().join("oracle").join(repo).join("tokens.json");
    let text = fs::read_to_string(&oracle).unwrap_or_else(|e| {
        panic!(
            "{}: {e}. Run `turbonnx fetch {repo} --no-weights` and \
             `tools/.venv/bin/python -I tools/llm_oracle.py tokenize {repo}` with TURBONNX_HOME set",
            oracle.display()
        )
    });
    let oracle: Value = serde_json::from_str(&text).unwrap();
    let texts: Vec<&str> = oracle["samples"]
        .as_array()
        .unwrap()
        .iter()
        .map(|s| s["text"].as_str().unwrap())
        .collect();
    assert_eq!(
        texts,
        samples(),
        "{repo}: oracle is stale; rerun `tools/.venv/bin/python -I tools/llm_oracle.py tokenize {repo}`"
    );
    let tok = Tokenizer::from_dir(&home().join("models").join(repo)).unwrap();
    (tok, oracle)
}

fn ids(v: &Value) -> Vec<u32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| u32::try_from(x.as_u64().unwrap()).unwrap())
        .collect()
}

fn report(repo: &str, what: &str, bad: &[String]) -> Option<String> {
    (!bad.is_empty()).then(|| {
        format!(
            "{repo}: {} {what} mismatches, first: {}",
            bad.len(),
            bad[..bad.len().min(3)].join(" | ")
        )
    })
}

#[test]
#[ignore = "needs $TURBONNX_HOME tokenizer files and oracle output"]
fn encode_matches_hf() {
    let mut failures = Vec::new();
    for repo in MODELS {
        let (tok, oracle) = model_and_oracle(repo);
        let bos = oracle["bos_id"].as_u64().map(|b| u32::try_from(b).unwrap());
        if tok.bos_id != bos {
            failures.push(format!("{repo}: bos_id {:?} != {bos:?}", tok.bos_id));
        }
        if tok.eos_ids != ids(&oracle["eos_ids"]) {
            failures.push(format!(
                "{repo}: eos_ids {:?} != {}",
                tok.eos_ids, oracle["eos_ids"]
            ));
        }
        let (mut plain, mut special) = (Vec::new(), Vec::new());
        for s in oracle["samples"].as_array().unwrap() {
            let text = s["text"].as_str().unwrap();
            let got = tok.encode(text, false).unwrap();
            if got != ids(&s["ids"]) {
                plain.push(format!("{text:?} -> {got:?}, want {}", s["ids"]));
            }
            let got = tok.encode(text, true).unwrap();
            if got != ids(&s["ids_special"]) {
                special.push(format!("{text:?} -> {got:?}, want {}", s["ids_special"]));
            }
        }
        failures.extend(report(repo, "encode", &plain));
        failures.extend(report(repo, "encode with specials", &special));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
#[ignore = "needs $TURBONNX_HOME tokenizer files and oracle output"]
fn decode_roundtrips() {
    let mut failures = Vec::new();
    for repo in MODELS {
        let (tok, oracle) = model_and_oracle(repo);
        let (mut decode, mut skip, mut roundtrip) = (Vec::new(), Vec::new(), Vec::new());
        for s in oracle["samples"].as_array().unwrap() {
            let text = s["text"].as_str().unwrap();
            let got = tok.decode(&ids(&s["ids"]), false).unwrap();
            if got != s["decoded"].as_str().unwrap() {
                decode.push(format!("{text:?} -> {got:?}"));
            }
            let got = tok.decode(&ids(&s["ids_special"]), true).unwrap();
            if got != s["decoded_skip_special"].as_str().unwrap() {
                skip.push(format!("{text:?} -> {got:?}"));
            }
            if s["roundtrip"].as_bool().unwrap() {
                let got = tok
                    .decode(&tok.encode(text, false).unwrap(), false)
                    .unwrap();
                if got != text {
                    roundtrip.push(format!("{text:?} -> {got:?}"));
                }
            }
        }
        failures.extend(report(repo, "decode", &decode));
        failures.extend(report(repo, "decode skipping specials", &skip));
        failures.extend(report(repo, "roundtrip", &roundtrip));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn b64(bytes: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(bytes)
}

/// A tiktoken-style directory: ranks for `a`, `b`, space, `ab`, ` a`, ` ab`, plus one special.
fn tiktoken_dir(pattern: Option<&str>) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let ranks: Vec<(&[u8], u32)> = vec![
        (b"a", 0),
        (b"b", 1),
        (b" ", 2),
        (b"ab", 3),
        (b" a", 4),
        (b" ab", 5),
    ];
    let model: String = ranks
        .iter()
        .map(|(t, r)| format!("{} {r}\n", b64(t)))
        .collect();
    fs::write(dir.path().join("tiktoken.model"), model).unwrap();
    let mut config = serde_json::json!({
        "added_tokens_decoder": {"6": {"content": "<|end|>", "special": true}},
        "eos_token": "<|end|>",
    });
    if let Some(p) = pattern {
        config["pat_str"] = Value::from(p);
    }
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    dir
}

#[test]
fn tiktoken_loader_unit() {
    let dir = tiktoken_dir(Some(r" ?\p{L}+|\s+"));
    let tok = Tokenizer::from_dir(dir.path()).unwrap();
    assert_eq!(tok.encode("ab ab", false).unwrap(), vec![3, 5]);
    assert_eq!(tok.encode("ab ab", true).unwrap(), vec![3, 5]);
    assert_eq!(tok.encode("b a<|end|>ab", false).unwrap(), vec![1, 4, 6, 3]);
    assert_eq!(tok.decode(&[3, 5, 6], false).unwrap(), "ab ab<|end|>");
    assert_eq!(tok.decode(&[3, 5, 6], true).unwrap(), "ab ab");
    assert_eq!(tok.bos_id, None);
    assert_eq!(tok.eos_ids, vec![6]);
}

#[test]
fn tiktoken_merges_pieces_without_a_whole_rank() {
    let tok = Tokenizer::from_dir(tiktoken_dir(Some(r" ?\p{L}+|\s+")).path()).unwrap();
    assert_eq!(tok.encode("aab", false).unwrap(), vec![0, 3]);
    assert_eq!(tok.encode("abab", false).unwrap(), vec![3, 3]);
    assert_eq!(tok.decode(&[0, 3, 3, 3], false).unwrap(), "aababab");
}

#[test]
fn tiktoken_rejects_bytes_without_a_rank() {
    let tok = Tokenizer::from_dir(tiktoken_dir(Some(r" ?\p{L}+|\s+")).path()).unwrap();
    assert!(matches!(
        tok.encode("c", false),
        Err(TurbonnxError::Model(_))
    ));
    assert!(matches!(
        tok.decode(&[99], false),
        Err(TurbonnxError::Model(_))
    ));
}

fn assert_unsupported_pattern(dir: &Path) {
    match Tokenizer::from_dir(dir) {
        Err(TurbonnxError::Unsupported(m)) => {
            assert_eq!(m, "unsupported: tokenizer pattern in config")
        }
        other => panic!("expected unsupported pattern, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn tiktoken_without_a_usable_pattern_is_unsupported() {
    assert_unsupported_pattern(tiktoken_dir(None).path());
    assert_unsupported_pattern(tiktoken_dir(Some(r"\p{NoSuchClass}+")).path());
}

#[test]
fn tokenizer_json_with_a_pattern_fancy_regex_cannot_compile_is_unsupported() {
    let dir = tempfile::tempdir().unwrap();
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": r"\p{NoSuchClass}+"}, "behavior": "Isolated", "invert": false}
        ]},
        "post_processor": null,
        "decoder": null,
        "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []}
    });
    fs::write(dir.path().join("tokenizer.json"), json.to_string()).unwrap();
    fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
    assert_unsupported_pattern(dir.path());
}

#[test]
fn eos_ids_prefer_generation_config_and_accept_an_int() {
    let dir = tiktoken_dir(Some(r" ?\p{L}+|\s+"));
    fs::write(
        dir.path().join("generation_config.json"),
        r#"{"eos_token_id": 4}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_dir(dir.path()).unwrap().eos_ids, vec![4]);
    fs::write(
        dir.path().join("generation_config.json"),
        r#"{"eos_token_id": [6, 2]}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_dir(dir.path()).unwrap().eos_ids, vec![6, 2]);
}

#[test]
fn eos_ids_fall_back_to_eos_token_when_generation_config_has_null() {
    let dir = tiktoken_dir(Some(r" ?\p{L}+|\s+"));
    fs::write(
        dir.path().join("generation_config.json"),
        r#"{"eos_token_id": null}"#,
    )
    .unwrap();
    assert_eq!(Tokenizer::from_dir(dir.path()).unwrap().eos_ids, vec![6]);
}

#[test]
fn tiktoken_rejects_an_empty_added_token() {
    let dir = tiktoken_dir(None);
    let config = serde_json::json!({
        "added_tokens_decoder": {"6": {"content": "", "special": true}},
        "pat_str": r" ?\p{L}+|\s+",
    });
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    assert!(matches!(
        Tokenizer::from_dir(dir.path()),
        Err(TurbonnxError::Model(_))
    ));
}

#[test]
fn tiktoken_takes_the_longest_added_token_at_the_earliest_position() {
    let dir = tiktoken_dir(None);
    let config = serde_json::json!({
        "added_tokens_decoder": {
            "6": {"content": "<|end|>", "special": true},
            "7": {"content": "<|end|>ab", "special": true},
            "8": {"content": "b<|end|>ab", "special": true},
        },
        "pat_str": r" ?\p{L}+|\s+",
    });
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    let tok = Tokenizer::from_dir(dir.path()).unwrap();
    assert_eq!(
        tok.encode("a<|end|>ab<|end|>b", false).unwrap(),
        vec![0, 7, 6, 1]
    );
    assert_eq!(tok.encode("ab<|end|>ab", false).unwrap(), vec![0, 8]);
}

#[test]
fn tokenizer_json_truncation_and_padding_are_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let json = serde_json::json!({
        "version": "1.0",
        "truncation": {"direction": "Right", "max_length": 4, "strategy": "LongestFirst", "stride": 0},
        "padding": {"strategy": {"Fixed": 8}, "direction": "Right", "pad_to_multiple_of": null,
                    "pad_id": 1, "pad_type_id": 0, "pad_token": "b"},
        "added_tokens": [],
        "normalizer": null,
        "pre_tokenizer": null,
        "post_processor": null,
        "decoder": null,
        "model": {"type": "BPE", "vocab": {"a": 0, "b": 1}, "merges": []}
    });
    fs::write(dir.path().join("tokenizer.json"), json.to_string()).unwrap();
    fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
    let tok = Tokenizer::from_dir(dir.path()).unwrap();
    assert_eq!(tok.encode("aaaaaa", false).unwrap(), vec![0; 6]);
    assert_eq!(tok.encode("a", true).unwrap(), vec![0]);
}

#[test]
fn missing_tokenizer_files_are_a_model_error() {
    let dir = tempfile::tempdir().unwrap();
    assert!(matches!(
        Tokenizer::from_dir(dir.path()),
        Err(TurbonnxError::Model(_))
    ));
}
