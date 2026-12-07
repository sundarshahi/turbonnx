//! Real checkpoints against transformers: for every model in tools/llm_models.toml, each
//! prompt's oracle dump must pass `verify::compare` on every layer, per token row; with
//! `generate = N`, N plain-argmax tokens from the oracle's prompt ids must equal its
//! `greedy_ids`. See tools/llm_models.toml for where the models and dumps live.
//!
//!     cargo test --release -p turbonnx-llm --test llm_models -- --ignored --nocapture
//!
//! Every listed model must be present unless TURBONNX_LLM_MODELS names the ones to run
//! (comma-separated), so the models can be fetched, checked and deleted one at a time.

use std::path::{Path, PathBuf};

use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use sha2::{Digest, Sha256};
use turbonnx_llm::verify::compare;
use turbonnx_llm::{Decoder, Sampler, SamplerConfig};

/// What every dump must have been made with.
const TRANSFORMERS: &str = "5.26.0";

#[derive(Default, Debug)]
struct Model {
    name: String,
    repo: String,
    layers: usize,
    prompts: Vec<String>,
    generate: usize,
    low_memory: bool,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn unquote(v: &str) -> Result<String, String> {
    v.trim()
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .map(str::to_string)
        .ok_or_else(|| format!("expected a string, got {v}"))
}

// ponytail: reads only the manifest's own shape ([[model]] tables of string, integer, bool and
// string-array keys); a toml crate is worth it once a second manifest needs more.
fn parse_manifest(text: &str) -> Result<Vec<Model>, String> {
    let mut models: Vec<Model> = Vec::new();
    let mut keys: Vec<&str> = Vec::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[model]]" {
            models.push(Model::default());
            keys.clear();
            continue;
        }
        let (key, value) = line
            .split_once('=')
            .ok_or_else(|| format!("not key = value: {line}"))?;
        let m = models
            .last_mut()
            .ok_or_else(|| format!("{line} before any [[model]]"))?;
        if keys.contains(&key.trim()) {
            return Err(format!("{} given twice in one row", key.trim()));
        }
        keys.push(key.trim());
        let int = |v: &str| {
            v.trim()
                .parse()
                .map_err(|_| format!("not a number: {line}"))
        };
        match key.trim() {
            "name" => m.name = unquote(value)?,
            "repo" => m.repo = unquote(value)?,
            "layers" => m.layers = int(value)?,
            "generate" => m.generate = int(value)?,
            "low_memory" => {
                m.low_memory = value
                    .trim()
                    .parse()
                    .map_err(|_| format!("not a bool: {line}"))?
            }
            "prompts" => {
                let list = value
                    .trim()
                    .strip_prefix('[')
                    .and_then(|v| v.strip_suffix(']'))
                    .ok_or_else(|| format!("not a list: {line}"))?;
                m.prompts = list
                    .split(',')
                    .filter(|p| !p.trim().is_empty())
                    .map(unquote)
                    .collect::<Result<_, _>>()?;
            }
            other => return Err(format!("unknown key {other}")),
        }
    }
    if models.is_empty() {
        return Err("no [[model]] rows".to_string());
    }
    for (i, m) in models.iter().enumerate() {
        if m.name.is_empty() || m.repo.is_empty() || m.prompts.is_empty() {
            return Err(format!("row {i} needs a name, a repo and prompts: {m:?}"));
        }
        if models[..i].iter().any(|o| o.name == m.name) {
            return Err(format!("{} is listed twice", m.name));
        }
    }
    Ok(models)
}

/// What is wrong with a dump's `oracle` metadata for this model and prompt file, if anything.
fn metadata_problems(
    meta: &Value,
    config_sha256: &str,
    low_memory: bool,
    prompt: (&str, &str),
) -> Vec<String> {
    let (prompt_file, prompt_sha256) = prompt;
    let mut problems = Vec::new();
    for (key, want) in [
        ("transformers", Value::from(TRANSFORMERS)),
        ("dtype", Value::from("float32")),
        ("attn_implementation", Value::from("eager")),
        ("config_sha256", Value::from(config_sha256)),
        ("low_memory", Value::from(low_memory)),
        ("prompt_file", Value::from(prompt_file)),
        ("prompt_sha256", Value::from(prompt_sha256)),
    ] {
        // Dumps from before the low-memory path have no key; they were all plain. Dumps from
        // before the prompt keys cannot be checked against their prompt file here.
        let got = match (key, meta.get(key)) {
            ("low_memory", None) => &Value::Bool(false),
            ("prompt_file" | "prompt_sha256", None) => &want,
            (_, Some(v)) => v,
            (_, None) => &Value::Null,
        };
        if *got != want {
            problems.push(format!("{key} is {got}, expected {want}"));
        }
    }
    problems
}

/// Why the greedy ids fail the check, if they do: they must equal the oracle's and hold all
/// `generate` new tokens, unless both sides stopped at the same end-of-sequence id.
fn greedy_problem(
    prompt_len: usize,
    got: &[u32],
    want: &[u32],
    generate: usize,
    eos_ids: &[u32],
) -> Option<String> {
    if got != want {
        let at = got.iter().zip(want).take_while(|(a, b)| a == b).count();
        return Some(format!(
            "greedy ids differ from the oracle's at position {at} (got {} ids, want {})",
            got.len(),
            want.len()
        ));
    }
    let new = want.len().saturating_sub(prompt_len);
    let eos_stop = new > 0 && want.last().is_some_and(|id| eos_ids.contains(id));
    if new == generate || (new < generate && eos_stop) {
        return None;
    }
    Some(format!(
        "the oracle holds {new} new tokens, expected {generate} or an end-of-sequence stop"
    ))
}

fn oracle_metadata(bytes: &[u8]) -> Value {
    let (_, meta) = SafeTensors::read_metadata(bytes).unwrap();
    let text = meta
        .metadata()
        .as_ref()
        .and_then(|m| m.get("oracle"))
        .expect("oracle metadata");
    serde_json::from_str(text).unwrap()
}

fn token_ids(file: &SafeTensors, name: &str) -> Vec<u32> {
    let view = file.tensor(name).unwrap();
    assert_eq!(view.dtype(), Dtype::I64);
    view.data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| u32::try_from(i64::from_le_bytes(*b)).unwrap())
        .collect()
}

#[test]
#[ignore = "needs the checkpoints and oracle dumps under $TURBONNX_HOME"]
fn llm_models_match_hf() {
    let home = turbonnx_llm::turbonnx_home().expect("TURBONNX_HOME or HOME");
    let only: Option<Vec<String>> = std::env::var("TURBONNX_LLM_MODELS")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
    let text = std::fs::read_to_string(repo_root().join("tools/llm_models.toml")).unwrap();
    let models = parse_manifest(&text).unwrap_or_else(|e| panic!("tools/llm_models.toml: {e}"));
    if let Some(only) = &only {
        for name in only {
            assert!(
                models.iter().any(|m| &m.name == name),
                "{name} is not in tools/llm_models.toml"
            );
        }
    }
    let mut failures = Vec::new();
    let mut compared = 0;
    println!(
        "model            layers prompt 1 - min cosine  max norm_max_abs  worst cosine at          worst norm at            greedy"
    );
    for m in &models {
        if only.as_ref().is_some_and(|o| !o.contains(&m.name)) {
            continue;
        }
        let rel = if m.layers == 0 {
            m.repo.clone()
        } else {
            format!("{}-L{}", m.repo, m.layers)
        };
        let dir = home.join("models").join(&rel);
        let decoder = match Decoder::load(&dir) {
            Ok(d) => d,
            Err(e) => {
                failures.push(format!("{}: load {}: {e}", m.name, dir.display()));
                continue;
            }
        };
        let config_sha256: String = Sha256::digest(std::fs::read(dir.join("config.json")).unwrap())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        let layers = if m.layers == 0 {
            "all".to_string()
        } else {
            format!("0..{}", m.layers)
        };
        for p in &m.prompts {
            let oracle = home
                .join("oracle")
                .join(&rel)
                .join(format!("parity.{p}.safetensors"));
            let report = match compare(&decoder, &oracle) {
                Ok(r) => r,
                Err(e) => {
                    failures.push(format!("{} {p}: {e}", m.name));
                    continue;
                }
            };
            compared += 1;
            let bytes = std::fs::read(&oracle).unwrap();
            let prompt_file = format!("{p}.txt");
            let prompt_sha256: String = Sha256::digest(
                std::fs::read(repo_root().join("tools/llm_prompts").join(&prompt_file)).unwrap(),
            )
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
            let meta = oracle_metadata(&bytes);
            let prompt = (prompt_file.as_str(), prompt_sha256.as_str());
            for problem in metadata_problems(&meta, &config_sha256, m.low_memory, prompt) {
                failures.push(format!("{} {p}: oracle metadata: {problem}", m.name));
            }
            let worst_cos = report
                .layers
                .iter()
                .min_by(|a, b| a.cosine.total_cmp(&b.cosine))
                .unwrap();
            let worst_norm = report
                .layers
                .iter()
                .max_by(|a, b| a.norm_max_abs.total_cmp(&b.norm_max_abs))
                .unwrap();
            for l in report.layers.iter().filter(|l| !l.passes()) {
                failures.push(format!(
                    "{} {p}: {} row {} cosine {} norm_max_abs {}",
                    m.name, l.name, l.worst_row, l.cosine, l.norm_max_abs
                ));
            }

            let greedy = if m.generate == 0 {
                "-"
            } else {
                let file = SafeTensors::deserialize(&bytes).unwrap();
                let (prompt, want) = (token_ids(&file, "ids"), token_ids(&file, "greedy_ids"));
                let text =
                    std::fs::read_to_string(repo_root().join(format!("tools/llm_prompts/{p}.txt")))
                        .unwrap();
                if decoder.tokenizer().unwrap().encode(&text, true).unwrap() != prompt {
                    failures.push(format!(
                        "{} {p}: prompt ids differ from the oracle's",
                        m.name
                    ));
                }
                let mut sampler = Sampler::new(SamplerConfig {
                    temperature: 0.0,
                    top_k: 0,
                    top_p: 1.0,
                    min_p: 0.0,
                    repetition_penalty: 1.0,
                    seed: 0,
                })
                .unwrap();
                let generation = decoder
                    .generate(&prompt, m.generate, &mut sampler, |_| Ok(()))
                    .unwrap();
                let mut got = prompt.clone();
                got.extend(&generation.ids);
                let eos = &decoder.tokenizer().unwrap().eos_ids;
                match greedy_problem(prompt.len(), &got, &want, m.generate, eos) {
                    None => "equal",
                    Some(problem) => {
                        failures.push(format!("{} {p}: {problem}", m.name));
                        "FAILS"
                    }
                }
            };
            let at =
                |l: &turbonnx_llm::verify::LayerDiff| format!("{} row {}", l.name, l.worst_row);
            println!(
                "{:<16} {layers:<6} {p:<6} {:<15.3e} {:<17.3e} {:<24} {:<24} {greedy}",
                m.name,
                1.0 - worst_cos.cosine,
                worst_norm.norm_max_abs,
                at(worst_cos),
                at(worst_norm),
            );
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
    assert!(compared > 0, "no oracle dump was compared");
}

#[test]
fn the_manifest_parses_and_every_row_has_prompts() {
    let text = std::fs::read_to_string(repo_root().join("tools/llm_models.toml")).unwrap();
    let models = parse_manifest(&text).unwrap();
    assert!(models.iter().all(|m| !m.prompts.is_empty()));
}

#[test]
fn a_manifest_without_rows_or_prompts_is_refused() {
    let row = "[[model]]\nname = \"q\"\nrepo = \"o/q\"\nlayers = 0\n";
    for text in [
        "",
        "# only a comment\n",
        row,
        &format!("{row}prompts = []\n"),
        "[[model]]\nrepo = \"o/q\"\nprompts = [\"en\"]\n",
        &format!("{row}prompts = [\"en\"]\n{row}prompts = [\"en\"]\n"),
        &format!("{row}prompts = [\"en\"]\nlayers = 2\n"),
    ] {
        assert!(parse_manifest(text).is_err(), "{text:?}");
    }
    let ok = parse_manifest(&format!(
        "{row}prompts = [\"en\", \"ne\"]\nlow_memory = true\n"
    ));
    let ok = ok.unwrap();
    assert_eq!(ok[0].prompts, ["en", "ne"]);
    assert!(ok[0].low_memory);
}

#[test]
fn greedy_needs_every_token_or_the_same_eos_stop() {
    let eos = [9];
    let prompt = [1, 2];
    // All 3 new tokens, equal.
    assert_eq!(
        greedy_problem(2, &[1, 2, 5, 6, 7], &[1, 2, 5, 6, 7], 3, &eos),
        None
    );
    // Both stopped at the same EOS after 2 of 3.
    assert_eq!(
        greedy_problem(2, &[1, 2, 5, 9], &[1, 2, 5, 9], 3, &eos),
        None
    );
    // A dump made with fewer tokens, no EOS: equal ids are not enough.
    assert!(greedy_problem(prompt.len(), &[1, 2, 5], &[1, 2, 5], 3, &eos).is_some());
    // No new tokens at all.
    assert!(greedy_problem(prompt.len(), &[1, 2], &[1, 2], 3, &eos).is_some());
    // Different ids.
    assert!(greedy_problem(2, &[1, 2, 5, 6, 8], &[1, 2, 5, 6, 7], 3, &eos).is_some());
}

#[test]
fn metadata_must_name_the_reference_setup() {
    let good = serde_json::json!({"transformers": "5.26.0", "dtype": "float32",
        "attn_implementation": "eager", "config_sha256": "ab", "low_memory": false,
        "prompt_file": "en.txt", "prompt_sha256": "ef"});
    let p = ("en.txt", "ef");
    assert!(metadata_problems(&good, "ab", false, p).is_empty());
    let mut old = good.clone();
    old.as_object_mut().unwrap().remove("low_memory");
    assert!(metadata_problems(&old, "ab", false, p).is_empty());
    assert_eq!(metadata_problems(&old, "ab", true, p).len(), 1);
    for (key, value) in [
        ("transformers", "5.25.0"),
        ("dtype", "bfloat16"),
        ("attn_implementation", "sdpa"),
        ("config_sha256", "cd"),
        ("prompt_file", "ne.txt"),
        ("prompt_sha256", "00"),
    ] {
        let mut bad = good.clone();
        bad[key] = Value::from(value);
        assert_eq!(metadata_problems(&bad, "ab", false, p).len(), 1, "{key}");
        if key.starts_with("prompt") {
            continue;
        }
        let mut missing = good.clone();
        missing.as_object_mut().unwrap().remove(key);
        assert_eq!(
            metadata_problems(&missing, "ab", false, p).len(),
            1,
            "{key}"
        );
    }
    let mut low = good.clone();
    low["low_memory"] = Value::Bool(true);
    assert!(metadata_problems(&low, "ab", true, p).is_empty());
    assert_eq!(metadata_problems(&low, "ab", false, p).len(), 1);
}
