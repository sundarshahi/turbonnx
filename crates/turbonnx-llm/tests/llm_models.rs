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
use turbonnx_llm::verify::compare;
use turbonnx_llm::{Decoder, Sampler, SamplerConfig};

#[derive(Default)]
struct Model {
    name: String,
    repo: String,
    layers: usize,
    prompts: Vec<String>,
    generate: usize,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn unquote(v: &str) -> String {
    v.trim()
        .strip_prefix('"')
        .and_then(|v| v.strip_suffix('"'))
        .unwrap_or_else(|| panic!("expected a string, got {v}"))
        .to_string()
}

// ponytail: reads only the manifest's own shape ([[model]] tables of string, integer and
// string-array keys); a toml crate is worth it once a second manifest needs more.
fn manifest() -> Vec<Model> {
    let text = std::fs::read_to_string(repo_root().join("tools/llm_models.toml")).unwrap();
    let mut models: Vec<Model> = Vec::new();
    for line in text.lines().map(str::trim) {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[model]]" {
            models.push(Model::default());
            continue;
        }
        let (key, value) = line.split_once('=').expect("key = value");
        let m = models.last_mut().expect("a key before [[model]]");
        match key.trim() {
            "name" => m.name = unquote(value),
            "repo" => m.repo = unquote(value),
            "layers" => m.layers = value.trim().parse().unwrap(),
            "generate" => m.generate = value.trim().parse().unwrap(),
            "prompts" => {
                let list = value
                    .trim()
                    .strip_prefix('[')
                    .unwrap()
                    .strip_suffix(']')
                    .unwrap();
                m.prompts = list.split(',').map(unquote).collect();
            }
            other => panic!("unknown key {other}"),
        }
    }
    models
}

fn greedy_ids(oracle: &Path) -> (Vec<u32>, Vec<u32>) {
    let bytes = std::fs::read(oracle).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let read = |name: &str| -> Vec<u32> {
        let view = file.tensor(name).unwrap();
        assert_eq!(view.dtype(), Dtype::I64);
        view.data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| u32::try_from(i64::from_le_bytes(*b)).unwrap())
            .collect()
    };
    (read("ids"), read("greedy_ids"))
}

#[test]
#[ignore = "needs the checkpoints and oracle dumps under $TURBONNX_HOME"]
fn llm_models_match_hf() {
    let home = turbonnx_llm::turbonnx_home().expect("TURBONNX_HOME or HOME");
    let only: Option<Vec<String>> = std::env::var("TURBONNX_LLM_MODELS")
        .ok()
        .map(|v| v.split(',').map(|s| s.trim().to_string()).collect());
    let models = manifest();
    if let Some(only) = &only {
        for name in only {
            assert!(
                models.iter().any(|m| &m.name == name),
                "{name} is not in tools/llm_models.toml"
            );
        }
    }
    let mut failures = Vec::new();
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
                let (prompt, want) = greedy_ids(&oracle);
                let text =
                    std::fs::read_to_string(repo_root().join(format!("tools/llm_prompts/{p}.txt")))
                        .unwrap();
                if decoder.tokenizer().encode(&text, true).unwrap() != prompt {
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
                let mut got = prompt;
                got.extend(&generation.ids);
                if got == want {
                    "equal"
                } else {
                    let at = got.iter().zip(&want).take_while(|(a, b)| a == b).count();
                    failures.push(format!(
                        "{} {p}: greedy ids differ from the oracle's at position {at} (got {} ids, want {})",
                        m.name,
                        got.len(),
                        want.len()
                    ));
                    "DIFFERS"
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
}
