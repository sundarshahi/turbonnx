//! Every L1 family end to end against transformers, without downloads: `tools/tiny_llm_models.py`
//! builds a tiny random model per family and dumps its oracle; `turbonnx verify` must pass every
//! layer per row and `turbonnx generate --temperature 0` must reproduce `greedy_ids`, as must
//! `generate --greedy --lookup 15`.
//!
//! Needs tools/.venv (see tools/requirements-llm.txt):
//!     cargo test -p turbonnx-cli --test tiny_parity -- --ignored --nocapture
//! TURBONNX_TINY_DIR=<dir> reuses models already built there (built into it when empty).

use std::path::{Path, PathBuf};
use std::process::Command;

use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

/// tools/tiny_llm_models.py's FAMILIES, in build order.
const FAMILIES: [&str; 10] = [
    "llama",
    "mistral",
    "qwen3",
    "granite",
    "seed_oss",
    "phi3",
    "gemma4_unified",
    "qwen3_bf16",
    "granite_bf16",
    "gemma4_unified_12b_form",
];
/// tools/tiny_llm_models.py's GENERATE.
const GENERATE: &str = "16";

fn repo() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn build_models(dir: &Path) {
    let last = FAMILIES[FAMILIES.len() - 1];
    if dir.join(format!("{last}.oracle.safetensors")).is_file() {
        return;
    }
    let python = repo().join("tools/.venv/bin/python");
    assert!(python.is_file(), "needs {}", python.display());
    let out = Command::new(python)
        .arg("-I")
        .arg(repo().join("tools/tiny_llm_models.py"))
        .arg(dir)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

fn turbonnx(args: &[&str]) -> (bool, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_turbonnx"))
        .args(args)
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn greedy_ids(oracle: &Path) -> Vec<u64> {
    let bytes = std::fs::read(oracle).unwrap();
    let file = SafeTensors::deserialize(&bytes).unwrap();
    let view = file.tensor("greedy_ids").unwrap();
    assert_eq!(view.dtype(), Dtype::I64);
    view.data()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|b| i64::from_le_bytes(*b) as u64)
        .collect()
}

fn ids(v: &Value) -> Vec<u64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap())
        .collect()
}

#[test]
#[ignore = "needs tools/.venv with torch and transformers"]
fn tiny_models_match_transformers() {
    let temp = tempfile::tempdir().unwrap();
    let dir = std::env::var_os("TURBONNX_TINY_DIR")
        .map_or_else(|| temp.path().to_path_buf(), PathBuf::from);
    build_models(&dir);
    let prompt = std::fs::read_to_string(dir.join("prompt.txt")).unwrap();

    let mut failures = Vec::new();
    println!("family                   1 - min cosine   max norm_max_abs   greedy");
    for family in FAMILIES {
        let model = dir.join(family);
        let oracle = dir.join(format!("{family}.oracle.safetensors"));
        let (_, stdout, stderr) = turbonnx(&[
            "verify",
            model.to_str().unwrap(),
            "--oracle",
            oracle.to_str().unwrap(),
            "--json",
        ]);
        let Ok(report) = serde_json::from_str::<Value>(&stdout) else {
            failures.push(format!("{family}: verify: {stderr}"));
            continue;
        };
        let layers = report["layers"].as_array().unwrap();
        let min_cos = layers
            .iter()
            .map(|l| l["cosine"].as_f64().unwrap())
            .fold(f64::INFINITY, f64::min);
        let max_norm = layers
            .iter()
            .map(|l| l["norm_max_abs"].as_f64().unwrap())
            .fold(0.0, f64::max);
        if report["pass"] != Value::Bool(true) {
            failures.push(format!("{family}: verify: {stderr}"));
        }

        // plain, and with prompt lookup (bar ii of G1 Task 9j): both must give the oracle's ids.
        let mut greedy = true;
        for sampling in [&["--temperature", "0"][..], &["--greedy", "--lookup", "15"]] {
            let (ok, stdout, stderr) = turbonnx(
                &[
                    &[
                        "generate",
                        model.to_str().unwrap(),
                        "--prompt",
                        &prompt,
                        "--max-tokens",
                        GENERATE,
                        "--json",
                    ][..],
                    sampling,
                ]
                .concat(),
            );
            let same = if ok {
                let out: Value = serde_json::from_str(&stdout).unwrap();
                let mut got = ids(&out["prompt_ids"]);
                got.extend(ids(&out["ids"]));
                got == greedy_ids(&oracle)
            } else {
                failures.push(format!("{family}: generate {sampling:?}: {stderr}"));
                false
            };
            if !same {
                failures.push(format!(
                    "{family}: greedy ids ({sampling:?}) differ from the oracle's"
                ));
            }
            greedy &= same;
        }
        println!(
            "{family:<24} {:<16.3e} {max_norm:<18.3e} {}",
            1.0 - min_cos,
            if greedy { "equal" } else { "DIFFERS" }
        );
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
