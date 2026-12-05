//! `turbonnx run`: feed `.pb` tensors through a model and write its
//! outputs as `.pb` files.

use std::path::{Path, PathBuf};

use turbonnx_onnx::onnx;
use turbonnx_onnx::{Session, Tensor};

use crate::CliError;

pub(crate) fn run_cmd(
    model_path: &Path,
    feeds: &[(String, PathBuf)],
    out: &Path,
) -> Result<(), CliError> {
    let model = onnx::load_model(model_path)?;
    let session = Session::new(model)?;

    let mut feed = Vec::with_capacity(feeds.len());
    for (name, file) in feeds {
        let bytes = std::fs::read(file)
            .map_err(|e| CliError::Runtime(format!("reading input {file:?}: {e}")))?;
        let tensor = Tensor::from_pb_bytes(&bytes)
            .map_err(|e| CliError::Runtime(format!("decoding input {file:?}: {e}")))?;
        feed.push((name.clone(), tensor));
    }

    let outputs = session.run(feed)?;

    // An empty output name maps to an empty file stem (`map_output_filename`
    // is per-character, so it never collapses a non-empty name to one) --
    // still inside `--out`, but a hidden `<out>/.pb` file is a surprise, not
    // a sensible result. Caught before any other output is written, not
    // just skipped, so a model that produces one doesn't half-write its
    // outputs.
    if outputs.iter().any(|(name, _)| name.is_empty()) {
        return Err(CliError::Runtime(
            "a graph output has an empty name; refusing to write it".to_string(),
        ));
    }

    // Every output name is mapped to a filesystem-safe filename *before*
    // anything is written, and checked for collisions up front, so a
    // colliding pair of outputs errors out (exit 1) without silently
    // overwriting one with the other, or writing anything at all.
    let mapped_names: Vec<String> = outputs
        .iter()
        .map(|(name, _)| map_output_filename(name))
        .collect();
    // Keyed case-insensitively: on a case-insensitive filesystem (macOS
    // APFS, Windows NTFS) `Y.pb` and `y.pb` are the same file.
    let mut seen: std::collections::HashMap<String, &str> = std::collections::HashMap::new();
    for ((name, _), mapped) in outputs.iter().zip(&mapped_names) {
        if let Some(first_name) = seen.insert(mapped.to_ascii_lowercase(), name.as_str()) {
            return Err(CliError::Runtime(format!(
                "outputs '{first_name}' and '{name}' both map to the file name '{mapped}.pb'"
            )));
        }
    }

    std::fs::create_dir_all(out)
        .map_err(|e| CliError::Runtime(format!("creating out dir {out:?}: {e}")))?;

    for ((name, tensor), mapped) in outputs.iter().zip(&mapped_names) {
        let path = out.join(format!("{mapped}.pb"));
        std::fs::write(&path, tensor.to_pb_bytes(name))
            .map_err(|e| CliError::Runtime(format!("writing output {path:?}: {e}")))?;
    }
    Ok(())
}

/// Every character outside `[A-Za-z0-9._-]` becomes `_`, so an output name
/// like `/model/Add_output_0` or `../x` can never escape `--out` (no `/`
/// survives, and `..` becomes `.._`, no longer a parent-dir component).
fn map_output_filename(name: &str) -> String {
    name.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// clap's `--input` parser: a malformed value is a usage error (exit 2).
pub(crate) fn parse_input(arg: &str) -> Result<(String, PathBuf), String> {
    arg.split_once('=')
        .map(|(name, file)| (name.to_string(), PathBuf::from(file)))
        .ok_or_else(|| format!("'{arg}' is not NAME=FILE (missing '=')"))
}
