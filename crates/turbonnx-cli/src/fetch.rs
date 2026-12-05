//! `turbonnx fetch`: download a model from the Hugging Face hub into
//! `$TURBONNX_HOME/models/<repo>` (or `<repo>-L<N>` for a layer slice).

use std::ops::Range;
use std::path::PathBuf;

use turbonnx_llm::fetch::{DEFAULT_HUB, FetchSelect, HubClient, fetch};

use crate::CliError;

const DEFAULT_HOME_UNDER_HOME_DIR: &str = ".turbonnx/home";

/// `0..N` with `N >= 1`.
pub(crate) fn parse_layers(arg: &str) -> Result<Range<usize>, String> {
    let (start, end) = arg
        .split_once("..")
        .ok_or_else(|| format!("'{arg}' is not 0..N"))?;
    let end: usize = end.parse().map_err(|_| format!("'{arg}' is not 0..N"))?;
    if start != "0" || end == 0 {
        return Err(format!("'{arg}' must be 0..N with N at least 1"));
    }
    Ok(0..end)
}

pub(crate) fn fetch_cmd(
    repo: &str,
    revision: &str,
    layers: Option<Range<usize>>,
    no_weights: bool,
    out: Option<PathBuf>,
) -> Result<(), CliError> {
    let runtime = |e: turbonnx_llm::TurbonnxError| CliError::Runtime(e.to_string());
    let select = match (layers, no_weights) {
        (Some(range), _) => FetchSelect::Layers(range),
        (None, true) => FetchSelect::NoWeights,
        (None, false) => FetchSelect::All,
    };
    let dest = match out {
        Some(dir) => dir,
        None => {
            let suffix = match &select {
                FetchSelect::Layers(range) => format!("-L{}", range.end),
                _ => String::new(),
            };
            turbonnx_home()?
                .join("models")
                .join(format!("{repo}{suffix}"))
        }
    };
    let client = HubClient::new(DEFAULT_HUB).map_err(runtime)?;
    let summary = fetch(repo, revision, &dest, select, &client).map_err(runtime)?;
    println!(
        "{}: {} files, {} bytes downloaded",
        summary.dir.display(),
        summary.files.len(),
        summary.downloaded_bytes
    );
    Ok(())
}

fn turbonnx_home() -> Result<PathBuf, CliError> {
    if let Some(home) = std::env::var_os("TURBONNX_HOME").filter(|h| !h.is_empty()) {
        return Ok(PathBuf::from(home));
    }
    std::env::var_os("HOME")
        .map(|home| PathBuf::from(home).join(DEFAULT_HOME_UNDER_HOME_DIR))
        .ok_or_else(|| CliError::Runtime("set TURBONNX_HOME or HOME".to_string()))
}
