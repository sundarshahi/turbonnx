//! `turbonnx fetch`: download a model from the Hugging Face hub into
//! `$TURBONNX_HOME/models/<repo>` (`<repo>@<revision>` for a revision other
//! than `main`, then `-L<N>` for a layer slice).

use std::ops::Range;
use std::path::{Path, PathBuf};

use turbonnx_llm::fetch::{DEFAULT_HUB, FetchSelect, HubClient, fetch};

use crate::CliError;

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
        None => default_dir(&turbonnx_home()?, repo, revision, &select),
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

/// Where a fetch goes without `--out`. A revision is kept to `[A-Za-z0-9._-]`
/// so `refs/pr/1` stays one path part.
fn default_dir(home: &Path, repo: &str, revision: &str, select: &FetchSelect) -> PathBuf {
    let mut name = repo.to_string();
    if revision != "main" {
        name.push('@');
        name.extend(revision.chars().map(|c| {
            if c.is_ascii_alphanumeric() || "._-".contains(c) {
                c
            } else {
                '_'
            }
        }));
    }
    if let FetchSelect::Layers(range) = select {
        name.push_str(&format!("-L{}", range.end));
    }
    home.join("models").join(name)
}

fn turbonnx_home() -> Result<PathBuf, CliError> {
    turbonnx_llm::turbonnx_home()
        .ok_or_else(|| CliError::Runtime("set TURBONNX_HOME or HOME".to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_dir_names_a_revision_other_than_main() {
        let home = Path::new("/h");
        let dir = |rev, select| default_dir(home, "o/m", rev, &select);
        assert_eq!(dir("main", FetchSelect::All), home.join("models/o/m"));
        assert_eq!(dir("main", FetchSelect::NoWeights), home.join("models/o/m"));
        assert_eq!(
            dir("main", FetchSelect::Layers(0..4)),
            home.join("models/o/m-L4")
        );
        assert_eq!(dir("v2.0", FetchSelect::All), home.join("models/o/m@v2.0"));
        assert_eq!(
            dir("refs/pr/1", FetchSelect::Layers(0..2)),
            home.join("models/o/m@refs_pr_1-L2")
        );
    }
}
