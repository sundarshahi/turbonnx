//! Real-model parity: every model directory under `$TURBONNX_FIXTURES`
//! (written by `tools/oracle.py` from `tools/fixtures.toml`) runs each of its
//! data sets through `Session`, and every output must match onnxruntime
//! 1.32.0's at the tolerances in that model's `meta.json`.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use common::{assert_close, read_pb};
use turbonnx_onnx::onnx::load_model;
use turbonnx_onnx::{Session, Tensor};

const EXPECTED_MODELS: usize = 10;

/// Sorted subdirectories of `dir` whose name passes `keep`.
fn subdirs(dir: &Path, keep: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {dir:?}: {e}"))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.file_name().and_then(|n| n.to_str()).is_some_and(&keep))
        .collect();
    out.sort();
    out
}

/// Reads the number stored under `key` in `meta.json`. oracle.py writes a
/// flat object of numbers and one string, so a key lookup is enough.
fn meta_number(meta: &str, key: &str, path: &Path) -> f64 {
    let pat = format!("\"{key}\":");
    let start = meta
        .find(&pat)
        .unwrap_or_else(|| panic!("{path:?}: no \"{key}\""))
        + pat.len();
    let rest = &meta[start..];
    let end = rest.find([',', '}']).unwrap_or(rest.len());
    rest[..end]
        .trim()
        .parse()
        .unwrap_or_else(|e| panic!("{path:?}: \"{key}\" is not a number: {e}"))
}

/// Largest element-wise |got - want|, NaN pairs counting as equal. Only for
/// the summary line: `assert_close` does the actual check.
fn max_abs_diff(got: &Tensor, want: &Tensor) -> f64 {
    fn values(t: &Tensor) -> Vec<f64> {
        match t {
            Tensor::F32(a) => a.iter().map(|&v| f64::from(v)).collect(),
            Tensor::F64(a) => a.iter().copied().collect(),
            Tensor::I64(a) => a.iter().map(|&v| v as f64).collect(),
            Tensor::I32(a) => a.iter().map(|&v| f64::from(v)).collect(),
            Tensor::I8(a) => a.iter().map(|&v| f64::from(v)).collect(),
            Tensor::U8(a) => a.iter().map(|&v| f64::from(v)).collect(),
            Tensor::Bool(a) => a.iter().map(|&v| f64::from(u8::from(v))).collect(),
        }
    }
    values(got)
        .iter()
        .zip(values(want))
        .filter(|(g, w)| !(g.is_nan() && w.is_nan()))
        .map(|(g, w)| if g == &w { 0.0 } else { (g - w).abs() })
        .fold(0.0, f64::max)
}

#[test]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test --release --test real_models -- --ignored"]
fn real_models_match_ort() {
    let root = std::env::var_os("TURBONNX_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            panic!(
                "TURBONNX_FIXTURES is unset: point it at the directory tools/oracle.py wrote \
             (default ~/.turbonnx/fixtures)"
            )
        });

    println!(
        "{:<20} {:>4} {:>14} {:>12}",
        "name", "sets", "max_abs_diff", "turbonnx_ms"
    );
    let mut ran = 0;
    for model_dir in subdirs(&root, |_| true) {
        let name = model_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let meta_path = model_dir.join("meta.json");
        let meta =
            fs::read_to_string(&meta_path).unwrap_or_else(|e| panic!("read {meta_path:?}: {e}"));
        let rtol = meta_number(&meta, "rtol", &meta_path);
        let atol = meta_number(&meta, "atol", &meta_path);

        let model = load_model(&model_dir.join("model.onnx"))
            .unwrap_or_else(|e| panic!("{name}: load_model: {e}"));
        let session = Session::new(model).unwrap_or_else(|e| panic!("{name}: Session::new: {e}"));
        let input_names = session.input_names();

        let sets = subdirs(&model_dir, |n| n.starts_with("test_data_set_"));
        assert!(!sets.is_empty(), "{name}: no test_data_set_* directories");

        let mut worst = 0.0f64;
        let mut first_ms = 0.0;
        for (k, set) in sets.iter().enumerate() {
            let feed: Vec<(String, Tensor)> = input_names
                .iter()
                .enumerate()
                .map(|(i, input)| (input.clone(), read_pb(set.join(format!("input_{i}.pb")))))
                .collect();

            let start = Instant::now();
            let outputs = session
                .run(feed)
                .unwrap_or_else(|e| panic!("{name} set {k}: run: {e}"));
            if k == 0 {
                first_ms = start.elapsed().as_secs_f64() * 1000.0;
            }

            for (i, (output, got)) in outputs.iter().enumerate() {
                let want = read_pb(set.join(format!("output_{i}.pb")));
                worst = worst.max(max_abs_diff(got, &want));
                assert_close(
                    &format!("{name} set {k} output_{i} '{output}'"),
                    got,
                    &want,
                    rtol,
                    atol,
                );
            }
        }

        println!(
            "{name:<20} {:>4} {worst:>14.3e} {first_ms:>12.1}",
            sets.len()
        );
        ran += 1;
    }

    assert_eq!(
        ran, EXPECTED_MODELS,
        "expected {EXPECTED_MODELS} model directories in {root:?}"
    );
}
