//! Per-layer comparison of captured activations against a reference dump written by
//! `tools/llm_oracle.py dump`.

use std::collections::BTreeMap;
use std::path::Path;

use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

use crate::{Result, TurbonnxError};

/// A layer passes when its cosine similarity to the reference is at least this...
pub const MIN_COSINE: f64 = 0.9999;
/// ...and `max|a-b| / max|b|` is at most this.
pub const MAX_NORM_MAX_ABS: f64 = 1e-3;

#[derive(Debug, Clone, PartialEq)]
pub struct LayerDiff {
    pub name: String,
    pub cosine: f64,
    pub max_abs: f64,
    pub norm_max_abs: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct VerifyReport {
    pub layers: Vec<LayerDiff>,
    pub pass: bool,
}

impl LayerDiff {
    pub fn passes(&self) -> bool {
        within_bar(self.cosine, self.norm_max_abs)
    }
}

/// Written as `>=` / `<=` so a NaN metric compares false and fails the layer.
fn within_bar(cosine: f64, norm_max_abs: f64) -> bool {
    cosine >= MIN_COSINE && norm_max_abs <= MAX_NORM_MAX_ABS
}

/// Oracle tensors that are token ids, not activations.
const NOT_COMPARED: [&str; 2] = ["ids", "greedy_ids"];

/// Compares each captured activation (flattened, in capture order) with the oracle tensor of
/// the same name. Every oracle tensor except `ids` and `greedy_ids` must be captured, and
/// every captured name must be in the oracle.
pub fn compare_layers(captured: &[(String, Vec<f32>)], oracle: &Path) -> Result<VerifyReport> {
    let bytes = std::fs::read(oracle)?;
    let file = SafeTensors::deserialize(&bytes).map_err(|e| {
        TurbonnxError::Model(format!("corrupt oracle file {}: {e}", oracle.display()))
    })?;
    let mut expected: BTreeMap<String, TensorView> = file
        .tensors()
        .into_iter()
        .filter(|(name, _)| !NOT_COMPARED.contains(&name.as_str()))
        .collect();

    let mut layers = Vec::with_capacity(captured.len());
    for (name, got) in captured {
        let view = expected
            .remove(name)
            .ok_or_else(|| TurbonnxError::Model(format!("oracle has no tensor {name}")))?;
        if view.dtype() != Dtype::F32 {
            return Err(TurbonnxError::Type(format!(
                "oracle tensor {name} is {:?}, expected F32",
                view.dtype()
            )));
        }
        let want: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        if want.len() != got.len() {
            return Err(TurbonnxError::Shape(format!(
                "{name}: captured {} values, oracle has {}",
                got.len(),
                want.len()
            )));
        }
        layers.push(diff(name, got, &want));
    }
    if let Some(name) = expected.keys().next() {
        return Err(TurbonnxError::Model(format!(
            "oracle tensor {name} was not captured"
        )));
    }
    let pass = layers.iter().all(LayerDiff::passes);
    Ok(VerifyReport { layers, pass })
}

fn diff(name: &str, got: &[f32], want: &[f32]) -> LayerDiff {
    let (mut dot, mut got_sq, mut want_sq) = (0f64, 0f64, 0f64);
    let (mut max_abs, mut max_ref) = (0f64, 0f64);
    for (&a, &b) in got.iter().zip(want) {
        let (a, b) = (f64::from(a), f64::from(b));
        dot += a * b;
        got_sq += a * a;
        want_sq += b * b;
        max_abs = nan_max(max_abs, (a - b).abs());
        max_ref = nan_max(max_ref, b.abs());
    }
    let cosine = if got_sq == 0.0 && want_sq == 0.0 {
        1.0
    } else {
        dot / (got_sq.sqrt() * want_sq.sqrt())
    };
    let norm_max_abs = if max_ref == 0.0 {
        if max_abs == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        max_abs / max_ref
    };
    LayerDiff {
        name: name.to_string(),
        cosine,
        max_abs,
        norm_max_abs,
    }
}

/// `f64::max` drops NaN; this keeps it, so a NaN element shows in the report.
fn nan_max(max: f64, x: f64) -> f64 {
    if x.is_nan() || x > max { x } else { max }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes an oracle file holding `layers` as f32 tensors plus integer `ids` and
    /// `greedy_ids`, which compare_layers must skip.
    fn oracle(dir: &tempfile::TempDir, layers: &[(&str, Vec<f32>)]) -> std::path::PathBuf {
        let ids: Vec<u8> = [1i64, 2, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
        let greedy: Vec<u8> = [1i64, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bytes: Vec<(String, Vec<u8>, usize)> = layers
            .iter()
            .map(|(name, v)| {
                let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                (name.to_string(), b, v.len())
            })
            .collect();
        let mut views = vec![
            (
                "ids".to_string(),
                TensorView::new(Dtype::I64, vec![3], &ids).unwrap(),
            ),
            (
                "greedy_ids".to_string(),
                TensorView::new(Dtype::I64, vec![4], &greedy).unwrap(),
            ),
        ];
        for (name, b, n) in &bytes {
            views.push((
                name.clone(),
                TensorView::new(Dtype::F32, vec![*n], b).unwrap(),
            ));
        }
        let path = dir.path().join("oracle.safetensors");
        safetensors::serialize_to_file(views, None, &path).unwrap();
        path
    }

    fn ramp(n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|i| scale * ((i as f32) * 0.37).sin()).collect()
    }

    fn captured(layers: &[(&str, Vec<f32>)]) -> Vec<(String, Vec<f32>)> {
        layers
            .iter()
            .map(|(n, v)| (n.to_string(), v.clone()))
            .collect()
    }

    fn standard() -> Vec<(&'static str, Vec<f32>)> {
        vec![
            ("embed", ramp(64, 0.5)),
            ("layer.0", ramp(64, 2.0)),
            ("layer.1", ramp(64, 3.0)),
            ("final_norm", ramp(64, 1.0)),
            ("logits", ramp(32, 8.0)),
        ]
    }

    fn one(got: Vec<f32>, want: Vec<f32>) -> LayerDiff {
        let dir = tempfile::tempdir().unwrap();
        let path = oracle(&dir, &[("layer.0", want)]);
        let report = compare_layers(&[("layer.0".to_string(), got)], &path).unwrap();
        assert_eq!(report.layers.len(), 1);
        assert_eq!(report.pass, report.layers[0].passes());
        report.layers[0].clone()
    }

    #[test]
    fn identical_passes() {
        let dir = tempfile::tempdir().unwrap();
        let layers = standard();
        let path = oracle(&dir, &layers);
        let report = compare_layers(&captured(&layers), &path).unwrap();
        assert!(report.pass);
        let names: Vec<&str> = report.layers.iter().map(|l| l.name.as_str()).collect();
        assert_eq!(
            names,
            ["embed", "layer.0", "layer.1", "final_norm", "logits"]
        );
        for l in &report.layers {
            assert!((l.cosine - 1.0).abs() < 1e-12, "{l:?}");
            assert_eq!(l.max_abs, 0.0, "{}", l.name);
            assert_eq!(l.norm_max_abs, 0.0, "{}", l.name);
        }
    }

    #[test]
    fn report_flags_bad_layer() {
        let dir = tempfile::tempdir().unwrap();
        let layers = standard();
        let path = oracle(&dir, &layers);
        let mut got = captured(&layers);
        // layer.1: one element off by 1% of the layer's largest magnitude.
        let max = got[2].1.iter().fold(0f32, |m, x| m.max(x.abs()));
        got[2].1[5] += 0.01 * max;
        let report = compare_layers(&got, &path).unwrap();
        assert!(!report.pass);
        let bad: Vec<&str> = report
            .layers
            .iter()
            .filter(|l| !l.passes())
            .map(|l| l.name.as_str())
            .collect();
        assert_eq!(bad, ["layer.1"]);
        let l = &report.layers[2];
        assert!((l.norm_max_abs - 0.01).abs() < 1e-6, "{l:?}");
        assert!(l.cosine > MIN_COSINE, "the norm bar alone fails it: {l:?}");
    }

    #[test]
    fn bar_is_inclusive_and_needs_both() {
        assert!(within_bar(MIN_COSINE, MAX_NORM_MAX_ABS));
        assert!(within_bar(1.0, 0.0));
        assert!(!within_bar(MIN_COSINE.next_down(), 0.0));
        assert!(!within_bar(1.0, MAX_NORM_MAX_ABS.next_up()));
        assert!(!within_bar(f64::NAN, 0.0));
        assert!(!within_bar(1.0, f64::NAN));
        assert!(!within_bar(1.0, f64::INFINITY));
        assert!(!within_bar(f64::NEG_INFINITY, 0.0));
    }

    #[test]
    fn cosine_alone_fails_and_sums_in_f64() {
        // Every element is within 1e-4 of the reference, so the norm bar passes, but the
        // 1e-8 squares vanish beside 1.0 in an f32 sum: only an f64 sum sees cosine ≈ 0.9995.
        let n = 100_000;
        let mut want = vec![0f32; n];
        want[0] = 1.0;
        let mut got = vec![1e-4f32; n];
        got[0] = 1.0;
        let l = one(got, want);
        assert!(l.norm_max_abs <= MAX_NORM_MAX_ABS, "{l:?}");
        assert!((l.cosine - 1.0 / 1.001f64.sqrt()).abs() < 1e-6, "{l:?}");
        assert!(!l.passes());
    }

    #[test]
    fn nan_or_inf_fails() {
        let base = ramp(16, 1.0);
        for (side, bad) in [
            ("got", f32::NAN),
            ("got", f32::INFINITY),
            ("want", f32::NAN),
            ("want", f32::NEG_INFINITY),
        ] {
            let mut got = base.clone();
            let mut want = base.clone();
            let target = if side == "got" { &mut got } else { &mut want };
            target[3] = bad;
            let l = one(got, want);
            assert!(!l.passes(), "{side} {bad}: {l:?}");
        }
        // The same non-finite value on both sides is still a failure, not a match.
        let mut both = base.clone();
        both[3] = f32::INFINITY;
        assert!(!one(both.clone(), both).passes());
    }

    #[test]
    fn zero_reference_passes_only_on_exact_zero() {
        let l = one(vec![0.0; 8], vec![0.0; 8]);
        assert!(l.passes(), "{l:?}");
        assert_eq!(l.norm_max_abs, 0.0);
        let mut got = vec![0.0; 8];
        got[2] = 1e-30;
        assert!(!one(got, vec![0.0; 8]).passes());
    }

    #[test]
    fn missing_names_are_model_errors() {
        let dir = tempfile::tempdir().unwrap();
        let layers = standard();
        let path = oracle(&dir, &layers);

        let mut got = captured(&layers);
        got.remove(2);
        match compare_layers(&got, &path) {
            Err(TurbonnxError::Model(m)) => assert!(m.contains("layer.1"), "{m}"),
            other => panic!("expected Model error naming layer.1, got {other:?}"),
        }

        let mut got = captured(&layers);
        got.push(("layer.2".to_string(), ramp(64, 1.0)));
        match compare_layers(&got, &path) {
            Err(TurbonnxError::Model(m)) => assert!(m.contains("layer.2"), "{m}"),
            other => panic!("expected Model error naming layer.2, got {other:?}"),
        }
    }

    #[test]
    fn length_mismatch_is_shape_error() {
        let dir = tempfile::tempdir().unwrap();
        let layers = standard();
        let path = oracle(&dir, &layers);
        let mut got = captured(&layers);
        got[1].1.pop();
        match compare_layers(&got, &path) {
            Err(TurbonnxError::Shape(m)) => assert!(m.contains("layer.0"), "{m}"),
            other => panic!("expected Shape error, got {other:?}"),
        }
    }

    #[test]
    fn non_f32_oracle_tensor_is_type_error() {
        let dir = tempfile::tempdir().unwrap();
        let half: Vec<u8> = [0u16; 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let path = dir.path().join("oracle.safetensors");
        let views = vec![(
            "layer.0".to_string(),
            TensorView::new(Dtype::F16, vec![4], &half).unwrap(),
        )];
        safetensors::serialize_to_file(views, None, &path).unwrap();
        match compare_layers(&[("layer.0".to_string(), vec![0.0; 4])], &path) {
            Err(TurbonnxError::Type(m)) => assert!(m.contains("layer.0"), "{m}"),
            other => panic!("expected Type error, got {other:?}"),
        }
    }

    #[test]
    fn corrupt_oracle_is_model_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oracle.safetensors");
        std::fs::write(&path, b"not a safetensors file").unwrap();
        assert!(matches!(
            compare_layers(&[], &path),
            Err(TurbonnxError::Model(_))
        ));
    }
}
