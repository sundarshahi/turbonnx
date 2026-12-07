//! Per-layer comparison of captured activations against a reference dump written by
//! `tools/llm_oracle.py dump`.

use std::collections::BTreeMap;
use std::path::Path;

use safetensors::tensor::TensorView;
use safetensors::{Dtype, SafeTensors};

use crate::{Decoder, KvCache, Result, TurbonnxError};

/// A layer passes when, for every row (token), the cosine similarity to the reference is at
/// least this...
pub const MIN_COSINE: f64 = 0.9999;
/// ...and `max|a-b| / max|b|` over that row is at most this.
pub const MAX_NORM_MAX_ABS: f64 = 1e-3;

/// A compared tensor is judged row by row: a row is the oracle shape's last dimension (one
/// token's hidden state; the whole `[V]` logits vector is one row). Judging the flattened
/// tensor would let a first-token "massive activation" set max|b| and dominate |b|², hiding
/// large errors on every other token.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerDiff {
    pub name: String,
    /// Cosine of the worst row.
    pub cosine: f64,
    /// max|a-b| over the whole tensor.
    pub max_abs: f64,
    /// `max|a-b| / max|b|` of the worst row.
    pub norm_max_abs: f64,
    /// Index of the worst row: a failing row whenever any row fails.
    pub worst_row: usize,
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
///
/// Blind spot: on a row that carries a massive activation (an attention-sink token), the sink
/// dims set max|b_row| and dominate |b_row|², so an error confined to that row's other dims can
/// pass. Later layers (where attention spreads it to other tokens' rows) and the 64-token
/// greedy check are the backstop; `final_norm` and the last layer have no later layer.
fn within_bar(cosine: f64, norm_max_abs: f64) -> bool {
    cosine >= MIN_COSINE && norm_max_abs <= MAX_NORM_MAX_ABS
}

/// Oracle tensors that are token ids, not activations.
const NOT_COMPARED: [&str; 2] = ["ids", "greedy_ids"];

/// The one compared tensor that is a single row; every other one is an activation with one
/// row per prompt token.
const SINGLE_ROW: &str = "logits";

/// Runs `model` on the oracle's prompt `ids` with hooks at the oracle's capture points and
/// compares every captured tensor (see [`compare_layers`]).
pub fn compare(model: &Decoder, oracle: &Path) -> Result<VerifyReport> {
    let bytes = std::fs::read(oracle).map_err(|e| crate::path_error(oracle, e))?;
    let ids = oracle_ids(&open(&bytes, oracle)?, oracle)?;
    let mut captured = Vec::new();
    let mut keep = |name: &str, v: &[f32]| captured.push((name.to_string(), v.to_vec()));
    model.forward(&ids, &mut KvCache::new(model), Some(&mut keep))?;
    compare_layers(&captured, oracle)
}

fn open<'a>(bytes: &'a [u8], oracle: &Path) -> Result<SafeTensors<'a>> {
    SafeTensors::deserialize(bytes)
        .map_err(|e| TurbonnxError::Model(format!("corrupt oracle file {}: {e}", oracle.display())))
}

/// The prompt token ids: a 1-D integer tensor of values that fit in u32.
fn oracle_ids(file: &SafeTensors, oracle: &Path) -> Result<Vec<u32>> {
    let view = file
        .tensor("ids")
        .map_err(|_| TurbonnxError::Model(format!("oracle {} has no ids", oracle.display())))?;
    if view.shape().len() != 1 {
        return Err(TurbonnxError::Shape(format!(
            "oracle ids has shape {:?}, expected [tokens]",
            view.shape()
        )));
    }
    let data = view.data();
    let values: Vec<i128> = match view.dtype() {
        Dtype::I64 => data
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| i64::from_le_bytes(*b).into())
            .collect(),
        Dtype::I32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| i32::from_le_bytes(*b).into())
            .collect(),
        Dtype::U32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| u32::from_le_bytes(*b).into())
            .collect(),
        other => {
            return Err(TurbonnxError::Type(format!(
                "oracle ids is {other:?}, expected an integer tensor"
            )));
        }
    };
    values
        .into_iter()
        .map(|v| {
            u32::try_from(v)
                .map_err(|_| TurbonnxError::Model(format!("oracle ids holds {v}, not a token id")))
        })
        .collect()
}

/// Compares each captured activation (flattened row-major in the oracle's shape, in capture
/// order) with the oracle tensor of the same name. Every oracle tensor except `ids` and
/// `greedy_ids` must be captured, and every captured name must be in the oracle. Activations
/// must be stored `[.., T, H]` with one row per token of `ids`, so a flattened tensor cannot
/// fall back to a whole-tensor bar; `logits` must be `[V]`.
pub fn compare_layers(captured: &[(String, Vec<f32>)], oracle: &Path) -> Result<VerifyReport> {
    let bytes = std::fs::read(oracle).map_err(|e| crate::path_error(oracle, e))?;
    let file = open(&bytes, oracle)?;
    let tokens = oracle_ids(&file, oracle)?.len();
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
        if want.is_empty() {
            return Err(TurbonnxError::Model(format!(
                "oracle tensor {name} is empty"
            )));
        }
        let shape = view.shape();
        if name == SINGLE_ROW && shape.len() != 1 {
            return Err(TurbonnxError::Shape(format!(
                "oracle tensor {name} has shape {shape:?}; logits are one row [vocab]"
            )));
        }
        if name != SINGLE_ROW {
            let rows: usize = shape[..shape.len().saturating_sub(1)].iter().product();
            if shape.len() < 2 {
                return Err(TurbonnxError::Shape(format!(
                    "oracle tensor {name} has shape {shape:?}; activations need [tokens, hidden]"
                )));
            }
            if rows != tokens {
                return Err(TurbonnxError::Shape(format!(
                    "oracle tensor {name} has shape {shape:?}: {rows} rows for {tokens} tokens"
                )));
            }
        }
        // Not empty, so the last dimension is at least 1.
        let row_len = shape.last().copied().unwrap_or(1);
        layers.push(diff(name, got, &want, row_len));
    }
    if let Some(name) = expected.keys().next() {
        return Err(TurbonnxError::Model(format!(
            "oracle tensor {name} was not captured"
        )));
    }
    if layers.is_empty() {
        return Err(TurbonnxError::Model(format!(
            "oracle file {} has no tensors to compare",
            oracle.display()
        )));
    }
    let pass = layers.iter().all(LayerDiff::passes);
    Ok(VerifyReport { layers, pass })
}

fn diff(name: &str, got: &[f32], want: &[f32], row_len: usize) -> LayerDiff {
    let mut max_abs = 0f64;
    // (fails, badness, row, cosine, norm_max_abs) of the worst row so far.
    let mut worst = (false, f64::NEG_INFINITY, 0, 1.0, 0.0);
    for (row, (g, w)) in got.chunks(row_len).zip(want.chunks(row_len)).enumerate() {
        let (cosine, row_max_abs, norm_max_abs) = row_diff(g, w);
        max_abs = nan_max(max_abs, row_max_abs);
        let fails = !within_bar(cosine, norm_max_abs);
        let badness = badness(cosine, norm_max_abs);
        if (fails, badness) > (worst.0, worst.1) {
            worst = (fails, badness, row, cosine, norm_max_abs);
        }
    }
    LayerDiff {
        name: name.to_string(),
        cosine: worst.3,
        max_abs,
        norm_max_abs: worst.4,
        worst_row: worst.2,
    }
}

/// How far a row is from the bar, as a multiple of it (1.0 is on the bar); NaN is +inf.
fn badness(cosine: f64, norm_max_abs: f64) -> f64 {
    let b = ((1.0 - cosine) / (1.0 - MIN_COSINE)).max(norm_max_abs / MAX_NORM_MAX_ABS);
    if b.is_nan() || cosine.is_nan() || norm_max_abs.is_nan() {
        f64::INFINITY
    } else {
        b
    }
}

/// (cosine, max|a-b|, max|a-b| / max|b|) of one row.
fn row_diff(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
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
    (cosine, max_abs, norm_max_abs)
}

/// `f64::max` drops NaN; this keeps it, so a NaN element shows in the report.
fn nan_max(max: f64, x: f64) -> f64 {
    if x.is_nan() || x > max { x } else { max }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A named f32 oracle tensor: its stored shape and its values.
    type Layer = (&'static str, Vec<usize>, Vec<f32>);

    /// Writes an oracle file holding `layers` as f32 tensors plus integer `ids` (one per row of
    /// the first activation of rank 2 or more, else one) and `greedy_ids`, which
    /// compare_layers must skip.
    fn oracle(dir: &tempfile::TempDir, layers: &[Layer]) -> std::path::PathBuf {
        let tokens = layers
            .iter()
            .find(|(_, shape, _)| shape.len() >= 2)
            .map_or(1, |(_, shape, _)| shape[..shape.len() - 1].iter().product());
        oracle_with_tokens(dir, layers, tokens)
    }

    fn oracle_with_tokens(
        dir: &tempfile::TempDir,
        layers: &[Layer],
        tokens: usize,
    ) -> std::path::PathBuf {
        let ids: Vec<u8> = (0..tokens as i64).flat_map(|v| v.to_le_bytes()).collect();
        let greedy: Vec<u8> = [1i64, 2, 3, 4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let bytes: Vec<(String, Vec<u8>, Vec<usize>)> = layers
            .iter()
            .map(|(name, shape, v)| {
                let b: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                (name.to_string(), b, shape.clone())
            })
            .collect();
        let mut views = vec![
            (
                "ids".to_string(),
                TensorView::new(Dtype::I64, vec![tokens], &ids).unwrap(),
            ),
            (
                "greedy_ids".to_string(),
                TensorView::new(Dtype::I64, vec![4], &greedy).unwrap(),
            ),
        ];
        for (name, b, shape) in &bytes {
            views.push((
                name.clone(),
                TensorView::new(Dtype::F32, shape.clone(), b).unwrap(),
            ));
        }
        let path = dir.path().join("oracle.safetensors");
        safetensors::serialize_to_file(views, None, &path).unwrap();
        path
    }

    fn ramp(n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|i| scale * ((i as f32) * 0.37).sin()).collect()
    }

    fn captured(layers: &[Layer]) -> Vec<(String, Vec<f32>)> {
        layers
            .iter()
            .map(|(n, _, v)| (n.to_string(), v.clone()))
            .collect()
    }

    /// Four tokens of hidden size 16, and one row of logits.
    fn standard() -> Vec<Layer> {
        vec![
            ("embed", vec![4, 16], ramp(64, 0.5)),
            ("layer.0", vec![4, 16], ramp(64, 2.0)),
            ("layer.1", vec![4, 16], ramp(64, 3.0)),
            ("final_norm", vec![4, 16], ramp(64, 1.0)),
            ("logits", vec![32], ramp(32, 8.0)),
        ]
    }

    /// One `layer.0` tensor of the given shape, compared on its own.
    fn shaped(shape: Vec<usize>, got: Vec<f32>, want: Vec<f32>) -> LayerDiff {
        let dir = tempfile::tempdir().unwrap();
        let path = oracle(&dir, &[("layer.0", shape, want)]);
        let report = compare_layers(&[("layer.0".to_string(), got)], &path).unwrap();
        assert_eq!(report.layers.len(), 1);
        assert_eq!(report.pass, report.layers[0].passes());
        report.layers[0].clone()
    }

    fn one(got: Vec<f32>, want: Vec<f32>) -> LayerDiff {
        let dir = tempfile::tempdir().unwrap();
        let shape = vec![1, want.len()];
        let path = oracle(&dir, &[("layer.0", shape, want)]);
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
        // layer.1: one element of token 0 off by 1% of that token's largest magnitude.
        let max = got[2].1[..16].iter().fold(0f32, |m, x| m.max(x.abs()));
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
        assert_eq!(l.worst_row, 0, "{l:?}");
    }

    /// `[tokens, hidden]` values of rms about 0.5, different on every token.
    fn tokens(t: usize, h: usize) -> Vec<f32> {
        (0..t * h)
            .map(|k| 0.7 * ((k % h) as f32 * 0.37 + (k / h) as f32 * 1.3).sin())
            .collect()
    }

    #[test]
    fn sink_token_does_not_hide_scaled_tokens() {
        // Massive activations on the first token set max|b| and dominate |b|² for the whole
        // tensor; a 25% error on every other token must still fail, row by row.
        let (t, h) = (20, 4096);
        let mut want = tokens(t, h);
        want[7] = 2600.0;
        want[4000] = -2100.0;
        let mut got = want.clone();
        for x in &mut got[h..] {
            *x *= 1.25;
        }
        let l = shaped(vec![t, h], got, want);
        assert!(!l.passes(), "{l:?}");
        assert!(l.worst_row >= 1, "{l:?}");
        assert!((l.norm_max_abs - 0.25).abs() < 1e-6, "{l:?}");
        assert!(
            l.cosine > MIN_COSINE,
            "a scaled row keeps its direction: {l:?}"
        );
    }

    #[test]
    fn one_negated_token_fails_and_is_named() {
        let (t, h) = (11, 64);
        let mut want = tokens(t, h);
        want[3] = 2000.0;
        let mut got = want.clone();
        for x in &mut got[5 * h..6 * h] {
            *x = -*x;
        }
        let max_row5 = want[5 * h..6 * h].iter().fold(0f32, |m, x| m.max(x.abs()));
        let l = shaped(vec![t, h], got, want);
        assert!(!l.passes(), "{l:?}");
        assert_eq!(l.worst_row, 5, "{l:?}");
        assert!((l.cosine + 1.0).abs() < 1e-9, "{l:?}");
        assert!((l.norm_max_abs - 2.0).abs() < 1e-6, "{l:?}");
        assert_eq!(l.max_abs, 2.0 * f64::from(max_row5), "{l:?}");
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

        // Per row: an all-zero token next to a large one is judged against its own zeros.
        let mut want = vec![0.0; 8];
        want[..4].copy_from_slice(&[100.0, -50.0, 3.0, 1.0]);
        assert!(shaped(vec![2, 4], want.clone(), want.clone()).passes());
        let mut got = want.clone();
        got[6] = 1e-30;
        let l = shaped(vec![2, 4], got, want);
        assert!(!l.passes(), "{l:?}");
        assert_eq!(l.worst_row, 1, "{l:?}");
    }

    #[test]
    fn worst_of_two_failing_rows_is_reported() {
        let want = ramp(64, 2.0);
        let row_max = |r: usize| {
            want[r * 16..(r + 1) * 16]
                .iter()
                .fold(0f32, |m, x| m.max(x.abs()))
        };
        let mut got = want.clone();
        got[16 + 2] += 0.01 * row_max(1); // row 1: 1% off
        got[48 + 7] += 0.05 * row_max(3); // row 3: 5% off
        let l = shaped(vec![4, 16], got, want.clone());
        assert!(!l.passes(), "{l:?}");
        assert_eq!(l.worst_row, 3, "{l:?}");
        assert!((l.norm_max_abs - 0.05).abs() < 1e-6, "{l:?}");
    }

    /// The reviewer's sink case: on its own rows it fails; stored flattened it would be judged
    /// as one row and pass, so a flattened activation is refused instead.
    #[test]
    fn activations_need_one_row_per_token() {
        let (t, h) = (20, 4096);
        let mut want = tokens(t, h);
        want[7] = 2600.0;
        want[4000] = -2100.0;
        let mut got = want.clone();
        for x in &mut got[h..] {
            *x *= 1.25;
        }
        for (shape, tokens) in [
            (vec![t * h], t),    // 1-D [T*H]
            (vec![1, t * h], t), // one row of T*H against T tokens
            (vec![h], 1),        // 1-D even with a single token
        ] {
            let n = shape.iter().product::<usize>();
            let dir = tempfile::tempdir().unwrap();
            let layer: Layer = ("layer.3", shape.clone(), want[..n].to_vec());
            let path = oracle_with_tokens(&dir, &[layer], tokens);
            match compare_layers(&[("layer.3".to_string(), got[..n].to_vec())], &path) {
                Err(TurbonnxError::Shape(m)) => assert!(m.contains("layer.3"), "{m}"),
                other => panic!("{shape:?}: expected Shape error, got {other:?}"),
            }
        }
        // Logits are one row.
        let dir = tempfile::tempdir().unwrap();
        let path = oracle_with_tokens(&dir, &[("logits", vec![32], ramp(32, 1.0))], t);
        assert!(
            compare_layers(&[("logits".to_string(), ramp(32, 1.0))], &path)
                .unwrap()
                .pass
        );
    }

    #[test]
    fn logits_must_be_one_dimensional() {
        for shape in [vec![1, 32], vec![2, 16]] {
            let dir = tempfile::tempdir().unwrap();
            let path = oracle_with_tokens(&dir, &[("logits", shape.clone(), ramp(32, 1.0))], 3);
            match compare_layers(&[("logits".to_string(), ramp(32, 1.0))], &path) {
                Err(TurbonnxError::Shape(m)) => assert!(m.contains("logits"), "{m}"),
                other => panic!("{shape:?}: expected Shape error, got {other:?}"),
            }
        }
    }

    /// An oracle holding `layer.0` [1, 4] and the given `ids` tensor.
    fn with_ids(
        dir: &tempfile::TempDir,
        dtype: Dtype,
        shape: Vec<usize>,
        ids: &[u8],
    ) -> Result<VerifyReport> {
        let path = dir.path().join("oracle.safetensors");
        let b: Vec<u8> = ramp(4, 1.0).iter().flat_map(|x| x.to_le_bytes()).collect();
        let views = vec![
            (
                "ids".to_string(),
                TensorView::new(dtype, shape, ids).unwrap(),
            ),
            (
                "layer.0".to_string(),
                TensorView::new(Dtype::F32, vec![1, 4], &b).unwrap(),
            ),
        ];
        safetensors::serialize_to_file(views, None, &path).unwrap();
        compare_layers(&[("layer.0".to_string(), ramp(4, 1.0))], &path)
    }

    #[test]
    fn ids_must_be_one_dimensional_token_ids() {
        let dir = tempfile::tempdir().unwrap();
        let one = 5i64.to_le_bytes();
        assert!(with_ids(&dir, Dtype::I64, vec![1], &one).unwrap().pass);
        assert!(
            with_ids(&dir, Dtype::I32, vec![1], &5i32.to_le_bytes())
                .unwrap()
                .pass
        );
        assert!(matches!(
            with_ids(&dir, Dtype::I64, vec![1, 1], &one),
            Err(TurbonnxError::Shape(_))
        ));
        assert!(matches!(
            with_ids(&dir, Dtype::F32, vec![1], &1.0f32.to_le_bytes()),
            Err(TurbonnxError::Type(_))
        ));
        for bad in [-1i64, 1 << 40] {
            match with_ids(&dir, Dtype::I64, vec![1], &bad.to_le_bytes()) {
                Err(TurbonnxError::Model(m)) => assert!(m.contains(&bad.to_string()), "{m}"),
                other => panic!("{bad}: expected Model error, got {other:?}"),
            }
        }
    }

    #[test]
    fn oracle_without_ids_is_model_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("oracle.safetensors");
        let b: Vec<u8> = ramp(16, 1.0).iter().flat_map(|x| x.to_le_bytes()).collect();
        let views = vec![(
            "layer.0".to_string(),
            TensorView::new(Dtype::F32, vec![1, 16], &b).unwrap(),
        )];
        safetensors::serialize_to_file(views, None, &path).unwrap();
        match compare_layers(&[("layer.0".to_string(), ramp(16, 1.0))], &path) {
            Err(TurbonnxError::Model(m)) => assert!(m.contains("ids"), "{m}"),
            other => panic!("expected Model error, got {other:?}"),
        }
    }

    #[test]
    fn nothing_compared_is_model_error() {
        let dir = tempfile::tempdir().unwrap();
        let path = oracle(&dir, &[]);
        assert!(matches!(
            compare_layers(&[], &path),
            Err(TurbonnxError::Model(_))
        ));
    }

    #[test]
    fn empty_tensor_is_model_error() {
        for shape in [vec![0, 64], vec![5, 0], vec![0]] {
            let dir = tempfile::tempdir().unwrap();
            let path = oracle(&dir, &[("layer.0", shape.clone(), vec![])]);
            match compare_layers(&[("layer.0".to_string(), vec![])], &path) {
                Err(TurbonnxError::Model(m)) => assert!(m.contains("layer.0"), "{m}"),
                other => panic!("{shape:?}: expected Model error, got {other:?}"),
            }
        }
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
        let ids = 7i64.to_le_bytes();
        let views = vec![
            (
                "ids".to_string(),
                TensorView::new(Dtype::I64, vec![1], &ids).unwrap(),
            ),
            (
                "layer.0".to_string(),
                TensorView::new(Dtype::F16, vec![1, 4], &half).unwrap(),
            ),
        ];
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
