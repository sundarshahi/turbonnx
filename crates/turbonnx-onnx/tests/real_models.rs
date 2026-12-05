//! Real-model parity: every model directory under `$TURBONNX_FIXTURES`
//! (written by `tools/oracle.py` from `tools/fixtures.toml`) runs each of its
//! data sets through `Session` and is checked against onnxruntime 1.32.0.
//! Element-wise models must match every output element at `meta.json`'s
//! tolerances. Semantic models (the dynamic-int8 ones) must agree with ORT's
//! default graph at least as well as ORT's own unfused graph does. Every
//! model runs; all failures are reported together at the end.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use common::{close, read_pb};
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

/// The raw JSON text stored under `key` in `meta.json`: a number, a quoted
/// string or a `[...]` list of numbers. oracle.py writes one flat object, so
/// a key lookup is enough.
fn meta_raw<'a>(meta: &'a str, key: &str) -> Result<&'a str, String> {
    let pat = format!("\"{key}\":");
    let start = meta
        .find(&pat)
        .ok_or_else(|| format!("meta.json has no \"{key}\""))?
        + pat.len();
    let rest = meta[start..].trim_start();
    let end = if rest.starts_with('[') {
        rest.find(']').map(|i| i + 1)
    } else {
        rest.find([',', '}', '\n'])
    };
    Ok(rest[..end.unwrap_or(rest.len())].trim())
}

fn parse_number(key: &str, raw: &str) -> Result<f64, String> {
    raw.trim()
        .parse()
        .map_err(|e| format!("meta.json \"{key}\": {raw:?} is not a number: {e}"))
}

fn meta_number(meta: &str, key: &str) -> Result<f64, String> {
    parse_number(key, meta_raw(meta, key)?)
}

fn meta_list(meta: &str, key: &str) -> Result<Vec<f64>, String> {
    meta_raw(meta, key)?
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|v| parse_number(key, v))
        .collect()
}

/// Largest element-wise |got - want|, NaN pairs counting as equal. Printed
/// for every model; it only decides pass/fail for element-wise models.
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

/// `t`'s values (row-major) and shape, if it is F32 of rank 3.
fn rank3_f32(t: &Tensor, what: &str) -> Result<(Vec<f32>, [usize; 3]), String> {
    match t {
        Tensor::F32(a) if a.ndim() == 3 => {
            let s = a.shape();
            Ok((a.iter().copied().collect(), [s[0], s[1], s[2]]))
        }
        other => Err(format!(
            "{what}: expected rank-3 F32, got {:?} {:?}",
            other.dtype(),
            other.shape()
        )),
    }
}

/// Index of the first largest value, as numpy's argmax picks it.
fn argmax(values: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best
}

/// Per batch row, the argmax token of each frame of `[N, T, V]` logits.
fn frame_tokens(t: &Tensor) -> Result<Vec<Vec<usize>>, String> {
    let (values, [_, frames, vocab]) = rank3_f32(t, "CTC logits")?;
    if frames == 0 || vocab == 0 {
        return Err(format!("CTC logits have an empty axis: {:?}", t.shape()));
    }
    Ok(values
        .chunks(frames * vocab)
        .map(|row| row.chunks(vocab).map(argmax).collect())
        .collect())
}

/// Greedy CTC: merge repeated frame tokens, then drop the blank.
fn ctc_collapse(frames: &[usize], blank: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut prev = None;
    for &token in frames {
        if Some(token) != prev && token != blank {
            out.push(token);
        }
        prev = Some(token);
    }
    out
}

/// stt_int8's check: (a) per-frame argmax agreement with ORT default reaches
/// ORT unfused's (`min_agreement`); (b) the CTC sequences are equal.
fn check_ctc(
    got: &Tensor,
    want: &Tensor,
    blank: usize,
    min_agreement: f64,
) -> Result<String, String> {
    if got.shape() != want.shape() {
        return Err(format!(
            "CTC logits shape {:?}, ORT has {:?}",
            got.shape(),
            want.shape()
        ));
    }
    let (g, w) = (frame_tokens(got)?, frame_tokens(want)?);
    let total: usize = w.iter().map(Vec::len).sum();
    let same: usize = g
        .iter()
        .zip(&w)
        .map(|(a, b)| a.iter().zip(b).filter(|(x, y)| x == y).count())
        .sum();
    let agreement = same as f64 / total as f64;
    if agreement < min_agreement {
        return Err(format!(
            "per-frame argmax agreement {agreement:.4} is below ORT unfused's {min_agreement:.4}"
        ));
    }
    for (row, (a, b)) in g.iter().zip(&w).enumerate() {
        let (ga, wa) = (ctc_collapse(a, blank), ctc_collapse(b, blank));
        if ga != wa {
            return Err(format!(
                "row {row}: CTC sequence differs: got {ga:?}, want {wa:?}"
            ));
        }
    }
    Ok(format!(
        "argmax agreement {agreement:.4} >= {min_agreement:.4}, CTC sequence equal"
    ))
}

/// One query that passed the score threshold: batch row, class, and its
/// cx, cy, w, h box.
type Detection = (usize, usize, [f64; 4]);

/// Queries whose best sigmoid class score reaches `score_threshold`.
fn detections(
    boxes: &Tensor,
    logits: &Tensor,
    score_threshold: f64,
) -> Result<Vec<Detection>, String> {
    let (b, [bn, bq, four]) = rank3_f32(boxes, "detection boxes")?;
    let (l, [ln, lq, classes]) = rank3_f32(logits, "detection logits")?;
    if four != 4 || (bn, bq) != (ln, lq) || classes == 0 {
        return Err(format!(
            "boxes {:?} and logits {:?} are not [N, Q, 4] and [N, Q, C]",
            boxes.shape(),
            logits.shape()
        ));
    }
    let mut out = Vec::new();
    for (query, (scores, bbox)) in l.chunks(classes).zip(b.chunks(4)).enumerate() {
        let class = argmax(scores);
        let score = 1.0 / (1.0 + (-f64::from(scores[class])).exp());
        if score >= score_threshold {
            out.push((query / bq, class, [0, 1, 2, 3].map(|i| f64::from(bbox[i]))));
        }
    }
    Ok(out)
}

/// IoU of two cx, cy, w, h boxes.
fn iou(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let corners = |r: &[f64; 4]| {
        [
            r[0] - r[2] / 2.0,
            r[1] - r[3] / 2.0,
            r[0] + r[2] / 2.0,
            r[1] + r[3] / 2.0,
        ]
    };
    let (ca, cb) = (corners(a), corners(b));
    let inter = (ca[2].min(cb[2]) - ca[0].max(cb[0])).max(0.0)
        * (ca[3].min(cb[3]) - ca[1].max(cb[1])).max(0.0);
    let union = a[2] * a[3] + b[2] * b[3] - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// rfdetr_nano_int8's check: the counts are equal, and every ORT detection
/// matches exactly one turbonnx detection of the same class at IoU >=
/// `iou_threshold`, no turbonnx detection matched twice.
fn check_detection(
    got: (&Tensor, &Tensor),
    want: (&Tensor, &Tensor),
    score_threshold: f64,
    iou_threshold: f64,
) -> Result<String, String> {
    let g = detections(got.0, got.1, score_threshold)?;
    let w = detections(want.0, want.1, score_threshold)?;
    if g.len() != w.len() {
        return Err(format!(
            "{} detections at score >= {score_threshold}, ORT has {}",
            g.len(),
            w.len()
        ));
    }
    let mut used = vec![false; g.len()];
    let mut min_iou = 1.0f64;
    for (k, (wb, wc, wbox)) in w.iter().enumerate() {
        let hits: Vec<usize> = (0..g.len())
            .filter(|&i| g[i].0 == *wb && g[i].1 == *wc && iou(&g[i].2, wbox) >= iou_threshold)
            .collect();
        match hits[..] {
            [i] if !used[i] => {
                used[i] = true;
                min_iou = min_iou.min(iou(&g[i].2, wbox));
            }
            _ => {
                return Err(format!(
                    "ORT detection {k} (class {wc}, box {wbox:?}) matches {} turbonnx \
                     detections, not exactly one unused one",
                    hits.len()
                ));
            }
        }
    }
    Ok(format!(
        "{} detections matched, min IoU {min_iou:.4}",
        w.len()
    ))
}

/// The per-set verdict for one model's outputs against ORT's.
fn check_set(
    meta: &str,
    k: usize,
    got: &[(String, Tensor)],
    want: &[Tensor],
) -> Result<String, String> {
    if got.len() != want.len() {
        return Err(format!("{} outputs, ORT has {}", got.len(), want.len()));
    }
    match meta_raw(meta, "parity")? {
        "\"elementwise\"" => {
            let (rtol, atol) = (meta_number(meta, "rtol")?, meta_number(meta, "atol")?);
            for (i, ((output, g), w)) in got.iter().zip(want).enumerate() {
                close(&format!("output_{i} '{output}'"), g, w, rtol, atol)?;
            }
            Ok("element-wise".to_string())
        }
        // ponytail: the dynamic-int8 models are checked by meaning, not per
        // element. DynamicQuantizeLinear turns sub-ulp differences in ORT's
        // MLAS kernels (exp, softmax, erf) and Eigen's reduction order into
        // flipped uint8 levels, so even ORT's unfused and default graphs miss
        // each other by ~100x the 1e-2 tolerance. Ceiling: an op bug that only
        // moves sub-ulp noise in these models passes. Upgrade path: M2 ports
        // those MLAS kernels and Eigen's reduction order, then re-tightens
        // these two models to element-wise.
        "\"semantic\"" => match meta_raw(meta, "metric")? {
            "\"ctc\"" => {
                let blank = meta_number(meta, "blank")? as usize;
                let min_agreement = *meta_list(meta, "ort_unfused_argmax_agreement")?
                    .get(k)
                    .ok_or("meta.json has no ORT unfused argmax agreement for this set")?;
                check_ctc(&got[0].1, &want[0], blank, min_agreement)
            }
            "\"detection\"" if got.len() >= 2 => check_detection(
                (&got[0].1, &got[1].1),
                (&want[0], &want[1]),
                meta_number(meta, "score_threshold")?,
                meta_number(meta, "iou_threshold")?,
            ),
            other => Err(format!("unknown semantic metric {other}")),
        },
        other => Err(format!("unknown parity {other}")),
    }
}

/// Runs every data set of one model directory. Returns its table row and
/// every failure.
fn check_model(name: &str, model_dir: &Path) -> (String, Vec<String>) {
    let failed = |e: String| (format!("{name:<20} FAIL"), vec![format!("{name}: {e}")]);
    let meta_path = model_dir.join("meta.json");
    let meta = match fs::read_to_string(&meta_path) {
        Ok(m) => m,
        Err(e) => return failed(format!("read {meta_path:?}: {e}")),
    };
    let session = match load_model(&model_dir.join("model.onnx"))
        .map_err(|e| format!("load_model: {e}"))
        .and_then(|m| Session::new(m).map_err(|e| format!("Session::new: {e}")))
    {
        Ok(s) => s,
        Err(e) => return failed(e),
    };
    let input_names = session.input_names();
    let sets = subdirs(model_dir, |n| n.starts_with("test_data_set_"));
    if sets.is_empty() {
        return failed("no test_data_set_* directories".to_string());
    }

    let mut failures = Vec::new();
    let mut notes = Vec::new();
    let mut worst = 0.0f64;
    let mut first_ms = 0.0;
    for (k, set) in sets.iter().enumerate() {
        let feed: Vec<(String, Tensor)> = input_names
            .iter()
            .enumerate()
            .map(|(i, input)| (input.clone(), read_pb(set.join(format!("input_{i}.pb")))))
            .collect();
        let start = Instant::now();
        let outputs = match session.run(feed) {
            Ok(o) => o,
            Err(e) => {
                failures.push(format!("{name} set {k}: run: {e}"));
                continue;
            }
        };
        if k == 0 {
            first_ms = start.elapsed().as_secs_f64() * 1000.0;
        }
        let want: Vec<Tensor> = (0..)
            .map(|i| set.join(format!("output_{i}.pb")))
            .take_while(|p| p.exists())
            .map(read_pb)
            .collect();
        for ((_, got), w) in outputs.iter().zip(&want) {
            worst = worst.max(max_abs_diff(got, w));
        }
        match check_set(&meta, k, &outputs, &want) {
            Ok(note) => notes.push(format!("set {k}: {note}")),
            Err(e) => failures.push(format!("{name} set {k}: {e}")),
        }
    }

    let status = if failures.is_empty() { "ok" } else { "FAIL" };
    (
        format!(
            "{name:<20} {:>4} {worst:>14.3e} {first_ms:>12.1}  {status}  {}",
            sets.len(),
            notes.join("; ")
        ),
        failures,
    )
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
        "{:<20} {:>4} {:>14} {:>12}  check",
        "name", "sets", "max_abs_diff", "turbonnx_ms"
    );
    let mut ran = 0;
    let mut failures = Vec::new();
    for model_dir in subdirs(&root, |_| true) {
        let name = model_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let (row, model_failures) = check_model(&name, &model_dir);
        println!("{row}");
        failures.extend(model_failures);
        ran += 1;
    }
    if ran != EXPECTED_MODELS {
        failures.push(format!(
            "expected {EXPECTED_MODELS} model directories in {root:?}, found {ran}"
        ));
    }
    assert!(
        failures.is_empty(),
        "{} failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}
