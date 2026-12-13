//! Real-model parity: every model directory under `$TURBONNX_FIXTURES`
//! (written by `tools/oracle.py` from `tools/fixtures.toml`) runs each of its
//! data sets through `Session` and is checked against onnxruntime 1.32.0.
//! Element-wise models must match every output element at `meta.json`'s
//! tolerances. Semantic models (the dynamic-int8 ones) are checked by meaning:
//! detections at least as close to ORT's default graph as ORT's own unfused
//! graph is, CTC frames by `check_ctc`'s bar, and each of their
//! ConvInteger/MatMulInteger nodes must reproduce ORT's outputs exactly.
//! Every model runs; all failures are reported together at the end.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use common::{close, try_read_pb};
use ndarray::{ArrayD, IxDyn};
use prost::Message;
use turbonnx_onnx::__private::onnx::{
    GraphProto, ModelProto, NodeProto, OperatorSetIdProto, ValueInfoProto, load_model,
};
use turbonnx_onnx::{Session, SessionOptions, Tensor};

const EXPECTED_MODELS: usize = 10;
const EXPECTED_SETS: usize = 12;
/// The only models checked by meaning rather than per element.
const SEMANTIC_MODELS: &[&str] = &["rfdetr_nano_int8", "stt_int8"];

/// `meta.json` must carry the project's fixed tolerances: f32 rtol 1e-3 /
/// atol 1e-4 for every element-wise model, and semantic parity for the two
/// int8 models only.
fn check_meta(name: &str, meta: &str) -> Result<(), String> {
    let parity = meta_raw(meta, "parity")?;
    match (SEMANTIC_MODELS.contains(&name), parity) {
        (false, "\"elementwise\"") => {
            let (rtol, atol) = (meta_number(meta, "rtol")?, meta_number(meta, "atol")?);
            if (rtol, atol) == (1e-3, 1e-4) {
                Ok(())
            } else {
                Err(format!(
                    "rtol {rtol} / atol {atol}; f32 models use 1e-3 / 1e-4"
                ))
            }
        }
        (true, "\"semantic\"") => Ok(()),
        _ => Err(format!(
            "parity {parity}; only {SEMANTIC_MODELS:?} are semantic"
        )),
    }
}

/// Runs `node` alone (with its initializers from `model`) on the inputs
/// oracle.py recorded in `dir` and compares every output exactly.
fn run_int_node(model: &ModelProto, node: &NodeProto, dir: &Path) -> Result<(), String> {
    let graph = model.graph.as_ref().ok_or("model has no graph")?;
    let (mut inputs, mut initializer, mut feed) = (Vec::new(), Vec::new(), Vec::new());
    for name in node.input.iter().filter(|n| !n.is_empty()) {
        if let Some(t) = graph.initializer.iter().find(|t| &t.name == name) {
            initializer.push(t.clone());
        } else {
            let t = try_read_pb(dir.join(format!("input_{}.pb", feed.len())))?;
            inputs.push(ValueInfoProto {
                name: name.clone(),
                ..Default::default()
            });
            feed.push((name.clone(), t));
        }
    }
    let outputs: Vec<&String> = node.output.iter().filter(|n| !n.is_empty()).collect();
    let one = ModelProto {
        ir_version: model.ir_version,
        opset_import: model.opset_import.clone(),
        graph: Some(GraphProto {
            node: vec![node.clone()],
            input: inputs,
            output: outputs
                .iter()
                .map(|n| ValueInfoProto {
                    name: n.to_string(),
                    ..Default::default()
                })
                .collect(),
            initializer,
            ..Default::default()
        }),
        ..Default::default()
    };
    let session = Session::new(one).map_err(|e| format!("Session::new: {e}"))?;
    // The node is checked on its own, never fused: a lone node gives no
    // rewrite a pattern to match.
    let rewrites: usize = session.opt_stats().0.values().sum();
    if rewrites != 0 {
        return Err(format!("{rewrites} optimiser rewrites in a one-node graph"));
    }
    let got = session.run(feed).map_err(|e| format!("run: {e}"))?;
    for (i, name) in outputs.iter().enumerate() {
        let want = try_read_pb(dir.join(format!("output_{i}.pb")))?;
        let (_, g) = got
            .iter()
            .find(|(n, _)| &n == name)
            .ok_or_else(|| format!("output '{name}' missing"))?;
        close(&format!("output_{i} '{name}'"), g, &want, 0.0, 0.0)?;
    }
    Ok(())
}

/// Integer ops are exact: every ConvInteger/MatMulInteger node oracle.py
/// recorded under `int_nodes/<node index>/` must match ORT. Returns how
/// many nodes ran and every failure.
fn check_int_nodes(name: &str, model_dir: &Path) -> (usize, Vec<String>) {
    let fail = |e: String| (0, vec![format!("{name} int_nodes: {e}")]);
    let dirs = match try_subdirs(&model_dir.join("int_nodes"), |_| true) {
        Ok(d) if !d.is_empty() => d,
        Ok(_) => return fail("none recorded; rerun tools/oracle.py".to_string()),
        Err(e) => return fail(e),
    };
    let model = match load_model(&model_dir.join("model.onnx")) {
        Ok(m) => m,
        Err(e) => return fail(format!("load_model: {e}")),
    };
    let nodes = model
        .graph
        .as_ref()
        .map(|g| g.node.as_slice())
        .unwrap_or(&[]);
    let mut failures = Vec::new();
    for dir in &dirs {
        let index = dir
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.parse::<usize>().ok());
        let Some(node) = index.and_then(|i| nodes.get(i)) else {
            failures.push(format!("{name} int_nodes: {dir:?} names no node"));
            continue;
        };
        if let Err(e) = run_int_node(&model, node, dir) {
            failures.push(format!("{name} int node {dir:?} ({}): {e}", node.op_type));
        }
    }
    (dirs.len(), failures)
}

/// Sorted subdirectories of `dir` whose name passes `keep`. Panics if `dir`
/// itself can't be listed -- used only for the fixtures root, where that is
/// a setup problem, not a broken fixture for one model.
fn subdirs(dir: &Path, keep: impl Fn(&str) -> bool) -> Vec<PathBuf> {
    try_subdirs(dir, keep).unwrap_or_else(|e| panic!("{e}"))
}

/// Same as `subdirs`, but returns `Err` instead of panicking when `dir`
/// can't be listed, so a caller walking one model directory at a time (see
/// `check_model`) can record that as a failure for just that model.
fn try_subdirs(dir: &Path, keep: impl Fn(&str) -> bool) -> Result<Vec<PathBuf>, String> {
    let mut out: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("read_dir {dir:?}: {e}"))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.file_name().and_then(|n| n.to_str()).is_some_and(&keep))
        .collect();
    out.sort();
    Ok(out)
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

/// ORT's logit margin of its token over ours below which a frame is a near-tie, exempt from
/// matching ORT.
const CTC_NEAR_TIE: f32 = 0.5;
/// The share of all frames that must still take ORT's token.
const CTC_MIN_AGREEMENT: f64 = 0.99;
/// Per stt_int8 data set, the frames whose argmax ORT itself changes between
/// intra_op_num_threads 1, 2, 4 and its default: the only frames the aarch64 bar excuses.
/// Measured with ORT 1.32 on an Apple M2 Pro; ORT's thread split (and so this list) can differ on
/// another host, which should regenerate it with
/// `tools/.venv/bin/python -I tools/stt_ort_stability.py`.
const STT_ORT_THREAD_UNSTABLE_FRAMES: &[&[usize]] = &[
    &[47, 58], // test_data_set_0
];

/// stt_int8's check against ORT's logits. In int8 STT a frame where ORT scores our token
/// nearly as high as its own is a rounding coin flip: a last-bit difference before a
/// DynamicQuantizeLinear moves a whole quantization level, and ORT's own unfused and threaded
/// runs disagree on such frames. So (a) every frame where ORT's margin over our token (ORT's
/// logit for its token minus its logit for ours) is at least `CTC_NEAR_TIE` must take ORT's
/// token, and (b) at least `CTC_MIN_AGREEMENT` of all frames must. A token ORT ranks far
/// below its best is never exempt, even when ORT's own top two are close. The exempted frames
/// are named with ORT's margin over our token. (c) Per row, the decoded CTC sequence may differ
/// from ORT's by at most one token edit (Levenshtein over token IDs) per exempted frame of that
/// row: an exempted frame can change a token, nothing else may.
///
/// On aarch64 (G2) only the data set's `STT_ORT_THREAD_UNSTABLE_FRAMES` (`unstable`) may be
/// exempt, still as near-ties, and (b) is dropped: every other frame takes ORT's token.
fn check_ctc(
    got: &Tensor,
    want: &Tensor,
    blank: usize,
    unstable: &[usize],
) -> Result<String, String> {
    ctc_bar(
        got,
        want,
        blank,
        cfg!(target_arch = "aarch64").then_some(unstable),
    )
}

/// `check_ctc`'s bar: with `only`, a near-tie is exempt only on those frames.
fn ctc_bar(
    got: &Tensor,
    want: &Tensor,
    blank: usize,
    only: Option<&[usize]>,
) -> Result<String, String> {
    if got.shape() != want.shape() {
        return Err(format!(
            "CTC logits shape {:?}, ORT has {:?}",
            got.shape(),
            want.shape()
        ));
    }
    let (g, [rows, frames, vocab]) = rank3_f32(got, "CTC logits")?;
    let (w, _) = rank3_f32(want, "ORT CTC logits")?;
    if frames == 0 || vocab == 0 {
        return Err(format!("CTC logits have an empty axis: {:?}", got.shape()));
    }
    let (mut same, mut missed, mut exempt) = (0usize, Vec::new(), Vec::new());
    let (mut edits, mut over) = (0usize, Vec::new());
    for row in 0..rows {
        let (mut gt, mut wt, row_exempt) = (Vec::new(), Vec::new(), exempt.len());
        for f in 0..frames {
            let at = (row * frames + f) * vocab;
            let (gf, wf) = (&g[at..at + vocab], &w[at..at + vocab]);
            let (ga, wa) = (argmax(gf), argmax(wf));
            let margin = wf[wa] - wf[ga];
            gt.push(ga);
            wt.push(wa);
            if ga == wa {
                same += 1;
            } else {
                let line = format!(
                    "row {row} frame {f}: got {ga}, ORT {wa} (ORT margin over our token {margin:.3})"
                );
                if margin < CTC_NEAR_TIE && only.is_none_or(|o| o.contains(&f)) {
                    exempt.push(line);
                } else {
                    missed.push(line);
                }
            }
        }
        let (gs, ws) = (ctc_collapse(&gt, blank), ctc_collapse(&wt, blank));
        let (d, allowed) = (edit_distance(&gs, &ws), exempt.len() - row_exempt);
        edits += d;
        if d > allowed {
            over.push(format!(
                "row {row}: CTC sequence {d} token edits from ORT's, over the {allowed} \
                 near-tie frames: got {gs:?}, ORT {ws:?}"
            ));
        }
    }
    let agreement = same as f64 / (rows * frames) as f64;
    let exempt = if exempt.is_empty() {
        "none".to_string()
    } else {
        exempt.join("; ")
    };
    let report = format!(
        "argmax agreement {agreement:.4}, near-ties exempted: {exempt}, CTC edit distance {edits}"
    );
    if !missed.is_empty() {
        let rule = match only {
            Some(o) => format!("outside ORT's thread-unstable frames {o:?}"),
            None => format!("where ORT's margin over our token >= {CTC_NEAR_TIE}"),
        };
        return Err(format!(
            "frames {rule} took another token: {}; {report}",
            missed.join("; ")
        ));
    }
    if only.is_none() && agreement < CTC_MIN_AGREEMENT {
        return Err(format!(
            "per-frame argmax agreement {agreement:.4} is below {CTC_MIN_AGREEMENT}; {report}"
        ));
    }
    if !over.is_empty() {
        return Err(format!("{}; {report}", over.join("; ")));
    }
    Ok(report)
}

/// Levenshtein distance between two token sequences: insertions, deletions and substitutions.
fn edit_distance(a: &[usize], b: &[usize]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, x) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, y) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(x != y))
                .min(prev[j + 1] + 1)
                .min(cur[j] + 1);
        }
        prev = cur;
    }
    prev[b.len()]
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
/// `iou_threshold`, no turbonnx detection matched twice. The matched boxes'
/// own minimum IoU must also reach `min_iou_floor` (ORT's own unfused-vs-
/// default self-agreement, from `meta.json`'s `ort_unfused_min_iou`), so
/// this gate is never looser than ORT's own self-agreement.
fn check_detection(
    got: (&Tensor, &Tensor),
    want: (&Tensor, &Tensor),
    score_threshold: f64,
    iou_threshold: f64,
    min_iou_floor: f64,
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
    if min_iou < min_iou_floor {
        return Err(format!(
            "matched min IoU {min_iou:.4} is below ORT's own unfused-vs-default \
             self-agreement {min_iou_floor:.4}"
        ));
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
                let unstable = STT_ORT_THREAD_UNSTABLE_FRAMES.get(k).ok_or(
                    "no STT_ORT_THREAD_UNSTABLE_FRAMES entry for this set: run \
                     tools/stt_ort_stability.py",
                )?;
                check_ctc(&got[0].1, &want[0], blank, unstable)
            }
            "\"detection\"" => {
                if got.len() < 2 {
                    return Err(format!(
                        "semantic metric \"detection\" needs >= 2 outputs (boxes, logits), \
                         got {}",
                        got.len()
                    ));
                }
                let min_iou_floor = *meta_list(meta, "ort_unfused_min_iou")?
                    .get(k)
                    .ok_or("meta.json has no ORT unfused min IoU for this set")?;
                check_detection(
                    (&got[0].1, &got[1].1),
                    (&want[0], &want[1]),
                    meta_number(meta, "score_threshold")?,
                    meta_number(meta, "iou_threshold")?,
                    min_iou_floor,
                )
            }
            other => Err(format!("unknown semantic metric {other}")),
        },
        other => Err(format!("unknown parity {other}")),
    }
}

/// The numeric suffix of a `test_data_set_<k>` directory name, used to sort
/// data sets in creation order rather than lexicographically by path (which
/// would put `test_data_set_10` before `test_data_set_2`). A name that
/// doesn't parse (shouldn't happen -- the caller already filtered on the
/// `test_data_set_` prefix) sorts last rather than panicking.
fn data_set_number(p: &Path) -> u64 {
    p.file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_prefix("test_data_set_"))
        .and_then(|n| n.parse::<u64>().ok())
        .unwrap_or(u64::MAX)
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
    // The CLI's path: the file mapped, not read onto the heap.
    let session = match Session::from_path_with_options(&model_dir.join("model.onnx"), options())
        .map_err(|e| format!("Session::from_path: {e}"))
    {
        Ok(s) => s,
        Err(e) => return failed(e),
    };
    check_session(name, model_dir, &meta, &session)
}

/// Runs every data set of one model directory through `session`. Returns
/// its table row and every failure.
fn check_session(
    name: &str,
    model_dir: &Path,
    meta: &str,
    session: &Session,
) -> (String, Vec<String>) {
    let failed = |e: String| (format!("{name:<20} FAIL"), vec![format!("{name}: {e}")]);
    let input_names = session.input_names();
    let mut sets = match try_subdirs(model_dir, |n| n.starts_with("test_data_set_")) {
        Ok(s) => s,
        Err(e) => return failed(e),
    };
    if sets.is_empty() {
        return failed("no test_data_set_* directories".to_string());
    }
    // `try_subdirs` sorts its result lexicographically by path, which puts
    // `test_data_set_10` before `test_data_set_2`. Re-sort by the numeric
    // suffix so sets run (and are reported as `set {k}`) in the order
    // oracle.py created them.
    sets.sort_by_key(|p| data_set_number(p));

    let mut failures = Vec::new();
    let mut notes = Vec::new();
    let mut worst = 0.0f64;
    let mut first_ms = 0.0;
    for (k, set) in sets.iter().enumerate() {
        let feed: Result<Vec<(String, Tensor)>, String> = input_names
            .iter()
            .enumerate()
            .map(|(i, input)| {
                try_read_pb(set.join(format!("input_{i}.pb"))).map(|t| (input.clone(), t))
            })
            .collect();
        let feed = match feed {
            Ok(f) => f,
            Err(e) => {
                failures.push(format!("{name} set {k}: {e}"));
                continue;
            }
        };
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
        let want: Result<Vec<Tensor>, String> = (0..)
            .map(|i| set.join(format!("output_{i}.pb")))
            .take_while(|p| p.exists())
            .map(try_read_pb)
            .collect();
        let want = match want {
            Ok(w) => w,
            Err(e) => {
                failures.push(format!("{name} set {k}: {e}"));
                continue;
            }
        };
        for ((_, got), w) in outputs.iter().zip(&want) {
            worst = worst.max(max_abs_diff(got, w));
        }
        match check_set(meta, k, &outputs, &want) {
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
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn real_models_match_ort() {
    let root = fixtures_root();

    println!(
        "{:<20} {:>4} {:>14} {:>12}  check",
        "name", "sets", "max_abs_diff", "turbonnx_ms"
    );
    let mut ran = 0;
    let mut sets = 0;
    let mut failures = Vec::new();
    for model_dir in subdirs(&root, |_| true) {
        let name = model_dir
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let i32_before = turbonnx_onnx::__private::ops::i32_intermediates();
        let (row, model_failures) = check_model(&name, &model_dir);
        println!("{row}");
        failures.extend(model_failures);
        // The fused int8 ops write f32 straight from the GEMM on the real models: no
        // MatMulInteger result tensor (only their `to_float` fallback builds one).
        let built = turbonnx_onnx::__private::ops::i32_intermediates() - i32_before;
        if built != 0 {
            failures.push(format!(
                "{name}: the fused int8 ops built {built} i32 tensors"
            ));
        }
        ran += 1;
        sets += try_subdirs(&model_dir, |n| n.starts_with("test_data_set_")).map_or(0, |s| s.len());
        match fs::read_to_string(model_dir.join("meta.json")) {
            Ok(meta) => {
                if let Err(e) = check_meta(&name, &meta) {
                    failures.push(format!("{name} meta.json: {e}"));
                }
            }
            Err(e) => failures.push(format!("{name} meta.json: {e}")),
        }
        if SEMANTIC_MODELS.contains(&name.as_str()) {
            let (nodes, node_failures) = check_int_nodes(&name, &model_dir);
            println!("{:<20} {nodes} integer nodes, exact", "");
            failures.extend(node_failures);
        }
    }
    if (ran, sets) != (EXPECTED_MODELS, EXPECTED_SETS) {
        failures.push(format!(
            "expected {EXPECTED_MODELS} model directories and {EXPECTED_SETS} data sets in \
             {root:?}, found {ran} and {sets}"
        ));
    }
    assert!(
        failures.is_empty(),
        "{} failure(s):\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// `real_models_match_ort` again with the optimiser off (`TURBONNX_DISABLE_OPT=all`), in a
/// child process: the unfused graphs must meet the same bars.
#[test]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn real_models_match_ort_optimiser_off() {
    let out = Command::new(std::env::current_exe().expect("test binary path"))
        .args([
            "--exact",
            "real_models_match_ort",
            "--ignored",
            "--nocapture",
        ])
        .env("TURBONNX_FIXTURES", fixtures_root())
        .env("TURBONNX_DISABLE_OPT", "all")
        .output()
        .expect("spawn child");
    // The child's output is shown only on failure: its own "1 passed" line would otherwise read
    // as one more result in this binary's count.
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "real_models_match_ort with the optimiser off failed:\n{stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Set by the `_prefer_speed` tests in the children they spawn: those children build every
/// session with `SessionOptions::prefer_speed(true)`.
const PREFER_SPEED_CHILD_ENV: &str = "TURBONNX_TEST_PREFER_SPEED";

/// The options this process builds the fixtures' sessions with (`PREFER_SPEED_CHILD_ENV`).
fn options() -> SessionOptions {
    SessionOptions::default().prefer_speed(std::env::var_os(PREFER_SPEED_CHILD_ENV).is_some())
}

/// `real_models_match_ort` again with `prefer_speed(true)`, in a child process: holding U for
/// every eligible conv, the models meet the same bars.
#[test]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn real_models_match_ort_prefer_speed() {
    let out = Command::new(std::env::current_exe().expect("test binary path"))
        .args([
            "--exact",
            "real_models_match_ort",
            "--ignored",
            "--nocapture",
        ])
        .env("TURBONNX_FIXTURES", fixtures_root())
        .env(PREFER_SPEED_CHILD_ENV, "1")
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "real_models_match_ort with prefer_speed failed:\n{stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Set by `real_models_thread_invariant` in the children it spawns: the directory the child
/// writes every output's bytes into.
const THREADS_CHILD_ENV: &str = "TURBONNX_THREAD_INVARIANT_OUT";

fn fixtures_root() -> PathBuf {
    std::env::var_os("TURBONNX_FIXTURES")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .expect(
            "TURBONNX_FIXTURES is unset or empty: point it at the directory tools/oracle.py wrote",
        )
}

/// The child half of `real_models_thread_invariant` and `real_models_isa_invariant`: with the
/// parent's `RAYON_NUM_THREADS` and `TURBONNX_ISA`, runs every data set of every model and
/// writes each output as
/// `<out>/<model>/<set>_<output>.pb`. A no-op unless the parent set `THREADS_CHILD_ENV`.
#[test]
#[ignore = "spawned by real_models_thread_invariant"]
fn thread_invariant_child() {
    let Some(out) = std::env::var_os(THREADS_CHILD_ENV).map(PathBuf::from) else {
        return;
    };
    for model_dir in subdirs(&fixtures_root(), |_| true) {
        let name = model_dir.file_name().expect("model dir name");
        let dest = out.join(name);
        fs::create_dir_all(&dest).expect("create output dir");
        let session = Session::from_path_with_options(&model_dir.join("model.onnx"), options())
            .unwrap_or_else(|e| panic!("{name:?}: Session::from_path: {e}"));
        let mut sets = subdirs(&model_dir, |n| n.starts_with("test_data_set_"));
        sets.sort_by_key(|p| data_set_number(p));
        for (k, set) in sets.iter().enumerate() {
            let feed = session
                .input_names()
                .iter()
                .enumerate()
                .map(|(i, input)| {
                    try_read_pb(set.join(format!("input_{i}.pb"))).map(|t| (input.clone(), t))
                })
                .collect::<Result<Vec<_>, _>>()
                .unwrap_or_else(|e| panic!("{name:?} set {k}: {e}"));
            let got = session
                .run(feed)
                .unwrap_or_else(|e| panic!("{name:?} set {k}: run: {e}"));
            for (i, (output, t)) in got.iter().enumerate() {
                fs::write(dest.join(format!("{k}_{i}.pb")), t.to_pb_bytes(output))
                    .expect("write output");
            }
        }
    }
}

/// Every output of every data set of the 10 real models is the same bits at
/// `RAYON_NUM_THREADS=1` and `=8`, each run in its own child process so the global pool
/// really has that many threads.
#[test]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn real_models_thread_invariant() {
    thread_invariant(None);
}

/// `real_models_thread_invariant` with `prefer_speed(true)`.
#[test]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn real_models_thread_invariant_prefer_speed() {
    thread_invariant(Some("1"));
}

/// `real_models_thread_invariant`, with `PREFER_SPEED_CHILD_ENV` set to `prefer_speed`.
fn thread_invariant(prefer_speed: Option<&str>) {
    let root = fixtures_root();
    let dir = tempfile::tempdir().expect("tempdir");
    for threads in ["1", "8"] {
        let env = [
            ("RAYON_NUM_THREADS", Some(threads)),
            (PREFER_SPEED_CHILD_ENV, prefer_speed),
        ];
        run_outputs_child(&root, &dir.path().join(threads), &env);
    }
    let (one, eight) = (dir.path().join("1"), dir.path().join("8"));
    assert_same_outputs(&one, &eight, "1 and 8 threads");
}

/// Every output of every data set of the 10 real models is the same bits at every ISA level
/// this host runs (`TURBONNX_ISA`) as at its native level, each in its own child process, all
/// from this one binary (G-R3).
#[test]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn real_models_isa_invariant() {
    isa_invariant(None);
}

/// `real_models_isa_invariant` with `prefer_speed(true)`.
#[test]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn real_models_isa_invariant_prefer_speed() {
    isa_invariant(Some("1"));
}

/// `real_models_isa_invariant`, with `PREFER_SPEED_CHILD_ENV` set to `prefer_speed`.
fn isa_invariant(prefer_speed: Option<&str>) {
    let root = fixtures_root();
    let dir = tempfile::tempdir().expect("tempdir");
    let native = dir.path().join("native");
    let speed = (PREFER_SPEED_CHILD_ENV, prefer_speed);
    run_outputs_child(&root, &native, &[("TURBONNX_ISA", None), speed]);
    for level in turbonnx_cpu::isa::levels_available() {
        let out = dir.path().join(level.name());
        run_outputs_child(&root, &out, &[("TURBONNX_ISA", Some(level.name())), speed]);
        assert_same_outputs(&native, &out, &format!("native and {}", level.name()));
    }
}

/// Runs `thread_invariant_child` in a fresh process writing under `out`, with `env` set (a
/// `None` value removes the variable).
fn run_outputs_child(root: &Path, out: &Path, env: &[(&str, Option<&str>)]) {
    let mut cmd = Command::new(std::env::current_exe().expect("test binary path"));
    cmd.args([
        "--exact",
        "thread_invariant_child",
        "--ignored",
        "--nocapture",
    ])
    .env(THREADS_CHILD_ENV, out)
    .env("TURBONNX_FIXTURES", root);
    for &(key, value) in env {
        match value {
            Some(v) => cmd.env(key, v),
            None => cmd.env_remove(key),
        };
    }
    let got = cmd.output().expect("spawn child");
    assert!(
        got.status.success(),
        "child with {env:?} failed:\n{}{}",
        String::from_utf8_lossy(&got.stdout),
        String::from_utf8_lossy(&got.stderr)
    );
}

/// Every output file a child wrote under `one` is byte-identical to the same file under
/// `other`, and every model and data set ran.
fn assert_same_outputs(one: &Path, other: &Path, what: &str) {
    let models = subdirs(one, |_| true);
    assert_eq!(models.len(), EXPECTED_MODELS, "models run: {models:?}");
    let (mut files, mut sets, mut differ) = (0, 0, Vec::new());
    for model in &models {
        let name = model.file_name().expect("model dir name");
        let mut outputs: Vec<PathBuf> = fs::read_dir(model)
            .expect("read child output")
            .map(|e| e.expect("dir entry").path())
            .collect();
        outputs.sort();
        let mut set_ids: Vec<String> = outputs
            .iter()
            .filter_map(|p| {
                p.file_name()?
                    .to_str()?
                    .split_once('_')
                    .map(|(k, _)| k.to_owned())
            })
            .collect();
        set_ids.dedup();
        sets += set_ids.len();
        assert_eq!(
            outputs.len(),
            fs::read_dir(other.join(name))
                .expect("read child output")
                .count(),
            "{name:?}: output count differs between {what}"
        );
        for path in outputs {
            let file = path.file_name().expect("file name");
            files += 1;
            if fs::read(&path).expect("read")
                != fs::read(other.join(name).join(file)).expect("read")
            {
                differ.push(format!("{name:?} {file:?}"));
            }
        }
    }
    println!(
        "{files} outputs of {sets} data sets of {} models compared: {what}",
        models.len()
    );
    assert_eq!(sets, EXPECTED_SETS, "data sets with outputs");
    assert!(
        differ.is_empty(),
        "{} of {files} outputs differ between {what}:\n{}",
        differ.len(),
        differ.join("\n")
    );
}

#[test]
fn check_detection_also_enforces_orts_own_self_agreement_floor() {
    // One query, one class: a box at (0,0)-(1,1) vs. a box at (0.02,0)-
    // (1.02,1). Intersection 0.98, union 1.02, IoU = 0.98/1.02 ~= 0.9608:
    // above the fixed 0.9 `iou_threshold` match gate (so it still counts as
    // one match), but the matched-pair IoU itself is what the self-
    // agreement floor compares against.
    let boxes =
        Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[1, 1, 4]), vec![0.5, 0.5, 1.0, 1.0]).unwrap());
    let logits = Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[1, 1, 1]), vec![5.0]).unwrap());
    let want_boxes =
        Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[1, 1, 4]), vec![0.52, 0.5, 1.0, 1.0]).unwrap());
    let want_logits = logits.clone();

    check_detection(
        (&boxes, &logits),
        (&want_boxes, &want_logits),
        0.0,
        0.9,
        0.95,
    )
    .expect("matched IoU ~0.9608 clears a 0.95 floor");

    let err = check_detection(
        (&boxes, &logits),
        (&want_boxes, &want_logits),
        0.0,
        0.9,
        0.98,
    )
    .expect_err("matched IoU ~0.9608 must not clear a 0.98 floor");
    assert!(err.contains("self-agreement"), "unexpected error: {err}");
}

/// The CTC bar: a flip on a near-tie frame passes and is named, a flip where ORT's margin over
/// our token is at least `CTC_NEAR_TIE` fails (also when ORT's own top two are close), and so
/// does agreement under `CTC_MIN_AGREEMENT`; a decoded
/// sequence as many token edits from ORT's as there are exempt frames passes, one more fails.
#[test]
fn ctc_bar_exempts_only_near_ties() {
    let logits = |frames: &[[f32; 3]]| {
        let v: Vec<f32> = frames.iter().flatten().copied().collect();
        Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[1, frames.len(), 3]), v).unwrap())
    };
    // ORT: 100 frames of token 1 by 2.0, then one near-tie (token 1 by 0.1).
    let mut ort = vec![[0.0, 2.0, 0.0]; 100];
    ort.push([0.0, 1.0, 0.9]);
    let want = logits(&ort);

    let mut tie = ort.clone();
    tie[100] = [0.0, 0.9, 1.0];
    let ok = ctc_bar(&logits(&tie), &want, 0, None).expect("a near-tie flip is exempt");
    assert!(
        ok.contains("frame 100: got 2, ORT 1 (ORT margin over our token 0.100)"),
        "{ok}"
    );
    // ORT decodes [1], ours [1, 2]: 1 token edit for 1 exempt frame.
    assert!(ok.contains("CTC edit distance 1"), "{ok}");

    // Blanks, then 1, a near-tie 2, 1: ORT decodes [1, 2, 1]. Our one near-tie flip of the 2 to
    // a 1 merges the run into [1]: 2 token edits for 1 exempt frame.
    let mut merge = vec![[2.0, 0.0, 0.0]; 100];
    merge.extend([[0.0, 2.0, 0.0], [0.0, 0.9, 1.0], [0.0, 2.0, 0.0]]);
    let mut merged = merge.clone();
    merged[101] = [0.0, 1.0, 0.9];
    let err = ctc_bar(&logits(&merged), &logits(&merge), 0, None)
        .expect_err("2 token edits for 1 near-tie frame fail");
    assert!(
        err.contains("2 token edits from ORT's, over the 1"),
        "{err}"
    );

    let mut sure = ort.clone();
    sure[3] = [0.0, 0.0, 2.0];
    let err = ctc_bar(&logits(&sure), &want, 0, None).expect_err("a flip by margin 2.0 fails");
    assert!(
        err.contains("frame 3: got 2, ORT 1 (ORT margin over our token 2.000)"),
        "{err}"
    );

    // ORT's top two are close (1.0 vs 0.9) but we take its third token, 3.0 below its best:
    // not a coin flip, so not exempt.
    let mut close = ort.clone();
    close[50] = [-2.0, 1.0, 0.9];
    let mut third = close.clone();
    third[50] = [1.0, 0.0, 0.0];
    let err = ctc_bar(&logits(&third), &logits(&close), 0, None)
        .expect_err("a token ORT ranks 3.0 below its best fails");
    assert!(
        err.contains("frame 50: got 0, ORT 1 (ORT margin over our token 3.000)"),
        "{err}"
    );

    // Two near-tie flips of 3 frames: agreement 1/3, under the floor.
    let short = logits(&[[0.0, 1.0, 0.9], [0.0, 1.0, 0.9], [0.0, 2.0, 0.0]]);
    let flipped = logits(&[[0.0, 0.9, 1.0], [0.0, 0.9, 1.0], [0.0, 2.0, 0.0]]);
    let err = ctc_bar(&flipped, &short, 0, None).expect_err("agreement 0.33 fails");
    assert!(err.contains("below 0.99"), "{err}");
}

/// G2's aarch64 STT bar: a near-tie flip fails off ORT's thread-unstable frames and passes on
/// one (named in the report); a flip by a wide margin fails on any frame.
#[test]
fn ctc_excuses_only_ort_unstable_near_ties_on_aarch64() {
    let logits = |frames: &[[f32; 3]]| {
        let v: Vec<f32> = frames.iter().flatten().copied().collect();
        Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[1, frames.len(), 3]), v).unwrap())
    };
    // 100 frames, so the one flip leaves agreement at the generic bar's 0.99 floor. Frame 1 is a
    // blank; on frame 2 ORT takes token 1 by 0.2 over token 2, which we take.
    let mut ort = vec![[0.0, 2.0, 0.0]; 100];
    ort[1] = [2.0, 0.0, 0.0];
    ort[2] = [0.0, 1.0, 0.8];
    let mut ours = ort.clone();
    ours[2] = [0.0, 0.8, 1.0];
    let (ours, want) = (logits(&ours), logits(&ort));
    let flip = "row 0 frame 2: got 2, ORT 1 (ORT margin over our token 0.200)";

    // Unlisted: an error, the generic bar's exemption notwithstanding.
    let err = ctc_bar(&ours, &want, 0, Some(&[47])).expect_err("an unlisted near-tie fails");
    assert!(
        err.contains("outside ORT's thread-unstable frames [47]"),
        "{err}"
    );
    assert!(err.contains(flip), "{err}");
    let r = check_ctc(&ours, &want, 0, &[]);
    if cfg!(target_arch = "aarch64") {
        assert_eq!(r, Err(ctc_bar(&ours, &want, 0, Some(&[])).unwrap_err()));
    } else {
        r.expect("other arches keep G1's near-tie exemption");
    }

    // Listed: passes, and the report names the frame.
    let ok = ctc_bar(&ours, &want, 0, Some(&[2])).expect("a listed near-tie passes");
    assert!(ok.contains(&format!("near-ties exempted: {flip}")), "{ok}");
    check_ctc(&ours, &want, 0, &[2]).expect("a listed near-tie passes on every arch");

    // A flip by ORT's margin 2.0 fails, listed or not, on every arch.
    let mut sure = ort.clone();
    sure[2] = [0.0, 0.0, 2.0];
    let wide = logits(&sure);
    let mut wide_ort = ort.clone();
    wide_ort[2] = [0.0, 2.0, 0.0];
    let wide_want = logits(&wide_ort);
    for only in [Some(&[2][..]), Some(&[][..]), None] {
        let err = ctc_bar(&wide, &wide_want, 0, only).expect_err("a wide-margin flip fails");
        assert!(
            err.contains("frame 2: got 2, ORT 1 (ORT margin over our token 2.000)"),
            "{err}"
        );
    }
    check_ctc(&wide, &wide_want, 0, &[2]).expect_err("a wide-margin flip fails on every arch");
}

#[test]
fn data_sets_sort_numerically_not_lexicographically() {
    let mut paths: Vec<PathBuf> = ["test_data_set_10", "test_data_set_2", "test_data_set_0"]
        .iter()
        .map(PathBuf::from)
        .collect();
    paths.sort_by_key(|p| data_set_number(p));
    let names: Vec<&str> = paths
        .iter()
        .map(|p| p.file_name().unwrap().to_str().unwrap())
        .collect();
    assert_eq!(
        names,
        ["test_data_set_0", "test_data_set_2", "test_data_set_10"]
    );
}

/// A minimal Identity(x) -> y model, written straight to `model_dir`, for
/// tests that only need `check_model` to get past loading the model.
fn write_identity_model(model_dir: &Path) {
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 14,
        }],
        graph: Some(GraphProto {
            node: vec![NodeProto {
                input: vec!["x".to_string()],
                output: vec!["y".to_string()],
                op_type: "Identity".to_string(),
                ..Default::default()
            }],
            input: vec![ValueInfoProto {
                name: "x".to_string(),
                ..Default::default()
            }],
            output: vec![ValueInfoProto {
                name: "y".to_string(),
                ..Default::default()
            }],
            ..Default::default()
        }),
        ..Default::default()
    };
    fs::write(model_dir.join("model.onnx"), model.encode_to_vec()).expect("write model.onnx");
}

#[test]
fn corrupt_input_fixture_is_a_collected_failure_not_a_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = dir.path().join("broken_model");
    fs::create_dir_all(&model_dir).expect("create model_dir");
    write_identity_model(&model_dir);
    fs::write(model_dir.join("meta.json"), "{}").expect("write meta.json");
    let set_dir = model_dir.join("test_data_set_0");
    fs::create_dir_all(&set_dir).expect("create set_dir");
    fs::write(set_dir.join("input_0.pb"), b"not a valid tensorproto").expect("write input_0.pb");

    let result = std::panic::catch_unwind(|| check_model("broken_model", &model_dir));
    let (row, failures) =
        result.expect("check_model must collect a broken fixture as a failure, not panic");
    assert!(row.contains("FAIL"), "row: {row}");
    assert_eq!(failures.len(), 1, "failures: {failures:#?}");
    assert!(
        failures[0].contains("decode") || failures[0].contains("from_proto"),
        "unexpected failure message: {}",
        failures[0]
    );
}

#[test]
fn missing_output_fixture_is_a_collected_failure_not_a_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = dir.path().join("broken_model");
    fs::create_dir_all(&model_dir).expect("create model_dir");
    write_identity_model(&model_dir);
    fs::write(model_dir.join("meta.json"), "{}").expect("write meta.json");
    let set_dir = model_dir.join("test_data_set_0");
    fs::create_dir_all(&set_dir).expect("create set_dir");
    let x = Tensor::F32(ArrayD::from_elem(IxDyn(&[1]), 1.0f32));
    fs::write(set_dir.join("input_0.pb"), x.to_proto("x").encode_to_vec())
        .expect("write input_0.pb");
    fs::write(set_dir.join("output_0.pb"), b"not a valid tensorproto").expect("write output_0.pb");

    let result = std::panic::catch_unwind(|| check_model("broken_model", &model_dir));
    let (row, failures) =
        result.expect("check_model must collect a broken fixture as a failure, not panic");
    assert!(row.contains("FAIL"), "row: {row}");
    assert_eq!(failures.len(), 1, "failures: {failures:#?}");
    assert!(
        failures[0].contains("decode") || failures[0].contains("from_proto"),
        "unexpected failure message: {}",
        failures[0]
    );
}

#[test]
fn unreadable_set_directory_is_a_collected_failure_not_a_panic() {
    let dir = tempfile::tempdir().expect("tempdir");
    let model_dir = dir.path().join("no_sets_model");
    fs::create_dir_all(&model_dir).expect("create model_dir");
    write_identity_model(&model_dir);
    fs::write(model_dir.join("meta.json"), "{}").expect("write meta.json");
    // No test_data_set_* directory at all: `fs::read_dir(model_dir)` itself
    // succeeds, but there is nothing to run.

    let result = std::panic::catch_unwind(|| check_model("no_sets_model", &model_dir));
    let (row, failures) =
        result.expect("check_model must collect a missing-sets fixture as a failure, not panic");
    assert!(row.contains("FAIL"), "row: {row}");
    assert_eq!(failures.len(), 1, "failures: {failures:#?}");
    assert!(
        failures[0].contains("test_data_set"),
        "unexpected failure message: {}",
        failures[0]
    );
}

/// The f32 models' constant MatMul and Gemm weights are held once on aarch64,
/// where `Sgemm` runs: each is packed at load and its decoded initializer is
/// gone, and that same session matches ORT. So are the Conv weights held in Winograd's form.
#[test]
#[cfg(target_arch = "aarch64")]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn f32_weights_are_held_once() {
    let root = fixtures_root();
    for name in ["auraface", "ppocr_v5_rec_deva", "rfdetr_nano", "rtmpose"] {
        let dir = root.join(name);
        let session = Session::from_path(&dir.join("model.onnx")).expect("load");
        let (packed, held) = session.prepacked_f32_weights();
        assert!(packed > 0, "{name}: no f32 weight was prepacked");
        assert_eq!(
            held, 0,
            "{name}: {held} of {packed} prepacked f32 weights are held twice"
        );
        // One packing per weight: no fixture has two nodes share a weight.
        assert_eq!(
            session.distinct_packings().1,
            packed,
            "{name}: a packing is shared"
        );
        let (wino, wino_held) = session.prepacked_winograd_weights();
        // One copy on every node: a conv holding U has dropped W. RF-DETR's input size is
        // symbolic, so its convs hold U too, run at whatever size they meet.
        assert_eq!(
            (wino > 0, wino_held),
            (name != "ppocr_v5_rec_deva", 0),
            "{name}: {wino_held} of {wino} Winograd weights are held twice"
        );
        let meta = fs::read_to_string(dir.join("meta.json")).expect("meta.json");
        let (row, failures) = check_session(name, &dir, &meta, &session);
        assert!(failures.is_empty(), "{row}\n{}", failures.join("\n"));
        println!(
            "{name}: {packed} prepacked f32 weights and {wino} in Winograd's form, none held \
             twice; {row}"
        );
    }
    // PP-OCRv6 det holds no constant MatMul, only convs, and its input size is symbolic.
    let session =
        Session::from_path(&root.join("ppocr_v6_det/model.onnx")).expect("load ppocr_v6_det");
    let (wino, wino_held) = session.prepacked_winograd_weights();
    assert!(
        wino > 0 && wino_held == 0,
        "ppocr_v6_det: {wino_held} of {wino} held twice"
    );
}

/// AuraFace's convs Winograd may take (`common::winograd_eligible_convs`), counted from the
/// file. Its input is 112x112, so none has a static output under 7x7, no weight is shared, and
/// no dynamic quantize reads any. `prefer_speed(true)` holds U for every one of them and none
/// beside W; the default budget holds fewer. Both sessions match ORT.
#[test]
#[cfg(target_arch = "aarch64")]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn prefer_speed_stores_every_eligible_conv() {
    let dir = fixtures_root().join("auraface");
    let path = dir.join("model.onnx");
    let eligible = common::winograd_eligible_convs(&load_model(&path).expect("load auraface"));
    let meta = fs::read_to_string(dir.join("meta.json")).expect("meta.json");
    let fast = SessionOptions::default().prefer_speed(true);
    let speed = Session::from_path_with_options(&path, fast).expect("load prefer_speed");
    let plain = Session::from_path(&path).expect("load");
    let (stored, held) = speed.prepacked_winograd_weights();
    let default = plain.winograd_outputs().len();
    println!("auraface: {eligible} eligible convs; prefer_speed holds {stored}, default {default}");
    assert!(eligible > 0);
    assert_eq!((stored, held), (eligible, 0), "prefer_speed");
    assert!(default < eligible, "the default budget holds every conv");
    for (what, session) in [("prefer_speed", &speed), ("default", &plain)] {
        let (row, failures) = check_session("auraface", &dir, &meta, session);
        assert!(
            failures.is_empty(),
            "{what}: {row}\n{}",
            failures.join("\n")
        );
    }
}

/// The f32 conv models run their convs on `turbonnx_cpu::Sgemm` on aarch64:
/// its call count grows across a run that matches ORT. YuNet and MiniFASNet
/// hold no constant MatMul or Gemm, so their calls are Conv's.
#[test]
#[cfg(target_arch = "aarch64")]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn conv_models_run_on_own_sgemm() {
    let root = fixtures_root();
    for name in ["yunet", "minifasnet", "rtmpose"] {
        let dir = root.join(name);
        let session = Session::from_path(&dir.join("model.onnx")).expect("load");
        let meta = fs::read_to_string(dir.join("meta.json")).expect("meta.json");
        let before = turbonnx_cpu::sgemm_calls();
        let (row, failures) = check_session(name, &dir, &meta, &session);
        let calls = turbonnx_cpu::sgemm_calls() - before;
        assert!(failures.is_empty(), "{row}\n{}", failures.join("\n"));
        assert!(calls > 0, "{name}: no Sgemm call in a run");
        println!("{name}: {calls} Sgemm calls; {row}");
    }
}

/// The int8 models' weights are held once: every prepacked weight's decoded
/// initializer is gone after load, the MatMuls holding them are the fused
/// dynamic-int8 ones, and that same session matches ORT.
#[test]
#[ignore = "needs TURBONNX_FIXTURES; run: cargo test -p turbonnx-onnx --release -- --ignored"]
fn int8_weights_are_held_once() {
    let root = fixtures_root();
    for name in ["stt_int8", "rfdetr_nano_int8"] {
        let dir = root.join(name);
        let session = Session::from_path(&dir.join("model.onnx")).expect("load");
        let (packed, held) = session.prepacked_weights();
        assert!(packed > 0, "{name}: no weight was prepacked");
        assert_eq!(
            held, 0,
            "{name}: {held} of {packed} prepacked weights are held twice"
        );
        // The weights are packed into the fused dynamic-int8 MatMuls, which
        // still match ORT.
        let fused = session.opt_stats().0["dq_matmul"];
        assert!(fused > 0, "{name}: no MatMulInteger was fused");
        let meta = fs::read_to_string(dir.join("meta.json")).expect("meta.json");
        let (row, failures) = check_session(name, &dir, &meta, &session);
        assert!(failures.is_empty(), "{row}\n{}", failures.join("\n"));
        println!(
            "{name}: {packed} prepacked weights, none held twice; {fused} MatMuls fused; {row}"
        );
    }
}
