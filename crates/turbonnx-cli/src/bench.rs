//! `turbonnx bench`: time a model against seeded uniform-[0,1) inputs, or
//! a fixture's `input_*.pb`, optionally with a per-op-type profile and the
//! process's peak RSS.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use turbonnx_onnx::onnx::{self, tensor_shape_proto, type_proto};
use turbonnx_onnx::{DType, NodeTiming, Session, SessionOptions, Tensor};

use crate::CliError;

pub(crate) struct BenchArgs {
    pub(crate) dims_map: HashMap<String, i64>,
    pub(crate) iters: u32,
    pub(crate) warmup: u32,
    pub(crate) seed: u64,
    pub(crate) json: bool,
    /// A `test_data_set_*` dir: `input_<i>.pb` feeds the i-th non-initializer
    /// graph input (the order `real_models.rs` and the oracle use).
    pub(crate) inputs: Option<PathBuf>,
    pub(crate) profile: bool,
    pub(crate) prefer_speed: bool,
}

pub(crate) fn bench_cmd(model_path: &Path, args: BenchArgs) -> Result<(), CliError> {
    let BenchArgs {
        dims_map,
        iters,
        warmup,
        seed,
        json,
        inputs,
        profile,
        prefer_speed,
    } = args;
    let opts = SessionOptions::default().prefer_speed(prefer_speed);
    let session = Session::from_path_with_options(model_path, opts)?;
    let load_max_rss_bytes = max_rss_bytes();

    let base_inputs = match &inputs {
        Some(dir) => fixture_inputs(&session, dir)?,
        None => noise_inputs(&session, session.graph_inputs(), &dims_map, seed)?,
    };

    for _ in 0..warmup {
        session.run(base_inputs.clone())?;
    }

    let mut samples_ms = Vec::with_capacity(iters as usize);
    let mut op_samples: Vec<OpSamples> = Vec::new();
    let mut node_samples: Vec<NodeSamples> = Vec::new();
    for _ in 0..iters {
        let feed = base_inputs.clone();
        let start = Instant::now();
        if profile {
            let (_, timings) = session.run_profiled(feed)?;
            let wall = start.elapsed();
            record_profile(&mut op_samples, &timings, wall.as_nanos());
            record_nodes(&mut node_samples, &timings);
            samples_ms.push(wall.as_secs_f64() * 1000.0);
        } else {
            session.run(feed)?;
            samples_ms.push(start.elapsed().as_secs_f64() * 1000.0);
        }
    }
    // ponytail: no CPU pinning. Every op that splits its work runs on
    // Rayon's global pool (one thread per core unless RAYON_NUM_THREADS says
    // otherwise; RAYON_NUM_THREADS=1 makes everything single-threaded).
    // Nothing pins this process to cores, so a noisy neighbour can still
    // skew a sample. Pin the process or report a trimmed mean if bench
    // variance on a loaded machine becomes a real problem.
    samples_ms.sort_by(f64::total_cmp);

    let median_ms = median(&samples_ms);
    let p90_ms = percentile(&samples_ms, 0.9);
    let rows = profile.then(|| profile_rows(op_samples, median_ms));
    let inputs_kind = if inputs.is_some() { "fixture" } else { "noise" };

    if json {
        let mut out = serde_json::json!({
            "median_ms": median_ms,
            "p90_ms": p90_ms,
            "samples_ms": samples_ms,
            "iters": iters,
            "warmup": warmup,
            "inputs": inputs_kind,
            "load_max_rss_bytes": load_max_rss_bytes,
            "prefer_speed": prefer_speed,
        });
        if let Some(rows) = &rows {
            out["profile"] = rows
                .iter()
                .map(|r| {
                    serde_json::json!({
                        "op_type": r.op_type,
                        "nodes": r.nodes,
                        "median_ms": r.median_ms,
                        "percent": r.percent,
                    })
                })
                .collect();
            out["node_profile"] = node_samples
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "name": s.name,
                        "op_type": s.op_type,
                        "median_ms": nanos_median_ms(&s.nanos),
                    })
                })
                .collect();
        }
        // Read last, so it covers every run above.
        out["max_rss_bytes"] = max_rss_bytes().into();
        println!("{out}");
    } else {
        println!("median: {median_ms:.3} ms");
        println!("p90:    {p90_ms:.3} ms");
        println!("iters: {iters}  warmup: {warmup}  inputs: {inputs_kind}");
        if let Some(rows) = &rows {
            println!();
            println!("{:<28} {:>6} {:>12} {:>7}", "op", "nodes", "median ms", "%");
            for r in rows {
                println!(
                    "{:<28} {:>6} {:>12.3} {:>7.1}",
                    r.op_type, r.nodes, r.median_ms, r.percent
                );
            }
        }
        println!(
            "max RSS: {:.1} MiB (after load: {:.1} MiB)",
            max_rss_bytes() as f64 / MIB,
            load_max_rss_bytes as f64 / MIB
        );
    }
    Ok(())
}

pub(crate) struct RowsArgs {
    pub(crate) iters: u32,
    pub(crate) warmup: u32,
    pub(crate) seed: u64,
    pub(crate) json: bool,
    /// Every row's logits (`forward_rows`), not the last row's.
    pub(crate) all_logits: bool,
}

/// `turbonnx bench <model dir>`: one forward of m seeded ids after `context` cached positions,
/// for each m in `rows`. Each iteration runs every m once, starting at a rotated m, and rolls
/// the cache back to `context` after each; the medians are per m.
pub(crate) fn rows_cmd(
    dir: &Path,
    rows: &[usize],
    context: usize,
    args: RowsArgs,
) -> Result<(), CliError> {
    let RowsArgs {
        iters,
        warmup,
        seed,
        json,
        all_logits,
    } = args;
    if rows.is_empty() || rows.contains(&0) {
        return Err(CliError::Runtime(
            "--rows needs one or more counts above 0".into(),
        ));
    }
    let model = turbonnx_llm::Decoder::load(dir)?;
    let vocab = model.spec().vocab_size;
    let mut rng = SplitMix64::new(seed);
    let mut ids = |n: usize| -> Vec<u32> {
        (0..n)
            .map(|_| (rng.next_unit() * vocab as f64) as u32)
            .collect()
    };
    let mut cache = turbonnx_llm::KvCache::new(&model);
    if context > 0 {
        model.forward(&ids(context), &mut cache, None)?;
    }
    let load_before = load_average();
    let mut samples = vec![Vec::with_capacity(iters as usize); rows.len()];
    for it in 0..warmup + iters {
        for j in 0..rows.len() {
            let r = (j + it as usize) % rows.len();
            let step = ids(rows[r]);
            let start = Instant::now();
            if all_logits {
                model.forward_rows(&step, &mut cache, 0)?;
            } else {
                model.forward(&step, &mut cache, None)?;
            }
            let ms = start.elapsed().as_secs_f64() * 1000.0;
            cache.truncate(context);
            if it >= warmup {
                samples[r].push(ms);
            }
        }
    }
    let load_after = load_average();
    let medians: Vec<f64> = samples
        .iter_mut()
        .map(|s| {
            s.sort_by(f64::total_cmp);
            median(s)
        })
        .collect();
    if json {
        let per: Vec<_> = rows
            .iter()
            .zip(&medians)
            .zip(&samples)
            .map(|((&m, &med), s)| {
                serde_json::json!({
                    "rows": m,
                    "median_ms": med,
                    "p90_ms": percentile(s, 0.9),
                    "ratio": med / medians[0],
                })
            })
            .collect();
        let out = serde_json::json!({
            "context": context,
            "iters": iters,
            "warmup": warmup,
            "all_logits": all_logits,
            "load_before": load_before,
            "load_after": load_after,
            "context_after": cache.len(),
            "forward": per,
        });
        println!("{out}");
    } else {
        println!("context: {context}  iters: {iters}  warmup: {warmup}");
        println!(
            "{:>6} {:>12} {:>12} {:>8}",
            "rows", "median ms", "p90 ms", "ratio"
        );
        for ((&m, &med), s) in rows.iter().zip(&medians).zip(&samples) {
            let p90 = percentile(s, 0.9);
            println!("{m:>6} {med:>12.3} {p90:>12.3} {:>8.3}", med / medians[0]);
        }
        println!("load: {load_before:.2} before, {load_after:.2} after");
    }
    Ok(())
}

/// The one-minute load average, or 0 where it can't be read.
#[cfg(unix)]
fn load_average() -> f64 {
    let mut load = [0f64; 3];
    // SAFETY: `getloadavg` writes at most the one sample it is asked for into `load`.
    if unsafe { libc::getloadavg(load.as_mut_ptr(), 1) } == 1 {
        load[0]
    } else {
        0.0
    }
}

#[cfg(not(unix))]
fn load_average() -> f64 {
    0.0
}

const MIB: f64 = 1024.0 * 1024.0;

/// The bucket for time spent in `Session::run` outside every node's kernel
/// (value-map inserts, evictions, the feed), as in the O2 recon.
const BOOKKEEPING: &str = "_session_bookkeeping";

/// One op type's per-iteration kernel-time sums, plus its node count.
struct OpSamples {
    op_type: String,
    nodes: usize,
    nanos: Vec<u128>,
}

/// One executed node's kernel time per iteration, by its position in the run.
struct NodeSamples {
    name: String,
    op_type: String,
    nanos: Vec<u128>,
}

struct ProfileRow {
    op_type: String,
    nodes: usize,
    median_ms: f64,
    percent: f64,
}

/// Adds one iteration: each op type's summed node time, and `wall` minus
/// all of them as `_session_bookkeeping` (node count 0).
fn record_profile(acc: &mut Vec<OpSamples>, timings: &[NodeTiming], wall: u128) {
    let mut sums: Vec<(&str, usize, u128)> = Vec::new();
    let mut total: u128 = 0;
    for t in timings {
        total += u128::from(t.nanos);
        match sums.iter_mut().find(|(op, _, _)| *op == t.op_type) {
            Some(entry) => {
                entry.1 += 1;
                entry.2 += u128::from(t.nanos);
            }
            None => sums.push((t.op_type.as_str(), 1, u128::from(t.nanos))),
        }
    }
    sums.push((BOOKKEEPING, 0, wall.saturating_sub(total)));
    for (op, nodes, nanos) in sums {
        match acc.iter_mut().find(|s| s.op_type == op) {
            Some(s) => s.nanos.push(nanos),
            None => acc.push(OpSamples {
                op_type: op.to_string(),
                nodes,
                nanos: vec![nanos],
            }),
        }
    }
}

/// Adds one iteration's per-node times: the nodes run in the same order every run.
fn record_nodes(acc: &mut Vec<NodeSamples>, timings: &[NodeTiming]) {
    for (i, t) in timings.iter().enumerate() {
        match acc.get_mut(i) {
            Some(s) => s.nanos.push(u128::from(t.nanos)),
            None => acc.push(NodeSamples {
                name: t.node_name.clone(),
                op_type: t.op_type.clone(),
                nanos: vec![u128::from(t.nanos)],
            }),
        }
    }
}

fn nanos_median_ms(nanos: &[u128]) -> f64 {
    let mut ms: Vec<f64> = nanos.iter().map(|&n| n as f64 / 1e6).collect();
    ms.sort_by(f64::total_cmp);
    median(&ms)
}

/// Median ms per op type, slowest first; `percent` is of the median run.
fn profile_rows(acc: Vec<OpSamples>, run_median_ms: f64) -> Vec<ProfileRow> {
    let mut rows: Vec<ProfileRow> = acc
        .into_iter()
        .map(|s| {
            let median_ms = nanos_median_ms(&s.nanos);
            let percent = if run_median_ms > 0.0 {
                median_ms / run_median_ms * 100.0
            } else {
                0.0
            };
            ProfileRow {
                op_type: s.op_type,
                nodes: s.nodes,
                median_ms,
                percent,
            }
        })
        .collect();
    rows.sort_by(|a, b| b.median_ms.total_cmp(&a.median_ms));
    rows
}

/// Peak resident set size of this process so far, in bytes (`getrusage`'s
/// `ru_maxrss`: bytes on macOS, KiB on Linux and the BSDs). 0 where it
/// can't be read.
#[cfg(unix)]
fn max_rss_bytes() -> u64 {
    // SAFETY: `getrusage` only writes the `rusage` we hand it; an all-zero
    // `rusage` is a valid value of that plain-integer C struct.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return 0;
        }
        usage
    };
    let raw = u64::try_from(usage.ru_maxrss).unwrap_or(0);
    if cfg!(target_vendor = "apple") {
        raw
    } else {
        raw.saturating_mul(1024)
    }
}

#[cfg(not(unix))]
fn max_rss_bytes() -> u64 {
    0
}

/// `input_<i>.pb` from `dir` for each non-initializer graph input, in order.
fn fixture_inputs(session: &Session, dir: &Path) -> Result<Vec<(String, Tensor)>, CliError> {
    session
        .input_names()
        .into_iter()
        .enumerate()
        .map(|(i, name)| {
            let file = dir.join(format!("input_{i}.pb"));
            let bytes = std::fs::read(&file).map_err(|e| {
                CliError::Runtime(format!("reading input '{name}' from {file:?}: {e}"))
            })?;
            let tensor = Tensor::from_pb_bytes(&bytes)
                .map_err(|e| CliError::Runtime(format!("decoding input {file:?}: {e}")))?;
            Ok((name, tensor))
        })
        .collect()
}

fn noise_inputs(
    session: &Session,
    graph_inputs: &[onnx::ValueInfoProto],
    dims_map: &HashMap<String, i64>,
    seed: u64,
) -> Result<Vec<(String, Tensor)>, CliError> {
    let mut rng = SplitMix64::new(seed);
    let mut base_inputs = Vec::with_capacity(session.input_names().len());
    for name in session.input_names() {
        let vi = graph_inputs
            .iter()
            .find(|vi| vi.name == name)
            .ok_or_else(|| {
                CliError::Runtime(format!("input '{name}' has no declared type in the model"))
            })?;
        base_inputs.push((name, build_bench_input(vi, dims_map, &mut rng)?));
    }
    Ok(base_inputs)
}

fn median(sorted: &[f64]) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let n = sorted.len();
    if n.is_multiple_of(2) {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    } else {
        sorted[n / 2]
    }
}

/// Nearest-rank percentile (no interpolation between samples): simple, and
/// `bench`'s own `iters` default (20) is too small for interpolation to be
/// meaningfully more accurate anyway.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64) * p).round();
    // `idx` is finite and in `[0, len-1]` by construction (`p` in `[0,1]`);
    // `as usize` on a negative-or-NaN float would be the one way this could
    // misbehave, so clamp explicitly instead of trusting that.
    let idx = if idx.is_finite() && idx > 0.0 {
        idx as usize
    } else {
        0
    };
    sorted[idx.min(sorted.len() - 1)]
}

/// clap's `--dims` parser: a malformed value is a usage error (exit 2).
pub(crate) fn parse_dims(arg: &str) -> Result<HashMap<String, i64>, String> {
    arg.split(',')
        .filter(|entry| !entry.is_empty())
        .map(|entry| {
            let (name, value) = entry
                .split_once('=')
                .ok_or_else(|| format!("entry '{entry}' is not NAME=VALUE"))?;
            let value: i64 = value
                .trim()
                .parse()
                .map_err(|_| format!("'{name}' value '{value}' is not an integer"))?;
            Ok((name.to_string(), value))
        })
        .collect()
}

/// A seeded uniform-[0,1) tensor matching `vi`'s declared dtype and shape,
/// filling every `dim_param` from `dims_map` (an absent one is a usage-
/// style error naming it) and erroring (rather than panicking or
/// overflowing) on a shape too large to allocate. Non-float dtypes are
/// filled with zero (per the bench spec: timing doesn't need real integer
/// data, and "uniform [0,1) cast to the dtype" would just be zero anyway
/// for anything stricter than a float).
fn build_bench_input(
    vi: &onnx::ValueInfoProto,
    dims_map: &HashMap<String, i64>,
    rng: &mut SplitMix64,
) -> Result<Tensor, CliError> {
    let tensor_type = match vi.r#type.as_ref().and_then(|t| t.value.as_ref()) {
        Some(type_proto::Value::TensorType(t)) => t,
        _ => {
            return Err(CliError::Runtime(format!(
                "input '{}' is not a plain tensor type; bench can't fill it",
                vi.name
            )));
        }
    };
    let dtype = DType::from_onnx(tensor_type.elem_type)
        .map_err(|e| CliError::Runtime(format!("input '{}': {e}", vi.name)))?;

    let dim_protos: &[tensor_shape_proto::Dimension] = tensor_type
        .shape
        .as_ref()
        .map(|s| s.dim.as_slice())
        .unwrap_or(&[]);

    let mut shape = Vec::with_capacity(dim_protos.len());
    for d in dim_protos {
        let value: i64 = match &d.value {
            Some(tensor_shape_proto::dimension::Value::DimValue(v)) => *v,
            Some(tensor_shape_proto::dimension::Value::DimParam(p)) => {
                *dims_map.get(p).ok_or_else(|| {
                    CliError::Runtime(format!(
                        "missing --dims for dim_param '{p}' (input '{}')",
                        vi.name
                    ))
                })?
            }
            None => {
                return Err(CliError::Runtime(format!(
                    "input '{}' has a dimension with no value and no dim_param",
                    vi.name
                )));
            }
        };
        let value = usize::try_from(value).map_err(|_| {
            CliError::Runtime(format!("input '{}': dim {value} is negative", vi.name))
        })?;
        shape.push(value);
    }

    let len = checked_product(&shape)?;
    build_uniform_tensor(dtype, &shape, len, rng)
}

fn checked_product(dims: &[usize]) -> Result<usize, CliError> {
    dims.iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| CliError::Runtime(format!("dims {dims:?}: the element count overflows")))
}

fn dtype_elem_size(dtype: DType) -> usize {
    match dtype {
        DType::F32 | DType::I32 => 4,
        DType::F64 | DType::I64 => 8,
        DType::I8 | DType::U8 | DType::Bool => 1,
    }
}

/// Builds a `Tensor` by hand-assembling a `TensorProto` (dims, data_type,
/// raw_data) and decoding it through `Tensor::from_proto` -- the same path
/// every other tensor in this crate takes, and the only one available
/// without `turbonnx-cli` depending on `ndarray` or `prost` directly just
/// to build an array.
fn build_uniform_tensor(
    dtype: DType,
    shape: &[usize],
    len: usize,
    rng: &mut SplitMix64,
) -> Result<Tensor, CliError> {
    let elem_size = dtype_elem_size(dtype);
    turbonnx_onnx::ops::check_tensor_bytes("bench input", len, elem_size)?;
    let total_bytes = len
        .checked_mul(elem_size)
        .ok_or_else(|| CliError::Runtime(format!("shape {shape:?}: the byte size overflows")))?;

    let mut raw = Vec::new();
    raw.try_reserve_exact(total_bytes).map_err(|_| {
        CliError::Runtime(format!(
            "allocating {total_bytes} bytes for shape {shape:?} failed (too large for this machine)"
        ))
    })?;

    for _ in 0..len {
        match dtype {
            DType::F32 => raw.extend_from_slice(&(rng.next_unit() as f32).to_le_bytes()),
            DType::F64 => raw.extend_from_slice(&rng.next_unit().to_le_bytes()),
            DType::I64 => raw.extend_from_slice(&0i64.to_le_bytes()),
            DType::I32 => raw.extend_from_slice(&0i32.to_le_bytes()),
            DType::I8 | DType::U8 | DType::Bool => raw.push(0u8),
        }
    }

    let dims: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
    let proto = onnx::TensorProto {
        dims,
        data_type: dtype.onnx_code(),
        raw_data: raw.into(),
        ..Default::default()
    };
    Tensor::from_proto(&proto).map_err(CliError::from)
}

/// splitmix64 (Vigna, 2015): a small, deterministic, dependency-free PRNG,
/// good enough for "seeded uniform inputs to warm the cache and time a
/// run" -- `bench` has no statistical requirement beyond repeatability.
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> SplitMix64 {
        SplitMix64(seed)
    }

    /// The next value in `[0, 1)`, from the top 53 bits of the next raw
    /// 64-bit output (the standard float-from-u64 recipe).
    fn next_unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}
