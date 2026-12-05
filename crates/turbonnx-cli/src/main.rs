//! `turbonnx`: the M1 CLI over `turbonnx-onnx`.
//!
//! Three subcommands: `info` (inspect a model, never errors on an
//! unsupported op -- it's the one place to go look for them), `run` (feed
//! `.pb` tensors through the model, write its outputs as `.pb` files), and
//! `bench` (time the model against seeded random inputs). Every failure
//! prints `error: <message>` to stderr and exits non-zero; nothing in this
//! file panics.
//!
//! Exit codes: 0 ok; 1 a runtime or model error; 2 a clap usage error
//! (handled by clap itself); 3 an unsupported op, for `run` and `bench`
//! only -- `info` lists unsupported ops instead of failing on them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::{Parser, Subcommand};
use turbonnx_onnx::onnx::{self, tensor_shape_proto, type_proto};
use turbonnx_onnx::{DType, Session, Tensor, TurbonnxError};

#[derive(Parser)]
#[command(name = "turbonnx", version, about = "A pure-Rust ONNX runtime CLI")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Inspect a model: IR version, opsets, inputs/outputs, op histogram,
    /// and any unsupported ops. Always exits 0.
    Info {
        model: PathBuf,
        #[arg(long)]
        json: bool,
    },
    /// Run a model against `.pb` tensor inputs and write each output as
    /// `<out>/<output_name>.pb`.
    Run {
        model: PathBuf,
        /// `name=file.pb`, repeatable.
        #[arg(long = "input", value_name = "NAME=FILE")]
        inputs: Vec<String>,
        #[arg(long, default_value = ".")]
        out: PathBuf,
    },
    /// Time a model against seeded uniform-[0,1) inputs.
    Bench {
        model: PathBuf,
        /// `dim_param=value,...`, required for every dynamic dim the
        /// model has.
        #[arg(long)]
        dims: Option<String>,
        #[arg(long, default_value_t = 20)]
        iters: u32,
        #[arg(long, default_value_t = 3)]
        warmup: u32,
        #[arg(long, default_value_t = 0)]
        seed: u64,
        #[arg(long)]
        json: bool,
    },
}

/// This crate's own error type: just enough to pick the right exit code.
/// A `TurbonnxError::Unsupported` becomes `Unsupported` (exit 3, `run`/
/// `bench` only); everything else -- I/O, a malformed model, a bad
/// `--input`/`--dims` argument -- becomes `Runtime` (exit 1).
enum CliError {
    Runtime(String),
    Unsupported(String),
}

impl From<TurbonnxError> for CliError {
    fn from(e: TurbonnxError) -> Self {
        if let TurbonnxError::Unsupported { .. } = &e {
            CliError::Unsupported(e.to_string())
        } else {
            CliError::Runtime(e.to_string())
        }
    }
}

fn main() {
    // `Cli::parse()` already handles `--help`/`--version` (exit 0) and any
    // clap usage error (exit 2) itself.
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Info { model, json } => info_cmd(&model, json),
        Command::Run { model, inputs, out } => run_cmd(&model, &inputs, &out),
        Command::Bench {
            model,
            dims,
            iters,
            warmup,
            seed,
            json,
        } => bench_cmd(&model, dims.as_deref(), iters, warmup, seed, json),
    };
    match result {
        Ok(()) => {}
        Err(CliError::Runtime(msg)) => {
            eprintln!("error: {msg}");
            std::process::exit(1);
        }
        Err(CliError::Unsupported(msg)) => {
            eprintln!("error: {msg}");
            std::process::exit(3);
        }
    }
}

// --- info --------------------------------------------------------------

fn info_cmd(model_path: &Path, json: bool) -> Result<(), CliError> {
    let model = onnx::load_model(model_path)?;
    let graph = model
        .graph
        .as_ref()
        .ok_or_else(|| CliError::Runtime("model has no graph".to_string()))?;

    let opsets: Vec<(String, i64)> = model
        .opset_import
        .iter()
        .map(|o| (o.domain.clone(), o.version))
        .collect();

    let mut ops: std::collections::BTreeMap<String, u64> = std::collections::BTreeMap::new();
    let mut unsupported: Vec<String> = Vec::new();
    for node in &graph.node {
        *ops.entry(node.op_type.clone()).or_insert(0) += 1;
        if !turbonnx_onnx::ops::is_supported(&node.domain, &node.op_type)
            && !unsupported.contains(&node.op_type)
        {
            unsupported.push(node.op_type.clone());
        }
    }

    if json {
        let to_json = |vis: &[onnx::ValueInfoProto]| -> serde_json::Value {
            serde_json::Value::Array(
                vis.iter()
                    .map(|vi| {
                        let (dtype, dims) = tensor_type_info(vi);
                        serde_json::json!({"name": vi.name, "dtype": dtype, "dims": dims})
                    })
                    .collect(),
            )
        };
        let payload = serde_json::json!({
            "ir_version": model.ir_version,
            "opsets": opsets.iter().map(|(d, v)| serde_json::json!({"domain": d, "version": v})).collect::<Vec<_>>(),
            "inputs": to_json(&graph.input),
            "outputs": to_json(&graph.output),
            "ops": ops,
            "unsupported": unsupported,
        });
        println!("{payload}");
    } else {
        println!("IR version: {}", model.ir_version);
        println!("Opsets:");
        for (domain, version) in &opsets {
            let name = if domain.is_empty() {
                "ai.onnx"
            } else {
                domain.as_str()
            };
            println!("  {name}: {version}");
        }
        println!("Inputs:");
        for vi in &graph.input {
            println!("  {}", describe_value_info(vi));
        }
        println!("Outputs:");
        for vi in &graph.output {
            println!("  {}", describe_value_info(vi));
        }
        println!("Ops:");
        for (op, count) in &ops {
            println!("  {op}: {count}");
        }
        if unsupported.is_empty() {
            println!("Unsupported ops: none");
        } else {
            println!("Unsupported ops: {}", unsupported.join(", "));
        }
    }
    Ok(())
}

/// `(dtype name, dims)` for an input/output's declared tensor type; `dims`
/// entries are a number (`dim_value`), a string (`dim_param`), or `null`
/// (a dimension with neither -- an unusual but legal, fully unknown rank
/// position). Anything that isn't a plain tensor type (sequence, map,
/// optional, or no type at all) reports `"unknown"`/no dims: `info` is an
/// inspection tool, not a validator.
fn tensor_type_info(vi: &onnx::ValueInfoProto) -> (String, Vec<serde_json::Value>) {
    let tensor = match vi.r#type.as_ref().and_then(|t| t.value.as_ref()) {
        Some(type_proto::Value::TensorType(t)) => t,
        _ => return ("unknown".to_string(), Vec::new()),
    };
    let dims = tensor
        .shape
        .as_ref()
        .map(|s| s.dim.iter().map(dim_to_json).collect())
        .unwrap_or_default();
    (dtype_name(tensor.elem_type), dims)
}

fn dim_to_json(d: &tensor_shape_proto::Dimension) -> serde_json::Value {
    match &d.value {
        Some(tensor_shape_proto::dimension::Value::DimValue(v)) => serde_json::json!(v),
        Some(tensor_shape_proto::dimension::Value::DimParam(p)) => serde_json::json!(p),
        None => serde_json::Value::Null,
    }
}

fn dtype_name(code: i32) -> String {
    match DType::from_onnx(code) {
        Ok(DType::F32) => "f32".to_string(),
        Ok(DType::F64) => "f64".to_string(),
        Ok(DType::I64) => "i64".to_string(),
        Ok(DType::I32) => "i32".to_string(),
        Ok(DType::I8) => "i8".to_string(),
        Ok(DType::U8) => "u8".to_string(),
        Ok(DType::Bool) => "bool".to_string(),
        Err(_) => format!("onnx_dtype_{code}"),
    }
}

fn describe_value_info(vi: &onnx::ValueInfoProto) -> String {
    let (dtype, dims) = tensor_type_info(vi);
    let dims: Vec<String> = dims
        .iter()
        .map(|d| match d {
            serde_json::Value::Null => "?".to_string(),
            other => other.to_string().trim_matches('"').to_string(),
        })
        .collect();
    format!("{}: {dtype} [{}]", vi.name, dims.join(", "))
}

// --- run -----------------------------------------------------------------

fn run_cmd(model_path: &Path, input_args: &[String], out: &Path) -> Result<(), CliError> {
    let feeds = parse_inputs(input_args)?;

    let model = onnx::load_model(model_path)?;
    let session = Session::new(model)?;

    let mut feed = Vec::with_capacity(feeds.len());
    for (name, file) in &feeds {
        let bytes = std::fs::read(file)
            .map_err(|e| CliError::Runtime(format!("reading input {file:?}: {e}")))?;
        let tensor = Tensor::from_pb_bytes(&bytes)
            .map_err(|e| CliError::Runtime(format!("decoding input {file:?}: {e}")))?;
        feed.push((name.clone(), tensor));
    }

    let outputs = session.run(feed)?;

    // Every output name is mapped to a filesystem-safe filename *before*
    // anything is written, and checked for collisions up front, so a
    // colliding pair of outputs errors out (exit 1) without silently
    // overwriting one with the other, or writing anything at all.
    let mapped_names: Vec<String> = outputs
        .iter()
        .map(|(name, _)| map_output_filename(name))
        .collect();
    let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for ((name, _), mapped) in outputs.iter().zip(&mapped_names) {
        if !seen.insert(mapped.as_str()) {
            return Err(CliError::Runtime(format!(
                "outputs '{name}' and another output both map to the file name '{mapped}.pb'"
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

fn parse_inputs(args: &[String]) -> Result<Vec<(String, PathBuf)>, CliError> {
    args.iter()
        .map(|arg| {
            arg.split_once('=')
                .map(|(name, file)| (name.to_string(), PathBuf::from(file)))
                .ok_or_else(|| {
                    CliError::Runtime(format!("--input '{arg}' is not NAME=FILE (missing '=')"))
                })
        })
        .collect()
}

// --- bench -----------------------------------------------------------------

fn bench_cmd(
    model_path: &Path,
    dims_arg: Option<&str>,
    iters: u32,
    warmup: u32,
    seed: u64,
    json: bool,
) -> Result<(), CliError> {
    if iters == 0 {
        return Err(CliError::Runtime("--iters must be at least 1".to_string()));
    }
    let dims_map = parse_dims(dims_arg)?;

    let model = onnx::load_model(model_path)?;
    let graph_inputs: Vec<onnx::ValueInfoProto> = model
        .graph
        .as_ref()
        .ok_or_else(|| CliError::Runtime("model has no graph".to_string()))?
        .input
        .clone();

    let session = Session::new(model)?;

    let mut rng = SplitMix64::new(seed);
    let mut base_inputs = Vec::with_capacity(session.input_names().len());
    for name in session.input_names() {
        let vi = graph_inputs
            .iter()
            .find(|vi| vi.name == name)
            .ok_or_else(|| {
                CliError::Runtime(format!("input '{name}' has no declared type in the model"))
            })?;
        base_inputs.push((name, build_bench_input(vi, &dims_map, &mut rng)?));
    }

    for _ in 0..warmup {
        session.run(base_inputs.clone())?;
    }

    let mut samples_ms = Vec::with_capacity(iters as usize);
    for _ in 0..iters {
        let feed = base_inputs.clone();
        let start = Instant::now();
        session.run(feed)?;
        samples_ms.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    // ponytail: single-threaded, no CPU pinning -- turbonnx itself never
    // spawns threads in M1, but nothing here pins this process to a core
    // either, so a noisy neighbour can still skew a sample. Ceiling: wall
    // clock on whatever core the OS scheduled this on. Upgrade path: M2,
    // if bench variance on a loaded machine becomes a real problem, pins
    // the process and/or reports a trimmed mean instead of raw samples.
    samples_ms.sort_by(f64::total_cmp);

    let median_ms = median(&samples_ms);
    let p90_ms = percentile(&samples_ms, 0.9);

    if json {
        println!(
            "{}",
            serde_json::json!({
                "median_ms": median_ms,
                "p90_ms": p90_ms,
                "iters": iters,
                "warmup": warmup,
            })
        );
    } else {
        println!("median: {median_ms:.3} ms");
        println!("p90:    {p90_ms:.3} ms");
        println!("iters: {iters}  warmup: {warmup}");
    }
    Ok(())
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

fn parse_dims(arg: Option<&str>) -> Result<HashMap<String, i64>, CliError> {
    let Some(arg) = arg else {
        return Ok(HashMap::new());
    };
    arg.split(',')
        .filter(|entry| !entry.is_empty())
        .map(|entry| {
            let (name, value) = entry.split_once('=').ok_or_else(|| {
                CliError::Runtime(format!("--dims entry '{entry}' is not NAME=VALUE"))
            })?;
            let value: i64 = value.trim().parse().map_err(|_| {
                CliError::Runtime(format!("--dims '{name}' value '{value}' is not an integer"))
            })?;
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
        raw_data: raw,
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
