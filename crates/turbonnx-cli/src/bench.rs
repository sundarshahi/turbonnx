//! `turbonnx bench`: time a model against seeded uniform-[0,1) inputs.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use turbonnx_onnx::onnx::{self, tensor_shape_proto, type_proto};
use turbonnx_onnx::{DType, Session, Tensor};

use crate::CliError;

pub(crate) fn bench_cmd(
    model_path: &Path,
    dims_map: HashMap<String, i64>,
    iters: u32,
    warmup: u32,
    seed: u64,
    json: bool,
) -> Result<(), CliError> {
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
    // ponytail: no CPU pinning. In M1 the f32 matrix products of MatMul,
    // Gemm, Conv and ConvTranspose run in parallel (the gemm crate's Rayon
    // pool, one thread per core unless RAYON_NUM_THREADS says otherwise;
    // RAYON_NUM_THREADS=1 makes everything single-threaded); every other op
    // runs on the calling thread. Nothing pins this process to cores, so a
    // noisy neighbour can still skew a sample. Pin the process or report a
    // trimmed mean if bench variance on a loaded machine becomes a real
    // problem.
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
