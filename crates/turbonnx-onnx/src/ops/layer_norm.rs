// Ported from onnxruntime v1.32.0
// onnxruntime/core/providers/cpu/nn/{layer_norm_impl.cc,batch_norm.h,batch_norm_helper.h}.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! LayerNormalization and BatchNormalization.

use std::borrow::Cow;

use ndarray::{ArrayD, IxDyn};

use super::quant::cpu_err;
use super::{Node, norm_axis};
use crate::error::{Result, TurbonnxError};
use crate::tensor::Tensor;

// ---------------------------------------------------------------------------
// LayerNormalization: `ComputeJob` in `layer_norm_impl.cc`, the path ORT
// takes when `scale`/`bias` match the normalized dims. It runs Welford's
// single pass in X's own precision, then
// `y = (x - mean) / sqrt(M2 / n + epsilon) * scale + bias`. ORT's arm64
// build contracts `M2 += delta * delta2` and the final `* scale + bias`
// into fused multiply-adds, so they are `mul_add` here.
// ponytail: arm64 semantics only; x86 ORT routes f32 rows through MLAS's
// AVX2 LayerNorm kernel instead, so port that kernel if x86 parity matters.
// The `mul_add` calls below also cost more on x86 than on arm64: without
// `+fma` in the target features, `mul_add` is not a single instruction but
// a per-element call into libm's `fmaf`/`fma`. Port a SIMD kernel (M2) if
// that per-element call overhead ever matters.
//
// `scale`/`bias` that only broadcast to the normalized dims (e.g. a `[1]`
// scale) take ORT's other path, `ComputeJobGenericShared`: mean and mean of
// squares summed in f64, `y = ((x - mean) / denom) * s + b` in f64, stored
// back as X's type.

/// `scale`/`bias` right-aligned against X (`LayerNormHelper::CheckInputs`):
/// rank at most X's, each dim 1 or X's own. Returns the dims over the
/// normalized axes only. A dim above `axis` that is not 1 makes the
/// parameter vary per row, which ORT supports and turbonnx does not yet.
fn param_norm_dims(
    node: &Node,
    what: &str,
    p: &[usize],
    x: &[usize],
    axis: usize,
) -> Result<Vec<usize>> {
    let (xr, pr) = (x.len(), p.len());
    let mismatch = || {
        TurbonnxError::Shape(format!(
            "LayerNormalization: '{what}' shape {p:?} does not broadcast to X shape {x:?}"
        ))
    };
    if pr > xr {
        return Err(mismatch());
    }
    let aligned: Vec<usize> = std::iter::repeat_n(1, xr - pr)
        .chain(p.iter().copied())
        .collect();
    if aligned.iter().zip(x).any(|(&a, &d)| a != 1 && a != d) {
        return Err(mismatch());
    }
    if aligned[..axis].iter().any(|&a| a != 1) {
        // ponytail: per-row scale/bias (ORT's outer-dependent broadcast) is
        // not ported; no M1 model uses it. Add an outer offset per row to
        // add it.
        return Err(TurbonnxError::Unsupported {
            op: format!("LayerNormalization ('{what}' varying over the dims before axis)"),
            domain: node.proto.domain.clone(),
            opset: node.opset,
        });
    }
    Ok(aligned[axis..].to_vec())
}

/// `a` (a parameter whose normalized-axes dims are `dims`) broadcast out to
/// one flat row of `norm_shape`.
fn broadcast_row<T: Clone>(a: &ArrayD<T>, dims: &[usize], norm_shape: &[usize]) -> Result<Vec<T>> {
    let reshaped = a
        .to_shape(IxDyn(dims))
        .map_err(|e| TurbonnxError::Shape(format!("LayerNormalization: {e}")))?;
    let view = reshaped.broadcast(IxDyn(norm_shape)).ok_or_else(|| {
        TurbonnxError::Shape(format!(
            "LayerNormalization: {dims:?} does not broadcast to {norm_shape:?}"
        ))
    })?;
    Ok(view.iter().cloned().collect())
}

/// `turbonnx_cpu::layer_norm_welford` in f64, on one thread.
fn welford_f64(
    x: &[f64],
    scale: &[f64],
    bias: Option<&[f64]>,
    eps: f64,
    out: &mut [f64],
    means: &mut [f32],
    inv_std: &mut [f32],
) -> Result<()> {
    let n = scale.len();
    for (r, (row, y_row)) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)).enumerate() {
        let (mut mean, mut m2) = (0.0f64, 0.0f64);
        for (h, &v) in row.iter().enumerate() {
            let delta = v - mean;
            mean += delta / (h + 1) as f64;
            m2 = delta.mul_add(v - mean, m2);
        }
        let std_dev = (m2 / n as f64 + eps).sqrt();
        for (i, o) in y_row.iter_mut().enumerate() {
            let q = (row[i] - mean) / std_dev;
            *o = bias.map_or(q * scale[i], |b| q.mul_add(scale[i], b[i]));
        }
        means[r] = mean as f32;
        inv_std[r] = (1.0 / std_dev) as f32;
    }
    Ok(())
}

pub(crate) fn layer_normalization(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let scale = Node::input(inputs, 1)?;
    let bias = inputs.get(2).copied().flatten();
    let rank = x.shape().len();
    let axis = norm_axis(node.attr_i("axis").unwrap_or(-1), rank)?;
    let epsilon_f32 = node.attr_f("epsilon").unwrap_or(1e-5);
    let epsilon = f64::from(epsilon_f32);

    let norm_shape = &x.shape()[axis..];
    let norm_size: usize = norm_shape.iter().product();
    if norm_size == 0 {
        return Err(TurbonnxError::Shape(format!(
            "LayerNormalization: Size of X.shape[axis:] must be at least 1, got 0 (X shape {:?}, axis {axis})",
            x.shape()
        )));
    }
    let scale_dims = param_norm_dims(node, "scale", scale.shape(), x.shape(), axis)?;
    let bias_dims = match bias {
        Some(b) => Some(param_norm_dims(node, "B", b.shape(), x.shape(), axis)?),
        None => None,
    };
    // ORT's own test for its fast path: element counts, not shapes.
    let generic = scale.len() != norm_size || bias.is_some_and(|b| b.len() != scale.len());

    let stats_shape: Vec<usize> = x
        .shape()
        .iter()
        .enumerate()
        .map(|(i, &d)| if i < axis { d } else { 1 })
        .collect();
    let n_out = node.proto.output.len();

    macro_rules! arm {
        ($Variant:ident, $T:ty, $welford:path) => {{
            let (Tensor::$Variant(xa), Tensor::$Variant(sa)) = (x, scale) else {
                return Err(TurbonnxError::Type(
                    "LayerNormalization: 'scale' dtype must match 'X'".to_string(),
                ));
            };
            let ba: Option<&ArrayD<$T>> = match bias {
                Some(Tensor::$Variant(b)) => Some(b),
                Some(other) => {
                    return Err(TurbonnxError::Type(format!(
                        "LayerNormalization: 'B' dtype must match 'X', got {:?}",
                        other.dtype()
                    )));
                }
                None => None,
            };

            let num_rows = xa.len() / norm_size;
            let x_flat: Cow<[$T]> = xa
                .as_slice()
                .map_or_else(|| Cow::Owned(xa.iter().cloned().collect()), Cow::Borrowed);
            let s_flat: Vec<$T> = broadcast_row(sa, &scale_dims, norm_shape)?;
            let b_flat: Option<Vec<$T>> = match (ba, &bias_dims) {
                (Some(b), Some(dims)) => Some(broadcast_row(b, dims, norm_shape)?),
                _ => None,
            };

            let mut y = if super::arena::active() {
                super::try_filled_vec("LayerNormalization", x_flat.len(), 0.0 as $T)?
            } else {
                vec![0.0 as $T; x_flat.len()]
            };
            // ORT's `layer_norm.cc` registers `U` (Mean/InvStdDev's type) as
            // `float` for every registered `T` (float/double/float16/
            // bfloat16) -- these stay F32 regardless of X's own dtype.
            let mut means = vec![0.0f32; num_rows];
            let mut inv_std = vec![0.0f32; num_rows];

            if !generic {
                $welford(
                    &x_flat,
                    &s_flat,
                    b_flat.as_deref(),
                    epsilon as $T,
                    &mut y,
                    &mut means,
                    &mut inv_std,
                )
                .map_err(cpu_err)?;
            }
            for (r, (row, y_row)) in x_flat
                .chunks_exact(norm_size)
                .zip(y.chunks_exact_mut(norm_size))
                .enumerate()
            {
                if generic {
                    let (mut mean, mut mean_sq) = (0.0f64, 0.0f64);
                    for &v in row {
                        let v = f64::from(v);
                        mean += v;
                        mean_sq += v * v;
                    }
                    mean /= norm_size as f64;
                    let denom =
                        (mean_sq / norm_size as f64 - mean * mean + f64::from(epsilon_f32)).sqrt();
                    for (i, out) in y_row.iter_mut().enumerate() {
                        let b = b_flat.as_ref().map_or(0.0, |b| f64::from(b[i]));
                        *out =
                            (((f64::from(row[i]) - mean) / denom) * f64::from(s_flat[i]) + b) as $T;
                    }
                    means[r] = mean as f32;
                    inv_std[r] = (1.0 / denom) as f32;
                }
            }

            let y_t = Tensor::$Variant(
                ArrayD::from_shape_vec(IxDyn(xa.shape()), y).expect("length matches shape"),
            );
            let mean_t = Tensor::F32(
                ArrayD::from_shape_vec(IxDyn(&stats_shape), means).expect("length matches shape"),
            );
            let inv_t = Tensor::F32(
                ArrayD::from_shape_vec(IxDyn(&stats_shape), inv_std).expect("length matches shape"),
            );
            (y_t, mean_t, inv_t)
        }};
    }

    let (y, mean_out, inv_out) = match x {
        Tensor::F32(_) => arm!(F32, f32, turbonnx_cpu::layer_norm_welford),
        Tensor::F64(_) => arm!(F64, f64, welford_f64),
        other => {
            return Err(TurbonnxError::Type(format!(
                "LayerNormalization does not support {:?}",
                other.dtype()
            )));
        }
    };

    let mut outputs = vec![y];
    if n_out > 1 {
        outputs.push(mean_out);
    }
    if n_out > 2 {
        outputs.push(inv_out);
    }
    Ok(outputs)
}

// ---------------------------------------------------------------------------
// BatchNormalization (spatial; `batch_norm.h`). Inference mode applies the
// given `mean`/`var` directly. Training mode (as in
// ORT's `batch_norm.h`) computes the batch's own (biased/population) mean
// and variance, normalizes with those, and also returns the momentum-blended
// running mean/var as outputs 1 and 2.

macro_rules! batch_norm_fn {
    ($name:ident, $T:ty) => {
        #[allow(clippy::too_many_arguments)]
        fn $name(
            xa: &ArrayD<$T>,
            scale: &ArrayD<$T>,
            bias: &ArrayD<$T>,
            mean: &ArrayD<$T>,
            var: &ArrayD<$T>,
            epsilon: $T,
            momentum: $T,
            training: bool,
            c: usize,
        ) -> (ArrayD<$T>, ArrayD<$T>, ArrayD<$T>) {
            let shape = xa.shape().to_vec();
            let n = shape[0];
            let sample_size: usize = if shape.len() > 2 {
                shape[2..].iter().product()
            } else {
                1
            };
            let x_flat: Vec<$T> = xa.iter().cloned().collect();
            let s_flat: Vec<$T> = scale.iter().cloned().collect();
            let b_flat: Vec<$T> = bias.iter().cloned().collect();
            let m_flat: Vec<$T> = mean.iter().cloned().collect();
            let v_flat: Vec<$T> = var.iter().cloned().collect();

            let (use_mean, use_var, running_mean, running_var) = if training {
                let count = (n * sample_size) as $T;
                let mut batch_mean = vec![0.0 as $T; c];
                for nn in 0..n {
                    for cc in 0..c {
                        let base = (nn * c + cc) * sample_size;
                        for s in 0..sample_size {
                            batch_mean[cc] += x_flat[base + s];
                        }
                    }
                }
                for v in batch_mean.iter_mut() {
                    *v /= count;
                }
                let mut batch_var = vec![0.0 as $T; c];
                for nn in 0..n {
                    for cc in 0..c {
                        let base = (nn * c + cc) * sample_size;
                        for s in 0..sample_size {
                            let d = x_flat[base + s] - batch_mean[cc];
                            batch_var[cc] += d * d;
                        }
                    }
                }
                for v in batch_var.iter_mut() {
                    *v /= count;
                }

                let running_mean: Vec<$T> = (0..c)
                    .map(|cc| m_flat[cc] * momentum + batch_mean[cc] * (1.0 as $T - momentum))
                    .collect();
                let running_var: Vec<$T> = (0..c)
                    .map(|cc| v_flat[cc] * momentum + batch_var[cc] * (1.0 as $T - momentum))
                    .collect();
                (batch_mean, batch_var, running_mean, running_var)
            } else {
                (
                    m_flat.clone(),
                    v_flat.clone(),
                    m_flat.clone(),
                    v_flat.clone(),
                )
            };

            let mut y = vec![0.0 as $T; x_flat.len()];
            for nn in 0..n {
                for cc in 0..c {
                    let base = (nn * c + cc) * sample_size;
                    let inv_std = 1.0 as $T / (use_var[cc] + epsilon).sqrt();
                    let new_scale = inv_std * s_flat[cc];
                    let new_bias = b_flat[cc] - use_mean[cc] * new_scale;
                    for s in 0..sample_size {
                        y[base + s] = x_flat[base + s] * new_scale + new_bias;
                    }
                }
            }

            (
                ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape"),
                ArrayD::from_shape_vec(IxDyn(&[c]), running_mean).expect("length matches c"),
                ArrayD::from_shape_vec(IxDyn(&[c]), running_var).expect("length matches c"),
            )
        }
    };
}
batch_norm_fn!(batch_norm_f32, f32);
batch_norm_fn!(batch_norm_f64, f64);

/// Elements per rayon task in the inference fast path: a multiply-add per
/// element runs at memory speed, so smaller tasks cost more to start than
/// they save.
const BN_TASK_MIN: usize = 256 * 1024;

/// BatchNormalization, in inference mode on a contiguous F32 `X` of rank >= 2:
/// one pass `y = x * s[c] + t[c]` with the general kernel's own per-channel
/// `s = (1 / sqrt(var + epsilon)) * scale` and `t = B - mean * s`, so every
/// bit matches it. It writes into `X` when the node owns it, and splits `X`
/// into fixed element ranges (whole rows at rank 2), so the thread count never
/// changes a value. Everything else (training mode, F64, strided or rank-1 `X`, a bad
/// parameter shape) goes to `batch_normalization`.
///
/// The scale and shift are recomputed each run rather than held in the
/// node's cache: the general path still needs the four parameter tensors
/// (strided `X`, a bad shape and its error), so a cached copy would sit
/// beside them, while recomputing costs one sqrt and one divide per channel
/// per node, a few microseconds per run on the fixtures.
pub(crate) fn batch_normalization_owned(
    node: &Node,
    mut inputs: Vec<Option<Cow<'_, Tensor>>>,
) -> Result<Vec<Tensor>> {
    let training = node.opset >= 14 && node.attr_i("training_mode").unwrap_or(0) != 0;
    let epsilon = node.attr_f("epsilon").unwrap_or(1e-5);
    let params = bn_inference_params(&super::elementwise::lend(&inputs), training, epsilon);
    let Some((s, t, c)) = params else {
        return batch_normalization(node, &super::elementwise::lend(&inputs));
    };
    let mut x = match super::take_input(&mut inputs, 0)? {
        Cow::Owned(Tensor::F32(a)) => a,
        Cow::Borrowed(Tensor::F32(a)) => super::arena::clone_array(a),
        _ => unreachable!("F32 checked by bn_inference_params"),
    };
    let plane = x.shape()[2..].iter().product::<usize>();
    let xs = x
        .as_slice_mut()
        .expect("standard layout, checked by bn_inference_params");
    if plane == 0 || xs.is_empty() {
        return Ok(vec![Tensor::F32(x)]);
    }
    // `run(start, chunk)` for the elements `start..start + chunk.len()`.
    // Rank 2 (one element per plane) goes row by row, channel against
    // channel; otherwise each run inside one plane takes its channel's pair,
    // so a task may start or end mid-plane and one huge plane still splits.
    let run = |start: usize, chunk: &mut [f32]| {
        if plane == 1 {
            for row in chunk.chunks_mut(c) {
                for ((v, &sk), &tk) in row.iter_mut().zip(&s).zip(&t) {
                    *v = *v * sk + tk;
                }
            }
            return;
        }
        let (mut pos, mut rest) = (start, chunk);
        while !rest.is_empty() {
            let k = (pos / plane) % c;
            let (sk, tk) = (s[k], t[k]);
            let (head, tail) = rest.split_at_mut((plane - pos % plane).min(rest.len()));
            for v in head.iter_mut() {
                *v = *v * sk + tk;
            }
            pos += head.len();
            rest = tail;
        }
    };
    // Rank 2 tasks hold whole rows.
    let task = if plane == 1 {
        BN_TASK_MIN.next_multiple_of(c)
    } else {
        BN_TASK_MIN
    };
    if xs.len() >= 2 * BN_TASK_MIN && rayon::current_num_threads() > 1 {
        use rayon::prelude::*;
        xs.par_chunks_mut(task)
            .enumerate()
            .for_each(|(i, chunk)| run(i * task, chunk));
    } else {
        run(0, xs);
    }
    Ok(vec![Tensor::F32(x)])
}

/// The fast path's per-channel scale and shift and the channel count, or
/// `None` for the general path.
fn bn_inference_params(
    inputs: &[Option<&Tensor>],
    training: bool,
    epsilon: f32,
) -> Option<(Vec<f32>, Vec<f32>, usize)> {
    let f32_of = |i: usize| match inputs.get(i).copied().flatten() {
        Some(Tensor::F32(a)) => Some(a),
        _ => None,
    };
    let x = f32_of(0)?;
    if training || x.ndim() < 2 || !x.is_standard_layout() {
        return None;
    }
    let c = x.shape()[1];
    let [scale, bias, mean, var] = [1, 2, 3, 4].map(f32_of);
    let p: Vec<&ArrayD<f32>> = [scale?, bias?, mean?, var?]
        .into_iter()
        .filter(|t| t.shape() == [c])
        .collect();
    let [scale, bias, mean, var] = p.as_slice() else {
        return None;
    };
    let (mut s, mut t) = (Vec::with_capacity(c), Vec::with_capacity(c));
    for (((&sc, &b), &m), &v) in scale
        .iter()
        .zip(bias.iter())
        .zip(mean.iter())
        .zip(var.iter())
    {
        // The general kernel's arithmetic, step for step.
        let inv_std = 1.0f32 / (v + epsilon).sqrt();
        let new_scale = inv_std * sc;
        s.push(new_scale);
        t.push(b - m * new_scale);
    }
    Some((s, t, c))
}

pub(crate) fn batch_normalization(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let scale = Node::input(inputs, 1)?;
    let bias = Node::input(inputs, 2)?;
    let mean = Node::input(inputs, 3)?;
    let var = Node::input(inputs, 4)?;

    let rank = x.shape().len();
    if rank < 1 {
        return Err(TurbonnxError::Model(
            "BatchNormalization: 'X' must have rank >= 1".to_string(),
        ));
    }
    let c = if rank > 1 { x.shape()[1] } else { 1 };
    for (name, t) in [("scale", scale), ("B", bias), ("mean", mean), ("var", var)] {
        if t.shape() != [c] {
            return Err(TurbonnxError::Shape(format!(
                "BatchNormalization: '{name}' shape {:?} must be [{c}]",
                t.shape()
            )));
        }
    }

    let epsilon = node.attr_f("epsilon").unwrap_or(1e-5);
    let momentum = node.attr_f("momentum").unwrap_or(0.9);
    let training = node.opset >= 14 && node.attr_i("training_mode").unwrap_or(0) != 0;
    let n_out = node.proto.output.len();

    macro_rules! arm {
        ($Variant:ident, $T:ty, $fn:ident) => {{
            let (
                Tensor::$Variant(xa),
                Tensor::$Variant(sa),
                Tensor::$Variant(ba),
                Tensor::$Variant(ma),
                Tensor::$Variant(va),
            ) = (x, scale, bias, mean, var)
            else {
                return Err(TurbonnxError::Type(
                    "BatchNormalization: 'X'/'scale'/'B'/'mean'/'var' must share one dtype"
                        .to_string(),
                ));
            };
            $fn(
                xa,
                sa,
                ba,
                ma,
                va,
                epsilon as $T,
                momentum as $T,
                training,
                c,
            )
        }};
    }

    let (y, running_mean, running_var) = match x {
        Tensor::F32(_) => {
            let (y, rm, rv) = arm!(F32, f32, batch_norm_f32);
            (Tensor::F32(y), Tensor::F32(rm), Tensor::F32(rv))
        }
        Tensor::F64(_) => {
            let (y, rm, rv) = arm!(F64, f64, batch_norm_f64);
            (Tensor::F64(y), Tensor::F64(rm), Tensor::F64(rv))
        }
        other => {
            return Err(TurbonnxError::Type(format!(
                "BatchNormalization does not support {:?}",
                other.dtype()
            )));
        }
    };

    let mut outputs = vec![y];
    if training && n_out > 1 {
        outputs.push(running_mean);
    }
    if training && n_out > 2 {
        outputs.push(running_var);
    }
    Ok(outputs)
}
