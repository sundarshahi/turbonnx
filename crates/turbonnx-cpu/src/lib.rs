//! f32 CPU kernels for the LLM decoder: matmul, norms, activations, RoPE and attention.
//! Each mirrors the transformers op it replaces, so the decoder matches it numerically.

mod attention;
mod rope;

pub use attention::{AttnOpts, attention};
pub use rope::{RopeKind, RopeLayout, RopeTable, rope_apply};
use turbonnx_core::{Result, TurbonnxError};

fn len_of(what: &str, a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| TurbonnxError::Shape(format!("{what}: {a} x {b} overflows")))
}

fn expect_len(what: &str, got: usize, want: usize) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(TurbonnxError::Shape(format!(
            "{what} has {got} values, expected {want}"
        )))
    }
}

/// `out[m, n] = a[m, k] . b_t[n, k]^T`: weights stay in HF Linear's `[out, in]` layout.
pub fn matmul_f32(
    a: &[f32],
    b_t: &[f32],
    m: usize,
    k: usize,
    n: usize,
    out: &mut [f32],
) -> Result<()> {
    expect_len("matmul a", a.len(), len_of("matmul a", m, k)?)?;
    expect_len("matmul b_t", b_t.len(), len_of("matmul b_t", n, k)?)?;
    expect_len("matmul out", out.len(), len_of("matmul out", m, n)?)?;
    if k == 0 {
        out.fill(0.0);
        return Ok(());
    }
    if out.is_empty() {
        return Ok(());
    }
    // gemm takes isize strides; every length above fits in a slice, so these fit in isize.
    let (k_s, n_s) = (k as isize, n as isize);
    // SAFETY: the three buffers were checked to hold exactly m*k, n*k and m*n f32s, and the
    // strides below address only those elements: a as row-major [m, k]; b_t read as the
    // [k, n] matrix b (row stride 1, column stride k); out as row-major [m, n].
    // gemm's convention is dst = alpha * dst + beta * (lhs . rhs); read_dst = false ignores
    // alpha and the old contents of out.
    unsafe {
        gemm::gemm(
            m,
            n,
            k,
            out.as_mut_ptr(),
            1,
            n_s,
            false,
            a.as_ptr(),
            1,
            k_s,
            b_t.as_ptr(),
            k_s,
            1,
            0.0,
            1.0,
            false,
            false,
            false,
            gemm::Parallelism::Rayon(0),
        );
    }
    Ok(())
}

fn rows_of(what: &str, x: usize, out: usize, dim: usize) -> Result<()> {
    if dim == 0 || !x.is_multiple_of(dim) {
        return Err(TurbonnxError::Shape(format!(
            "{what} input of {x} values is not rows of {dim}"
        )));
    }
    expect_len(&format!("{what} out"), out, x)
}

/// RMSNorm over rows of `w.len()`: `x * rsqrt(mean(x^2) + eps) * w`, or `* (1 + w)` with
/// `plus_one` (Gemma 1-3 store the weight offset by one).
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, plus_one: bool, out: &mut [f32]) -> Result<()> {
    rows_of("rms_norm", x.len(), out.len(), w.len())?;
    let dim = w.len();
    for (xr, or) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mean_sq =
            (xr.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>() / dim as f64) as f32;
        let r = 1.0 / (mean_sq + eps).sqrt();
        for ((o, &v), &g) in or.iter_mut().zip(xr).zip(w) {
            let g = if plus_one { 1.0 + g } else { g };
            *o = v * r * g;
        }
    }
    Ok(())
}

/// LayerNorm over rows of `w.len()` with biased variance, as `torch.nn.functional.layer_norm`.
pub fn layer_norm(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    eps: f32,
    out: &mut [f32],
) -> Result<()> {
    rows_of("layer_norm", x.len(), out.len(), w.len())?;
    let dim = w.len();
    if let Some(b) = b {
        expect_len("layer_norm bias", b.len(), dim)?;
    }
    for (xr, or) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
        let mean = xr.iter().map(|&v| f64::from(v)).sum::<f64>() / dim as f64;
        let var = xr
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / dim as f64;
        let r = 1.0 / (var as f32 + eps).sqrt();
        let mean = mean as f32;
        for (i, (o, &v)) in or.iter_mut().zip(xr).enumerate() {
            *o = (v - mean) * r * w[i] + b.map_or(0.0, |b| b[i]);
        }
    }
    Ok(())
}

/// `x * sigmoid(x)` in place (transformers `silu`).
pub fn silu(x: &mut [f32]) {
    for v in x {
        *v /= 1.0 + (-*v).exp();
    }
}

/// Tanh-approximated GELU in place (transformers `gelu_pytorch_tanh`), in torch's op order:
/// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
pub fn gelu_tanh(x: &mut [f32]) {
    let beta = (2.0 / std::f64::consts::PI).sqrt() as f32;
    for v in x {
        let cube = *v * *v * *v;
        let inner = beta * (*v + 0.044_715 * cube);
        *v = 0.5 * *v * (1.0 + inner.tanh());
    }
}

/// Exact GELU in place (transformers `gelu`): `x / 2 * (1 + erf(x / sqrt 2))`.
pub fn gelu_erf(x: &mut [f32]) {
    for v in x {
        *v = 0.5 * *v * (1.0 + libm::erff(*v * std::f32::consts::FRAC_1_SQRT_2));
    }
}
