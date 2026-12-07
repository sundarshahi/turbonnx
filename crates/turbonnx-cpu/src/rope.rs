// Formulas follow transformers modeling_rope_utils (Apache-2.0)
//
// Ported from transformers 5.26.0 `modeling_rope_utils.py` (`_compute_linear_scaling_rope_parameters`,
// `_compute_proportional_rope_parameters`, `_compute_yarn_parameters`, `yarn_get_mscale`,
// `_compute_llama3_parameters`), the models' `compute_default_rope_parameters` and
// `RotaryEmbedding.forward`, and `apply_rotary_pos_emb` (rotate-half from Llama/Qwen3/gpt-oss,
// interleaved from GLM). Copyright 2024 The HuggingFace Team. Licensed under the Apache License,
// Version 2.0.
//
// transformers builds inv_freq with f32 tensor ops and Python-float scalars; the port keeps the
// same op order and casts each scalar to f32 where torch does, so the tables agree to the ulp.

//! Rotary position embeddings.

use turbonnx_core::{Result, TurbonnxError};

/// How inverse frequencies are derived; mirrors transformers' `rope_type`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeKind {
    /// Plain RoPE over the whole head (`rotary_dim == head_dim`).
    Default,
    /// Plain RoPE over the first `rotary_dim < head_dim` dims; the rest pass through.
    Partial,
    Linear {
        factor: f64,
    },
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_position_embeddings: usize,
    },
    /// Every key transformers' yarn reads. `factor: None` means
    /// `max_pos / original_max_position_embeddings`; `beta_fast`/`beta_slow` of `None` or 0 mean
    /// 32 and 1; `attention_factor: None` derives it from `factor`, `mscale` and `mscale_all_dim`;
    /// `truncate` is transformers' default `true` when the config omits it.
    Yarn {
        factor: Option<f64>,
        original_max_position_embeddings: usize,
        beta_fast: Option<f64>,
        beta_slow: Option<f64>,
        attention_factor: Option<f64>,
        mscale: Option<f64>,
        mscale_all_dim: Option<f64>,
        truncate: bool,
    },
    /// Gemma 4 full-attention layers: the first `rotary_dim / 2` frequencies use exponents over
    /// the whole `head_dim`, the remaining ones are zero, and the whole head is rotated.
    Proportional {
        factor: f64,
    },
}

/// Which dims form a rotation pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopeLayout {
    /// `(i, i + span / 2)`: transformers' `rotate_half` (Llama, Qwen, Gemma, gpt-oss).
    NeoX,
    /// `(2i, 2i + 1)`: GLM/Cohere-style interleaved `rotate_half`.
    Interleaved,
}

#[derive(Debug, Clone)]
pub struct RopeTable {
    inv_freq: Vec<f32>,
    attention_scaling: f64,
    head_dim: usize,
    max_pos: usize,
    layout: RopeLayout,
}

/// Far above any real head (gemma-4's 512 is the largest target); a config naming more is
/// refused before the table is allocated.
const MAX_HEAD_DIM: usize = 1 << 16;

fn invalid(what: String) -> TurbonnxError {
    TurbonnxError::Model(format!("invalid rope parameters: {what}"))
}

/// Finite and > 0, and still a normal number once the table is built in f32.
fn positive(name: &str, v: f64) -> Result<f64> {
    if v > 0.0 && (v as f32).is_normal() {
        Ok(v)
    } else {
        Err(invalid(format!("{name} = {v}")))
    }
}

/// `base ** (2i / denom)` with the f32 exponent torch builds (`arange(0, dim, 2) / dim`),
/// rounded once to f32: the correctly rounded power. `f32::powf` strayed further from torch.
// ponytail: torch's vectorised f32 `pow` (Sleef powf_u10 on this machine; the CPU path differs
// by ISA) is 1 ulp off the correctly rounded power for 0-2 entries per target table (qwen3 1,
// gpt-oss 2, gemma sliding 1, gemma full 1, granite and seed-oss 0). This side is nearer exact
// math only at that pow step: after `1 / pow`, torch's inv_freq is the correctly rounded one in
// 4 of the 5 differing entries, all near-ties, so neither side is exact; they disagree by 1 ulp.
// The angle `p * f` carries that ulp, so the rope output drifts from torch with position,
// measured relative (max_abs_diff / max_abs): 2.8e-5 at 4k, 4e-4 at 32k, 1.5e-3 at 131k and
// 2.1e-3 at 262k on gemma-4 full layers; gpt-oss 1.9e-5 at 4k and 5.3e-4 at 131k. Past ~80k on
// gemma full layers the rope step alone exceeds the 1e-3 per-layer bar against torch. No port
// in L1: matching one ISA's torch path would not match another's. Upgrade path when
// long-context parity matters: port Sleef's powf_u10 for this table build.
fn pow_freq(base: f32, i: usize, denom: usize) -> f32 {
    let exponent = (2 * i) as f32 / denom as f32;
    f64::from(base).powf(f64::from(exponent)) as f32
}

/// `1 / base ** (arange(0, 2 * pairs, 2) / denom)`, as f32 tensor ops.
fn base_inv_freq(base: f32, pairs: usize, denom: usize) -> Vec<f32> {
    (0..pairs).map(|i| 1.0 / pow_freq(base, i, denom)).collect()
}

/// `yarn_get_mscale`: 0.1 * mscale * ln(scale) + 1, or 1 for scale <= 1.
fn yarn_get_mscale(scale: f64, mscale: f64) -> f64 {
    if scale <= 1.0 {
        1.0
    } else {
        0.1 * mscale * scale.ln() + 1.0
    }
}

impl RopeTable {
    /// `head_dim` is the attention head size; `rotary_dim` the dims that carry a non-zero
    /// frequency (transformers' `int(head_dim * partial_rotary_factor)`); `max_pos` bounds the
    /// positions `rope_apply` accepts (and is yarn's `max_position_embeddings`).
    pub fn new(
        kind: RopeKind,
        head_dim: usize,
        rotary_dim: usize,
        theta: f64,
        max_pos: usize,
        layout: RopeLayout,
    ) -> Result<Self> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) || head_dim > MAX_HEAD_DIM {
            return Err(TurbonnxError::Shape(format!(
                "rope head_dim must be even, non-zero and at most {MAX_HEAD_DIM}, got {head_dim}"
            )));
        }
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) || rotary_dim > head_dim {
            return Err(TurbonnxError::Shape(format!(
                "rope rotary_dim must be even, non-zero and at most head_dim {head_dim}, got {rotary_dim}"
            )));
        }
        match kind {
            RopeKind::Default if rotary_dim != head_dim => {
                return Err(TurbonnxError::Shape(format!(
                    "default rope rotates the whole head: rotary_dim {rotary_dim} != head_dim {head_dim}"
                )));
            }
            RopeKind::Partial if rotary_dim == head_dim => {
                return Err(TurbonnxError::Shape(format!(
                    "partial rope needs rotary_dim < head_dim, got {rotary_dim} == {head_dim}"
                )));
            }
            _ => {}
        }
        let theta = positive("rope_theta", theta)?;
        if max_pos == 0 {
            return Err(invalid("max_pos = 0".into()));
        }
        let base = theta as f32;
        if !base.is_finite() {
            return Err(invalid(format!("rope_theta {theta} overflows f32")));
        }
        let pairs = rotary_dim / 2;

        let (inv_freq, attention_scaling) = match kind {
            RopeKind::Default | RopeKind::Partial => (base_inv_freq(base, pairs, rotary_dim), 1.0),
            RopeKind::Linear { factor } => {
                let factor = positive("factor", factor)? as f32;
                let inv = base_inv_freq(base, pairs, rotary_dim);
                (inv.into_iter().map(|f| f / factor).collect(), 1.0)
            }
            RopeKind::Proportional { factor } => {
                let factor = positive("factor", factor)? as f32;
                let mut inv = base_inv_freq(base, pairs, head_dim);
                inv.resize(head_dim / 2, 0.0);
                (inv.into_iter().map(|f| f / factor).collect(), 1.0)
            }
            RopeKind::Llama3 {
                factor,
                low_freq_factor,
                high_freq_factor,
                original_max_position_embeddings,
            } => {
                let factor = positive("factor", factor)?;
                let low = positive("low_freq_factor", low_freq_factor)?;
                let high = positive("high_freq_factor", high_freq_factor)?;
                if high <= low {
                    return Err(invalid(format!(
                        "high_freq_factor {high} must exceed low_freq_factor {low}"
                    )));
                }
                if original_max_position_embeddings == 0 {
                    return Err(invalid("original_max_position_embeddings = 0".into()));
                }
                let old_context_len = original_max_position_embeddings as f64;
                let low_freq_wavelen = (old_context_len / low) as f32;
                let high_freq_wavelen = (old_context_len / high) as f32;
                let (factor, low_f, span) = (factor as f32, low as f32, (high - low) as f32);
                let two_pi = (2.0 * std::f64::consts::PI) as f32;
                let inv = base_inv_freq(base, pairs, rotary_dim)
                    .into_iter()
                    .map(|f| {
                        let wavelen = two_pi / f;
                        let llama = if wavelen > low_freq_wavelen {
                            f / factor
                        } else {
                            f
                        };
                        let smooth = (old_context_len as f32 / wavelen - low_f) / span;
                        let smoothed = (1.0 - smooth) * llama / factor + smooth * llama;
                        let medium = wavelen >= high_freq_wavelen && wavelen <= low_freq_wavelen;
                        if medium { smoothed } else { llama }
                    })
                    .collect();
                (inv, 1.0)
            }
            RopeKind::Yarn {
                factor,
                original_max_position_embeddings,
                beta_fast,
                beta_slow,
                attention_factor,
                mscale,
                mscale_all_dim,
                truncate,
            } => {
                if original_max_position_embeddings == 0 {
                    return Err(invalid("original_max_position_embeddings = 0".into()));
                }
                let original = original_max_position_embeddings as f64;
                let factor = match factor {
                    Some(f) => positive("factor", f)?,
                    None => max_pos as f64 / original,
                };
                // Python truthiness: None and 0.0 both fall through to the default.
                let nonzero = |v: Option<f64>| v.filter(|&x| x != 0.0);
                let attention_factor = match attention_factor {
                    Some(a) => a,
                    None => match (nonzero(mscale), nonzero(mscale_all_dim)) {
                        (Some(m), Some(all)) => {
                            yarn_get_mscale(factor, m) / yarn_get_mscale(factor, all)
                        }
                        _ => yarn_get_mscale(factor, 1.0),
                    },
                };
                let beta_fast = nonzero(beta_fast).unwrap_or(32.0);
                let beta_slow = nonzero(beta_slow).unwrap_or(1.0);

                let dim = rotary_dim as f64;
                let correction_dim = |rotations: f64| {
                    (dim * (original / (rotations * 2.0 * std::f64::consts::PI)).ln())
                        / (2.0 * theta.ln())
                };
                let (mut low, mut high) = (correction_dim(beta_fast), correction_dim(beta_slow));
                if truncate {
                    low = low.floor();
                    high = high.ceil();
                }
                let low = low.max(0.0);
                let mut high = high.min(dim - 1.0);
                if low == high {
                    high += 0.001; // transformers' guard against a zero-width ramp
                }
                let (low_f, width) = (low as f32, (high - low) as f32);
                let factor_f = factor as f32;
                let inv = (0..pairs)
                    .map(|i| {
                        let pos_freq = pow_freq(base, i, rotary_dim);
                        let extrapolation = 1.0 / pos_freq;
                        let interpolation = 1.0 / (factor_f * pos_freq);
                        let ramp = ((i as f32 - low_f) / width).clamp(0.0, 1.0);
                        let extrapolation_factor = 1.0 - ramp;
                        interpolation * (1.0 - extrapolation_factor)
                            + extrapolation * extrapolation_factor
                    })
                    .collect();
                (inv, attention_factor)
            }
        };
        // rope_apply multiplies it in f32.
        if !(attention_scaling as f32).is_finite() {
            return Err(invalid(format!("attention scaling {attention_scaling}")));
        }
        Ok(Self {
            inv_freq,
            attention_scaling,
            head_dim,
            max_pos,
            layout,
        })
    }

    /// One frequency per rotation pair; `2 * len` dims are rotated, the rest pass through.
    pub fn inv_freq(&self) -> &[f32] {
        &self.inv_freq
    }

    /// The factor transformers multiplies into cos and sin (yarn's `attention_factor`; 1 for
    /// the other kinds). `rope_apply` already applies it, exactly where transformers does.
    pub fn attention_scaling(&self) -> f64 {
        self.attention_scaling
    }
}

/// Rotates `x`, laid out `[positions.len(), heads, head_dim]`, in place.
// ponytail: cos/sin are recomputed per call (one row per token, shared by its heads); cache them
// per position if rope shows up in profiles. A full table up to max_pos would be hundreds of MB.
pub fn rope_apply(x: &mut [f32], positions: &[usize], table: &RopeTable) -> Result<()> {
    let head_dim = table.head_dim;
    if positions.is_empty() {
        return if x.is_empty() {
            Ok(())
        } else {
            Err(TurbonnxError::Shape(format!(
                "rope input has {} values but no positions",
                x.len()
            )))
        };
    }
    let row = x.len() / positions.len();
    if row == 0 || !x.len().is_multiple_of(positions.len()) || !row.is_multiple_of(head_dim) {
        return Err(TurbonnxError::Shape(format!(
            "rope input of {} values is not [{} positions, heads, {head_dim}]",
            x.len(),
            positions.len()
        )));
    }
    if let Some(&p) = positions.iter().find(|&&p| p >= table.max_pos) {
        return Err(TurbonnxError::Shape(format!(
            "position {p} is outside the rope table (max {})",
            table.max_pos
        )));
    }
    let pairs = table.inv_freq.len();
    let scaling = table.attention_scaling as f32;
    let mut cos = vec![0f32; pairs];
    let mut sin = vec![0f32; pairs];
    for (&p, token) in positions.iter().zip(x.chunks_exact_mut(row)) {
        let p = p as f32;
        for ((c, s), &f) in cos.iter_mut().zip(sin.iter_mut()).zip(&table.inv_freq) {
            let angle = p * f;
            *c = angle.cos() * scaling;
            *s = angle.sin() * scaling;
        }
        for head in token.chunks_exact_mut(head_dim) {
            for i in 0..pairs {
                let (a, b) = match table.layout {
                    RopeLayout::NeoX => (i, i + pairs),
                    RopeLayout::Interleaved => (2 * i, 2 * i + 1),
                };
                let (x1, x2) = (head[a], head[b]);
                head[a] = x1 * cos[i] - x2 * sin[i];
                head[b] = x2 * cos[i] + x1 * sin[i];
            }
        }
    }
    Ok(())
}
