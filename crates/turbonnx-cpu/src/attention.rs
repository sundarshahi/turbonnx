//! Causal scaled-dot-product attention over a KV cache, as transformers' eager attention
//! computes it (GQA via `repeat_kv`, Gemma's logit softcap, gpt-oss's per-head sinks, and the
//! `masking_utils` sliding window: key `j` is visible from query `p` when `p - window < j <= p`).

use rayon::prelude::*;
use turbonnx_core::{Result, TurbonnxError};

#[derive(Debug, Clone, Copy)]
pub struct AttnOpts<'a> {
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Multiplies `q . k` (transformers' `scaling`).
    pub scale: f32,
    /// Sliding window: how many keys, the query's own included, a query sees.
    pub window: Option<usize>,
    /// `tanh(s / cap) * cap` on the scaled scores.
    pub softcap: Option<f32>,
    /// One logit per query head that joins the softmax and is then dropped.
    pub sinks: Option<&'a [f32]>,
}

fn shape(msg: String) -> TurbonnxError {
    TurbonnxError::Shape(msg)
}

/// `q` is `[n_q, n_heads, head_dim]` for positions `pos..pos + n_q`; `k` and `v` are
/// `[kv_len, n_kv_heads, head_dim]` indexed by absolute position, with `kv_len >= pos + n_q`
/// (later rows are ignored). Returns `[n_q, n_heads, head_dim]`.
pub fn attention(q: &[f32], k: &[f32], v: &[f32], pos: usize, opts: &AttnOpts) -> Result<Vec<f32>> {
    let AttnOpts {
        n_heads,
        n_kv_heads,
        head_dim,
        scale,
        window,
        softcap,
        sinks,
    } = *opts;
    if n_heads == 0 || head_dim == 0 || n_kv_heads == 0 || !n_heads.is_multiple_of(n_kv_heads) {
        return Err(shape(format!(
            "attention needs n_heads ({n_heads}) a non-zero multiple of n_kv_heads ({n_kv_heads}) and head_dim > 0 ({head_dim})"
        )));
    }
    if window == Some(0) {
        return Err(shape("attention window must be at least 1".into()));
    }
    if let Some(s) = sinks
        && s.len() != n_heads
    {
        return Err(shape(format!(
            "attention needs one sink per head: {} for {n_heads} heads",
            s.len()
        )));
    }
    let row = |heads: usize| {
        heads
            .checked_mul(head_dim)
            .ok_or_else(|| shape("attention row size overflows".into()))
    };
    let (q_row, kv_row) = (row(n_heads)?, row(n_kv_heads)?);
    if q.is_empty() || !q.len().is_multiple_of(q_row) {
        return Err(shape(format!(
            "attention q has {} values, not a multiple of {n_heads} x {head_dim}",
            q.len()
        )));
    }
    if k.len() != v.len() || !k.len().is_multiple_of(kv_row) {
        return Err(shape(format!(
            "attention k ({}) and v ({}) must both be [kv_len, {n_kv_heads}, {head_dim}]",
            k.len(),
            v.len()
        )));
    }
    let n_q = q.len() / q_row;
    let kv_len = k.len() / kv_row;
    let end = pos
        .checked_add(n_q)
        .ok_or_else(|| shape(format!("attention position {pos} + {n_q} overflows")))?;
    if kv_len < end {
        return Err(shape(format!(
            "attention cache holds {kv_len} positions, queries reach {end}"
        )));
    }

    let group = n_heads / n_kv_heads;
    // q . k in `dot_gemm_order`'s eight running sums: NEON where `caps()` allows it, the same
    // bits at every level.
    let neon = crate::isa::caps().neon;
    let mut out = vec![0f32; q.len()];
    // One task per (query, head): each writes only its own output row, in the serial order.
    out.par_chunks_mut(head_dim).enumerate().for_each_init(
        || Vec::with_capacity(end),
        |scores, (row, oh)| {
            let (t, h) = (row / n_heads, row % n_heads);
            let p = pos + t;
            let first = window.map_or(0, |w| (p + 1).saturating_sub(w));
            let g = h / group;
            let qh = &q[t * q_row + h * head_dim..][..head_dim];
            scores.clear();
            for j in first..=p {
                let kj = &k[j * kv_row + g * head_dim..][..head_dim];
                let mut s = crate::dot_gemm_order(qh, kj, neon) * scale;
                if let Some(cap) = softcap {
                    s = (s / cap).tanh() * cap;
                }
                scores.push(s);
            }
            let sink = sinks.map(|s| s[h]);
            let max = scores
                .iter()
                .copied()
                .chain(sink)
                .fold(f32::NEG_INFINITY, f32::max);
            let mut denom = sink.map_or(0.0, |s| (s - max).exp());
            for s in scores.iter_mut() {
                *s = (*s - max).exp();
                denom += *s;
            }
            for (j, &e) in (first..=p).zip(scores.iter()) {
                let w = e / denom;
                let vj = &v[j * kv_row + g * head_dim..][..head_dim];
                for (o, &x) in oh.iter_mut().zip(vj) {
                    *o += w * x;
                }
            }
        },
    );
    Ok(out)
}
