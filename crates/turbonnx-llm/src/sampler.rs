//! Next-token sampling with transformers' logits processors, in their order: repetition
//! penalty, temperature, top-k, top-p, min-p, then a draw from the softmax.

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{RngCore, SeedableRng};

use std::path::Path;

use serde_json::Value;

use crate::tokenizer::read_json;
use crate::{Result, TurbonnxError};

/// top_k for a sampling generation_config.json that leaves it unset, as transformers'
/// `GenerationConfig._get_default_generation_params` gives it.
const TRANSFORMERS_DEFAULT_TOP_K: usize = 50;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplerConfig {
    /// 0 is greedy: a plain argmax.
    pub temperature: f32,
    /// 0 keeps every token.
    pub top_k: usize,
    /// 1 keeps every token.
    pub top_p: f32,
    /// 0 keeps every token.
    pub min_p: f32,
    /// 1 is no penalty.
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl SamplerConfig {
    /// A plain argmax.
    pub const GREEDY: SamplerConfig = SamplerConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        seed: 0,
    };

    /// The sampling `dir/generation_config.json` asks for. With `"do_sample": true` it is that
    /// file's `temperature`, `top_k` and `top_p`, each one it leaves out or sets to null taking
    /// transformers' global default (`GenerationConfig._get_default_generation_params`:
    /// temperature 1, top_k 50, top_p 1); otherwise, and with no file, `GREEDY`. The other fields
    /// are always `GREEDY`'s.
    pub fn from_model_dir(dir: &Path) -> Result<SamplerConfig> {
        let Some(g) = read_json(&dir.join("generation_config.json"))? else {
            return Ok(Self::GREEDY);
        };
        if g.get("do_sample").and_then(Value::as_bool) != Some(true) {
            return Ok(Self::GREEDY);
        }
        let field = |key: &str| g.get(key).filter(|v| !v.is_null());
        let bad = |key: &str, v: &Value| {
            TurbonnxError::Model(format!(
                "generation_config.json: {key} is {v}, not a number"
            ))
        };
        let float = |key: &str, unset: f32| match field(key) {
            None => Ok(unset),
            Some(v) => v.as_f64().map(|x| x as f32).ok_or_else(|| bad(key, v)),
        };
        let top_k = match field("top_k") {
            None => TRANSFORMERS_DEFAULT_TOP_K,
            Some(v) => v
                .as_u64()
                .and_then(|k| usize::try_from(k).ok())
                .ok_or_else(|| bad("top_k", v))?,
        };
        Ok(SamplerConfig {
            temperature: float("temperature", 1.0)?,
            top_k,
            top_p: float("top_p", 1.0)?,
            ..Self::GREEDY
        })
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng: ChaCha8Rng,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Result<Sampler> {
        let bad = |what: &str| Err(TurbonnxError::Model(format!("sampler: {what}")));
        if !(cfg.temperature >= 0.0 && cfg.temperature.is_finite()) {
            return bad("temperature must be a finite number >= 0");
        }
        if !(cfg.top_p > 0.0 && cfg.top_p <= 1.0) {
            return bad("top_p must be in (0, 1]");
        }
        if !(0.0..=1.0).contains(&cfg.min_p) {
            return bad("min_p must be in [0, 1]");
        }
        if !(cfg.repetition_penalty > 0.0 && cfg.repetition_penalty.is_finite()) {
            return bad("repetition_penalty must be a finite number > 0");
        }
        Ok(Sampler {
            cfg,
            rng: ChaCha8Rng::seed_from_u64(cfg.seed),
        })
    }

    /// Whether every token is a plain argmax: [`SamplerConfig::GREEDY`] with any seed.
    pub fn is_greedy(&self) -> bool {
        SamplerConfig {
            seed: SamplerConfig::GREEDY.seed,
            ..self.cfg
        } == SamplerConfig::GREEDY
    }

    /// The next token for `logits`; `history` (prompt and generated ids) feeds the repetition
    /// penalty. NaN logits are never picked; empty logits give 0.
    pub fn sample(&mut self, logits: &[f32], history: &[u32]) -> u32 {
        let c = self.cfg;
        let mut l: Vec<f32> = logits
            .iter()
            .map(|&x| if x.is_nan() { f32::NEG_INFINITY } else { x })
            .collect();
        if c.repetition_penalty != 1.0 {
            let mut seen = vec![false; l.len()];
            for &t in history {
                if let Some(x) = l.get_mut(t as usize)
                    && !std::mem::replace(&mut seen[t as usize], true)
                {
                    *x = if *x < 0.0 {
                        *x * c.repetition_penalty
                    } else {
                        *x / c.repetition_penalty
                    };
                }
            }
        }
        if c.temperature == 0.0 {
            return argmax(&l);
        }
        for x in &mut l {
            *x /= c.temperature;
        }
        if c.top_k > 0 && c.top_k < l.len() {
            // The k-th largest value, where a full descending sort would put it: a partial
            // selection finds the same value without sorting the vocabulary.
            let mut values = l.clone();
            let (_, kth, _) = values.select_nth_unstable_by(c.top_k - 1, |a, b| b.total_cmp(a));
            let kth = *kth;
            for x in &mut l {
                if *x < kth {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
        if c.top_p < 1.0 {
            // As TopPLogitsWarper: ascending order, drop while the cumulative probability is
            // <= 1 - top_p, always keep the most likely token.
            // ponytail: one full stable sort of the vocabulary; a walk that sorted only the
            // nucleus lost on flat logits (G1 Task 9e), so it waits for a real-checkpoint bench.
            let probs = softmax(&l);
            let mut order: Vec<usize> = (0..l.len()).collect();
            order.sort_by(|&a, &b| l[a].total_cmp(&l[b]));
            let mut cum = 0f64;
            let cut = 1.0 - f64::from(c.top_p);
            for &i in &order[..order.len().saturating_sub(1)] {
                cum += probs[i];
                if cum <= cut {
                    l[i] = f32::NEG_INFINITY;
                }
            }
        }
        if c.min_p > 0.0 {
            let probs = softmax(&l);
            let floor = f64::from(c.min_p) * probs.iter().copied().fold(0.0, f64::max);
            for (x, p) in l.iter_mut().zip(&probs) {
                if *p < floor {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
        let probs = softmax(&l);
        // 53 random bits → a uniform f64 in [0, 1).
        let u = (self.rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let mut cum = 0f64;
        let mut last = argmax(&l);
        for (i, &p) in probs.iter().enumerate() {
            if p > 0.0 {
                cum += p;
                last = i as u32;
                if u < cum {
                    return last;
                }
            }
        }
        last
    }
}

/// The first index of the largest value (torch.argmax's tie rule); 0 when empty.
fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in l.iter().enumerate() {
        if x > l[best] {
            best = i;
        }
    }
    best as u32
}

fn softmax(l: &[f32]) -> Vec<f64> {
    let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return vec![0.0; l.len()];
    }
    let e: Vec<f64> = l.iter().map(|&x| f64::from(x - max).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.into_iter().map(|x| x / sum).collect()
}
