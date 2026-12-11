//! The sampler selects top-k's k-th value without sorting the vocabulary; it must draw the same
//! tokens as the full sort it replaced (kept here as `full_sort_sample`), seed for seed, with
//! top-p and min-p after it.

use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{RngCore, SeedableRng};
use turbonnx_llm::{Sampler, SamplerConfig};

/// The sampler before partial selection: a full descending sort for top-k's k-th value and a
/// full stable ascending sort for top-p.
fn full_sort_sample(c: &SamplerConfig, rng: &mut ChaCha8Rng, logits: &[f32]) -> u32 {
    let mut l: Vec<f32> = logits
        .iter()
        .map(|&x| if x.is_nan() { f32::NEG_INFINITY } else { x })
        .collect();
    if c.temperature == 0.0 {
        return argmax(&l);
    }
    for x in &mut l {
        *x /= c.temperature;
    }
    if c.top_k > 0 && c.top_k < l.len() {
        let mut sorted = l.clone();
        sorted.sort_unstable_by(|a, b| b.total_cmp(a));
        let kth = sorted[c.top_k - 1];
        for x in &mut l {
            if *x < kth {
                *x = f32::NEG_INFINITY;
            }
        }
    }
    if c.top_p < 1.0 {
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
    let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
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

/// Logits that depend on the last token, so one different draw changes every later step:
/// a peaked, heavy-tailed spread with many exact ties (values on a 1/8 grid), some -inf and a
/// NaN.
fn logits(vocab: usize, step: usize, last: u32) -> Vec<f32> {
    let mut s = (step as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ u64::from(last);
    (0..vocab)
        .map(|i| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            match (s >> 20) % 1000 {
                0 => f32::NEG_INFINITY,
                1 if i == 7 => f32::NAN,
                2..=300 => (u.powi(6) * 160.0).round() / 8.0,
                _ => u.powi(6) * 20.0 - 4.0,
            }
        })
        .collect()
}

#[test]
fn partial_selection_draws_the_full_sorts_tokens() {
    let vocab = 32_000;
    for (temperature, top_k, top_p, min_p) in [
        (0.6, 20, 0.95, 0.0),
        (1.0, 50, 1.0, 0.0),
        (0.7, 0, 0.9, 0.0),
        (1.0, 0, 0.5, 0.0),
        (1.3, 1000, 0.99, 0.0),
        (0.6, 0, 0.999, 0.05),
        (1.0, 1, 1.0, 0.0),
        (2.0, 0, 0.95, 0.0),
        // Nearly flat: the nucleus holds most of the vocabulary.
        (100.0, 0, 0.95, 0.0),
        (100.0, 0, 0.3, 0.0),
    ] {
        let cfg = SamplerConfig {
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty: 1.0,
            seed: 11,
        };
        let mut sampler = Sampler::new(cfg).unwrap();
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let (mut got, mut want) = (Vec::new(), Vec::new());
        let mut last = 0;
        for step in 0..256 {
            let l = logits(vocab, step, last);
            let a = sampler.sample(&l, &[]);
            let b = full_sort_sample(&cfg, &mut rng, &l);
            got.push(a);
            want.push(b);
            last = b;
        }
        assert_eq!(got, want, "{cfg:?}");
        let distinct: std::collections::BTreeSet<_> = want.iter().collect();
        assert!(
            top_k == 1 || distinct.len() > 20,
            "{cfg:?}: the draws hardly vary"
        );
    }
}
