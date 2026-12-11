//! The body of the cargo-fuzz target `kv_cache_load` under `fuzz/`, kept here so the test suite
//! runs it too (`tests/fuzz_smoke.rs`). It takes any bytes and must return, never panic or abort,
//! whatever the bytes hold.

use crate::{KvCache, ModelFingerprint};

/// The model the fuzzed loader reads for: two layers of different `(kv_heads, head_dim)`, 64
/// positions and a vocabulary of 16.
const SHAPE: [(usize, usize); 2] = [(1, 4), (2, 3)];
const POSITIONS: usize = 64;
const VOCAB: usize = 16;
const FINGERPRINT: ModelFingerprint = ModelFingerprint([7; 32]);

/// Prompt cache bytes -> the loader for the fuzz model, with the length known (as from a file)
/// and unknown (as from a stream). Whether they loaded; the two must agree, else it panics.
pub fn kv_cache_load(data: &[u8]) -> bool {
    let load = |len: Option<u64>| {
        let shape = SHAPE.to_vec();
        KvCache::read(shape, POSITIONS, VOCAB, &mut &data[..], len, &FINGERPRINT).is_ok()
    };
    let sized = load(Some(data.len() as u64));
    assert_eq!(sized, load(None), "the loader with and without the length");
    sized
}

/// A valid prompt cache of `n` ids (at most 64) for the fuzz model, its values from `seed`.
pub fn kv_cache_seed(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed;
    let mut next = move || {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        x
    };
    let mut rows = || -> Vec<Vec<f32>> {
        (SHAPE.iter())
            .map(|&(heads, dim)| (0..n * heads * dim).map(|_| next() as f32 / 1e9).collect())
            .collect()
    };
    let (k, v) = (rows(), rows());
    let cache = KvCache {
        k,
        v,
        shape: SHAPE.to_vec(),
        ids: (0..n).map(|i| (i * 7 % VOCAB) as u32).collect(),
    };
    let mut out = Vec::new();
    cache
        .save(&mut out, &FINGERPRINT)
        .expect("writing to a Vec does not fail");
    out
}
