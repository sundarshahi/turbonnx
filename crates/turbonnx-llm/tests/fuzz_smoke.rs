//! A seeded, bounded mutation fuzzer over the prompt cache loader (`turbonnx_llm::fuzz`) that
//! runs in the test suite, with no cargo-fuzz or nightly toolchain: valid cache files with their
//! bytes flipped, overwritten, truncated, extended and spliced, half of them with the checksum at
//! the end recomputed so the checks before it are what refuses them. No panic (caught or not), no
//! abort, and the process stays under 256 MiB. Its own test binary, so the panic hook and the
//! peak RSS are this test's alone.

use std::sync::Mutex;
use std::time::Instant;

use sha2::{Digest, Sha256};
use turbonnx_llm::fuzz;

/// Inputs tried; the seed fixes every one of them.
const ITERATIONS: usize = 20_000;
const SEED: u64 = 0x9e5e_ed00_c0c0_0001;
/// magic, format version, turbonnx version (a length byte and the text), fingerprint, layer
/// count, two layers' shapes, id count.
const HEADER: usize = 8 + 4 + 1 + env!("CARGO_PKG_VERSION").len() + 32 + 4 + 2 * 8 + 8;

static PANICS: Mutex<Vec<String>> = Mutex::new(Vec::new());

struct Rng(u64);

impl Rng {
    /// xorshift64*.
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn mutate(rng: &mut Rng, seeds: &[Vec<u8>]) -> Vec<u8> {
    let mut v = seeds[rng.below(seeds.len())].clone();
    for _ in 0..=rng.below(4) {
        // half the edits land in the header, where the lengths are.
        let at = if rng.below(2) == 0 {
            rng.below(HEADER.min(v.len()))
        } else {
            rng.below(v.len())
        };
        match rng.below(7) {
            0 if !v.is_empty() => v[at] ^= 1 << rng.below(8),
            1 if !v.is_empty() => {
                v[at] = [0, 1, 0x7f, 0x80, 0xff, 64, 65][rng.below(7)];
            }
            2 => v.truncate(at),
            3 => v.extend((0..rng.below(64)).map(|_| rng.next() as u8)),
            4 if at + 8 <= v.len() => {
                // a little-endian length overwritten with an edge value.
                let edge = [0u64, 1, 63, 64, 65, u32::MAX as u64, 1 << 32, u64::MAX];
                v[at..at + 8].copy_from_slice(&edge[rng.below(edge.len())].to_le_bytes());
            }
            5 => {
                let other = &seeds[rng.below(seeds.len())];
                let from = rng.below(other.len());
                let len = rng.below(64).min(other.len() - from);
                let end = (at + len).min(v.len());
                v.splice(at..end, other[from..from + len].iter().copied());
            }
            _ => v.truncate(v.len().saturating_sub(rng.below(40))),
        }
    }
    if rng.below(2) == 0 && v.len() >= 32 {
        let body = v.len() - 32;
        let sum = Sha256::digest(&v[..body]);
        v[body..].copy_from_slice(&sum);
    }
    v
}

#[test]
fn seeded_prompt_cache_mutations_never_panic() {
    let seeds: Vec<Vec<u8>> = [(0, 1), (1, 2), (5, 3), (64, 4)]
        .into_iter()
        .map(|(n, s)| fuzz::kv_cache_seed(n, s))
        .collect();
    for (i, s) in seeds.iter().enumerate() {
        assert!(fuzz::kv_cache_load(s), "seed {i} must load");
    }
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        PANICS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(info.to_string());
        default_hook(info);
    }));
    let start = Instant::now();
    let mut rng = Rng(SEED);
    let mut loaded = 0;
    let mut first_panic: Option<Vec<u8>> = None;
    for _ in 0..ITERATIONS {
        let input = mutate(&mut rng, &seeds);
        let before = PANICS.lock().unwrap_or_else(|e| e.into_inner()).len();
        let ok = std::panic::catch_unwind(|| fuzz::kv_cache_load(&input));
        loaded += usize::from(matches!(ok, Ok(true)));
        if first_panic.is_none() && PANICS.lock().unwrap_or_else(|e| e.into_inner()).len() > before
        {
            first_panic = Some(input);
        }
    }
    let took = start.elapsed();
    let _ = std::panic::take_hook();
    let peak = peak_rss_bytes();
    println!(
        "{ITERATIONS} inputs: {loaded} loaded; {took:?}, peak RSS {:?} MiB",
        peak.map(|p| p >> 20)
    );
    let panics = PANICS.lock().unwrap_or_else(|e| e.into_inner());
    assert!(
        panics.is_empty(),
        "{} panics, the first on input {:?}: {:?}",
        panics.len(),
        first_panic,
        &panics[..panics.len().min(3)]
    );
    // some mutations still load (a changed value under a recomputed checksum), most do not.
    assert!(loaded > 0 && loaded < ITERATIONS / 2, "{loaded} loaded");
    match peak {
        Some(p) => assert!(p < 256 << 20, "peak RSS {} MiB", p >> 20),
        None => eprintln!("peak RSS unmeasured on this platform; bar not checked"),
    }
    assert!(took.as_secs() < 20, "took {took:?}");
}

/// The peak resident bytes so far; `None` off Unix, where it is not measured.
#[cfg(unix)]
fn peak_rss_bytes() -> Option<u64> {
    if cfg!(target_os = "linux") {
        let status = std::fs::read_to_string("/proc/self/status").expect("/proc/self/status");
        let kib: u64 = status
            .lines()
            .find_map(|l| l.strip_prefix("VmHWM:"))
            .and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok())
            .expect("VmHWM in /proc/self/status");
        return Some(kib * 1024);
    }
    // SAFETY: `getrusage` only writes the plain-integer struct it is handed.
    let usage = unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        assert_eq!(libc::getrusage(libc::RUSAGE_SELF, &mut usage), 0);
        usage
    };
    let raw = u64::try_from(usage.ru_maxrss).unwrap_or(0);
    Some(if cfg!(target_vendor = "apple") {
        raw
    } else {
        raw * 1024
    })
}

#[cfg(not(unix))]
fn peak_rss_bytes() -> Option<u64> {
    None
}
