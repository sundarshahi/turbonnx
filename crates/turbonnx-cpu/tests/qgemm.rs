//! The packed int8 GEMM against a naive wrapping triple loop: every ISA the host runs on every
//! packed-B layout, every thread count and both operand orders must give the same integers,
//! compared with `==`.

use std::mem::MaybeUninit;
use std::sync::{Mutex, MutexGuard};

use turbonnx_cpu::isa::{self, Level};
use turbonnx_cpu::{
    Isa, Layout, PackedB, QA, best_isa, dynamic_quantize_linear, pack_a, pack_a_t_tiles, pack_b,
    pack_b_transposed, pack_b_with, qgemm, qgemm_f32, qgemm_f32_transposed, qgemm_transposed,
    quantize_pack_a,
};

const ISAS: [Isa; 3] = [Isa::Scalar, Isa::Dotprod, Isa::I8mm];
const LAYOUTS: [Layout; 2] = [Layout::Mmla8, Layout::Dot4];

/// `isa::override_level` is process-wide, and `pack_b` follows it: every test here holds this,
/// so none packs or runs under another test's forced level.
static LEVEL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    LEVEL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A forced ISA level, lifted on drop, panic included.
struct Forced;

impl Forced {
    fn new(level: Level) -> Forced {
        isa::override_level(Some(level));
        Forced
    }
}

impl Drop for Forced {
    fn drop(&mut self) {
        isa::override_level(None);
    }
}

/// Every (ISA, layout) pair this host runs; a pair whose ISA can't read the layout runs that
/// layout's scalar reader.
fn arms() -> Vec<(Isa, Layout)> {
    host_isas()
        .into_iter()
        .flat_map(|isa| LAYOUTS.map(|layout| (isa, layout)))
        .collect()
}

/// The ISAs this host runs at the effective level (`TURBONNX_ISA`); prints the ones it skips.
fn host_isas() -> Vec<Isa> {
    let (run, skipped): (Vec<Isa>, Vec<Isa>) = ISAS.iter().partition(|isa| isa.is_supported());
    if !skipped.is_empty() {
        println!(
            "skipped, above the effective ISA level {:?} (detected {:?}): {skipped:?}",
            turbonnx_cpu::isa::caps().level(),
            turbonnx_cpu::isa::detected().level()
        );
    }
    run
}

/// splitmix64: a fixed seed gives the same sweep on every run.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

enum Data {
    U8(Vec<u8>),
    I8(Vec<i8>),
}

impl Data {
    fn random(signed: bool, len: usize, rng: &mut Rng) -> Data {
        let bytes = (0..len).map(|_| rng.next() as u8);
        if signed {
            Data::I8(bytes.map(|b| b as i8).collect())
        } else {
            Data::U8(bytes.collect())
        }
    }

    fn qa(&self) -> QA<'_> {
        match self {
            Data::U8(v) => QA::U8(v),
            Data::I8(v) => QA::I8(v),
        }
    }

    fn values(&self) -> Vec<i32> {
        match self {
            Data::U8(v) => v.iter().map(|&x| i32::from(x)).collect(),
            Data::I8(v) => v.iter().map(|&x| i32::from(x)).collect(),
        }
    }

    /// Zero points at the ends and the middle of the type's range.
    fn extremes(&self) -> [i32; 3] {
        match self {
            Data::U8(_) => [0, 255, 128],
            Data::I8(_) => [-128, 127, 0],
        }
    }

    /// The `[rows, cols]` matrix as `[cols, rows]`.
    fn transposed(&self, rows: usize, cols: usize) -> Data {
        fn t<T: Copy>(v: &[T], rows: usize, cols: usize) -> Vec<T> {
            (0..cols * rows)
                .map(|idx| v[(idx % rows) * cols + idx / rows])
                .collect()
        }
        match self {
            Data::U8(v) => Data::U8(t(v, rows, cols)),
            Data::I8(v) => Data::I8(t(v, rows, cols)),
        }
    }
}

/// `out[i][j] = Σ_k (a[i][k] − a_zero)·(b[k][j] − b_zero[j])`, every step wrapping in i32.
fn reference(m: usize, k: usize, n: usize, a: &Data, az: i32, b: &Data, bz: &[i32]) -> Vec<i32> {
    let (a, b) = (a.values(), b.values());
    let bz: Vec<i32> = (0..n)
        .map(|j| if bz.len() == 1 { bz[0] } else { bz[j] })
        .collect();
    let mut out = vec![0i32; m * n];
    for i in 0..m {
        let row = &mut out[i * n..(i + 1) * n];
        for kk in 0..k {
            let av = a[i * k + kk].wrapping_sub(az);
            let b_row = &b[kk * n..(kk + 1) * n];
            for ((o, &bv), &z) in row.iter_mut().zip(b_row).zip(&bz) {
                *o = o.wrapping_add(av.wrapping_mul(bv.wrapping_sub(z)));
            }
        }
    }
    out
}

/// Where `got` first differs from `want`, for a readable failure.
fn first_mismatch(got: &[i32], want: &[i32]) -> Option<(usize, i32, i32)> {
    got.iter()
        .zip(want)
        .enumerate()
        .find(|(_, (g, w))| g != w)
        .map(|(i, (&g, &w))| (i, g, w))
}

const SIGN_PAIRS: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

/// Row tails 1-7 and 9 around the 8-row tile and the 24-row block, k around the 4- and 8-deep
/// steps and the 256-deep block, n around the 8-column panel and the 128-column block.
#[test]
fn qgemm_matches_reference_on_every_isa_and_layout() {
    let _serial = serial();
    // Also under the scalar level, where the epilogue is the portable one.
    for forced in [None, Some(Level::Scalar)] {
        let _forced = forced.map(Forced::new);
        let arms = arms();
        let mut rng = Rng(0x0005_eed0_1234_5678);
        let mut cases = vec![0usize; arms.len()];
        for m in [1, 2, 3, 4, 5, 7, 8, 9, 23, 24, 25, 149] {
            for k in [0, 1, 3, 4, 5, 7, 8, 9, 255, 256, 257, 1023] {
                for n in [1, 7, 8, 9, 127, 128, 129, 1024] {
                    for (a_signed, b_signed) in SIGN_PAIRS {
                        let a = Data::random(a_signed, m * k, &mut rng);
                        let b = Data::random(b_signed, k * n, &mut rng);
                        let packs = LAYOUTS.map(|l| pack_b_with(b.qa(), k, n, l).unwrap());
                        for per_column in [false, true] {
                            // Each of the type's A zero point extremes: its min, max and midpoint.
                            for (z, az) in a.extremes().into_iter().enumerate() {
                                let bz: Vec<i32> = if per_column {
                                    (0..n).map(|j| b.extremes()[(z + j) % 3]).collect()
                                } else {
                                    vec![b.extremes()[(z + 1) % 3]]
                                };
                                let want = reference(m, k, n, &a, az, &b, &bz);
                                for (count, &(isa, layout)) in cases.iter_mut().zip(&arms) {
                                    let packed = &packs[usize::from(layout == Layout::Dot4)];
                                    assert_eq!(packed.layout(), layout);
                                    let mut got = vec![i32::MIN; m * n];
                                    qgemm(isa, m, a.qa(), az, packed, &bz, &mut got).unwrap();
                                    assert!(
                                        got == want,
                                        "{isa:?} {layout:?} m={m} k={k} n={n} a_signed={a_signed} \
                                     b_signed={b_signed} per_column={per_column} az={az}: \
                                     first mismatch (index, got, want) {:?}",
                                        first_mismatch(&got, &want)
                                    );
                                    *count += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (count, arm) in cases.iter().zip(&arms) {
            assert!(*count >= 10_000, "{arm:?}: {count} cases");
        }
    }
}

/// A layout the ISA can't read runs that layout's scalar reader: SDOT's layout under I8MM,
/// SMMLA's under Dotprod, and a pack made at a forced level and run after it is lifted.
#[test]
fn foreign_layout_never_panics() {
    let _serial = serial();
    let mut rng = Rng(0xf0e1_9a70_0000_0001);
    let (m, k, n) = (25, 257, 129);
    let a = Data::random(false, m * k, &mut rng);
    let b = Data::random(true, k * n, &mut rng);
    let a_t = a.transposed(m, k);
    let bz: Vec<i32> = (0..n).map(|j| b.extremes()[j % 3]).collect();
    let az = 255;
    let want = reference(m, k, n, &a, az, &b, &bz);
    let want_t: Vec<i32> = (0..n * m)
        .map(|idx| want[(idx % m) * n + idx / m])
        .collect();
    let run = |isa: Isa, packed: &PackedB| {
        let mut out = vec![i32::MIN; m * n];
        qgemm(isa, m, a.qa(), az, packed, &bz, &mut out).unwrap();
        let mut out_t = vec![i32::MIN; n * m];
        qgemm_transposed(isa, m, a_t.qa(), az, packed, &bz, &mut out_t).unwrap();
        (out, out_t)
    };
    for (isa, layout) in [(Isa::I8mm, Layout::Dot4), (Isa::Dotprod, Layout::Mmla8)] {
        let (out, out_t) = run(isa, &pack_b_with(b.qa(), k, n, layout).unwrap());
        assert!(
            out == want,
            "{isa:?} on {layout:?}: {:?}",
            first_mismatch(&out, &want)
        );
        assert!(
            out_t == want_t,
            "{isa:?} on {layout:?}, transposed: {:?}",
            first_mismatch(&out_t, &want_t)
        );
    }
    let packed = {
        let _forced = Forced::new(Level::Dotprod);
        pack_b(b.qa(), k, n).unwrap()
    };
    assert_eq!(packed.layout(), Layout::Dot4);
    let (out, out_t) = run(best_isa(), &packed);
    assert!(out == want, "{:?}", first_mismatch(&out, &want));
    assert!(out_t == want_t, "{:?}", first_mismatch(&out_t, &want_t));
}

/// `pack_b` and `pack_b_transposed` pack the layout of the effective level: SMMLA's with I8MM,
/// else SDOT's.
#[test]
fn pack_layout_follows_caps() {
    let _serial = serial();
    let b = Data::I8(vec![1; 12]);
    let layouts = || {
        [
            pack_b(b.qa(), 3, 4).unwrap().layout(),
            pack_b_transposed(b.qa(), 3, 4).unwrap().layout(),
        ]
    };
    for level in [Level::Scalar, Level::Neon, Level::Dotprod] {
        let _forced = Forced::new(level);
        assert_eq!(layouts(), [Layout::Dot4; 2], "{level:?}");
    }
    let _forced = Forced::new(Level::I8mm);
    let want = if isa::detected().i8mm {
        Layout::Mmla8
    } else {
        Layout::Dot4
    };
    assert_eq!(layouts(), [want; 2]);
}

/// ConvInteger's form: A given as `[k, m]`, B as `[n, k]`, the result written as `[n, m]`.
#[test]
fn qgemm_transposed_matches_reference_on_every_isa_and_layout() {
    let _serial = serial();
    let arms = arms();
    let mut rng = Rng(0x7a45_9053_d00d_0001);
    for (m, k, n) in [
        (1, 1, 1),
        (7, 17, 5),
        (149, 384, 33),
        (16, 1023, 16),
        (33, 64, 130),
    ] {
        for (a_signed, b_signed) in SIGN_PAIRS {
            let a = Data::random(a_signed, m * k, &mut rng);
            let b = Data::random(b_signed, k * n, &mut rng);
            let (a_t, b_t) = (a.transposed(m, k), b.transposed(k, n));
            let bz: Vec<i32> = (0..n).map(|j| b.extremes()[j % 3]).collect();
            // B packed from `[n, k]` in the level's layout, and from `[k, n]` in each layout.
            let from_t = pack_b_transposed(b_t.qa(), k, n).unwrap();
            let packs = LAYOUTS.map(|l| pack_b_with(b.qa(), k, n, l).unwrap());
            let runs: Vec<_> = arms
                .iter()
                .map(|&(isa, layout)| (isa, &packs[usize::from(layout == Layout::Dot4)]))
                .chain([(best_isa(), &from_t)])
                .collect();
            // Each of the type's A zero point extremes: its min, max and midpoint.
            for az in a.extremes() {
                let want = reference(m, k, n, &a, az, &b, &bz);
                for &(isa, packed) in &runs {
                    let layout = packed.layout();
                    let mut got_t = vec![i32::MIN; n * m];
                    qgemm_transposed(isa, m, a_t.qa(), az, packed, &bz, &mut got_t).unwrap();
                    let got: Vec<i32> = (0..m * n)
                        .map(|idx| got_t[(idx % n) * m + idx / n])
                        .collect();
                    assert!(
                        got == want,
                        "{isa:?} {layout:?} m={m} k={k} n={n} a_signed={a_signed} \
                         b_signed={b_signed} az={az}: first mismatch {:?}",
                        first_mismatch(&got, &want)
                    );
                }
            }
        }
    }
}

#[test]
fn qgemm_threads_do_not_change_result() {
    let _serial = serial();
    let pool = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    };
    let (one, eight) = (pool(1), pool(8));
    let mut rng = Rng(0x0007_4ead_5000_0008);
    let (m, k, n) = (149, 1024, 1024);
    let a = Data::random(false, m * k, &mut rng);
    let b = Data::random(true, k * n, &mut rng);
    let bz: Vec<i32> = (0..n).map(|j| (j % 7) as i32 - 3).collect();
    let az = 131;
    let want = reference(m, k, n, &a, az, &b, &bz);
    let a_t = a.transposed(m, k);
    for (isa, layout) in arms() {
        let packed = pack_b_with(b.qa(), k, n, layout).unwrap();
        let run = |pool: &rayon::ThreadPool| {
            pool.install(|| {
                let mut out = vec![i32::MIN; m * n];
                qgemm(isa, m, a.qa(), az, &packed, &bz, &mut out).unwrap();
                let mut out_t = vec![i32::MIN; n * m];
                qgemm_transposed(isa, m, a_t.qa(), az, &packed, &bz, &mut out_t).unwrap();
                (out, out_t)
            })
        };
        let (one_out, one_t) = run(&one);
        let (eight_out, eight_t) = run(&eight);
        assert!(
            one_out == want,
            "{isa:?} {layout:?} 1 thread: {:?}",
            first_mismatch(&one_out, &want)
        );
        assert!(
            eight_out == one_out,
            "{isa:?} {layout:?} 8 threads vs 1: {:?}",
            first_mismatch(&eight_out, &one_out)
        );
        assert!(
            eight_t == one_t,
            "{isa:?} {layout:?} transposed, 8 threads vs 1: {:?}",
            first_mismatch(&eight_t, &one_t)
        );
    }
}

/// k = 2^20 of all-255 inputs: each sum passes i32 many times over and must wrap exactly as
/// the reference does.
#[test]
fn qgemm_extreme_k_does_not_panic() {
    let _serial = serial();
    let (m, k, n) = (2, 1 << 20, 3);
    let a = Data::U8(vec![255; m * k]);
    let b = Data::U8(vec![255; k * n]);
    let packs = LAYOUTS.map(|l| pack_b_with(b.qa(), k, n, l).unwrap());
    for (az, bz) in [(0, vec![0]), (0, vec![0, 255, 1])] {
        let want = reference(m, k, n, &a, az, &b, &bz);
        for (isa, layout) in arms() {
            let packed = &packs[usize::from(layout == Layout::Dot4)];
            let mut got = vec![i32::MIN; m * n];
            qgemm(isa, m, a.qa(), az, packed, &bz, &mut got).unwrap();
            assert_eq!(got, want, "{isa:?} {layout:?} az={az} bz={bz:?}");
        }
    }
}

/// The MLAS-style split (columns in 16-wide blocks when C is wider than tall, else rows, up
/// to 8 parts per thread): every shape class gives the reference's exact values at 1, 3, 8 and
/// 10 threads, both output layouts, ragged edges included.
#[test]
fn qgemm_partition_threads_do_not_change_bits() {
    let _serial = serial();
    let pools: Vec<_> = [1, 3, 8, 10]
        .into_iter()
        .map(|t| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .unwrap()
        })
        .collect();
    let mut rng = Rng(0x8e);
    // Column split with a ragged last block; row split; fewer blocks than threads; a call
    // under the threshold; a split far finer than the threads.
    for (m, k, n) in [
        (37, 300, 1001),
        (517, 72, 40),
        (300, 513, 24),
        (9, 33, 17),
        (149, 64, 4096),
    ] {
        let a = Data::random(false, m * k, &mut rng);
        let b = Data::random(true, k * n, &mut rng);
        let bz: Vec<i32> = (0..n).map(|j| (j % 5) as i32 - 2).collect();
        let want = reference(m, k, n, &a, 7, &b, &bz);
        let want_t: Vec<i32> = (0..n * m)
            .map(|idx| want[(idx % m) * n + idx / m])
            .collect();
        let a_t = a.transposed(m, k);
        for (isa, layout) in arms() {
            let packed = pack_b_with(b.qa(), k, n, layout).unwrap();
            for pool in &pools {
                let threads = pool.current_num_threads();
                let (out, out_t) = pool.install(|| {
                    let mut out = vec![i32::MIN; m * n];
                    qgemm(isa, m, a.qa(), 7, &packed, &bz, &mut out).unwrap();
                    let mut out_t = vec![i32::MIN; n * m];
                    qgemm_transposed(isa, m, a_t.qa(), 7, &packed, &bz, &mut out_t).unwrap();
                    (out, out_t)
                });
                assert!(
                    out == want,
                    "{isa:?} {layout:?} [{m},{k}]x[{k},{n}] {threads} threads: {:?}",
                    first_mismatch(&out, &want)
                );
                assert!(
                    out_t == want_t,
                    "{isa:?} {layout:?} transposed [{m},{k}]x[{k},{n}] {threads} threads: {:?}",
                    first_mismatch(&out_t, &want_t)
                );
            }
        }
    }
}

/// Mismatched lengths are an error, never a panic or a read past the end.
#[test]
fn qgemm_rejects_mismatched_lengths() {
    let _serial = serial();
    let b = Data::U8(vec![1; 12]);
    assert!(pack_b(b.qa(), 3, 5).is_err());
    let packed = pack_b(b.qa(), 3, 4).unwrap();
    let a = Data::I8(vec![1; 6]);
    let mut out = vec![0; 8];
    assert!(qgemm(best_isa(), 2, a.qa(), 0, &packed, &[0], &mut out).is_ok());
    assert!(qgemm(best_isa(), 3, a.qa(), 0, &packed, &[0], &mut out).is_err());
    assert!(qgemm(best_isa(), 2, a.qa(), 0, &packed, &[0, 0], &mut out).is_err());
    assert!(qgemm(best_isa(), 2, a.qa(), 0, &packed, &[0], &mut out[..7]).is_err());
}

/// k = 0 bounds nothing about n: a huge n must be an Err or a cheap Ok, never a panic or an
/// allocation sized by n. With k = 0 every output is 0.
#[test]
fn pack_b_with_zero_k_and_huge_n_does_not_panic() {
    let _serial = serial();
    let _ = pack_b(QA::U8(&[]), 0, 1 << 61);
    let _ = pack_b_transposed(QA::I8(&[]), 0, 1 << 61);
    for (isa, layout) in arms() {
        let _ = pack_b_with(QA::U8(&[]), 0, 1 << 61, layout);
        let packed = pack_b_with(QA::U8(&[]), 0, 5, layout).unwrap();
        let mut out = vec![i32::MIN; 2 * 5];
        qgemm(isa, 2, QA::I8(&[]), 7, &packed, &[3], &mut out).unwrap();
        assert_eq!(out, vec![0; 10], "{isa:?} {layout:?}");
    }
}

/// ORT's DynamicQuantizeLinear for NaN-free `x`, written out plainly: the range widened to
/// include 0 mapped onto [0, 255] (`qmath.h`), then each value divided, clamped, rounded half to
/// even and shifted (`MlasQuantizeLinear`).
fn dql_reference(x: &[f32]) -> (Vec<u8>, f32, u8) {
    let (lo, hi) = x
        .iter()
        .fold((0.0f32, 0.0f32), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    let scale = if hi == lo { 1.0 } else { (hi - lo) / 255.0 };
    // `std::max(0, std::min(255, zp))`: a NaN zero point (-Inf / Inf) becomes 255.
    let zp = match 0.0 - lo / scale {
        z if z.is_nan() => 255.0,
        z => z.clamp(0.0, 255.0),
    }
    .round_ties_even();
    let y = x
        .iter()
        .map(|&v| ((v / scale).max(-zp).min(255.0 - zp).round_ties_even() + zp) as u8)
        .collect();
    (y, scale, zp as u8)
}

/// DynamicQuantizeLinear inputs of `len` values: seeded noise, rows each one constant, noise
/// with ±Inf, and NaN-free extremes (huge, tiny, subnormal, signed zeros, the f32 range ends).
fn dql_inputs(m: usize, k: usize, rng: &mut Rng) -> Vec<(&'static str, Vec<f32>)> {
    let len = m * k;
    let noise = |scale: f32, rng: &mut Rng| -> Vec<f32> {
        (0..len)
            .map(|_| ((rng.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale)
            .collect()
    };
    let mut inf = noise(6.0, rng);
    inf[len / 3] = f32::INFINITY;
    inf[2 * len / 3] = f32::NEG_INFINITY;
    let constant: Vec<f32> = (0..len).map(|i| (i / k) as f32 * 0.75 - 2.0).collect();
    const EXTREMES: [f32; 10] = [
        1e30,
        -1e30,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-45,
        -0.0,
        0.0,
        65504.0,
        -1.5e-7,
        3.0,
    ];
    let extremes = (0..len)
        .map(|_| EXTREMES[(rng.next() % 10) as usize])
        .collect();
    let mut ends = noise(1.0, rng);
    ends[0] = f32::MAX;
    ends[len - 1] = f32::MIN;
    // Range [-127.5, 127.5]: scale 1 and zero point 128 (a tie itself), so every odd
    // half step is a rounding tie.
    let mut ties: Vec<f32> = (0..len).map(|i| (i % 511) as f32 * 0.5 - 127.5).collect();
    ties[len - 1] = 127.5;
    vec![
        ("ties", ties),
        ("noise", noise(8.0, rng)),
        ("constant rows", constant),
        ("inf", inf),
        ("extremes", extremes),
        ("range ends", ends),
    ]
}

/// `quantize_pack_a` is DynamicQuantizeLinear followed by `pack_a`, in both layouts, and the
/// quantisation is ORT's at every level: the NEON passes give the portable ones' bits.
#[test]
fn quantize_pack_a_matches_dql_then_pack() {
    let _serial = serial();
    let mut rng = Rng(0xd91a_0000_0000_0003);
    for m in [1, 7, 8, 9, 149, 300] {
        for k in [1, 4, 17, 1024] {
            for (case, x) in dql_inputs(m, k, &mut rng) {
                let (want_y, want_scale, want_zp) = dql_reference(&x);
                for level in [Level::Scalar, Level::Neon, isa::detected().level()] {
                    let _forced = Forced::new(level);
                    let label = format!("{case} m={m} k={k} {level:?}");
                    let mut y = vec![0u8; m * k];
                    let (scale, zp) = dynamic_quantize_linear(&x, &mut y).unwrap();
                    assert_eq!(scale.to_bits(), want_scale.to_bits(), "{label}: scale");
                    assert_eq!(zp, want_zp, "{label}: zero point");
                    assert!(y == want_y, "{label}: y differs from the reference");
                    for layout in LAYOUTS {
                        let want = pack_a(QA::U8(&y), m, k, layout).unwrap();
                        let (got, s, z) = quantize_pack_a(&x, m, k, layout).unwrap();
                        assert_eq!(s.to_bits(), scale.to_bits(), "{label} {layout:?}: scale");
                        assert_eq!(z, zp, "{label} {layout:?}: zero point");
                        assert!(got == want, "{label} {layout:?}: packing differs");
                    }
                }
            }
        }
    }
}

/// `qgemm_f32` is the unfused graph's MatMulInteger -> Cast -> Mul -> Add, bit for bit: one
/// scale or one per column, with and without a bias, k = 0 included (every sum 0); B's zero
/// point one value or one per column, the per-column ones mixing 8-column tiles (`NR`) whose
/// zero points are all 0 after the u8 shift with tiles that have a non-zero one.
#[test]
fn qgemm_f32_equals_cast_mul_add() {
    let _serial = serial();
    // Also under the scalar level, where the epilogue is the portable one.
    for forced in [None, Some(Level::Scalar)] {
        let _forced = forced.map(Forced::new);
        let mut rng = Rng(0xf32e_0000_0000_0004);
        for (m, k, n) in [
            (1, 1, 1),
            (7, 17, 9),
            (25, 257, 129),
            (149, 1023, 40),
            (3, 0, 5),
        ] {
            for (a_signed, b_signed) in SIGN_PAIRS {
                let a = Data::random(a_signed, m * k, &mut rng);
                let b = Data::random(b_signed, k * n, &mut rng);
                let az = a.extremes()[2] + 3;
                let per_col: Vec<f32> = (0..n).map(|j| 0.0123 * (j as f32 - 3.5)).collect();
                let bias: Vec<f32> = (0..n).map(|j| (j as f32 - 4.0) * 0.37).collect();
                // B's zero point 0 after the u8 shift, as symmetric weights have: the epilogue
                // drops that term.
                let symmetric = if b_signed { 0 } else { 128 };
                let skew = b.extremes()[0];
                // Odd tiles non-zero; then one non-zero column in the last tile alone.
                let tiles: Vec<i32> = (0..n)
                    .map(|j| {
                        if (j / 8) % 2 == 1 {
                            skew + (j % 3) as i32
                        } else {
                            symmetric
                        }
                    })
                    .collect();
                let last: Vec<i32> = (0..n)
                    .map(|j| if j + 1 == n { skew } else { symmetric })
                    .collect();
                for (bz, (isa, layout)) in [vec![skew], vec![symmetric], tiles, last]
                    .into_iter()
                    .flat_map(|bz| arms().into_iter().map(move |arm| (bz.clone(), arm)))
                {
                    let packed = pack_b_with(b.qa(), k, n, layout).unwrap();
                    let pa = pack_a(a.qa(), m, k, layout).unwrap();
                    let mut acc = vec![i32::MIN; m * n];
                    qgemm(isa, m, a.qa(), az, &packed, &bz, &mut acc).unwrap();
                    for scale in [vec![0.0123f32 * 0.0371], per_col.clone(), vec![1e30]] {
                        for bias in [None, Some(&bias[..])] {
                            let want: Vec<f32> = acc
                                .iter()
                                .enumerate()
                                .map(|(i, &v)| {
                                    let j = i % n;
                                    let y = v as f32 * scale[if scale.len() == 1 { 0 } else { j }];
                                    bias.map_or(y, |b| b[j] + y)
                                })
                                .collect();
                            let mut got = vec![f32::NAN; m * n];
                            qgemm_f32(isa, &pa, az, &packed, &bz, &scale, bias, &mut got).unwrap();
                            let diff = got
                                .iter()
                                .zip(&want)
                                .position(|(g, w)| g.to_bits() != w.to_bits());
                            assert!(
                                diff.is_none(),
                                "{isa:?} {layout:?} m={m} k={k} n={n} scales={} bias={}: first \
                             differing index {diff:?}",
                                scale.len(),
                                bias.is_some()
                            );
                        }
                    }
                }
            }
        }
    }
}

/// Bad lengths and an A packed in another layout than B are an error, never a panic.
#[test]
fn qgemm_f32_rejects_mismatches() {
    let _serial = serial();
    let (m, k, n) = (3, 5, 4);
    let a = vec![1u8; m * k];
    let b = vec![2i8; k * n];
    let packed = pack_b_with(QA::I8(&b), k, n, Layout::Dot4).unwrap();
    let pa = pack_a(QA::U8(&a), m, k, Layout::Dot4).unwrap();
    let mut out = vec![0f32; m * n];
    let run = |pa, bz: &[i32], scale: &[f32], bias, out: &mut [f32]| {
        qgemm_f32(best_isa(), pa, 0, &packed, bz, scale, bias, out)
    };
    assert!(run(&pa, &[0], &[1.0], None, &mut out).is_ok());
    assert!(run(&pa, &[0], &[1.0], None, &mut out[..11]).is_err());
    assert!(run(&pa, &[0, 0], &[1.0], None, &mut out).is_err());
    assert!(run(&pa, &[0], &[1.0, 2.0], None, &mut out).is_err());
    assert!(run(&pa, &[0], &[1.0], Some(&[0.0; 3]), &mut out).is_err());
    let other = pack_a(QA::U8(&a), m, k, Layout::Mmla8).unwrap();
    assert!(run(&other, &[0], &[1.0], None, &mut out).is_err());
    let short_k = pack_a(QA::U8(&a[..m * 4]), m, 4, Layout::Dot4).unwrap();
    assert!(run(&short_k, &[0], &[1.0], None, &mut out).is_err());
    assert!(pack_a(QA::U8(&a), m, k + 1, Layout::Dot4).is_err());
    assert!(quantize_pack_a(&[0.0; 4], 2, 3, Layout::Dot4).is_err());
}

/// m from 1 to 300 in steps of 13, where the part grid splits a small-m product on both axes:
/// 8 threads give 1 thread's exact integers and f32 values, both output layouts.
#[test]
fn small_m_split_threads_do_not_change_result() {
    let _serial = serial();
    let pool = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    };
    let (one, eight) = (pool(1), pool(8));
    let mut rng = Rng(0x5a11_0000_0000_0005);
    // Rows split (n <= m for most m) and columns split (n > m).
    for (k, n) in [(384, 40), (256, 520)] {
        let b = Data::random(true, k * n, &mut rng);
        let bz: Vec<i32> = (0..n).map(|j| (j % 5) as i32 - 2).collect();
        let scale: Vec<f32> = (0..n).map(|j| 0.001 * (j + 1) as f32).collect();
        let bias: Vec<f32> = (0..n).map(|j| j as f32 * -0.25).collect();
        for m in (1..=300).step_by(13) {
            let a = Data::random(false, m * k, &mut rng);
            let a_t = a.transposed(m, k);
            let want = reference(m, k, n, &a, 9, &b, &bz);
            for (isa, layout) in arms() {
                let packed = pack_b_with(b.qa(), k, n, layout).unwrap();
                let run = |pool: &rayon::ThreadPool| {
                    pool.install(|| {
                        let mut out = vec![i32::MIN; m * n];
                        qgemm(isa, m, a.qa(), 9, &packed, &bz, &mut out).unwrap();
                        let mut out_t = vec![i32::MIN; n * m];
                        qgemm_transposed(isa, m, a_t.qa(), 9, &packed, &bz, &mut out_t).unwrap();
                        let pa = pack_a(a.qa(), m, k, layout).unwrap();
                        let mut f = vec![f32::NAN; m * n];
                        qgemm_f32(isa, &pa, 9, &packed, &bz, &scale, Some(&bias), &mut f).unwrap();
                        (
                            out,
                            out_t,
                            f.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        )
                    })
                };
                let (o1, t1, f1) = run(&one);
                let (o8, t8, f8) = run(&eight);
                let label = format!("{isa:?} {layout:?} m={m} k={k} n={n}");
                assert!(o1 == want, "{label}: {:?}", first_mismatch(&o1, &want));
                assert!(o8 == o1, "{label} 8 vs 1: {:?}", first_mismatch(&o8, &o1));
                assert!(t8 == t1, "{label} transposed 8 vs 1");
                assert!(f8 == f1, "{label} f32 8 vs 1");
            }
        }
    }
}

/// The SMMLA tile's write-back at its edges: m 1-17 (row pairs and the 8-row tile, whole and cut),
/// n around one and two 8-column panels, k around the 8-deep block and the 256-deep mark, at 1 and
/// 8 threads. No shape here is big enough to split (at most 17·17·257 MACs, under twice the MAC
/// floor, where `grid` first splits), so 8 threads run one part;
/// `small_m_split_threads_do_not_change_result` covers splits. Where the level lacks I8MM, the same
/// call runs the scalar reader, so the test compares scalar with scalar and bites only on a host
/// that runs I8MM.
#[test]
fn i8mm_tile_edges_match_scalar() {
    let _serial = serial();
    if !Isa::I8mm.is_supported() {
        println!("I8mm is above the effective ISA level: its calls run the scalar reader");
    }
    let pool = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    };
    let (one, eight) = (pool(1), pool(8));
    let mut rng = Rng(0x1811_7e57_0000_0006);
    for k in [8, 9, 255, 256, 257] {
        for n in [7, 8, 9, 15, 16, 17] {
            for (a_signed, b_signed) in SIGN_PAIRS {
                let b = Data::random(b_signed, k * n, &mut rng);
                let packed = pack_b_with(b.qa(), k, n, Layout::Mmla8).unwrap();
                let bz: Vec<i32> = (0..n).map(|j| b.extremes()[j % 3]).collect();
                for m in 1..=17 {
                    let a = Data::random(a_signed, m * k, &mut rng);
                    let az = a.extremes()[m % 3];
                    let want = reference(m, k, n, &a, az, &b, &bz);
                    for (threads, pool) in [(1, &one), (8, &eight)] {
                        let mut got = vec![i32::MIN; m * n];
                        pool.install(|| qgemm(Isa::I8mm, m, a.qa(), az, &packed, &bz, &mut got))
                            .unwrap();
                        assert!(
                            got == want,
                            "m={m} k={k} n={n} a_signed={a_signed} b_signed={b_signed} \
                             {threads} threads: first mismatch {:?}",
                            first_mismatch(&got, &want)
                        );
                    }
                }
            }
        }
    }
}

/// `pack_a_t_tiles` packs what `pack_a` packs from the matrix its tiles hold, U8 and I8, in both
/// layouts, NEON and scalar: rows and k not multiples of 8, k = 0, m = 0, and an A over one tile's
/// 1 MiB, at 1 and 8 threads.
#[test]
fn pack_a_t_tiles_matches_pack_a() {
    let _serial = serial();
    let pool = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
    };
    let (one, eight) = (pool(1), pool(8));
    let mut rng = Rng(0x7a11_0000_0000_0007);
    let cases = [
        (1, 1),
        (13, 9),
        (77, 1000),
        (300, 17),
        (5, 0),
        (0, 9),
        (0, 1000),
        (0, 0),
        (2000, 3),
        (2100, 1000),
    ];
    for ((m, k), forced) in cases
        .into_iter()
        .flat_map(|c| [None, Some(Level::Scalar)].map(|l| (c, l)))
    {
        let _forced = forced.map(Forced::new);
        for signed in [false, true] {
            let a = Data::random(signed, m * k, &mut rng);
            // `[k, m]`, as bytes.
            let a_t: Vec<u8> = match a.transposed(m, k) {
                Data::U8(v) => v,
                Data::I8(v) => v.into_iter().map(|x| x as u8).collect(),
            };
            for layout in LAYOUTS {
                let want = pack_a(a.qa(), m, k, layout).unwrap();
                for (threads, pool) in [(1, &one), (8, &eight)] {
                    let got = pool
                        .install(|| {
                            // SAFETY: the fill writes all `k` runs of `rows.len()` values.
                            unsafe {
                                pack_a_t_tiles(signed, m, k, layout, |rows, t| {
                                    let len = rows.len();
                                    for (kk, dst) in t.chunks_exact_mut(len).enumerate() {
                                        let src = &a_t[kk * m + rows.start..][..len];
                                        for (d, &v) in dst.iter_mut().zip(src) {
                                            d.write(v);
                                        }
                                    }
                                })
                            }
                        })
                        .unwrap();
                    assert!(
                        got == want,
                        "m={m} k={k} signed={signed} {layout:?} {forced:?} {threads} threads: \
                         packing differs"
                    );
                }
            }
        }
    }
}

/// `qgemm_f32_transposed` writes `qgemm_f32`'s values as `[n, m]`, bit for bit: one scale or one
/// per column, with and without a bias, k = 0, m = 0 and n = 0 included, on every ISA and layout
/// and under the scalar level; a wrong output length is an error.
#[test]
fn qgemm_f32_transposed_is_qgemm_f32_transposed() {
    let _serial = serial();
    for forced in [None, Some(Level::Scalar)] {
        let _forced = forced.map(Forced::new);
        let mut rng = Rng(0xf32e_0000_0000_0008);
        let dims = [
            (1, 1, 1),
            (7, 17, 9),
            (25, 257, 129),
            (3, 0, 5),
            (0, 5, 3),
            (4, 3, 0),
            (0, 0, 0),
        ];
        for (m, k, n) in dims {
            for (a_signed, b_signed) in SIGN_PAIRS {
                let a = Data::random(a_signed, m * k, &mut rng);
                let b = Data::random(b_signed, k * n, &mut rng);
                let az = a.extremes()[2] + 3;
                let bz: Vec<i32> = (0..n).map(|j| b.extremes()[j % 3]).collect();
                let per_col: Vec<f32> = (0..n).map(|j| 0.0123 * (j as f32 - 3.5)).collect();
                let bias: Vec<f32> = (0..n).map(|j| (j as f32 - 4.0) * 0.37).collect();
                for (isa, layout) in arms() {
                    let packed = pack_b_with(b.qa(), k, n, layout).unwrap();
                    let pa = pack_a(a.qa(), m, k, layout).unwrap();
                    for scale in [vec![0.0123f32 * 0.0371], per_col.clone()] {
                        for bias in [None, Some(&bias[..])] {
                            let run = |out: &mut [MaybeUninit<f32>]| {
                                qgemm_f32_transposed(isa, &pa, az, &packed, &bz, &scale, bias, out)
                            };
                            let mut want = vec![f32::NAN; m * n];
                            qgemm_f32(isa, &pa, az, &packed, &bz, &scale, bias, &mut want).unwrap();
                            let mut got = vec![MaybeUninit::new(f32::NAN); m * n + 1];
                            run(&mut got[..m * n]).unwrap();
                            // SAFETY: initialised above (and written on `Ok`).
                            let got: Vec<f32> =
                                got.iter().map(|v| unsafe { v.assume_init() }).collect();
                            let diff = (0..m * n).find(|&idx| {
                                let (i, j) = (idx / n, idx % n);
                                got[j * m + i].to_bits() != want[idx].to_bits()
                            });
                            assert!(
                                diff.is_none(),
                                "{isa:?} {layout:?} m={m} k={k} n={n} scales={} bias={}: first \
                                 differing index {diff:?}",
                                scale.len(),
                                bias.is_some()
                            );
                            let mut wrong = vec![MaybeUninit::new(0f32); m * n + 1];
                            assert!(run(&mut wrong).is_err(), "a long output");
                            if m * n > 0 {
                                assert!(run(&mut wrong[2..]).is_err(), "a short output");
                            }
                        }
                    }
                }
            }
        }
    }
}
