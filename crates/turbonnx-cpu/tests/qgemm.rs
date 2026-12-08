//! The packed int8 GEMM against a naive wrapping triple loop: every ISA the host runs on every
//! packed-B layout, every thread count and both operand orders must give the same integers,
//! compared with `==`.

use std::sync::{Mutex, MutexGuard};

use turbonnx_cpu::isa::{self, Level};
use turbonnx_cpu::{
    Isa, Layout, PackedB, QA, best_isa, pack_b, pack_b_transposed, pack_b_with, qgemm,
    qgemm_transposed,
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
