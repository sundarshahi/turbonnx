//! The packed int8 GEMM against a naive wrapping triple loop: every ISA the host runs, every
//! thread count and both operand layouts must give the same integers, compared with `==`.

use turbonnx_cpu::{Isa, QA, best_isa, pack_b, pack_b_transposed, qgemm, qgemm_transposed};

const ISAS: [Isa; 3] = [Isa::Scalar, Isa::Dotprod, Isa::I8mm];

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

#[test]
fn qgemm_matches_reference_on_every_isa() {
    let isas = host_isas();
    let mut rng = Rng(0x0005_eed0_1234_5678);
    let mut case = 0usize;
    for m in [1, 2, 7, 16, 149] {
        for k in [1, 3, 17, 64, 384, 1023, 4096] {
            for n in [1, 5, 16, 33, 1024] {
                for (a_signed, b_signed) in SIGN_PAIRS {
                    let a = Data::random(a_signed, m * k, &mut rng);
                    let b = Data::random(b_signed, k * n, &mut rng);
                    let packed = pack_b(b.qa(), k, n).unwrap();
                    for per_column in [false, true] {
                        case += 1;
                        let az = a.extremes()[case % 3];
                        let bz: Vec<i32> = if per_column {
                            (0..n).map(|j| b.extremes()[(case + j) % 3]).collect()
                        } else {
                            vec![b.extremes()[(case + 1) % 3]]
                        };
                        let want = reference(m, k, n, &a, az, &b, &bz);
                        for &isa in &isas {
                            let mut got = vec![i32::MIN; m * n];
                            qgemm(isa, m, a.qa(), az, &packed, &bz, &mut got).unwrap();
                            assert!(
                                got == want,
                                "{isa:?} m={m} k={k} n={n} a_signed={a_signed} \
                                 b_signed={b_signed} per_column={per_column} az={az}: \
                                 first mismatch (index, got, want) {:?}",
                                first_mismatch(&got, &want)
                            );
                        }
                    }
                }
            }
        }
    }
}

/// ConvInteger's form: A given as `[k, m]`, B as `[n, k]`, the result written as `[n, m]`.
#[test]
fn qgemm_transposed_matches_reference_on_every_isa() {
    let isas = host_isas();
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
            let packed = pack_b_transposed(b_t.qa(), k, n).unwrap();
            // Each of the type's A zero point extremes: its min, max and midpoint.
            for az in a.extremes() {
                let want = reference(m, k, n, &a, az, &b, &bz);
                for &isa in &isas {
                    let mut got_t = vec![i32::MIN; n * m];
                    qgemm_transposed(isa, m, a_t.qa(), az, &packed, &bz, &mut got_t).unwrap();
                    let got: Vec<i32> = (0..m * n)
                        .map(|idx| got_t[(idx % n) * m + idx / n])
                        .collect();
                    assert!(
                        got == want,
                        "{isa:?} m={m} k={k} n={n} a_signed={a_signed} b_signed={b_signed} \
                         az={az}: first mismatch {:?}",
                        first_mismatch(&got, &want)
                    );
                }
            }
        }
    }
}

#[test]
fn qgemm_threads_do_not_change_result() {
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
    let packed = pack_b(b.qa(), k, n).unwrap();
    let a_t = a.transposed(m, k);
    let packed_t = pack_b_transposed(b.transposed(k, n).qa(), k, n).unwrap();
    for isa in host_isas() {
        let run = |pool: &rayon::ThreadPool| {
            pool.install(|| {
                let mut out = vec![i32::MIN; m * n];
                qgemm(isa, m, a.qa(), az, &packed, &bz, &mut out).unwrap();
                let mut out_t = vec![i32::MIN; n * m];
                qgemm_transposed(isa, m, a_t.qa(), az, &packed_t, &bz, &mut out_t).unwrap();
                (out, out_t)
            })
        };
        let (one_out, one_t) = run(&one);
        let (eight_out, eight_t) = run(&eight);
        assert!(
            one_out == want,
            "{isa:?} 1 thread: {:?}",
            first_mismatch(&one_out, &want)
        );
        assert!(
            eight_out == one_out,
            "{isa:?} 8 threads vs 1: {:?}",
            first_mismatch(&eight_out, &one_out)
        );
        assert!(
            eight_t == one_t,
            "{isa:?} transposed, 8 threads vs 1: {:?}",
            first_mismatch(&eight_t, &one_t)
        );
    }
}

/// k = 2^20 of all-255 inputs: each sum passes i32 many times over and must wrap exactly as
/// the reference does.
#[test]
fn qgemm_extreme_k_does_not_panic() {
    let (m, k, n) = (2, 1 << 20, 3);
    let a = Data::U8(vec![255; m * k]);
    let b = Data::U8(vec![255; k * n]);
    let packed = pack_b(b.qa(), k, n).unwrap();
    for (az, bz) in [(0, vec![0]), (0, vec![0, 255, 1])] {
        let want = reference(m, k, n, &a, az, &b, &bz);
        for isa in host_isas() {
            let mut got = vec![i32::MIN; m * n];
            qgemm(isa, m, a.qa(), az, &packed, &bz, &mut got).unwrap();
            assert_eq!(got, want, "{isa:?} az={az} bz={bz:?}");
        }
    }
}

/// GOP/s per ISA on STT's MatMulInteger shapes, on one thread (B prepacked, A packed per call,
/// as in a session). `cargo test --release -p turbonnx-cpu --test qgemm -- --ignored --nocapture`
#[test]
#[ignore = "timing report, not a check"]
fn qgemm_gops_on_stt_shapes() {
    let one = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let mut rng = Rng(1);
    for (m, k, n) in [(149, 1024, 4096), (149, 4096, 1024), (149, 1024, 1024)] {
        let a = Data::random(false, m * k, &mut rng);
        let b = Data::random(true, k * n, &mut rng);
        let packed = pack_b(b.qa(), k, n).unwrap();
        let mut out = vec![0; m * n];
        for isa in host_isas() {
            let iters = if isa == Isa::Scalar { 2 } else { 20 };
            let best = (0..iters)
                .map(|_| {
                    let t = std::time::Instant::now();
                    one.install(|| qgemm(isa, m, a.qa(), 3, &packed, &[0], &mut out).unwrap());
                    t.elapsed().as_secs_f64()
                })
                .fold(f64::INFINITY, f64::min);
            let gops = 2.0 * (m * k * n) as f64 / best / 1e9;
            println!(
                "[{m},{k}]x[{k},{n}] {isa:?}: {gops:.0} GOP/s ({:.2} ms)",
                best * 1e3
            );
        }
    }
}

/// The MLAS-style split (columns in 16-wide blocks when C is wider than tall, else rows, up
/// to 8 parts per thread): every shape class gives the reference's exact values at 1, 3, 8 and
/// 10 threads, both output layouts, ragged edges included.
#[test]
fn qgemm_partition_threads_do_not_change_bits() {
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
        let packed = pack_b(b.qa(), k, n).unwrap();
        let a_t = a.transposed(m, k);
        let packed_t = pack_b_transposed(b.transposed(k, n).qa(), k, n).unwrap();
        for isa in host_isas() {
            for pool in &pools {
                let threads = pool.current_num_threads();
                let (out, out_t) = pool.install(|| {
                    let mut out = vec![i32::MIN; m * n];
                    qgemm(isa, m, a.qa(), 7, &packed, &bz, &mut out).unwrap();
                    let mut out_t = vec![i32::MIN; n * m];
                    qgemm_transposed(isa, m, a_t.qa(), 7, &packed_t, &bz, &mut out_t).unwrap();
                    (out, out_t)
                });
                assert!(
                    out == want,
                    "{isa:?} [{m},{k}]x[{k},{n}] {threads} threads: {:?}",
                    first_mismatch(&out, &want)
                );
                assert!(
                    out_t == want_t,
                    "{isa:?} transposed [{m},{k}]x[{k},{n}] {threads} threads: {:?}",
                    first_mismatch(&out_t, &want_t)
                );
            }
        }
    }
}

/// Mismatched lengths are an error, never a panic or a read past the end.
#[test]
fn qgemm_rejects_mismatched_lengths() {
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
    let _ = pack_b(QA::U8(&[]), 0, 1 << 61);
    let _ = pack_b_transposed(QA::I8(&[]), 0, 1 << 61);
    let packed = pack_b(QA::U8(&[]), 0, 5).unwrap();
    for isa in host_isas() {
        let mut out = vec![i32::MIN; 2 * 5];
        qgemm(isa, 2, QA::I8(&[]), 7, &packed, &[3], &mut out).unwrap();
        assert_eq!(out, vec![0; 10], "{isa:?}");
    }
}
