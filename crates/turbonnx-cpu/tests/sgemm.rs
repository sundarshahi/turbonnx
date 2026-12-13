//! The f32 SGEMM against an f64 reference at the node-test bar, and its bit-level promises:
//! the thread count, a prepacked B and a fused epilogue never change a value.

use turbonnx_cpu::{Epilogue, GemmEpilogue, MatA, MatB, PackedF32, Sgemm, sgemm_calls};

/// splitmix64 values in [-1, 1): a fixed seed gives the same sweep on every run.
fn values(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (z >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn pool(n: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build()
        .unwrap()
}

/// One problem: op(A) `[m, k]`, op(B) `[k, n]`, C `[m, n]` with padded row strides.
struct Case {
    m: usize,
    n: usize,
    k: usize,
    trans_a: bool,
    trans_b: bool,
    a: Vec<f32>,
    lda: usize,
    b: Vec<f32>,
    ldb: usize,
    c: Vec<f32>,
    ldc: usize,
}

impl Case {
    fn new(m: usize, n: usize, k: usize, trans_a: bool, trans_b: bool, seed: u64) -> Case {
        let (a_rows, a_cols) = if trans_a { (k, m) } else { (m, k) };
        let (b_rows, b_cols) = if trans_b { (n, k) } else { (k, n) };
        let (lda, ldb, ldc) = (a_cols + 1, b_cols + 2, n + 3);
        Case {
            m,
            n,
            k,
            trans_a,
            trans_b,
            a: values(a_rows * lda, seed),
            lda,
            b: values(b_rows * ldb, seed + 1),
            ldb,
            c: values(m * ldc, seed + 2),
            ldc,
        }
    }

    fn a_at(&self, i: usize, kk: usize) -> f64 {
        f64::from(if self.trans_a {
            self.a[kk * self.lda + i]
        } else {
            self.a[i * self.lda + kk]
        })
    }

    fn b_at(&self, kk: usize, j: usize) -> f64 {
        f64::from(if self.trans_b {
            self.b[j * self.ldb + kk]
        } else {
            self.b[kk * self.ldb + j]
        })
    }

    fn mat_a(&self) -> MatA<'_> {
        MatA {
            data: &self.a,
            ld: self.lda,
            trans: self.trans_a,
        }
    }

    fn mat_b(&self) -> MatB<'_> {
        MatB::Plain {
            data: &self.b,
            ld: self.ldb,
            trans: self.trans_b,
        }
    }

    /// B without its row padding, as `PackedF32::new` takes it.
    fn b_dense(&self) -> Vec<f32> {
        let (rows, cols) = if self.trans_b {
            (self.n, self.k)
        } else {
            (self.k, self.n)
        };
        (0..rows)
            .flat_map(|r| self.b[r * self.ldb..r * self.ldb + cols].to_vec())
            .collect()
    }

    fn sgemm<'a>(
        &'a self,
        b: MatB<'a>,
        alpha: f32,
        beta: f32,
        epilogue: Option<GemmEpilogue<'a>>,
        parallel: bool,
    ) -> Sgemm<'a> {
        Sgemm {
            m: self.m,
            n: self.n,
            k: self.k,
            alpha,
            a: self.mat_a(),
            b,
            beta,
            epilogue,
            parallel,
        }
    }
}

const DIMS: [usize; 6] = [1, 7, 16, 64, 65, 300];
const SCALES: [(f32, f32); 4] = [(1.0, 0.0), (1.0, 1.0), (0.5, -1.5), (-2.0, 0.25)];

/// Every m, n, k in `DIMS`, both transposes, four alpha/beta pairs and a fused bias + z + Relu:
/// within rtol 1e-3, atol 1e-5 of an f64 reference, with C's row padding untouched.
#[test]
fn sgemm_matches_reference() {
    let mut seed = 0;
    let mut checked = 0usize;
    for &m in &DIMS {
        for &n in &DIMS {
            for &k in &DIMS {
                // Both transposes on a subset keep the sweep quick; each layout still sees
                // every dimension.
                let layouts: &[(bool, bool)] = if (m + n + k) % 3 == 0 {
                    &[(false, false), (true, false), (false, true), (true, true)]
                } else {
                    &[(false, false), ((m + k) % 2 == 0, (n + k) % 2 == 1)]
                };
                for &(ta, tb) in layouts {
                    seed += 3;
                    let case = Case::new(m, n, k, ta, tb, seed);
                    let (alpha, beta) = SCALES[seed as usize % SCALES.len()];
                    let fuse = seed % 2 == 0;
                    let bias = values(m, seed + 7);
                    let z = values(m * n, seed + 8);
                    let epi = fuse.then_some(GemmEpilogue {
                        act: Epilogue::Relu,
                        bias: Some(&bias),
                        z: Some(&z),
                        ldz: n,
                    });
                    let mut c = case.c.clone();
                    case.sgemm(case.mat_b(), alpha, beta, epi, true)
                        .run(&mut c, case.ldc)
                        .unwrap();
                    for i in 0..m {
                        for j in 0..n {
                            let dot: f64 =
                                (0..k).map(|kk| case.a_at(i, kk) * case.b_at(kk, j)).sum();
                            let old = f64::from(case.c[i * case.ldc + j]);
                            let mut want = f64::from(alpha) * dot
                                + if beta == 0.0 {
                                    0.0
                                } else {
                                    f64::from(beta) * old
                                };
                            if fuse {
                                want =
                                    (want + f64::from(bias[i]) + f64::from(z[i * n + j])).max(0.0);
                            }
                            let got = f64::from(c[i * case.ldc + j]);
                            assert!(
                                (got - want).abs() <= 1e-5 + 1e-3 * want.abs(),
                                "m {m} n {n} k {k} ta {ta} tb {tb} alpha {alpha} beta {beta} fuse {fuse} at ({i}, {j}): {got} vs {want}"
                            );
                            checked += 1;
                        }
                        for j in n..case.ldc {
                            assert_eq!(
                                c[i * case.ldc + j].to_bits(),
                                case.c[i * case.ldc + j].to_bits(),
                                "padding written"
                            );
                        }
                    }
                }
            }
        }
    }
    println!("{checked} outputs checked");
}

/// k = 0 is the empty sum: C becomes beta·C (0 for beta 0, even over NaN), then the epilogue.
#[test]
fn sgemm_k_zero_scales_c() {
    let (a, b) = (Vec::<f32>::new(), Vec::<f32>::new());
    for (beta, old, want) in [(0.0, f32::NAN, 0.0), (1.0, 2.0, 2.0), (0.5, 2.0, 1.0)] {
        let mut c = vec![old; 6];
        let bias = [1.0, -5.0];
        Sgemm {
            m: 2,
            n: 3,
            k: 0,
            alpha: 3.0,
            a: MatA {
                data: &a,
                ld: 0,
                trans: false,
            },
            b: MatB::Plain {
                data: &b,
                ld: 3,
                trans: false,
            },
            beta,
            epilogue: Some(GemmEpilogue {
                act: Epilogue::Relu,
                bias: Some(&bias),
                z: None,
                ldz: 0,
            }),
            parallel: true,
        }
        .run(&mut c, 3)
        .unwrap();
        assert_eq!(
            c,
            [want + 1.0, want + 1.0, want + 1.0, 0.0, 0.0, 0.0],
            "beta {beta}"
        );
    }
}

/// Operands too small for their shape are `Err`, never a read out of bounds.
#[test]
fn sgemm_rejects_short_operands() {
    let (a, b) = (values(11, 1), values(12, 2));
    let mut c = vec![0.0; 9];
    let g = |a: &[f32], b: &[f32], c: &mut [f32], ldc| {
        Sgemm {
            m: 3,
            n: 3,
            k: 4,
            alpha: 1.0,
            a: MatA {
                data: a,
                ld: 4,
                trans: false,
            },
            b: MatB::Plain {
                data: b,
                ld: 3,
                trans: false,
            },
            beta: 0.0,
            epilogue: None,
            parallel: false,
        }
        .run(c, ldc)
    };
    assert!(g(&a, &b, &mut c, 3).is_err(), "A short");
    let a = values(12, 1);
    assert!(g(&a, &b[..11], &mut c, 3).is_err(), "B short");
    assert!(g(&a, &b, &mut c[..8], 3).is_err(), "C short");
    assert!(g(&a, &b, &mut c, 2).is_err(), "ldc below n");
    assert!(g(&a, &b, &mut c, 3).is_ok());
    let packed = PackedF32::new(&b, 4, 3, false).unwrap();
    let mut s = Sgemm {
        m: 3,
        n: 3,
        k: 3,
        alpha: 1.0,
        a: MatA {
            data: &a,
            ld: 4,
            trans: false,
        },
        b: MatB::Packed(&packed),
        beta: 0.0,
        epilogue: None,
        parallel: false,
    };
    assert!(s.run(&mut c, 3).is_err(), "packed for another k");
    s.k = 4;
    let bias = [0.0; 2];
    s.epilogue = Some(GemmEpilogue {
        act: Epilogue::None,
        bias: Some(&bias),
        z: None,
        ldz: 0,
    });
    assert!(s.run(&mut c, 3).is_err(), "bias short");
    assert!(PackedF32::new(&b[..11], 4, 3, false).is_err());
    assert!(PackedF32::new(&b, usize::MAX, 2, false).is_err());
}

/// Pools of 1, 8 and 3 threads, and no threading at all, give the same bits: k is never split.
/// Every shape is over `SERIAL_MACS` (1 Mi multiply-adds), so the pools really split it, and
/// together they reach m = 1, n = 7 and k = 1. Each runs with B plain and packed once, with
/// and without a fused epilogue.
#[test]
fn sgemm_threads_do_not_change_bits() {
    let shapes = [
        (1, 20000, 64),
        (3000, 7, 65),
        (64, 3001, 27),
        (513, 129, 300),
        (1100, 1000, 1),
        (256, 256, 576),
    ];
    for (si, &(m, n, k)) in shapes.iter().enumerate() {
        assert!(m * n * k > 1 << 20, "shape {si} must be threaded");
        for (ta, tb) in [(false, false), (true, true)] {
            let case = Case::new(m, n, k, ta, tb, 50 + si as u64);
            let packed = PackedF32::new(&case.b_dense(), k, n, tb).unwrap();
            let (bias, z) = (values(m, 60), values(m * n, 61));
            for (pack, fuse) in [(false, false), (true, false), (false, true), (true, true)] {
                let b = if pack {
                    MatB::Packed(&packed)
                } else {
                    case.mat_b()
                };
                let epi = fuse.then_some(GemmEpilogue {
                    act: Epilogue::Relu,
                    bias: Some(&bias),
                    z: Some(&z),
                    ldz: n,
                });
                let run = |parallel| {
                    let mut c = case.c.clone();
                    case.sgemm(b, 0.75, 0.5, epi.clone(), parallel)
                        .run(&mut c, case.ldc)
                        .unwrap();
                    bits(&c)
                };
                let want = pool(1).install(|| run(false));
                for threads in [1, 8, 3] {
                    assert_eq!(
                        pool(threads).install(|| run(true)),
                        want,
                        "shape {si} trans {ta} {tb} packed {pack} fused {fuse}, {threads} threads"
                    );
                }
            }
        }
    }
}

/// k = 0 packs to nothing and runs as the empty sum (`sgemm_k_zero_scales_c`); n = 0 packs to
/// nothing too. Neither panics.
#[test]
fn packed_zero_size_b() {
    for trans in [false, true] {
        let p = PackedF32::new(&[], 0, 5, trans).unwrap();
        assert_eq!((p.k(), p.n(), p.bytes()), (0, 5, 0));
        let p = PackedF32::new(&[], 4, 0, trans).unwrap();
        assert_eq!((p.k(), p.n(), p.bytes()), (4, 0, 0));
    }
    let p = PackedF32::from_transposed(Vec::new(), 0, 5).unwrap();
    assert_eq!((p.k(), p.n(), p.bytes()), (0, 5, 0));
    // k = 0 holds nothing whatever n is, so both constructors take n = usize::MAX alike.
    let p = PackedF32::new(&[], 0, usize::MAX, true).unwrap();
    assert_eq!((p.k(), p.n(), p.bytes()), (0, usize::MAX, 0));
    let p = PackedF32::from_transposed(Vec::new(), 0, usize::MAX).unwrap();
    assert_eq!((p.k(), p.n(), p.bytes()), (0, usize::MAX, 0));
    let packed = PackedF32::new(&[], 0, 3, false).unwrap();
    let mut c = vec![2.0; 6];
    Sgemm {
        m: 2,
        n: 3,
        k: 0,
        alpha: 1.0,
        a: MatA {
            data: &[],
            ld: 0,
            trans: false,
        },
        b: MatB::Packed(&packed),
        beta: 0.5,
        epilogue: None,
        parallel: true,
    }
    .run(&mut c, 3)
    .unwrap();
    assert_eq!(c, [1.0; 6]);
}

/// Packing a `[n, k]` B in its own buffer gives `PackedF32::new`'s packing exactly, for every
/// panel tail; a B of the wrong length comes back untouched.
#[test]
fn packed_in_place_matches_copied() {
    for &(k, n) in &[(1, 1), (3, 16), (7, 17), (64, 40), (65, 512), (300, 33)] {
        let b = values(k * n, (k * 31 + n) as u64);
        let copied = PackedF32::new(&b, k, n, true).unwrap();
        let in_place = PackedF32::from_transposed(b.clone(), k, n).unwrap();
        assert_eq!((in_place.k(), in_place.n()), (k, n));
        let case = Case::new(9, n, k, false, true, 3);
        let run = |p: &PackedF32| {
            let mut c = case.c.clone();
            case.sgemm(MatB::Packed(p), 1.0, 0.0, None, false)
                .run(&mut c, case.ldc)
                .unwrap();
            bits(&c)
        };
        assert_eq!(in_place.bytes(), copied.bytes(), "k {k} n {n}");
        assert_eq!(run(&in_place), run(&copied), "k {k} n {n}");
    }
    let b = values(11, 1);
    assert_eq!(PackedF32::from_transposed(b.clone(), 4, 3).unwrap_err(), b);
}

/// A B packed once gives the bits of the same B read in place or packed per call, for both
/// layouts and every panel tail, while k is one slice (up to 128); past that, MLAS slices a
/// packed B 256 at a time and a plain one 128, so the two agree to rounding.
#[test]
fn prepacked_matches_unpacked() {
    for &(m, n, k) in &[
        (5, 1, 3),
        (33, 17, 64),
        (9, 300, 65),
        (64, 129, 300),
        (1, 48, 7),
    ] {
        for tb in [false, true] {
            let case = Case::new(m, n, k, false, tb, (m * n + k) as u64);
            let packed = PackedF32::new(&case.b_dense(), k, n, tb).unwrap();
            assert_eq!((packed.k(), packed.n()), (k, n));
            let run = |b| {
                let mut c = case.c.clone();
                case.sgemm(b, 1.5, 1.0, None, true)
                    .run(&mut c, case.ldc)
                    .unwrap();
                bits(&c)
            };
            let (got, want) = (run(MatB::Packed(&packed)), run(case.mat_b()));
            if k <= 128 {
                assert_eq!(got, want, "{m} {n} {k} trans {tb}");
            } else {
                // MLAS slices k 256 at a time for a packed B, 128 for a plain one.
                for (&g, &w) in got.iter().zip(&want) {
                    let (g, w) = (f32::from_bits(g), f32::from_bits(w));
                    assert!(
                        (g - w).abs() <= 1e-5 + 1e-5 * w.abs(),
                        "{m} {n} {k} trans {tb}: {g} {w}"
                    );
                }
            }
        }
    }
}

/// The fused epilogue gives the bits of the GEMM followed by `Epilogue::apply_rows`, for every
/// activation, with and without a bias and z.
#[test]
fn epilogue_fused_matches_separate() {
    let acts = [
        Epilogue::None,
        Epilogue::Relu,
        Epilogue::Clip(-0.5, 0.75),
        Epilogue::HardSigmoid(0.2, 0.5),
        Epilogue::HardSwish,
        Epilogue::Sigmoid,
        Epilogue::LeakyRelu(0.1),
    ];
    let (m, n, k) = (37, 1000, 65);
    let case = Case::new(m, n, k, false, false, 9);
    let bias = values(m, 10);
    let z = values(m * n, 11);
    for act in acts {
        for (with_bias, with_z) in [(true, true), (true, false), (false, true), (false, false)] {
            let (bias, z) = (with_bias.then_some(&bias[..]), with_z.then_some(&z[..]));
            let start = sgemm_calls();
            let mut fused = vec![0.0; m * n];
            case.sgemm(
                case.mat_b(),
                1.0,
                0.0,
                Some(GemmEpilogue {
                    act: act.clone(),
                    bias,
                    z,
                    ldz: n,
                }),
                true,
            )
            .run(&mut fused, n)
            .unwrap();
            let mut separate = vec![0.0; m * n];
            case.sgemm(case.mat_b(), 1.0, 0.0, None, true)
                .run(&mut separate, n)
                .unwrap();
            assert!(sgemm_calls() >= start + 2, "the probe counts calls");
            act.apply_rows(&mut separate, n, bias, z).unwrap();
            assert_eq!(
                bits(&fused),
                bits(&separate),
                "{act:?} bias {with_bias} z {with_z}"
            );
        }
    }
}
