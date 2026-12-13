// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/erf.cpp. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! The elementwise kernels against frozen copies of turbonnx-onnx's per-element formulas at
//! c2cd3ca, bit for bit, at any thread count.

use turbonnx_cpu::{
    BinOp, Broadcast, UnaryOp, binary_f32, binary_f32_in_place, classify_broadcast,
    unary_f32_in_place,
};

/// Every special class: NaNs with payloads (quiet, signalling, negative), infinities,
/// signed zeros, subnormals, extremes, then a spread of ordinary values.
fn values(n: usize) -> Vec<f32> {
    let special = [
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xff81_2345),
        f32::from_bits(0x7f80_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007f_ffff),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
        1.0,
        -1.0,
        3.0,
        -3.0,
        0.921875,
        3.925,
        88.0,
        -88.0,
        -100.0,
    ];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut out: Vec<f32> = special.to_vec();
    while out.len() < n {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (state >> 32) as u32;
        // Alternate raw bit patterns (every exponent) with values in [-10, 10].
        out.push(if out.len().is_multiple_of(2) {
            f32::from_bits(bits)
        } else {
            (bits as f32 / u32::MAX as f32) * 20.0 - 10.0
        });
    }
    out
}

/// `clamp` from turbonnx-onnx's Clip at c2cd3ca.
fn clamp(v: f32, lo: Option<f32>, hi: Option<f32>) -> f32 {
    let v = match lo {
        Some(lo) if v < lo => lo,
        _ => v,
    };
    match hi {
        Some(hi) if v > hi => hi,
        _ => v,
    }
}

/// `erf_fused_in_place` on one value: its bits do not depend on the value's place in a slice.
fn erf_fused_one(v: f32) -> f32 {
    let mut x = [v];
    turbonnx_cpu::erf_fused_in_place(&mut x);
    x[0]
}

/// The per-element formula of each op (Neg and Abs had no ONNX op: their plain Rust
/// expression). Sigmoid, Exp, Erf and Tanh are the MLAS routines evaluated one lane at a
/// time (`turbonnx_cpu::*_f32`); how they compare with the forms they replaced is checked in
/// turbonnx-onnx's `tests/kernels_fast.rs`.
fn reference(op: UnaryOp) -> Box<dyn Fn(f32) -> f32> {
    match op {
        // ORT keeps NaN; `f32::max` alone would give 0.
        UnaryOp::Relu => Box::new(|v: f32| if v.is_nan() { v } else { v.max(0.0) }),
        UnaryOp::Sigmoid => Box::new(turbonnx_cpu::sigmoid_f32),
        UnaryOp::HardSigmoid { alpha, beta } => {
            Box::new(move |v: f32| (alpha * v + beta).clamp(0.0, 1.0))
        }
        UnaryOp::HardSwish => Box::new(|v: f32| v * (v * (1.0 / 6.0) + 0.5).clamp(0.0, 1.0)),
        UnaryOp::Clip { min, max } => Box::new(move |v| clamp(v, Some(min), Some(max))),
        UnaryOp::Sqrt => Box::new(f32::sqrt),
        UnaryOp::Exp => Box::new(turbonnx_cpu::exp_f32),
        UnaryOp::Neg => Box::new(|v: f32| -v),
        UnaryOp::Abs => Box::new(f32::abs),
        UnaryOp::Erf => Box::new(turbonnx_cpu::erf_f32),
        UnaryOp::ErfFused => Box::new(erf_fused_one),
        UnaryOp::Tanh => Box::new(turbonnx_cpu::tanh_f32),
        // The decomposed graphs, one op at a time.
        UnaryOp::Gelu {
            c,
            divide,
            half_first,
            fused_erf,
        } => Box::new(move |x: f32| {
            let d = if divide { x / c } else { x * c };
            let erf = if fused_erf {
                erf_fused_one(d)
            } else {
                turbonnx_cpu::erf_f32(d)
            };
            let t = erf + 1.0;
            if half_first {
                let h = x * 0.5;
                h * t
            } else {
                let p = x * t;
                p * 0.5
            }
        }),
        UnaryOp::QuickGelu => Box::new(|x: f32| x * turbonnx_cpu::sigmoid_f32(x)),
        other => panic!("no reference for {other:?}"),
    }
}

#[test]
fn fast_unary_is_bit_identical() {
    let base = values(10_000);
    // Tiled past the threading threshold, so the rayon split runs too.
    let xs: Vec<f32> = base.iter().cycle().take(80_000).copied().collect();
    let ops = [
        UnaryOp::Relu,
        UnaryOp::Sigmoid,
        UnaryOp::HardSigmoid {
            alpha: 0.2,
            beta: 0.5,
        },
        UnaryOp::HardSigmoid {
            alpha: 1.0 / 6.0,
            beta: 0.5,
        },
        UnaryOp::HardSwish,
        UnaryOp::Clip {
            min: -1.0,
            max: 6.0,
        },
        UnaryOp::Clip {
            min: f32::MIN,
            max: f32::MAX,
        },
        UnaryOp::Clip {
            min: f32::NEG_INFINITY,
            max: 0.0,
        },
        UnaryOp::Clip {
            min: f32::NAN,
            max: 1.0,
        },
        UnaryOp::Sqrt,
        UnaryOp::Exp,
        UnaryOp::Neg,
        UnaryOp::Abs,
        UnaryOp::Erf,
        UnaryOp::ErfFused,
        UnaryOp::Tanh,
        UnaryOp::Gelu {
            c: std::f32::consts::SQRT_2,
            divide: true,
            half_first: false,
            fused_erf: false,
        },
        UnaryOp::Gelu {
            c: std::f32::consts::SQRT_2,
            divide: true,
            half_first: false,
            fused_erf: true,
        },
        UnaryOp::Gelu {
            c: std::f32::consts::FRAC_1_SQRT_2,
            divide: false,
            half_first: true,
            fused_erf: true,
        },
        UnaryOp::Gelu {
            c: std::f32::consts::FRAC_1_SQRT_2,
            divide: false,
            half_first: true,
            fused_erf: false,
        },
        UnaryOp::Gelu {
            c: std::f32::consts::SQRT_2,
            divide: true,
            half_first: true,
            fused_erf: false,
        },
        UnaryOp::Gelu {
            c: std::f32::consts::FRAC_1_SQRT_2,
            divide: false,
            half_first: false,
            fused_erf: false,
        },
        UnaryOp::QuickGelu,
    ];
    for op in ops {
        let f = reference(op);
        let mut got = xs.clone();
        unary_f32_in_place(op, &mut got);
        for (i, (&x, &g)) in xs.iter().zip(&got).enumerate() {
            let want = f(x);
            assert_eq!(
                g.to_bits(),
                want.to_bits(),
                "{op:?} at {i}: x = {x:e} ({:#x}), got {g:e}, want {want:e}",
                x.to_bits()
            );
        }
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
}

#[test]
fn threads_do_not_change_bits() {
    // [1, 64, 128, 128] * [1, 64, 1, 1]: 1 Mi outputs, a per-channel scale.
    let (c, hw) = (64usize, 128 * 128);
    let x = values(c * hw);
    let scale: Vec<f32> = (0..c).map(|i| 0.37 + i as f32 * 0.113).collect();
    let bc = classify_broadcast(&[1, c, 128, 128], &[1, c, 1, 1], &[1, c, 128, 128])
        .expect("per-channel is a run pattern");

    let run = |threads: usize| {
        pool(threads).install(|| {
            let mut out = vec![0.0f32; c * hw];
            binary_f32(BinOp::Mul, &x, &scale, &bc, &mut out).unwrap();
            let mut in_place = x.clone();
            binary_f32_in_place(BinOp::Mul, &mut in_place, &scale, &bc, true).unwrap();
            let mut pow = vec![0.0f32; c * hw];
            binary_f32(BinOp::Pow, &x, &scale, &bc, &mut pow).unwrap();
            let mut sig = x.clone();
            unary_f32_in_place(UnaryOp::Sigmoid, &mut sig);
            [out, in_place, pow, sig]
        })
    };
    let one = run(1);
    let eight = run(8);
    for (k, (a, b)) in one.iter().zip(&eight).enumerate() {
        let a: Vec<u32> = a.iter().map(|v| v.to_bits()).collect();
        let b: Vec<u32> = b.iter().map(|v| v.to_bits()).collect();
        assert!(a == b, "result {k} differs between 1 and 8 threads");
    }
    // And both equal the plain per-channel loop.
    for (i, (&v, &g)) in x.iter().zip(&one[0]).enumerate() {
        assert_eq!(g.to_bits(), (v * scale[i / hw]).to_bits(), "Mul at {i}");
    }
}

/// Chunks that start mid-row: an inner run that divides neither chunk size (256 Ki for cheap
/// ops, 16 Ki for Pow), out of place and in place with the owned operand on the right, plus a
/// cheap unary op past its own split size. Each equals a plain index loop at 1, 3 and 8 threads.
#[test]
fn threads_split_mid_row() {
    // (a shape, b shape, out shape): a per-row vector over > 1 Mi outputs, and a per-channel
    // scale under non-square Pow over > 64 Ki.
    type Case = (&'static [usize], &'static [usize], &'static [usize], BinOp);
    let cases: [Case; 3] = [
        (&[3, 1000, 383], &[383], &[3, 1000, 383], BinOp::Sub),
        (&[3, 1000, 383], &[3, 1000, 1], &[3, 1000, 383], BinOp::Div),
        (
            &[1, 7, 100, 100],
            &[1, 7, 1, 1],
            &[1, 7, 100, 100],
            BinOp::Pow,
        ),
    ];
    let index = |shape: &[usize], out: &[usize], mut i: usize| {
        // The flat index of `shape` (right-aligned, size-1 axes broadcast) for output `i`.
        let (mut src, mut stride) = (0, 1);
        for k in (0..out.len()).rev() {
            let o = i % out[k];
            i /= out[k];
            let Some(j) = (k + shape.len()).checked_sub(out.len()) else {
                continue;
            };
            if shape[j] != 1 {
                src += o * stride;
            }
            stride *= shape[j];
        }
        src
    };
    let f = |op: BinOp, x: f32, y: f32| match op {
        BinOp::Sub => x - y,
        BinOp::Div => x / y,
        BinOp::Pow => f64::from(x).powf(f64::from(y)) as f32,
        _ => unreachable!(),
    };
    for (sa, sb, so, op) in cases {
        let n: usize = so.iter().product();
        let a = values(sa.iter().product());
        let b: Vec<f32> = (0..sb.iter().product::<usize>())
            .map(|i| 0.37 + i as f32 * 0.0113)
            .collect();
        let want: Vec<u32> = (0..n)
            .map(|i| f(op, a[index(sa, so, i)], b[index(sb, so, i)]).to_bits())
            .collect();
        let bc = classify_broadcast(sa, sb, so).expect("run pattern");
        // In place, the owned operand on the right: `b` broadcast to the output first.
        let b_full: Vec<f32> = (0..n).map(|i| b[index(sb, so, i)]).collect();
        let a_bc = classify_broadcast(so, sa, so).expect("run pattern");
        for threads in [1, 3, 8] {
            let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            let (out, rhs) = pool(threads).install(|| {
                let mut out = vec![0.0f32; n];
                binary_f32(op, &a, &b, &bc, &mut out).unwrap();
                let mut rhs = b_full.clone();
                binary_f32_in_place(op, &mut rhs, &a, &a_bc, false).unwrap();
                (out, rhs)
            });
            assert!(
                bits(&out) == want,
                "{op:?} {sa:?} x {sb:?} at {threads} threads"
            );
            assert!(
                bits(&rhs) == want,
                "{op:?} in place rhs at {threads} threads"
            );
        }
    }

    let x = values(1 << 20 | 5);
    let relu = |v: f32| if v.is_nan() { v } else { v.max(0.0) };
    let want: Vec<u32> = x.iter().map(|&v| relu(v).to_bits()).collect();
    for threads in [1, 8] {
        let mut got = x.clone();
        pool(threads).install(|| unary_f32_in_place(UnaryOp::Relu, &mut got));
        let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
        assert!(got == want, "Relu over 1 Mi at {threads} threads");
    }
}

#[test]
fn classify_finds_runs() {
    let t = true;
    let f = false;
    let runs = |outer, mid, inner, a_on, b_on| Broadcast::Runs {
        outer,
        mid,
        inner,
        a_on,
        b_on,
    };
    // Per-channel NCHW.
    assert_eq!(
        classify_broadcast(&[2, 3, 4, 5], &[1, 3, 1, 1], &[2, 3, 4, 5]),
        Some(runs(2, 3, 20, [t, t, t], [f, t, f]))
    );
    // Per-row bias over the last axis.
    assert_eq!(
        classify_broadcast(&[4, 145, 384], &[384], &[4, 145, 384]),
        Some(runs(1, 580, 384, [t, t, t], [t, f, t]))
    );
    // A size-1 axis inside both operands is skipped, so this is still one run.
    assert_eq!(
        classify_broadcast(&[2, 1, 4], &[2, 1, 4], &[2, 1, 4]),
        Some(Broadcast::Same)
    );
    assert_eq!(
        classify_broadcast(&[2, 3, 4], &[2, 1, 4], &[2, 3, 4]),
        Some(runs(2, 3, 4, [t, t, t], [t, f, t]))
    );
    // Outer product.
    assert_eq!(
        classify_broadcast(&[3, 1], &[1, 4], &[3, 4]),
        Some(runs(1, 3, 4, [t, t, f], [t, f, t]))
    );
    assert_eq!(
        classify_broadcast(&[], &[2, 3], &[2, 3]),
        Some(Broadcast::ScalarA)
    );
    assert_eq!(
        classify_broadcast(&[2, 3], &[1, 1], &[2, 3]),
        Some(Broadcast::ScalarB)
    );
    assert_eq!(classify_broadcast(&[], &[], &[]), Some(Broadcast::Same));
    // Zero-size output.
    assert_eq!(
        classify_broadcast(&[0, 3], &[3], &[0, 3]),
        Some(runs(1, 0, 3, [t, t, t], [t, f, t]))
    );
    // Not a broadcast of `out`.
    assert_eq!(classify_broadcast(&[2, 3], &[4], &[2, 3]), None);
    assert_eq!(classify_broadcast(&[2, 3], &[2, 3, 1], &[2, 3]), None);
    // Four runs.
    assert_eq!(
        classify_broadcast(&[2, 3, 4, 5], &[2, 1, 4, 1], &[2, 3, 4, 5]),
        None
    );
}

/// Each fused activation is the standalone op's own expression, bit for bit; LeakyRelu,
/// which has no `UnaryOp`, is ONNX's `x < 0 ? alpha * x : x`.
#[test]
fn epilogue_matches_the_standalone_ops() {
    use turbonnx_cpu::Epilogue;
    let x = values(4096);
    let cases = [
        (Epilogue::Relu, Some(UnaryOp::Relu)),
        (Epilogue::Sigmoid, Some(UnaryOp::Sigmoid)),
        (Epilogue::HardSwish, Some(UnaryOp::HardSwish)),
        (
            Epilogue::HardSigmoid(0.3, 0.4),
            Some(UnaryOp::HardSigmoid {
                alpha: 0.3,
                beta: 0.4,
            }),
        ),
        (
            Epilogue::Clip(-1.5, 2.0),
            Some(UnaryOp::Clip {
                min: -1.5,
                max: 2.0,
            }),
        ),
        (Epilogue::None, None),
        (Epilogue::LeakyRelu(0.1), None),
    ];
    for (epi, op) in cases {
        let mut got = x.clone();
        epi.apply(&mut got, 0);
        let mut want = x.clone();
        match (&epi, op) {
            (_, Some(op)) => unary_f32_in_place(op, &mut want),
            (&Epilogue::LeakyRelu(a), None) => want
                .iter_mut()
                .for_each(|v| *v = if *v < 0.0 { a * *v } else { *v }),
            _ => {}
        }
        let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&got), bits(&want), "{epi:?}");
    }
}

/// `apply_rows` is `act(y + bias[row] + z)` per element, in that order, bit for bit the
/// separate Add, Add and activation, at 1 and 4 threads. Rows of 1000 do not line up with
/// the rayon chunks, so chunks start mid-row.
#[test]
fn apply_rows_matches_separate_adds_at_any_thread_count() {
    use turbonnx_cpu::Epilogue;
    let (rows, row_len) = (1300usize, 1000usize);
    let y = values(rows * row_len);
    let z: Vec<f32> = y.iter().rev().copied().collect();
    let bias: Vec<f32> = (0..rows).map(|r| r as f32 * 0.37 - 200.0).collect();
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();
    for epi in [Epilogue::Relu, Epilogue::Sigmoid, Epilogue::None] {
        for (b, zz) in [
            (Some(&bias[..]), Some(&z[..])),
            (None, Some(&z[..])),
            (Some(&bias[..]), None),
        ] {
            let mut want = y.clone();
            for (j, v) in want.iter_mut().enumerate() {
                if let Some(b) = b {
                    *v += b[j / row_len];
                }
                if let Some(z) = zz {
                    *v += z[j];
                }
            }
            epi.apply(&mut want, 0);
            for threads in [1, 4] {
                let mut got = y.clone();
                pool(threads).install(|| epi.apply_rows(&mut got, row_len, b, zz).unwrap());
                assert_eq!(bits(&got), bits(&want), "{epi:?} at {threads} threads");
            }
        }
    }
}

/// PRelu's and Swish's epilogues give the standalone ops' bits: PRelu (`BinOp::PRelu`, the
/// slope broadcast per channel) and Sigmoid then `Mul(x, sigmoid)`, NaN, infinities and both
/// zeros included, through `apply` and `apply_rows`.
#[test]
fn prelu_and_swish_epilogues_match_the_standalone_ops() {
    use turbonnx_cpu::Epilogue;
    let (channels, len) = (16, 256);
    let x = values(channels * len);
    let slope: Vec<f32> = values(channels)[..channels]
        .iter()
        .map(|v| v * 0.5)
        .collect();
    let bits = |v: &[f32]| v.iter().map(|f| f.to_bits()).collect::<Vec<_>>();

    let mut want = vec![0.0; x.len()];
    let bc = Broadcast::Runs {
        outer: 1,
        mid: channels,
        inner: len,
        a_on: [true, true, true],
        b_on: [false, true, false],
    };
    binary_f32(BinOp::PRelu, &x, &slope, &bc, &mut want).unwrap();
    let prelu = Epilogue::PRelu(slope.clone().into());
    let mut got = x.clone();
    for (c, row) in got.chunks_mut(len).enumerate() {
        prelu.apply(row, c);
    }
    assert_eq!(bits(&got), bits(&want), "PRelu apply");
    let mut got = x.clone();
    prelu.apply_rows(&mut got, len, None, None).unwrap();
    assert_eq!(bits(&got), bits(&want), "PRelu apply_rows");

    let mut sig = x.clone();
    unary_f32_in_place(UnaryOp::Sigmoid, &mut sig);
    binary_f32(BinOp::Mul, &x, &sig, &Broadcast::Same, &mut want).unwrap();
    let mut got = x.clone();
    Epilogue::Swish.apply(&mut got, 3);
    assert_eq!(bits(&got), bits(&want), "Swish apply");
    let mut got = x.clone();
    Epilogue::Swish
        .apply_rows(&mut got, len, None, None)
        .unwrap();
    assert_eq!(bits(&got), bits(&want), "Swish apply_rows");

    // Too few slopes is `Err`, never a panic.
    let mut got = x.clone();
    let short = Epilogue::PRelu(slope[..channels - 1].to_vec().into());
    assert!(short.apply_rows(&mut got, len, None, None).is_err());
    // `apply` past the last slope leaves the values as they are, never a panic.
    let mut got = x.clone();
    short.apply(&mut got, channels - 1);
    assert_eq!(bits(&got), bits(&x), "short PRelu apply");
}
