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

/// turbonnx-onnx's `erf_scalar` at c2cd3ca, verbatim.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn erf_scalar(value: f32) -> f32 {
    const SPLIT_BOUNDARY: f32 = 0.921875;
    const UPPER_ABS_RANGE: f32 = 3.925;
    const SMALL_P: [f32; 6] = [
        -5.99104969e-4,
        4.99339588e-3,
        -2.67667342e-2,
        1.12818025e-1,
        -3.76124859e-1,
        1.28379151e-1,
    ];
    const BIG_P: [f32; 7] = [
        1.72948930e-5,
        -3.83208680e-4,
        3.88393435e-3,
        -2.42545605e-2,
        1.06777847e-1,
        6.34846687e-1,
        1.28717512e-1,
    ];
    const EXP_LOWER_RANGE: f32 = -88.3762626647949;
    const EXP_LOG2_RECIPROCAL: f32 = 1.44269504088896341;
    const EXP_C: f32 = 1.25829120e7;
    const EXP_LOG2_HI: f32 = -6.93145752e-1;
    const EXP_LOG2_LO: f32 = -1.42860677e-6;
    const EXP_P: [f32; 7] = [
        1.38319808e-3,
        8.37550033e-3,
        4.16689515e-2,
        1.66664466e-1,
        4.99999851e-1,
        1.0,
        1.0,
    ];

    let abs_value = value.abs();
    if abs_value > SPLIT_BOUNDARY {
        let abs_value = UPPER_ABS_RANGE.min(abs_value);
        let mut r_big = BIG_P[0];
        for &p in &BIG_P[1..] {
            r_big = r_big * abs_value + p;
        }
        r_big = r_big * abs_value + abs_value;

        let r_big = (-r_big).max(EXP_LOWER_RANGE);
        let r = EXP_LOG2_RECIPROCAL * r_big + EXP_C;
        let r = r - EXP_C;
        let fx = r * EXP_LOG2_HI + r_big;
        let fx = r * EXP_LOG2_LO + fx;

        let mut y = EXP_P[0];
        for &p in &EXP_P[1..] {
            y = y * fx + p;
        }

        let result = 1.0 - y * 2f32.powi(r as i32);
        if value <= -0.0 { -result } else { result }
    } else {
        let square = abs_value * abs_value;
        let mut r = SMALL_P[0];
        for &p in &SMALL_P[1..] {
            r = r * square + p;
        }
        r * value + value
    }
}

/// The per-element formula each op had at c2cd3ca (Neg, Abs and Tanh had no ONNX op: their
/// plain Rust expression).
fn reference(op: UnaryOp) -> Box<dyn Fn(f32) -> f32> {
    match op {
        UnaryOp::Relu => Box::new(|v: f32| v.max(0.0)),
        UnaryOp::Sigmoid => Box::new(|v: f32| 1.0 / (1.0 + (-v).exp())),
        UnaryOp::HardSigmoid { alpha, beta } => {
            Box::new(move |v: f32| (alpha * v + beta).clamp(0.0, 1.0))
        }
        UnaryOp::HardSwish => Box::new(|v: f32| v * (v / 6.0 + 0.5).clamp(0.0, 1.0)),
        UnaryOp::Clip { min, max } => Box::new(move |v| clamp(v, Some(min), Some(max))),
        UnaryOp::Sqrt => Box::new(f32::sqrt),
        UnaryOp::Exp => Box::new(f32::exp),
        UnaryOp::Neg => Box::new(|v: f32| -v),
        UnaryOp::Abs => Box::new(f32::abs),
        UnaryOp::Erf => Box::new(erf_scalar),
        UnaryOp::Tanh => Box::new(f32::tanh),
        // The decomposed graphs, one op at a time.
        UnaryOp::Gelu {
            c,
            divide,
            half_first,
        } => Box::new(move |x: f32| {
            let d = if divide { x / c } else { x * c };
            let t = erf_scalar(d) + 1.0;
            if half_first {
                let h = x * 0.5;
                h * t
            } else {
                let p = x * t;
                p * 0.5
            }
        }),
        UnaryOp::QuickGelu => Box::new(|x: f32| {
            let s = 1.0 / (1.0 + (-x).exp());
            x * s
        }),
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
        UnaryOp::Tanh,
        UnaryOp::Gelu {
            c: std::f32::consts::SQRT_2,
            divide: true,
            half_first: false,
        },
        UnaryOp::Gelu {
            c: std::f32::consts::FRAC_1_SQRT_2,
            divide: false,
            half_first: true,
        },
        UnaryOp::Gelu {
            c: std::f32::consts::SQRT_2,
            divide: true,
            half_first: true,
        },
        UnaryOp::Gelu {
            c: std::f32::consts::FRAC_1_SQRT_2,
            divide: false,
            half_first: false,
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
            binary_f32(BinOp::Mul, &x, &scale, &bc, &mut out);
            let mut in_place = x.clone();
            binary_f32_in_place(BinOp::Mul, &mut in_place, &scale, &bc, true);
            let mut pow = vec![0.0f32; c * hw];
            binary_f32(BinOp::Pow, &x, &scale, &bc, &mut pow);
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
        epi.apply(&mut got);
        let mut want = x.clone();
        match (epi, op) {
            (_, Some(op)) => unary_f32_in_place(op, &mut want),
            (Epilogue::LeakyRelu(a), None) => want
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
            epi.apply(&mut want);
            for threads in [1, 4] {
                let mut got = y.clone();
                pool(threads).install(|| epi.apply_rows(&mut got, row_len, b, zz));
                assert_eq!(bits(&got), bits(&want), "{epi:?} at {threads} threads");
            }
        }
    }
}
