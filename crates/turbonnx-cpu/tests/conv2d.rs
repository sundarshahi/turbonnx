//! The direct depthwise conv and 2-D pools: against a naive reference, the
//! NEON columns against the scalar ones bit for bit, and the thread count
//! never changing a bit.

use turbonnx_cpu::{Conv2dGeom, Epilogue, avg_pool2d_f32, depthwise_conv2d_f32, max_pool2d_f32};

/// Deterministic values in [-1, 1).
fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 8) as f32 / (1u32 << 23) as f32 - 1.0
        })
        .collect()
}

/// `[n, c, h, w]` with a `k`x`k` window, stride `s`, dilation `d` and pads
/// `p` on every side.
#[allow(clippy::too_many_arguments)]
fn geom(
    n: usize,
    c: usize,
    h: usize,
    w: usize,
    k: usize,
    s: usize,
    d: usize,
    p: usize,
) -> Conv2dGeom {
    let out = |i: usize| (i + 2 * p - (d * (k - 1) + 1)) / s + 1;
    Conv2dGeom {
        n,
        c,
        h,
        w,
        kh: k,
        kw: k,
        sh: s,
        sw: s,
        dh: d,
        dw: d,
        pad_top: p as isize,
        pad_left: p as isize,
        oh: out(h),
        ow: out(w),
    }
}

/// The input coordinate of output `o`'s tap `k`, when in bounds.
fn coord(o: usize, s: usize, k: usize, d: usize, pad: isize, len: usize) -> Option<usize> {
    let i = (o * s + k * d) as isize - pad;
    (0..len as isize).contains(&i).then_some(i as usize)
}

/// Visits each in-bounds `(x index, tap index)` of output `(plane, oy, ox)`
/// in row-major tap order.
fn window(g: &Conv2dGeom, plane: usize, oy: usize, ox: usize, mut f: impl FnMut(usize, usize)) {
    for ky in 0..g.kh {
        let Some(iy) = coord(oy, g.sh, ky, g.dh, g.pad_top, g.h) else {
            continue;
        };
        for kx in 0..g.kw {
            if let Some(ix) = coord(ox, g.sw, kx, g.dw, g.pad_left, g.w) {
                f((plane * g.h + iy) * g.w + ix, ky * g.kw + kx);
            }
        }
    }
}

/// Naive depthwise conv in f64, then the same epilogue the im2col path runs.
fn reference(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: Epilogue,
) -> Vec<f32> {
    let mut y = Vec::with_capacity(g.n * g.c * g.oh * g.ow);
    for p in 0..g.n * g.c {
        let wc = &w[(p % g.c) * g.kh * g.kw..];
        for oy in 0..g.oh {
            for ox in 0..g.ow {
                let mut acc = 0.0f64;
                window(g, p, oy, ox, |i, t| {
                    acc += f64::from(x[i]) * f64::from(wc[t])
                });
                y.push(acc as f32);
            }
        }
    }
    let rows = g.oh * g.ow;
    for (p, plane) in y.chunks_mut(rows.max(1)).enumerate() {
        let bias = b.map(|b| std::slice::from_ref(&b[p % g.c]));
        let zp = z.map(|z| &z[p * rows..(p + 1) * rows]);
        ep.apply_rows(plane, rows, bias, zp).unwrap();
    }
    y
}

fn assert_close(label: &str, got: &[f32], want: &[f32], rtol: f32, atol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let ok = (g.is_nan() && w.is_nan()) || (g - w).abs() <= atol + rtol * w.abs();
        assert!(ok, "{label}: index {i}: got {g}, want {w}");
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|f| f.to_bits()).collect()
}

const EPILOGUES: [Epilogue; 7] = [
    Epilogue::None,
    Epilogue::Relu,
    Epilogue::Clip(-0.25, 0.5),
    Epilogue::HardSigmoid(0.2, 0.5),
    Epilogue::HardSwish,
    Epilogue::Sigmoid,
    Epilogue::LeakyRelu(0.1),
];

fn run_dw(
    x: &[f32],
    w: &[f32],
    b: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: Epilogue,
) -> Vec<f32> {
    let mut y = vec![f32::NAN; g.n * g.c * g.oh * g.ow];
    depthwise_conv2d_f32(x, w, b, z, g, ep, &mut y).unwrap();
    y
}

#[test]
fn depthwise_matches_reference() {
    let mut seed = 0;
    for &(k, s, d, p) in &[
        (1, 1, 1, 0),
        (3, 1, 1, 1),
        (3, 2, 1, 1),
        (3, 1, 2, 2),
        (5, 1, 1, 2),
        (5, 2, 2, 3),
        (9, 1, 1, 4),
        (9, 2, 1, 0),
    ] {
        for &(h, wd) in &[(1, 1), (7, 7), (9, 70), (33, 33)] {
            for ep in EPILOGUES {
                for with_z in [false, true] {
                    if (h + 2 * p) < d * (k - 1) + 1 || (wd + 2 * p) < d * (k - 1) + 1 {
                        continue;
                    }
                    seed += 1;
                    let g = geom(2, 3, h, wd, k, s, d, p);
                    let x = noise(g.n * g.c * h * wd, seed);
                    let w = noise(g.c * k * k, seed + 1000);
                    let b = noise(g.c, seed + 2000);
                    let z = noise(g.n * g.c * g.oh * g.ow, seed + 3000);
                    let z = with_z.then_some(z.as_slice());
                    let got = run_dw(&x, &w, Some(&b), z, &g, ep);
                    let want = reference(&x, &w, Some(&b), z, &g, ep);
                    let label = format!("k{k} s{s} d{d} p{p} {h}x{wd} {ep:?} z={with_z}");
                    assert_close(&label, &got, &want, 1e-5, 1e-6);
                }
            }
        }
    }
}

/// Output columns `r, r + 3, r + 6, ...` alone: the same geometry at three
/// times the column stride, the left pad moved so they read the same inputs.
/// A column stride above 2 never reaches the NEON path.
fn every_third(g: &Conv2dGeom, r: usize) -> Conv2dGeom {
    Conv2dGeom {
        sw: 3 * g.sw,
        ow: (g.ow - r).div_ceil(3),
        pad_left: g.pad_left - (r * g.sw) as isize,
        ..*g
    }
}

fn columns(y: &[f32], g: &Conv2dGeom, r: usize) -> Vec<f32> {
    y.chunks(g.ow)
        .flat_map(|row| row.iter().skip(r).step_by(3).copied())
        .collect()
}

/// Values with NaNs (two payloads), infinities and both zeros mixed in.
fn awkward(n: usize, seed: u32) -> Vec<f32> {
    let specials = [
        f32::NAN,
        f32::from_bits(0xffc0_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
    ];
    noise(n, seed)
        .into_iter()
        .enumerate()
        .map(|(i, v)| if i % 13 == 5 { specials[i / 13 % 6] } else { v })
        .collect()
}

#[test]
fn simd_and_scalar_columns_agree() {
    let mut nans = 0;
    for &(k, s, d, p) in &[
        (3, 1, 1, 1),
        (5, 1, 1, 2),
        (9, 1, 1, 4),
        (3, 2, 1, 1),
        (5, 2, 2, 2),
        (2, 2, 1, 0),
        (2, 1, 1, 0),
    ] {
        // Widths whose output rows end in partial vectors of 1 to 3 lanes.
        for wd in [90, 13, 14, 15, 16] {
            if wd + 2 * p < d * (k - 1) + 1 {
                continue;
            }
            let g = geom(1, 2, 6, wd, k, s, d, p);
            let x = noise(g.n * g.c * g.h * g.w, 7);
            let xa = awkward(x.len(), 8);
            let w = noise(g.c * k * k, 9);
            let b = noise(g.c, 10);
            // NaN reaches the Relu (which keeps it) on both paths.
            let dw = run_dw(&xa, &w, Some(&b), None, &g, Epilogue::Relu);
            nans += dw.iter().filter(|v| v.is_nan()).count();
            let mut mp = vec![0.0; dw.len()];
            max_pool2d_f32(&xa, &g, &mut mp).unwrap();
            let mut ap = vec![0.0; dw.len()];
            avg_pool2d_f32(&x, &g, false, &mut ap).unwrap();
            for r in 0..3.min(g.ow) {
                let g3 = every_third(&g, r);
                let label = format!("k{k} s{s} d{d} p{p} w{wd} columns {r}+3i");
                let one = run_dw(&xa, &w, Some(&b), None, &g3, Epilogue::Relu);
                assert_eq!(bits(&one), bits(&columns(&dw, &g, r)), "depthwise {label}");
                let mut one = vec![0.0; g3.n * g3.c * g3.oh * g3.ow];
                max_pool2d_f32(&xa, &g3, &mut one).unwrap();
                assert_eq!(bits(&one), bits(&columns(&mp, &g, r)), "max {label}");
                avg_pool2d_f32(&x, &g3, false, &mut one).unwrap();
                assert_eq!(bits(&one), bits(&columns(&ap, &g, r)), "avg {label}");
            }
        }
    }
    assert!(nans > 100, "only {nans} NaN outputs reached the Relu");
}

/// Split by whole planes (many planes) and by bands of rows whose size
/// depends on the thread count (two tall planes).
#[test]
fn threads_do_not_change_bits() {
    for g in [
        geom(2, 64, 40, 41, 5, 1, 1, 2),
        geom(1, 2, 200, 203, 5, 1, 1, 2),
    ] {
        threads_case(&g);
    }
}

fn threads_case(g: &Conv2dGeom) {
    let g = *g;
    let x = awkward(g.n * g.c * g.h * g.w, 11);
    let w = noise(g.c * 25, 12);
    let b = noise(g.c, 13);
    let z = noise(g.n * g.c * g.oh * g.ow, 14);
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let dw = run_dw(&x, &w, Some(&b), Some(&z), &g, Epilogue::Sigmoid);
            let mut mp = vec![0.0; dw.len()];
            max_pool2d_f32(&x, &g, &mut mp).unwrap();
            let mut ap = vec![0.0; dw.len()];
            avg_pool2d_f32(&x, &g, true, &mut ap).unwrap();
            [bits(&dw), bits(&mp), bits(&ap)]
        })
    };
    let one = run(1);
    assert_eq!(one, run(8), "1 vs 8 threads");
    assert_eq!(one, run(3), "1 vs 3 threads");
}

/// Max and average against a naive walk of the general pool's rules.
#[test]
fn pools_match_reference() {
    for &(k, s, d, p) in &[
        (2, 2, 1, 0),
        (3, 1, 1, 1),
        (3, 2, 2, 1),
        (5, 1, 1, 2),
        (13, 1, 1, 6),
    ] {
        for &(h, wd) in &[(1, 1), (7, 7), (8, 6), (9, 70)] {
            if (h + 2 * p) < d * (k - 1) + 1 || (wd + 2 * p) < d * (k - 1) + 1 {
                continue;
            }
            let g = geom(1, 3, h, wd, k, s, d, p);
            let x = awkward(g.n * g.c * h * wd, (k * 100 + h) as u32);
            let mut mp = vec![-7.0; g.n * g.c * g.oh * g.ow];
            max_pool2d_f32(&x, &g, &mut mp).unwrap();
            for include_pad in [false, true] {
                let mut ap = vec![0.0; mp.len()];
                avg_pool2d_f32(&x, &g, include_pad, &mut ap).unwrap();
                let mut i = 0;
                for pl in 0..g.n * g.c {
                    for oy in 0..g.oh {
                        for ox in 0..g.ow {
                            let (mut mx, mut sum, mut cnt, mut nan) =
                                (f32::NEG_INFINITY, 0.0f32, 0, false);
                            window(&g, pl, oy, ox, |j, _| {
                                nan |= x[j].is_nan();
                                if x[j] > mx || (x[j] == mx && mx == 0.0 && mx.is_sign_negative()) {
                                    mx = x[j];
                                }
                                sum += x[j];
                                cnt += 1;
                            });
                            let label = format!("k{k} s{s} d{d} p{p} {h}x{wd} at {i}");
                            let want_max = match (cnt, nan) {
                                (0, _) => f32::MIN,
                                (_, true) => f32::NAN,
                                _ => mx,
                            };
                            assert_eq!(mp[i].to_bits(), want_max.to_bits(), "max {label}");
                            let div = if include_pad {
                                (k * k) as f32
                            } else {
                                cnt as f32
                            };
                            let want_avg = if cnt == 0 { 0.0f32 } else { sum / div };
                            // A NaN sum's payload depends on which operand
                            // the compiler puts first; any NaN will do.
                            let same = ap[i].to_bits() == want_avg.to_bits()
                                || (ap[i].is_nan() && want_avg.is_nan());
                            assert!(
                                same,
                                "avg {label} pad={include_pad}: {} vs {want_avg}",
                                ap[i]
                            );
                            i += 1;
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn empty_batch_is_a_no_op() {
    let g = Conv2dGeom {
        n: 0,
        ..geom(1, 4, 5, 5, 3, 1, 1, 1)
    };
    let mut y: Vec<f32> = Vec::new();
    depthwise_conv2d_f32(&[], &noise(36, 1), None, None, &g, Epilogue::Relu, &mut y).unwrap();
    max_pool2d_f32(&[], &g, &mut y).unwrap();
    avg_pool2d_f32(&[], &g, true, &mut y).unwrap();
    assert!(y.is_empty());
}

/// A stride far past the input gives one output column from a padded plane
/// the size of the input, not of the stride.
#[test]
fn huge_stride_runs_in_input_sized_memory() {
    for (sh, sw, h, w) in [(1, 1usize << 50, 6, 1), (1usize << 50, 2, 1, 7)] {
        let g = Conv2dGeom {
            sh,
            sw,
            ..geom(1, 3, h, w, 1, 1, 1, 0)
        };
        let g = Conv2dGeom {
            oh: (h - 1) / sh + 1,
            ow: (w - 1) / sw + 1,
            ..g
        };
        let (rows, cols) = g.padded_plane().expect("small plane");
        assert!(rows * cols <= h * (w + 8), "{rows}x{cols} for {g:?}");
        let (x, wt, plane) = (noise(3 * h * w, 1), noise(3, 2), g.oh * g.ow);
        // Each output's one tap.
        let picked: Vec<f32> = (0..3 * plane)
            .map(|i| {
                let (c, oy, ox) = (i / plane, i % plane / g.ow, i % g.ow);
                x[c * h * w + oy * sh * w + ox * sw]
            })
            .collect();
        let mut y = vec![0.0; 3 * plane];
        depthwise_conv2d_f32(&x, &wt, None, None, &g, Epilogue::None, &mut y).unwrap();
        let want: Vec<f32> = picked
            .iter()
            .zip(0..)
            .map(|(v, i)| v * wt[i / plane])
            .collect();
        assert_eq!(y, want, "depthwise {g:?}");
        max_pool2d_f32(&x, &g, &mut y).unwrap();
        assert_eq!(y, picked, "max {g:?}");
        avg_pool2d_f32(&x, &g, true, &mut y).unwrap();
        assert_eq!(y, picked, "avg {g:?}");
    }
}

/// A geometry whose padded plane overflows `usize`, or lengths that do not
/// match it, are refused with `Err` before any kernel reads.
#[test]
fn overflowing_geometry_or_wrong_lengths_are_err() {
    let g = Conv2dGeom {
        kh: 2,
        kw: 2,
        dh: (1 << 32) - 1,
        dw: (1 << 32) - 4,
        ..geom(1, 1, 1, 1, 1, 1, 1, 0)
    };
    assert_eq!(g.padded_plane(), None);
    let mut y = [0.0];
    assert!(
        depthwise_conv2d_f32(&[1.0], &[1.0; 4], None, None, &g, Epilogue::None, &mut y).is_err()
    );
    assert!(max_pool2d_f32(&[1.0], &g, &mut y).is_err());
    assert!(avg_pool2d_f32(&[1.0], &g, false, &mut y).is_err());
    // A sound geometry with a short x, a short w, a bias or z of the wrong length.
    let g = geom(1, 2, 3, 3, 3, 1, 1, 1);
    let (x, w, mut y) = (noise(18, 1), noise(18, 2), vec![0.0; 18]);
    assert!(max_pool2d_f32(&x[1..], &g, &mut y).is_err());
    assert!(avg_pool2d_f32(&x, &g, true, &mut y[1..]).is_err());
    let dw = |w: &[f32], b: Option<&[f32]>, z: Option<&[f32]>, y: &mut [f32]| {
        depthwise_conv2d_f32(&x, w, b, z, &g, Epilogue::None, y)
    };
    assert!(dw(&w[1..], None, None, &mut y).is_err());
    assert!(dw(&w, Some(&[1.0]), None, &mut y).is_err());
    assert!(dw(&w, None, Some(&x[1..]), &mut y).is_err());
    assert!(dw(&w, Some(&[1.0, 2.0]), Some(&x), &mut y).is_ok());
}

/// A kernel area `kh * kw` past `usize` with an empty output (`c = 0`, so
/// every length matches and only the area check can refuse it). Each entry
/// point has its own test below, so each is seen to fail without the check:
/// debug used to panic on the multiply and release to wrap to `Ok`.
#[cfg(target_pointer_width = "64")]
fn area_overflow() -> Conv2dGeom {
    Conv2dGeom {
        c: 0,
        kh: 1 << 33,
        kw: 1 << 33,
        oh: 0,
        ..geom(1, 1, 1, 1, 1, 1, 1, 0)
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn depthwise_kernel_area_overflow_is_err() {
    let g = area_overflow();
    assert!(depthwise_conv2d_f32(&[], &[], None, None, &g, Epilogue::None, &mut []).is_err());
}

#[cfg(target_pointer_width = "64")]
#[test]
fn max_pool_kernel_area_overflow_is_err() {
    assert!(max_pool2d_f32(&[], &area_overflow(), &mut []).is_err());
}

#[cfg(target_pointer_width = "64")]
#[test]
fn avg_pool_kernel_area_overflow_is_err() {
    assert!(avg_pool2d_f32(&[], &area_overflow(), true, &mut []).is_err());
}

/// Windows wholly right of the input (stride 4 over one column): the max
/// read in place never slices past the input, and every kernel gives the
/// empty window's fill.
#[test]
fn windows_past_the_input_give_the_fill() {
    let g = Conv2dGeom {
        sw: 4,
        ow: 2,
        ..geom(1, 1, 1, 1, 1, 1, 1, 0)
    };
    let mut y = [7.0; 2];
    max_pool2d_f32(&[1.0], &g, &mut y).unwrap();
    assert_eq!(y, [1.0, f32::MIN]);
    avg_pool2d_f32(&[1.0], &g, false, &mut y).unwrap();
    assert_eq!(y, [1.0, 0.0]);
    depthwise_conv2d_f32(&[1.0], &[2.0], None, None, &g, Epilogue::None, &mut y).unwrap();
    assert_eq!(y, [2.0, 0.0]);
}
