//! The direct depthwise conv and 2-D pools: against a naive reference, the
//! NEON columns against the scalar ones bit for bit, and the thread count
//! never changing a bit.

use turbonnx_cpu::{
    Conv2dGeom, Epilogue, MatA, MatB, Sgemm, WinogradFilters, WinogradWeights, avg_pool2d_f32,
    depthwise_conv2d_f32, max_pool2d_f32, winograd_3x3_f32, winograd_applies, winograd_pack,
    winograd_working_set,
};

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
    ep: &Epilogue,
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
    ep: &Epilogue,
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
        // 300 x 40 (a padded plane past L1) pads its planes in several bands of rows.
        for &(h, wd) in &[(1, 1), (7, 7), (9, 70), (33, 33), (300, 40)] {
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
                    let got = run_dw(&x, &w, Some(&b), z, &g, &ep);
                    let want = reference(&x, &w, Some(&b), z, &g, &ep);
                    let label = format!("k{k} s{s} d{d} p{p} {h}x{wd} {ep:?} z={with_z}");
                    // An f32 sum of 81 taps can cancel to a few 1e-3 and keep 1e-6 of error.
                    let atol = 1e-6 * (k * k).div_ceil(9) as f32;
                    assert_close(&label, &got, &want, 1e-5, atol);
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
            let dw = run_dw(&xa, &w, Some(&b), None, &g, &Epilogue::Relu);
            nans += dw.iter().filter(|v| v.is_nan()).count();
            let mut mp = vec![0.0; dw.len()];
            max_pool2d_f32(&xa, &g, &mut mp).unwrap();
            let mut ap = vec![0.0; dw.len()];
            avg_pool2d_f32(&x, &g, false, &mut ap).unwrap();
            for r in 0..3.min(g.ow) {
                let g3 = every_third(&g, r);
                let label = format!("k{k} s{s} d{d} p{p} w{wd} columns {r}+3i");
                let one = run_dw(&xa, &w, Some(&b), None, &g3, &Epilogue::Relu);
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
            let dw = run_dw(&x, &w, Some(&b), Some(&z), &g, &Epilogue::Sigmoid);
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
    depthwise_conv2d_f32(&[], &noise(36, 1), None, None, &g, &Epilogue::Relu, &mut y).unwrap();
    max_pool2d_f32(&[], &g, &mut y).unwrap();
    avg_pool2d_f32(&[], &g, true, &mut y).unwrap();
    assert!(y.is_empty());
}

/// A stride far past the input gives one output column from a padded plane
/// the size of the input, not of the stride.
#[test]
fn huge_stride_runs_in_input_sized_memory() {
    // 2^54 rows by one output column: 2048-output chunks times the row stride wrap `usize`.
    for (sh, sw, h, w) in [
        (1, 1usize << 50, 6, 1),
        (1usize << 50, 2, 1, 7),
        (1usize << 54, 1, 1, 1),
    ] {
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
        depthwise_conv2d_f32(&x, &wt, None, None, &g, &Epilogue::None, &mut y).unwrap();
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
        depthwise_conv2d_f32(&[1.0], &[1.0; 4], None, None, &g, &Epilogue::None, &mut y).is_err()
    );
    assert!(max_pool2d_f32(&[1.0], &g, &mut y).is_err());
    assert!(avg_pool2d_f32(&[1.0], &g, false, &mut y).is_err());
    // A sound geometry with a short x, a short w, a bias or z of the wrong length.
    let g = geom(1, 2, 3, 3, 3, 1, 1, 1);
    let (x, w, mut y) = (noise(18, 1), noise(18, 2), vec![0.0; 18]);
    assert!(max_pool2d_f32(&x[1..], &g, &mut y).is_err());
    assert!(avg_pool2d_f32(&x, &g, true, &mut y[1..]).is_err());
    let dw = |w: &[f32], b: Option<&[f32]>, z: Option<&[f32]>, y: &mut [f32]| {
        depthwise_conv2d_f32(&x, w, b, z, &g, &Epilogue::None, y)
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
    assert!(depthwise_conv2d_f32(&[], &[], None, None, &g, &Epilogue::None, &mut []).is_err());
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
    depthwise_conv2d_f32(&[1.0], &[2.0], None, None, &g, &Epilogue::None, &mut y).unwrap();
    assert_eq!(y, [2.0, 0.0]);
}

/// `isa::override_level` is process-wide and libtest runs these tests in parallel: every test
/// here that sets the level holds this.
static LEVEL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Runs `f` at each level this CPU has, holding `LEVEL`, then returns to the environment's level.
fn at_levels(mut f: impl FnMut(turbonnx_cpu::isa::Level)) {
    use turbonnx_cpu::isa;
    let _held = LEVEL.lock().unwrap_or_else(|e| e.into_inner());
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            turbonnx_cpu::isa::override_level(None);
        }
    }
    let _reset = Reset;
    for level in isa::levels_available() {
        isa::override_level(Some(level));
        f(level);
    }
}

/// A dense 3x3, stride-1 conv's geometry: `[n, c, h, w]`, pads top, left, bottom, right.
fn dense3(n: usize, c: usize, h: usize, w: usize, (pt, pl, pb, pr): Pads) -> Conv2dGeom {
    Conv2dGeom {
        n,
        c,
        h,
        w,
        kh: 3,
        kw: 3,
        sh: 1,
        sw: 1,
        dh: 1,
        dw: 1,
        pad_top: pt as isize,
        pad_left: pl as isize,
        oh: h + pt + pb - 2,
        ow: w + pl + pr - 2,
    }
}

type Pads = (usize, usize, usize, usize);

/// The im2col + Sgemm conv (turbonnx-onnx's general path) of `g` with `m` outputs, then `ep`
/// over its rows as `Epilogue::apply_rows`.
#[allow(clippy::too_many_arguments)]
fn im2col_conv(
    x: &[f32],
    w: &[f32],
    m: usize,
    b: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: &Epilogue,
) -> Vec<f32> {
    let (k, cols) = (g.c * g.kh * g.kw, g.oh * g.ow);
    let mut y = vec![0.0f32; g.n * m * cols];
    for img in 0..g.n {
        let mut col = vec![0.0f32; k * cols];
        for c in 0..g.c {
            for ky in 0..g.kh {
                for kx in 0..g.kw {
                    let r = (c * g.kh + ky) * g.kw + kx;
                    for oy in 0..g.oh {
                        for ox in 0..g.ow {
                            let iy = (oy * g.sh + ky * g.dh) as isize - g.pad_top;
                            let ix = (ox * g.sw + kx * g.dw) as isize - g.pad_left;
                            if (0..g.h as isize).contains(&iy) && (0..g.w as isize).contains(&ix) {
                                col[r * cols + oy * g.ow + ox] =
                                    x[((img * g.c + c) * g.h + iy as usize) * g.w + ix as usize];
                            }
                        }
                    }
                }
            }
        }
        let gemm = Sgemm {
            m,
            n: cols,
            k,
            alpha: 1.0,
            a: MatA {
                data: w,
                ld: k,
                trans: false,
            },
            b: MatB::Plain {
                data: &col,
                ld: cols,
                trans: false,
            },
            beta: 0.0,
            epilogue: None,
            parallel: true,
        };
        let out = &mut y[img * m * cols..(img + 1) * m * cols];
        gemm.run(out, cols).unwrap();
        let zi = z.map(|z| &z[img * m * cols..(img + 1) * m * cols]);
        ep.apply_rows(out, cols, b, zi).unwrap();
    }
    y
}

/// Every epilogue, `PRelu` with `m` slopes.
fn all_epilogues(m: usize) -> Vec<Epilogue> {
    let mut eps = EPILOGUES.to_vec();
    eps.push(Epilogue::PRelu(noise(m, 77).into()));
    eps.push(Epilogue::Swish);
    eps
}

/// Weights at a trained net's scale, `1 / sqrt(fan_in)`, so outputs are about 1.
fn conv_w(m: usize, c: usize, seed: u32) -> Vec<f32> {
    let s = 1.0 / ((9 * c) as f32).sqrt();
    noise(m * c * 9, seed).into_iter().map(|v| v * s).collect()
}

fn run_winograd(
    x: &[f32],
    w: &WinogradWeights,
    b: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: &Epilogue,
) -> Vec<f32> {
    run_filters(x, WinogradFilters::Packed(w), b, z, g, ep)
}

fn run_filters(
    x: &[f32],
    w: WinogradFilters,
    b: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: &Epilogue,
) -> Vec<f32> {
    let mut y = vec![f32::NAN; g.n * w.c_out() * g.oh * g.ow];
    winograd_3x3_f32(x, w, b, z, g, ep, &mut y).unwrap();
    y
}

/// The precompute strategy's output (U packed at load), after checking that the compute
/// strategy (W transformed a block at a time in the run) gives the same bits.
fn run_both(
    x: &[f32],
    (w, packed, m): (&[f32], &WinogradWeights, usize),
    b: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: &Epilogue,
) -> Vec<f32> {
    let pre = run_winograd(x, packed, b, z, g, ep);
    let raw = WinogradFilters::Raw { w, c_out: m };
    let label = format!("{} -> {m} {}x{}", g.c, g.oh, g.ow);
    assert!(
        bits(&run_filters(x, raw, b, z, g, ep)) == bits(&pre),
        "compute != precompute: {label}"
    );
    pre
}

/// Winograd against im2col + Sgemm at rtol 1e-5 / atol 1e-6: seeded channel counts and sizes
/// (32, 33, 64, 128 channels, and wide ones whose products block both channel counts; 8, 9, 15,
/// 16, 57 rows and columns), valid, SAME and uneven pads, every epilogue, with and without a
/// residual, a batch of two. The compute strategy gives the precompute one's bits on each.
#[test]
fn winograd_matches_direct_conv() {
    let cases: [(usize, usize, usize, usize, Pads); 16] = [
        (32, 32, 8, 8, (1, 1, 1, 1)),
        (33, 64, 9, 15, (1, 1, 1, 1)),
        (64, 33, 15, 16, (0, 0, 0, 0)),
        (128, 32, 16, 16, (1, 1, 1, 1)),
        (32, 128, 57, 57, (1, 1, 1, 1)),
        (64, 64, 16, 57, (0, 1, 2, 1)),
        (33, 33, 57, 16, (2, 0, 1, 2)),
        (128, 128, 15, 15, (1, 1, 1, 1)),
        (32, 64, 10, 10, (0, 0, 0, 0)),
        (64, 128, 9, 9, (1, 0, 0, 1)),
        // Pads wider than the input: whole tile segments lie in the pad.
        (32, 32, 8, 8, (1, 1, 1, 100)),
        (32, 32, 8, 8, (1, 100, 1, 1)),
        // Blocks of output channels, input channels, or both.
        (128, 256, 14, 14, (1, 1, 1, 1)),
        (256, 64, 12, 12, (1, 1, 1, 1)),
        (256, 256, 9, 14, (1, 1, 1, 1)),
        (200, 300, 10, 11, (0, 1, 2, 1)),
    ];
    for (i, &(c, m, h, wd, pads)) in cases.iter().enumerate() {
        let seed = 100 * i as u32;
        let g = dense3(2, c, h, wd, pads);
        assert!(winograd_applies(&g, m, 1), "case {i}: {g:?}");
        let x = noise(g.n * c * h * wd, seed);
        let w = conv_w(m, c, seed + 1);
        let b = noise(m, seed + 2);
        let z = noise(g.n * m * g.oh * g.ow, seed + 3);
        let packed = winograd_pack(&w, m, c).unwrap();
        for ep in all_epilogues(m) {
            for with_z in [false, true] {
                let z = with_z.then_some(z.as_slice());
                let want = im2col_conv(&x, &w, m, Some(&b), z, &g, &ep);
                let got = run_both(&x, (&w, &packed, m), Some(&b), z, &g, &ep);
                let label = format!("case {i} {c}->{m} {h}x{wd} {pads:?} {ep:?} z={with_z}");
                assert_close(&label, &got, &want, 1e-5, 1e-6);
            }
        }
        // No bias.
        let want = im2col_conv(&x, &w, m, None, None, &g, &Epilogue::None);
        let got = run_both(&x, (&w, &packed, m), None, None, &g, &Epilogue::None);
        assert_close(&format!("case {i} no bias"), &got, &want, 1e-5, 1e-6);
    }
}

/// Outputs that end in partial tiles, down to 1x1, take Winograd too (a node that drops W has
/// no other path): odd sizes 1x1, 3x5, 7x7 and 13x13 against im2col, with and without
/// channel blocks, both strategies with the same bits.
#[test]
fn winograd_partial_tiles_match_im2col() {
    for (c, m) in [(32, 40), (256, 256)] {
        for (oh, ow) in [(1, 1), (3, 5), (7, 7), (13, 13)] {
            let g = dense3(2, c, oh, ow, (1, 1, 1, 1));
            assert!(winograd_applies(&g, m, 1), "{c} -> {m} {oh}x{ow}");
            let seed = (oh * 31 + ow) as u32;
            let x = noise(g.n * c * oh * ow, seed);
            let w = conv_w(m, c, seed + 1);
            let b = noise(m, seed + 2);
            let packed = winograd_pack(&w, m, c).unwrap();
            let ep = Epilogue::Relu;
            let want = im2col_conv(&x, &w, m, Some(&b), None, &g, &ep);
            let got = run_both(&x, (&w, &packed, m), Some(&b), None, &g, &ep);
            assert_close(&format!("{c} -> {m} {oh}x{ow}"), &got, &want, 1e-5, 1e-6);
        }
    }
}

/// Stride 2, dilation 2, two groups, 31 input channels and 31 output channels each take a conv
/// out of Winograd's class:
/// `winograd_applies` is false and the kernel refuses it with `Err` (never a panic). That the
/// general conv still computes them is `conv_fast.rs`'s `winograd_conv_matches_im2col`.
#[test]
fn winograd_refuses_outside_its_class() {
    let base = dense3(1, 32, 16, 16, (1, 1, 1, 1));
    assert!(winograd_applies(&base, 32, 1));
    let stride2 = Conv2dGeom {
        sh: 2,
        sw: 2,
        oh: 8,
        ow: 8,
        ..base
    };
    let dil2 = Conv2dGeom {
        dh: 2,
        dw: 2,
        oh: 14,
        ow: 14,
        ..base
    };
    let c31 = dense3(1, 31, 16, 16, (1, 1, 1, 1));
    let refused: [(&str, Conv2dGeom, usize, usize); 5] = [
        ("stride 2", stride2, 32, 1),
        ("dilation 2", dil2, 32, 1),
        ("group 2", base, 32, 2),
        ("C_in 31", c31, 32, 1),
        ("C_out 31", base, 31, 1),
    ];
    for (label, g, m, group) in refused {
        assert!(!winograd_applies(&g, m, group), "{label}");
        if group != 1 {
            // The kernel has no groups: a grouped conv never reaches it.
            continue;
        }
        let packed = winograd_pack(&conv_w(m, g.c, 1), m, g.c).unwrap();
        let x = noise(g.n * g.c * g.h * g.w, 2);
        let mut y = vec![0.0; g.n * m * g.oh * g.ow];
        let got = winograd_3x3_f32(
            &x,
            WinogradFilters::Packed(&packed),
            None,
            None,
            &g,
            &Epilogue::None,
            &mut y,
        );
        assert!(got.is_err(), "{label}: the kernel ran outside its class");
    }
    // Wrong lengths are `Err` too.
    let packed = winograd_pack(&conv_w(32, 32, 1), 32, 32).unwrap();
    let x = noise(32 * 16 * 16, 3);
    let mut y = vec![0.0; 32 * 16 * 16];
    let ep = Epilogue::None;
    assert!(
        winograd_3x3_f32(
            &x[1..],
            WinogradFilters::Packed(&packed),
            None,
            None,
            &base,
            &ep,
            &mut y
        )
        .is_err()
    );
    assert!(
        winograd_3x3_f32(
            &x,
            WinogradFilters::Packed(&packed),
            None,
            None,
            &base,
            &ep,
            &mut y[1..]
        )
        .is_err()
    );
    assert!(
        winograd_3x3_f32(
            &x,
            WinogradFilters::Packed(&packed),
            Some(&[0.0; 31]),
            None,
            &base,
            &ep,
            &mut y
        )
        .is_err()
    );
    let short = Epilogue::PRelu(vec![0.1; 31].into());
    assert!(
        winograd_3x3_f32(
            &x,
            WinogradFilters::Packed(&packed),
            None,
            None,
            &base,
            &short,
            &mut y
        )
        .is_err()
    );
    assert!(winograd_pack(&[0.0; 10], 32, 32).is_err());
    // A W of the wrong length for the compute strategy.
    let w = conv_w(32, 32, 1);
    let raw = WinogradFilters::Raw {
        w: &w[1..],
        c_out: 32,
    };
    assert!(winograd_3x3_f32(&x, raw, None, None, &base, &ep, &mut y).is_err());
    let raw = WinogradFilters::Raw { w: &w, c_out: 33 };
    assert!(winograd_3x3_f32(&x, raw, None, None, &base, &ep, &mut y).is_err());
}

/// A left pad near `isize::MAX` through the public API (ONNX caps pads below the kernel): every
/// tile reads the pad, so each output is its bias, with no overflow in a debug build.
#[test]
fn winograd_left_pad_near_isize_max_reads_zeros() {
    let g = Conv2dGeom {
        pad_left: isize::MAX - 2,
        ..dense3(1, 32, 8, 8, (1, 1, 1, 1))
    };
    assert!(winograd_applies(&g, 32, 1));
    let packed = winograd_pack(&conv_w(32, 32, 4), 32, 32).unwrap();
    let b = noise(32, 5);
    let y = run_winograd(
        &noise(32 * 64, 6),
        &packed,
        Some(&b),
        None,
        &g,
        &Epilogue::None,
    );
    for (co, plane) in y.chunks(64).enumerate() {
        assert!(plane.iter().all(|&v| v == b[co]), "channel {co}");
    }
}

/// 1, 3 and 8 threads, and every ISA level (the NEON transforms against the portable ones),
/// give the same bits, NaN and infinite inputs included, in both strategies.
#[test]
fn winograd_threads_do_not_change_bits() {
    for (c, m, h, wd, pads) in [
        (64, 64, 57, 57, (1, 1, 1, 1)),
        (128, 256, 14, 14, (1, 1, 1, 1)),
        (32, 48, 9, 31, (0, 1, 2, 0)),
        (256, 256, 7, 13, (1, 1, 1, 1)),
    ] {
        let g = dense3(2, c, h, wd, pads);
        let x = awkward(g.n * c * h * wd, 21);
        let w = conv_w(m, c, 22);
        let packed = winograd_pack(&w, m, c).unwrap();
        let b = noise(m, 23);
        let z = noise(g.n * m * g.oh * g.ow, 24);
        let ep = Epilogue::PRelu(noise(m, 25).into());
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let w = (&w[..], &packed, m);
            bits(&pool.install(|| run_both(&x, w, Some(&b), Some(&z), &g, &ep)))
        };
        let mut want = None;
        at_levels(|level| {
            let one = run(1);
            assert_eq!(one, run(8), "{level:?}: 1 vs 8 threads");
            assert_eq!(one, run(3), "{level:?}: 1 vs 3 threads");
            match &want {
                None => want = Some(one),
                Some(w) => assert!(*w == one, "{level:?} differs from the first level"),
            }
        });
    }
}

/// The NEON 2x2 and 3x3 stride-2 MaxPool kernels give the general path's bits (the portable
/// one, `scalar` level), NaN, infinities and both zeros in the input: no pad (read in place),
/// a pad (the padded plane), widths that end in partial vectors, odd and even sizes.
#[test]
fn max_pool_windows_bit_identical_with_nan() {
    let mut cases = Vec::new();
    for k in [2, 3] {
        for p in [0, 1] {
            for (h, wd) in [(7, 7), (8, 6), (16, 16), (9, 70), (33, 35), (64, 64)] {
                cases.push(geom(2, 3, h, wd, k, 2, 1, p));
            }
        }
    }
    // 2x2 with a trailing pad only, and with a leading one.
    for (h, wd) in [(9, 9), (15, 70)] {
        let g = geom(1, 4, h, wd, 2, 2, 1, 0);
        cases.push(Conv2dGeom {
            oh: g.oh + 1,
            ow: g.ow + 1,
            ..g
        });
        cases.push(Conv2dGeom {
            pad_top: 1,
            pad_left: 1,
            oh: g.oh + 1,
            ow: g.ow + 1,
            ..g
        });
    }
    let run = |g: &Conv2dGeom, x: &[f32]| {
        let mut y = vec![-7.0; g.n * g.c * g.oh * g.ow];
        max_pool2d_f32(x, g, &mut y).unwrap();
        bits(&y)
    };
    let before = turbonnx_cpu::max_pool_window_kernels();
    at_levels(|level| {
        for (i, g) in cases.iter().enumerate() {
            let x = awkward(g.n * g.c * g.h * g.w, 50 + i as u32);
            let got = run(g, &x);
            turbonnx_cpu::isa::override_level(Some(turbonnx_cpu::isa::Level::Scalar));
            let want = run(g, &x);
            turbonnx_cpu::isa::override_level(Some(level));
            assert!(got == want, "{level:?} {g:?}");
            assert!(
                want.iter().any(|&b| b == f32::NAN.to_bits()),
                "no NaN reached {g:?}"
            );
        }
    });
    if cfg!(target_arch = "aarch64") {
        assert!(
            turbonnx_cpu::max_pool_window_kernels() > before,
            "the window kernels never ran"
        );
    }
}

/// A Winograd worker's whole working set (`Sgemm`'s B panel and the compute strategy's filter
/// block included) is at most 256 KiB per thread (G-R8, a quarter of N1's L2) in both
/// strategies, for every `c_in` and `c_out` from 32 to 600 and the widest real nets' 2048:
/// wide convs block their channels instead of leaving the class (256 -> 512 was 768 KiB before
/// the bound).
#[test]
fn winograd_working_set_is_at_most_256_kib() {
    let chans = (32..=600).chain([1024, 2048]);
    for c_in in chans.clone() {
        for c_out in chans.clone() {
            for (s, bytes) in winograd_working_set(c_in, c_out).into_iter().enumerate() {
                assert!(
                    bytes <= 256 << 10,
                    "{c_in} -> {c_out} strategy {s}: {bytes} bytes"
                );
            }
            let g = dense3(1, c_in, 8, 8, (1, 1, 1, 1));
            assert!(winograd_applies(&g, c_out, 1), "{c_in} -> {c_out}");
        }
    }
}
