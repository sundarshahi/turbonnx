//! The O2 fast kernels against the implementations they replaced, and across thread counts.
//!
//! Bit for bit where each output keeps its arithmetic (Erf and Gelu, Softmax, ReduceMean /
//! ReduceSum / GlobalAveragePool, Resize, GridSample, batched MatMul, grouped Conv,
//! LayerNormalization); within a stated bound where the formula or the order changed (the
//! MLAS polynomials for Sigmoid, Exp and Tanh, so QuickGelu too; Gemm's m = 1 dot products).

use std::borrow::Cow;

use ndarray::{ArrayD, IxDyn, ShapeBuilder};
use turbonnx_cpu::{UnaryOp, unary_f32_in_place};
use turbonnx_onnx::__private::onnx::{AttributeProto, NodeProto, OperatorSetIdProto};
use turbonnx_onnx::__private::onnx::{GraphProto, ModelProto, ValueInfoProto};
use turbonnx_onnx::__private::ops::{self, Node, run_op};
use turbonnx_onnx::{Session, Tensor};

/// Held by the tests that copy whole inputs (`strided_binary_matches_previous`,
/// `softmax_guard_keeps_guarded_bits_before_a_dql`) or read the process-wide copy counter
/// (`gemm_m1_has_no_operand_copy`), so neither sees the other.
static COPIES: std::sync::Mutex<()> = std::sync::Mutex::new(());

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[-r, r)`.
    fn uniform(&mut self, r: f32) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * r
    }

    fn tensor(&mut self, shape: &[usize], r: f32) -> ArrayD<f32> {
        let n = shape.iter().product();
        ArrayD::from_shape_vec(IxDyn(shape), (0..n).map(|_| self.uniform(r)).collect())
            .expect("shape matches")
    }

    /// Small integers: every partial sum of a few thousand is exact in f32.
    fn ints(&mut self, shape: &[usize]) -> ArrayD<f32> {
        let n = shape.iter().product();
        ArrayD::from_shape_vec(
            IxDyn(shape),
            (0..n).map(|_| (self.next() % 17) as f32 - 8.0).collect(),
        )
        .expect("shape matches")
    }
}

fn attr_i(name: &str, i: i64) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: 2,
        i,
        ..Default::default()
    }
}

fn attr_f(name: &str, f: f32) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: 1,
        f,
        ..Default::default()
    }
}

fn attr_s(name: &str, s: &str) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: 3,
        s: s.as_bytes().to_vec(),
        ..Default::default()
    }
}

fn attr_ints(name: &str, ints: &[i64]) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        r#type: 7,
        ints: ints.to_vec(),
        ..Default::default()
    }
}

/// One node through `ops::run_op`; `None` is an absent optional input. With `owned`, every
/// present input is handed over by value (the in-place paths).
fn run(
    op: &str,
    opset: i64,
    attrs: Vec<AttributeProto>,
    inputs: &[Option<&Tensor>],
    owned: bool,
) -> ArrayD<f32> {
    let proto = NodeProto {
        input: (0..inputs.len())
            .map(|i| {
                if inputs[i].is_some() {
                    format!("in{i}")
                } else {
                    String::new()
                }
            })
            .collect(),
        output: vec!["out".to_string()],
        op_type: op.to_string(),
        attribute: attrs,
        ..Default::default()
    };
    let node = Node::new(op, opset, &proto);
    let inputs = inputs
        .iter()
        .map(|t| {
            t.map(|t| {
                if owned {
                    Cow::Owned(t.clone())
                } else {
                    Cow::Borrowed(t)
                }
            })
        })
        .collect();
    let out = run_op(&node, inputs).unwrap_or_else(|e| panic!("{op}: {e}"));
    match out.into_iter().next() {
        Some(Tensor::F32(a)) => a,
        other => panic!("{op}: expected one F32 output, got {other:?}"),
    }
}

fn f32t(a: &ArrayD<f32>) -> Tensor {
    Tensor::F32(a.clone())
}

fn assert_bits(label: &str, got: &ArrayD<f32>, want: &ArrayD<f32>) {
    assert_eq!(got.shape(), want.shape(), "{label}: shape");
    if let Some(i) = got
        .iter()
        .zip(want.iter())
        .position(|(g, w)| g.to_bits() != w.to_bits())
    {
        panic!(
            "{label}: differs at {i}: got {}, want {}",
            got.iter().nth(i).unwrap(),
            want.iter().nth(i).unwrap()
        );
    }
}

/// `|got - want| <= tol[i]` everywhere, NaN only against NaN.
fn assert_within(label: &str, got: &[f32], want: &[f32], tol: impl Fn(usize) -> f32) {
    assert_eq!(got.len(), want.len(), "{label}: length");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g == w {
            continue;
        }
        if w.is_nan() || g.is_nan() {
            assert!(
                g.is_nan() && w.is_nan(),
                "{label} at {i}: got {g}, want {w}"
            );
            continue;
        }
        assert!(
            (g - w).abs() <= tol(i),
            "{label} at {i}: got {g:e}, want {w:e}, bound {:e}",
            tol(i)
        );
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
}

/// Runs `f` on pools of 1, 8 and 3 threads; every result must be the same bits.
fn same_bits_on_any_pool(label: &str, f: impl Fn() -> ArrayD<f32> + Sync) {
    let one = pool(1).install(&f);
    for threads in [8, 3] {
        let got = pool(threads).install(&f);
        assert_bits(&format!("{label} at {threads} threads"), &got, &one);
    }
}

// ---------------------------------------------------------------------------
// The previous implementations.

/// turbonnx-onnx's `erf_scalar` at c2cd3ca (the libm-style form before the MLAS vector body).
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn erf_previous(value: f32) -> f32 {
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
    if abs_value > 0.921875 {
        let abs_value = 3.925f32.min(abs_value);
        let mut r_big = BIG_P[0];
        for &p in &BIG_P[1..] {
            r_big = r_big * abs_value + p;
        }
        r_big = r_big * abs_value + abs_value;
        let r_big = (-r_big).max(-88.3762626647949);
        let r = 1.44269504088896341 * r_big + 1.25829120e7;
        let r = r - 1.25829120e7;
        let fx = r * -6.93145752e-1 + r_big;
        let fx = r * -1.42860677e-6 + fx;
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

fn sigmoid_previous(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// `turbonnx_cpu::softmax_rows_f32` over rows of `row` of `x`, shape kept.
fn softmax_mlas(x: &ArrayD<f32>, row: usize) -> ArrayD<f32> {
    let mut out = x.as_standard_layout().into_owned();
    turbonnx_cpu::softmax_rows_f32(out.as_slice_mut().unwrap(), row, false).unwrap();
    out
}

/// Softmax over the last axis as the general path's lane function: max, `exp(x - max)`
/// (libm), the sum in order, then a divide.
fn softmax_previous(x: &ArrayD<f32>) -> ArrayD<f32> {
    let row = *x.shape().last().unwrap();
    let mut out = x.as_standard_layout().into_owned();
    for r in out.as_slice_mut().unwrap().chunks_exact_mut(row) {
        let max = r
            .iter()
            .fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
        let mut sum = 0.0f32;
        for v in r.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in r.iter_mut() {
            *v /= sum;
        }
    }
    out
}

/// Sum (and mean) over the last two axes as the general path folds them: the last axis
/// first, each row left to right from 0, then those row sums left to right from 0.
fn reduce_previous(x: &ArrayD<f32>, h: usize, w: usize, mean: bool) -> Vec<f32> {
    x.as_slice()
        .unwrap()
        .chunks_exact(h * w)
        .map(|b| {
            let s = b
                .chunks_exact(w)
                .map(|r| r.iter().fold(0.0f32, |a, &v| a + v))
                .fold(0.0f32, |a, v| a + v);
            if mean { s / (h * w) as f32 } else { s }
        })
        .collect()
}

/// tf_crop_and_resize's spatial roi (start, end): it reaches past the image on both sides,
/// so the edges extrapolate.
const ROI: (f32, f32) = (-0.2, 1.15);
const EXTRAPOLATION: f32 = 7.5;

/// `GetOriginalCoordinateFromResizedCoordinate` for the modes the cases use.
fn resize_src(coord: &str, o: usize, s: f32, out_len: usize, in_len: usize) -> f32 {
    let (x, len_out, len_in) = (o as f32, out_len as f32, in_len as f32);
    match coord {
        "asymmetric" => x / s,
        "half_pixel" => (x + 0.5) / s - 0.5,
        "align_corners" if len_out == 1.0 => 0.0,
        "align_corners" => x * (len_in - 1.0) / (len_out - 1.0),
        "tf_crop_and_resize" => {
            let (start, end) = ROI;
            // arm64 ORT's fused multiply-add.
            start.mul_add(
                len_in - 1.0,
                (x * (end - start) * (len_in - 1.0)) / (len_out - 1.0),
            )
        }
        other => unreachable!("{other}"),
    }
}

/// tf_crop_and_resize writes the extrapolation value where the source leaves the axis.
fn resize_outside(coord: &str, v: f32, in_len: usize) -> bool {
    coord == "tf_crop_and_resize" && (v < 0.0 || v > (in_len - 1) as f32)
}

/// `GetNearestPixelFromOriginal`, clamped into the axis.
fn nearest_index(mode: &str, v: f32, len: usize) -> usize {
    let tie = (v - v.floor() - 0.5).abs() <= 1e-6;
    let i = match mode {
        "floor" => v.floor(),
        "ceil" => v.ceil(),
        "round_prefer_floor" if tie => v.floor(),
        "round_prefer_ceil" if tie => v.ceil(),
        _ => v.round(),
    };
    (i.max(0.0) as usize).min(len - 1)
}

/// Nearest NCHW resize by an exact scale, one gather per output.
fn nearest_previous(x: &ArrayD<f32>, s: f32, coord: &str, mode: &str) -> ArrayD<f32> {
    let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (oh, ow) = ((h as f32 * s) as usize, (w as f32 * s) as usize);
    ArrayD::from_shape_fn(IxDyn(&[n, c, oh, ow]), |i| {
        let vy = resize_src(coord, i[2], s, oh, h);
        let vx = resize_src(coord, i[3], s, ow, w);
        if resize_outside(coord, vy, h) || resize_outside(coord, vx, w) {
            return EXTRAPOLATION;
        }
        x[[
            i[0],
            i[1],
            nearest_index(mode, vy, h),
            nearest_index(mode, vx, w),
        ]]
    })
}

/// Bilinear NCHW resize by an exact scale: `upsample.h`'s taps and coefficients, blended
/// as `fma(c0, X0, c1 * X1)` then one fma per term.
fn bilinear_previous(x: &ArrayD<f32>, s: f32, coord: &str) -> ArrayD<f32> {
    let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (oh, ow) = ((h as f32 * s) as usize, (w as f32 * s) as usize);
    let tap = |o: usize, len: usize, out_len: usize| {
        let src = resize_src(coord, o, s, out_len, len);
        let last = len - 1;
        let c = if (last as f32) < src {
            last as f32
        } else {
            src
        };
        let c = if 0.0 < c { c } else { 0.0 };
        let lo = (c as usize).min(last);
        let hi = (lo + 1).min(last);
        let (d1, d2) = if lo == hi {
            (0.5, 0.5)
        } else {
            ((c - lo as f32).abs(), (c - hi as f32).abs())
        };
        (resize_outside(coord, src, len), lo, hi, d1, d2)
    };
    ArrayD::from_shape_fn(IxDyn(&[n, c, oh, ow]), |i| {
        let (y_out, ylo, yhi, y1, y2) = tap(i[2], h, oh);
        let (x_out, xlo, xhi, x1, x2) = tap(i[3], w, ow);
        if y_out || x_out {
            return EXTRAPOLATION;
        }
        let at = |r: usize, q: usize| x[[i[0], i[1], r, q]];
        let coef = [x2 * y2, x1 * y2, x2 * y1, x1 * y1];
        let p = [at(ylo, xlo), at(ylo, xhi), at(yhi, xlo), at(yhi, xhi)];
        let mut acc = coef[0].mul_add(p[0], coef[1] * p[1]);
        acc = coef[2].mul_add(p[2], acc);
        coef[3].mul_add(p[3], acc)
    })
}

/// `GsReflect`: mirrors `v` back into `[lo, hi]`, the remainder fused as on arm64 ORT.
fn reflect(v: f32, lo: f32, hi: f32) -> f32 {
    let range = hi - lo;
    let rem = |d: f32| {
        let n = (d / range) as i64;
        (n, (0.0 - n as f32).mul_add(range, d))
    };
    if v < lo {
        let (n, r) = rem(lo - v);
        if n % 2 == 0 { lo + r } else { hi - r }
    } else if v > hi {
        let (n, r) = rem(v - hi);
        if n % 2 == 0 { hi - r } else { lo + r }
    } else {
        v
    }
}

/// GridSample per output, bilinear or nearest, zeros, border or reflection padding:
/// `grid_sample.cc`'s formulas.
fn grid_sample_previous(
    x: &ArrayD<f32>,
    grid: &ArrayD<f32>,
    padding: &str,
    align: bool,
    nearest: bool,
) -> ArrayD<f32> {
    let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (oh, ow) = (grid.shape()[1], grid.shape()[2]);
    let (lo, x_hi, y_hi) = if align {
        (0.0, w as f32 - 1.0, h as f32 - 1.0)
    } else {
        (-0.5, w as f32 - 0.5, h as f32 - 0.5)
    };
    let denorm = |v: f32, len: usize| {
        if align {
            (v + 1.0) / 2.0 * (len - 1) as f32
        } else {
            (v + 1.0).mul_add(len as f32, -1.0) / 2.0
        }
    };
    ArrayD::from_shape_fn(IxDyn(&[n, c, oh, ow]), |i| {
        let gx = denorm(grid[[i[0], i[2], i[3], 0]], w);
        let gy = denorm(grid[[i[0], i[2], i[3], 1]], h);
        let (hl, wl) = (h as i64 - 1, w as i64 - 1);
        let at = |r: i64, q: i64| {
            let (r, q) = match padding {
                "zeros" if (0..=hl).contains(&r) && (0..=wl).contains(&q) => (r, q),
                "zeros" => return 0.0,
                "border" => (r.clamp(0, hl), q.clamp(0, wl)),
                _ => (
                    (reflect(r as f32, lo, y_hi) as i64).clamp(0, hl),
                    (reflect(q as f32, lo, x_hi) as i64).clamp(0, wl),
                ),
            };
            x[[i[0], i[1], r as usize, q as usize]]
        };
        if nearest {
            return at(gy.round_ties_even() as i64, gx.round_ties_even() as i64);
        }
        let (x1, y1) = (gx.floor() as i64, gy.floor() as i64);
        let (x2, y2) = (x1 + 1, y1 + 1);
        let (p11, p12, p21, p22) = (at(y1, x1), at(y1, x2), at(y2, x1), at(y2, x2));
        let (dx2, dx1) = (x2 as f32 - gx, gx - x1 as f32);
        let (dy2, dy1) = (y2 as f32 - gy, gy - y1 as f32);
        if padding == "zeros" && !align {
            (dy2 * dx2) * p11 + (dy2 * dx1) * p12 + (dy1 * dx2) * p21 + (dy1 * dx1) * p22
        } else {
            dy2 * (dx2 * p11 + dx1 * p12) + dy1 * (dx2 * p21 + dx1 * p22)
        }
    })
}

/// LayerNormalization over the last axis: one row at a time, Welford's steps, as
/// `layer_norm_impl.cc`.
fn layer_norm_previous(x: &ArrayD<f32>, s: &[f32], b: &[f32], eps: f32) -> ArrayD<f32> {
    let n = s.len();
    let mut out = x.clone();
    for (xr, or) in x
        .as_slice()
        .unwrap()
        .chunks_exact(n)
        .zip(out.as_slice_mut().unwrap().chunks_exact_mut(n))
    {
        let (mut mu, mut m2) = (0.0f32, 0.0f32);
        for (h, &v) in xr.iter().enumerate() {
            let delta = v - mu;
            mu += delta / (h + 1) as f32;
            m2 = ort_fma(delta, v - mu, m2);
        }
        let sd = (m2 / n as f32 + eps).sqrt();
        for (i, (o, &v)) in or.iter_mut().zip(xr).enumerate() {
            *o = ort_fma((v - mu) / sd, s[i], b[i]);
        }
    }
    out
}

/// A multiply-add rounded as ORT's build rounds it: fused on aarch64 and with `+fma`, two
/// roundings on baseline x86_64.
fn ort_fma(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_arch = "aarch64", target_feature = "fma")) {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

/// Each batch entry of `a @ b` as its own 2-D MatMul node (`b` 3-D or shared 2-D).
fn matmul_previous(a: &ArrayD<f32>, b: &ArrayD<f32>) -> ArrayD<f32> {
    let (batch, m, n) = (a.shape()[0], a.shape()[1], *b.shape().last().unwrap());
    let mut out = Vec::new();
    for i in 0..batch {
        let ai = f32t(&a.index_axis(ndarray::Axis(0), i).to_owned());
        let bi = if b.ndim() == 3 {
            f32t(&b.index_axis(ndarray::Axis(0), i).to_owned())
        } else {
            f32t(b)
        };
        out.extend(run("MatMul", 13, vec![], &[Some(&ai), Some(&bi)], false));
    }
    ArrayD::from_shape_vec(IxDyn(&[batch, m, n]), out).unwrap()
}

/// A grouped Conv as one ungrouped Conv per group, outputs concatenated on channels.
fn grouped_conv_previous(
    x: &ArrayD<f32>,
    w: &ArrayD<f32>,
    bias: &[f32],
    group: usize,
    attrs: &[AttributeProto],
) -> ArrayD<f32> {
    use ndarray::{Axis, Slice, concatenate};
    let (cg, mg) = (x.shape()[1] / group, w.shape()[0] / group);
    let parts: Vec<ArrayD<f32>> = (0..group)
        .map(|g| {
            let xg = x.slice_axis(Axis(1), Slice::from(g * cg..(g + 1) * cg));
            let wg = w.slice_axis(Axis(0), Slice::from(g * mg..(g + 1) * mg));
            let bg = ArrayD::from_shape_vec(IxDyn(&[mg]), bias[g * mg..(g + 1) * mg].to_vec());
            run(
                "Conv",
                11,
                attrs.to_vec(),
                &[
                    Some(&f32t(&xg.as_standard_layout().into_owned())),
                    Some(&f32t(&wg.as_standard_layout().into_owned())),
                    Some(&f32t(&bg.unwrap())),
                ],
                false,
            )
        })
        .collect();
    let views: Vec<_> = parts.iter().map(|p| p.view()).collect();
    concatenate(Axis(1), &views).unwrap()
}

// ---------------------------------------------------------------------------
// The cases, shared by both tests.

fn softmax_case(x: &ArrayD<f32>, opset: i64, axis: i64, owned: bool) -> ArrayD<f32> {
    run(
        "Softmax",
        opset,
        vec![attr_i("axis", axis)],
        &[Some(&f32t(x))],
        owned,
    )
}

fn reduce_case(op: &str, x: &ArrayD<f32>, axes: &[i64]) -> ArrayD<f32> {
    // Opset 11: `axes` is still an attribute for both ops.
    run(
        op,
        11,
        vec![attr_ints("axes", axes), attr_i("keepdims", 1)],
        &[Some(&f32t(x))],
        false,
    )
}

fn resize_case(x: &ArrayD<f32>, s: f32, linear: bool, coord: &str, mode: &str) -> ArrayD<f32> {
    let mut attrs = vec![
        attr_s("mode", if linear { "linear" } else { "nearest" }),
        attr_s("coordinate_transformation_mode", coord),
        attr_f("extrapolation_value", EXTRAPOLATION),
    ];
    if !linear {
        attrs.push(attr_s("nearest_mode", mode));
    }
    let scales = Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[4]), vec![1.0, 1.0, s, s]).unwrap());
    let (start, end) = ROI;
    let roi = Tensor::F32(
        ArrayD::from_shape_vec(
            IxDyn(&[8]),
            vec![0.0, 0.0, start, start, 1.0, 1.0, end, end],
        )
        .unwrap(),
    );
    let roi = (coord == "tf_crop_and_resize").then_some(&roi);
    run(
        "Resize",
        13,
        attrs,
        &[Some(&f32t(x)), roi, Some(&scales)],
        false,
    )
}

fn grid_sample_case(
    x: &ArrayD<f32>,
    g: &ArrayD<f32>,
    padding: &str,
    align: bool,
    nearest: bool,
) -> ArrayD<f32> {
    run(
        "GridSample",
        16,
        vec![
            attr_s("mode", if nearest { "nearest" } else { "bilinear" }),
            attr_s("padding_mode", padding),
            attr_i("align_corners", i64::from(align)),
        ],
        &[Some(&f32t(x)), Some(&f32t(g))],
        false,
    )
}

/// Gemm with `transB` (and `transA` when asked); `alpha` and `beta` as given.
fn gemm_case(
    a: &ArrayD<f32>,
    b: &ArrayD<f32>,
    c: Option<&ArrayD<f32>>,
    alpha: f32,
    beta: f32,
    trans_a: bool,
) -> ArrayD<f32> {
    let c = c.map(f32t);
    run(
        "Gemm",
        13,
        vec![
            attr_i("transA", i64::from(trans_a)),
            attr_i("transB", 1),
            attr_f("alpha", alpha),
            attr_f("beta", beta),
        ],
        &[Some(&f32t(a)), Some(&f32t(b)), c.as_ref()],
        false,
    )
}

/// Gemm's one-row branch computed directly: `turbonnx_cpu::gemv_f32` against B's `[n, k]`
/// rows, then `alpha * AB`, plus `beta * C` only with a C (`C` broadcast to `[n]`).
fn gemv_branch(
    a: &ArrayD<f32>,
    b: &ArrayD<f32>,
    c: Option<&ArrayD<f32>>,
    alpha: f32,
    beta: f32,
) -> ArrayD<f32> {
    let n = b.shape()[0];
    let mut y = vec![0.0f32; n];
    turbonnx_cpu::gemv_f32(a.as_slice().unwrap(), b.as_slice().unwrap(), &mut y).unwrap();
    let beta = if c.is_some() { beta } else { 0.0 };
    // A scalar, `[n]` or `[1, n]` C: one value, or one per output.
    let c = c.map(|c| {
        let v: Vec<f32> = c.iter().copied().collect();
        if v.len() == 1 { vec![v[0]; n] } else { v }
    });
    for (j, o) in y.iter_mut().enumerate() {
        *o = match &c {
            Some(c) if beta != 0.0 => alpha * *o + beta * c[j],
            _ => alpha * *o,
        };
    }
    ArrayD::from_shape_vec(IxDyn(&[1, n]), y).unwrap()
}

fn conv_attrs() -> Vec<AttributeProto> {
    vec![
        attr_ints("kernel_shape", &[3, 3]),
        attr_ints("pads", &[1, 1, 1, 1]),
    ]
}

fn grouped_conv_case(x: &ArrayD<f32>, w: &ArrayD<f32>, b: &[f32], group: usize) -> ArrayD<f32> {
    let mut attrs = conv_attrs();
    attrs.push(attr_i("group", group as i64));
    let bias = ArrayD::from_shape_vec(IxDyn(&[b.len()]), b.to_vec()).unwrap();
    run(
        "Conv",
        11,
        attrs,
        &[Some(&f32t(x)), Some(&f32t(w)), Some(&f32t(&bias))],
        false,
    )
}

fn layer_norm_case(x: &ArrayD<f32>, s: &[f32], b: &[f32]) -> ArrayD<f32> {
    let n = s.len();
    let st = Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[n]), s.to_vec()).unwrap());
    let bt = Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[n]), b.to_vec()).unwrap());
    run(
        "LayerNormalization",
        17,
        vec![attr_i("axis", -1), attr_f("epsilon", 1e-5)],
        &[Some(&f32t(x)), Some(&st), Some(&bt)],
        false,
    )
}

fn unary_case(op: UnaryOp, x: &[f32]) -> ArrayD<f32> {
    let mut v = x.to_vec();
    unary_f32_in_place(op, &mut v);
    ArrayD::from_shape_vec(IxDyn(&[v.len()]), v).unwrap()
}

const GELU: UnaryOp = UnaryOp::Gelu {
    c: std::f32::consts::SQRT_2,
    divide: true,
    half_first: false,
    fused_erf: false,
};

// ---------------------------------------------------------------------------

/// On 8 threads, whatever `RAYON_NUM_THREADS` says, so the threaded paths run.
#[test]
fn fast_kernels_match_previous() {
    pool(8).install(match_previous);
}

fn match_previous() {
    let mut rng = Rng(8);

    // Unary ops against the forms they replaced: Erf (and Gelu) bit for bit, now vectorised;
    // the MLAS polynomials for Sigmoid, Exp and Tanh within a bound a little above the largest
    // difference seen on this sweep (`TURBONNX_PRINT_DIFFS=1` prints it).
    let xs: Vec<f32> = (0..200_000).map(|_| rng.uniform(12.0)).collect();
    let specials = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1e-30,
        -1e-30,
        30.0,
        -30.0,
        88.0,
        -100.0,
    ];
    let xs: Vec<f32> = xs.into_iter().chain(specials).collect();
    type Unary = (&'static str, UnaryOp, fn(f32) -> f32, f32, f32);
    let unary: [Unary; 6] = [
        // (name, op, previous, rtol, atol)
        ("Sigmoid", UnaryOp::Sigmoid, sigmoid_previous, 1e-6, 2e-7),
        ("Exp", UnaryOp::Exp, f32::exp, 2e-7, 1e-38),
        ("Tanh", UnaryOp::Tanh, f32::tanh, 4e-7, 1e-7),
        ("Erf", UnaryOp::Erf, erf_previous, 0.0, 0.0),
        (
            "Gelu",
            GELU,
            |x| {
                let t = erf_previous(x / std::f32::consts::SQRT_2) + 1.0;
                x * t * 0.5
            },
            0.0,
            0.0,
        ),
        (
            "QuickGelu",
            UnaryOp::QuickGelu,
            |x| x * sigmoid_previous(x),
            1e-6,
            2.5e-6,
        ),
    ];
    for (name, op, previous, rtol, atol) in unary {
        let got = unary_case(op, &xs);
        let want: Vec<f32> = xs.iter().map(|&x| previous(x)).collect();
        let (mut max_abs, mut max_rel) = (0.0f32, 0.0f32);
        for (&g, &w) in got.iter().zip(&want) {
            if w.is_finite() && g.is_finite() {
                max_abs = max_abs.max((g - w).abs());
                if w.abs() > 1e-6 {
                    max_rel = max_rel.max((g - w).abs() / w.abs());
                }
            }
        }
        if std::env::var_os("TURBONNX_PRINT_DIFFS").is_some() {
            eprintln!("{name}: max |diff| {max_abs:e}, max rel diff (|want| > 1e-6) {max_rel:e}");
        }
        assert_within(name, got.as_slice().unwrap(), &want, |i| {
            if want[i].is_infinite() {
                0.0
            } else {
                atol + rtol * want[i].abs()
            }
        });
    }

    // Softmax with contiguous rows, outside a session (no dynamic quantize reads it): MLAS's
    // rows (`turbonnx_cpu::softmax_rows_f32`). Last axis (opset 13), the coerced 2-D form
    // (opset 11), rows of 1, 2, 3 and 300, owned and borrowed. The path a dynamic quantize
    // reads keeps the guarded Softmax's bits: `softmax_guard_keeps_guarded_bits_before_a_dql`.
    // A non-last axis takes the unchanged general path.
    for (shape, opset, axis) in [
        (vec![4, 6, 40, 300], 13, -1i64),
        (vec![8, 300, 16, 2], 13, 3),
        (vec![5, 7, 3], 13, -1),
        (vec![9, 1], 13, 1),
        (vec![3, 4, 25], 11, 1),
    ] {
        let x = rng.tensor(&shape, 8.0);
        let row: usize = shape[(axis.rem_euclid(shape.len() as i64)) as usize..]
            .iter()
            .product();
        let want = softmax_mlas(&x, row);
        for owned in [false, true] {
            let got = softmax_case(&x, opset, axis, owned);
            assert_eq!(got.shape(), x.shape());
            assert_bits(&format!("Softmax {shape:?} owned {owned}"), &got, &want);
        }
    }
    // A NaN anywhere in a row makes the whole row NaN, and only that row.
    let mut x = rng.tensor(&[2, 5], 1.0);
    x[[0, 3]] = f32::NAN;
    let got = softmax_case(&x, 13, -1, true);
    let row = |i| got.index_axis(ndarray::Axis(0), i);
    assert!(row(0).iter().all(|v| v.is_nan()) && row(1).iter().all(|v| v.is_finite()));
    // Non-last axis: the general path, unchanged.
    let x = rng.tensor(&[3, 4, 5], 4.0);
    let got = softmax_case(&x, 13, 1, false);
    let want = softmax_previous(
        &x.view()
            .permuted_axes(IxDyn(&[0, 2, 1]))
            .as_standard_layout()
            .into_owned(),
    );
    let got_t = got
        .view()
        .permuted_axes(IxDyn(&[0, 2, 1]))
        .as_standard_layout()
        .into_owned();
    assert_bits("Softmax axis 1", &got_t, &want);
    // Empty input.
    assert_eq!(
        softmax_case(&ArrayD::zeros(IxDyn(&[0, 4])), 13, -1, true).len(),
        0
    );

    // ReduceMean / ReduceSum over the last one or two axes, GlobalAveragePool: the general
    // path's order, so bit for bit.
    for shape in [
        vec![1, 40, 128, 128],
        vec![2, 3, 5, 7],
        vec![3, 1, 1, 1],
        vec![1, 9, 1, 300],
    ] {
        let (h, w) = (shape[2], shape[3]);
        let x = rng.tensor(&shape, 3.0);
        for (op, mean) in [("ReduceMean", true), ("ReduceSum", false)] {
            let label = format!("{op} {shape:?}");
            let want = ArrayD::from_shape_vec(
                IxDyn(&[shape[0], shape[1], 1, 1]),
                reduce_previous(&x, h, w, mean),
            )
            .unwrap();
            assert_bits(&label, &reduce_case(op, &x, &[2, 3]), &want);
            let want = ArrayD::from_shape_vec(
                IxDyn(&[shape[0], shape[1], shape[2], 1]),
                reduce_previous(&x, 1, w, mean),
            )
            .unwrap();
            assert_bits(
                &format!("{label} last axis"),
                &reduce_case(op, &x, &[3]),
                &want,
            );
        }
        let got = run("GlobalAveragePool", 1, vec![], &[Some(&f32t(&x))], false);
        let want = ArrayD::from_shape_vec(
            IxDyn(&[shape[0], shape[1], 1, 1]),
            reduce_previous(&x, h, w, true),
        )
        .unwrap();
        assert_bits(&format!("GlobalAveragePool {shape:?}"), &got, &want);
    }
    // Three trailing axes are the general path: compare it with the two-axis fast path's
    // building block by reducing [1, 2, 3] of a tensor whose axis 1 is 1.
    let x = rng.tensor(&[2, 1, 6, 7], 3.0);
    let want =
        ArrayD::from_shape_vec(IxDyn(&[2, 1, 1, 1]), reduce_previous(&x, 6, 7, false)).unwrap();
    assert_bits(
        "ReduceSum [1, 2, 3]",
        &reduce_case("ReduceSum", &x, &[1, 2, 3]),
        &want,
    );
    // A leading axis is not the fast path: the general fold, unchanged.
    let x = rng.ints(&[4, 6, 5]);
    let got = reduce_case("ReduceSum", &x, &[0]);
    let want = x.sum_axis(ndarray::Axis(0)).insert_axis(ndarray::Axis(0));
    assert_bits("ReduceSum axis 0", &got, &want);

    // Resize, nearest and linear: per output the same arithmetic, so bit for bit, across the
    // coordinate modes, the nearest roundings and tf_crop_and_resize's extrapolation.
    for (shape, s) in [
        (vec![1, 32, 80, 80], 2.0),
        (vec![2, 3, 7, 5], 4.0),
        (vec![1, 4, 16, 16], 0.5),
        (vec![1, 2, 9, 11], 3.0),
    ] {
        let x = rng.tensor(&shape, 5.0);
        for (coord, mode) in [
            ("asymmetric", "floor"),
            ("half_pixel", "round_prefer_floor"),
            ("align_corners", "round_prefer_ceil"),
            ("half_pixel", "ceil"),
            ("tf_crop_and_resize", "round_prefer_ceil"),
        ] {
            assert_bits(
                &format!("Resize nearest {shape:?} x{s} {coord} {mode}"),
                &resize_case(&x, s, false, coord, mode),
                &nearest_previous(&x, s, coord, mode),
            );
        }
        for coord in [
            "asymmetric",
            "half_pixel",
            "align_corners",
            "tf_crop_and_resize",
        ] {
            assert_bits(
                &format!("Resize linear {shape:?} x{s} {coord}"),
                &resize_case(&x, s, true, coord, ""),
                &bilinear_previous(&x, s, coord),
            );
        }
    }

    // GridSample: points inside, on the edge and outside the image.
    for (xs, gs) in [
        (vec![16, 16, 24, 24], vec![16, 300, 2, 2]),
        (vec![2, 3, 5, 7], vec![2, 4, 6, 2]),
    ] {
        let x = rng.tensor(&xs, 4.0);
        let g = rng.tensor(&gs, 1.2);
        for padding in ["zeros", "border", "reflection"] {
            for align in [false, true] {
                for nearest in [false, true] {
                    assert_bits(
                        &format!("GridSample {xs:?} {padding} align {align} nearest {nearest}"),
                        &grid_sample_case(&x, &g, padding, align, nearest),
                        &grid_sample_previous(&x, &g, padding, align, nearest),
                    );
                }
            }
        }
    }

    // Batched MatMul (entries as tasks when there are enough) against one 2-D MatMul per
    // entry; a shared 2-D B too.
    for (a_shape, b_shape) in [
        (vec![16, 64, 64], vec![16, 64, 64]),
        (vec![24, 30, 32], vec![24, 32, 30]),
        (vec![4, 70, 48], vec![48, 40]),
    ] {
        let a = rng.tensor(&a_shape, 1.0);
        let b = rng.tensor(&b_shape, 1.0);
        let got = run(
            "MatMul",
            13,
            vec![],
            &[Some(&f32t(&a)), Some(&f32t(&b))],
            false,
        );
        assert_bits(
            &format!("MatMul {a_shape:?} x {b_shape:?}"),
            &got,
            &matmul_previous(&a, &b),
        );
    }

    // Gemm m = 1, transB: bit for bit the gemv branch (so it ran), and within the
    // dot-product bound of the f64 result, which the sgemm it replaced also met. C as `[n]`,
    // `[1, n]`, a scalar or absent; beta 0; transA.
    type GemmM1 = (usize, usize, Option<Vec<usize>>, f32, f32, bool);
    let cases: [GemmM1; 9] = [
        (2048, 512, Some(vec![512]), 0.5, 2.0, false),
        (25088, 16, Some(vec![16]), 0.5, 2.0, false),
        (3, 5, Some(vec![5]), 0.5, 2.0, false),
        (1, 1, Some(vec![1]), 0.5, 2.0, false),
        (300, 40, Some(vec![]), 1.5, -1.0, false),
        (300, 40, None, 1.5, 2.0, false),
        (300, 40, Some(vec![1, 40]), 1.0, 1.0, false),
        (300, 40, Some(vec![40]), 2.0, 0.0, false),
        (300, 40, Some(vec![40]), 1.0, 1.0, true),
    ];
    for (k, n, c_shape, alpha, beta, trans_a) in cases {
        let label = format!(
            "Gemm m=1 k={k} n={n} C {c_shape:?} alpha {alpha} beta {beta} transA {trans_a}"
        );
        let a = rng.tensor(&if trans_a { [k, 1] } else { [1, k] }, 1.0);
        let b = rng.tensor(&[n, k], 1.0);
        let c = c_shape.map(|s| rng.tensor(&s, 1.0));
        let got = gemm_case(&a, &b, c.as_ref(), alpha, beta, trans_a);
        assert_bits(&label, &got, &gemv_branch(&a, &b, c.as_ref(), alpha, beta));
        let c_at = |j: usize| {
            c.as_ref()
                .map_or(0.0, |c| c.iter().nth(j % c.len()).copied().unwrap())
        };
        let beta = if c.is_some() { f64::from(beta) } else { 0.0 };
        let (mut want, mut bound) = (vec![], vec![]);
        for j in 0..n {
            let (mut dot, mut abs) = (0.0f64, 0.0f64);
            for (i, &av) in a.iter().enumerate() {
                let p = f64::from(av) * f64::from(b[[j, i]]);
                dot += p;
                abs += p.abs();
            }
            let w = f64::from(alpha) * dot + beta * f64::from(c_at(j));
            want.push(w as f32);
            // 16 lanes of k / 16 steps each, then a 4-step fold; then the scale and add.
            let steps = (k / 16 + 5) as f64;
            let err =
                (f64::from(alpha).abs() * abs * steps + 2.0 * w.abs()) * f64::from(f32::EPSILON);
            bound.push(err as f32 + 1e-6);
        }
        assert_within(&label, got.as_slice().unwrap(), &want, |i| bound[i]);
    }

    // Grouped Conv against one Conv per group, at 8 threads so the group tasks run.
    let (x, w) = (
        rng.tensor(&[1, 64, 32, 32], 1.0),
        rng.tensor(&[128, 16, 3, 3], 0.5),
    );
    let b: Vec<f32> = (0..128).map(|_| rng.uniform(1.0)).collect();
    for threads in [8, 1] {
        let got = pool(threads).install(|| grouped_conv_case(&x, &w, &b, 4));
        let want = pool(threads).install(|| grouped_conv_previous(&x, &w, &b, 4, &conv_attrs()));
        assert_bits(&format!("grouped Conv at {threads} threads"), &got, &want);
    }

    // LayerNormalization (Task 6's kernel): bit for bit with one Welford row at a time.
    for shape in [vec![4, 300, 256], vec![3, 7]] {
        let n = shape[shape.len() - 1];
        let x = rng.tensor(&shape, 3.0);
        let s: Vec<f32> = (0..n).map(|_| rng.uniform(2.0)).collect();
        let bias: Vec<f32> = (0..n).map(|_| rng.uniform(1.0)).collect();
        assert_bits(
            &format!("LayerNormalization {shape:?}"),
            &layer_norm_case(&x, &s, &bias),
            &layer_norm_previous(&x, &s, &bias, 1e-5),
        );
    }
}

#[test]
fn threads_do_not_change_bits() {
    let mut rng = Rng(21);

    let xs: Vec<f32> = (0..300_000).map(|_| rng.uniform(10.0)).collect();
    for op in [
        UnaryOp::Sigmoid,
        UnaryOp::Exp,
        UnaryOp::Tanh,
        UnaryOp::Erf,
        GELU,
        UnaryOp::QuickGelu,
    ] {
        same_bits_on_any_pool(&format!("{op:?}"), || unary_case(op, &xs));
    }

    let x = rng.tensor(&[4, 6, 40, 300], 8.0);
    same_bits_on_any_pool("Softmax rows of 300", || softmax_case(&x, 13, -1, true));
    let x = rng.tensor(&[8, 300, 16, 2], 8.0);
    same_bits_on_any_pool("Softmax rows of 2", || softmax_case(&x, 13, -1, false));

    let x = rng.tensor(&[1, 40, 128, 128], 3.0);
    same_bits_on_any_pool("ReduceMean", || reduce_case("ReduceMean", &x, &[2, 3]));
    same_bits_on_any_pool("GlobalAveragePool", || {
        run("GlobalAveragePool", 1, vec![], &[Some(&f32t(&x))], false)
    });

    let x = rng.tensor(&[1, 32, 80, 80], 5.0);
    same_bits_on_any_pool("Resize nearest", || {
        resize_case(&x, 2.0, false, "asymmetric", "floor")
    });
    same_bits_on_any_pool("Resize linear", || {
        resize_case(&x, 2.0, true, "half_pixel", "")
    });

    let (x, g) = (
        rng.tensor(&[16, 16, 24, 24], 4.0),
        rng.tensor(&[16, 300, 2, 2], 1.2),
    );
    same_bits_on_any_pool("GridSample", || {
        grid_sample_case(&x, &g, "zeros", false, false)
    });

    let (a, b) = (
        rng.tensor(&[16, 64, 64], 1.0),
        rng.tensor(&[16, 64, 64], 1.0),
    );
    same_bits_on_any_pool("MatMul batched", || {
        run(
            "MatMul",
            13,
            vec![],
            &[Some(&f32t(&a)), Some(&f32t(&b))],
            false,
        )
    });
    let (a, b) = (
        rng.tensor(&[4, 300, 384], 1.0),
        rng.tensor(&[384, 384], 1.0),
    );
    same_bits_on_any_pool("MatMul shared B", || {
        run(
            "MatMul",
            13,
            vec![],
            &[Some(&f32t(&a)), Some(&f32t(&b))],
            false,
        )
    });

    let (a, b, c) = (
        rng.tensor(&[1, 2048], 1.0),
        rng.tensor(&[512, 2048], 1.0),
        rng.tensor(&[512], 1.0),
    );
    same_bits_on_any_pool("Gemm m=1", || gemm_case(&a, &b, Some(&c), 0.5, 2.0, false));

    let (x, w) = (
        rng.tensor(&[1, 64, 32, 32], 1.0),
        rng.tensor(&[128, 16, 3, 3], 0.5),
    );
    let bias: Vec<f32> = (0..128).map(|_| rng.uniform(1.0)).collect();
    same_bits_on_any_pool("grouped Conv", || grouped_conv_case(&x, &w, &bias, 4));

    let x = rng.tensor(&[4, 300, 256], 3.0);
    let s: Vec<f32> = (0..256).map(|_| rng.uniform(2.0)).collect();
    let bias: Vec<f32> = (0..256).map(|_| rng.uniform(1.0)).collect();
    same_bits_on_any_pool("LayerNormalization", || layer_norm_case(&x, &s, &bias));
}

/// A Gemm with one row of A and a constant B (`transB`, AuraFace's head) takes the gemv
/// branch, reading B and C in the initializers' own buffers.
///
/// The output must be the gemv branch's bits (on aarch64, `Sgemm`'s over the B packed at
/// load): sgemm, the path it replaced, sums in another order and differs at k = 4096, so this
/// fails if the branch is skipped. The copy count
/// guards that the session's hand-off of A, B and C to this path stays copy-free (no
/// `into_owned` or `standard()` copy). It is a regression guard only: the old sgemm path made
/// no counted copy here either, as every operand is already in standard layout.
#[test]
fn gemm_m1_has_no_operand_copy() {
    let _copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng(5);
    let (k, n) = (4096, 128);
    let b = Tensor::F32(rng.tensor(&[n, k], 1.0));
    let c = Tensor::F32(rng.tensor(&[n], 1.0));
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![NodeProto {
            input: vec!["a".into(), "b".into(), "c".into()],
            output: vec!["y".into()],
            op_type: "Gemm".into(),
            attribute: vec![attr_i("transB", 1)],
            ..Default::default()
        }],
        input: vec![vi("a")],
        output: vec![vi("y")],
        initializer: vec![b.to_proto("b"), c.to_proto("c")],
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(graph),
        ..Default::default()
    };
    let session = Session::new(model).expect("valid model");
    let a = Tensor::F32(rng.tensor(&[1, k], 1.0));
    let before = ops::copied_elements();
    let out = session
        .run(vec![("a".to_string(), a.clone())])
        .expect("run");
    assert_eq!(
        ops::copied_elements() - before,
        0,
        "Gemm m=1 copied an operand"
    );
    let (Tensor::F32(y), Tensor::F32(a), Tensor::F32(b), Tensor::F32(c)) = (&out[0].1, &a, &b, &c)
    else {
        panic!("F32 tensors")
    };
    // On aarch64 the constant B is packed at load and the product runs on `Sgemm`, measured
    // faster than the gemv branch (Task 8e).
    let want = if cfg!(target_arch = "aarch64") {
        let mut want = c.as_slice().expect("standard").to_vec();
        let packed = turbonnx_cpu::PackedF32::new(b.as_slice().expect("standard"), k, n, true)
            .expect("pack");
        turbonnx_cpu::Sgemm {
            m: 1,
            n,
            k,
            alpha: 1.0,
            a: turbonnx_cpu::MatA {
                data: a.as_slice().expect("standard"),
                ld: k,
                trans: false,
            },
            b: turbonnx_cpu::MatB::Packed(&packed),
            beta: 1.0,
            epilogue: None,
            parallel: true,
        }
        .run(&mut want, n)
        .expect("sgemm");
        ArrayD::from_shape_vec(IxDyn(&[1, n]), want).expect("shape")
    } else {
        gemv_branch(a, b, Some(c), 1.0, 1.0)
    };
    assert_bits("Gemm m=1 through the session", y, &want);
}

// ---------------------------------------------------------------------------
// DynamicQuantizeLinear and MaxPool (Task 8b).

/// turbonnx-onnx's DynamicQuantizeLinear at 2015828: one scalar pass for the range (NEON lanes
/// over the first `len - len % 4` values, where a NaN sticks, then a `std::min`/`std::max`
/// tail that skips one), then one scalar pass to quantise.
fn dql_previous(x: &ArrayD<f32>) -> (Vec<u8>, f32, u8) {
    let cpp_min = |a: f32, b: f32| if b < a { b } else { a };
    let cpp_max = |a: f32, b: f32| if a < b { b } else { a };
    let lanes_end = x.len() - x.len() % 4;
    let (mut min, mut max) = (f32::MAX, f32::MIN);
    for (i, &v) in x.iter().enumerate() {
        if i < lanes_end {
            if min.is_nan() || v.is_nan() {
                (min, max) = (f32::NAN, f32::NAN);
            } else {
                (min, max) = (min.min(v), max.max(v));
            }
        } else {
            (min, max) = (cpp_min(min, v), cpp_max(max, v));
        }
    }
    let min = cpp_min(min, 0.0);
    let max = cpp_max(max, 0.0);
    let scale = if max == min { 1.0 } else { (max - min) / 255.0 };
    let initial_zero_point = 0.0 - min / scale;
    let zp = cpp_max(0.0, cpp_min(255.0, initial_zero_point)).round_ties_even() as u8;
    let zpf = f32::from(zp);
    let y = x
        .iter()
        .map(|&v| ((v / scale).max(-zpf).min(255.0 - zpf).round_ties_even() + zpf) as u8)
        .collect();
    (y, scale, zp)
}

/// DynamicQuantizeLinear through `run_op`: the U8 output in logical order, the scale, the zero
/// point.
fn dql_case(x: &ArrayD<f32>) -> (Vec<u8>, f32, u8) {
    let proto = NodeProto {
        input: vec!["x".into()],
        output: vec!["y".into(), "s".into(), "z".into()],
        op_type: "DynamicQuantizeLinear".into(),
        ..Default::default()
    };
    let node = Node::new("DynamicQuantizeLinear", 11, &proto);
    let x = f32t(x);
    let out = run_op(&node, vec![Some(Cow::Borrowed(&x))]).expect("DynamicQuantizeLinear");
    match &out[..] {
        [Tensor::U8(y), Tensor::F32(s), Tensor::U8(z)] => (
            y.iter().copied().collect(),
            s.first().copied().expect("scale"),
            z.first().copied().expect("zero point"),
        ),
        other => panic!("DynamicQuantizeLinear gave {other:?}"),
    }
}

fn assert_dql(label: &str, got: &(Vec<u8>, f32, u8), want: &(Vec<u8>, f32, u8)) {
    assert_eq!(
        got.1.to_bits(),
        want.1.to_bits(),
        "{label}: scale {} vs {}",
        got.1,
        want.1
    );
    assert_eq!(got.2, want.2, "{label}: zero point");
    assert_eq!(got.0.len(), want.0.len(), "{label}: length");
    if let Some(i) = (0..got.0.len()).find(|&i| got.0[i] != want.0[i]) {
        panic!("{label} at {i}: got {}, want {}", got.0[i], want.0[i]);
    }
}

/// Seeded inputs of every length class (empty, tail only, whole lanes, lanes plus a tail,
/// above the threading threshold), each with NaN, infinities, signed zeros, one repeated value
/// and values on rounding ties, bit for bit against the previous kernel on 1, 8 and 3
/// threads.
#[test]
fn dql_matches_previous() {
    let mut rng = Rng(8);
    let lens = [
        0usize, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 1000, 131_072, 131_075, 300_001,
    ];
    for &len in &lens {
        let random: Vec<f32> = (0..len).map(|_| rng.uniform(6.0)).collect();
        let mut cases: Vec<(String, Vec<f32>)> = vec![
            ("random".into(), random.clone()),
            ("all equal".into(), vec![3.5; len]),
            ("all +0".into(), vec![0.0; len]),
            ("all -0".into(), vec![-0.0; len]),
            (
                "all positive".into(),
                random.iter().map(|v| v.abs() + 1.0).collect(),
            ),
            (
                "all negative".into(),
                random.iter().map(|v| -v.abs() - 1.0).collect(),
            ),
            ("all +inf".into(), vec![f32::INFINITY; len]),
            (
                "signed zeros".into(),
                (0..len)
                    .map(|i| if i % 3 == 0 { -0.0 } else { 0.0 })
                    .collect(),
            ),
            // Multiples of 255 / 510: x / scale lands on .5 ties.
            (
                "ties".into(),
                (0..len).map(|i| (i % 511) as f32 / 2.0 - 64.0).collect(),
            ),
        ];
        for (at, what) in [
            (0, "first"),
            (len / 2, "middle"),
            (len.wrapping_sub(1), "last"),
        ] {
            if len == 0 {
                break;
            }
            for (v, name) in [
                (f32::NAN, "NaN"),
                (f32::INFINITY, "+inf"),
                (f32::NEG_INFINITY, "-inf"),
            ] {
                let mut x = random.clone();
                x[at] = v;
                cases.push((format!("{name} {what}"), x));
            }
        }
        for (label, data) in cases {
            let x = ArrayD::from_shape_vec(IxDyn(&[len]), data).expect("shape");
            let label = format!("DynamicQuantizeLinear {label}, len {len}");
            let want = dql_previous(&x);
            let one = pool(1).install(|| dql_case(&x));
            assert_dql(&label, &one, &want);
            for threads in [8, 3] {
                let got = pool(threads).install(|| dql_case(&x));
                assert_dql(&format!("{label} at {threads} threads"), &got, &want);
            }
        }
    }
    // A transposed view: not standard layout, read in logical order.
    // A transposed view (read in place, in logical order), also with a NaN first in the
    // lanes part and last, in the tail (148,037 values: a tail of one).
    let x = rng.tensor(&[37, 4001], 2.0).reversed_axes();
    for at in [None, Some(0), Some(x.len() - 1)] {
        let mut x = x.clone();
        if let Some(v) = at.and_then(|at| x.iter_mut().nth(at)) {
            *v = f32::NAN;
        }
        assert!(!x.is_standard_layout());
        let label = format!("DynamicQuantizeLinear transposed, NaN at {at:?}");
        assert_dql(&label, &dql_case(&x), &dql_previous(&x));
    }
}

/// MaxPool's rule for one output, as the general N-d MaxPool computes it: `maximum` over the
/// window's in-bounds values from `-inf` (NaN wins as the canonical NaN, `-0 < +0`), and
/// `f32::MIN` for a window with none.
fn maxpool_previous(
    x: &ArrayD<f32>,
    out_shape: &[usize],
    (k, s, d): ([usize; 2], [usize; 2], [usize; 2]),
    pad_head: [usize; 2],
) -> ArrayD<f32> {
    let (h, w) = (x.shape()[2], x.shape()[3]);
    // Undilated: IEEE `maximum` (NaN sticks, -0 < +0). Dilated: ORT's first-wins scan, where
    // a later value wins only if it is greater, so a NaN counts only when it comes first.
    let dilated = d.iter().any(|&d| d > 1);
    let maximum = |a: Option<f32>, b: f32| match a {
        None => b,
        Some(a) if dilated => {
            if b > a {
                b
            } else {
                a
            }
        }
        Some(a) if a.is_nan() || b.is_nan() => f32::NAN,
        Some(a) if b > a || (b == a && a == 0.0 && a.is_sign_negative()) => b,
        Some(a) => a,
    };
    ArrayD::from_shape_fn(IxDyn(out_shape), |i| {
        let (n, c, oy, ox) = (i[0], i[1], i[2], i[3]);
        let mut acc = None;
        for ky in 0..k[0] {
            let iy = (oy * s[0] + ky * d[0]) as isize - pad_head[0] as isize;
            for kx in 0..k[1] {
                let ix = (ox * s[1] + kx * d[1]) as isize - pad_head[1] as isize;
                if (0..h as isize).contains(&iy) && (0..w as isize).contains(&ix) {
                    acc = Some(maximum(acc, x[[n, c, iy as usize, ix as usize]]));
                }
            }
        }
        acc.unwrap_or(f32::MIN)
    })
}

/// MaxPool with no leading pad reads its input in place (no padded copy): bit for bit against
/// the general rule, on 1, 8 and 3 threads, over widths that end on and off a vector,
/// trailing pads, strides, dilations, ceil mode and inputs with NaN, infinities and signed
/// zeros. Leading pads (the padded copy) stay covered alongside.
#[test]
fn maxpool_in_place_matches_previous() {
    let mut rng = Rng(12);
    // (x shape, kernel, strides, dilations, pads [top, left, bottom, right], ceil_mode)
    type Case = (
        [usize; 4],
        [usize; 2],
        [usize; 2],
        [usize; 2],
        [usize; 4],
        i64,
    );
    let mut cases: Vec<Case> = vec![
        ([1, 8, 33, 37], [2, 2], [1, 1], [1, 1], [0, 0, 1, 1], 0),
        ([1, 4, 20, 21], [2, 2], [2, 2], [1, 1], [0, 0, 0, 0], 0),
        ([1, 3, 19, 23], [2, 2], [2, 2], [1, 1], [0, 0, 1, 1], 0),
        ([1, 2, 5, 5], [2, 2], [2, 2], [1, 1], [0, 0, 0, 0], 1),
        ([1, 2, 7, 9], [3, 3], [2, 2], [1, 1], [0, 0, 0, 0], 1),
        ([2, 3, 17, 29], [3, 3], [1, 1], [1, 1], [0, 0, 2, 2], 0),
        ([1, 3, 18, 31], [2, 3], [1, 2], [1, 2], [0, 0, 1, 2], 0),
        ([1, 3, 18, 31], [1, 2], [1, 1], [1, 1], [0, 0, 0, 1], 0),
        ([1, 3, 18, 40], [2, 2], [3, 3], [1, 1], [0, 0, 1, 1], 0),
        ([1, 3, 18, 31], [2, 2], [1, 1], [1, 1], [1, 1, 0, 0], 0),
        ([1, 3, 18, 31], [3, 3], [2, 2], [1, 1], [1, 1, 1, 1], 0),
        // A leading pad on one axis only: the padded copy.
        ([1, 3, 18, 31], [2, 2], [1, 1], [1, 1], [0, 1, 1, 0], 0),
        ([1, 3, 18, 31], [2, 2], [2, 2], [1, 1], [1, 0, 0, 1], 0),
        // Threaded by planes, then by bands of rows (at stride 1 and 2).
        ([2, 64, 40, 44], [2, 2], [1, 1], [1, 1], [0, 0, 1, 1], 0),
        ([1, 2, 300, 301], [2, 2], [1, 1], [1, 1], [0, 0, 1, 1], 0),
        ([1, 2, 301, 300], [2, 2], [2, 2], [1, 1], [0, 0, 1, 1], 0),
        ([1, 2, 601, 600], [2, 2], [2, 2], [1, 1], [0, 0, 1, 1], 0),
    ];
    for w in 1..14 {
        for h in 1..5 {
            cases.push(([1, 2, h, w], [2, 2], [1, 1], [1, 1], [0, 0, 1, 1], 0));
            cases.push(([1, 2, h, w], [2, 2], [2, 2], [1, 1], [0, 0, 1, 1], 0));
        }
    }
    let specials = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -0.0];
    for (shape, k, s, d, pads, ceil) in cases {
        let mut x = rng.tensor(&shape, 4.0);
        for (i, v) in x.iter_mut().enumerate() {
            if rng.next().is_multiple_of(23) {
                *v = specials[i % specials.len()];
            }
        }
        let attrs = || {
            vec![
                attr_ints("kernel_shape", &[k[0] as i64, k[1] as i64]),
                attr_ints("strides", &[s[0] as i64, s[1] as i64]),
                attr_ints("dilations", &[d[0] as i64, d[1] as i64]),
                attr_ints("pads", &pads.map(|p| p as i64)),
                attr_i("ceil_mode", ceil),
            ]
        };
        let label = format!("MaxPool {shape:?} k{k:?} s{s:?} d{d:?} pads{pads:?} ceil {ceil}");
        let case = || run("MaxPool", 12, attrs(), &[Some(&f32t(&x))], false);
        let in_place = turbonnx_cpu::in_place_max_pools();
        let got = case();
        // The direct 2-D kernel (no dilation, no ceil mode), no leading pad, and not the
        // separable way (NEON, at the `neon` ISA level and above: stride <= 2 and more taps
        // than kh + kw): read in place.
        let separable = cfg!(target_arch = "aarch64")
            && turbonnx_cpu::isa::caps().neon
            && s[1] <= 2
            && k[0] * k[1] > k[0] + k[1];
        let want_in_place = pads[0] == 0 && pads[1] == 0 && d == [1, 1] && ceil == 0 && !separable;
        assert_eq!(
            turbonnx_cpu::in_place_max_pools() - in_place,
            u64::from(want_in_place),
            "{label}: read in place"
        );
        let want = maxpool_previous(&x, got.shape(), (k, s, d), [pads[0], pads[1]]);
        assert_bits(&label, &got, &want);
        same_bits_on_any_pool(&label, case);
    }
    // The probe counts this thread's pools only: an in-place pool on another thread meanwhile
    // leaves it where it was.
    let before = turbonnx_cpu::in_place_max_pools();
    std::thread::spawn(|| {
        let x = Rng(5).tensor(&[1, 2, 8, 8], 4.0);
        let attrs = vec![
            attr_ints("kernel_shape", &[2, 2]),
            attr_ints("strides", &[2, 2]),
            attr_ints("pads", &[0, 0, 1, 1]),
        ];
        run("MaxPool", 12, attrs, &[Some(&f32t(&x))], false);
        assert!(
            turbonnx_cpu::in_place_max_pools() > 0,
            "the other thread's pool ran in place"
        );
    })
    .join()
    .expect("pool thread");
    assert_eq!(
        turbonnx_cpu::in_place_max_pools(),
        before,
        "another thread's pool counted here"
    );
}

// ---------------------------------------------------------------------------
// Task 8c: BatchNormalization, Transpose, Slice and a k-bound Conv.

/// One node through `ops::run_op`, any output type.
fn run_any(
    op: &str,
    opset: i64,
    attrs: Vec<AttributeProto>,
    inputs: &[Option<&Tensor>],
    owned: bool,
) -> Tensor {
    let proto = NodeProto {
        input: (0..inputs.len())
            .map(|i| {
                if inputs[i].is_some() {
                    format!("in{i}")
                } else {
                    String::new()
                }
            })
            .collect(),
        output: vec!["out".to_string()],
        op_type: op.to_string(),
        attribute: attrs,
        ..Default::default()
    };
    let node = Node::new(op, opset, &proto);
    let inputs = inputs
        .iter()
        .map(|t| {
            t.map(|t| {
                if owned {
                    Cow::Owned(t.clone())
                } else {
                    Cow::Borrowed(t)
                }
            })
        })
        .collect();
    let mut out = run_op(&node, inputs).unwrap_or_else(|e| panic!("{op}: {e}"));
    out.remove(0)
}

fn tensor_bytes(t: &Tensor) -> Vec<u8> {
    t.to_pb_bytes("t")
}

/// The general inference-mode BatchNormalization arithmetic (`batch_norm_f32` at 29fbf53).
fn batch_norm_previous(x: &ArrayD<f32>, p: [&[f32]; 4], eps: f32) -> ArrayD<f32> {
    let [scale, bias, mean, var] = p;
    let (n, c) = (x.shape()[0], x.shape()[1]);
    let ss: usize = x.shape()[2..].iter().product();
    let xf: Vec<f32> = x.iter().copied().collect();
    let mut y = vec![0.0f32; xf.len()];
    for nn in 0..n {
        for cc in 0..c {
            let base = (nn * c + cc) * ss;
            let inv_std = 1.0f32 / (var[cc] + eps).sqrt();
            let new_scale = inv_std * scale[cc];
            let new_bias = bias[cc] - mean[cc] * new_scale;
            for s in 0..ss {
                y[base + s] = xf[base + s] * new_scale + new_bias;
            }
        }
    }
    ArrayD::from_shape_vec(IxDyn(x.shape()), y).unwrap()
}

/// The fast inference path, owned (in place) and lent, gives the general formula's bits:
/// rank 2 to 5, N = 0, sizes above and below the threading threshold (rank 2 in whole-row
/// tasks, a plane longer than a task), NaN/inf/-0 in X, a zero variance, an explicit
/// epsilon, opset 9 and 15; on pools of 1, 8 and 3 threads. A transposed X, an F64 X and
/// training mode (three outputs, batch statistics) take the general kernel.
#[test]
fn bn_fast_matches_previous() {
    let mut rng = Rng(31);
    let shapes: [&[usize]; 9] = [
        &[4, 7],
        &[0, 3, 4, 4],
        &[70001, 9],
        &[1, 2, 700, 500],
        &[1, 3, 5],
        &[2, 16, 33, 35],
        &[1, 64, 128, 80],
        &[1, 5, 2, 3, 4],
        &[3, 1, 1, 1],
    ];
    for (si, shape) in shapes.iter().enumerate() {
        let c = shape[1];
        let mut x = rng.tensor(shape, 3.0);
        if let Some(v) = x.as_slice_mut() {
            for (i, s) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0]
                .into_iter()
                .enumerate()
            {
                if i < v.len() {
                    v[i * 7 % v.len()] = s;
                }
            }
        }
        let scale = rng.tensor(&[c], 2.0);
        let bias = rng.tensor(&[c], 1.0);
        let mean = rng.tensor(&[c], 1.0);
        let mut var = rng.tensor(&[c], 1.0).mapv(f32::abs);
        var[[0]] = 0.0;
        for (opset, eps) in [(9, None), (15, Some(1e-3f32))] {
            let attrs: Vec<AttributeProto> =
                eps.map(|e| attr_f("epsilon", e)).into_iter().collect();
            let want = batch_norm_previous(
                &x,
                [
                    scale.as_slice().unwrap(),
                    bias.as_slice().unwrap(),
                    mean.as_slice().unwrap(),
                    var.as_slice().unwrap(),
                ],
                eps.unwrap_or(1e-5),
            );
            let inputs = [
                Some(f32t(&x)),
                Some(f32t(&scale)),
                Some(f32t(&bias)),
                Some(f32t(&mean)),
                Some(f32t(&var)),
            ];
            let refs: Vec<Option<&Tensor>> = inputs.iter().map(Option::as_ref).collect();
            for owned in [false, true] {
                same_bits_on_any_pool(&format!("bn {si} opset {opset} owned {owned}"), || {
                    let got = run("BatchNormalization", opset, attrs.clone(), &refs, owned);
                    assert_bits(&format!("bn {si} opset {opset} owned {owned}"), &got, &want);
                    got
                });
            }
        }
    }
    // A transposed X (not standard layout) takes the general kernel: same formula.
    let x = rng.tensor(&[2, 3, 4, 5], 1.0);
    let xt = x.view().permuted_axes(IxDyn(&[0, 1, 3, 2])).to_owned();
    let xt = xt.view().permuted_axes(IxDyn(&[0, 1, 3, 2])).to_owned();
    assert!(
        !xt.view()
            .permuted_axes(IxDyn(&[0, 1, 3, 2]))
            .is_standard_layout()
    );
    let p: Vec<ArrayD<f32>> = (0..4)
        .map(|_| rng.tensor(&[3], 1.0).mapv(f32::abs))
        .collect();
    let strided = Tensor::F32(xt.view().permuted_axes(IxDyn(&[0, 1, 3, 2])).to_owned());
    let refs = [
        Some(&strided),
        Some(&f32t(&p[0])),
        Some(&f32t(&p[1])),
        Some(&f32t(&p[2])),
        Some(&f32t(&p[3])),
    ];
    let refs: Vec<Option<&Tensor>> = refs.into_iter().collect();
    let Tensor::F32(sx) = &strided else {
        unreachable!()
    };
    let want = batch_norm_previous(
        &sx.as_standard_layout().into_owned(),
        [
            p[0].as_slice().unwrap(),
            p[1].as_slice().unwrap(),
            p[2].as_slice().unwrap(),
            p[3].as_slice().unwrap(),
        ],
        1e-5,
    );
    assert_bits(
        "bn strided",
        &run("BatchNormalization", 15, vec![], &refs, false),
        &want,
    );

    // An F64 X: the same formula in f64, epsilon widened from the f32 attribute.
    let x = rng.tensor(&[2, 3, 4, 5], 2.0).mapv(f64::from);
    let p: Vec<ArrayD<f64>> = (0..4)
        .map(|_| rng.tensor(&[3], 1.0).mapv(|v| f64::from(v.abs())))
        .collect();
    let ts: Vec<Tensor> = std::iter::once(&x)
        .chain(&p)
        .map(|a| Tensor::F64(a.clone()))
        .collect();
    let refs: Vec<Option<&Tensor>> = ts.iter().map(Some).collect();
    let Tensor::F64(got) = run_any("BatchNormalization", 15, vec![], &refs, true) else {
        panic!("bn f64: F64 in, F64 out")
    };
    for (i, (g, xv)) in got.iter().zip(x.iter()).enumerate() {
        let k = i / 20 % 3;
        let sk = 1.0f64 / (p[3][k] + f64::from(1e-5f32)).sqrt() * p[0][k];
        let want = xv * sk + (p[1][k] - p[2][k] * sk);
        assert_eq!(g.to_bits(), want.to_bits(), "bn f64 at {i}");
    }

    // Training mode: Y from the batch's own mean and (population) variance, then the
    // momentum-blended running mean and variance.
    let x = rng.tensor(&[2, 3, 4, 5], 2.0);
    let p: Vec<ArrayD<f32>> = (0..4)
        .map(|_| rng.tensor(&[3], 1.0).mapv(f32::abs))
        .collect();
    let (mut bm, mut bv) = (vec![0.0f32; 3], vec![0.0f32; 3]);
    for (i, v) in x.iter().enumerate() {
        bm[i / 20 % 3] += v;
    }
    bm.iter_mut().for_each(|m| *m /= 40.0);
    for (i, v) in x.iter().enumerate() {
        let d = v - bm[i / 20 % 3];
        bv[i / 20 % 3] += d * d;
    }
    bv.iter_mut().for_each(|v| *v /= 40.0);
    let want = batch_norm_previous(
        &x,
        [p[0].as_slice().unwrap(), p[1].as_slice().unwrap(), &bm, &bv],
        1e-5,
    );
    let proto = NodeProto {
        input: (0..5).map(|i| format!("in{i}")).collect(),
        output: vec!["y".into(), "rm".into(), "rv".into()],
        op_type: "BatchNormalization".into(),
        attribute: vec![attr_i("training_mode", 1), attr_f("momentum", 0.9)],
        ..Default::default()
    };
    let node = Node::new("BatchNormalization", 15, &proto);
    let ts: Vec<Tensor> = std::iter::once(&x).chain(&p).map(f32t).collect();
    let out =
        run_op(&node, ts.into_iter().map(|t| Some(Cow::Owned(t))).collect()).expect("bn training");
    let [Tensor::F32(y), Tensor::F32(rm), Tensor::F32(rv)] = out.as_slice() else {
        panic!("bn training: three F32 outputs, got {}", out.len())
    };
    assert_bits("bn training y", y, &want);
    for k in 0..3 {
        assert_eq!(
            rm[k].to_bits(),
            (p[2][k] * 0.9 + bm[k] * (1.0 - 0.9)).to_bits()
        );
        assert_eq!(
            rv[k].to_bits(),
            (p[3][k] * 0.9 + bv[k] * (1.0 - 0.9)).to_bits()
        );
    }
}

/// The ndarray copy Transpose used at 29fbf53.
fn transpose_previous(t: &Tensor, perm: &[usize]) -> Tensor {
    macro_rules! tp {
        ($a:expr, $v:ident) => {
            Tensor::$v(
                $a.view()
                    .permuted_axes(IxDyn(perm))
                    .as_standard_layout()
                    .into_owned(),
            )
        };
    }
    match t {
        Tensor::F32(a) => tp!(a, F32),
        Tensor::I64(a) => tp!(a, I64),
        Tensor::U8(a) => tp!(a, U8),
        Tensor::Bool(a) => tp!(a, Bool),
        other => panic!("{other:?}"),
    }
}

/// Every permutation of rank 1 to 4 (and some of rank 5 and 6) on shapes with size-1, size-0
/// and odd sizes, plus large shapes past the threading threshold (the tiled and the row-copy
/// layouts), in F32, I64, U8 and Bool, on pools of 1, 8 and 3 threads: the same bytes as the
/// ndarray copy. A non-standard-layout input takes the ndarray path.
#[test]
fn transpose_matches_previous() {
    fn perms(n: usize) -> Vec<Vec<usize>> {
        if n == 0 {
            return vec![vec![]];
        }
        let mut out = Vec::new();
        for p in perms(n - 1) {
            for i in 0..=p.len() {
                let mut q = p.clone();
                q.insert(i, n - 1);
                out.push(q);
            }
        }
        out
    }
    let mut rng = Rng(41);
    let shapes: Vec<Vec<usize>> = vec![
        vec![7],
        vec![3, 5],
        vec![1, 9],
        vec![0, 4],
        vec![2, 3, 4],
        vec![5, 1, 17],
        vec![2, 3, 1, 5],
        vec![3, 17, 19, 2],
        vec![1, 33, 29, 31],
        vec![1, 64, 96, 96],
        vec![8, 512, 64],
        vec![2, 3, 2, 3, 2],
        vec![1, 2, 3, 1, 4, 5],
    ];
    for shape in &shapes {
        let n: usize = shape.iter().product();
        let f = rng.tensor(shape, 1.0);
        let i = ArrayD::from_shape_vec(IxDyn(shape), (0..n as i64).map(|v| v * 7 - 3).collect())
            .unwrap();
        let u =
            ArrayD::from_shape_vec(IxDyn(shape), (0..n).map(|v| (v * 13 % 251) as u8).collect())
                .unwrap();
        let b = ArrayD::from_shape_vec(IxDyn(shape), (0..n).map(|v| v % 3 == 0).collect()).unwrap();
        let mut ps = perms(shape.len());
        if shape.len() > 4 {
            ps.truncate(12);
            ps.push((0..shape.len()).rev().collect());
        }
        if n > 100_000 {
            ps.retain(|p| {
                p.len() < 4
                    || p == &[0, 2, 3, 1]
                    || p == &[0, 3, 1, 2]
                    || p == &[0, 2, 1, 3]
                    || p == &[3, 2, 1, 0]
            });
        }
        for p in ps {
            let attrs = vec![attr_ints(
                "perm",
                &p.iter().map(|&a| a as i64).collect::<Vec<_>>(),
            )];
            for t in [
                Tensor::F32(f.clone()),
                Tensor::I64(i.clone()),
                Tensor::U8(u.clone()),
                Tensor::Bool(b.clone()),
            ] {
                let want = tensor_bytes(&transpose_previous(&t, &p));
                for threads in [1, 8, 3] {
                    let got = pool(threads)
                        .install(|| run_any("Transpose", 13, attrs.clone(), &[Some(&t)], false));
                    assert!(
                        tensor_bytes(&got) == want,
                        "{shape:?} perm {p:?} {:?} at {threads} threads",
                        t.dtype()
                    );
                }
            }
        }
    }
    // A non-standard-layout input.
    let a = rng.tensor(&[4, 6, 5], 1.0);
    let strided = Tensor::F32(a.view().permuted_axes(IxDyn(&[2, 0, 1])).to_owned());
    let got = run_any(
        "Transpose",
        13,
        vec![attr_ints("perm", &[1, 2, 0])],
        &[Some(&strided)],
        false,
    );
    assert!(tensor_bytes(&got) == tensor_bytes(&transpose_previous(&strided, &[1, 2, 0])));
}

/// The select-per-axis Slice used at 29fbf53, from the resolved `(start, end, step)`.
fn slice_previous(a: &ArrayD<f32>, resolved: &[(i64, i64, i64)]) -> ArrayD<f32> {
    let mut out = a.clone();
    for (axis, &(start, end, step)) in resolved.iter().enumerate() {
        let mut idx = Vec::new();
        let mut cur = start;
        while (step > 0 && cur < end) || (step < 0 && cur > end) {
            idx.push(cur as usize);
            cur += step;
        }
        out = out.select(ndarray::Axis(axis), &idx);
    }
    out
}

/// ONNX Slice's clamping, for the reference: `(start, end, step)` per axis.
fn slice_resolve(
    shape: &[usize],
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Vec<(i64, i64, i64)> {
    let mut r: Vec<(i64, i64, i64)> = shape.iter().map(|&d| (0, d as i64, 1)).collect();
    for i in 0..starts.len() {
        let axis = if axes[i] < 0 {
            axes[i] + shape.len() as i64
        } else {
            axes[i]
        } as usize;
        let dim = shape[axis] as i64;
        if dim == 0 {
            r[axis] = (0, 0, 1);
            continue;
        }
        let step = steps[i].clamp(-dim, dim);
        let mut start = starts[i];
        if start < 0 {
            start = start.saturating_add(dim);
        }
        start = if step < 0 {
            start.clamp(0, dim - 1)
        } else {
            start.clamp(0, dim)
        };
        let mut end = ends[i];
        if end == i64::MAX || end == i64::from(i32::MAX) {
            end = if step < 0 { -1 } else { dim };
        } else {
            if end < 0 {
                end = end.saturating_add(dim);
            }
            end = if step < 0 {
                end.clamp(-1, dim)
            } else {
                end.clamp(0, dim)
            };
        }
        r[axis] = (start, end, step);
    }
    r
}

/// Positive and negative steps, negative and out-of-range starts/ends, the INT64_MAX end, an
/// empty result, a size-0 axis, rank 1 to 4, sizes past the threading threshold: the same bits
/// as the select-based slice, on pools of 1, 8 and 3 threads. A non-standard-layout input takes
/// the select path.
#[test]
fn slice_matches_previous() {
    let mut rng = Rng(51);
    let i64t =
        |v: &[i64]| Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[v.len()]), v.to_vec()).unwrap());
    type Case = (Vec<usize>, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>);
    let cases: Vec<Case> = vec![
        (vec![10], vec![2], vec![8], vec![0], vec![1]),
        (vec![10], vec![-1], vec![i64::MIN], vec![0], vec![-3]),
        (vec![10], vec![12], vec![-20], vec![0], vec![-1]),
        (
            vec![6, 7],
            vec![1, -5],
            vec![i64::MAX, 6],
            vec![0, 1],
            vec![2, 1],
        ),
        (vec![6, 7], vec![5, 0], vec![0, 7], vec![0, 1], vec![-2, 3]),
        (vec![6, 0], vec![0], vec![3], vec![1], vec![1]),
        (
            vec![4, 5, 6],
            vec![3, 3],
            vec![3, 1],
            vec![0, 2],
            vec![1, 1],
        ),
        (
            vec![2, 3, 17, 19],
            vec![0, 1, 0],
            vec![1, 3, 19],
            vec![0, 1, 3],
            vec![1, 1, 2],
        ),
        (
            vec![1, 256, 64, 64],
            vec![0, 128],
            vec![1, 256],
            vec![0, 1],
            vec![1, 1],
        ),
        (
            vec![1, 64, 128, 128],
            vec![127, 0],
            vec![i64::MIN, 128],
            vec![-1, -2],
            vec![-1, 1],
        ),
        (vec![1, 300, 2048], vec![1], vec![300], vec![1], vec![1]),
        (
            vec![1, 300, 2048],
            vec![0, 7],
            vec![i64::MAX, 2048],
            vec![1, 2],
            vec![3, 2],
        ),
    ];
    for (ci, (shape, starts, ends, axes, steps)) in cases.iter().enumerate() {
        let x = rng.tensor(shape, 1.0);
        let want = slice_previous(&x, &slice_resolve(shape, starts, ends, axes, steps));
        let ins = [f32t(&x), i64t(starts), i64t(ends), i64t(axes), i64t(steps)];
        let refs: Vec<Option<&Tensor>> = ins.iter().map(Some).collect();
        same_bits_on_any_pool(&format!("slice case {ci}"), || {
            let got = run("Slice", 13, vec![], &refs, false);
            assert_bits(&format!("slice case {ci}"), &got, &want);
            got
        });
    }
    // A non-standard-layout input.
    let a = rng.tensor(&[5, 6, 7], 1.0);
    let strided = a.view().permuted_axes(IxDyn(&[2, 0, 1])).to_owned();
    let strided = Tensor::F32(strided.view().permuted_axes(IxDyn(&[1, 2, 0])).to_owned());
    let Tensor::F32(sa) = &strided else {
        unreachable!()
    };
    let want = slice_previous(sa, &slice_resolve(&[5, 6, 7], &[1], &[-1], &[2], &[2]));
    let ins = [i64t(&[1]), i64t(&[-1]), i64t(&[2]), i64t(&[2])];
    let got = run(
        "Slice",
        13,
        vec![],
        &[
            Some(&strided),
            Some(&ins[0]),
            Some(&ins[1]),
            Some(&ins[2]),
            Some(&ins[3]),
        ],
        false,
    );
    assert_bits("slice strided", &got, &want);
}

/// A k-bound Conv (kernel_dim 1024 * 3 * 3 = 9216, 8 x 16 outputs: one tile, one gemm call
/// over the whole sum; a fixed k-split was measured and dropped, see the 8c report): the same
/// bits at 1, 8 and 3 threads, and within the node bar of an f64 reference.
#[test]
fn k_bound_conv_is_thread_invariant() {
    let mut rng = Rng(61);
    let (c, m, h, w) = (1024usize, 8usize, 4usize, 4usize);
    let x = rng.tensor(&[1, c, h, w], 1.0);
    let wt = rng.tensor(&[m, c, 3, 3], 0.05);
    let b = rng.tensor(&[m], 1.0);
    let attrs = vec![attr_ints("pads", &[1, 1, 1, 1])];
    let ins = [f32t(&x), f32t(&wt), f32t(&b)];
    let refs: Vec<Option<&Tensor>> = ins.iter().map(Some).collect();
    let got = pool(1).install(|| run("Conv", 11, attrs.clone(), &refs, false));
    same_bits_on_any_pool("k-bound conv", || {
        run("Conv", 11, attrs.clone(), &refs, false)
    });
    // f64 reference.
    let (xs, ws) = (x.as_slice().unwrap(), wt.as_slice().unwrap());
    for o in 0..m {
        for oy in 0..h {
            for ox in 0..w {
                let mut s = f64::from(b[[o]]);
                for ci in 0..c {
                    for ky in 0..3 {
                        for kx in 0..3 {
                            let (iy, ix) = (oy as i64 + ky - 1, ox as i64 + kx - 1);
                            if iy < 0 || ix < 0 || iy >= h as i64 || ix >= w as i64 {
                                continue;
                            }
                            s += f64::from(xs[(ci * h + iy as usize) * w + ix as usize])
                                * f64::from(ws[((o * c + ci) * 3 + ky as usize) * 3 + kx as usize]);
                        }
                    }
                }
                let g = got[[0, o, oy, ox]];
                assert!(
                    (f64::from(g) - s).abs() <= 1e-5 + 1e-3 * s.abs(),
                    "({o}, {oy}, {ox}): {g} vs {s}"
                );
            }
        }
    }
}

/// A binary op with a strided F32 operand (the memory order a Concat or Transpose can leave)
/// gives the values the per-element general path gives: Add, Sub, Mul, Div, Pow and PRelu, the
/// strided operand on either side (PRelu: as X), lent or owned, against a full tensor, a row or a
/// scalar, at 1, 8 and 3 threads. (`ownership.rs` checks it takes the one-copy fast path.)
#[test]
fn strided_binary_matches_previous() {
    let _copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let mut rng = Rng(71);
    // [4, 145, 384] laid out as [145, 4, 384]: RF-DETR's layer.0/Add operand.
    let base = rng.tensor(&[145, 4, 384], 2.0);
    let strided = base.view().permuted_axes(IxDyn(&[1, 0, 2])).to_owned();
    assert!(!strided.is_standard_layout());
    let standard = strided.as_standard_layout().into_owned();
    let others = [
        rng.tensor(&[4, 145, 384], 2.0).mapv(|v| v + 0.25),
        rng.tensor(&[384], 2.0),
        ArrayD::from_elem(IxDyn(&[]), 1.5f32),
    ];
    type Case = (&'static str, fn(f32, f32) -> f32);
    let cases: [Case; 6] = [
        ("Add", |x, y| x + y),
        ("Sub", |x, y| x - y),
        ("Mul", |x, y| x * y),
        ("Div", |x, y| x / y),
        ("PRelu", |x, s| if x >= 0.0 { x } else { s * x }),
        ("Pow", |x, y| f64::from(x).powf(f64::from(y)) as f32),
    ];
    for (op, f) in cases {
        for (oi, other) in others.iter().enumerate() {
            let other_b = other.broadcast(standard.shape()).unwrap();
            for strided_lhs in [true, false] {
                if op == "PRelu" && !strided_lhs {
                    continue;
                }
                let want = if strided_lhs {
                    ndarray::Zip::from(&standard)
                        .and(&other_b)
                        .map_collect(|&x, &y| f(x, y))
                } else {
                    ndarray::Zip::from(&other_b)
                        .and(&standard)
                        .map_collect(|&x, &y| f(x, y))
                };
                let (s, o) = (Tensor::F32(strided.clone()), f32t(other));
                let ins = if strided_lhs {
                    [Some(&s), Some(&o)]
                } else {
                    [Some(&o), Some(&s)]
                };
                for owned in [false, true] {
                    let label = format!("{op} other {oi} strided lhs {strided_lhs} owned {owned}");
                    same_bits_on_any_pool(&label, || {
                        let got = run(op, 13, vec![], &ins, owned);
                        assert_bits(&label, &got, &want);
                        got
                    });
                }
            }
        }
    }
}

#[allow(dead_code)]
#[path = "../../turbonnx-cpu/tests/common/softmax_oracle.rs"]
mod softmax_oracle;

/// The rows of length 100 of ORT 1.32's Softmax oracle (`tools/softmax_oracle.py`): the input
/// and ORT's output, each `[32, 100]`.
fn softmax_oracle_rows_of_100() -> (ArrayD<f32>, ArrayD<f32>) {
    let case = softmax_oracle::softmax_cases()
        .into_iter()
        .find(|c| c.row_len == 100)
        .expect("rows of 100 in the oracle");
    let shape = IxDyn(&[case.rows, case.row_len]);
    (
        ArrayD::from_shape_vec(shape.clone(), case.x).unwrap(),
        ArrayD::from_shape_vec(shape, case.softmax).unwrap(),
    )
}

/// A session over `x [32, 100] -> Softmax -> s -> MatMul(w) -> m`, then, with `dql`,
/// `m -> Reshape [32, 16] -> DynamicQuantizeLinear`. With `constant`, `x` is an initializer,
/// so the optimiser folds the Softmax at load (asserted). Returns `s`.
fn softmax_before(dql: bool, constant: bool, x: &ArrayD<f32>) -> ArrayD<f32> {
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let node = |op: &str, inputs: &[&str], outputs: &[&str]| NodeProto {
        input: inputs.iter().map(|s| s.to_string()).collect(),
        output: outputs.iter().map(|s| s.to_string()).collect(),
        op_type: op.into(),
        ..Default::default()
    };
    let w = Tensor::F32(Rng(11).tensor(&[100, 16], 1.0));
    let shape = Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[2]), vec![32, 16]).unwrap());
    let mut nodes = vec![
        node("Softmax", &["x"], &["s"]),
        node("MatMul", &["s", "w"], &["m"]),
    ];
    let mut outputs = vec![vi("s"), vi("m")];
    if dql {
        nodes.push(node("Reshape", &["m", "shape"], &["r"]));
        nodes.push(node("DynamicQuantizeLinear", &["r"], &["q", "scale", "zp"]));
        outputs.extend([vi("q"), vi("scale"), vi("zp")]);
    }
    let mut initializer = vec![w.to_proto("w"), shape.to_proto("shape")];
    let x = Tensor::F32(x.clone());
    let (input, feeds) = if constant {
        initializer.push(x.to_proto("x"));
        (vec![], vec![])
    } else {
        (vec![vi("x")], vec![("x".to_string(), x)])
    };
    let graph = GraphProto {
        node: nodes,
        input,
        output: outputs,
        initializer,
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(graph),
        ..Default::default()
    };
    let session = Session::new(model).expect("valid model");
    if constant {
        assert!(
            session.opt_stats().0["const_fold"] >= 1,
            "the Softmax did not fold"
        );
    }
    let out = session.run(feeds).expect("run");
    let Some((_, Tensor::F32(s))) = out.into_iter().find(|(name, _)| name == "s") else {
        panic!("no F32 s")
    };
    s
}

/// The Softmax fast-path guard (`NodeCache::reaches_quantize`, the `gemm_crate` mask): a
/// Softmax that a DynamicQuantizeLinear reads through a MatMul runs the guarded Softmax
/// (built here as its doc gives it: the row's maximum, `exp_cr_f32(x - max)`, the sum left to
/// right, then a divide); one no dynamic quantize reads takes MLAS's rows, ORT 1.32's bits on
/// aarch64. The two differ on these rows, so each assertion tells the paths apart. Constant
/// folding takes the same guard.
#[test]
fn softmax_guard_keeps_guarded_bits_before_a_dql() {
    let _copies = COPIES.lock().unwrap_or_else(|e| e.into_inner());
    let (x, ort) = softmax_oracle_rows_of_100();
    let mut previous = x.as_standard_layout().into_owned();
    for r in previous.as_slice_mut().unwrap().as_chunks_mut::<100>().0 {
        let max = r
            .iter()
            .fold(f32::NEG_INFINITY, |a, &b| if b > a { b } else { a });
        r.iter_mut()
            .for_each(|v| *v = turbonnx_cpu::exp_cr_f32(*v - max));
        let sum = r.iter().fold(0.0f32, |s, &v| s + v);
        r.iter_mut().for_each(|v| *v /= sum);
    }
    let mlas = softmax_mlas(&x, 100);
    assert!(
        previous
            .iter()
            .zip(&mlas)
            .any(|(a, b)| a.to_bits() != b.to_bits()),
        "the oracle rows do not tell the guarded Softmax from MLAS"
    );
    // Run at load, or folded as a constant by the optimiser: the same guard either way.
    for constant in [false, true] {
        let at = if constant { "folded" } else { "run" };
        let guarded = softmax_before(true, constant, &x);
        assert_bits(&format!("Softmax before a DQL, {at}"), &guarded, &previous);
        let fast = softmax_before(false, constant, &x);
        assert_bits(&format!("Softmax with no DQL, {at}"), &fast, &mlas);
        if cfg!(target_arch = "aarch64") {
            assert_bits(
                &format!("Softmax with no DQL, {at}, against ORT 1.32"),
                &fast,
                &ort,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Task 8: activation MatMuls; Tile, Where and Concat by rows.

/// `a @ b` (`[batch, m, k]` by `[batch, k, n]`) through the gemm crate, an entry at a time.
fn matmul_gemm_crate(a: &ArrayD<f32>, b: &ArrayD<f32>) -> Vec<f32> {
    let (batch, m, k, n) = (a.shape()[0], a.shape()[1], a.shape()[2], b.shape()[2]);
    let (a, b) = (a.as_slice().unwrap(), b.as_slice().unwrap());
    let mut out = vec![0.0f32; batch * m * n];
    for i in 0..batch {
        // SAFETY: entry `i`'s `m x k` A, `k x n` B and `m x n` C, all in bounds; dst not read.
        unsafe {
            gemm::gemm(
                m,
                n,
                k,
                out[i * m * n..].as_mut_ptr(),
                1,
                n as isize,
                false,
                a[i * m * k..].as_ptr(),
                1,
                k as isize,
                b[i * k * n..].as_ptr(),
                1,
                n as isize,
                0.0,
                1.0,
                false,
                false,
                false,
                gemm::Parallelism::None,
            );
        }
    }
    out
}

/// `a @ b` (`[batch, m, k]` by `[batch, k, n]`) through the own Sgemm, an entry at a time, one
/// thread: the bits MatMul gives when it routes there (Sgemm's bits never depend on the split).
fn matmul_own_sgemm(a: &ArrayD<f32>, b: &ArrayD<f32>) -> Vec<f32> {
    let (batch, m, k, n) = (a.shape()[0], a.shape()[1], a.shape()[2], b.shape()[2]);
    let (a, b) = (a.as_slice().unwrap(), b.as_slice().unwrap());
    let mut out = vec![0.0f32; batch * m * n];
    for i in 0..batch {
        turbonnx_cpu::Sgemm {
            m,
            n,
            k,
            alpha: 1.0,
            a: turbonnx_cpu::MatA {
                data: &a[i * m * k..(i + 1) * m * k],
                ld: k,
                trans: false,
            },
            b: turbonnx_cpu::MatB::Plain {
                data: &b[i * k * n..(i + 1) * k * n],
                ld: n,
                trans: false,
            },
            beta: 0.0,
            epilogue: None,
            parallel: false,
        }
        .run(&mut out[i * m * n..(i + 1) * m * n], n)
        .unwrap();
    }
    out
}

/// A MatMul of two activations (no constant B, nothing packed at load) runs on the own Sgemm
/// on aarch64: batched as rfdetr_nano's (6 and 24 entries) and stt_int8's (16) attention
/// products, and odd ones. Small-integer inputs (exact sums) give the gemm crate's bits; noise
/// is within the dot-product bound `k eps sum |a b|` of it. 1, 8 and 3 threads give one set of
/// bits: on 8 threads the 6, 7 and 24 entries also split their own rows. The route is read
/// from the bits, not a process-wide call counter other tests also move: on aarch64 the noise
/// output equals a direct Sgemm's bit for bit and, for at least one shape, differs from the
/// gemm crate's.
#[test]
fn activation_matmul_routes_to_own_sgemm() {
    let mut rng = Rng(81);
    let mut differs_from_gemm_crate = false;
    for (batch, m, k, n) in [
        (6, 145, 64, 145),
        (24, 37, 29, 64),
        (16, 149, 64, 149),
        (7, 33, 64, 20),
        (3, 1, 5, 17),
        (2, 0, 4, 3),
    ] {
        let label = format!("{batch} x [{m}, {k}] x [{k}, {n}]");
        for exact in [true, false] {
            let (a, b) = if exact {
                (rng.ints(&[batch, m, k]), rng.ints(&[batch, k, n]))
            } else {
                (
                    rng.tensor(&[batch, m, k], 1.0),
                    rng.tensor(&[batch, k, n], 1.0),
                )
            };
            let (ta, tb) = (f32t(&a), f32t(&b));
            let got = run("MatMul", 13, vec![], &[Some(&ta), Some(&tb)], false);
            let want = matmul_gemm_crate(&a, &b);
            let got = got.as_slice().unwrap();
            if cfg!(target_arch = "aarch64") && !exact {
                assert_within(
                    &format!("{label} against Sgemm"),
                    got,
                    &matmul_own_sgemm(&a, &b),
                    |_| 0.0,
                );
                differs_from_gemm_crate |= got
                    .iter()
                    .zip(&want)
                    .any(|(g, w)| g.to_bits() != w.to_bits());
            }
            if exact {
                assert_within(&label, got, &want, |_| 0.0);
                continue;
            }
            let mag = matmul_gemm_crate(&a.mapv(f32::abs), &b.mapv(f32::abs));
            assert_within(&label, got, &want, |i| k as f32 * f32::EPSILON * mag[i]);
            same_bits_on_any_pool(&label, || {
                run("MatMul", 13, vec![], &[Some(&ta), Some(&tb)], false)
            });
        }
    }
    if cfg!(target_arch = "aarch64") {
        assert!(
            differs_from_gemm_crate,
            "every noise product gave the gemm crate's bits: the Sgemm check proves nothing"
        );
    }
}

/// A one-node Concat session on `parts` fed as they are (layout included), so the op runs
/// with the session's arena active.
fn concat_in_session(parts: &[Tensor], axis: usize) -> ArrayD<f32> {
    let names: Vec<String> = (0..parts.len()).map(|i| format!("x{i}")).collect();
    let vi = |name: &str| ValueInfoProto {
        name: name.to_string(),
        ..Default::default()
    };
    let graph = GraphProto {
        node: vec![NodeProto {
            input: names.clone(),
            output: vec!["y".into()],
            op_type: "Concat".into(),
            attribute: vec![attr_i("axis", axis as i64)],
            ..Default::default()
        }],
        input: names.iter().map(|n| vi(n)).collect(),
        output: vec![vi("y")],
        ..Default::default()
    };
    let model = ModelProto {
        ir_version: 10,
        opset_import: vec![OperatorSetIdProto {
            domain: String::new(),
            version: 13,
        }],
        graph: Some(graph),
        ..Default::default()
    };
    let session = Session::new(model).expect("valid model");
    let feeds = names.into_iter().zip(parts.iter().cloned()).collect();
    let out = session.run(feeds).expect("run");
    let Some((_, Tensor::F32(y))) = out.into_iter().next() else {
        panic!("no F32 y")
    };
    y
}

/// Tile before Task 8: every output index through `ndarray::indices`, each axis modulo the input's.
fn tile_previous(a: &ArrayD<f32>, repeats: &[usize]) -> ArrayD<f32> {
    let out_shape: Vec<usize> = a.shape().iter().zip(repeats).map(|(d, r)| d * r).collect();
    let in_shape = a.shape();
    let v: Vec<f32> = ndarray::indices(IxDyn(&out_shape))
        .into_iter()
        .map(|idx| {
            let src: Vec<usize> = (0..in_shape.len())
                .map(|d| idx[d] % in_shape[d].max(1))
                .collect();
            a[src.as_slice()]
        })
        .collect();
    ArrayD::from_shape_vec(IxDyn(&out_shape), v).unwrap()
}

/// Where before Task 8: the three operands broadcast and zipped element by element.
fn where_previous(
    c: &ArrayD<bool>,
    x: &ArrayD<f32>,
    y: &ArrayD<f32>,
    shape: &[usize],
) -> ArrayD<f32> {
    let s = IxDyn(shape);
    let (c, x, y) = (
        c.broadcast(s.clone()).unwrap(),
        x.broadcast(s.clone()).unwrap(),
        y.broadcast(s).unwrap(),
    );
    let v: Vec<f32> = c
        .iter()
        .zip(x.iter())
        .zip(y.iter())
        .map(|((&c, &x), &y)| if c { x } else { y })
        .collect();
    ArrayD::from_shape_vec(IxDyn(shape), v).unwrap()
}

/// Seeded shapes of rank 1-4 with dims 0-5, and the real models' long rows: Tile with repeats
/// 0-3, Where with each operand full, size 1 or missing on each axis (so broadcast conditions,
/// scalars and per-row conditions), Concat on each axis of 1-4 inputs. Each gives the previous
/// implementation's bits (NaNs and signed zeros included), from row-major inputs (the fast
/// paths) and from transposed ones (the general paths), on 1, 8 and 3 threads.
#[test]
fn tile_where_concat_fast_paths_bit_identical() {
    let mut strided_parts = 0usize;
    let mut rng = Rng(88);
    let values = |rng: &mut Rng, shape: &[usize]| -> ArrayD<f32> {
        let mut t = rng.tensor(shape, 4.0);
        for (i, v) in t.iter_mut().enumerate() {
            match i % 11 {
                3 => *v = f32::NAN,
                7 => *v = -0.0,
                _ => {}
            }
        }
        t
    };
    let mut shapes: Vec<Vec<usize>> = vec![vec![1, 576, 256], vec![1, 300, 64, 1], vec![300, 256]];
    for _ in 0..60 {
        let rank = 1 + (rng.next() % 4) as usize;
        shapes.push((0..rank).map(|_| (rng.next() % 6) as usize).collect());
    }
    for shape in &shapes {
        let x = values(&mut rng, shape);
        let tx = f32t(&x);
        // Tile.
        let reps: Vec<usize> = if shape == &[1, 300, 256] {
            vec![3, 1, 2]
        } else {
            shape.iter().map(|_| (rng.next() % 4) as usize).collect()
        };
        let tr = Tensor::I64(
            ArrayD::from_shape_vec(
                IxDyn(&[reps.len()]),
                reps.iter().map(|&r| r as i64).collect(),
            )
            .unwrap(),
        );
        let want = tile_previous(&x, &reps);
        let label = format!("Tile {shape:?} x {reps:?}");
        assert_bits(
            &label,
            &run("Tile", 13, vec![], &[Some(&tx), Some(&tr)], false),
            &want,
        );
        let want_t = tile_previous(
            &x.t().to_owned(),
            &reps.iter().rev().copied().collect::<Vec<_>>(),
        );
        let rt = Tensor::I64(
            ArrayD::from_shape_vec(
                IxDyn(&[reps.len()]),
                reps.iter().rev().map(|&r| r as i64).collect(),
            )
            .unwrap(),
        );
        assert_bits(
            &format!("{label} transposed"),
            &run(
                "Tile",
                13,
                vec![],
                &[Some(&f32t(&x.t().into_owned())), Some(&rt)],
                false,
            ),
            &want_t,
        );
        same_bits_on_any_pool(&label, || {
            run("Tile", 13, vec![], &[Some(&tx), Some(&tr)], false)
        });
        // Where: each operand's own shape from the output's.
        for _ in 0..3 {
            let own = |rng: &mut Rng| -> Vec<usize> {
                let drop = (rng.next() % (shape.len() as u64 + 1)) as usize;
                shape[drop.min(shape.len())..]
                    .iter()
                    .map(|&d| if rng.next().is_multiple_of(3) { 1 } else { d })
                    .collect()
            };
            let (cs, xs, ys) = (own(&mut rng), own(&mut rng), own(&mut rng));
            let c = ArrayD::from_shape_vec(
                IxDyn(&cs),
                (0..cs.iter().product::<usize>())
                    .map(|_| rng.next().is_multiple_of(2))
                    .collect(),
            )
            .unwrap();
            let (xv, yv) = (values(&mut rng, &xs), values(&mut rng, &ys));
            let out = [&cs, &xs, &ys]
                .iter()
                .fold(Vec::new(), |acc: Vec<usize>, s| {
                    let r = acc.len().max(s.len());
                    (0..r)
                        .map(|i| {
                            let a = acc.len().checked_sub(r - i).map(|j| acc[j]).unwrap_or(1);
                            let b = s.len().checked_sub(r - i).map(|j| s[j]).unwrap_or(1);
                            if a == 1 { b } else { a }
                        })
                        .collect()
                });
            let want = where_previous(&c, &xv, &yv, &out);
            let (tc, txv, tyv) = (Tensor::Bool(c.clone()), f32t(&xv), f32t(&yv));
            let label = format!("Where {cs:?} {xs:?} {ys:?}");
            let got = || {
                run(
                    "Where",
                    16,
                    vec![],
                    &[Some(&tc), Some(&txv), Some(&tyv)],
                    false,
                )
            };
            assert_bits(&label, &got(), &want);
            same_bits_on_any_pool(&label, got);
        }
        // Concat: 1-4 inputs on each axis, the axis sizes 0-4.
        for axis in 0..shape.len() {
            let parts: Vec<ArrayD<f32>> = (0..1 + rng.next() % 4)
                .map(|_| {
                    let mut s = shape.clone();
                    s[axis] = if shape == &[1, 300, 64, 1] {
                        1
                    } else {
                        (rng.next() % 5) as usize
                    };
                    values(&mut rng, &s)
                })
                .collect();
            let views: Vec<_> = parts.iter().map(|p| p.view()).collect();
            let want = ndarray::concatenate(ndarray::Axis(axis), &views).unwrap();
            let ts: Vec<Tensor> = parts.iter().map(f32t).collect();
            let inputs: Vec<Option<&Tensor>> = ts.iter().map(Some).collect();
            let attrs = vec![attr_i("axis", axis as i64)];
            let label = format!(
                "Concat {:?} on {axis}",
                parts.iter().map(|p| p.shape().to_vec()).collect::<Vec<_>>()
            );
            let got = || run("Concat", 13, attrs.clone(), &inputs, false);
            assert_bits(&label, &got(), &want);
            same_bits_on_any_pool(&label, got);
            // The same values in column-major order: off the row path, so `concatenate` on a
            // node alone and the arena's re-laid rows inside a session.
            let tt: Vec<Tensor> = parts
                .iter()
                .map(|p| {
                    let mut f = ArrayD::zeros(IxDyn(p.shape()).f());
                    f.assign(p);
                    strided_parts += usize::from(!f.is_standard_layout());
                    Tensor::F32(f)
                })
                .collect();
            let inputs_t: Vec<Option<&Tensor>> = tt.iter().map(Some).collect();
            assert_bits(
                &format!("{label} strided"),
                &run("Concat", 13, attrs.clone(), &inputs_t, false),
                &want,
            );
            assert_bits(
                &format!("{label} strided, in a session"),
                &concat_in_session(&tt, axis),
                &want,
            );
        }
    }
    assert!(
        strided_parts > 20,
        "{strided_parts} column-major Concat inputs"
    );
    // rfdetr_nano's Where: a `[1, 576, 1]` condition, a scalar X, a `[1, 576, 256]` Y.
    let c = ArrayD::from_shape_vec(IxDyn(&[1, 576, 1]), (0..576).map(|i| i % 3 == 0).collect())
        .unwrap();
    let xv = ArrayD::from_shape_vec(IxDyn(&[]), vec![f32::NEG_INFINITY]).unwrap();
    let yv = values(&mut rng, &[1, 576, 256]);
    let want = where_previous(&c, &xv, &yv, &[1, 576, 256]);
    let got = run(
        "Where",
        16,
        vec![],
        &[Some(&Tensor::Bool(c)), Some(&f32t(&xv)), Some(&f32t(&yv))],
        false,
    );
    assert_bits("Where [1, 576, 1]", &got, &want);
}

/// Transpose (`strided_copy`: contiguous rows, scalar tiles and NEON 16 x 16 tiles) gives
/// ndarray's permuted copy bit for bit: every permutation of seeded shapes of rank 2-4, with
/// sides around the 16-value tile (1, 15, 16, 17, 33) and stt_int8's `[1, 512, 600]` and
/// `[1, 149, 16, 64]`, plus rank 1, rank 5 and zero-size dims (the empty early return and the
/// merged-axis collapse); NaNs and signed zeros kept; on 1, 8 and 3 threads.
#[test]
fn transpose_tiles_bit_identical() {
    let mut rng = Rng(91);
    let sides = [1usize, 2, 15, 16, 17, 33, 48];
    let mut shapes: Vec<Vec<usize>> = vec![
        vec![1, 512, 600],
        vec![1, 149, 16, 64],
        vec![32, 48],
        vec![48],
        vec![17, 0, 33],
        vec![2, 17, 1, 3, 16],
        vec![2, 3, 2, 17, 4],
        vec![3, 0, 2, 1, 17],
    ];
    for _ in 0..24 {
        let rank = 2 + (rng.next() % 3) as usize;
        shapes.push(
            (0..rank)
                .map(|_| sides[(rng.next() % 7) as usize])
                .collect(),
        );
    }
    for shape in &shapes {
        let mut x = rng.tensor(shape, 3.0);
        for (i, v) in x.iter_mut().enumerate() {
            match i % 13 {
                5 => *v = f32::NAN,
                9 => *v = -0.0,
                _ => {}
            }
        }
        let tx = f32t(&x);
        let rank = shape.len();
        let mut perm: Vec<usize> = (0..rank).collect();
        // Every permutation, in lexicographic order.
        loop {
            let want = x
                .view()
                .permuted_axes(IxDyn(&perm))
                .as_standard_layout()
                .into_owned();
            let attrs = vec![attr_ints(
                "perm",
                &perm.iter().map(|&p| p as i64).collect::<Vec<_>>(),
            )];
            let label = format!("Transpose {shape:?} by {perm:?}");
            let got = || run("Transpose", 13, attrs.clone(), &[Some(&tx)], false);
            assert_bits(&label, &got(), &want);
            if shape.iter().product::<usize>() > 4096 {
                same_bits_on_any_pool(&label, got);
            }
            let Some(i) = (0..rank - 1).rev().find(|&i| perm[i] < perm[i + 1]) else {
                break;
            };
            let j = (i + 1..rank).rev().find(|&j| perm[j] > perm[i]).unwrap();
            perm.swap(i, j);
            perm[i + 1..].reverse();
        }
    }
}
