//! The O2 fast kernels against the implementations they replaced, and across thread counts.
//!
//! Bit for bit where each output keeps its arithmetic (Erf and Gelu, Softmax, ReduceMean /
//! ReduceSum / GlobalAveragePool, Resize, GridSample, batched MatMul, grouped Conv,
//! LayerNormalization); within a stated bound where the formula or the order changed (the
//! MLAS polynomials for Sigmoid, Exp and Tanh, so QuickGelu too; Gemm's m = 1 dot products).

use std::borrow::Cow;

use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{UnaryOp, unary_f32_in_place};
use turbonnx_onnx::onnx::{AttributeProto, NodeProto, OperatorSetIdProto};
use turbonnx_onnx::onnx::{GraphProto, ModelProto, ValueInfoProto};
use turbonnx_onnx::ops::{self, Node, run_op};
use turbonnx_onnx::{Session, Tensor};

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

/// Nearest NCHW resize by an exact scale, asymmetric + floor or half_pixel +
/// round_prefer_floor, one gather per output.
fn nearest_previous(x: &ArrayD<f32>, s: f32, half_pixel: bool) -> ArrayD<f32> {
    let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (oh, ow) = ((h as f32 * s) as usize, (w as f32 * s) as usize);
    let map = |o: usize, len: usize| {
        let src = if half_pixel {
            (o as f32 + 0.5) / s - 0.5
        } else {
            o as f32 / s
        };
        let i = if half_pixel {
            // round_prefer_floor: x.5 goes down.
            if src.fract() == 0.5 {
                src.floor()
            } else {
                src.round()
            }
        } else {
            src.floor()
        };
        (i.max(0.0) as usize).min(len - 1)
    };
    ArrayD::from_shape_fn(IxDyn(&[n, c, oh, ow]), |i| {
        x[[i[0], i[1], map(i[2], h), map(i[3], w)]]
    })
}

/// Bilinear NCHW resize by an exact scale (half_pixel or asymmetric): `upsample.h`'s taps
/// and coefficients, blended as `fma(c0, X0, c1 * X1)` then one fma per term.
fn bilinear_previous(x: &ArrayD<f32>, s: f32, half_pixel: bool) -> ArrayD<f32> {
    let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (oh, ow) = ((h as f32 * s) as usize, (w as f32 * s) as usize);
    let tap = |o: usize, len: usize| {
        let src = if half_pixel {
            (o as f32 + 0.5) / s - 0.5
        } else {
            o as f32 / s
        };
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
        (lo, hi, d1, d2)
    };
    ArrayD::from_shape_fn(IxDyn(&[n, c, oh, ow]), |i| {
        let (ylo, yhi, y1, y2) = tap(i[2], h);
        let (xlo, xhi, x1, x2) = tap(i[3], w);
        let at = |r: usize, q: usize| x[[i[0], i[1], r, q]];
        let coef = [x2 * y2, x1 * y2, x2 * y1, x1 * y1];
        let p = [at(ylo, xlo), at(ylo, xhi), at(yhi, xlo), at(yhi, xhi)];
        let mut acc = coef[0].mul_add(p[0], coef[1] * p[1]);
        acc = coef[2].mul_add(p[2], acc);
        coef[3].mul_add(p[3], acc)
    })
}

/// GridSample bilinear, zeros or border padding, per output: `grid_sample.cc`'s formulas.
fn grid_sample_previous(
    x: &ArrayD<f32>,
    grid: &ArrayD<f32>,
    border: bool,
    align: bool,
) -> ArrayD<f32> {
    let (n, c, h, w) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
    let (oh, ow) = (grid.shape()[1], grid.shape()[2]);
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
        let at = |r: i64, q: i64| {
            let (r, q) = if border {
                (r.clamp(0, h as i64 - 1), q.clamp(0, w as i64 - 1))
            } else if (0..h as i64).contains(&r) && (0..w as i64).contains(&q) {
                (r, q)
            } else {
                return 0.0;
            };
            x[[i[0], i[1], r as usize, q as usize]]
        };
        let (x1, y1) = (gx.floor() as i64, gy.floor() as i64);
        let (x2, y2) = (x1 + 1, y1 + 1);
        let (p11, p12, p21, p22) = (at(y1, x1), at(y1, x2), at(y2, x1), at(y2, x2));
        let (dx2, dx1) = (x2 as f32 - gx, gx - x1 as f32);
        let (dy2, dy1) = (y2 as f32 - gy, gy - y1 as f32);
        if !border && !align {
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
            m2 = delta.mul_add(v - mu, m2);
        }
        let sd = (m2 / n as f32 + eps).sqrt();
        for (i, (o, &v)) in or.iter_mut().zip(xr).enumerate() {
            *o = ((v - mu) / sd).mul_add(s[i], b[i]);
        }
    }
    out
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

fn resize_case(x: &ArrayD<f32>, s: f32, linear: bool, half_pixel: bool) -> ArrayD<f32> {
    let mut attrs = vec![
        attr_s("mode", if linear { "linear" } else { "nearest" }),
        attr_s(
            "coordinate_transformation_mode",
            if half_pixel {
                "half_pixel"
            } else {
                "asymmetric"
            },
        ),
    ];
    if !linear {
        attrs.push(attr_s(
            "nearest_mode",
            if half_pixel {
                "round_prefer_floor"
            } else {
                "floor"
            },
        ));
    }
    let scales = Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[4]), vec![1.0, 1.0, s, s]).unwrap());
    run(
        "Resize",
        13,
        attrs,
        &[Some(&f32t(x)), None, Some(&scales)],
        false,
    )
}

fn grid_sample_case(x: &ArrayD<f32>, g: &ArrayD<f32>, border: bool, align: bool) -> ArrayD<f32> {
    run(
        "GridSample",
        16,
        vec![
            attr_s("mode", "bilinear"),
            attr_s("padding_mode", if border { "border" } else { "zeros" }),
            attr_i("align_corners", i64::from(align)),
        ],
        &[Some(&f32t(x)), Some(&f32t(g))],
        false,
    )
}

fn gemm_m1_case(a: &ArrayD<f32>, b: &ArrayD<f32>, c: &ArrayD<f32>) -> ArrayD<f32> {
    run(
        "Gemm",
        13,
        vec![
            attr_i("transB", 1),
            attr_f("alpha", 0.5),
            attr_f("beta", 2.0),
        ],
        &[Some(&f32t(a)), Some(&f32t(b)), Some(&f32t(c))],
        false,
    )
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
    // difference seen on this sweep (printed for the report).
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
        eprintln!("{name}: max |diff| {max_abs:e}, max rel diff (|want| > 1e-6) {max_rel:e}");
        assert_within(name, got.as_slice().unwrap(), &want, |i| {
            if want[i].is_infinite() {
                0.0
            } else {
                atol + rtol * want[i].abs()
            }
        });
    }

    // Softmax: last axis (opset 13), the coerced 2-D form (opset 11), rows of 1, 2, 3 and
    // 300, owned and borrowed; a non-last axis takes the unchanged general path.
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
        let flat = x
            .clone()
            .into_shape_with_order(IxDyn(&[x.len() / row, row]))
            .unwrap();
        let want = softmax_previous(&flat);
        for owned in [false, true] {
            let got = softmax_case(&x, opset, axis, owned);
            assert_eq!(got.shape(), x.shape());
            let want = want.clone().into_shape_with_order(IxDyn(&shape)).unwrap();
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

    // Resize, nearest and linear: per output the same arithmetic, so bit for bit.
    for (shape, s) in [
        (vec![1, 32, 80, 80], 2.0),
        (vec![2, 3, 7, 5], 4.0),
        (vec![1, 4, 16, 16], 0.5),
        (vec![1, 2, 9, 11], 3.0),
    ] {
        let x = rng.tensor(&shape, 5.0);
        for half_pixel in [false, true] {
            let label = format!("{shape:?} x{s} half_pixel {half_pixel}");
            assert_bits(
                &format!("Resize nearest {label}"),
                &resize_case(&x, s, false, half_pixel),
                &nearest_previous(&x, s, half_pixel),
            );
            assert_bits(
                &format!("Resize linear {label}"),
                &resize_case(&x, s, true, half_pixel),
                &bilinear_previous(&x, s, half_pixel),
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
        for border in [false, true] {
            for align in [false, true] {
                assert_bits(
                    &format!("GridSample {xs:?} border {border} align {align}"),
                    &grid_sample_case(&x, &g, border, align),
                    &grid_sample_previous(&x, &g, border, align),
                );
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

    // Gemm m = 1, transB: within the dot-product bound of the f64 result.
    for (k, n) in [(2048, 512), (25088, 16), (3, 5), (1, 1)] {
        let a = rng.tensor(&[1, k], 1.0);
        let b = rng.tensor(&[n, k], 1.0);
        let c = rng.tensor(&[n], 1.0);
        let got = gemm_m1_case(&a, &b, &c);
        let (mut want, mut bound) = (vec![], vec![]);
        for j in 0..n {
            let (mut dot, mut abs) = (0.0f64, 0.0f64);
            for i in 0..k {
                let p = f64::from(a[[0, i]]) * f64::from(b[[j, i]]);
                dot += p;
                abs += p.abs();
            }
            want.push((0.5 * dot + 2.0 * f64::from(c[j])) as f32);
            // 16 lanes of k / 16 steps each, then a 4-step fold.
            let steps = (k / 16 + 5) as f64;
            bound.push((0.5 * abs * steps * f64::from(f32::EPSILON)) as f32 + 1e-6);
        }
        assert_within(
            &format!("Gemm m=1 k={k} n={n}"),
            got.as_slice().unwrap(),
            &want,
            |i| bound[i],
        );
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
    same_bits_on_any_pool("Resize nearest", || resize_case(&x, 2.0, false, false));
    same_bits_on_any_pool("Resize linear", || resize_case(&x, 2.0, true, true));

    let (x, g) = (
        rng.tensor(&[16, 16, 24, 24], 4.0),
        rng.tensor(&[16, 300, 2, 2], 1.2),
    );
    same_bits_on_any_pool("GridSample", || grid_sample_case(&x, &g, false, false));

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
    same_bits_on_any_pool("Gemm m=1", || gemm_m1_case(&a, &b, &c));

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

/// A Gemm with one row of A and a constant B (`transB`, AuraFace's head) reads B from the
/// initializer's own buffer: no element is copied.
#[test]
fn gemm_m1_has_no_operand_copy() {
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
    let Tensor::F32(y) = &out[0].1 else {
        panic!("F32 output")
    };
    let want = run(
        "Gemm",
        13,
        vec![attr_i("transB", 1)],
        &[Some(&a), Some(&b), Some(&c)],
        false,
    );
    assert_bits("Gemm m=1 through the session", y, &want);
}
