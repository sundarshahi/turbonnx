//! f32 elementwise kernels for the ONNX runtime: binary ops whose broadcast collapses to at
//! most three runs, and unary activations, in place.
//!
//! Every element is the same f32 expression turbonnx-onnx's ndarray path computes, so the
//! results are bit-identical to it. Large outputs (`par::parts`) are split into
//! chunks of independent elements for rayon, so the thread count never changes a bit.
//!
//! A slice length that does not match its `Broadcast` is an `Err`, as elsewhere in the crate.

use rayon::prelude::*;
use turbonnx_core::{Result, TurbonnxError};

use crate::mlas_math::{erf_fused_in_place, erf_in_place, exp_f32, sigmoid_f32, tanh_f32};
use crate::par::Work;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    /// `x^y` computed in f64 and rounded to f32, as turbonnx-onnx's Pow.
    Pow,
    Max,
    Min,
    /// `x >= 0 ? x : slope * x`, with `a` the input and `b` the slope.
    PRelu,
}

/// How `a` and `b` map onto the output, from `classify_broadcast`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Broadcast {
    /// Both operands have the output's shape.
    Same,
    /// `a` is one value; `b` has the output's shape.
    ScalarA,
    /// `b` is one value; `a` has the output's shape.
    ScalarB,
    /// The output is row-major `[outer, mid, inner]`. An operand whose `*_on[i]` is false is
    /// 1 along axis `i`; otherwise it spans the whole axis.
    Runs {
        outer: usize,
        mid: usize,
        inner: usize,
        a_on: [bool; 3],
        b_on: [bool; 3],
    },
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub enum UnaryOp {
    Relu,
    Sigmoid,
    HardSigmoid {
        alpha: f32,
        beta: f32,
    },
    HardSwish,
    /// `x < min ? min : x`, then `> max ? max : x`: NaN passes through.
    Clip {
        min: f32,
        max: f32,
    },
    Sqrt,
    Exp,
    Neg,
    Abs,
    /// `erf_in_place`: MLAS's scalar-loop arithmetic, for an Erf a dynamic quantize reads.
    Erf,
    /// `erf_fused_in_place`: MLAS's vector body, ORT 1.32's bits on aarch64.
    ErfFused,
    Tanh,
    /// GELU as its decomposed graph computes it: `t = erf(x / c) + 1` (`x * c`
    /// when `divide` is false), then `(x * 0.5) * t` when `half_first`, else
    /// `(x * t) * 0.5`. The erf is `erf_fused_in_place` when `fused_erf`, else
    /// `erf_in_place`, as the unfused graph's Erf (`Erf` and `ErfFused`).
    Gelu {
        c: f32,
        divide: bool,
        half_first: bool,
        fused_erf: bool,
    },
    /// `x * sigmoid(x)`.
    QuickGelu,
}

/// The pattern that broadcasts `a` and `b` to `out`, or `None` when the general path must
/// run: a shape that does not broadcast to `out`, or one that needs more than three runs
/// once neighbouring axes with the same (a full, b full) pair are merged.
pub fn classify_broadcast(a: &[usize], b: &[usize], out: &[usize]) -> Option<Broadcast> {
    if a.len() > out.len() || b.len() > out.len() {
        return None;
    }
    let dim = |s: &[usize], i: usize| (i + s.len()).checked_sub(out.len()).map_or(1, |j| s[j]);
    // (size, a full, b full) per merged group, outermost first.
    let mut groups: Vec<(usize, bool, bool)> = Vec::new();
    for (i, &o) in out.iter().enumerate() {
        let (da, db) = (dim(a, i), dim(b, i));
        if (da != o && da != 1) || (db != o && db != 1) {
            return None;
        }
        if o == 1 {
            continue;
        }
        let state = (da == o, db == o);
        if state == (false, false) {
            return None;
        }
        match groups.last_mut() {
            Some((size, fa, fb)) if (*fa, *fb) == state => *size = size.checked_mul(o)?,
            _ => groups.push((o, state.0, state.1)),
        }
    }
    Some(match groups[..] {
        [] | [(_, true, true)] => Broadcast::Same,
        [(_, false, true)] => Broadcast::ScalarA,
        [(_, true, false)] => Broadcast::ScalarB,
        _ if groups.len() > 3 => return None,
        _ => {
            while groups.len() < 3 {
                groups.insert(0, (1, true, true));
            }
            Broadcast::Runs {
                outer: groups[0].0,
                mid: groups[1].0,
                inner: groups[2].0,
                a_on: [groups[0].1, groups[1].1, groups[2].1],
                b_on: [groups[0].2, groups[1].2, groups[2].2],
            }
        }
    })
}

/// One operand's footprint in a `Plan`.
#[derive(Clone, Copy)]
struct Side {
    on: [bool; 3],
    mid_len: usize,
    inner_len: usize,
    len: usize,
}

impl Side {
    fn new(on: [bool; 3], outer: usize, mid: usize, inner: usize) -> Side {
        let pick = |on: bool, n: usize| if on { n } else { 1 };
        let (mid_len, inner_len) = (pick(on[1], mid), pick(on[2], inner));
        Side {
            on,
            mid_len,
            inner_len,
            len: pick(on[0], outer) * mid_len * inner_len,
        }
    }

    /// The operand's values for output row `(o, m)`, columns `c..c + n`.
    fn src<'a>(&self, x: &'a [f32], o: usize, m: usize, c: usize, n: usize) -> Src<'a> {
        let o = if self.on[0] { o * self.mid_len } else { 0 };
        let base = (o + if self.on[1] { m } else { 0 }) * self.inner_len;
        if self.on[2] {
            Src::Run(&x[base + c..base + c + n])
        } else {
            Src::Scalar(x[base])
        }
    }
}

#[derive(Clone, Copy)]
enum Src<'a> {
    Run(&'a [f32]),
    Scalar(f32),
}

/// A `Broadcast` as `[outer, mid, inner]` rows.
struct Plan {
    mid: usize,
    inner: usize,
    a: Side,
    b: Side,
}

impl Plan {
    fn new(bc: &Broadcast, n: usize) -> Result<Plan> {
        let (outer, mid, inner, a_on, b_on) = match *bc {
            Broadcast::Same => (1, 1, n, [true; 3], [true; 3]),
            Broadcast::ScalarA => (1, 1, n, [false; 3], [true; 3]),
            Broadcast::ScalarB => (1, 1, n, [true; 3], [false; 3]),
            Broadcast::Runs {
                outer,
                mid,
                inner,
                a_on,
                b_on,
            } => (outer, mid, inner, a_on, b_on),
        };
        let total = outer.checked_mul(mid).and_then(|v| v.checked_mul(inner));
        if total != Some(n) {
            return Err(TurbonnxError::Shape(format!(
                "broadcast {bc:?} does not describe {n} outputs"
            )));
        }
        Ok(Plan {
            mid,
            inner,
            a: Side::new(a_on, outer, mid, inner),
            b: Side::new(b_on, outer, mid, inner),
        })
    }

    /// Calls `run(o, m, c, range)` for each piece of a row inside `start..start + len`.
    fn walk(
        &self,
        start: usize,
        len: usize,
        mut run: impl FnMut(usize, usize, usize, usize, usize),
    ) {
        let (mut row, mut c, mut done) = (start / self.inner, start % self.inner, 0);
        while done < len {
            let n = (self.inner - c).min(len - done);
            run(row / self.mid, row % self.mid, c, done, n);
            (row, c, done) = (row + 1, 0, done + n);
        }
    }
}

/// Runs `f(start, chunk)` over `out`, in `par::parts` chunks (of whole 64-element blocks) on
/// rayon threads. `kind` is `Work::Elements` for an op that costs a libm call or more per
/// element (Pow, Sigmoid, Exp, Erf, Tanh), `Work::Bytes` (the output's) for one the compiler
/// vectorises, which runs at memory speed. Every chunk owns its elements, so the split never
/// changes a value.
pub(crate) fn for_chunks(out: &mut [f32], kind: Work, f: impl Fn(usize, &mut [f32]) + Sync) {
    let work = match kind {
        Work::Bytes => out.len().saturating_mul(4),
        _ => out.len(),
    };
    let parts = crate::par::parts(work, kind, out.len() / 64);
    if parts > 1 {
        let chunk = out.len().div_ceil(parts).next_multiple_of(64);
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(i, c)| f(i * chunk, c));
    } else {
        f(0, out);
    }
}

/// Binds `$f` to `op`'s per-element closure and evaluates `$body`. `$square` selects `x * x`
/// for Pow: equal to the f64 `powf(x, 2.0)` rounded to f32 for every f32 `x`, because the
/// f64 square of an f32 is exact.
macro_rules! with_op {
    ($op:expr, $square:expr, |$f:ident| $body:expr) => {
        match $op {
            BinOp::Add => {
                let $f = |x: f32, y: f32| x + y;
                $body
            }
            BinOp::Sub => {
                let $f = |x: f32, y: f32| x - y;
                $body
            }
            BinOp::Mul => {
                let $f = |x: f32, y: f32| x * y;
                $body
            }
            BinOp::Div => {
                let $f = |x: f32, y: f32| x / y;
                $body
            }
            BinOp::Pow if $square => {
                let $f = |x: f32, _: f32| x * x;
                $body
            }
            BinOp::Pow => {
                let $f = |x: f32, y: f32| f64::from(x).powf(f64::from(y)) as f32;
                $body
            }
            BinOp::Max => {
                let $f = |x: f32, y: f32| x.max(y);
                $body
            }
            BinOp::Min => {
                let $f = |x: f32, y: f32| x.min(y);
                $body
            }
            BinOp::PRelu => {
                let $f = |x: f32, s: f32| if x >= 0.0 { x } else { s * x };
                $body
            }
        }
    };
}

fn is_two(exp: &[f32]) -> bool {
    matches!(exp, [e] if *e == 2.0)
}

/// `out = op(a, b)` with `bc = classify_broadcast(a_shape, b_shape, out_shape)`.
///
/// `Err` when a slice length does not match `bc`.
pub fn binary_f32(op: BinOp, a: &[f32], b: &[f32], bc: &Broadcast, out: &mut [f32]) -> Result<()> {
    let p = Plan::new(bc, out.len())?;
    if a.len() != p.a.len || b.len() != p.b.len {
        return Err(TurbonnxError::Shape(format!(
            "binary_f32: operands of {} and {} values do not match {bc:?}",
            a.len(),
            b.len()
        )));
    }
    if out.is_empty() {
        return Ok(());
    }
    let square = is_two(b);
    let kind = binary_kind(op, square);
    with_op!(op, square, |f| for_chunks(out, kind, |start, dst| {
        p.walk(start, dst.len(), |o, m, c, at, n| {
            let dst = &mut dst[at..at + n];
            match (p.a.src(a, o, m, c, n), p.b.src(b, o, m, c, n)) {
                (Src::Run(x), Src::Run(y)) => {
                    for ((d, &x), &y) in dst.iter_mut().zip(x).zip(y) {
                        *d = f(x, y);
                    }
                }
                (Src::Run(x), Src::Scalar(y)) => {
                    for (d, &x) in dst.iter_mut().zip(x) {
                        *d = f(x, y);
                    }
                }
                (Src::Scalar(x), Src::Run(y)) => {
                    for (d, &y) in dst.iter_mut().zip(y) {
                        *d = f(x, y);
                    }
                }
                (Src::Scalar(x), Src::Scalar(y)) => dst.fill(f(x, y)),
            }
        })
    }));
    Ok(())
}

/// `a_out = op(a_out, b)`, or `op(b, a_out)` when `a_is_lhs` is false. `a_out` already has
/// the output's shape, and `bc = classify_broadcast(a_out_shape, b_shape, out_shape)`.
///
/// `Err` when `a_out` does not span the whole output or `b` does not match `bc`.
pub fn binary_f32_in_place(
    op: BinOp,
    a_out: &mut [f32],
    b: &[f32],
    bc: &Broadcast,
    a_is_lhs: bool,
) -> Result<()> {
    let p = Plan::new(bc, a_out.len())?;
    if p.a.len != a_out.len() || b.len() != p.b.len {
        return Err(TurbonnxError::Shape(format!(
            "binary_f32_in_place: a_out of {} and b of {} values do not match {bc:?}",
            a_out.len(),
            b.len()
        )));
    }
    if a_out.is_empty() {
        return Ok(());
    }
    let square = a_is_lhs && is_two(b);
    let kind = binary_kind(op, square);
    with_op!(op, square, |f| {
        if a_is_lhs {
            in_place(f, &p, a_out, b, kind);
        } else {
            in_place(move |x, y| f(y, x), &p, a_out, b, kind);
        }
    });
    Ok(())
}

fn binary_kind(op: BinOp, square: bool) -> Work {
    if op == BinOp::Pow && !square {
        Work::Elements
    } else {
        Work::Bytes
    }
}

fn in_place(f: impl Fn(f32, f32) -> f32 + Sync, p: &Plan, out: &mut [f32], b: &[f32], kind: Work) {
    for_chunks(out, kind, |start, dst| {
        p.walk(start, dst.len(), |o, m, c, at, n| {
            let dst = &mut dst[at..at + n];
            match p.b.src(b, o, m, c, n) {
                Src::Run(y) => {
                    for (d, &y) in dst.iter_mut().zip(y) {
                        *d = f(*d, y);
                    }
                }
                Src::Scalar(y) => {
                    for d in dst {
                        *d = f(*d, y);
                    }
                }
            }
        })
    })
}

/// ONNX Relu: a NaN stays NaN, as in ORT (`f32::max` alone gives 0); every other value
/// is `v.max(0.0)`.
#[inline(always)]
pub(crate) fn relu(v: f32) -> f32 {
    if v.is_nan() { v } else { v.max(0.0) }
}

/// Applies `op` to every element of `x`.
pub fn unary_f32_in_place(op: UnaryOp, x: &mut [f32]) {
    match op {
        UnaryOp::Relu => map(x, relu),
        UnaryOp::Sigmoid => map_costly(x, sigmoid_f32),
        UnaryOp::HardSigmoid { alpha, beta } => map(x, |v| (alpha * v + beta).clamp(0.0, 1.0)),
        // ORT's HardSigmoid with alpha 1/6, then the Mul: a multiply, not a divide.
        UnaryOp::HardSwish => map(x, |v| v * (v * (1.0 / 6.0) + 0.5).clamp(0.0, 1.0)),
        UnaryOp::Clip { min, max } => map(x, |v| {
            let v = if v < min { min } else { v };
            if v > max { max } else { v }
        }),
        UnaryOp::Sqrt => map(x, f32::sqrt),
        UnaryOp::Exp => map_costly(x, exp_f32),
        UnaryOp::Neg => map(x, |v| -v),
        UnaryOp::Abs => map(x, f32::abs),
        UnaryOp::Erf => for_chunks(x, Work::Elements, |_, c| erf_in_place(c)),
        UnaryOp::ErfFused => for_chunks(x, Work::Elements, |_, c| erf_fused_in_place(c)),
        UnaryOp::Tanh => map_costly(x, tanh_f32),
        UnaryOp::Gelu {
            c,
            divide,
            half_first,
            fused_erf,
        } => for_chunks(x, Work::Elements, |_, chunk| {
            // Erf's own loop between two plain passes, a cache-hot block at a time: measured
            // faster than one loop doing all three, which the compiler leaves scalar.
            let mut buf = [0.0f32; 256];
            for xs in chunk.chunks_mut(buf.len()) {
                let t = &mut buf[..xs.len()];
                if divide {
                    t.iter_mut().zip(&*xs).for_each(|(t, &v)| *t = v / c);
                } else {
                    t.iter_mut().zip(&*xs).for_each(|(t, &v)| *t = v * c);
                }
                if fused_erf {
                    erf_fused_in_place(t);
                } else {
                    erf_in_place(t);
                }
                if half_first {
                    xs.iter_mut()
                        .zip(&*t)
                        .for_each(|(v, &t)| *v = *v * 0.5 * (t + 1.0));
                } else {
                    xs.iter_mut()
                        .zip(&*t)
                        .for_each(|(v, &t)| *v = *v * (t + 1.0) * 0.5);
                }
            }
        }),
        UnaryOp::QuickGelu => map_costly(x, |v| v * sigmoid_f32(v)),
    }
}

fn map(x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    map_from(x, Work::Bytes, f);
}

/// `map` for an op that costs a libm call or more per element.
fn map_costly(x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    map_from(x, Work::Elements, f);
}

fn map_from(x: &mut [f32], kind: Work, f: impl Fn(f32) -> f32 + Sync) {
    for_chunks(x, kind, |_, c| c.iter_mut().for_each(|v| *v = f(*v)));
}
