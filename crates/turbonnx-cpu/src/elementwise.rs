// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/erf.cpp. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! f32 elementwise kernels for the ONNX runtime: binary ops whose broadcast collapses to at
//! most three runs, and unary activations, in place.
//!
//! Every element is the same f32 expression turbonnx-onnx's ndarray path computes, so the
//! results are bit-identical to it. Large outputs (`PAR_MIN`, `PAR_MIN_CHEAP`) are split into
//! chunks of independent elements for rayon, so the thread count never changes a bit.

use rayon::prelude::*;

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
    Erf,
    Tanh,
    /// GELU as its decomposed graph computes it: `t = erf(x / c) + 1` (`x * c`
    /// when `divide` is false), then `(x * 0.5) * t` when `half_first`, else
    /// `(x * t) * 0.5`.
    Gelu {
        c: f32,
        divide: bool,
        half_first: bool,
    },
    /// `x * sigmoid(x)`.
    QuickGelu,
}

/// Outputs at least this long are split across rayon threads, for an op that costs a libm
/// call or more per element (Pow, Sigmoid, Exp, Erf, Tanh): 64 Ki of those is ~150 us.
pub(crate) const PAR_MIN: usize = 64 * 1024;
/// The same for an op the compiler vectorises, which runs at memory speed (~0.1 ns per
/// element on one core). Measured on an M2 Pro: below about 1 Mi elements, waking the pool
/// costs more than the split saves, and a 1-thread run beats the default one.
pub(crate) const PAR_MIN_CHEAP: usize = 1024 * 1024;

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
    fn new(bc: &Broadcast, n: usize) -> Plan {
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
        assert_eq!(
            total,
            Some(n),
            "broadcast {bc:?} does not describe {n} outputs"
        );
        Plan {
            mid,
            inner,
            a: Side::new(a_on, outer, mid, inner),
            b: Side::new(b_on, outer, mid, inner),
        }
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

/// Runs `f(start, chunk)` over `out`, on rayon threads when it has at least `par_min`
/// elements, in chunks of `par_min / 4`. Every chunk owns its elements, so the split never
/// changes a value.
pub(crate) fn for_chunks(out: &mut [f32], par_min: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    if out.len() >= par_min && rayon::current_num_threads() > 1 {
        let chunk = par_min / 4;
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
/// Panics when a slice length does not match `bc`.
pub fn binary_f32(op: BinOp, a: &[f32], b: &[f32], bc: &Broadcast, out: &mut [f32]) {
    let p = Plan::new(bc, out.len());
    assert_eq!(a.len(), p.a.len, "operand a does not match {bc:?}");
    assert_eq!(b.len(), p.b.len, "operand b does not match {bc:?}");
    if out.is_empty() {
        return;
    }
    let square = is_two(b);
    let par_min = binary_par_min(op, square);
    with_op!(op, square, |f| for_chunks(out, par_min, |start, dst| {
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
    }))
}

/// `a_out = op(a_out, b)`, or `op(b, a_out)` when `a_is_lhs` is false. `a_out` already has
/// the output's shape, and `bc = classify_broadcast(a_out_shape, b_shape, out_shape)`.
///
/// Panics when `a_out` does not span the whole output or `b` does not match `bc`.
pub fn binary_f32_in_place(
    op: BinOp,
    a_out: &mut [f32],
    b: &[f32],
    bc: &Broadcast,
    a_is_lhs: bool,
) {
    let p = Plan::new(bc, a_out.len());
    assert_eq!(p.a.len, a_out.len(), "a_out must have the output's shape");
    assert_eq!(b.len(), p.b.len, "operand b does not match {bc:?}");
    if a_out.is_empty() {
        return;
    }
    let square = a_is_lhs && is_two(b);
    let par_min = binary_par_min(op, square);
    with_op!(op, square, |f| {
        if a_is_lhs {
            in_place(f, &p, a_out, b, par_min);
        } else {
            in_place(move |x, y| f(y, x), &p, a_out, b, par_min);
        }
    })
}

fn binary_par_min(op: BinOp, square: bool) -> usize {
    if op == BinOp::Pow && !square {
        PAR_MIN
    } else {
        PAR_MIN_CHEAP
    }
}

fn in_place(
    f: impl Fn(f32, f32) -> f32 + Sync,
    p: &Plan,
    out: &mut [f32],
    b: &[f32],
    par_min: usize,
) {
    for_chunks(out, par_min, |start, dst| {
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

/// Applies `op` to every element of `x`.
pub fn unary_f32_in_place(op: UnaryOp, x: &mut [f32]) {
    match op {
        UnaryOp::Relu => map(x, |v| v.max(0.0)),
        UnaryOp::Sigmoid => map_costly(x, |v| 1.0 / (1.0 + (-v).exp())),
        UnaryOp::HardSigmoid { alpha, beta } => map(x, |v| (alpha * v + beta).clamp(0.0, 1.0)),
        UnaryOp::HardSwish => map(x, |v| v * (v / 6.0 + 0.5).clamp(0.0, 1.0)),
        UnaryOp::Clip { min, max } => map(x, |v| {
            let v = if v < min { min } else { v };
            if v > max { max } else { v }
        }),
        UnaryOp::Sqrt => map(x, f32::sqrt),
        UnaryOp::Exp => map_costly(x, f32::exp),
        UnaryOp::Neg => map(x, |v| -v),
        UnaryOp::Abs => map(x, f32::abs),
        UnaryOp::Erf => map_costly(x, erf_f32),
        UnaryOp::Tanh => map_costly(x, f32::tanh),
        UnaryOp::Gelu {
            c,
            divide,
            half_first,
        } => for_chunks(x, PAR_MIN, |_, chunk| {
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
                t.iter_mut().for_each(|t| *t = erf_f32(*t));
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
        UnaryOp::QuickGelu => map_costly(x, |v| v * (1.0 / (1.0 + (-v).exp()))),
    }
}

fn map(x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    map_from(x, PAR_MIN_CHEAP, f);
}

/// `map` for an op that costs a libm call or more per element.
fn map_costly(x: &mut [f32], f: impl Fn(f32) -> f32 + Sync) {
    map_from(x, PAR_MIN, f);
}

fn map_from(x: &mut [f32], par_min: usize, f: impl Fn(f32) -> f32 + Sync) {
    for_chunks(x, par_min, |_, c| c.iter_mut().for_each(|v| *v = f(*v)));
}

/// Ported from onnxruntime's `MlasErfKernel` scalar fallback path
/// (`core/mlas/lib/erf.cpp`) and its constants (`MLAS_ERF_CONSTANTS` in
/// `core/mlas/lib/elementwise_constants.h`).
///
/// This must stay `f32`, not `f64`: the "add `EXP_C` then subtract it"
/// steps are a magic-constant trick that forces `r` to round to the
/// nearest integer by exploiting `f32`'s 23-bit mantissa (`EXP_C` sits at
/// 2^23 * 1.5, where the float's own ULP is 1.0). In `f64` that addition
/// has ~29 extra bits of room and never rounds, leaving `r` fractional and
/// the result wrong by several percent -- confirmed against the oracle
/// while porting this.
// The constants below are transcribed verbatim from the ORT source,
// including their full literal precision -- rounding them to clippy's
// taste risks a transcription slip against the original.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
pub fn erf_f32(value: f32) -> f32 {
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
        let r = r - EXP_C; // Rounded to the nearest integer by the trick above.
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
