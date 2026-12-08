// Ported from onnxruntime v1.32.0 onnxruntime/core/optimizer/layer_norm_fusion.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! The decomposed LayerNorm, fused into a standard `LayerNormalization`
//! over the last axis. It runs at any opset: the session checked the file's
//! own nodes before the optimiser ran.

use super::{Ctx, float_attr, int_attr};
use crate::error::Result;
use crate::tensor::Tensor;

/// ReduceMean `r` averages over the last axis alone, keeping dims: the
/// `axes` attribute before opset 18, a constant `axes` input from 18. A
/// positive axis is refused, as ORT does when the rank is unknown.
fn mean_of_last_axis(cx: &Ctx, r: usize) -> bool {
    if !cx.is_op(r, "ReduceMean", 1) || cx.sole_output(r).is_none() {
        return false;
    }
    if cx.attr(r, "keepdims").is_some_and(|a| a.i != 1) {
        return false;
    }
    let axes: Vec<i64> = if cx.opset < 18 {
        if !cx.arity(r, 1, 1) {
            return false;
        }
        cx.attr(r, "axes")
            .map(|a| a.ints.clone())
            .unwrap_or_default()
    } else {
        match cx.node(r).input.get(1).and_then(|a| cx.constant(a)) {
            Some(Tensor::I64(a)) if cx.arity(r, 2, 2) => a.iter().copied().collect(),
            _ => return false,
        }
    };
    axes == [-1]
}

/// The node that alone reads node `i`'s one output, and its slot.
fn next(cx: &Ctx, i: usize) -> Option<(usize, usize)> {
    cx.lone_reader(cx.sole_output(i)?)
}

/// `op` node `i` with two inputs, the one not at `slot`.
fn binary_other<'a>(cx: &'a Ctx, i: usize, op: &str, slot: usize) -> Option<&'a str> {
    (cx.is_op(i, op, 7) && cx.arity(i, 2, 2)).then(|| cx.node(i).input[1 - slot].as_str())
}

struct LnMatch {
    x: String,
    gamma: String,
    beta: String,
    eps: f32,
    absorbed: [usize; 8],
    out: String,
}

/// ORT's `LayerNormFusion`, from its first ReduceMean `r1`:
/// `d = Sub(x, ReduceMean(x))`, `Div(d, Sqrt(Add(ReduceMean(Pow(d, 2)), eps)))`,
/// `Mul` by gamma, `Add` beta. Each value is read once and is no graph
/// output, `d` read by the Pow and the Div alone; both means over the last
/// axis; eps and the exponent constant one-element F32s; gamma and beta
/// constant rank-1 F32s of one shape. Stricter than ORT, Sub and Div must
/// take their operands in this order (ORT does not check), and ORT's
/// duplicated-Sub and Cast variants are not matched.
///
/// x's shape is unknown here, so two degenerate shapes the decomposed graph
/// runs give `Err` once fused (as ORT, which knows x's shape only sometimes,
/// also may): x's last dim 1 with gamma `[C]`, C > 1 (the graph broadcasts
/// to C), and x's last dim 0 with gamma `[1]` (the graph gives an empty
/// tensor). Never a panic; `tests/optimize_transformer.rs` pins both.
fn match_ln(cx: &Ctx, r1: usize) -> Option<LnMatch> {
    if !mean_of_last_axis(cx, r1) {
        return None;
    }
    let x = cx.node(r1).input.first().filter(|x| !x.is_empty())?.clone();
    let (sub, 1) = next(cx, r1)? else { return None };
    if binary_other(cx, sub, "Sub", 1)? != x {
        return None;
    }
    let d = cx.sole_output(sub)?;
    if cx.is_output(d) {
        return None;
    }
    let [(a, 0), (b, 0)] = cx.readers(d) else {
        return None;
    };
    let (pow, div) = if cx.is_op(*a, "Pow", 7) {
        (*a, *b)
    } else {
        (*b, *a)
    };
    if cx.scalar(binary_other(cx, pow, "Pow", 0)?, 1)? != 2.0 {
        return None;
    }
    let (r2, 0) = next(cx, pow)? else { return None };
    if !mean_of_last_axis(cx, r2) {
        return None;
    }
    let (add, s) = next(cx, r2)?;
    let eps = cx.scalar(binary_other(cx, add, "Add", s)?, 1)?;
    let (sqrt, 0) = next(cx, add)? else {
        return None;
    };
    if !cx.is_op(sqrt, "Sqrt", 6) || !cx.arity(sqrt, 1, 1) || next(cx, sqrt)? != (div, 1) {
        return None;
    }
    binary_other(cx, div, "Div", 0)?;
    let (mul, s) = next(cx, div)?;
    let gamma = binary_other(cx, mul, "Mul", s)?;
    let (add2, s) = next(cx, mul)?;
    let beta = binary_other(cx, add2, "Add", s)?;
    let (g, b) = (cx.f32_constant(gamma)?, cx.f32_constant(beta)?);
    if g.ndim() != 1 || g.shape() != b.shape() {
        return None;
    }
    Some(LnMatch {
        x,
        gamma: gamma.to_string(),
        beta: beta.to_string(),
        eps,
        absorbed: [sub, pow, r2, add, sqrt, div, mul, add2],
        out: cx.sole_output(add2)?.to_string(),
    })
}

pub(super) fn layer_norm(cx: &mut Ctx) -> Result<usize> {
    let mut fused = 0;
    for r1 in 0..cx.graph.node.len() {
        let Some(m) = match_ln(cx, r1) else {
            continue;
        };
        for i in m.absorbed {
            cx.remove(i);
        }
        let attrs = vec![int_attr("axis", -1), float_attr("epsilon", m.eps)];
        let inputs = vec![m.x, m.gamma, m.beta];
        cx.rewrite(r1, ("", "LayerNormalization"), inputs, attrs, &m.out);
        fused += 1;
    }
    Ok(fused)
}
