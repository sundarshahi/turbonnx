// Ported from onnxruntime v1.32.0 onnxruntime/core/optimizer/gelu_fusion.cc and
// quick_gelu_fusion.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! GELU and QuickGelu (`x * sigmoid(x)`), each fused into one internal node
//! that runs the decomposed graph's own f32 operations in its own order.

use std::f32::consts::{FRAC_1_SQRT_2, SQRT_2};

use super::{Ctx, float_attr, int_attr};
use crate::error::Result;
use crate::ops::INTERNAL_DOMAIN;

/// The rounded sqrt(2) some BERT exports divide by (ORT's
/// `approximated_sqrt_two`).
#[allow(clippy::excessive_precision)]
const SQRT_2_APPROX: f32 = 1.4142099618911743;

/// The node that alone reads node `i`'s one output, and the slot it reads
/// it at.
fn next(cx: &Ctx, i: usize) -> Option<(usize, usize)> {
    cx.lone_reader(cx.sole_output(i)?)
}

/// Node `i`'s other input, beside the one at `slot`, of a two-input node.
fn other<'a>(cx: &'a Ctx, i: usize, slot: usize) -> Option<&'a str> {
    cx.node(i).input.get(1 - slot.min(1)).map(String::as_str)
}

struct GeluMatch {
    x: String,
    c: f32,
    divide: bool,
    half_first: bool,
    absorbed: [usize; 4],
    out: String,
}

/// ORT's `GeluFusion`, from its first node `d`: `x / sqrt(2)` (or `x *
/// 1/sqrt(2)`) -> Erf -> Add(1) -> then either `Mul(x * 0.5, ·)` (pattern 1)
/// or `Mul(x, ·)` -> `Mul(·, 0.5)` (pattern 2). Every value but the last is
/// read once and is not a graph output, and every constant is a rank-0 F32
/// equal to its expected value.
fn match_gelu(cx: &Ctx, d: usize) -> Option<GeluMatch> {
    let divide = cx.is_op(d, "Div", 7);
    if !(divide || cx.is_op(d, "Mul", 7)) || !cx.arity(d, 2, 2) {
        return None;
    }
    let ins = &cx.node(d).input;
    let (x, c) = match (cx.scalar(&ins[0], 0), cx.scalar(&ins[1], 0)) {
        (_, Some(c)) => (&ins[0], c),
        (Some(c), None) if !divide => (&ins[1], c),
        _ => return None,
    };
    let c_ok = if divide {
        c == SQRT_2 || c == SQRT_2_APPROX
    } else {
        c == FRAC_1_SQRT_2
    };
    if !c_ok || x.is_empty() {
        return None;
    }
    let (erf, 0) = next(cx, d)? else { return None };
    if !cx.is_op(erf, "Erf", 9) || !cx.arity(erf, 1, 1) {
        return None;
    }
    let (add, s) = next(cx, erf)?;
    if !cx.is_op(add, "Add", 7) || !cx.arity(add, 2, 2) || cx.scalar(other(cx, add, s)?, 0)? != 1.0
    {
        return None;
    }
    let (mul, s) = next(cx, add)?;
    if !cx.is_op(mul, "Mul", 7) || !cx.arity(mul, 2, 2) {
        return None;
    }
    let half = |m: usize| {
        cx.is_op(m, "Mul", 7) && cx.arity(m, 2, 2) && {
            let i = &cx.node(m).input;
            (&i[0] == x && cx.scalar(&i[1], 0) == Some(0.5))
                || (&i[1] == x && cx.scalar(&i[0], 0) == Some(0.5))
        }
    };
    let m_other = other(cx, mul, s)?;
    let (half_first, half_node, last) = if m_other == x {
        // Pattern 2: (x * t) * 0.5.
        let (m2, s2) = next(cx, mul)?;
        let ok = cx.is_op(m2, "Mul", 7)
            && cx.arity(m2, 2, 2)
            && cx.scalar(other(cx, m2, s2)?, 0) == Some(0.5);
        (false, mul, ok.then_some(m2)?)
    } else {
        // Pattern 1: (x * 0.5) * t.
        let m2 = cx.producer(m_other)?;
        let ok =
            half(m2) && cx.sole_output(m2) == Some(m_other) && next(cx, m2) == Some((mul, 1 - s));
        (true, m2, ok.then_some(mul)?)
    };
    Some(GeluMatch {
        x: x.clone(),
        c,
        divide,
        half_first,
        absorbed: [erf, add, half_node, last],
        out: cx.sole_output(last)?.to_string(),
    })
}

pub(super) fn gelu(cx: &mut Ctx) -> Result<usize> {
    let mut fused = 0;
    for d in 0..cx.graph.node.len() {
        let Some(m) = match_gelu(cx, d) else {
            continue;
        };
        for i in m.absorbed {
            cx.remove(i);
        }
        let attrs = vec![
            float_attr("c", m.c),
            int_attr("divide", i64::from(m.divide)),
            int_attr("half_first", i64::from(m.half_first)),
        ];
        cx.rewrite(d, (INTERNAL_DOMAIN, "Gelu"), vec![m.x], attrs, &m.out);
        fused += 1;
    }
    Ok(fused)
}

/// ORT's `QuickGeluFusion` without the alpha scale: Sigmoid(x), read once
/// and not a graph output, by a Mul whose other input is that same x.
pub(super) fn quick_gelu(cx: &mut Ctx) -> Result<usize> {
    let mut fused = 0;
    for sig in 0..cx.graph.node.len() {
        if !cx.is_op(sig, "Sigmoid", 6) || !cx.arity(sig, 1, 1) {
            continue;
        }
        let x = cx.node(sig).input[0].clone();
        let Some((mul, s)) = next(cx, sig) else {
            continue;
        };
        if x.is_empty() || !cx.is_op(mul, "Mul", 7) || !cx.arity(mul, 2, 2) {
            continue;
        }
        if other(cx, mul, s) != Some(x.as_str()) {
            continue;
        }
        let Some(out) = cx.sole_output(mul).map(str::to_string) else {
            continue;
        };
        cx.remove(mul);
        cx.rewrite(sig, (INTERNAL_DOMAIN, "QuickGelu"), vec![x], vec![], &out);
        fused += 1;
    }
    Ok(fused)
}
