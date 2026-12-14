// Ported from onnxruntime v1.32.0 onnxruntime/core/optimizer/matmul_integer_to_float.cc and
// dynamic_quantize_matmul_fusion.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! The dynamic-int8 MatMul: MatMulInteger -> Cast -> Mul(scale) [-> Add(bias)]
//! becomes `MatMulIntegerToFloat`, and that becomes `DynamicQuantizeMatMul`
//! when a DynamicQuantizeLinear feeds it, as ORT's two rewrites do (ORT only
//! for a DynamicQuantizeLinear with one reader). The same chain after a
//! ConvInteger becomes turbonnx's own `ConvIntegerToFloat` (ORT has no such
//! rewrite).

use super::Ctx;
use crate::error::Result;
use crate::ops::INTERNAL_DOMAIN;
use crate::ops::per_channel;
use crate::tensor::Tensor;

/// The node that alone reads node `i`'s one output, and its slot.
fn next(cx: &Ctx, i: usize) -> Option<(usize, usize)> {
    cx.lone_reader(cx.sole_output(i)?)
}

/// ORT's `CheckBiasShape`: rank 1 or more, every dim but the last 1, and the
/// last more than 1; here also a constant F32.
fn is_bias(cx: &Ctx, name: &str) -> bool {
    cx.f32_constant(name)
        .is_some_and(|b| match b.shape().split_last() {
            Some((&n, rest)) => n > 1 && rest.iter().all(|&d| d == 1),
            None => false,
        })
}

struct ToFloat {
    mmi: usize,
    inputs: Vec<String>,
    absorbed: Vec<usize>,
    out: String,
}

/// ORT's `MatMulIntegerToFloatFusion`, from the Mul `mul`: its parents a
/// Cast to F32 of a MatMulInteger and a Mul of the two scales, each read by
/// its child alone; then an Add of a constant bias when the Mul's output
/// goes there alone. Stricter than ORT, B must be a constant 2-D U8/I8
/// tensor, so it is packed once at load.
fn match_to_float(cx: &Ctx, mul: usize) -> Option<ToFloat> {
    if !cx.is_op(mul, "Mul", 7) || !cx.arity(mul, 2, 2) {
        return None;
    }
    let ins = &cx.node(mul).input;
    let (cast, scale, cs) = (0..2).find_map(|cs| {
        let (c, s) = (cx.producer(&ins[cs])?, cx.producer(&ins[1 - cs])?);
        (cx.is_op(c, "Cast", 6) && cx.is_op(s, "Mul", 7)).then_some((c, s, cs))
    })?;
    let cast_ok = cx.arity(cast, 1, 1)
        && cx.attr(cast, "to").is_some_and(|a| a.i == 1)
        && next(cx, cast) == Some((mul, cs));
    let scale_ok = cx.arity(scale, 2, 2) && next(cx, scale) == Some((mul, 1 - cs));
    if !(cast_ok && scale_ok) {
        return None;
    }
    let mmi = cx.producer(&cx.node(cast).input[0])?;
    let mmi_ok = cx.is_op(mmi, "MatMulInteger", 10)
        && cx.arity(mmi, 2, 4)
        && next(cx, mmi) == Some((cast, 0));
    if !mmi_ok {
        return None;
    }
    let m = &cx.node(mmi).input;
    let b_ok = cx
        .constant(&m[1])
        .is_some_and(|b| matches!(b, Tensor::U8(_) | Tensor::I8(_)) && b.shape().len() == 2);
    if m[0].is_empty() || !b_ok {
        return None;
    }
    let s = &cx.node(scale).input;
    let zp = |k: usize| m.get(k).cloned().unwrap_or_default();
    let mut inputs = vec![
        m[0].clone(),
        m[1].clone(),
        s[0].clone(),
        s[1].clone(),
        zp(2),
        zp(3),
    ];
    let mut absorbed = vec![cast, scale, mul];
    let mut last = mul;
    if let Some((add, s)) = next(cx, mul) {
        let bias = cx.node(add).input.get(1 - s.min(1));
        if cx.is_op(add, "Add", 7) && cx.arity(add, 2, 2) && bias.is_some_and(|b| is_bias(cx, b)) {
            inputs.extend(bias.cloned());
            absorbed.push(add);
            last = add;
        }
    }
    Some(ToFloat {
        mmi,
        inputs,
        absorbed,
        out: cx.sole_output(last)?.to_string(),
    })
}

/// From the Mul `mul`: ConvInteger -> Cast to F32 -> Mul by a scale [-> Add of a
/// constant bias], each value read by the next node alone, into one
/// `ConvIntegerToFloat` that keeps the ConvInteger's attributes. Only a
/// group-1 conv of a constant U8/I8 W (packed once at load), and only a
/// scale and bias the fused op takes whatever the run: each one value or one
/// per output channel (`per_channel`), the scale a constant, a
/// DynamicQuantizeLinear's scale, or the product of two of those.
fn match_conv_to_float(cx: &Ctx, mul: usize) -> Option<ToFloat> {
    if !cx.is_op(mul, "Mul", 7) || !cx.arity(mul, 2, 2) {
        return None;
    }
    let ins = &cx.node(mul).input;
    let (cast, cs) = (0..2).find_map(|cs| {
        let c = cx.producer(&ins[cs])?;
        cx.is_op(c, "Cast", 6).then_some((c, cs))
    })?;
    let cast_ok = cx.arity(cast, 1, 1)
        && cx.attr(cast, "to").is_some_and(|a| a.i == 1)
        && next(cx, cast) == Some((mul, cs));
    if !cast_ok {
        return None;
    }
    let ci = cx.producer(&cx.node(cast).input[0])?;
    let ci_ok = cx.is_op(ci, "ConvInteger", 10)
        && cx.arity(ci, 2, 4)
        && next(cx, ci) == Some((cast, 0))
        && cx.attr(ci, "group").is_none_or(|a| a.i == 1);
    if !ci_ok {
        return None;
    }
    let c = &cx.node(ci).input;
    let w = cx.constant(&c[1])?;
    let (m, rank) = (*w.shape().first()?, w.shape().len());
    if c[0].is_empty() || !matches!(w, Tensor::U8(_) | Tensor::I8(_)) || rank < 3 {
        return None;
    }
    let fits = |name: &str| {
        cx.f32_constant(name)
            .is_some_and(|t| per_channel(t.shape(), m, rank))
    };
    let dql_scale = |name: &str| {
        cx.producer(name).is_some_and(|d| {
            cx.is_op(d, "DynamicQuantizeLinear", 11)
                && cx.node(d).output.get(1).is_some_and(|o| o == name)
        })
    };
    let leaf = |name: &str| fits(name) || dql_scale(name);
    let scale = &ins[1 - cs];
    let product = cx.producer(scale).is_some_and(|p| {
        cx.is_op(p, "Mul", 7) && cx.arity(p, 2, 2) && cx.node(p).input.iter().all(|i| leaf(i))
    });
    if !(leaf(scale) || product) {
        return None;
    }
    let zp = |k: usize| c.get(k).cloned().unwrap_or_default();
    let mut inputs = vec![c[0].clone(), c[1].clone(), zp(2), zp(3), scale.clone()];
    let mut absorbed = vec![cast, mul];
    let mut last = mul;
    if let Some((add, s)) = next(cx, mul) {
        let bias = cx.node(add).input.get(1 - s.min(1));
        if cx.is_op(add, "Add", 7) && cx.arity(add, 2, 2) && bias.is_some_and(|b| fits(b)) {
            inputs.extend(bias.cloned());
            absorbed.push(add);
            last = add;
        }
    }
    Some(ToFloat {
        mmi: ci,
        inputs,
        absorbed,
        out: cx.sole_output(last)?.to_string(),
    })
}

/// The `MatMulIntegerToFloat`s reading DynamicQuantizeLinear `d`'s three outputs as their A,
/// A scale and A zero point, when they are those outputs' only readers: ORT's
/// `DynamicQuantizeMatMulFusion` asks for one; here several may share `d`, each becoming a
/// `DynamicQuantizeMatMul` of `d`'s input, and at run time they quantise and pack that input
/// once (`fused::shared_a`).
fn match_dynamic(cx: &Ctx, d: usize) -> Option<Vec<usize>> {
    let ok = !cx.removed[d]
        && cx.is_op(d, "DynamicQuantizeLinear", 11)
        && cx.arity(d, 1, 1)
        && !cx.node(d).input[0].is_empty();
    let outs = &cx.node(d).output;
    if !ok || outs.len() != 3 || outs.iter().any(|o| o.is_empty() || cx.is_output(o)) {
        return None;
    }
    let readers: Vec<usize> = cx.readers(&outs[0]).iter().map(|&(m, _)| m).collect();
    let fits = |m: usize| {
        let n = cx.node(m);
        !cx.removed[m]
            && n.domain == INTERNAL_DOMAIN
            && n.op_type == "MatMulIntegerToFloat"
            && [0, 2, 4]
                .iter()
                .zip(outs)
                .all(|(&slot, o)| n.input.get(slot) == Some(o))
            && cx.sole_output(m).is_some()
    };
    let only = [0, 2, 4].iter().zip(outs).all(|(&slot, o)| {
        let r = cx.readers(o);
        r.len() == readers.len() && r.iter().all(|&(_, s)| s == slot)
    });
    (!readers.is_empty() && only && readers.iter().all(|&m| fits(m))).then_some(readers)
}

/// Counts each MatMulInteger fused, as either op, and each ConvInteger.
pub(super) fn dq_matmul(cx: &mut Ctx) -> Result<usize> {
    let mut fused = 0;
    for mul in 0..cx.graph.node.len() {
        let (f, op, attribute) = if let Some(f) = match_to_float(cx, mul) {
            (f, "MatMulIntegerToFloat", vec![])
        } else if let Some(f) = match_conv_to_float(cx, mul) {
            let attribute = cx.node(f.mmi).attribute.clone();
            (f, "ConvIntegerToFloat", attribute)
        } else {
            continue;
        };
        for i in f.absorbed {
            cx.remove(i);
        }
        cx.rewrite(f.mmi, (INTERNAL_DOMAIN, op), f.inputs, attribute, &f.out);
        fused += 1;
    }
    for d in 0..cx.graph.node.len() {
        let Some(readers) = match_dynamic(cx, d) else {
            continue;
        };
        let x = cx.node(d).input[0].clone();
        cx.remove(d);
        for m in readers {
            let ins = &cx.node(m).input;
            let get = |k: usize| ins.get(k).cloned().unwrap_or_default();
            let inputs = vec![x.clone(), get(1), get(3), get(5), get(6)];
            let out = cx.sole_output(m).expect("checked").to_string();
            cx.rewrite(
                m,
                (INTERNAL_DOMAIN, "DynamicQuantizeMatMul"),
                inputs,
                vec![],
                &out,
            );
        }
    }
    Ok(fused)
}
