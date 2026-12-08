// Ported from onnxruntime v1.32.0 onnxruntime/core/optimizer/matmul_integer_to_float.cc and
// dynamic_quantize_matmul_fusion.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! The dynamic-int8 MatMul: MatMulInteger -> Cast -> Mul(scale) [-> Add(bias)]
//! becomes `MatMulIntegerToFloat`, and that becomes `DynamicQuantizeMatMul`
//! when a DynamicQuantizeLinear feeds it alone, as ORT's two rewrites do.

use super::Ctx;
use crate::error::Result;
use crate::ops::INTERNAL_DOMAIN;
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

/// `MatMulIntegerToFloat` `m` with its A, scale and zero point all from one
/// DynamicQuantizeLinear, each of whose outputs only it reads (ORT's
/// `DynamicQuantizeMatMulFusion`): the DynamicQuantizeLinear's input, B,
/// B's scale, zero point and the bias.
fn match_dynamic(cx: &Ctx, m: usize) -> Option<(usize, Vec<String>)> {
    let n = cx.node(m);
    if cx.removed[m] || n.domain != INTERNAL_DOMAIN || n.op_type != "MatMulIntegerToFloat" {
        return None;
    }
    let ins = &n.input;
    let dql = cx.producer(ins.first()?)?;
    let outs = &cx.node(dql).output;
    let ok = cx.is_op(dql, "DynamicQuantizeLinear", 11)
        && cx.arity(dql, 1, 1)
        && !cx.node(dql).input[0].is_empty()
        && outs.len() == 3
        && [0, 2, 4]
            .iter()
            .zip(outs)
            .all(|(&slot, o)| ins.get(slot) == Some(o) && cx.lone_reader(o) == Some((m, slot)));
    if !ok {
        return None;
    }
    let get = |k: usize| ins.get(k).cloned().unwrap_or_default();
    let inputs = vec![
        cx.node(dql).input[0].clone(),
        get(1),
        get(3),
        get(5),
        get(6),
    ];
    Some((dql, inputs))
}

/// Counts each MatMulInteger fused, as either op.
pub(super) fn dq_matmul(cx: &mut Ctx) -> Result<usize> {
    let mut fused = 0;
    for mul in 0..cx.graph.node.len() {
        let Some(f) = match_to_float(cx, mul) else {
            continue;
        };
        for i in f.absorbed {
            cx.remove(i);
        }
        let op = (INTERNAL_DOMAIN, "MatMulIntegerToFloat");
        cx.rewrite(f.mmi, op, f.inputs, vec![], &f.out);
        fused += 1;
    }
    for m in 0..cx.graph.node.len() {
        let Some((dql, inputs)) = match_dynamic(cx, m) else {
            continue;
        };
        let Some(out) = cx.sole_output(m).map(str::to_string) else {
            continue;
        };
        cx.remove(dql);
        cx.rewrite(
            m,
            (INTERNAL_DOMAIN, "DynamicQuantizeMatMul"),
            inputs,
            vec![],
            &out,
        );
    }
    Ok(fused)
}
