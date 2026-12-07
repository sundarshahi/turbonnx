// Ported from onnxruntime v1.32.0 onnxruntime/core/optimizer/conv_bn_fusion.cc,
// conv_add_fusion.cc, conv_activation_fusion.cc and conv_add_act_fusion.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Conv rewrites: BatchNorm and a per-channel Add folded into the weights
//! and bias, and an activation and a residual Add fused as a FusedConv
//! epilogue.

use ndarray::{ArrayD, IxDyn};

use super::Ctx;
use crate::error::Result;
use crate::onnx::AttributeProto;
use crate::onnx::attribute_proto::AttributeType;
use crate::ops::INTERNAL_DOMAIN;
use crate::tensor::Tensor;

fn vec1(v: Vec<f32>) -> Tensor {
    Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[v.len()]), v).expect("rank 1"))
}

/// Conv `i`'s weight when it is a constant F32 of rank > 2, and its bias:
/// `Some(None)` when it has none, `None` when it has one that is not a
/// constant F32 `[M]`.
fn conv_consts<'a>(cx: &'a Ctx, i: usize) -> Option<(&'a ArrayD<f32>, Option<&'a ArrayD<f32>>)> {
    let ins = &cx.node(i).input;
    let w = cx.f32_constant(ins.get(1)?)?;
    if w.ndim() <= 2 {
        return None;
    }
    let b = match ins.get(2).filter(|b| !b.is_empty()) {
        None => None,
        Some(b) => Some(cx.f32_constant(b).filter(|b| b.shape() == [w.shape()[0]])?),
    };
    Some((w, b))
}

/// The one node that reads Conv `i`'s output, at slot 0, if it is the ONNX
/// op `op` at opset `since` or later.
fn lone_next(cx: &Ctx, i: usize, op: &str, since: i64) -> Option<usize> {
    let out = cx.node(i).output.first()?;
    match cx.lone_reader(out)? {
        (n, 0) if cx.is_op(n, op, since) => Some(n),
        _ => None,
    }
}

/// Moves node `from`'s first output onto node `to` and removes `from`.
fn take_output(cx: &mut Ctx, to: usize, from: usize) {
    let out = cx.node(from).output[0].clone();
    cx.remove(from);
    cx.set_output(to, &out);
}

fn set_bias(cx: &mut Ctx, conv: usize, base: &str, b: Vec<f32>) {
    let name = cx.add_initializer(base, vec1(b));
    cx.put_input(conv, 2, &name);
}

/// ORT's `ConvBNFusion`: Conv -> BatchNormalization, the Conv output read
/// by the BN alone, every weight constant, the BN in inference mode with no
/// optional output. W' = W * s and B' = (B - mean) * s + beta (or beta -
/// mean * s without B), s = scale / sqrt(var + epsilon), in f32 as ORT.
pub(super) fn bn_into_conv(cx: &mut Ctx) -> Result<usize> {
    let mut fused = 0;
    for i in 0..cx.graph.node.len() {
        if !cx.is_op(i, "Conv", 1) {
            continue;
        }
        let Some(bn) = lone_next(cx, i, "BatchNormalization", 7) else {
            continue;
        };
        let Some((w, b, eps, p)) = bn_params(cx, i, bn) else {
            continue;
        };
        let [scale, beta, mean, var] = p;
        let s: Vec<f32> = (0..scale.len())
            .map(|k| scale[k] / (var[k] + eps).sqrt())
            .collect();
        let block = w.len() / s.len().max(1);
        let mut w2 = w.as_standard_layout().into_owned();
        for (j, v) in w2.iter_mut().enumerate() {
            *v *= s[j / block];
        }
        let b2: Vec<f32> = (0..s.len())
            .map(|k| match b {
                Some(b) => (b[k] - mean[k]) * s[k] + beta[k],
                None => beta[k] - mean[k] * s[k],
            })
            .collect();
        let (w_name, bn_b) = (cx.node(i).input[1].clone(), cx.node(bn).input[2].clone());
        let w_new = cx.add_initializer(&w_name, Tensor::F32(w2));
        cx.set_input(i, 1, &w_new);
        set_bias(cx, i, &bn_b, b2);
        take_output(cx, i, bn);
        fused += 1;
    }
    Ok(fused)
}

type BnParams<'a> = (
    &'a ArrayD<f32>,
    Option<&'a ArrayD<f32>>,
    f32,
    [&'a ArrayD<f32>; 4],
);

fn bn_params<'a>(cx: &'a Ctx, conv: usize, bn: usize) -> Option<BnParams<'a>> {
    let node = cx.node(bn);
    if node.input.len() != 5 || node.output.iter().skip(1).any(|o| !o.is_empty()) {
        return None;
    }
    if cx.opset >= 14 && cx.attr(bn, "training_mode").is_some_and(|a| a.i != 0) {
        return None;
    }
    let eps = match cx.attr(bn, "epsilon") {
        None => 1e-5,
        Some(a) if a.r#type == AttributeType::Float as i32 => a.f,
        Some(_) => return None,
    };
    let (w, b) = conv_consts(cx, conv)?;
    let m = w.shape()[0];
    let p: Vec<&ArrayD<f32>> = node.input[1..]
        .iter()
        .map(|n| cx.f32_constant(n).filter(|t| t.shape() == [m]))
        .collect::<Option<_>>()?;
    Some((w, b, eps, [p[0], p[1], p[2], p[3]]))
}

/// ORT's `ConvAddFusion`: Conv -> Add, the Conv output read by the Add
/// alone as its first operand, the second a constant F32 that is per
/// output channel: `[1, M, 1, ..]` (the conv's rank) or `[M, 1, ..]` (one
/// less). It becomes the conv's bias, or is added to the one it has.
pub(super) fn conv_bias_add(cx: &mut Ctx) -> Result<usize> {
    let mut fused = 0;
    for i in 0..cx.graph.node.len() {
        if !cx.is_op(i, "Conv", 1) {
            continue;
        }
        let Some(add) = lone_next(cx, i, "Add", 7) else {
            continue;
        };
        let Some(b2) = bias_add(cx, i, add) else {
            continue;
        };
        let base = cx.node(add).input[1].clone();
        set_bias(cx, i, &base, b2);
        take_output(cx, i, add);
        fused += 1;
    }
    Ok(fused)
}

fn bias_add(cx: &Ctx, conv: usize, add: usize) -> Option<Vec<f32>> {
    let (w, b) = conv_consts(cx, conv)?;
    let k = cx.f32_constant(cx.node(add).input.get(1)?)?;
    let m = w.shape()[0];
    let axis = match k.ndim() {
        r if r == w.ndim() => 1,
        r if r + 1 == w.ndim() => 0,
        _ => return None,
    };
    let per_channel = k
        .shape()
        .iter()
        .enumerate()
        .all(|(d, &n)| if d == axis { n == m } else { n == 1 });
    if !per_channel {
        return None;
    }
    let k: Vec<f32> = k.iter().copied().collect();
    Some(match b {
        Some(b) => b.iter().zip(&k).map(|(&b, &k)| b + k).collect(),
        None => k,
    })
}

/// The activation node `a` as ORT's FusedConv names it, with its params,
/// when ORT's CPU fusion takes it: Relu, Sigmoid, HardSigmoid, or Clip with
/// constant bounds. (HardSwish and the rest stay separate nodes, as in ORT.)
fn activation(cx: &Ctx, a: usize) -> Option<(&'static str, Vec<f32>)> {
    let attr_f = |name: &str, default: f32| cx.attr(a, name).map_or(default, |x| x.f);
    if cx.is_op(a, "Relu", 6) {
        Some(("Relu", vec![]))
    } else if cx.is_op(a, "Sigmoid", 6) {
        Some(("Sigmoid", vec![]))
    } else if cx.is_op(a, "HardSigmoid", 6) {
        Some((
            "HardSigmoid",
            vec![attr_f("alpha", 0.2), attr_f("beta", 0.5)],
        ))
    } else if cx.is_op(a, "Clip", 6) && cx.opset < 11 {
        Some((
            "Clip",
            vec![attr_f("min", f32::MIN), attr_f("max", f32::MAX)],
        ))
    } else if cx.is_op(a, "Clip", 6) {
        // The bounds the unfused Clip reads: absent is unbounded, present
        // must be a constant F32 scalar.
        let ins = &cx.node(a).input;
        let bound = |k: usize, unbounded: f32| match ins.get(k).filter(|n| !n.is_empty()) {
            None => Some(unbounded),
            Some(n) => cx
                .f32_constant(n)
                .filter(|t| matches!(t.shape(), [] | [1]))
                .map(|t| t.iter().next().copied().expect("one element")),
        };
        Some((
            "Clip",
            vec![bound(1, f32::NEG_INFINITY)?, bound(2, f32::INFINITY)?],
        ))
    } else {
        None
    }
}

/// Turns Conv `i` into a FusedConv with activation `act`, if any.
fn make_fused(cx: &mut Ctx, i: usize, act: Option<(&'static str, Vec<f32>)>) {
    let n = &mut cx.graph.node[i];
    n.op_type = "FusedConv".to_string();
    n.domain = INTERNAL_DOMAIN.to_string();
    let Some((name, params)) = act else { return };
    n.attribute.push(AttributeProto {
        name: "activation".to_string(),
        s: name.as_bytes().to_vec(),
        r#type: AttributeType::String as i32,
        ..Default::default()
    });
    if !params.is_empty() {
        n.attribute.push(AttributeProto {
            name: "activation_params".to_string(),
            floats: params,
            r#type: AttributeType::Floats as i32,
            ..Default::default()
        });
    }
}

/// ORT's `ConvActivationFusion`: Conv -> activation, the Conv output read by
/// the activation alone.
pub(super) fn conv_activation(cx: &mut Ctx) -> Result<usize> {
    let mut fused = 0;
    for i in 0..cx.graph.node.len() {
        if !cx.is_op(i, "Conv", 1) {
            continue;
        }
        let Some(out) = cx.node(i).output.first() else {
            continue;
        };
        let Some((a, 0)) = cx.lone_reader(out) else {
            continue;
        };
        let Some(act) = activation(cx, a) else {
            continue;
        };
        make_fused(cx, i, Some(act));
        take_output(cx, i, a);
        fused += 1;
    }
    Ok(fused)
}

/// ORT's `ConvAddActivationFusion`: a 2-D Conv with a bias -> Add(conv, Z),
/// the Conv output read by the Add alone, then the activation the Add's
/// output alone feeds, if any. ORT also needs Z's shape to equal the conv
/// output's from shape inference; turbonnx has none, so a constant Z must be
/// 4-D here, and FusedConv checks the shapes when it runs, taking the
/// unfused Add and activation when they differ.
pub(super) fn conv_residual_add(cx: &mut Ctx) -> Result<usize> {
    let mut fused = 0;
    for add in 0..cx.graph.node.len() {
        if !cx.is_op(add, "Add", 7) {
            continue;
        }
        let ins = cx.node(add).input.clone();
        let [l, r] = ins.as_slice() else { continue };
        if l.is_empty() || r.is_empty() || l == r {
            continue;
        }
        let Some((conv, z)) = [(l, r, 0), (r, l, 1)]
            .into_iter()
            .find_map(|(c, z, slot)| residual_conv(cx, add, c, z, slot).map(|i| (i, z.clone())))
        else {
            continue;
        };
        let out = cx.node(add).output[0].clone();
        let act = cx
            .lone_reader(&out)
            .filter(|&(_, slot)| slot == 0)
            .and_then(|(a, _)| activation(cx, a).map(|act| (a, act)));
        let last = act.as_ref().map_or(add, |(a, _)| *a);
        make_fused(cx, conv, act.map(|(_, act)| act));
        cx.put_input(conv, 3, &z);
        take_output(cx, conv, last);
        if last != add {
            cx.remove(add);
        }
        fused += 1;
    }
    Ok(fused)
}

/// The Conv producing `c`, when the Add `add` can fuse into it with `z` as
/// the residual.
fn residual_conv(cx: &Ctx, add: usize, c: &str, z: &str, slot: usize) -> Option<usize> {
    let conv = cx.producer(c)?;
    let ins = &cx.node(conv).input;
    let has_bias = ins.get(2).is_some_and(|b| !b.is_empty());
    let w_4d = cx
        .constant(ins.get(1)?)
        .is_some_and(|w| w.shape().len() == 4);
    let z_ok = cx.constant(z).is_none_or(|z| z.shape().len() == 4);
    let ok = cx.is_op(conv, "Conv", 1)
        && cx.attr(conv, "activation").is_none()
        && ins.len() == 3
        && has_bias
        && w_4d
        && z_ok
        && cx.lone_reader(c) == Some((add, slot));
    ok.then_some(conv)
}
