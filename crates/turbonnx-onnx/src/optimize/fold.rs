// Ported from onnxruntime v1.32.0 onnxruntime/core/optimizer/constant_folding.cc and
// onnxruntime/core/optimizer/{identity_elimination.cc,dropout_elimination.cc}. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Constant folding and Identity removal.

use std::borrow::Cow;

use super::Ctx;
use crate::error::{Result, TurbonnxError};
use crate::onnx::{AttributeProto, NodeProto};
use crate::ops::{self, Node, budget, elementwise::lend, resize};
use crate::session::{feeds_dynamic_quantize, topological_order};
use crate::tensor::{DType, Tensor};

/// The largest total output a node may fold to.
const FOLD_MAX_BYTES: usize = 64 << 20;

/// Ops whose result differs run to run (ORT's `IsOperationDeterministic`).
const NON_DETERMINISTIC: &[&str] = &[
    "RandomNormal",
    "RandomNormalLike",
    "RandomUniform",
    "RandomUniformLike",
    "Multinomial",
    "Bernoulli",
];

fn product(dims: impl IntoIterator<Item = usize>) -> usize {
    dims.into_iter().fold(1, usize::saturating_mul)
}

fn dims(t: &Tensor) -> Option<Vec<usize>> {
    Some(
        t.as_i64_vec()
            .ok()?
            .into_iter()
            .map(|d| d.max(0) as usize)
            .collect(),
    )
}

fn scalar(t: &Tensor) -> Option<f64> {
    match t {
        Tensor::F32(a) => a.iter().next().map(|&v| f64::from(v)),
        Tensor::F64(a) => a.iter().next().copied(),
        Tensor::I64(a) => a.iter().next().map(|&v| v as f64),
        Tensor::I32(a) => a.iter().next().map(|&v| f64::from(v)),
        _ => None,
    }
}

/// Right-aligned broadcast of two shapes, each dim the larger: the output
/// shape when they broadcast, an upper bound on it otherwise.
fn broadcast(a: &[usize], b: &[usize]) -> Vec<usize> {
    let n = a.len().max(b.len());
    let at = |s: &[usize], k: usize| (k + s.len()).checked_sub(n).map_or(1, |j| s[j]);
    (0..n).map(|k| at(a, k).max(at(b, k))).collect()
}

fn attr<'n>(node: &'n NodeProto, name: &str) -> Option<&'n AttributeProto> {
    node.attribute.iter().find(|a| a.name == name)
}

/// An ints attribute, negatives as 0; empty when absent.
fn ints(node: &NodeProto, name: &str) -> Vec<usize> {
    attr(node, name).map_or_else(Vec::new, |a| {
        a.ints.iter().map(|&v| v.max(0) as usize).collect()
    })
}

/// `[.., m, k] x [.., k, n]`'s output elements, with numpy's rank-1 rules.
fn matmul_elems(sa: &[usize], sb: &[usize]) -> Option<usize> {
    let (&m, &n) = match (sa.len(), sb.len()) {
        (0, _) | (_, 0) => return None,
        (1, 1) => (&1, &1),
        (1, _) => (&1, sb.last()?),
        (_, 1) => (sa.get(sa.len() - 2)?, &1),
        _ => (sa.get(sa.len() - 2)?, sb.last()?),
    };
    let batch = broadcast(
        &sa[..sa.len().saturating_sub(2)],
        &sb[..sb.len().saturating_sub(2)],
    );
    Some(product(batch).saturating_mul(m).saturating_mul(n))
}

/// A bound on a Conv's output elements: each spatial output dim is at most the padded input's.
fn conv_elems(node: &NodeProto, x: &Tensor, w: &Tensor) -> Option<usize> {
    let spatial = x.shape().get(2..)?;
    let pads = ints(node, "pads");
    let pad = |d: usize, k: usize| pads.get(k * spatial.len() + d).copied().unwrap_or(0);
    let out = spatial
        .iter()
        .enumerate()
        .map(|(d, &i)| i.saturating_add(pad(d, 0)).saturating_add(pad(d, 1)));
    let nm = x.shape()[0].saturating_mul(*w.shape().first()?);
    Some(nm.saturating_mul(product(out)))
}

/// A bound on a ConvTranspose's output elements: each spatial output dim is at most
/// `stride * (in - 1) + output_padding + dilated kernel` before the pads are taken off (at least
/// `stride * in` under auto_pad SAME), unless `output_shape` gives it.
fn conv_t_elems(node: &NodeProto, x: &Tensor, w: &Tensor) -> Option<usize> {
    let spatial = x.shape().get(2..)?;
    let group = attr(node, "group").map_or(1, |a| a.i.max(1) as usize);
    let m = w.shape().get(1)?.saturating_mul(group);
    let given = ints(node, "output_shape");
    let (kernel, strides) = (ints(node, "kernel_shape"), ints(node, "strides"));
    let (dilations, out_pad) = (ints(node, "dilations"), ints(node, "output_padding"));
    let at = |v: &[usize], d: usize, default: usize| v.get(d).copied().unwrap_or(default);
    // The ONNX spec makes a SAME output `stride * in`, more than the formula when
    // the kernel is shorter than the stride; ORT (and the op here) clamp the total
    // pad at 0 and give the formula. The larger of the two bounds either reading.
    let same = attr(node, "auto_pad")
        .is_some_and(|a| matches!(a.s.as_slice(), b"SAME_UPPER" | b"SAME_LOWER"));
    let out = if given.len() == spatial.len() {
        given
    } else {
        let ks = w.shape().get(2..)?;
        (0..spatial.len())
            .map(|d| {
                let k = at(&kernel, d, *ks.get(d).unwrap_or(&1)).saturating_sub(1);
                let s = at(&strides, d, 1);
                let formula = s
                    .saturating_mul(spatial[d].saturating_sub(1))
                    .saturating_add(at(&out_pad, d, 0))
                    .saturating_add(k.saturating_mul(at(&dilations, d, 1)))
                    .saturating_add(1);
                if same {
                    formula.max(s.saturating_mul(spatial[d]))
                } else {
                    formula
                }
            })
            .collect()
    };
    Some(x.shape()[0].saturating_mul(m).saturating_mul(product(out)))
}

/// The output size in bytes (or an upper bound on it) of a node every input of which is a
/// constant, worked out before running it, as ORT's `EstimateNodeOutputSizeInBytes`, for every
/// output together. `None` for an op not listed here, or inputs it can't read: such a node is
/// not folded, so no op runs at load on a size nobody checked. (Pad, OneHot and Upsample, ops
/// that can also make a large tensor from small inputs, are not implemented.)
fn estimate_bytes(node: &NodeProto, opset: i64, ins: &[Option<Cow<'_, Tensor>>]) -> Option<usize> {
    let get = |k: usize| ins.get(k)?.as_deref();
    let x_bytes = |k: usize| get(k).map_or(0, Tensor::nbytes);
    match node.op_type.as_str() {
        // Its value is in the file already.
        "Constant" => return Some(0),
        "Shape" => return Some(get(0)?.shape().len() * 8),
        "Concat" => return Some((0..ins.len()).map(x_bytes).fold(0, usize::saturating_add)),
        // At most input 0 again, in its own type.
        "Identity"
        | "Clip"
        | "Sqrt"
        | "Exp"
        | "Erf"
        | "Sin"
        | "Cos"
        | "Relu"
        | "Sigmoid"
        | "HardSigmoid"
        | "HardSwish"
        | "Not"
        | "Reshape"
        | "Flatten"
        | "Transpose"
        | "Squeeze"
        | "Unsqueeze"
        | "Slice"
        | "Split"
        | "ScatterND"
        | "ReduceSum"
        | "ReduceMean"
        | "ReduceMax"
        | "Softmax"
        | "BatchNormalization"
        | "InstanceNormalization"
        | "GlobalAveragePool" => return Some(x_bytes(0)),
        // Y, and the mask or the per-row statistics, each at most Y's size.
        "Dropout" | "LayerNormalization" => return Some(x_bytes(0).saturating_mul(3)),
        // The values and their i64 indices.
        "TopK" => return Some(get(0)?.len().saturating_mul(get(0)?.dtype().size() + 8)),
        "DynamicQuantizeLinear" => return Some(get(0)?.len().saturating_add(8)),
        "Cast" => {
            let to = DType::from_onnx(attr(node, "to")?.i as i32).ok()?;
            return Some(get(0)?.len().saturating_mul(to.size()));
        }
        "GatherElements" => {
            let size = get(0)?.dtype().size();
            return Some(get(1)?.len().saturating_mul(size));
        }
        _ => {}
    }
    let (elems, dtype) = match node.op_type.as_str() {
        "ConstantOfShape" => {
            let dtype = match node.attribute.iter().find(|a| a.name == "value") {
                Some(a) => DType::from_onnx(a.t.as_ref()?.data_type).ok()?,
                None => DType::F32,
            };
            (product(dims(get(0)?)?), dtype)
        }
        "Expand" => {
            let x = get(0)?;
            (product(broadcast(x.shape(), &dims(get(1)?)?)), x.dtype())
        }
        "Tile" => {
            let x = get(0)?;
            (x.len().saturating_mul(product(dims(get(1)?)?)), x.dtype())
        }
        "Range" => {
            let start = get(0)?;
            let (s, l, d) = (scalar(start)?, scalar(get(1)?)?, scalar(get(2)?)?);
            let n = ((l - s) / d).ceil();
            if !n.is_finite() {
                return None;
            }
            (n.max(0.0).min(usize::MAX as f64) as usize, start.dtype())
        }
        "Resize" => {
            let n = Node::new(&node.op_type, opset, node);
            (resize::output_elems(&n, &lend(ins))?, get(0)?.dtype())
        }
        "Add" | "Sub" | "Mul" | "Div" | "Pow" | "Mod" | "PRelu" => {
            let a = get(0)?;
            (product(broadcast(a.shape(), get(1)?.shape())), a.dtype())
        }
        "And" | "Equal" | "Greater" | "Less" => {
            let shape = broadcast(get(0)?.shape(), get(1)?.shape());
            (product(shape), DType::Bool)
        }
        "Where" => {
            let x = get(1)?;
            let shape = broadcast(get(0)?.shape(), x.shape());
            (product(broadcast(&shape, get(2)?.shape())), x.dtype())
        }
        "MatMul" => (
            matmul_elems(get(0)?.shape(), get(1)?.shape())?,
            get(0)?.dtype(),
        ),
        "MatMulInteger" => (matmul_elems(get(0)?.shape(), get(1)?.shape())?, DType::I32),
        "Gemm" => {
            let (a, b) = (get(0)?, get(1)?);
            let trans = |name| attr(node, name).is_some_and(|a| a.i != 0);
            let m = *a.shape().get(usize::from(trans("transA")))?;
            let n = *b.shape().get(usize::from(!trans("transB")))?;
            (m.saturating_mul(n), a.dtype())
        }
        "Gather" => {
            let (data, indices) = (get(0)?, get(1)?);
            let rank = data.shape().len() as i64;
            let axis = attr(node, "axis").map_or(0, |a| a.i);
            let axis = usize::try_from(if axis < 0 { axis + rank } else { axis }).ok()?;
            let dim = *data.shape().get(axis)?;
            let rows = data.len().checked_div(dim).unwrap_or(0);
            (rows.saturating_mul(indices.len()), data.dtype())
        }
        "Conv" => {
            let x = get(0)?;
            (conv_elems(node, x, get(1)?)?, x.dtype())
        }
        "ConvInteger" => (conv_elems(node, get(0)?, get(1)?)?, DType::I32),
        "ConvTranspose" => {
            let x = get(0)?;
            (conv_t_elems(node, x, get(1)?)?, x.dtype())
        }
        _ => return None,
    };
    Some(elems.saturating_mul(dtype.size()))
}

/// The most multiply-adds one node may fold with: 2^28, under a second on one core.
const FOLD_MAX_MULADDS: usize = 1 << 28;

/// The most multiply-adds all folding in one load may spend: 2^30. Past it, no node folds.
const FOLD_LOAD_MAX_MULADDS: usize = 1 << 30;

/// The multiply-adds (an upper bound) of a constant MatMul, Gemm or convolution; 0 for any
/// other op, whose work `estimate_bytes` bounds through its output. `usize::MAX` when the
/// inputs can't be read.
fn fold_macs(node: &NodeProto, ins: &[Option<Cow<'_, Tensor>>]) -> usize {
    let get = |k: usize| ins.get(k).and_then(|t| t.as_deref());
    let (Some(a), Some(b)) = (get(0), get(1)) else {
        return 0;
    };
    // Per output element of a conv: a filter's values, `w.len() / w.shape[0]`.
    let per_filter = |w: &Tensor| w.len().checked_div(*w.shape().first()?);
    let macs = match node.op_type.as_str() {
        "MatMul" | "MatMulInteger" => {
            let k = a.shape().last().copied().unwrap_or(1);
            matmul_elems(a.shape(), b.shape()).map(|n| n.saturating_mul(k))
        }
        "Gemm" => {
            let trans_b = attr(node, "transB").is_some_and(|t| t.i != 0);
            let n = b.shape().get(usize::from(!trans_b)).copied();
            n.map(|n| a.len().saturating_mul(n))
        }
        "Conv" | "ConvInteger" => conv_elems(node, a, b)
            .zip(per_filter(b))
            .map(|(o, f)| o.saturating_mul(f)),
        // Each input value meets `w.len() / C_in` weights.
        "ConvTranspose" => per_filter(b).map(|f| a.len().saturating_mul(f)),
        _ => Some(0),
    };
    macs.unwrap_or(usize::MAX)
}

/// Runs, once, each node every input of which is a constant (a Constant
/// node, once folded, is one), in topological order so chains fold whole,
/// and makes its outputs initializers. A node is left to run as it is when
/// its outputs come to more than 64 MiB or its product to more than
/// `FOLD_MAX_MULADDS` multiply-adds, both worked out before it runs
/// (`estimate_bytes`, `fold_macs`; an op with no estimate is never folded),
/// once the load's folds would come to more than `FOLD_LOAD_MAX_MULADDS`
/// (from then on no node folds, so a chain of nodes each under the per-node
/// bound cannot add up),
/// when it fails to run or panics, or when what it allocates as it runs, or what it
/// makes, does not fit the session's memory budget.
/// A Softmax or Erf a dynamic quantize reads keeps its guarded arithmetic
/// here too, as the session's cache does (`NodeCache::reaches_quantize`).
pub(super) fn const_fold(cx: &mut Ctx) -> Result<usize> {
    let mut folded = 0;
    let mut spent = cx.fold_muladds;
    let feeds_quantize = feeds_dynamic_quantize(cx.graph);
    let guarded = ops::NodeCache {
        reaches_quantize: true,
        ..Default::default()
    };
    for i in topological_order(cx.graph)? {
        let node = cx.node(i);
        if !ops::is_onnx_domain(&node.domain) || NON_DETERMINISTIC.contains(&node.op_type.as_str())
        {
            continue;
        }
        if !node
            .input
            .iter()
            .all(|n| n.is_empty() || cx.constant(n).is_some())
        {
            continue;
        }
        let ins: Vec<_> = node
            .input
            .iter()
            .map(|n| cx.constant(n).map(Cow::Borrowed))
            .collect();
        let macs = fold_macs(node, &ins);
        if estimate_bytes(node, cx.opset, &ins).is_none_or(|b| b > FOLD_MAX_BYTES)
            || macs > FOLD_MAX_MULADDS
        {
            continue;
        }
        if spent.saturating_add(macs) > FOLD_LOAD_MAX_MULADDS {
            spent = usize::MAX;
            continue;
        }
        spent += macs;
        let mut run = Node::new(&node.op_type, cx.opset, node);
        if feeds_quantize[i] && matches!(node.op_type.as_str(), "Softmax" | "Erf") {
            run.cache = &guarded;
        }
        // A panic in the op's code leaves the node to run with the graph, like an error.
        let outs =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ops::run_op(&run, ins)))
                .unwrap_or_else(|_| Err(TurbonnxError::Model("the fold panicked".to_string())));
        // What the op allocated as it ran was charged to the session's budget; what it made
        // is charged again below if the session keeps it.
        budget::settle();
        let Ok(outs) = outs else {
            continue;
        };
        let named = node
            .output
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.is_empty());
        let out_bytes = outs
            .iter()
            .map(Tensor::nbytes)
            .fold(0usize, usize::saturating_add);
        if named.clone().any(|(k, _)| k >= outs.len())
            || out_bytes > FOLD_MAX_BYTES
            || budget::keep(&node.name, out_bytes).is_err()
        {
            continue;
        }
        let named: Vec<(usize, String)> = named.map(|(k, n)| (k, n.clone())).collect();
        let mut outs: Vec<Option<Tensor>> = outs.into_iter().map(Some).collect();
        for (k, name) in named {
            cx.init
                .insert(name, outs[k].take().expect("each output taken once"));
        }
        cx.remove(i);
        folded += 1;
    }
    cx.fold_muladds = spent;
    Ok(folded)
}

/// ORT's `EliminateIdentity` and `EliminateDropout`. An Identity, or a
/// Dropout that is one (`dropout_is_identity`), whose output is not a graph
/// output goes, its readers reading its input instead. One whose output is
/// a graph output, read by no node, goes when its input comes from a node,
/// is not itself a graph output and has no other reader: that node then
/// writes the graph output directly.
pub(super) fn identity(cx: &mut Ctx) -> Result<usize> {
    let mut removed = 0;
    for i in 0..cx.graph.node.len() {
        let node = cx.node(i);
        let (src, dst) = if cx.is_op(i, "Identity", 1) {
            let ([src], [dst]) = (node.input.as_slice(), node.output.as_slice()) else {
                continue;
            };
            (src, dst)
        } else if dropout_is_identity(cx, i) {
            (&node.input[0], &node.output[0])
        } else {
            continue;
        };
        if src.is_empty() || dst.is_empty() {
            continue;
        }
        let (src, dst) = (src.clone(), dst.clone());
        if !cx.is_output(&dst) {
            cx.remove(i);
            for (r, s) in cx.readers(&dst).to_vec() {
                cx.set_input(r, s, &src);
            }
        } else {
            let Some(p) = cx.producer(&src) else { continue };
            if !cx.readers(&dst).is_empty() || cx.is_output(&src) || cx.readers(&src).len() != 1 {
                continue;
            }
            cx.remove(i);
            cx.rename_output(p, &src, &dst);
        }
        removed += 1;
    }
    Ok(removed)
}

/// A Dropout whose Y is its X at every run: it has an X and a Y, no node or
/// graph output reads its mask, its `ratio`, if any, is a constant
/// `ops::dropout_ratio` accepts, and its `training_mode`, if any, is a
/// constant false. ORT's non-training build drops a Dropout whatever its
/// `ratio` and `training_mode`; one that would fail to run stays here and
/// fails (stricter than ORT's default session; matches ORT with
/// optimisations off), so the optimiser on and off give one result.
fn dropout_is_identity(cx: &Ctx, i: usize) -> bool {
    let node = cx.node(i);
    let unread = |m: &String| m.is_empty() || (cx.readers(m).is_empty() && !cx.is_output(m));
    cx.is_op(i, "Dropout", 1)
        && !node.input.is_empty()
        && !node.output.is_empty()
        && node.output[1..].iter().all(unread)
        && node.input.get(1).is_none_or(|r| {
            r.is_empty()
                || cx
                    .constant(r)
                    .is_some_and(|t| ops::dropout_ratio(t).is_ok())
        })
        && node.input.get(2).is_none_or(|t| {
            t.is_empty() || matches!(cx.constant(t), Some(Tensor::Bool(a)) if a.iter().all(|&b| !b))
        })
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use ndarray::{ArrayD, IxDyn};

    use super::{FOLD_MAX_BYTES, FOLD_MAX_MULADDS, estimate_bytes, fold_macs};
    use crate::onnx::{AttributeProto, NodeProto};
    use crate::ops::{self, Node};
    use crate::tensor::Tensor;

    fn f32s(shape: &[usize]) -> Tensor {
        let n = shape.iter().product();
        Tensor::F32(ArrayD::from_shape_vec(IxDyn(shape), vec![0.5; n]).unwrap())
    }

    fn i64s(v: &[i64]) -> Tensor {
        Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[v.len()]), v.to_vec()).unwrap())
    }

    fn empty() -> Tensor {
        Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[0]), vec![]).unwrap())
    }

    fn scales(v: &[f32]) -> Tensor {
        Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[v.len()]), v.to_vec()).unwrap())
    }

    fn scalar_i64(v: i64) -> Tensor {
        Tensor::I64(ArrayD::from_shape_vec(IxDyn(&[]), vec![v]).unwrap())
    }

    /// Each estimate equals the bytes the op then makes.
    #[test]
    fn estimates_equal_the_outputs() {
        let u8_value = AttributeProto {
            name: "value".to_string(),
            t: Some(Tensor::U8(ArrayD::from_shape_vec(IxDyn(&[1]), vec![7]).unwrap()).to_proto("")),
            r#type: 4,
            ..Default::default()
        };
        let cases: Vec<(&str, Vec<AttributeProto>, Vec<Tensor>)> = vec![
            ("ConstantOfShape", vec![], vec![i64s(&[3, 5])]),
            ("ConstantOfShape", vec![u8_value], vec![i64s(&[3, 5])]),
            ("Expand", vec![], vec![f32s(&[3, 1]), i64s(&[2, 1, 4])]),
            ("Tile", vec![], vec![f32s(&[2, 3]), i64s(&[4, 2])]),
            (
                "Range",
                vec![],
                vec![scalar_i64(2), scalar_i64(17), scalar_i64(4)],
            ),
            (
                "Range",
                vec![],
                vec![scalar_i64(5), scalar_i64(1), scalar_i64(1)],
            ),
            (
                "MatMul",
                vec![],
                vec![f32s(&[2, 1, 3, 4]), f32s(&[5, 4, 6])],
            ),
            ("MatMul", vec![], vec![f32s(&[4]), f32s(&[3, 4, 6])]),
            ("MatMul", vec![], vec![f32s(&[3, 4]), f32s(&[4])]),
            // Resize by scales, then by sizes (an empty roi and scales).
            (
                "Resize",
                vec![],
                vec![f32s(&[1, 2, 3, 5]), empty(), scales(&[1.0, 1.0, 2.5, 1.6])],
            ),
            (
                "Resize",
                vec![],
                vec![f32s(&[1, 2, 3, 5]), empty(), empty(), i64s(&[1, 2, 7, 4])],
            ),
        ];
        for (op, attribute, ins) in cases {
            let node = NodeProto {
                op_type: op.to_string(),
                attribute,
                ..Default::default()
            };
            let ins: Vec<_> = ins.into_iter().map(|t| Some(Cow::Owned(t))).collect();
            let est = estimate_bytes(&node, 19, &ins);
            let outs = ops::run_op(&Node::new(op, 19, &node), ins).expect(op);
            assert_eq!(est, Some(outs[0].nbytes()), "{op}");
        }
    }

    fn ints(name: &str, v: &[i64]) -> AttributeProto {
        AttributeProto {
            name: name.to_string(),
            ints: v.to_vec(),
            r#type: 7,
            ..Default::default()
        }
    }

    fn int(name: &str, i: i64) -> AttributeProto {
        AttributeProto {
            name: name.to_string(),
            i,
            r#type: 2,
            ..Default::default()
        }
    }

    /// Gather's estimate is its output; Conv's and ConvTranspose's bound theirs. A constant
    /// ConvTranspose with a huge stride is refused before it runs (it would build 576 MB).
    #[test]
    fn gather_and_conv_estimates_bound_the_outputs() {
        let cases: Vec<(&str, Vec<AttributeProto>, Vec<Tensor>)> = vec![
            (
                "Gather",
                vec![],
                vec![f32s(&[4, 3]), i64s(&[0, 3, 1, 1, 2])],
            ),
            (
                "Gather",
                vec![int("axis", -1)],
                vec![f32s(&[2, 4, 3]), i64s(&[2, 0])],
            ),
            (
                "Conv",
                vec![],
                vec![f32s(&[1, 2, 5, 6]), f32s(&[3, 2, 3, 3])],
            ),
            (
                "Conv",
                vec![
                    ints("pads", &[1, 2, 1, 0]),
                    ints("strides", &[2, 1]),
                    int("group", 2),
                ],
                vec![f32s(&[2, 2, 5, 6]), f32s(&[4, 1, 3, 3])],
            ),
            (
                "ConvTranspose",
                vec![],
                vec![f32s(&[1, 2, 4, 4]), f32s(&[2, 3, 3, 3])],
            ),
            (
                "ConvTranspose",
                vec![
                    ints("strides", &[3, 2]),
                    ints("output_padding", &[1, 0]),
                    int("group", 2),
                ],
                vec![f32s(&[1, 2, 4, 5]), f32s(&[2, 3, 2, 2])],
            ),
            (
                "ConvTranspose",
                vec![ints("strides", &[2, 2]), ints("output_shape", &[9, 10])],
                vec![f32s(&[1, 1, 4, 5]), f32s(&[1, 1, 3, 3])],
            ),
        ];
        for (op, attribute, ins) in cases {
            let node = NodeProto {
                op_type: op.to_string(),
                attribute,
                ..Default::default()
            };
            let ins: Vec<_> = ins.into_iter().map(|t| Some(Cow::Owned(t))).collect();
            let est = estimate_bytes(&node, 19, &ins).expect(op);
            let outs = ops::run_op(&Node::new(op, 19, &node), ins).expect(op);
            assert!(
                est >= outs[0].nbytes(),
                "{op}: {est} < {}",
                outs[0].nbytes()
            );
            if op == "Gather" {
                assert_eq!(est, outs[0].nbytes());
            }
        }
        let node = NodeProto {
            op_type: "ConvTranspose".to_string(),
            attribute: vec![ints("strides", &[4000, 4000])],
            ..Default::default()
        };
        let ins = [f32s(&[1, 1, 4, 4]), f32s(&[1, 1, 1, 1])].map(|t| Some(Cow::Owned(t)));
        let est = estimate_bytes(&node, 19, &ins).expect("estimated");
        assert!(est > FOLD_MAX_BYTES, "{est}");
    }

    /// With auto_pad SAME the ONNX spec's output is `stride * in` per spatial dim (10x10
    /// here), past the pad-free formula (9x9, which ORT 1.32 and the op here give) when the
    /// kernel is shorter than the stride. The estimate bounds both.
    #[test]
    fn conv_transpose_same_estimate_bounds_the_output() {
        for pad in ["SAME_UPPER", "SAME_LOWER"] {
            let node = NodeProto {
                op_type: "ConvTranspose".to_string(),
                attribute: vec![
                    AttributeProto {
                        name: "auto_pad".to_string(),
                        s: pad.into(),
                        r#type: 3,
                        ..Default::default()
                    },
                    ints("kernel_shape", &[1, 1]),
                    ints("strides", &[2, 2]),
                ],
                ..Default::default()
            };
            let ins = [f32s(&[1, 1, 5, 5]), f32s(&[1, 1, 1, 1])].map(|t| Some(Cow::Owned(t)));
            let est = estimate_bytes(&node, 19, &ins).expect("estimated");
            let outs =
                ops::run_op(&Node::new("ConvTranspose", 19, &node), ins.to_vec()).expect(pad);
            assert!(est >= 400 && est >= outs[0].nbytes(), "{pad}: {est} < 400");
        }
    }

    fn bools(shape: &[usize]) -> Tensor {
        let n = shape.iter().product();
        Tensor::Bool(ArrayD::from_shape_vec(IxDyn(shape), vec![true; n]).unwrap())
    }

    fn u8s(shape: &[usize]) -> Tensor {
        let n = shape.iter().product();
        Tensor::U8(ArrayD::from_shape_vec(IxDyn(shape), vec![3; n]).unwrap())
    }

    fn i64_shaped(shape: &[usize], v: Vec<i64>) -> Tensor {
        Tensor::I64(ArrayD::from_shape_vec(IxDyn(shape), v).unwrap())
    }

    /// Every op const folding may run has an estimate, and it bounds all of the op's outputs
    /// together.
    #[test]
    fn every_folded_op_estimate_bounds_its_outputs() {
        let x = || f32s(&[2, 3, 4]);
        let to_i64 = int("to", 7);
        let cases: Vec<(&str, Vec<AttributeProto>, Vec<Tensor>)> = vec![
            ("Identity", vec![], vec![x()]),
            ("Clip", vec![], vec![x()]),
            ("Sqrt", vec![], vec![x()]),
            ("Exp", vec![], vec![x()]),
            ("Erf", vec![], vec![x()]),
            ("Sin", vec![], vec![x()]),
            ("Cos", vec![], vec![x()]),
            ("Relu", vec![], vec![x()]),
            ("Sigmoid", vec![], vec![x()]),
            ("HardSigmoid", vec![], vec![x()]),
            ("HardSwish", vec![], vec![x()]),
            ("Not", vec![], vec![bools(&[5])]),
            ("Reshape", vec![], vec![x(), i64s(&[4, 6])]),
            ("Flatten", vec![], vec![x()]),
            ("Transpose", vec![], vec![x()]),
            ("Squeeze", vec![], vec![f32s(&[1, 3]), i64s(&[0])]),
            ("Unsqueeze", vec![], vec![x(), i64s(&[0])]),
            ("Slice", vec![], vec![x(), i64s(&[0]), i64s(&[1])]),
            ("Split", vec![], vec![f32s(&[4, 2]), i64s(&[1, 3])]),
            (
                "ScatterND",
                vec![],
                vec![x(), i64_shaped(&[1, 1], vec![1]), f32s(&[1, 3, 4])],
            ),
            ("ReduceSum", vec![], vec![x()]),
            ("ReduceMean", vec![], vec![x()]),
            ("ReduceMax", vec![], vec![x()]),
            ("Softmax", vec![], vec![x()]),
            (
                "BatchNormalization",
                vec![],
                vec![x(), f32s(&[3]), f32s(&[3]), f32s(&[3]), f32s(&[3])],
            ),
            (
                "InstanceNormalization",
                vec![],
                vec![x(), f32s(&[3]), f32s(&[3])],
            ),
            ("GlobalAveragePool", vec![], vec![f32s(&[1, 2, 3, 3])]),
            ("Dropout", vec![], vec![x()]),
            ("LayerNormalization", vec![], vec![x(), f32s(&[4])]),
            ("TopK", vec![], vec![x(), i64s(&[2])]),
            ("DynamicQuantizeLinear", vec![], vec![x()]),
            ("Cast", vec![to_i64], vec![x()]),
            (
                "GatherElements",
                vec![],
                vec![f32s(&[2, 2]), i64_shaped(&[3, 2], vec![0, 1, 1, 0, 0, 0])],
            ),
            ("Shape", vec![], vec![x()]),
            ("Concat", vec![int("axis", 0)], vec![x(), x(), x()]),
            ("Add", vec![], vec![f32s(&[3, 1]), f32s(&[1, 4])]),
            ("Sub", vec![], vec![f32s(&[3, 1]), f32s(&[4])]),
            ("Mul", vec![], vec![x(), f32s(&[1])]),
            ("Div", vec![], vec![x(), x()]),
            ("Pow", vec![], vec![x(), f32s(&[1])]),
            ("Mod", vec![int("fmod", 1)], vec![x(), f32s(&[1])]),
            ("PRelu", vec![], vec![x(), f32s(&[4])]),
            ("And", vec![], vec![bools(&[3, 1]), bools(&[2])]),
            ("Equal", vec![], vec![f32s(&[3, 1]), f32s(&[2])]),
            ("Greater", vec![], vec![f32s(&[3, 1]), f32s(&[2])]),
            ("Less", vec![], vec![f32s(&[3, 1]), f32s(&[2])]),
            (
                "Where",
                vec![],
                vec![bools(&[2, 1, 1]), f32s(&[3, 1]), f32s(&[4])],
            ),
            (
                "Gemm",
                vec![int("transB", 1)],
                vec![f32s(&[3, 4]), f32s(&[5, 4])],
            ),
            (
                "Gemm",
                vec![int("transA", 1)],
                vec![f32s(&[4, 3]), f32s(&[4, 5])],
            ),
            ("MatMulInteger", vec![], vec![u8s(&[3, 4]), u8s(&[4, 5])]),
            (
                "ConvInteger",
                vec![],
                vec![u8s(&[1, 2, 5, 5]), u8s(&[3, 2, 3, 3])],
            ),
            (
                "Range",
                vec![],
                vec![scalar_i64(0), scalar_i64(9), scalar_i64(2)],
            ),
        ];
        for (op, attribute, ins) in cases {
            let node = NodeProto {
                op_type: op.to_string(),
                attribute,
                output: vec!["a".to_string(), "b".to_string()],
                ..Default::default()
            };
            let ins: Vec<_> = ins.into_iter().map(|t| Some(Cow::Owned(t))).collect();
            let est =
                estimate_bytes(&node, 19, &ins).unwrap_or_else(|| panic!("{op}: no estimate"));
            let outs = ops::run_op(&Node::new(op, 19, &node), ins).expect(op);
            let made: usize = outs.iter().map(Tensor::nbytes).sum();
            assert!(est >= made, "{op}: estimate {est} < {made} made");
        }
    }

    /// An op with no estimate is not folded, and a broadcast that would build 4 GiB from two
    /// 128 KiB constants is refused on its estimate.
    #[test]
    fn unknown_ops_and_large_broadcasts_are_not_folded() {
        let node = |op: &str| NodeProto {
            op_type: op.to_string(),
            ..Default::default()
        };
        let ins = [f32s(&[1, 1, 2, 2]), f32s(&[1, 2, 2, 2])].map(|t| Some(Cow::Owned(t)));
        assert_eq!(estimate_bytes(&node("GridSample"), 19, &ins), None);
        let wide = [f32s(&[32768, 1]), f32s(&[1, 32768])].map(|t| Some(Cow::Owned(t)));
        for op in ["Add", "Mul", "Equal"] {
            let est = estimate_bytes(&node(op), 19, &wide).expect(op);
            assert!(est > FOLD_MAX_BYTES, "{op}: {est}");
        }
        let cond = Some(Cow::Owned(bools(&[32768, 1])));
        let picks = [cond, wide[0].clone(), wide[1].clone()];
        let est = estimate_bytes(&node("Where"), 19, &picks).expect("Where");
        assert!(est > FOLD_MAX_BYTES, "Where: {est}");
    }

    /// The multiply-add counts: exact for MatMul and Gemm, a bound for the convs, and over
    /// `FOLD_MAX_MULADDS` for a 4096 x 4096 x 4096 product.
    #[test]
    fn fold_macs_counts_the_products() {
        let count = |op: &str, attribute: Vec<AttributeProto>, ins: [Tensor; 2]| {
            let node = NodeProto {
                op_type: op.to_string(),
                attribute,
                ..Default::default()
            };
            fold_macs(&node, &ins.map(|t| Some(Cow::Owned(t))))
        };
        assert_eq!(
            count("MatMul", vec![], [f32s(&[2, 3, 4]), f32s(&[4, 5])]),
            2 * 3 * 5 * 4
        );
        assert_eq!(
            count(
                "Gemm",
                vec![int("transB", 1)],
                [f32s(&[3, 4]), f32s(&[5, 4])]
            ),
            60
        );
        // 3 filters of 2 x 3 x 3 over a 5 x 5 output at most (pads 0): 3 * 25 * 18.
        assert_eq!(
            count("Conv", vec![], [f32s(&[1, 2, 5, 5]), f32s(&[3, 2, 3, 3])]),
            1350
        );
        // Each of 32 input values meets 3 x 3 x 3 weights.
        let ct = count(
            "ConvTranspose",
            vec![],
            [f32s(&[1, 2, 4, 4]), f32s(&[2, 3, 3, 3])],
        );
        assert_eq!(ct, 32 * 27);
        let big = count("MatMul", vec![], [f32s(&[4096, 4096]), f32s(&[4096, 4096])]);
        assert!(big > FOLD_MAX_MULADDS, "{big}");
        assert_eq!(count("Add", vec![], [f32s(&[2]), f32s(&[2])]), 0);
    }
}
