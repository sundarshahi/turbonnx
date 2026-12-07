// Ported from onnxruntime v1.32.0 onnxruntime/core/optimizer/constant_folding.cc and
// onnxruntime/core/optimizer/identity_elimination.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Constant folding and Identity removal.

use std::borrow::Cow;

use super::Ctx;
use crate::error::Result;
use crate::ops::{self, Node};
use crate::session::topological_order;
use crate::tensor::Tensor;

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

fn bytes(t: &Tensor) -> usize {
    let size = match t {
        Tensor::F64(_) | Tensor::I64(_) => 8,
        Tensor::F32(_) | Tensor::I32(_) => 4,
        Tensor::I8(_) | Tensor::U8(_) | Tensor::Bool(_) => 1,
    };
    t.len().saturating_mul(size)
}

/// Runs, once, each node every input of which is a constant (a Constant
/// node, once folded, is one), in topological order so chains fold whole,
/// and makes its outputs initializers. A node that fails to run, or whose
/// outputs come to more than 64 MiB, is left to run as it is.
pub(super) fn const_fold(cx: &mut Ctx) -> Result<usize> {
    let mut folded = 0;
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
        let ins = node
            .input
            .iter()
            .map(|n| cx.constant(n).map(Cow::Borrowed))
            .collect();
        let Ok(outs) = ops::run_op(&Node::new(&node.op_type, cx.opset, node), ins) else {
            continue;
        };
        let named = node
            .output
            .iter()
            .enumerate()
            .filter(|(_, n)| !n.is_empty());
        if named.clone().any(|(k, _)| k >= outs.len())
            || outs.iter().map(bytes).fold(0usize, usize::saturating_add) > FOLD_MAX_BYTES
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
    Ok(folded)
}

/// ORT's `EliminateIdentity`. An Identity whose output is not a graph
/// output goes, its readers reading its input instead. One whose output is
/// a graph output, read by no node, goes when its input comes from a node,
/// is not itself a graph output and has no other reader: that node then
/// writes the graph output directly.
pub(super) fn identity(cx: &mut Ctx) -> Result<usize> {
    let mut removed = 0;
    for i in 0..cx.graph.node.len() {
        if !cx.is_op(i, "Identity", 1) {
            continue;
        }
        let node = cx.node(i);
        let ([src], [dst]) = (node.input.as_slice(), node.output.as_slice()) else {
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
