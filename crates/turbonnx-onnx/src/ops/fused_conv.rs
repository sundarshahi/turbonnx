// Ported from onnxruntime v1.32.0 onnxruntime/contrib_ops/cpu/fused_conv.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! FusedConv (`turbonnx.internal`), which only the load-time optimiser
//! builds: Conv's inputs X, W, optional B, plus an optional residual Z;
//! Conv's attributes plus `activation` and `activation_params`, as ORT's
//! FusedConv. y = act(conv(x) + b + z).

use std::borrow::Cow;

use turbonnx_cpu::{BinOp, Epilogue};

use super::{Node, arena, conv, elementwise};
use crate::error::{Result, TurbonnxError};
use crate::onnx::NodeProto;
use crate::tensor::Tensor;

/// The node's `activation` / `activation_params`, as an `Epilogue`.
pub(crate) fn epilogue(node: &Node) -> Result<Epilogue> {
    let Some(act) = node.attr_s("activation") else {
        return Ok(Epilogue::None);
    };
    let params = node.attr_floats("activation_params").unwrap_or_default();
    Ok(match (act.as_str(), params.as_slice()) {
        ("Relu", []) => Epilogue::Relu,
        ("Sigmoid", []) => Epilogue::Sigmoid,
        ("HardSwish", []) => Epilogue::HardSwish,
        ("Clip", &[min, max]) => Epilogue::Clip(min, max),
        ("HardSigmoid", &[alpha, beta]) => Epilogue::HardSigmoid(alpha, beta),
        ("LeakyRelu", &[alpha]) => Epilogue::LeakyRelu(alpha),
        ("PRelu", slope) if !slope.is_empty() => Epilogue::PRelu(slope.into()),
        ("Swish", []) => Epilogue::Swish,
        _ => {
            return Err(TurbonnxError::Model(format!(
                "FusedConv: activation {act:?} with params {params:?} is not supported"
            )));
        }
    })
}

pub(crate) fn fused_conv(
    node: &Node,
    mut inputs: Vec<Option<Cow<'_, Tensor>>>,
) -> Result<Vec<Tensor>> {
    let act = epilogue(node)?;
    let z = inputs.get_mut(3).and_then(Option::take);
    let z_f32 = match z.as_deref() {
        None => None,
        Some(Tensor::F32(a)) => Some(a),
        Some(other) => {
            return Err(TurbonnxError::Type(format!(
                "FusedConv: 'Z' must be F32, got {:?}",
                other.dtype()
            )));
        }
    };
    let refs: Vec<Option<&Tensor>> = inputs.iter().map(|t| t.as_deref()).collect();
    let (y, applied) = conv::conv_epilogue(node, &refs, z_f32, act.clone())?;
    drop(refs);
    arena::recycle_owned(inputs);
    let Some(z) = z else {
        return Ok(vec![y]);
    };
    if applied {
        arena::recycle_owned([Some(z)]);
        return Ok(vec![y]);
    }
    // Z only broadcasts to the conv output: the separate Add and activation,
    // exactly as the unfused nodes would run them.
    let add = NodeProto {
        op_type: "Add".to_string(),
        ..Default::default()
    };
    let add = Node::new("Add", node.opset, &add);
    let mut out = elementwise::binary(
        &add,
        vec![Some(Cow::Owned(y)), Some(z)],
        BinOp::Add,
        elementwise::add,
    )?;
    if let Some(Tensor::F32(a)) = out.first_mut() {
        if !a.is_standard_layout() {
            *a = a.as_standard_layout().into_owned();
        }
        // Rows of one output channel each, a batch item at a time.
        let spatial: usize = a.shape().iter().skip(2).product();
        let item = spatial * a.shape().get(1).copied().unwrap_or(0);
        let data = a.as_slice_mut().expect("standard layout is contiguous");
        for y in data.chunks_mut(item.max(1)) {
            act.apply_rows(y, spatial, None, None)
                .map_err(crate::ops::quant::cpu_err)?;
        }
    }
    Ok(out)
}
