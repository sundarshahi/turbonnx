// Ported from onnxruntime v1.32.0 onnxruntime/contrib_ops/cpu/activations.h,
// onnxruntime/contrib_ops/cpu/quantization/matmul_integer_to_float.cc and
// dynamic_quantize_matmul.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! The transformer and dynamic-int8 ops only the load-time optimiser builds
//! (`turbonnx.internal`): Gelu, QuickGelu, MatMulIntegerToFloat and
//! DynamicQuantizeMatMul. Each gives the decomposed graph's own result, bit
//! for bit.

use std::borrow::Cow;

use ndarray::ArrayD;
use turbonnx_cpu::{BinOp, UnaryOp, unary_f32_in_place};

use super::{Node, arena, elementwise, quant, take_input};
use crate::error::{Result, TurbonnxError};
use crate::onnx::NodeProto;
use crate::tensor::Tensor;

/// `x` as a standard-layout F32 array this op owns.
fn owned_f32(op: &str, x: Cow<'_, Tensor>) -> Result<ArrayD<f32>> {
    match x {
        Cow::Owned(Tensor::F32(a)) if a.is_standard_layout() => Ok(a),
        x => match x.as_ref() {
            Tensor::F32(a) => {
                let copy = arena::standard_copy(a.view());
                arena::recycle_owned([Some(x)]);
                Ok(copy)
            }
            other => Err(TurbonnxError::Type(format!(
                "{op} only supports F32, got {:?}",
                other.dtype()
            ))),
        },
    }
}

fn unary(op: &str, kernel: UnaryOp, x: Cow<'_, Tensor>) -> Result<Vec<Tensor>> {
    let mut a = owned_f32(op, x)?;
    unary_f32_in_place(kernel, a.as_slice_mut().expect("standard layout"));
    Ok(vec![Tensor::F32(a)])
}

/// Gelu: the matched graph's constant `c`, whether it divided by it, and
/// whether it halved x before the product (`UnaryOp::Gelu`). Its constants
/// are F32, so a valid graph's x is too.
pub(crate) fn gelu(node: &Node, mut inputs: Vec<Option<Cow<'_, Tensor>>>) -> Result<Vec<Tensor>> {
    let c = node
        .attr_f("c")
        .ok_or_else(|| TurbonnxError::Model("Gelu: no 'c'".to_string()))?;
    let kernel = UnaryOp::Gelu {
        c,
        divide: node.attr_i("divide") == Some(1),
        half_first: node.attr_i("half_first") == Some(1),
    };
    unary("Gelu", kernel, take_input(&mut inputs, 0)?)
}

fn proto(op: &str) -> NodeProto {
    NodeProto {
        op_type: op.to_string(),
        ..Default::default()
    }
}

/// The unfused graph's Add or Mul; any other op is an internal error.
fn binary(node: &Node, op: BinOp, a: Cow<'_, Tensor>, b: Cow<'_, Tensor>) -> Result<Tensor> {
    let (p, general): (_, elementwise::OpFn) = match op {
        BinOp::Add => (proto("Add"), elementwise::add),
        BinOp::Mul => (proto("Mul"), elementwise::mul),
        other => {
            return Err(TurbonnxError::Model(format!(
                "{}: no unfused {other:?} step",
                node.op_type
            )));
        }
    };
    let n = Node::new(&p.op_type, node.opset, &p);
    let mut out = elementwise::binary(&n, vec![Some(a), Some(b)], op, general)?;
    Ok(out.remove(0))
}

/// QuickGelu: `x * sigmoid(x)`. Any input but F32 runs the unfused
/// Sigmoid and Mul.
pub(crate) fn quick_gelu(
    node: &Node,
    mut inputs: Vec<Option<Cow<'_, Tensor>>>,
) -> Result<Vec<Tensor>> {
    let x = take_input(&mut inputs, 0)?;
    if matches!(x.as_ref(), Tensor::F32(_)) {
        return unary("QuickGelu", UnaryOp::QuickGelu, x);
    }
    let p = proto("Sigmoid");
    let n = Node::new("Sigmoid", node.opset, &p);
    let s = elementwise::unary(
        &n,
        vec![Some(Cow::Borrowed(x.as_ref()))],
        elementwise::sigmoid,
    )?;
    let s = s.into_iter().next().expect("one output");
    Ok(vec![binary(node, BinOp::Mul, x, Cow::Owned(s))?])
}

/// The value of `t` when it is an F32 with one element and at most `rank`
/// dims, so it broadcasts without changing an output of that rank.
fn one_f32(t: &Tensor, rank: usize) -> Option<f32> {
    match t {
        Tensor::F32(a) if a.len() == 1 && a.ndim() <= rank => a.iter().next().copied(),
        _ => None,
    }
}

/// `bias + acc * (a_scale * b_scale)` in one pass, when both scales are one
/// value and the bias, if any, is one row over the last axis: the f32
/// operations of the unfused Mul, Mul and Add. `None` for any other shape.
fn scaled(
    acc: &ArrayD<i32>,
    a_scale: &Tensor,
    b_scale: &Tensor,
    bias: Option<&Tensor>,
) -> Option<ArrayD<f32>> {
    let rank = acc.ndim();
    let s = one_f32(a_scale, rank)? * one_f32(b_scale, rank)?;
    let n = *acc.shape().last()?;
    let acc_s = acc.as_slice()?;
    let y: Vec<f32> = match bias {
        None => acc_s.iter().map(|&v| v as f32 * s).collect(),
        Some(Tensor::F32(b)) => {
            let (&bn, rest) = b.shape().split_last()?;
            if n == 0 || bn != n || b.ndim() > rank || rest.iter().any(|&d| d != 1) {
                return None;
            }
            let b = b.as_slice()?;
            let mut y = vec![0.0f32; acc_s.len()];
            for (yr, row) in y.chunks_exact_mut(n).zip(acc_s.chunks_exact(n)) {
                for ((o, &v), &bb) in yr.iter_mut().zip(row).zip(b) {
                    *o = bb + v as f32 * s;
                }
            }
            y
        }
        Some(_) => return None,
    };
    ArrayD::from_shape_vec(acc.raw_dim(), y).ok()
}

/// MatMulInteger, then the unfused graph's Cast to F32, Mul by `a_scale *
/// b_scale` and Add of the bias. The MatMulInteger runs from the B the
/// session packed when it holds one, and never reads `b` then.
#[allow(clippy::too_many_arguments)]
fn to_float(
    node: &Node,
    a: &Tensor,
    b: Option<&Tensor>,
    a_scale: &Tensor,
    a_zp: Option<&Tensor>,
    b_scale: &Tensor,
    b_zp: Option<&Tensor>,
    bias: Option<&Tensor>,
) -> Result<Vec<Tensor>> {
    let p = proto("MatMulInteger");
    let mmi = Node {
        op_type: "MatMulInteger",
        opset: node.opset,
        proto: &p,
        cache: node.cache,
    };
    let acc = quant::matmul_integer(&mmi, &[Some(a), b, a_zp, b_zp])?;
    let Some(Tensor::I32(acc)) = acc.into_iter().next() else {
        return Err(TurbonnxError::Model(format!(
            "{}: MatMulInteger gave no I32 output",
            node.op_type
        )));
    };
    if let Some(y) = scaled(&acc, a_scale, b_scale, bias) {
        return Ok(vec![Tensor::F32(y)]);
    }
    let cast = Tensor::F32(acc.mapv(|v| v as f32));
    let s = binary(
        node,
        BinOp::Mul,
        Cow::Borrowed(a_scale),
        Cow::Borrowed(b_scale),
    )?;
    let mut y = binary(node, BinOp::Mul, Cow::Owned(cast), Cow::Owned(s))?;
    if let Some(bias) = bias {
        y = binary(node, BinOp::Add, Cow::Owned(y), Cow::Borrowed(bias))?;
    }
    Ok(vec![y])
}

/// MatMulIntegerToFloat: A, B, A's scale, B's scale, A's zero point, B's
/// zero point and an optional bias, in ORT's input order.
pub(crate) fn matmul_integer_to_float(
    node: &Node,
    inputs: &[Option<&Tensor>],
) -> Result<Vec<Tensor>> {
    let get = |k: usize| inputs.get(k).copied().flatten();
    let (a, a_scale, b_scale) = (
        Node::input(inputs, 0)?,
        Node::input(inputs, 2)?,
        Node::input(inputs, 3)?,
    );
    to_float(node, a, get(1), a_scale, get(4), b_scale, get(5), get(6))
}

/// DynamicQuantizeMatMul: A (F32), B, B's scale, B's zero point and an
/// optional bias. A is quantised by DynamicQuantizeLinear itself, so the
/// result is the unfused graph's.
pub(crate) fn dynamic_quantize_matmul(
    node: &Node,
    inputs: &[Option<&Tensor>],
) -> Result<Vec<Tensor>> {
    let get = |k: usize| inputs.get(k).copied().flatten();
    let x = Node::input(inputs, 0)?;
    let b_scale = Node::input(inputs, 2)?;
    let q = quant::dynamic_quantize_linear(node, &[Some(x)])?;
    let [a, a_scale, a_zp] = q.as_slice() else {
        return Err(TurbonnxError::Model(format!(
            "DynamicQuantizeMatMul: DynamicQuantizeLinear gave {} outputs, not 3",
            q.len()
        )));
    };
    to_float(
        node,
        a,
        get(1),
        a_scale,
        Some(a_zp),
        b_scale,
        get(3),
        get(4),
    )
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use ndarray::{ArrayD, IxDyn};
    use turbonnx_cpu::BinOp;

    use super::{Node, binary, proto};
    use crate::tensor::Tensor;

    /// Only Add and Mul have an unfused step; anything else is refused, not
    /// run as one of them.
    #[test]
    fn binary_runs_add_and_mul_only() {
        let p = proto("QuickGelu");
        let node = Node::new("QuickGelu", 13, &p);
        let t = |v: f32| Tensor::F32(ArrayD::from_shape_vec(IxDyn(&[1]), vec![v]).unwrap());
        let run = |op| binary(&node, op, Cow::Owned(t(6.0)), Cow::Owned(t(2.0)));
        let value = |r: crate::error::Result<Tensor>| match r.expect("Add and Mul run") {
            Tensor::F32(a) => a[[0]],
            other => panic!("F32 expected, got {other:?}"),
        };
        assert_eq!(value(run(BinOp::Add)), 8.0);
        assert_eq!(value(run(BinOp::Mul)), 12.0);
        for op in [BinOp::Sub, BinOp::Div, BinOp::Pow] {
            assert!(run(op).is_err(), "{op:?} must be refused");
        }
    }
}
