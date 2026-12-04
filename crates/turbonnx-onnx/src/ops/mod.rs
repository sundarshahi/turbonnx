//! Op dispatch: `Node` pairs a `NodeProto` with its resolved opset, and
//! `run_op` matches on `op_type` to call the implementation.

mod elementwise;
mod matmul;
mod reduce;
mod shape;

use crate::error::{Result, TurbonnxError};
use crate::onnx::{AttributeProto, NodeProto};
use crate::tensor::Tensor;
use ndarray::{ArrayD, IxDyn};

/// A graph node paired with the opset version resolved for its domain (see
/// `Session::new`'s per-domain lookup), for opset-gated or attribute-driven
/// op implementations.
pub struct Node<'a> {
    pub op_type: &'a str,
    pub opset: i64,
    pub proto: &'a NodeProto,
}

impl<'a> Node<'a> {
    fn attr(&self, name: &str) -> Option<&AttributeProto> {
        self.proto.attribute.iter().find(|a| a.name == name)
    }

    pub fn attr_i(&self, name: &str) -> Option<i64> {
        self.attr(name).map(|a| a.i)
    }

    pub fn attr_f(&self, name: &str) -> Option<f32> {
        self.attr(name).map(|a| a.f)
    }

    pub fn attr_s(&self, name: &str) -> Option<String> {
        self.attr(name)
            .map(|a| String::from_utf8_lossy(&a.s).into_owned())
    }

    pub fn attr_ints(&self, name: &str) -> Option<Vec<i64>> {
        self.attr(name).map(|a| a.ints.clone())
    }

    pub fn attr_floats(&self, name: &str) -> Option<Vec<f32>> {
        self.attr(name).map(|a| a.floats.clone())
    }

    pub fn attr_t(&self, name: &str) -> Option<Result<Tensor>> {
        self.attr(name).map(|a| match &a.t {
            Some(t) => Tensor::from_proto(t),
            None => Err(TurbonnxError::Model(format!(
                "attribute '{name}' has no tensor value"
            ))),
        })
    }

    /// Fetches input `i`, erroring when it is required but missing: absent
    /// entirely (beyond the node's own input list, or an empty name), or a
    /// named input that was never fed/produced.
    pub fn input<'b>(inputs: &[Option<&'b Tensor>], i: usize) -> Result<&'b Tensor> {
        match inputs.get(i) {
            Some(Some(t)) => Ok(*t),
            _ => Err(TurbonnxError::Model(format!(
                "required input #{i} is missing"
            ))),
        }
    }
}

/// Ops with a working implementation. Later tasks append to this list; Task
/// 11 makes it equal `tools/m1_ops.txt`.
pub const SUPPORTED: &[&str] = &[
    "Identity",
    "Constant",
    "Clip",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Mod",
    "Sqrt",
    "Exp",
    "Erf",
    "Sin",
    "Cos",
    "Relu",
    "Sigmoid",
    "HardSigmoid",
    "HardSwish",
    "PRelu",
    "Not",
    "And",
    "Equal",
    "Greater",
    "Less",
    "Where",
    "Cast",
    "Shape",
    "Reshape",
    "Flatten",
    "Transpose",
    "Squeeze",
    "Unsqueeze",
    "Concat",
    "Split",
    "Slice",
    "Gather",
    "GatherElements",
    "Expand",
    "Tile",
    "Range",
    "ConstantOfShape",
    "ScatterND",
    "ReduceSum",
    "ReduceMean",
    "ReduceMax",
    "Softmax",
    "LayerNormalization",
    "BatchNormalization",
    "GlobalAveragePool",
    "TopK",
    "MatMul",
    "Gemm",
];

/// Normalizes a (possibly negative) ONNX axis against `rank`, the number of
/// valid positions: `axis` in `[-rank, rank)` maps to `[0, rank)`; anything
/// else is `Err(Model)`. Later tasks (reduce, softmax, conv, resize) reuse
/// this -- callers whose op allows an axis equal to the input rank
/// (Unsqueeze, which works on the *output* rank) must pass that rank
/// instead, rather than a second normalizer.
pub(crate) fn norm_axis(axis: i64, rank: usize) -> Result<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        return Err(TurbonnxError::Model(format!(
            "axis {axis} out of range for rank {rank}"
        )));
    }
    Ok(a as usize)
}

fn is_onnx_domain(domain: &str) -> bool {
    domain.is_empty() || domain == "ai.onnx"
}

pub fn is_supported(domain: &str, op_type: &str) -> bool {
    is_onnx_domain(domain) && SUPPORTED.contains(&op_type)
}

/// Dispatches a single node to its implementation. `inputs[i]` is `None`
/// when input `i` is absent (an empty name, or past the end of the node's
/// own input list).
pub fn run_op(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    match node.op_type {
        "Identity" => identity(node, inputs),
        "Constant" => constant(node, inputs),
        "Clip" => clip(node, inputs),
        "Add" => elementwise::add(node, inputs),
        "Sub" => elementwise::sub(node, inputs),
        "Mul" => elementwise::mul(node, inputs),
        "Div" => elementwise::div(node, inputs),
        "Pow" => elementwise::pow(node, inputs),
        "Mod" => elementwise::modulo(node, inputs),
        "Sqrt" => elementwise::sqrt(node, inputs),
        "Exp" => elementwise::exp(node, inputs),
        "Erf" => elementwise::erf(node, inputs),
        "Sin" => elementwise::sin(node, inputs),
        "Cos" => elementwise::cos(node, inputs),
        "Relu" => elementwise::relu(node, inputs),
        "Sigmoid" => elementwise::sigmoid(node, inputs),
        "HardSigmoid" => elementwise::hard_sigmoid(node, inputs),
        "HardSwish" => elementwise::hard_swish(node, inputs),
        "PRelu" => elementwise::prelu(node, inputs),
        "Not" => elementwise::not(node, inputs),
        "And" => elementwise::and(node, inputs),
        "Equal" => elementwise::equal(node, inputs),
        "Greater" => elementwise::greater(node, inputs),
        "Less" => elementwise::less(node, inputs),
        "Where" => elementwise::where_op(node, inputs),
        "Cast" => elementwise::cast(node, inputs),
        "Shape" => shape::shape(node, inputs),
        "Reshape" => shape::reshape(node, inputs),
        "Flatten" => shape::flatten(node, inputs),
        "Transpose" => shape::transpose(node, inputs),
        "Squeeze" => shape::squeeze(node, inputs),
        "Unsqueeze" => shape::unsqueeze(node, inputs),
        "Concat" => shape::concat(node, inputs),
        "Split" => shape::split(node, inputs),
        "Slice" => shape::slice(node, inputs),
        "Gather" => shape::gather(node, inputs),
        "GatherElements" => shape::gather_elements(node, inputs),
        "Expand" => shape::expand(node, inputs),
        "Tile" => shape::tile(node, inputs),
        "Range" => shape::range(node, inputs),
        "ConstantOfShape" => shape::constant_of_shape(node, inputs),
        "ScatterND" => shape::scatter_nd(node, inputs),
        "ReduceSum" => reduce::reduce_sum(node, inputs),
        "ReduceMean" => reduce::reduce_mean(node, inputs),
        "ReduceMax" => reduce::reduce_max(node, inputs),
        "Softmax" => reduce::softmax(node, inputs),
        "LayerNormalization" => reduce::layer_normalization(node, inputs),
        "BatchNormalization" => reduce::batch_normalization(node, inputs),
        "GlobalAveragePool" => reduce::global_average_pool(node, inputs),
        "TopK" => reduce::top_k(node, inputs),
        "MatMul" => matmul::matmul(node, inputs),
        "Gemm" => matmul::gemm(node, inputs),
        other => Err(TurbonnxError::Unsupported {
            op: other.to_string(),
            domain: node.proto.domain.clone(),
            opset: node.opset,
        }),
    }
}

fn identity(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    Ok(vec![Node::input(inputs, 0)?.clone()])
}

fn constant(node: &Node, _inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    if let Some(t) = node.attr_t("value") {
        return Ok(vec![t?]);
    }
    if let Some(f) = node.attr_f("value_float") {
        return Ok(vec![Tensor::F32(ArrayD::from_elem(IxDyn(&[]), f))]);
    }
    if let Some(fs) = node.attr_floats("value_floats") {
        let n = fs.len();
        return Ok(vec![Tensor::F32(
            ArrayD::from_shape_vec(IxDyn(&[n]), fs).expect("length matches shape"),
        )]);
    }
    if let Some(i) = node.attr_i("value_int") {
        return Ok(vec![Tensor::I64(ArrayD::from_elem(IxDyn(&[]), i))]);
    }
    if let Some(ints) = node.attr_ints("value_ints") {
        let n = ints.len();
        return Ok(vec![Tensor::I64(
            ArrayD::from_shape_vec(IxDyn(&[n]), ints).expect("length matches shape"),
        )]);
    }
    // `sparse_value`, `value_string` and `value_strings` are real Constant
    // attributes this task doesn't implement: fall through to Unsupported
    // rather than panic.
    Err(TurbonnxError::Unsupported {
        op: "Constant".to_string(),
        domain: node.proto.domain.clone(),
        opset: node.opset,
    })
}

fn clamp<T: PartialOrd + Copy>(v: T, lo: Option<T>, hi: Option<T>) -> T {
    let v = match lo {
        Some(lo) if v < lo => lo,
        _ => v,
    };
    match hi {
        Some(hi) if v > hi => hi,
        _ => v,
    }
}

/// The opset 6 attribute form: `min`/`max` attributes, defaulting to the
/// f32 lowest/highest values. F32 only -- opset 6 Clip predates Int
/// support, which only arrived with the opset >= 11 input form below.
fn clip_attrs(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let lo = node.attr_f("min").unwrap_or(f32::MIN);
    let hi = node.attr_f("max").unwrap_or(f32::MAX);
    match Node::input(inputs, 0)? {
        Tensor::F32(xa) => Ok(vec![Tensor::F32(xa.mapv(|v| clamp(v, Some(lo), Some(hi))))]),
        other => Err(TurbonnxError::Type(format!(
            "Clip (opset < 11) only supports F32, got {:?}",
            other.dtype()
        ))),
    }
}

/// The opset >= 11 input form: `data` plus optional scalar `min`/`max`
/// inputs.
fn clip(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    if node.opset < 11 {
        return clip_attrs(node, inputs);
    }
    let x = Node::input(inputs, 0)?;
    let min = inputs.get(1).copied().flatten();
    let max = inputs.get(2).copied().flatten();

    fn bound<T: Copy>(
        t: Option<&Tensor>,
        extract: impl Fn(&Tensor) -> Result<T>,
    ) -> Result<Option<T>> {
        match t {
            None => Ok(None),
            Some(tensor) => Ok(Some(extract(tensor)?)),
        }
    }

    macro_rules! clip_variant {
        ($variant:ident) => {{
            let Tensor::$variant(xa) = x else {
                unreachable!()
            };
            let extract = |t: &Tensor| -> Result<_> {
                match t {
                    Tensor::$variant(a) if a.len() == 1 => Ok(*a.iter().next().expect("len == 1")),
                    Tensor::$variant(a) => Err(TurbonnxError::Shape(format!(
                        "Clip min/max must be scalar, got shape {:?}",
                        a.shape()
                    ))),
                    other => Err(TurbonnxError::Type(format!(
                        "Clip min/max dtype {:?} does not match input dtype",
                        other.dtype()
                    ))),
                }
            };
            let lo = bound(min, extract)?;
            let hi = bound(max, extract)?;
            Tensor::$variant(xa.mapv(|v| clamp(v, lo, hi)))
        }};
    }

    let out = match x {
        Tensor::F32(_) => clip_variant!(F32),
        Tensor::F64(_) => clip_variant!(F64),
        Tensor::I64(_) => clip_variant!(I64),
        Tensor::I32(_) => clip_variant!(I32),
        Tensor::I8(_) => clip_variant!(I8),
        Tensor::U8(_) => clip_variant!(U8),
        Tensor::Bool(_) => {
            return Err(TurbonnxError::Type(
                "Clip does not support Bool".to_string(),
            ));
        }
    };
    Ok(vec![out])
}
