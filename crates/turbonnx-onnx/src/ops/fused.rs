// Ported from onnxruntime v1.32.0 onnxruntime/contrib_ops/cpu/activations.h,
// onnxruntime/contrib_ops/cpu/quantization/matmul_integer_to_float.cc and
// dynamic_quantize_matmul.cc. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! The transformer and dynamic-int8 ops only the load-time optimiser builds
//! (`turbonnx.internal`): Gelu, QuickGelu, MatMulIntegerToFloat and
//! DynamicQuantizeMatMul. Each gives the decomposed graph's own result, bit
//! for bit. The two int8 ops write their F32 result straight from the GEMM
//! (`qgemm_f32`), with no i32 tensor between.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{
    BinOp, PackedA, PackedB, QA, UnaryOp, best_isa, pack_a, qgemm_f32_uninit, quantize_pack_a,
    unary_f32_in_place,
};

use super::{
    Node, arena, checked_product, count_copy, elementwise, quant, take_input, try_reserved_vec,
};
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
        // G2-R4, as the unfused graph's Erf: the guarded erf where a dynamic quantize reads it.
        fused_erf: !node.cache.reaches_quantize,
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

/// i32 result tensors the two fused int8 ops have built: only `to_float`'s
/// unfused steps build one.
static I32_INTERMEDIATES: AtomicU64 = AtomicU64::new(0);

/// How many i32 result tensors MatMulIntegerToFloat and DynamicQuantizeMatMul
/// have built in this process: 0 while every node takes `qgemm_f32`.
#[doc(hidden)]
pub fn i32_intermediates() -> u64 {
    I32_INTERMEDIATES.load(Ordering::Relaxed)
}

/// A scale or bias as values over the output's last axis (`n` columns): its
/// one value, or its `n` values when every other dim is 1, and it has at
/// most `rank` dims, so broadcasting it leaves an output of that rank as it
/// is. `None` for anything else.
fn row_values(t: &Tensor, rank: usize, n: usize) -> Option<&[f32]> {
    let Tensor::F32(a) = t else {
        return None;
    };
    let fits = match a.shape().split_last() {
        None => true,
        Some((&last, rest)) => (last == 1 || last == n) && rest.iter().all(|&d| d == 1),
    };
    (fits && a.ndim() <= rank).then(|| a.as_slice()).flatten()
}

/// What `qgemm_f32` needs besides A, when every operand fits it: the
/// session's packed B, B's zero points, B's scale and the bias as row
/// values, A's rows and the output shape.
struct Fast<'a> {
    packed: &'a PackedB,
    rows: usize,
    shape: Vec<usize>,
    b_zero: Vec<i32>,
    b_scale: &'a [f32],
    bias: Option<&'a [f32]>,
}

/// `Fast` for an A of `a_shape`; `None` sends the node to `to_float`'s
/// unfused steps, which also give any error.
fn fast<'a>(
    node: &'a Node,
    a_shape: &[usize],
    b_scale: &'a Tensor,
    b_zp: Option<&Tensor>,
    bias: Option<&'a Tensor>,
) -> Option<Fast<'a>> {
    let packed = node.cache.packed_b.as_deref()?;
    let (k, n) = (packed.k(), packed.n());
    let (&a_k, batch) = a_shape.split_last()?;
    if a_k != k || n == 0 {
        return None;
    }
    let rank = a_shape.len();
    let b_scale = row_values(b_scale, rank, n)?;
    let bias = match bias {
        Some(b) => Some(row_values(b, rank, n).filter(|v| v.len() == n)?),
        None => None,
    };
    let (b_zero, _) = if packed.is_signed() {
        quant::matmul_zero_points::<i8>("b_zero_point", b_zp, &[k, n], 2)
    } else {
        quant::matmul_zero_points::<u8>("b_zero_point", b_zp, &[k, n], 2)
    }
    .ok()?;
    let mut shape = batch.to_vec();
    shape.push(n);
    Some(Fast {
        packed,
        rows: batch.iter().try_fold(1usize, |r, &d| r.checked_mul(d))?,
        shape,
        b_zero,
        b_scale,
        bias,
    })
}

impl Fast<'_> {
    /// The checks `qgemm_rows` makes before packing A.
    fn check(&self) -> Result<()> {
        quant::check_packing("MatMulInteger", self.rows, self.packed.k())
    }

    /// `qgemm_f32` with the unfused graph's `a_scale * b_scale` into the F32
    /// result, which it writes once (no zero fill first).
    fn run(self, a: &PackedA, a_zero: i32, a_scale: &[f32]) -> Result<Vec<Tensor>> {
        let op = "MatMulInteger";
        let n = self.packed.n();
        let pick = |v: &[f32], j: usize| v[if v.len() == 1 { 0 } else { j }];
        let cols = a_scale.len().max(self.b_scale.len());
        let scale: Vec<f32> = (0..cols)
            .map(|j| pick(a_scale, j) * pick(self.b_scale, j))
            .collect();
        let len = checked_product(op, &[self.rows, n])?;
        let mut out: Vec<f32> = try_reserved_vec(op, len)?;
        qgemm_f32_uninit(
            best_isa(),
            a,
            a_zero,
            self.packed,
            &self.b_zero,
            &scale,
            self.bias,
            &mut out.spare_capacity_mut()[..len],
        )
        .map_err(quant::cpu_err)?;
        // SAFETY: on `Ok`, `qgemm_f32_uninit` wrote all `len` values.
        unsafe { out.set_len(len) };
        let y = ArrayD::from_shape_vec(IxDyn(&self.shape), out).expect("length matches shape");
        Ok(vec![Tensor::F32(y)])
    }
}

/// MatMulInteger, then the unfused graph's Cast to F32, Mul by `a_scale *
/// b_scale` and Add of the bias, as those ops: the path for operands
/// `qgemm_f32` doesn't take. The MatMulInteger runs from the B the session
/// packed when it holds one, and never reads `b` then.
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
    I32_INTERMEDIATES.fetch_add(1, Ordering::Relaxed);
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
/// zero point and an optional bias, in ORT's input order. A is packed in
/// B's layout and the result written by `qgemm_f32` when every operand fits.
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
    let (a_zp, b_zp, bias) = (get(4), get(5), get(6));
    let qa = match a {
        Tensor::U8(x) => x.as_slice().map(|s| (QA::U8(s), x.shape())),
        Tensor::I8(x) => x.as_slice().map(|s| (QA::I8(s), x.shape())),
        _ => None,
    };
    if let Some((qa, shape)) = qa
        && let Some(f) = fast(node, shape, b_scale, b_zp, bias)
        && let Some(a_scale) = row_values(a_scale, shape.len(), f.packed.n())
        && let Some(a_zero) = per_tensor_zero_point(qa, a_zp, shape)
    {
        f.check()?;
        let pa = pack_a(qa, f.rows, f.packed.k(), f.packed.layout()).map_err(quant::cpu_err)?;
        return f.run(&pa, a_zero, a_scale);
    }
    to_float(node, a, get(1), a_scale, a_zp, b_scale, b_zp, bias)
}

/// A's zero point as one value, per MatMulInteger's rules for an A of
/// `shape`; `None` when it is per row or invalid (`to_float` reports that).
fn per_tensor_zero_point(a: QA, zp: Option<&Tensor>, shape: &[usize]) -> Option<i32> {
    let (zps, per_row) = match a {
        QA::U8(_) => quant::matmul_zero_points::<u8>("a_zero_point", zp, shape, 1),
        QA::I8(_) => quant::matmul_zero_points::<i8>("a_zero_point", zp, shape, 1),
    }
    .ok()?;
    match zps.as_slice() {
        &[z] if !per_row => Some(z),
        _ => None,
    }
}

/// A quantised, packed A with its scale and zero point (`quantize_pack_a`).
type QuantisedA = Rc<(PackedA, f32, u8)>;

thread_local! {
    /// The run whose nodes this thread runs: its quantised As still to be
    /// read, by the name of the value quantised, with how many readers have
    /// yet to take each. `None` outside a run.
    static SHARED_A: RefCell<Option<HashMap<String, (usize, QuantisedA)>>> =
        const { RefCell::new(None) };
}

/// Installs an empty `SHARED_A` for one run's nodes on this thread, and puts
/// back what was there (a run nested on a pool worker) when dropped.
pub(crate) struct SharedAScope(Option<HashMap<String, (usize, QuantisedA)>>);

impl SharedAScope {
    pub(crate) fn enter() -> SharedAScope {
        let outer = SHARED_A
            .try_with(|s| s.borrow_mut().replace(HashMap::new()))
            .ok()
            .flatten();
        SharedAScope(outer)
    }
}

impl Drop for SharedAScope {
    fn drop(&mut self) {
        let outer = self.0.take();
        let _ = SHARED_A.try_with(|s| *s.borrow_mut() = outer);
    }
}

/// `quantize()` of the value `name`, which `readers` DynamicQuantizeMatMuls
/// quantise in this run: the first makes it, the others take it, and the
/// last one's take drops it. Each checks the shape it needs, so a mismatch
/// (which the optimiser never makes) only costs a quantisation of its own.
fn shared_a(
    name: &str,
    readers: usize,
    fits: impl Fn(&PackedA) -> bool,
    quantize: impl FnOnce() -> Result<(PackedA, f32, u8)>,
) -> Result<QuantisedA> {
    if readers < 2 {
        return Ok(Rc::new(quantize()?));
    }
    let taken = SHARED_A
        .try_with(|s| {
            let mut s = s.borrow_mut();
            let map = s.as_mut()?;
            let (left, a) = map.get_mut(name)?;
            if !fits(&a.0) {
                return None;
            }
            let a = Rc::clone(a);
            *left -= 1;
            if *left == 0 {
                map.remove(name);
            }
            Some(a)
        })
        .ok()
        .flatten();
    if let Some(a) = taken {
        return Ok(a);
    }
    let a = Rc::new(quantize()?);
    // A reader the shared A doesn't fit keeps its own and leaves the entry to the others.
    let _ = SHARED_A.try_with(|s| {
        if let Some(map) = s.borrow_mut().as_mut() {
            map.entry(name.to_string())
                .or_insert_with(|| (readers - 1, Rc::clone(&a)));
        }
    });
    Ok(a)
}

/// DynamicQuantizeMatMul: A (F32), B, B's scale, B's zero point and an
/// optional bias. A is quantised as DynamicQuantizeLinear does, straight into
/// B's packed layout (`quantize_pack_a`), when every operand fits
/// `qgemm_f32`; else by DynamicQuantizeLinear itself, then `to_float`. Either
/// way the result is the unfused graph's.
pub(crate) fn dynamic_quantize_matmul(
    node: &Node,
    inputs: &[Option<&Tensor>],
) -> Result<Vec<Tensor>> {
    let get = |k: usize| inputs.get(k).copied().flatten();
    let x = Node::input(inputs, 0)?;
    let b_scale = Node::input(inputs, 2)?;
    if let Tensor::F32(xa) = x
        && let Some(f) = fast(node, xa.shape(), b_scale, get(3), get(4))
    {
        f.check()?;
        let (k, layout) = (f.packed.k(), f.packed.layout());
        let fits = |a: &PackedA| a.m() == f.rows && a.k() == k && a.layout() == layout;
        let qa = shared_a(&node.proto.input[0], node.cache.a_readers, fits, || {
            // A strided view is copied to row-major first.
            if !xa.is_standard_layout() {
                count_copy(xa.len());
            }
            let xa = xa.as_standard_layout();
            let xs = xa.as_slice().expect("standard layout is contiguous");
            quantize_pack_a(xs, f.rows, k, layout).map_err(quant::cpu_err)
        })?;
        let (pa, a_scale, a_zero) = &*qa;
        return f.run(pa, i32::from(*a_zero), &[*a_scale]);
    }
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

    use super::{Node, SharedAScope, binary, proto, shared_a};
    use crate::tensor::Tensor;

    /// A reader whose packed A doesn't fit quantises its own and leaves
    /// the shared entry to the readers it fits.
    #[test]
    fn shared_a_miss_keeps_the_entry() {
        let _scope = SharedAScope::enter();
        let pack = |v: f32| {
            move || {
                turbonnx_cpu::quantize_pack_a(&[v; 8], 1, 8, turbonnx_cpu::Layout::Dot4)
                    .map_err(crate::ops::quant::cpu_err)
            }
        };
        let first = shared_a("x", 3, |_| true, pack(1.0)).unwrap();
        let miss = shared_a("x", 3, |_| false, pack(2.0)).unwrap();
        let last = shared_a("x", 3, |_| true, pack(3.0)).unwrap();
        assert!(!std::rc::Rc::ptr_eq(&first, &miss));
        assert!(
            std::rc::Rc::ptr_eq(&first, &last),
            "the miss replaced the shared A"
        );
    }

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
