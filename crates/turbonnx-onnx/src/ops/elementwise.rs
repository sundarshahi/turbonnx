// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/math/element_wise_ops.cc,
// onnxruntime/core/providers/cpu/activation/activations.h.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Elementwise binary ops, with numpy-style multidirectional broadcasting;
//! unary activations/math; logic; Where. Cast lives in `cast.rs`.
//!
//! F32 Add/Sub/Mul/Div/Pow/PRelu and the F32 activations run turbonnx-cpu's
//! kernels when the layout allows (`binary`, `unary`); everything else, and
//! every other dtype, takes the ndarray path below, which the kernels match
//! bit for bit.

use std::borrow::Cow;

use crate::error::{Result, TurbonnxError};
use crate::ops::quant::cpu_err;
use crate::ops::{
    Node, arena, broadcast_strides, check_out, checked_alloc, take_input, try_filled_vec,
};
use crate::tensor::Tensor;
use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{
    BinOp, UnaryOp, binary_f32, binary_f32_in_place, classify_broadcast, unary_f32_in_place,
};

/// An op's general (ndarray) implementation.
pub(crate) type OpFn = fn(&Node, &[Option<&Tensor>]) -> Result<Vec<Tensor>>;

pub(crate) fn lend<'a>(inputs: &'a [Option<Cow<'_, Tensor>>]) -> Vec<Option<&'a Tensor>> {
    inputs.iter().map(|t| t.as_deref()).collect()
}

/// A binary F32 op through turbonnx-cpu when both operands are F32 and
/// their broadcast is a run pattern (a strided operand is copied to standard
/// layout first), else `general`. The result
/// goes into an owned operand that already has the output's shape, when
/// there is one.
pub(crate) fn binary(
    node: &Node,
    mut inputs: Vec<Option<Cow<'_, Tensor>>>,
    op: BinOp,
    general: OpFn,
) -> Result<Vec<Tensor>> {
    let f32_shape = |i: usize| match inputs.get(i).and_then(|t| t.as_deref()) {
        Some(Tensor::F32(a)) => Some(a.shape().to_vec()),
        _ => None,
    };
    let (Some(sa), Some(sb)) = (f32_shape(0), f32_shape(1)) else {
        return general(node, &lend(&inputs));
    };
    let Some((shape, bc)) = broadcast_shape(&sa, &sb).ok().and_then(|s| {
        let bc = classify_broadcast(&sa, &sb, &s)?;
        Some((s, bc))
    }) else {
        return general(node, &lend(&inputs));
    };
    // A strided F32 operand (a Concat or Transpose result in another memory
    // order) is copied to standard layout: one copy costs far less than the
    // general path's per-element broadcast walk, and an elementwise op gives
    // the same values in any layout.
    for t in inputs.iter_mut().take(2).flatten() {
        if let Tensor::F32(a) = t.as_ref()
            && !a.is_standard_layout()
        {
            crate::ops::count_copy(a.len());
            let copy = Cow::Owned(Tensor::F32(arena::standard_copy(a.view())));
            arena::recycle_owned([Some(std::mem::replace(t, copy))]);
        }
    }
    // The general path's size check, also when the result reuses an input.
    let len = checked_alloc::<f32>("broadcast", &shape)?;
    let (a, b) = (take_input(&mut inputs, 0)?, take_input(&mut inputs, 1)?);
    let fits = |t: &Cow<'_, Tensor>| matches!(t, Cow::Owned(t) if t.shape() == shape.as_slice());
    let (Tensor::F32(aa), Tensor::F32(bb)) = (a.as_ref(), b.as_ref()) else {
        unreachable!("both operands checked to be F32 above")
    };
    if !fits(&a) && !fits(&b) {
        // The standard-layout copies above kept both shapes, so `bc` holds.
        let mut out = try_filled_vec("broadcast", len, 0.0f32)?;
        let (sa, sb) = (aa.as_slice(), bb.as_slice());
        binary_f32(
            op,
            sa.expect("standard"),
            sb.expect("standard"),
            &bc,
            &mut out,
        )
        .map_err(cpu_err)?;
        let out = ArrayD::from_shape_vec(IxDyn(&shape), out)
            .map_err(|e| TurbonnxError::Shape(format!("broadcast collect failed: {e}")))?;
        arena::recycle_owned([Some(a), Some(b)]);
        return Ok(vec![Tensor::F32(out)]);
    }
    let a_is_lhs = fits(&a);
    let (dst, other) = if a_is_lhs { (a, b) } else { (b, a) };
    let (Cow::Owned(Tensor::F32(mut dst)), Tensor::F32(o)) = (dst, other.as_ref()) else {
        unreachable!("an owned F32 operand checked above")
    };
    // Mirrors the (a, b) classification, which succeeded.
    let bc = classify_broadcast(&shape, o.shape(), &shape).expect("classified above");
    let d = dst.as_slice_mut().expect("standard");
    binary_f32_in_place(op, d, o.as_slice().expect("standard"), &bc, a_is_lhs).map_err(cpu_err)?;
    arena::recycle_owned([Some(other)]);
    Ok(vec![Tensor::F32(dst)])
}

/// The kernel op for a unary node on a contiguous F32 input, `None` for the
/// general path. Clip's bounds are read here, with the general path's errors.
fn unary_kind(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Option<UnaryOp>> {
    let Some(Some(Tensor::F32(x))) = inputs.first() else {
        return Ok(None);
    };
    if x.as_slice_memory_order().is_none() {
        return Ok(None);
    }
    Ok(Some(match node.op_type {
        "Relu" => UnaryOp::Relu,
        "Sigmoid" => UnaryOp::Sigmoid,
        "HardSigmoid" => UnaryOp::HardSigmoid {
            alpha: node.attr_f("alpha").unwrap_or(0.2),
            beta: node.attr_f("beta").unwrap_or(0.5),
        },
        "HardSwish" => UnaryOp::HardSwish,
        "Sqrt" => UnaryOp::Sqrt,
        "Exp" => UnaryOp::Exp,
        // G2-R4: an Erf a dynamic quantize reads keeps MLAS's scalar-loop bits.
        "Erf" if node.cache.reaches_quantize => UnaryOp::Erf,
        "Erf" => UnaryOp::ErfFused,
        "Clip" if node.opset < 11 => UnaryOp::Clip {
            min: node.attr_f("min").unwrap_or(f32::MIN),
            max: node.attr_f("max").unwrap_or(f32::MAX),
        },
        "Clip" => {
            let f32_of: fn(&Tensor) -> Option<&ArrayD<f32>> = |t| match t {
                Tensor::F32(a) => Some(a),
                _ => None,
            };
            let min = clip_bound(inputs.get(1).copied().flatten(), f32_of)?;
            let max = clip_bound(inputs.get(2).copied().flatten(), f32_of)?;
            UnaryOp::Clip {
                min: min.unwrap_or(f32::NEG_INFINITY),
                max: max.unwrap_or(f32::INFINITY),
            }
        }
        _ => return Ok(None),
    }))
}

/// A unary F32 op through turbonnx-cpu, in place in an owned input (a lent
/// one is copied into the output first), else `general`.
pub(crate) fn unary(
    node: &Node,
    mut inputs: Vec<Option<Cow<'_, Tensor>>>,
    general: OpFn,
) -> Result<Vec<Tensor>> {
    let op = {
        let refs = lend(&inputs);
        match unary_kind(node, &refs)? {
            Some(op) => op,
            None => return general(node, &refs),
        }
    };
    let mut x = match take_input(&mut inputs, 0)? {
        Cow::Owned(Tensor::F32(a)) => a,
        Cow::Borrowed(Tensor::F32(a)) => {
            // A whole-input copy, before the in-place kernel.
            crate::ops::count_copy(a.len());
            arena::clone_array(a)
        }
        _ => unreachable!("F32 checked by unary_kind"),
    };
    let xs = x
        .as_slice_memory_order_mut()
        .expect("contiguous, checked by unary_kind");
    unary_f32_in_place(op, xs);
    Ok(vec![Tensor::F32(x)])
}

/// Numpy multidirectional broadcasting: aligns shapes from the right,
/// treating a missing or `1` dimension as stretchable. Shared by every op
/// that broadcasts.
pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let n = a.len().max(b.len());
    let mut out = vec![0usize; n];
    for i in 0..n {
        let da = a.len().checked_sub(1 + i).map(|idx| a[idx]).unwrap_or(1);
        let db = b.len().checked_sub(1 + i).map(|idx| b[idx]).unwrap_or(1);
        let d = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return Err(TurbonnxError::Shape(format!(
                "cannot broadcast shapes {a:?} and {b:?}"
            )));
        };
        out[n - 1 - i] = d;
    }
    Ok(out)
}

/// Broadcasts `a` and `b` to `shape` and zips them through `op`. `a` and
/// `b` may differ in element type (e.g. Pow's independently-typed
/// base/exponent), and `op` may return a type different from either (e.g.
/// comparisons go numeric -> `bool`).
fn broadcast_zip<T1: Copy, T2: Copy, O>(
    a: &ArrayD<T1>,
    b: &ArrayD<T2>,
    shape: &[usize],
    op: impl Fn(T1, T2) -> O,
) -> Result<ArrayD<O>> {
    checked_alloc::<O>("broadcast", shape)?;
    let av = a.broadcast(IxDyn(shape)).ok_or_else(|| {
        TurbonnxError::Shape(format!("cannot broadcast {:?} to {shape:?}", a.shape()))
    })?;
    let bv = b.broadcast(IxDyn(shape)).ok_or_else(|| {
        TurbonnxError::Shape(format!("cannot broadcast {:?} to {shape:?}", b.shape()))
    })?;
    let data: Vec<O> = av.iter().zip(bv.iter()).map(|(&x, &y)| op(x, y)).collect();
    ArrayD::from_shape_vec(IxDyn(shape), data)
        .map_err(|e| TurbonnxError::Shape(format!("broadcast collect failed: {e}")))
}

/// Shared skeleton for a homogeneous-dtype binary op over the six numeric
/// M1 dtypes: checks the dtype match, computes the broadcast shape, and
/// dispatches `$float_op` for F32/F64 or `$int_op` (an `i64`/`i32`/`i8`/`u8`
/// inherent method, e.g. `wrapping_add`) for the integer dtypes. Bool is
/// always `Err(Type)`.
macro_rules! binary_numeric_op {
    ($name:ident, $opname:literal, $float_op:tt, $int_op:ident) => {
        pub(crate) fn $name(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
            let a = Node::input(inputs, 0)?;
            let b = Node::input(inputs, 1)?;
            if a.dtype() != b.dtype() {
                return Err(TurbonnxError::Type(format!(
                    "{} dtype mismatch: {:?} vs {:?}",
                    $opname,
                    a.dtype(),
                    b.dtype()
                )));
            }
            let shape = broadcast_shape(a.shape(), b.shape())?;
            let out = match (a, b) {
                (Tensor::F32(aa), Tensor::F32(bb)) => {
                    Tensor::F32(broadcast_zip(aa, bb, &shape, |x, y| x $float_op y)?)
                }
                (Tensor::F64(aa), Tensor::F64(bb)) => {
                    Tensor::F64(broadcast_zip(aa, bb, &shape, |x, y| x $float_op y)?)
                }
                (Tensor::I64(aa), Tensor::I64(bb)) => {
                    Tensor::I64(broadcast_zip(aa, bb, &shape, i64::$int_op)?)
                }
                (Tensor::I32(aa), Tensor::I32(bb)) => {
                    Tensor::I32(broadcast_zip(aa, bb, &shape, i32::$int_op)?)
                }
                (Tensor::I8(aa), Tensor::I8(bb)) => {
                    Tensor::I8(broadcast_zip(aa, bb, &shape, i8::$int_op)?)
                }
                (Tensor::U8(aa), Tensor::U8(bb)) => {
                    Tensor::U8(broadcast_zip(aa, bb, &shape, u8::$int_op)?)
                }
                (Tensor::Bool(_), Tensor::Bool(_)) => {
                    return Err(TurbonnxError::Type(format!(
                        "{} does not support Bool",
                        $opname
                    )));
                }
                _ => unreachable!("dtype equality already checked above"),
            };
            Ok(vec![out])
        }
    };
}

// Integer addition/subtraction/multiplication use the `wrapping_*` methods
// -- debug builds panic on overflow otherwise, and no panics is a hard
// rule. Mismatched input dtypes are `Err(Type)`.
binary_numeric_op!(add, "Add", +, wrapping_add);
binary_numeric_op!(sub, "Sub", -, wrapping_sub);
binary_numeric_op!(mul, "Mul", *, wrapping_mul);

/// Div: float division is plain `/` (inf/NaN on zero, never a panic).
/// Integer division by zero is `Err(Model)` (checked up front, against the
/// un-broadcast divisor -- broadcasting only repeats values, so a zero
/// anywhere in `b` reaches the output). Otherwise `wrapping_div`, so
/// `MIN / -1` wraps instead of panicking.
pub(crate) fn div(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let b = Node::input(inputs, 1)?;
    if a.dtype() != b.dtype() {
        return Err(TurbonnxError::Type(format!(
            "Div dtype mismatch: {:?} vs {:?}",
            a.dtype(),
            b.dtype()
        )));
    }
    let shape = broadcast_shape(a.shape(), b.shape())?;

    macro_rules! int_div {
        ($Variant:ident) => {{
            let (Tensor::$Variant(aa), Tensor::$Variant(bb)) = (a, b) else {
                unreachable!("dtype equality already checked above")
            };
            if bb.iter().any(|&v| v == 0) {
                return Err(TurbonnxError::Model("Integer division by zero".to_string()));
            }
            Tensor::$Variant(broadcast_zip(aa, bb, &shape, |x, y| x.wrapping_div(y))?)
        }};
    }

    let out = match (a, b) {
        (Tensor::F32(aa), Tensor::F32(bb)) => {
            Tensor::F32(broadcast_zip(aa, bb, &shape, |x, y| x / y)?)
        }
        (Tensor::F64(aa), Tensor::F64(bb)) => {
            Tensor::F64(broadcast_zip(aa, bb, &shape, |x, y| x / y)?)
        }
        (Tensor::I64(_), Tensor::I64(_)) => int_div!(I64),
        (Tensor::I32(_), Tensor::I32(_)) => int_div!(I32),
        (Tensor::I8(_), Tensor::I8(_)) => int_div!(I8),
        (Tensor::U8(_), Tensor::U8(_)) => int_div!(U8),
        (Tensor::Bool(_), Tensor::Bool(_)) => {
            return Err(TurbonnxError::Type("Div does not support Bool".to_string()));
        }
        _ => unreachable!("dtype equality already checked above"),
    };
    Ok(vec![out])
}

/// Converts a Pow operand (base or exponent) to `f64` for the computation.
trait PowOperand: Copy {
    fn to_pow_f64(self) -> f64;
}

impl PowOperand for f32 {
    fn to_pow_f64(self) -> f64 {
        f64::from(self)
    }
}
impl PowOperand for f64 {
    fn to_pow_f64(self) -> f64 {
        self
    }
}
impl PowOperand for i32 {
    fn to_pow_f64(self) -> f64 {
        f64::from(self)
    }
}
impl PowOperand for i64 {
    fn to_pow_f64(self) -> f64 {
        self as f64
    }
}

/// A Pow base dtype: also casts the `f64` result back, with `as` (which
/// saturates instead of panicking on a negative or huge exponent).
trait PowBase: PowOperand {
    fn from_pow_f64(v: f64) -> Self;
}

impl PowBase for f32 {
    fn from_pow_f64(v: f64) -> Self {
        v as f32
    }
}
impl PowBase for f64 {
    fn from_pow_f64(v: f64) -> Self {
        v
    }
}
impl PowBase for i32 {
    fn from_pow_f64(v: f64) -> Self {
        v as i32
    }
}
impl PowBase for i64 {
    fn from_pow_f64(v: f64) -> Self {
        v as i64
    }
}

/// `x^y`, computed in `f64` regardless of `T`/`E` and cast back to the
/// base's type `T`. This mirrors `std::pow`'s own promotion of its
/// arguments to a common floating type, which is what ORT's `PowImpl<T,
/// E>` relies on for every `T`/`E` combination (including same-type pairs
/// like `f32`/`f32`) -- there's no need for a separate same-type fast path.
fn pow_f64<T: PowBase, E: PowOperand>(x: T, y: E) -> T {
    T::from_pow_f64(x.to_pow_f64().powf(y.to_pow_f64()))
}

/// Pow: base and exponent dtype are independent, per ORT's Pow-12+ kernel
/// (`element_wise_ops.cc`'s `EnabledPow12BaseTypes`/`EnabledPow12ExpTypes`),
/// which registers `{i32, i64, f32, f64}` for each -- I8/U8/Bool play
/// neither role. The output dtype is the base's dtype.
pub(crate) fn pow(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let b = Node::input(inputs, 1)?;
    let shape = broadcast_shape(a.shape(), b.shape())?;

    macro_rules! pow_arms {
        ($(($Base:ident, $Exp:ident)),+ $(,)?) => {
            match (a, b) {
                $(
                    (Tensor::$Base(aa), Tensor::$Exp(bb)) => {
                        Tensor::$Base(broadcast_zip(aa, bb, &shape, pow_f64)?)
                    }
                )+
                _ => {
                    return Err(TurbonnxError::Type(format!(
                        "Pow does not support base {:?} with exponent {:?}",
                        a.dtype(),
                        b.dtype()
                    )));
                }
            }
        };
    }

    let out = pow_arms!(
        (F32, F32),
        (F32, F64),
        (F32, I32),
        (F32, I64),
        (F64, F32),
        (F64, F64),
        (F64, I32),
        (F64, I64),
        (I32, F32),
        (I32, F64),
        (I32, I32),
        (I32, I64),
        (I64, F32),
        (I64, F64),
        (I64, I32),
        (I64, I64),
    );
    Ok(vec![out])
}

/// Mod: `fmod` (default 0) selects between `Modulus` (sign follows the
/// divisor, Python's `%`) and `FMod`/`std::fmod` (sign follows the
/// dividend, C's `fmod`). Both forms exist for integer and float dtypes.
/// Integer modulo by zero is `Err(Model)`, checked up front like `Div`;
/// `wrapping_rem` never overflows (even `MIN % -1`, whose mathematical
/// remainder is always 0) once zero itself is excluded.
pub(crate) fn modulo(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let b = Node::input(inputs, 1)?;
    if a.dtype() != b.dtype() {
        return Err(TurbonnxError::Type(format!(
            "Mod dtype mismatch: {:?} vs {:?}",
            a.dtype(),
            b.dtype()
        )));
    }
    let fmod = node.attr_i("fmod").unwrap_or(0) != 0;
    let shape = broadcast_shape(a.shape(), b.shape())?;

    macro_rules! signed_int_mod {
        ($Variant:ident, $T:ty) => {{
            let (Tensor::$Variant(aa), Tensor::$Variant(bb)) = (a, b) else {
                unreachable!("dtype equality already checked above")
            };
            if bb.iter().any(|&v| v == 0) {
                return Err(TurbonnxError::Model("Integer modulo by zero".to_string()));
            }
            let op = move |x: $T, y: $T| {
                let r = x.wrapping_rem(y);
                if fmod || r == 0 || (r < 0) == (y < 0) {
                    r
                } else {
                    r.wrapping_add(y)
                }
            };
            Tensor::$Variant(broadcast_zip(aa, bb, &shape, op)?)
        }};
    }

    macro_rules! float_mod {
        ($Variant:ident, $T:ty) => {{
            let (Tensor::$Variant(aa), Tensor::$Variant(bb)) = (a, b) else {
                unreachable!("dtype equality already checked above")
            };
            let op = move |x: $T, y: $T| {
                let r = x % y; // Rust's float `%` is `fmod`.
                if fmod {
                    r
                } else if r == 0.0 {
                    r.copysign(y)
                } else if (r < 0.0) == (y < 0.0) {
                    r
                } else {
                    r + y
                }
            };
            Tensor::$Variant(broadcast_zip(aa, bb, &shape, op)?)
        }};
    }

    // ORT's `CallModImpl` for floating-point types: `ORT_ENFORCE(fmod ||
    // supports_float_floor_mod, ...)`. `supports_float_floor_mod` only turns
    // on at opset >= 28 (`Mod::Mod`'s `SinceVersion() >= 28`); below that, a
    // float Mod with `fmod` unset is a model error, not a silent FloorMod.
    let supports_float_floor_mod = node.opset >= 28;
    if matches!(a, Tensor::F32(_) | Tensor::F64(_)) && !fmod && !supports_float_floor_mod {
        return Err(TurbonnxError::Model(
            "Mod: 'fmod' must be 1 for floating point types before opset 28".to_string(),
        ));
    }

    let out = match (a, b) {
        (Tensor::F32(_), Tensor::F32(_)) => float_mod!(F32, f32),
        (Tensor::F64(_), Tensor::F64(_)) => float_mod!(F64, f64),
        (Tensor::I64(_), Tensor::I64(_)) => signed_int_mod!(I64, i64),
        (Tensor::I32(_), Tensor::I32(_)) => signed_int_mod!(I32, i32),
        (Tensor::I8(_), Tensor::I8(_)) => signed_int_mod!(I8, i8),
        (Tensor::U8(aa), Tensor::U8(bb)) => {
            // Unsigned: `FMod` and `Modulus` coincide (no sign to adjust).
            if bb.iter().any(|&v| v == 0) {
                return Err(TurbonnxError::Model("Integer modulo by zero".to_string()));
            }
            Tensor::U8(broadcast_zip(aa, bb, &shape, u8::wrapping_rem)?)
        }
        (Tensor::Bool(_), Tensor::Bool(_)) => {
            return Err(TurbonnxError::Type("Mod does not support Bool".to_string()));
        }
        _ => unreachable!("dtype equality already checked above"),
    };
    Ok(vec![out])
}

/// Shared skeleton for a unary F32/F64 math/activation op. Any other dtype
/// is `Err(Type)`. `pub(crate)` so `erf.rs` can reuse it.
pub(crate) fn unary_float(
    op_name: &str,
    x: &Tensor,
    f32_op: impl Fn(f32) -> f32,
    f64_op: impl Fn(f64) -> f64,
) -> Result<Tensor> {
    match x {
        Tensor::F32(a) => Ok(Tensor::F32(arena::map_array(a, f32_op))),
        Tensor::F64(a) => Ok(Tensor::F64(a.mapv(f64_op))),
        other => Err(TurbonnxError::Type(format!(
            "{op_name} does not support {:?}",
            other.dtype()
        ))),
    }
}

macro_rules! unary_op {
    ($name:ident, $opname:literal, $f32_op:expr, $f64_op:expr) => {
        pub(crate) fn $name(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
            Ok(vec![unary_float(
                $opname,
                Node::input(inputs, 0)?,
                $f32_op,
                $f64_op,
            )?])
        }
    };
}

unary_op!(sqrt, "Sqrt", f32::sqrt, f64::sqrt);
unary_op!(exp, "Exp", turbonnx_cpu::exp_f32, f64::exp);
unary_op!(sin, "Sin", f32::sin, f64::sin);
unary_op!(cos, "Cos", f32::cos, f64::cos);
/// Erf off the contiguous-F32 path (`unary_kind`): an F32 input in another layout takes the
/// same body as there (`NodeCache::reaches_quantize`); F64 is MLAS's f32 polynomial.
pub(crate) fn erf(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    if let Tensor::F32(a) = x {
        let mut out = arena::map_array(a, |v| v);
        let s = out
            .as_slice_memory_order_mut()
            .expect("map_array is contiguous");
        if node.cache.reaches_quantize {
            turbonnx_cpu::erf_in_place(s);
        } else {
            turbonnx_cpu::erf_fused_in_place(s);
        }
        return Ok(vec![Tensor::F32(out)]);
    }
    Ok(vec![unary_float(
        "Erf",
        x,
        turbonnx_cpu::erf_f32,
        |v: f64| f64::from(turbonnx_cpu::erf_f32(v as f32)),
    )?])
}

/// Relu: F32/F64 throughout, a NaN staying NaN as in ORT (as
/// `turbonnx_cpu`'s kernel); ORT also registers int8 and int32 from opset
/// 14, the version that added them to the type constraint.
pub(crate) fn relu(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    Ok(vec![match x {
        Tensor::I8(a) if node.opset >= 14 => Tensor::I8(a.mapv(|v| v.max(0))),
        Tensor::I32(a) if node.opset >= 14 => Tensor::I32(a.mapv(|v| v.max(0))),
        _ => unary_float(
            "Relu",
            x,
            |v: f32| if v.is_nan() { v } else { v.max(0.0) },
            |v: f64| if v.is_nan() { v } else { v.max(0.0) },
        )?,
    }])
}
unary_op!(sigmoid, "Sigmoid", turbonnx_cpu::sigmoid_f32, |v: f64| 1.0
    / (1.0 + (-v).exp()));

/// HardSigmoid: `clamp(alpha * x + beta, 0, 1)`. `alpha`/`beta` default to
/// the ONNX spec's 0.2/0.5.
pub(crate) fn hard_sigmoid(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let alpha = node.attr_f("alpha").unwrap_or(0.2);
    let beta = node.attr_f("beta").unwrap_or(0.5);
    let x = Node::input(inputs, 0)?;
    Ok(vec![unary_float(
        "HardSigmoid",
        x,
        move |v| (alpha * v + beta).clamp(0.0, 1.0),
        move |v| (f64::from(alpha) * v + f64::from(beta)).clamp(0.0, 1.0),
    )?])
}

/// HardSwish: `x * HardSigmoid(x; alpha=1/6, beta=1/2)`. Not an ORT CPU
/// kernel (only its CUDA/JS/WebGPU/QNN providers have one): ORT runs the
/// spec's function body, HardSigmoid with `alpha` the float 1/6 and then a
/// Mul, so `x * 1/6` is a multiply here too, rounded on its own.
pub(crate) fn hard_swish(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    Ok(vec![unary_float(
        "HardSwish",
        x,
        |v: f32| v * (v * (1.0 / 6.0) + 0.5).clamp(0.0, 1.0),
        |v: f64| v * (v * (1.0 / 6.0) + 0.5).clamp(0.0, 1.0),
    )?])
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

/// ORT's `TensorShape::IsScalar`: rank 0, or rank 1 with a single element.
/// A shape like `[1, 1]` has exactly one element too, but is not a scalar
/// by this definition.
fn is_scalar_shape(shape: &[usize]) -> bool {
    matches!(shape, [] | [1])
}

/// An opset >= 11 Clip `min`/`max` input: absent is `None`; otherwise a
/// scalar of the input's dtype (`of` picks it out), else `Err`.
fn clip_bound<T: Copy>(
    t: Option<&Tensor>,
    of: fn(&Tensor) -> Option<&ArrayD<T>>,
) -> Result<Option<T>> {
    let Some(t) = t else { return Ok(None) };
    match of(t) {
        Some(a) if is_scalar_shape(a.shape()) => Ok(Some(
            *a.iter().next().expect("scalar has exactly one element"),
        )),
        Some(a) => Err(TurbonnxError::Shape(format!(
            "Clip min/max must be scalar, got shape {:?}",
            a.shape()
        ))),
        None => Err(TurbonnxError::Type(format!(
            "Clip min/max dtype {:?} does not match input dtype",
            t.dtype()
        ))),
    }
}

/// The opset 6 attribute form: `min`/`max` attributes, defaulting to the
/// f32 lowest/highest values. F32 only -- opset 6 Clip predates Int
/// support, which only arrived with the opset >= 11 input form below.
fn clip_attrs(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let lo = node.attr_f("min").unwrap_or(f32::MIN);
    let hi = node.attr_f("max").unwrap_or(f32::MAX);
    match Node::input(inputs, 0)? {
        Tensor::F32(xa) => Ok(vec![Tensor::F32(arena::map_array(xa, |v| {
            clamp(v, Some(lo), Some(hi))
        }))]),
        other => Err(TurbonnxError::Type(format!(
            "Clip (opset < 11) only supports F32, got {:?}",
            other.dtype()
        ))),
    }
}

/// The opset >= 11 input form: `data` plus optional scalar `min`/`max`
/// inputs. `min`/`max` must be scalars per ORT's `TensorShape::IsScalar`
/// (shape `[]` or `[1]`); anything else, e.g. `[1,1]` or `[2]`, is
/// `Err(Shape)`.
pub(crate) fn clip(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    if node.opset < 11 {
        return clip_attrs(node, inputs);
    }
    let x = Node::input(inputs, 0)?;
    let min = inputs.get(1).copied().flatten();
    let max = inputs.get(2).copied().flatten();

    macro_rules! clip_variant {
        ($variant:ident) => {{
            let Tensor::$variant(xa) = x else {
                unreachable!()
            };
            let of: fn(&Tensor) -> Option<&ArrayD<_>> = |t| match t {
                Tensor::$variant(a) => Some(a),
                _ => None,
            };
            let lo = clip_bound(min, of)?;
            let hi = clip_bound(max, of)?;
            Tensor::$variant(arena::map_array(xa, |v| clamp(v, lo, hi)))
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

/// PRelu: `x >= 0 ? x : slope * x`, broadcasting `x` against `slope`. F32/F64 only.
pub(crate) fn prelu(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    let slope = Node::input(inputs, 1)?;
    if x.dtype() != slope.dtype() {
        return Err(TurbonnxError::Type(format!(
            "PRelu dtype mismatch: {:?} vs {:?}",
            x.dtype(),
            slope.dtype()
        )));
    }
    let shape = broadcast_shape(x.shape(), slope.shape())?;
    let out = match (x, slope) {
        (Tensor::F32(xa), Tensor::F32(sa)) => {
            Tensor::F32(broadcast_zip(xa, sa, &shape, |x, s| {
                if x >= 0.0 { x } else { s * x }
            })?)
        }
        (Tensor::F64(xa), Tensor::F64(sa)) => {
            Tensor::F64(broadcast_zip(xa, sa, &shape, |x, s| {
                if x >= 0.0 { x } else { s * x }
            })?)
        }
        _ => {
            return Err(TurbonnxError::Type(format!(
                "PRelu does not support {:?}",
                x.dtype()
            )));
        }
    };
    Ok(vec![out])
}

/// Not: Bool only.
pub(crate) fn not(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    match Node::input(inputs, 0)? {
        Tensor::Bool(a) => Ok(vec![Tensor::Bool(a.mapv(|v| !v))]),
        other => Err(TurbonnxError::Type(format!(
            "Not does not support {:?}",
            other.dtype()
        ))),
    }
}

/// And: Bool only, with broadcasting.
pub(crate) fn and(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let a = Node::input(inputs, 0)?;
    let b = Node::input(inputs, 1)?;
    match (a, b) {
        (Tensor::Bool(aa), Tensor::Bool(bb)) => {
            let shape = broadcast_shape(aa.shape(), bb.shape())?;
            Ok(vec![Tensor::Bool(broadcast_zip(
                aa,
                bb,
                &shape,
                |x, y| x && y,
            )?)])
        }
        _ => Err(TurbonnxError::Type(format!(
            "And requires Bool inputs, got {:?} and {:?}",
            a.dtype(),
            b.dtype()
        ))),
    }
}

/// Shared skeleton for a comparison: numeric dtypes always compare; an
/// optional trailing `bool: $bool_op` arm (only `Equal` passes one) adds
/// Bool support. Output is always `Bool`.
macro_rules! comparison_op {
    ($name:ident, $opname:literal, $op:tt $(, bool: $bool_op:tt)?) => {
        pub(crate) fn $name(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
            let a = Node::input(inputs, 0)?;
            let b = Node::input(inputs, 1)?;
            if a.dtype() != b.dtype() {
                return Err(TurbonnxError::Type(format!(
                    "{} dtype mismatch: {:?} vs {:?}",
                    $opname,
                    a.dtype(),
                    b.dtype()
                )));
            }
            let shape = broadcast_shape(a.shape(), b.shape())?;
            let out: ArrayD<bool> = match (a, b) {
                (Tensor::F32(aa), Tensor::F32(bb)) => {
                    broadcast_zip(aa, bb, &shape, |x: f32, y: f32| x $op y)?
                }
                (Tensor::F64(aa), Tensor::F64(bb)) => {
                    broadcast_zip(aa, bb, &shape, |x: f64, y: f64| x $op y)?
                }
                (Tensor::I64(aa), Tensor::I64(bb)) => {
                    broadcast_zip(aa, bb, &shape, |x: i64, y: i64| x $op y)?
                }
                (Tensor::I32(aa), Tensor::I32(bb)) => {
                    broadcast_zip(aa, bb, &shape, |x: i32, y: i32| x $op y)?
                }
                (Tensor::I8(aa), Tensor::I8(bb)) => {
                    broadcast_zip(aa, bb, &shape, |x: i8, y: i8| x $op y)?
                }
                (Tensor::U8(aa), Tensor::U8(bb)) => {
                    broadcast_zip(aa, bb, &shape, |x: u8, y: u8| x $op y)?
                }
                $(
                (Tensor::Bool(aa), Tensor::Bool(bb)) => {
                    broadcast_zip(aa, bb, &shape, |x: bool, y: bool| x $bool_op y)?
                }
                )?
                _ => {
                    return Err(TurbonnxError::Type(format!(
                        "{} does not support {:?}",
                        $opname,
                        a.dtype()
                    )));
                }
            };
            Ok(vec![Tensor::Bool(out)])
        }
    };
}

comparison_op!(equal, "Equal", ==, bool: ==);
comparison_op!(greater, "Greater", >);
comparison_op!(less, "Less", <);

/// A row-major operand: its values and its own shape.
type Operand<'a, T> = (&'a [T], &'a [usize]);

/// Where over row-major operands (the condition, X, Y) broadcast to a
/// non-empty-rank `shape`, an output row (the last axis) at a time: a row whose condition is one
/// value copies X's or Y's row whole, any other picks value by value. A pure selection, so the
/// bits are the element-by-element walk's.
fn where_rows<T: Copy + 'static>(
    c: Operand<'_, bool>,
    x: Operand<'_, T>,
    y: Operand<'_, T>,
    shape: &[usize],
) -> Result<Vec<T>> {
    let total = super::checked_product("Where", shape)?;
    let mut out = super::try_reserved_vec("Where", total)?;
    let Some((&row, outer)) = shape.split_last().filter(|_| total > 0) else {
        // Empty (the caller sends a scalar output to the general path).
        return Ok(out);
    };
    let st = [c.1, x.1, y.1].map(|own| broadcast_strides(own, shape.len()));
    let mut pos = vec![0usize; outer.len()];
    for _ in 0..total / row {
        let [cb, xb, yb] = st
            .each_ref()
            .map(|s| pos.iter().zip(s).map(|(p, s)| p * s).sum::<usize>());
        let [cs, xs, ys] = st.each_ref().map(|s| s[outer.len()]);
        if cs == 0 {
            let (v, b, s) = if c.0[cb] {
                (x.0, xb, xs)
            } else {
                (y.0, yb, ys)
            };
            if s == 0 {
                out.extend(std::iter::repeat_n(v[b], row));
            } else {
                out.extend_from_slice(&v[b..b + row]);
            }
        } else {
            for j in 0..row {
                out.push(if c.0[cb + j] {
                    x.0[xb + j * xs]
                } else {
                    y.0[yb + j * ys]
                });
            }
        }
        super::odometer_step(&mut pos, outer);
    }
    Ok(out)
}

/// Where: `condition` is always Bool; `x`/`y` share any one M1 dtype. All
/// three operands broadcast together (numpy multidirectional).
pub(crate) fn where_op(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let cond = Node::input(inputs, 0)?;
    let x = Node::input(inputs, 1)?;
    let y = Node::input(inputs, 2)?;
    let Tensor::Bool(cond_arr) = cond else {
        return Err(TurbonnxError::Type(format!(
            "Where condition must be Bool, got {:?}",
            cond.dtype()
        )));
    };
    if x.dtype() != y.dtype() {
        return Err(TurbonnxError::Type(format!(
            "Where dtype mismatch: {:?} vs {:?}",
            x.dtype(),
            y.dtype()
        )));
    }
    let shape_xy = broadcast_shape(x.shape(), y.shape())?;
    let shape = broadcast_shape(&shape_xy, cond_arr.shape())?;

    fn broadcast_to<'a, T: Copy>(
        a: &'a ArrayD<T>,
        shape: &[usize],
    ) -> Result<ndarray::ArrayViewD<'a, T>> {
        a.broadcast(IxDyn(shape)).ok_or_else(|| {
            TurbonnxError::Shape(format!("cannot broadcast {:?} to {shape:?}", a.shape()))
        })
    }

    macro_rules! select {
        ($Variant:ident) => {{
            let (Tensor::$Variant(xa), Tensor::$Variant(ya)) = (x, y) else {
                unreachable!("dtype equality already checked above")
            };
            check_out(xa, "Where", &shape)?;
            if let (Some(c), Some(xs), Some(ys), false) = (
                cond_arr.as_slice(),
                xa.as_slice(),
                ya.as_slice(),
                shape.is_empty(),
            ) {
                let out = where_rows(
                    (c, cond_arr.shape()),
                    (xs, xa.shape()),
                    (ys, ya.shape()),
                    &shape,
                )?;
                return Ok(vec![Tensor::$Variant(
                    ArrayD::from_shape_vec(IxDyn(&shape), out).expect("where_rows fills the shape"),
                )]);
            }
            let cv = broadcast_to(cond_arr, &shape)?;
            let xv = broadcast_to(xa, &shape)?;
            let yv = broadcast_to(ya, &shape)?;
            Tensor::$Variant(arena::from_iter(
                &shape,
                cv.iter()
                    .zip(xv.iter())
                    .zip(yv.iter())
                    .map(|((&c, &xv), &yv)| if c { xv } else { yv }),
            ))
        }};
    }

    let out = match x {
        Tensor::F32(_) => select!(F32),
        Tensor::F64(_) => select!(F64),
        Tensor::I64(_) => select!(I64),
        Tensor::I32(_) => select!(I32),
        Tensor::I8(_) => select!(I8),
        Tensor::U8(_) => select!(U8),
        Tensor::Bool(_) => select!(Bool),
    };
    Ok(vec![out])
}
