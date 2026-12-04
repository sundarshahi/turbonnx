// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/math/element_wise_ops.cc,
// onnxruntime/core/providers/cpu/activation/activations.h, onnxruntime/core/mlas/lib/erf.cpp.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Elementwise binary ops, with numpy-style multidirectional broadcasting;
//! unary activations/math; logic; Cast; Where.

use crate::error::{Result, TurbonnxError};
use crate::ops::Node;
use crate::tensor::{DType, Tensor};
use ndarray::{ArrayD, IxDyn};

/// Numpy multidirectional broadcasting: aligns shapes from the right,
/// treating a missing or `1` dimension as stretchable. Later tasks use this
/// for their own elementwise ops.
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
/// is `Err(Type)`.
fn unary_float(
    op_name: &str,
    x: &Tensor,
    f32_op: impl Fn(f32) -> f32,
    f64_op: impl Fn(f64) -> f64,
) -> Result<Tensor> {
    match x {
        Tensor::F32(a) => Ok(Tensor::F32(a.mapv(f32_op))),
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
unary_op!(exp, "Exp", f32::exp, f64::exp);
unary_op!(sin, "Sin", f32::sin, f64::sin);
unary_op!(cos, "Cos", f32::cos, f64::cos);
unary_op!(relu, "Relu", |v: f32| v.max(0.0), |v: f64| v.max(0.0));
unary_op!(
    sigmoid,
    "Sigmoid",
    |v: f32| 1.0 / (1.0 + (-v).exp()),
    |v: f64| 1.0 / (1.0 + (-v).exp())
);
unary_op!(erf, "Erf", erf_scalar, |v: f64| f64::from(erf_scalar(
    v as f32
)));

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
/// kernel (only its CUDA/JS/WebGPU/QNN providers have one); this is the
/// plain ONNX operator-spec formula.
pub(crate) fn hard_swish(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let x = Node::input(inputs, 0)?;
    Ok(vec![unary_float(
        "HardSwish",
        x,
        |v: f32| v * (v / 6.0 + 0.5).clamp(0.0, 1.0),
        |v: f64| v * (v / 6.0 + 0.5).clamp(0.0, 1.0),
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
                    Tensor::$variant(a) if is_scalar_shape(a.shape()) => {
                        Ok(*a.iter().next().expect("scalar has exactly one element"))
                    }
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
            let cv = broadcast_to(cond_arr, &shape)?;
            let xv = broadcast_to(xa, &shape)?;
            let yv = broadcast_to(ya, &shape)?;
            let data: Vec<_> = cv
                .iter()
                .zip(xv.iter())
                .zip(yv.iter())
                .map(|((&c, &xv), &yv)| if c { xv } else { yv })
                .collect();
            Tensor::$Variant(
                ArrayD::from_shape_vec(IxDyn(&shape), data)
                    .map_err(|e| TurbonnxError::Shape(format!("broadcast collect failed: {e}")))?,
            )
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

/// Cast: reads the `to` attribute (an ONNX dtype code) and converts
/// elementwise between any two of the seven M1 dtypes. Numeric <-> numeric
/// uses Rust's `as` (int <-> int truncates/reinterprets bits; float -> int
/// saturates and maps NaN to 0, never panicking). Bool -> numeric is 0/1;
/// numeric -> Bool is "nonzero or NaN" (NaN != 0 is true under IEEE 754, so
/// the plain `!= 0` comparison already covers it).
pub(crate) fn cast(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let to_code = node
        .attr_i("to")
        .ok_or_else(|| TurbonnxError::Model("Cast requires a 'to' attribute".to_string()))?;
    let to = DType::from_onnx(to_code as i32)?;
    let x = Node::input(inputs, 0)?;
    Ok(vec![cast_tensor(x, to)])
}

fn cast_tensor(x: &Tensor, to: DType) -> Tensor {
    macro_rules! numeric_to_all {
        ($arr:expr) => {
            match to {
                DType::F32 => Tensor::F32($arr.mapv(|v| v as f32)),
                DType::F64 => Tensor::F64($arr.mapv(|v| v as f64)),
                DType::I64 => Tensor::I64($arr.mapv(|v| v as i64)),
                DType::I32 => Tensor::I32($arr.mapv(|v| v as i32)),
                DType::I8 => Tensor::I8($arr.mapv(|v| v as i8)),
                DType::U8 => Tensor::U8($arr.mapv(|v| v as u8)),
                DType::Bool => Tensor::Bool($arr.mapv(|v| v != (0 as _))),
            }
        };
    }
    match x {
        Tensor::F32(a) => numeric_to_all!(a),
        Tensor::F64(a) => numeric_to_all!(a),
        Tensor::I64(a) => numeric_to_all!(a),
        Tensor::I32(a) => numeric_to_all!(a),
        Tensor::I8(a) => numeric_to_all!(a),
        Tensor::U8(a) => numeric_to_all!(a),
        Tensor::Bool(a) => match to {
            DType::Bool => Tensor::Bool(a.clone()),
            DType::F32 => Tensor::F32(a.mapv(|v| v as u8 as f32)),
            DType::F64 => Tensor::F64(a.mapv(|v| v as u8 as f64)),
            DType::I64 => Tensor::I64(a.mapv(|v| v as i64)),
            DType::I32 => Tensor::I32(a.mapv(|v| v as i32)),
            DType::I8 => Tensor::I8(a.mapv(|v| v as i8)),
            DType::U8 => Tensor::U8(a.mapv(|v| v as u8)),
        },
    }
}

/// Ported from onnxruntime's `MlasErfKernel` scalar fallback path
/// (`core/mlas/lib/erf.cpp`) and its constants (`MLAS_ERF_CONSTANTS` in
/// `core/mlas/lib/elementwise_constants.h`).
///
/// This must stay `f32`, not `f64`: the "add `EXP_C` then subtract it"
/// steps are a magic-constant trick that forces `r` to round to the
/// nearest integer by exploiting `f32`'s 23-bit mantissa (`EXP_C` sits at
/// 2^23 * 1.5, where the float's own ULP is 1.0). In `f64` that addition
/// has ~29 extra bits of room and never rounds, leaving `r` fractional and
/// the result wrong by several percent -- confirmed against the oracle
/// while porting this.
// The constants below are transcribed verbatim from the ORT source,
// including their full literal precision -- rounding them to clippy's
// taste risks a transcription slip against the original.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn erf_scalar(value: f32) -> f32 {
    const SPLIT_BOUNDARY: f32 = 0.921875;
    const UPPER_ABS_RANGE: f32 = 3.925;
    const SMALL_P: [f32; 6] = [
        -5.99104969e-4,
        4.99339588e-3,
        -2.67667342e-2,
        1.12818025e-1,
        -3.76124859e-1,
        1.28379151e-1,
    ];
    const BIG_P: [f32; 7] = [
        1.72948930e-5,
        -3.83208680e-4,
        3.88393435e-3,
        -2.42545605e-2,
        1.06777847e-1,
        6.34846687e-1,
        1.28717512e-1,
    ];
    const EXP_LOWER_RANGE: f32 = -88.3762626647949;
    const EXP_LOG2_RECIPROCAL: f32 = 1.44269504088896341;
    const EXP_C: f32 = 1.25829120e7;
    const EXP_LOG2_HI: f32 = -6.93145752e-1;
    const EXP_LOG2_LO: f32 = -1.42860677e-6;
    const EXP_P: [f32; 7] = [
        1.38319808e-3,
        8.37550033e-3,
        4.16689515e-2,
        1.66664466e-1,
        4.99999851e-1,
        1.0,
        1.0,
    ];

    let abs_value = value.abs();
    if abs_value > SPLIT_BOUNDARY {
        let abs_value = UPPER_ABS_RANGE.min(abs_value);
        let mut r_big = BIG_P[0];
        for &p in &BIG_P[1..] {
            r_big = r_big * abs_value + p;
        }
        r_big = r_big * abs_value + abs_value;

        let r_big = (-r_big).max(EXP_LOWER_RANGE);
        let r = EXP_LOG2_RECIPROCAL * r_big + EXP_C;
        let r = r - EXP_C; // Rounded to the nearest integer by the trick above.
        let fx = r * EXP_LOG2_HI + r_big;
        let fx = r * EXP_LOG2_LO + fx;

        let mut y = EXP_P[0];
        for &p in &EXP_P[1..] {
            y = y * fx + p;
        }

        let result = 1.0 - y * 2f32.powi(r as i32);
        if value <= -0.0 { -result } else { result }
    } else {
        let square = abs_value * abs_value;
        let mut r = SMALL_P[0];
        for &p in &SMALL_P[1..] {
            r = r * square + p;
        }
        r * value + value
    }
}
