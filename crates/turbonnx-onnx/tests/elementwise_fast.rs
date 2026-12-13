//! The f32 elementwise fast paths against the general ndarray path as it was at c2cd3ca,
//! bit for bit (any NaN equals any NaN, see `bits`): borrowed and owned operands, both
//! operand orders, every broadcast shape.

use std::borrow::Cow;

use ndarray::{ArrayD, IxDyn};
use turbonnx_cpu::{BinOp, binary_f32, classify_broadcast};
use turbonnx_onnx::__private::onnx::{AttributeProto, NodeProto};
use turbonnx_onnx::__private::ops::{Node, run_op};
use turbonnx_onnx::Tensor;

/// `broadcast_shape` + `broadcast_zip` from `ops/elementwise.rs` at c2cd3ca.
fn general_binary(op: BinOp, a: &ArrayD<f32>, b: &ArrayD<f32>) -> ArrayD<f32> {
    let n = a.ndim().max(b.ndim());
    let mut shape = vec![0usize; n];
    for i in 0..n {
        let da = a.ndim().checked_sub(1 + i).map_or(1, |j| a.shape()[j]);
        let db = b.ndim().checked_sub(1 + i).map_or(1, |j| b.shape()[j]);
        shape[n - 1 - i] = if da == db || db == 1 { da } else { db };
    }
    let f: fn(f32, f32) -> f32 = match op {
        BinOp::Add => |x, y| x + y,
        BinOp::Sub => |x, y| x - y,
        BinOp::Mul => |x, y| x * y,
        BinOp::Div => |x, y| x / y,
        BinOp::Pow => |x, y| f64::from(x).powf(f64::from(y)) as f32,
        BinOp::Max => |x, y| x.max(y),
        BinOp::Min => |x, y| x.min(y),
        BinOp::PRelu => |x, s| if x >= 0.0 { x } else { s * x },
    };
    let av = a.broadcast(IxDyn(&shape)).expect("a broadcasts");
    let bv = b.broadcast(IxDyn(&shape)).expect("b broadcasts");
    let data: Vec<f32> = av.iter().zip(bv.iter()).map(|(&x, &y)| f(x, y)).collect();
    ArrayD::from_shape_vec(IxDyn(&shape), data).expect("shape matches")
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn value(&mut self) -> f32 {
        const SPECIAL: [f32; 12] = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            1.0e-40,
            -1.0e-40,
            f32::MAX,
            2.0,
            -2.0,
            0.5,
            1.0,
        ];
        match self.below(16) {
            0 => SPECIAL[self.below(SPECIAL.len())],
            1 => {
                f32::from_bits([0x7fc0_0001, 0xffc0_0000, 0x7f80_0001, 0xff81_2345][self.below(4)])
            }
            2 => f32::from_bits(self.next() as u32),
            _ => (self.next() as u32 as f32 / u32::MAX as f32) * 8.0 - 4.0,
        }
    }

    fn tensor(&mut self, shape: &[usize]) -> ArrayD<f32> {
        let n = shape.iter().product();
        ArrayD::from_shape_vec(IxDyn(shape), (0..n).map(|_| self.value()).collect())
            .expect("shape matches")
    }

    /// An operand for `out`: some axes cut to 1, maybe some leading axes dropped.
    fn operand_shape(&mut self, out: &[usize]) -> Vec<usize> {
        let mut s: Vec<usize> = out
            .iter()
            .map(|&d| if self.below(3) == 0 { 1 } else { d })
            .collect();
        let drop = if self.below(3) == 0 {
            self.below(s.len() + 1)
        } else {
            0
        };
        s.drain(..drop);
        s
    }

    /// Two operand shapes over a random output of rank 0-5 and dims 0-7.
    fn shapes(&mut self) -> (Vec<usize>, Vec<usize>) {
        let rank = self.below(6);
        let out: Vec<usize> = (0..rank)
            .map(|_| match self.below(24) {
                0 => 0,
                1..=5 => 1,
                _ => 1 + self.below(7),
            })
            .collect();
        match self.below(8) {
            0 => (out, vec![]),
            1 => (out, vec![1]),
            _ => (self.operand_shape(&out), self.operand_shape(&out)),
        }
    }
}

fn onnx_name(op: BinOp) -> Option<(&'static str, i64)> {
    Some(match op {
        BinOp::Add => ("Add", 14),
        BinOp::Sub => ("Sub", 14),
        BinOp::Mul => ("Mul", 14),
        BinOp::Div => ("Div", 14),
        BinOp::Pow => ("Pow", 15),
        BinOp::PRelu => ("PRelu", 16),
        BinOp::Max | BinOp::Min => return None,
    })
}

/// Shape and bit patterns, every NaN as one pattern: a NaN's sign and payload are not
/// specified by Rust (LLVM may swap the operands of `x + y`, and with two NaN inputs that
/// picks the other payload), so only "is NaN" is comparable. Everything else, signed zeros
/// included, must match exactly.
fn bits(a: &ArrayD<f32>) -> (Vec<usize>, Vec<u32>) {
    let canon = |v: &f32| if v.is_nan() { 0x7fc0_0000 } else { v.to_bits() };
    (a.shape().to_vec(), a.iter().map(canon).collect())
}

fn f32_of(t: &Tensor) -> &ArrayD<f32> {
    match t {
        Tensor::F32(a) => a,
        other => panic!("expected F32, got {:?}", other.dtype()),
    }
}

/// Runs a two-input ONNX op, each operand lent or handed over as `owned` says.
fn run_binary(
    name: &str,
    opset: i64,
    a: &ArrayD<f32>,
    b: &ArrayD<f32>,
    owned: (bool, bool),
) -> ArrayD<f32> {
    let proto = NodeProto::default();
    let node = Node::new(name, opset, &proto);
    let (ta, tb) = (Tensor::F32(a.clone()), Tensor::F32(b.clone()));
    fn cow(t: &Tensor, own: bool) -> Cow<'_, Tensor> {
        if own {
            Cow::Owned(t.clone())
        } else {
            Cow::Borrowed(t)
        }
    }
    let out = run_op(
        &node,
        vec![Some(cow(&ta, owned.0)), Some(cow(&tb, owned.1))],
    )
    .unwrap_or_else(|e| panic!("{name} {:?} x {:?}: {e}", a.shape(), b.shape()));
    f32_of(&out[0]).clone()
}

/// The kernel alone, for ops with no ONNX node (Max, Min).
fn run_kernel(op: BinOp, a: &ArrayD<f32>, b: &ArrayD<f32>) -> Option<ArrayD<f32>> {
    let want = general_binary(op, a, b);
    let bc = classify_broadcast(a.shape(), b.shape(), want.shape())?;
    let mut out = vec![0.0f32; want.len()];
    let (sa, sb) = (
        a.as_slice().expect("standard"),
        b.as_slice().expect("standard"),
    );
    binary_f32(op, sa, sb, &bc, &mut out).unwrap();
    Some(ArrayD::from_shape_vec(IxDyn(want.shape()), out).expect("shape matches"))
}

const OPS: [BinOp; 8] = [
    BinOp::Add,
    BinOp::Sub,
    BinOp::Mul,
    BinOp::Div,
    BinOp::Pow,
    BinOp::Max,
    BinOp::Min,
    BinOp::PRelu,
];

#[test]
fn fast_binary_is_bit_identical_to_general() {
    let mut rng = Rng(7);
    let mut fast_cases = 0;
    for case in 0..2000 {
        let op = OPS[case % OPS.len()];
        let (sa, sb) = rng.shapes();
        let (x, y) = (rng.tensor(&sa), rng.tensor(&sb));
        for (a, b) in [(&x, &y), (&y, &x)] {
            let want = bits(&general_binary(op, a, b));
            fast_cases += usize::from(classify_broadcast(a.shape(), b.shape(), &want.0).is_some());
            match onnx_name(op) {
                Some((name, opset)) => {
                    for owned in [(false, false), (true, false), (false, true), (true, true)] {
                        let got = bits(&run_binary(name, opset, a, b, owned));
                        assert!(
                            got == want,
                            "case {case}: {name} {:?} x {:?}, owned {owned:?}",
                            a.shape(),
                            b.shape()
                        );
                    }
                }
                None => {
                    if let Some(got) = run_kernel(op, a, b) {
                        assert!(
                            bits(&got) == want,
                            "case {case}: {op:?} {:?} x {:?}",
                            a.shape(),
                            b.shape()
                        );
                    }
                }
            }
        }
    }
    // Most of the sweep must reach the fast path, or it proves nothing about it.
    assert!(
        fast_cases > 3000,
        "only {fast_cases} of 4000 cases were fast"
    );
}

#[test]
fn pow_square_matches_f64_pow_on_special_values() {
    // The `x * x` shortcut for a scalar exponent of 2 against the f64 pow it replaces.
    let mut xs: Vec<f32> = vec![
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xff81_2345),
        f32::from_bits(0x7f80_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        1.0e-20,
        1.9e19,
        -1.9e19,
        f32::MAX,
        f32::MIN,
    ];
    let mut rng = Rng(11);
    xs.extend((0..100_000).map(|_| f32::from_bits(rng.next() as u32)));
    let a = ArrayD::from_shape_vec(IxDyn(&[xs.len()]), xs).expect("shape");
    let two = ArrayD::from_elem(IxDyn(&[]), 2.0f32);
    let want = bits(&general_binary(BinOp::Pow, &a, &two));
    for owned in [(false, false), (true, false)] {
        assert!(
            bits(&run_binary("Pow", 15, &a, &two, owned)) == want,
            "{owned:?}"
        );
    }
}

#[test]
fn classify_falls_back_on_unmergeable() {
    // [2,3,4,5] x [2,1,4,1] is four runs (full, b=1, full, b=1): no fast pattern.
    let mut rng = Rng(3);
    let (a, b) = (rng.tensor(&[2, 3, 4, 5]), rng.tensor(&[2, 1, 4, 1]));
    assert_eq!(classify_broadcast(a.shape(), b.shape(), a.shape()), None);
    for op in [BinOp::Add, BinOp::Mul, BinOp::Pow, BinOp::PRelu] {
        let (name, opset) = onnx_name(op).expect("an ONNX op");
        for owned in [(false, false), (true, true)] {
            let got = run_binary(name, opset, &a, &b, owned);
            assert!(bits(&got) == bits(&general_binary(op, &a, &b)), "{name}");
        }
    }
}

#[test]
fn binary_writes_into_an_owned_operand() {
    let mut rng = Rng(5);
    let (a, b) = (rng.tensor(&[2, 3, 8]), rng.tensor(&[3, 1]));
    for (owned_first, want_ptr_of_a) in [(true, true), (false, false)] {
        let proto = NodeProto::default();
        let node = Node::new("Mul", 14, &proto);
        let (ta, tb) = (Tensor::F32(a.clone()), Tensor::F32(b.clone()));
        let ptr = f32_of(&ta).as_ptr();
        let inputs = if owned_first {
            vec![Some(Cow::Owned(ta)), Some(Cow::Borrowed(&tb))]
        } else {
            vec![Some(Cow::Borrowed(&ta)), Some(Cow::Borrowed(&tb))]
        };
        let out = run_op(&node, inputs).expect("Mul");
        assert_eq!(f32_of(&out[0]).as_ptr() == ptr, want_ptr_of_a);
        assert!(bits(f32_of(&out[0])) == bits(&general_binary(BinOp::Mul, &a, &b)));
    }
}

fn attr_f(name: &str, f: f32) -> AttributeProto {
    AttributeProto {
        name: name.to_string(),
        f,
        ..Default::default()
    }
}

#[test]
fn unary_ops_match_general_through_run_op() {
    let mut rng = Rng(9);
    // Past the threading threshold.
    let x = rng.tensor(&[2, 40_000]);
    let lo = ArrayD::from_elem(IxDyn(&[]), -1.5f32);
    let hi = ArrayD::from_elem(IxDyn(&[1]), 2.5f32);
    type Case = (
        &'static str,
        i64,
        Vec<AttributeProto>,
        Vec<ArrayD<f32>>,
        fn(f32) -> f32,
    );
    let cases: Vec<Case> = vec![
        // NaN stays NaN, as in ORT.
        ("Relu", 14, vec![], vec![], |v| {
            if v.is_nan() { v } else { v.max(0.0) }
        }),
        ("Sigmoid", 13, vec![], vec![], turbonnx_cpu::sigmoid_f32),
        ("HardSigmoid", 6, vec![], vec![], |v| {
            (0.2 * v + 0.5).clamp(0.0, 1.0)
        }),
        (
            "HardSigmoid",
            6,
            vec![attr_f("alpha", 0.3), attr_f("beta", 0.4)],
            vec![],
            |v| (0.3 * v + 0.4).clamp(0.0, 1.0),
        ),
        ("HardSwish", 14, vec![], vec![], |v| {
            v * (v * (1.0 / 6.0) + 0.5).clamp(0.0, 1.0)
        }),
        ("Sqrt", 13, vec![], vec![], f32::sqrt),
        ("Exp", 13, vec![], vec![], turbonnx_cpu::exp_f32),
        // A node outside a session reaches no DynamicQuantizeLinear: MLAS's fused erf.
        ("Erf", 13, vec![], vec![], |v| {
            let mut a = [v];
            turbonnx_cpu::erf_fused_in_place(&mut a);
            a[0]
        }),
        (
            "Clip",
            6,
            vec![attr_f("min", -0.5), attr_f("max", 0.75)],
            vec![],
            |v| {
                let v = if v < -0.5 { -0.5 } else { v };
                if v > 0.75 { 0.75 } else { v }
            },
        ),
        ("Clip", 6, vec![], vec![], |v| {
            let v = if v < f32::MIN { f32::MIN } else { v };
            if v > f32::MAX { f32::MAX } else { v }
        }),
        ("Clip", 13, vec![], vec![lo.clone()], |v| {
            if v < -1.5 { -1.5 } else { v }
        }),
        ("Clip", 13, vec![], vec![lo.clone(), hi.clone()], |v| {
            let v = if v < -1.5 { -1.5 } else { v };
            if v > 2.5 { 2.5 } else { v }
        }),
    ];
    for (name, opset, attrs, extra, f) in cases {
        let want: Vec<u32> = x.iter().map(|&v| f(v).to_bits()).collect();
        let proto = NodeProto {
            attribute: attrs,
            ..Default::default()
        };
        let node = Node::new(name, opset, &proto);
        let extra: Vec<Tensor> = extra.into_iter().map(Tensor::F32).collect();
        for owned in [false, true] {
            let tx = Tensor::F32(x.clone());
            let mut inputs = vec![Some(if owned {
                Cow::Owned(tx.clone())
            } else {
                Cow::Borrowed(&tx)
            })];
            inputs.extend(extra.iter().map(|t| Some(Cow::Borrowed(t))));
            let out = run_op(&node, inputs).expect(name);
            let got = f32_of(&out[0]);
            assert_eq!(got.shape(), x.shape());
            let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            assert!(got == want, "{name} opset {opset}, owned {owned}");
        }
    }
}
