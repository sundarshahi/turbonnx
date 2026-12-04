//! Shared test helpers for building and comparing `Tensor`s. Included from
//! integration test files with `mod common;`. Not every test file uses every
//! helper, hence the blanket dead-code allow.
#![allow(dead_code)]

use std::path::Path;

use ndarray::{ArrayD, IxDyn};
use prost::Message;
use turbonnx_onnx::Tensor;
use turbonnx_onnx::onnx::TensorProto;

pub fn t_f32(shape: &[usize], data: Vec<f32>) -> Tensor {
    Tensor::F32(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data length"))
}

pub fn t_i64(shape: &[usize], data: Vec<i64>) -> Tensor {
    Tensor::I64(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data length"))
}

pub fn t_bool(shape: &[usize], data: Vec<bool>) -> Tensor {
    Tensor::Bool(ArrayD::from_shape_vec(IxDyn(shape), data).expect("shape matches data length"))
}

/// Reads and decodes a vendored `.pb` fixture (a raw serialized `TensorProto`,
/// not wrapped in anything else) into a `Tensor`.
pub fn read_pb(path: impl AsRef<Path>) -> Tensor {
    let path = path.as_ref();
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    let proto =
        TensorProto::decode(bytes.as_slice()).unwrap_or_else(|e| panic!("decode {path:?}: {e}"));
    Tensor::from_proto(&proto).unwrap_or_else(|e| panic!("from_proto {path:?}: {e}"))
}

/// Asserts `got` equals `want`: same dtype, same shape, and element-wise
/// close (floats, within `rtol`/`atol`, NaN == NaN) or exactly equal
/// (integers, bool). Panics with `label`, the index, `got` and `want` on the
/// first mismatch.
pub fn assert_close(label: &str, got: &Tensor, want: &Tensor, rtol: f64, atol: f64) {
    assert_eq!(
        got.dtype(),
        want.dtype(),
        "{label}: dtype mismatch: got {got:?}, want {want:?}"
    );
    assert_eq!(
        got.shape(),
        want.shape(),
        "{label}: shape mismatch: got {got:?}, want {want:?}"
    );

    match (got, want) {
        (Tensor::F32(g), Tensor::F32(w)) => assert_close_f32(label, g, w, rtol, atol),
        (Tensor::F64(g), Tensor::F64(w)) => assert_close_f64(label, g, w, rtol, atol),
        (Tensor::I64(g), Tensor::I64(w)) => assert_exact(label, g, w),
        (Tensor::I32(g), Tensor::I32(w)) => assert_exact(label, g, w),
        (Tensor::I8(g), Tensor::I8(w)) => assert_exact(label, g, w),
        (Tensor::U8(g), Tensor::U8(w)) => assert_exact(label, g, w),
        (Tensor::Bool(g), Tensor::Bool(w)) => assert_exact(label, g, w),
        _ => unreachable!("dtype equality already checked above"),
    }
}

fn assert_exact<T: PartialEq + std::fmt::Debug + Copy>(label: &str, g: &ArrayD<T>, w: &ArrayD<T>) {
    for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
        assert_eq!(
            gv, wv,
            "{label}: mismatch at index {i}: got {gv:?}, want {wv:?}"
        );
    }
}

fn assert_close_f32(label: &str, g: &ArrayD<f32>, w: &ArrayD<f32>, rtol: f64, atol: f64) {
    for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
        let close = (gv.is_nan() && wv.is_nan())
            || if gv.is_infinite() || wv.is_infinite() {
                // Any infinity is only "close" to an exactly equal (same-sign)
                // infinity -- never to a finite value, and never to an
                // infinity of the opposite sign. The tolerance formula below
                // can't tell those apart (inf - inf and inf - finite are both
                // inf, and rtol * inf is inf), so it must not run here.
                gv == wv
            } else {
                (f64::from(gv) - f64::from(wv)).abs() <= atol + rtol * f64::from(wv).abs()
            };
        assert!(close, "{label}: mismatch at index {i}: got {gv}, want {wv}");
    }
}

fn assert_close_f64(label: &str, g: &ArrayD<f64>, w: &ArrayD<f64>, rtol: f64, atol: f64) {
    for (i, (&gv, &wv)) in g.iter().zip(w.iter()).enumerate() {
        let close = (gv.is_nan() && wv.is_nan())
            || if gv.is_infinite() || wv.is_infinite() {
                gv == wv
            } else {
                (gv - wv).abs() <= atol + rtol * wv.abs()
            };
        assert!(close, "{label}: mismatch at index {i}: got {gv}, want {wv}");
    }
}
