//! `Tensor`: an ndarray-backed in-memory value, converted to/from ONNX's
//! serialized tensor. Only the M1 dtypes are supported; anything else is
//! `TurbonnxError::Type`.

use crate::error::{Result, TurbonnxError};
use crate::onnx::TensorProto;
use ndarray::{ArrayD, IxDyn};
use prost::Message;

/// The M1-supported ONNX tensor element types (ONNX codes 1, 11, 7, 6, 3, 2, 9).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F64,
    I64,
    I32,
    I8,
    U8,
    Bool,
}

impl DType {
    pub fn from_onnx(code: i32) -> Result<DType> {
        match code {
            1 => Ok(DType::F32),
            11 => Ok(DType::F64),
            7 => Ok(DType::I64),
            6 => Ok(DType::I32),
            3 => Ok(DType::I8),
            2 => Ok(DType::U8),
            9 => Ok(DType::Bool),
            other => Err(TurbonnxError::Type(format!(
                "unsupported ONNX tensor data_type {other}"
            ))),
        }
    }

    /// Bytes per element.
    pub(crate) fn size(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::I8 | DType::U8 | DType::Bool => 1,
        }
    }

    pub fn onnx_code(self) -> i32 {
        match self {
            DType::F32 => 1,
            DType::F64 => 11,
            DType::I64 => 7,
            DType::I32 => 6,
            DType::I8 => 3,
            DType::U8 => 2,
            DType::Bool => 9,
        }
    }
}

/// An in-memory tensor value, one ndarray per supported dtype.
#[derive(Debug, Clone)]
pub enum Tensor {
    F32(ArrayD<f32>),
    F64(ArrayD<f64>),
    I64(ArrayD<i64>),
    I32(ArrayD<i32>),
    I8(ArrayD<i8>),
    U8(ArrayD<u8>),
    Bool(ArrayD<bool>),
}

impl Tensor {
    pub fn dtype(&self) -> DType {
        match self {
            Tensor::F32(_) => DType::F32,
            Tensor::F64(_) => DType::F64,
            Tensor::I64(_) => DType::I64,
            Tensor::I32(_) => DType::I32,
            Tensor::I8(_) => DType::I8,
            Tensor::U8(_) => DType::U8,
            Tensor::Bool(_) => DType::Bool,
        }
    }

    pub fn shape(&self) -> &[usize] {
        match self {
            Tensor::F32(a) => a.shape(),
            Tensor::F64(a) => a.shape(),
            Tensor::I64(a) => a.shape(),
            Tensor::I32(a) => a.shape(),
            Tensor::I8(a) => a.shape(),
            Tensor::U8(a) => a.shape(),
            Tensor::Bool(a) => a.shape(),
        }
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        match self {
            Tensor::F32(a) => a.len(),
            Tensor::F64(a) => a.len(),
            Tensor::I64(a) => a.len(),
            Tensor::I32(a) => a.len(),
            Tensor::I8(a) => a.len(),
            Tensor::U8(a) => a.len(),
            Tensor::Bool(a) => a.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The bytes of its elements.
    pub(crate) fn nbytes(&self) -> usize {
        self.len().saturating_mul(self.dtype().size())
    }

    /// Decodes a `TensorProto` into a `Tensor`. Prefers `raw_data` (always
    /// little-endian) when present, otherwise falls back to the dtype's
    /// typed field (per `onnx.proto3`: FLOAT -> `float_data`, DOUBLE ->
    /// `double_data`, INT64 -> `int64_data`, everything 8-bit-or-narrower
    /// -- INT32, INT8, UINT8, BOOL -- -> `int32_data`). An INT8 or UINT8
    /// value there outside its type's range is `Err(Model)`, and so is a
    /// tensor still marked as external data (only the loaders read that).
    #[doc(hidden)]
    pub fn from_proto(p: &TensorProto) -> Result<Tensor> {
        if p.data_location() == crate::onnx::tensor_proto::DataLocation::External {
            return Err(TurbonnxError::Model(format!(
                "tensor '{}' is stored as external data, which was not loaded: load the \
                 model with onnx::load_model or Session::from_path",
                p.name
            )));
        }
        let dtype = DType::from_onnx(p.data_type)?;
        let shape = to_usize_dims(&p.dims)?;
        let raw: &[u8] = &p.raw_data;
        // `raw.is_empty()` can't distinguish "no raw_data was set" from "a
        // zero-element tensor was encoded via raw_data", but that ambiguity
        // is harmless: a zero-element tensor's typed field is empty too, so
        // either branch below decodes it to the same empty array.

        match dtype {
            DType::F32 => {
                let data = if raw.is_empty() {
                    p.float_data.clone()
                } else {
                    decode_raw(raw, f32::from_le_bytes)?
                };
                to_array(&shape, data).map(Tensor::F32)
            }
            DType::F64 => {
                let data = if raw.is_empty() {
                    p.double_data.clone()
                } else {
                    decode_raw(raw, f64::from_le_bytes)?
                };
                to_array(&shape, data).map(Tensor::F64)
            }
            DType::I64 => {
                let data = if raw.is_empty() {
                    p.int64_data.clone()
                } else {
                    decode_raw(raw, i64::from_le_bytes)?
                };
                to_array(&shape, data).map(Tensor::I64)
            }
            DType::I32 => {
                let data = if raw.is_empty() {
                    p.int32_data.clone()
                } else {
                    decode_raw(raw, i32::from_le_bytes)?
                };
                to_array(&shape, data).map(Tensor::I32)
            }
            DType::I8 => {
                let data = if raw.is_empty() {
                    narrow(&p.int32_data, "INT8")?
                } else {
                    decode_raw(raw, i8::from_le_bytes)?
                };
                to_array(&shape, data).map(Tensor::I8)
            }
            DType::U8 => {
                let data = if raw.is_empty() {
                    narrow(&p.int32_data, "UINT8")?
                } else {
                    decode_raw(raw, u8::from_le_bytes)?
                };
                to_array(&shape, data).map(Tensor::U8)
            }
            DType::Bool => {
                let data = if raw.is_empty() {
                    p.int32_data.iter().map(|&v| v != 0).collect()
                } else {
                    decode_raw(raw, |b: [u8; 1]| b[0] != 0)?
                };
                to_array(&shape, data).map(Tensor::Bool)
            }
        }
    }

    /// Encodes this tensor as a `TensorProto` named `name`, always via
    /// `raw_data` (little-endian).
    #[doc(hidden)]
    pub fn to_proto(&self, name: &str) -> TensorProto {
        let dims = self.shape().iter().map(|&d| d as i64).collect();
        let (data_type, raw_data) = match self {
            Tensor::F32(a) => (
                DType::F32.onnx_code(),
                encode_le(a.iter().copied(), f32::to_le_bytes),
            ),
            Tensor::F64(a) => (
                DType::F64.onnx_code(),
                encode_le(a.iter().copied(), f64::to_le_bytes),
            ),
            Tensor::I64(a) => (
                DType::I64.onnx_code(),
                encode_le(a.iter().copied(), i64::to_le_bytes),
            ),
            Tensor::I32(a) => (
                DType::I32.onnx_code(),
                encode_le(a.iter().copied(), i32::to_le_bytes),
            ),
            Tensor::I8(a) => (
                DType::I8.onnx_code(),
                encode_le(a.iter().copied(), i8::to_le_bytes),
            ),
            Tensor::U8(a) => (
                DType::U8.onnx_code(),
                encode_le(a.iter().copied(), u8::to_le_bytes),
            ),
            Tensor::Bool(a) => (
                DType::Bool.onnx_code(),
                encode_le(a.iter().copied(), |v: bool| [v as u8]),
            ),
        };
        TensorProto {
            name: name.to_string(),
            dims,
            data_type,
            raw_data: raw_data.into(),
            ..Default::default()
        }
    }

    /// Decodes a tensor from the raw bytes of a serialized `TensorProto`
    /// (e.g. a `.pb` fixture file on disk), wrapping the wire-format decode
    /// a caller outside this crate has no other way to do (downstream
    /// crates don't depend on `prost` themselves) around `from_proto`.
    pub fn from_pb_bytes(bytes: &[u8]) -> Result<Tensor> {
        let proto = TensorProto::decode(bytes)
            .map_err(|e| TurbonnxError::Model(format!("invalid TensorProto: {e}")))?;
        Tensor::from_proto(&proto)
    }

    /// Encodes this tensor as a serialized `TensorProto` named `name` (see
    /// `to_proto`), ready to write to a `.pb` file.
    pub fn to_pb_bytes(&self, name: &str) -> Vec<u8> {
        self.to_proto(name).encode_to_vec()
    }

    /// Flattens this tensor into a `Vec<i64>`, for shape-like inputs.
    /// Accepts `I64` and `I32` only.
    pub fn as_i64_vec(&self) -> Result<Vec<i64>> {
        match self {
            Tensor::I64(a) => Ok(a.iter().copied().collect()),
            Tensor::I32(a) => Ok(a.iter().map(|&v| i64::from(v)).collect()),
            other => Err(TurbonnxError::Type(format!(
                "expected an I64 or I32 tensor for shape data, got {:?}",
                other.dtype()
            ))),
        }
    }
}

/// `int32_data` as an 8-bit type, every value of which must fit it.
fn narrow<T: TryFrom<i32>>(data: &[i32], name: &str) -> Result<Vec<T>> {
    data.iter()
        .map(|&v| {
            T::try_from(v).map_err(|_| {
                TurbonnxError::Model(format!(
                    "{name} tensor holds {v} in int32_data, out of range"
                ))
            })
        })
        .collect()
}

fn to_usize_dims(dims: &[i64]) -> Result<Vec<usize>> {
    dims.iter()
        .map(|&d| {
            usize::try_from(d).map_err(|_| TurbonnxError::Model(format!("negative tensor dim {d}")))
        })
        .collect()
}

fn to_array<T>(shape: &[usize], data: Vec<T>) -> Result<ArrayD<T>> {
    ArrayD::from_shape_vec(IxDyn(shape), data).map_err(|e| {
        TurbonnxError::Model(format!("tensor data does not match dims {shape:?}: {e}"))
    })
}

/// Decodes `raw` as a sequence of little-endian `N`-byte elements.
fn decode_raw<T, const N: usize>(raw: &[u8], from_le: impl Fn([u8; N]) -> T) -> Result<Vec<T>> {
    if !raw.len().is_multiple_of(N) {
        return Err(TurbonnxError::Model(format!(
            "raw_data length {} is not a multiple of element size {N}",
            raw.len()
        )));
    }
    let (chunks, _remainder) = raw.as_chunks::<N>();
    Ok(chunks.iter().copied().map(from_le).collect())
}

fn encode_le<T: Copy, const N: usize>(
    iter: impl Iterator<Item = T>,
    to_le: impl Fn(T) -> [u8; N],
) -> Vec<u8> {
    let mut out = Vec::new();
    for v in iter {
        out.extend_from_slice(&to_le(v));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{ArrayD, IxDyn};

    /// `to_pb_bytes`/`from_pb_bytes` round-trip a tensor through the actual
    /// wire format (not just `to_proto`/`from_proto`, which never leave the
    /// in-memory `TensorProto`): this is the one path `turbonnx-cli` relies
    /// on to read/write `.pb` files without depending on `prost` itself.
    #[test]
    fn pb_bytes_round_trip_f32() {
        let original = Tensor::F32(
            ArrayD::from_shape_vec(IxDyn(&[2, 3]), vec![1.0, -2.5, 3.0, 0.0, f32::NAN, 6.25])
                .expect("shape matches data length"),
        );

        let bytes = original.to_pb_bytes("x");
        let decoded = Tensor::from_pb_bytes(&bytes).expect("round-trip decodes");

        assert_eq!(decoded.dtype(), DType::F32);
        assert_eq!(decoded.shape(), [2, 3]);
        match decoded {
            Tensor::F32(arr) => {
                let got: Vec<f32> = arr.iter().copied().collect();
                let want = [1.0, -2.5, 3.0, 0.0, f32::NAN, 6.25];
                for (g, w) in got.iter().zip(want) {
                    assert!(
                        (g.is_nan() && w.is_nan()) || g == &w,
                        "got {got:?}, want {want:?}"
                    );
                }
            }
            other => panic!("expected F32, got {other:?}"),
        }
    }

    /// `from_pb_bytes` on garbage input errors (`Err`), it does not panic:
    /// `turbonnx-cli` decodes whatever bytes a `--input` file holds.
    #[test]
    fn pb_bytes_decode_rejects_garbage() {
        let err = Tensor::from_pb_bytes(&[0xff, 0x00, 0x80, 0x01]);
        assert!(err.is_err(), "garbage bytes should not decode as a tensor");
    }
}
