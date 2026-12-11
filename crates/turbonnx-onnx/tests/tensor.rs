mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{assert_close, read_pb, t_bool, t_f32, t_i64};
use turbonnx_onnx::__private::onnx::TensorProto;
use turbonnx_onnx::{DType, Tensor, TurbonnxError};

fn le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn f32_from_raw_data() {
    let proto = TensorProto {
        dims: vec![2, 2],
        data_type: DType::F32.onnx_code(),
        raw_data: le_bytes(&[1.0, 2.0, 3.0, 4.0]).into(),
        ..Default::default()
    };

    let tensor = Tensor::from_proto(&proto).expect("decodes");

    assert_eq!(tensor.shape(), &[2, 2]);
    assert_close(
        "f32_from_raw_data",
        &tensor,
        &t_f32(&[2, 2], vec![1.0, 2.0, 3.0, 4.0]),
        0.0,
        0.0,
    );
}

#[test]
fn i64_from_int64_data_field() {
    let proto = TensorProto {
        dims: vec![3],
        data_type: DType::I64.onnx_code(),
        int64_data: vec![7, -1, 0],
        ..Default::default()
    };

    let tensor = Tensor::from_proto(&proto).expect("decodes");

    assert_close(
        "i64_from_int64_data_field",
        &tensor,
        &t_i64(&[3], vec![7, -1, 0]),
        0.0,
        0.0,
    );
}

#[test]
fn bool_from_int32_data_field() {
    let proto = TensorProto {
        dims: vec![2],
        data_type: DType::Bool.onnx_code(),
        int32_data: vec![1, 0],
        ..Default::default()
    };

    let tensor = Tensor::from_proto(&proto).expect("decodes");

    assert_close(
        "bool_from_int32_data_field",
        &tensor,
        &t_bool(&[2], vec![true, false]),
        0.0,
        0.0,
    );
}

#[test]
fn raw_data_length_mismatch_is_error() {
    let proto = TensorProto {
        dims: vec![3],
        data_type: DType::F32.onnx_code(),
        raw_data: le_bytes(&[1.0, 2.0]).into(), // 8 bytes = 2 floats, dims wants 3
        ..Default::default()
    };

    let err = Tensor::from_proto(&proto).expect_err("length mismatch must error");

    assert!(
        matches!(err, TurbonnxError::Model(_)),
        "expected Model error, got {err:?}"
    );
}

#[test]
fn float16_is_type_error() {
    let proto = TensorProto {
        dims: vec![1],
        data_type: 10, // FLOAT16
        ..Default::default()
    };

    let err = Tensor::from_proto(&proto).expect_err("float16 is unsupported");

    assert!(
        matches!(err, TurbonnxError::Type(_)),
        "expected Type error, got {err:?}"
    );
}

#[test]
fn roundtrip_every_vendored_pb() {
    let mut count = 0usize;
    for path in vendored_pb_files(Path::new("tests/data/node")) {
        count += 1;
        let tensor = read_pb(&path);
        let proto = tensor.to_proto("t");
        let tensor2 = Tensor::from_proto(&proto)
            .unwrap_or_else(|e| panic!("roundtrip from_proto {path:?}: {e}"));
        assert_close(&format!("{path:?}"), &tensor2, &tensor, 0.0, 0.0);
    }
    println!("decoded {count} vendored .pb files");
    assert!(count > 0, "expected at least one vendored .pb file");
}

#[test]
#[should_panic]
fn close_opposite_sign_infinities_mismatch() {
    assert_close(
        "opposite_sign_infinities",
        &t_f32(&[1], vec![f32::INFINITY]),
        &t_f32(&[1], vec![f32::NEG_INFINITY]),
        1e-3,
        1e-5,
    );
}

#[test]
#[should_panic]
fn close_finite_vs_infinite_mismatch() {
    assert_close(
        "finite_vs_infinite",
        &t_f32(&[1], vec![1e30]),
        &t_f32(&[1], vec![f32::INFINITY]),
        1e-3,
        1e-5,
    );
}

#[test]
#[should_panic]
fn close_infinite_vs_finite_mismatch() {
    assert_close(
        "infinite_vs_finite",
        &t_f32(&[1], vec![f32::INFINITY]),
        &t_f32(&[1], vec![1e30]),
        1e-3,
        1e-5,
    );
}

#[test]
fn close_same_sign_infinities_match() {
    assert_close(
        "same_sign_infinities",
        &t_f32(&[1], vec![f32::INFINITY]),
        &t_f32(&[1], vec![f32::INFINITY]),
        1e-3,
        1e-5,
    );
}

#[test]
fn as_i64_vec_on_wrong_dtype_is_type_error() {
    let tensor = t_f32(&[1], vec![1.0]);

    let err = tensor.as_i64_vec().expect_err("F32 is not a shape dtype");

    assert!(
        matches!(err, TurbonnxError::Type(_)),
        "expected Type error, got {err:?}"
    );
}

fn vendored_pb_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    collect_pb_files(dir, &mut out);
    out
}

fn collect_pb_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            collect_pb_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "pb") {
            out.push(path);
        }
    }
}

/// INT8 and UINT8 values stored in `int32_data` must fit their type: one that does not is an
/// error, not a value wrapped into range.
#[test]
fn int32_data_out_of_range_for_8_bit_is_an_error() {
    let proto = |data_type: i32, v: Vec<i32>| TensorProto {
        dims: vec![v.len() as i64],
        data_type,
        int32_data: v,
        ..Default::default()
    };
    for (label, p) in [
        ("i8 200", proto(3, vec![1, 200])),
        ("i8 -129", proto(3, vec![-129])),
        ("u8 -1", proto(2, vec![-1])),
        ("u8 256", proto(2, vec![256])),
    ] {
        assert!(Tensor::from_proto(&p).is_err(), "{label} decoded");
    }
    let edges = Tensor::from_proto(&proto(3, vec![-128, 127])).expect("i8 edges");
    assert!(matches!(&edges, Tensor::I8(a) if a.iter().copied().eq([-128i8, 127])));
    let edges = Tensor::from_proto(&proto(2, vec![0, 255])).expect("u8 edges");
    assert!(matches!(&edges, Tensor::U8(a) if a.iter().copied().eq([0u8, 255])));
}
