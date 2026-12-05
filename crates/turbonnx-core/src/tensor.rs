use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::dtype::DType;
use crate::error::{Result, TurbonnxError};

#[derive(Debug, Clone)]
pub enum Storage {
    Owned(Vec<u8>),
    Mapped {
        map: Arc<Mmap>,
        start: usize,
        len: usize,
    },
}

impl Storage {
    fn byte_len(&self) -> usize {
        match self {
            Storage::Owned(bytes) => bytes.len(),
            Storage::Mapped { len, .. } => *len,
        }
    }

    fn as_bytes(&self) -> &[u8] {
        match self {
            Storage::Owned(bytes) => bytes,
            Storage::Mapped { map, start, len } => &map[*start..*start + *len],
        }
    }
}

#[derive(Debug, Clone)]
pub struct Tensor {
    dtype: DType,
    shape: Vec<usize>,
    storage: Storage,
}

impl Tensor {
    pub fn new(dtype: DType, shape: Vec<usize>, storage: Storage) -> Result<Tensor> {
        let numel = shape
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| TurbonnxError::Shape("tensor shape overflows usize".to_string()))?;
        let expected_len = numel
            .checked_mul(dtype.size_of())
            .ok_or_else(|| TurbonnxError::Shape("tensor byte length overflows usize".to_string()))?;
        let actual_len = storage.byte_len();
        if actual_len != expected_len {
            return Err(TurbonnxError::Shape(format!(
                "tensor storage has {actual_len} bytes, expected {expected_len} for shape {shape:?} and dtype {dtype:?}"
            )));
        }
        Ok(Tensor { dtype, shape, storage })
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn bytes(&self) -> &[u8] {
        self.storage.as_bytes()
    }

    /// Widens every element to f32. Bool, I8, U8 and I32 convert exactly; I64 and F64
    /// convert with a numeric `as` cast, which loses precision outside f32's 24-bit
    /// mantissa range.
    pub fn to_f32_vec(&self) -> Result<Vec<f32>> {
        let size = self.dtype.size_of();
        let bytes = self.bytes();
        let n = bytes.len() / size;
        let mut out = Vec::with_capacity(n);
        for chunk in bytes.chunks_exact(size) {
            let value = match self.dtype {
                DType::F32 => f32::from_le_bytes(chunk.try_into().unwrap()),
                DType::F64 => f64::from_le_bytes(chunk.try_into().unwrap()) as f32,
                DType::F16 => half::f16::from_le_bytes(chunk.try_into().unwrap()).to_f32(),
                DType::BF16 => half::bf16::from_le_bytes(chunk.try_into().unwrap()).to_f32(),
                DType::I64 => i64::from_le_bytes(chunk.try_into().unwrap()) as f32,
                DType::I32 => i32::from_le_bytes(chunk.try_into().unwrap()) as f32,
                DType::I8 => chunk[0] as i8 as f32,
                DType::U8 => chunk[0] as f32,
                DType::Bool => {
                    if chunk[0] != 0 {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
            out.push(value);
        }
        Ok(out)
    }

    pub fn from_f32(shape: Vec<usize>, data: Vec<f32>) -> Tensor {
        let bytes = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        Tensor {
            dtype: DType::F32,
            shape,
            storage: Storage::Owned(bytes),
        }
    }
}

/// Memory-maps `path` read-only.
pub fn mmap_readonly(path: &Path) -> Result<Arc<Mmap>> {
    let file = File::open(path)?;
    // SAFETY: the mapping is read-only for its whole lifetime here; the caller must not
    // let the backing file be truncated or mutated while this mapping (or any Tensor
    // built from it) is still alive, since that is undefined behavior for mmap.
    let map = unsafe { Mmap::map(&file)? };
    Ok(Arc::new(map))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn bf16_widen_exact() {
        let values = [1.0f32, -2.5f32, 65280.0f32];
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|&v| half::bf16::from_f32(v).to_le_bytes())
            .collect();
        let tensor = Tensor::new(DType::BF16, vec![values.len()], Storage::Owned(bytes)).unwrap();
        assert_eq!(tensor.to_f32_vec().unwrap(), values);
    }

    #[test]
    fn f16_widen_exact() {
        let values = [1.0f32, -2.5f32, 65504.0f32];
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect();
        let tensor = Tensor::new(DType::F16, vec![values.len()], Storage::Owned(bytes)).unwrap();
        assert_eq!(tensor.to_f32_vec().unwrap(), values);
    }

    #[test]
    fn mapped_tensor_reads_slice() {
        let mut path = std::env::temp_dir();
        path.push(format!("turbonnx-core-mmap-{}.bin", std::process::id()));
        let values = [1.0f32, 2.0f32, 3.0f32];
        let mut bytes = Vec::new();
        for v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        {
            let mut file = File::create(&path).unwrap();
            file.write_all(&bytes).unwrap();
        }

        let map = mmap_readonly(&path).unwrap();
        let tensor = Tensor::new(
            DType::F32,
            vec![2],
            Storage::Mapped {
                map,
                start: 4,
                len: 8,
            },
        )
        .unwrap();

        assert_eq!(tensor.to_f32_vec().unwrap(), vec![2.0f32, 3.0f32]);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn shape_len_mismatch_is_error() {
        let bytes = vec![0u8; 8];
        let err = Tensor::new(DType::F32, vec![3], Storage::Owned(bytes)).unwrap_err();
        assert!(matches!(err, TurbonnxError::Shape(_)));
    }
}
