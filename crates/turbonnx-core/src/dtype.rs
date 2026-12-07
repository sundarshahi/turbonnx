use crate::error::{Result, TurbonnxError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
    BF16,
    F64,
    I64,
    I32,
    I8,
    U8,
    Bool,
}

impl DType {
    pub fn size_of(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 => 2,
            DType::BF16 => 2,
            DType::F64 => 8,
            DType::I64 => 8,
            DType::I32 => 4,
            DType::I8 => 1,
            DType::U8 => 1,
            DType::Bool => 1,
        }
    }

    /// The dtype of the safetensors tensor `name`.
    pub fn from_safetensors(dtype: safetensors::Dtype, name: &str) -> Result<DType> {
        match dtype {
            safetensors::Dtype::F32 => Ok(DType::F32),
            safetensors::Dtype::F16 => Ok(DType::F16),
            safetensors::Dtype::BF16 => Ok(DType::BF16),
            safetensors::Dtype::F64 => Ok(DType::F64),
            safetensors::Dtype::I64 => Ok(DType::I64),
            safetensors::Dtype::I32 => Ok(DType::I32),
            safetensors::Dtype::I8 => Ok(DType::I8),
            safetensors::Dtype::U8 => Ok(DType::U8),
            safetensors::Dtype::BOOL => Ok(DType::Bool),
            other => Err(TurbonnxError::Unsupported(format!(
                "unsupported: dtype {other:?} in tensor {name}"
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_safetensors_maps_every_supported_dtype() {
        let cases = [
            (safetensors::Dtype::F32, DType::F32),
            (safetensors::Dtype::F16, DType::F16),
            (safetensors::Dtype::BF16, DType::BF16),
            (safetensors::Dtype::F64, DType::F64),
            (safetensors::Dtype::I64, DType::I64),
            (safetensors::Dtype::I32, DType::I32),
            (safetensors::Dtype::I8, DType::I8),
            (safetensors::Dtype::U8, DType::U8),
            (safetensors::Dtype::BOOL, DType::Bool),
        ];
        for (st_dtype, expected) in cases {
            assert_eq!(DType::from_safetensors(st_dtype, "w").unwrap(), expected);
        }
    }

    #[test]
    fn from_safetensors_rejects_unmapped_dtype() {
        let err = DType::from_safetensors(safetensors::Dtype::F8_E4M3, "model.w").unwrap_err();
        assert_eq!(
            err.to_string(),
            "unsupported: dtype F8_E4M3 in tensor model.w"
        );
    }
}
