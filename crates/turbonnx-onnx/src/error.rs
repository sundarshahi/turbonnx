use thiserror::Error;

#[derive(Debug, Error)]
pub enum TurbonnxError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Model(String),
    #[error("unsupported op {op} (domain {domain}, opset {opset})")]
    Unsupported {
        op: String,
        domain: String,
        opset: i64,
    },
    #[error("{0}")]
    Shape(String),
    #[error("{0}")]
    Type(String),
}

pub type Result<T> = std::result::Result<T, TurbonnxError>;
