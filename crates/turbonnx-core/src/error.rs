use thiserror::Error;

#[derive(Debug, Error)]
pub enum TurbonnxError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Model(String),
    #[error("{0}")]
    Unsupported(String),
    #[error("{0}")]
    Shape(String),
    #[error("{0}")]
    Type(String),
    #[error("{0}")]
    Network(String),
}

pub type Result<T> = std::result::Result<T, TurbonnxError>;
