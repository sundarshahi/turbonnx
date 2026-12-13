use thiserror::Error;

/// What went wrong. New variants may come in any minor release, so a `match` on it needs a
/// `_` arm.
#[derive(Debug, Error)]
#[non_exhaustive]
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
