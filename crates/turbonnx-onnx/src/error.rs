use thiserror::Error;

#[derive(Debug, Error)]
pub enum TurbonnxError {
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Model(String),
    #[error("unsupported op {op} (domain {}, opset {opset})", domain_name(.domain))]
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

/// The empty domain is ONNX's default domain, `ai.onnx`.
fn domain_name(domain: &str) -> &str {
    if domain.is_empty() { "ai.onnx" } else { domain }
}

#[cfg(test)]
mod tests {
    use super::TurbonnxError;

    #[test]
    fn unsupported_names_the_default_domain() {
        let e = TurbonnxError::Unsupported {
            op: "Foo".to_string(),
            domain: String::new(),
            opset: 14,
        };
        assert_eq!(
            e.to_string(),
            "unsupported op Foo (domain ai.onnx, opset 14)"
        );
    }
}
