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
    /// The session's memory budget (`SessionOptions::max_session_bytes`) has no room for
    /// `needed` more bytes: `used` are charged already, of `limit`. `what` names what asked,
    /// such as `initializer 'w'` or `Expand node 'e'`.
    #[error(
        "{what}: {needed} bytes more would take this session past its memory budget of {limit} \
         bytes ({used} in use; raise it with SessionOptions::max_session_bytes or \
         TURBONNX_MAX_SESSION_BYTES)"
    )]
    Budget {
        what: String,
        needed: u64,
        used: u64,
        limit: u64,
    },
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

    #[test]
    fn budget_names_what_asked_and_how_to_raise_it() {
        let e = TurbonnxError::Budget {
            what: "initializer 'w'".to_string(),
            needed: 4096,
            used: 10,
            limit: 1024,
        };
        assert_eq!(
            e.to_string(),
            "initializer 'w': 4096 bytes more would take this session past its memory budget \
             of 1024 bytes (10 in use; raise it with SessionOptions::max_session_bytes or \
             TURBONNX_MAX_SESSION_BYTES)"
        );
    }
}
