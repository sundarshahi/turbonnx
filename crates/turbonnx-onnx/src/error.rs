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
    /// A configured memory limit (`kind`) has no room for `needed` more bytes: `used` are
    /// charged already, of `limit`. `what` names what asked, such as `initializer 'w'` or
    /// `Expand node 'e'`. Fields may be added in a minor release, so a pattern on it needs
    /// `..`:
    ///
    /// ```compile_fail,E0638
    /// # use turbonnx_onnx::TurbonnxError;
    /// # fn f(e: TurbonnxError) {
    /// if let TurbonnxError::Budget { what, needed, used, limit, kind } = e {}
    /// # }
    /// ```
    #[error("{}", budget_message(what, *needed, *used, *limit, *kind))]
    #[non_exhaustive]
    Budget {
        what: String,
        needed: u64,
        used: u64,
        limit: u64,
        kind: BudgetKind,
    },
}

/// Which limit a `TurbonnxError::Budget` hit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BudgetKind {
    /// The session's memory budget (`SessionOptions::max_session_bytes`, or the
    /// `TURBONNX_MAX_SESSION_BYTES` default), which every buffer it holds at once counts
    /// against.
    Session,
    /// The cap on any one tensor (`TURBONNX_MAX_TENSOR_BYTES`, 4 GiB by default); `used` is
    /// 0.
    Tensor,
}

fn budget_message(what: &str, needed: u64, used: u64, limit: u64, kind: BudgetKind) -> String {
    match kind {
        BudgetKind::Session => format!(
            "{what}: {needed} bytes more would take this session past its memory budget of \
             {limit} bytes ({used} in use; raise it with SessionOptions::max_session_bytes or \
             {})",
            crate::ops::MAX_SESSION_BYTES_ENV
        ),
        BudgetKind::Tensor => format!(
            "{what}: a tensor of {needed} bytes exceeds the per-tensor limit of {limit} bytes \
             (set {} to raise it)",
            crate::ops::MAX_TENSOR_BYTES_ENV
        ),
    }
}

pub type Result<T> = std::result::Result<T, TurbonnxError>;

/// The empty domain is ONNX's default domain, `ai.onnx`.
fn domain_name(domain: &str) -> &str {
    if domain.is_empty() { "ai.onnx" } else { domain }
}

#[cfg(test)]
mod tests {
    use super::{BudgetKind, TurbonnxError};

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
            kind: BudgetKind::Session,
        };
        assert_eq!(
            e.to_string(),
            "initializer 'w': 4096 bytes more would take this session past its memory budget \
             of 1024 bytes (10 in use; raise it with SessionOptions::max_session_bytes or \
             TURBONNX_MAX_SESSION_BYTES)"
        );
    }

    #[test]
    fn a_tensor_over_the_cap_names_the_cap_and_how_to_raise_it() {
        let e = TurbonnxError::Budget {
            what: "Expand".to_string(),
            needed: 240,
            used: 0,
            limit: 64,
            kind: BudgetKind::Tensor,
        };
        assert_eq!(
            e.to_string(),
            "Expand: a tensor of 240 bytes exceeds the per-tensor limit of 64 bytes (set \
             TURBONNX_MAX_TENSOR_BYTES to raise it)"
        );
    }
}
