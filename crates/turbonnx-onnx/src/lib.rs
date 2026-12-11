pub mod error;
#[doc(hidden)]
pub mod fuzz;
mod model_info;
pub(crate) mod onnx;
pub(crate) mod ops;
mod optimize;
pub mod session;
pub mod tensor;

pub use error::{BudgetKind, Result, TurbonnxError};
pub use model_info::{Dim, ModelInfo, ValueInfo};
pub use ops::{MAX_SESSION_BYTES_ENV, MAX_TENSOR_BYTES_ENV, check_tensor_bytes};
pub use optimize::{DISABLE_OPT_ENV, OptStats};
pub use session::{NamedTensors, NodeTiming, Session, SessionOptions};
pub use tensor::{DType, Tensor};
/// Run-time ISA levels (`TURBONNX_ISA`), for the CLI's `turbonnx isa`.
pub use turbonnx_cpu::isa;

/// The generated ONNX protobuf types and the kernels, for this crate's own tests and fuzz
/// targets. Not part of the public API: anything here may change or go in any release, a
/// patch release included. It is not covered by semver.
#[doc(hidden)]
pub mod __private {
    pub mod onnx {
        pub use crate::onnx::*;
    }
    pub mod ops {
        pub use crate::ops::*;
    }
}
