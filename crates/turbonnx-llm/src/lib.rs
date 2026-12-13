mod config;
mod control;
mod decoder;
pub mod error;
pub mod fetch;
#[doc(hidden)]
pub mod fuzz;
mod lookup;
mod pyjinja;
mod sampler;
mod template;
mod tokenizer;
pub mod verify;
mod weights;

pub use config::{Activation, LayerSpec, ModelSpec, spec_from_config};
pub use control::{QWEN3_EARLY_STOP, StopStrings, ThinkBudget, first_stop};
pub use decoder::{Control, Decoder, Generation, Hook, KvCache, Stop};
pub use error::{Result, TurbonnxError};
pub use fetch::ModelFingerprint;
pub use lookup::{LookupStats, MAX_DRAFT};
pub use sampler::{Sampler, SamplerConfig};
pub use template::{ChatTemplate, Message};
pub use tokenizer::Tokenizer;
pub use weights::Weights;

/// Default model and oracle root under `$HOME` when `TURBONNX_HOME` is unset.
const DEFAULT_HOME_UNDER_HOME_DIR: &str = ".turbonnx/home";

/// An I/O error that names the file it is about.
pub(crate) fn path_error(path: &std::path::Path, e: std::io::Error) -> TurbonnxError {
    TurbonnxError::Io(std::io::Error::new(
        e.kind(),
        format!("{}: {e}", path.display()),
    ))
}

/// `$TURBONNX_HOME`, else `$HOME/.turbonnx/home`; `None` when neither is set.
pub fn turbonnx_home() -> Option<std::path::PathBuf> {
    if let Some(home) = std::env::var_os("TURBONNX_HOME").filter(|h| !h.is_empty()) {
        return Some(home.into());
    }
    std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(DEFAULT_HOME_UNDER_HOME_DIR))
}
