//! What the deep-JSON tests (`json_depth.rs`, `fetch.rs`) share.

/// The stack each deep-JSON case runs on. Measured on an unoptimised build: refusing the deep
/// documents needs under 448 KiB and the deepest accepted tokenizer under 1 MiB, so 4 MiB leaves
/// at least 4x headroom. Unbounded recursion over their 100 000 levels needs more than 16 MiB
/// even optimised, so it still overflows.
pub const SMALL_STACK: usize = 4 * 1024 * 1024;
