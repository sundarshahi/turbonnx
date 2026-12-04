//! Conv, ConvTranspose, MaxPool and AveragePool: split across sibling
//! files so neither op's logic lives under a name ("`conv.rs`") that
//! misleadingly suggests it also owns the pools. `geometry.rs` holds the
//! shared `auto_pad`/pad/output-size math and attribute parsing;
//! `im2col.rs` holds the gather/scatter and the window walk shared by
//! every op here; `conv.rs`/`conv_transpose.rs`/`pool.rs` hold each op's
//! own `Compute`.

// `conv.rs` inside the `conv/` module is M12's exact requested layout
// (one sibling file per op, `conv.rs` for the Conv op itself) -- the
// "same name as its containing module" clippy lint is about the usual
// case of that being an accident, not this deliberate one.
#[allow(clippy::module_inception)]
mod conv;
mod conv_transpose;
mod geometry;
mod im2col;
mod pool;

pub(crate) use conv::conv;
pub(crate) use conv_transpose::conv_transpose;
#[allow(unused_imports)]
pub(crate) use im2col::im2col;
pub(crate) use pool::{average_pool, max_pool};
