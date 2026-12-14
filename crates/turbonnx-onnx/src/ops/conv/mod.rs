//! Conv, ConvInteger, ConvTranspose, MaxPool and AveragePool: split
//! across sibling files so neither op's logic lives under a name
//! ("`conv.rs`") that misleadingly suggests it also owns the pools.
//! `geometry.rs` holds the shared `auto_pad`/pad/output-size math and
//! attribute parsing; `im2col.rs` holds the gather/scatter and the window
//! walk shared by every op here; `conv.rs`/`conv_integer.rs`/
//! `conv_transpose.rs`/`pool.rs` hold each op's own `Compute`.

// `conv.rs` inside the `conv/` module is deliberate (one sibling file per
// op, `conv.rs` for the Conv op itself) -- the "same name as its
// containing module" clippy lint is about the usual case of that being
// an accident, not this one.
#[allow(clippy::module_inception)]
mod conv;
mod conv_integer;
mod conv_transpose;
mod geometry;
mod im2col;
mod pool;

pub(crate) use conv::{
    conv, conv_epilogue, conv_output_hw, pack_winograd, pack_winograd_owned, winograd_fits,
};
pub(crate) use conv_integer::{conv_integer, conv_integer_to_float, pack_conv_w, per_channel};
pub(crate) use conv_transpose::{conv_transpose, pack_conv_transpose_w};
pub(crate) use pool::{average_pool, max_pool};
