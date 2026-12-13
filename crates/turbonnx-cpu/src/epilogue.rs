//! The activation a fused producer applies to its own output, in place.

use std::sync::Arc;

use turbonnx_core::{Result, TurbonnxError};

use crate::elementwise::{UnaryOp, for_chunks, unary_f32_in_place};
use crate::mlas_math::sigmoid_f32;
use crate::par::Work;

/// An activation fused into the op that produces its input. Each variant
/// computes the same f32 expression as the standalone ONNX op (or ops), so
/// fusing it never changes a bit. Every entry point takes the output channel
/// of each value, which only `PRelu` reads.
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub enum Epilogue {
    #[default]
    None,
    Relu,
    /// `(min, max)`, NaN passing through as in `UnaryOp::Clip`.
    Clip(f32, f32),
    /// `(alpha, beta)`.
    HardSigmoid(f32, f32),
    HardSwish,
    Sigmoid,
    /// `alpha`: `x < 0 ? alpha * x : x`.
    LeakyRelu(f32),
    /// One slope per output channel: `x >= 0 ? x : slope[c] * x`, the standalone PRelu's
    /// expression.
    PRelu(Arc<[f32]>),
    /// `x * sigmoid(x)` (MLAS's logistic, `sigmoid_f32`): the fused QuickGelu's expression,
    /// and the standalone Sigmoid then `Mul`.
    Swish,
}

impl Epilogue {
    /// The activation on `x`, all of it output channel `channel`. A `PRelu` with no slope for
    /// `channel` leaves `x` as it is: callers run `check_channels` first.
    pub fn apply(&self, x: &mut [f32], channel: usize) {
        let op = match *self {
            Epilogue::None => return,
            Epilogue::Relu => UnaryOp::Relu,
            Epilogue::Clip(min, max) => UnaryOp::Clip { min, max },
            Epilogue::HardSigmoid(alpha, beta) => UnaryOp::HardSigmoid { alpha, beta },
            Epilogue::HardSwish => UnaryOp::HardSwish,
            Epilogue::Sigmoid => UnaryOp::Sigmoid,
            Epilogue::LeakyRelu(alpha) => {
                for v in x.iter_mut().filter(|v| **v < 0.0) {
                    *v *= alpha;
                }
                return;
            }
            Epilogue::PRelu(ref slope) => {
                let Some(&s) = slope.get(channel) else {
                    return;
                };
                for v in x.iter_mut() {
                    *v = if *v >= 0.0 { *v } else { s * *v };
                }
                return;
            }
            Epilogue::Swish => {
                for v in x.iter_mut() {
                    *v *= sigmoid_f32(*v);
                }
                return;
            }
        };
        unary_f32_in_place(op, x);
    }

    /// `Err` unless every channel below `channels` has its parameters (`PRelu`'s slope).
    pub fn check_channels(&self, channels: usize) -> Result<()> {
        match self {
            Epilogue::PRelu(slope) if slope.len() < channels => Err(TurbonnxError::Shape(format!(
                "PRelu epilogue: {} slopes for {channels} channels",
                slope.len()
            ))),
            _ => Ok(()),
        }
    }

    /// This epilogue for channels `from..` only: `PRelu`'s slopes from `from` on (a copy), any
    /// other as it is. `Err` past the last slope.
    pub fn from_channel(&self, from: usize) -> Result<Epilogue> {
        match self {
            Epilogue::PRelu(slope) => slope
                .get(from..)
                .map(|s| Epilogue::PRelu(s.into()))
                .ok_or_else(|| {
                    TurbonnxError::Shape(format!("PRelu epilogue: no slope at channel {from}"))
                }),
            other => Ok(other.clone()),
        }
    }

    /// `act(seg + bias + z)` per element of `seg`, all of it output channel `channel`: the
    /// bias, then `z`'s element (`z` as long as `seg`), then the activation. `apply_rows`, the
    /// SGEMM's fused epilogue and Winograd's all run it, so they give the same bits.
    pub(crate) fn finish(
        &self,
        seg: &mut [f32],
        channel: usize,
        bias: Option<f32>,
        z: Option<&[f32]>,
    ) {
        if let Some(bv) = bias {
            seg.iter_mut().for_each(|v| *v += bv);
        }
        if let Some(z) = z {
            for (v, &zv) in seg.iter_mut().zip(z) {
                *v += zv;
            }
        }
        self.apply(seg, channel);
    }

    /// `act(y + bias[r] + z)` for every element of `y`, read as rows of `row_len`
    /// (`r` is the element's row, and its output channel): the bias, then `z`'s element, then
    /// the activation, the order of separate Add, Add and activation ops. A large `y`
    /// is split across rayon threads in chunks that own their elements, at the
    /// size the standalone ops split at, so the thread count never changes a bit.
    ///
    /// `Err` unless `bias` (and `PRelu`'s slope) holds a value per row and `z` is as long as
    /// `y`.
    pub fn apply_rows(
        &self,
        y: &mut [f32],
        row_len: usize,
        bias: Option<&[f32]>,
        z: Option<&[f32]>,
    ) -> Result<()> {
        if y.is_empty() || row_len == 0 {
            return Ok(());
        }
        let rows = y.len().div_ceil(row_len);
        self.check_channels(rows)?;
        if bias.is_some_and(|b| b.len() < rows) || z.is_some_and(|z| z.len() != y.len()) {
            return Err(TurbonnxError::Shape(format!(
                "apply_rows: bias or z does not match {} values in rows of {row_len}",
                y.len()
            )));
        }
        let kind = if matches!(self, Epilogue::Sigmoid | Epilogue::Swish) {
            Work::Elements
        } else {
            Work::Bytes
        };
        for_chunks(y, kind, |start, chunk| {
            let (mut pos, mut rest) = (start, chunk);
            while !rest.is_empty() {
                let n = (row_len - pos % row_len).min(rest.len());
                let (seg, tail) = std::mem::take(&mut rest).split_at_mut(n);
                self.finish(
                    seg,
                    pos / row_len,
                    bias.map(|b| b[pos / row_len]),
                    z.map(|z| &z[pos..pos + n]),
                );
                (pos, rest) = (pos + n, tail);
            }
        });
        Ok(())
    }
}
