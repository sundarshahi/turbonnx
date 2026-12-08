//! The activation a fused producer applies to its own output, in place.

use turbonnx_core::{Result, TurbonnxError};

use crate::elementwise::{PAR_MIN, PAR_MIN_CHEAP, UnaryOp, for_chunks, unary_f32_in_place};

/// An activation fused into the op that produces its input. Each variant
/// computes the same f32 expression as the standalone ONNX op, so fusing it
/// never changes a bit.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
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
}

impl Epilogue {
    pub fn apply(&self, x: &mut [f32]) {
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
        };
        unary_f32_in_place(op, x);
    }

    /// `act(seg + bias + z)` per element of `seg`: the bias, then `z`'s element (`z` as long as
    /// `seg`), then the activation. `apply_rows` and the SGEMM's fused epilogue both run it, so
    /// the two give the same bits.
    pub(crate) fn finish(&self, seg: &mut [f32], bias: Option<f32>, z: Option<&[f32]>) {
        if let Some(bv) = bias {
            seg.iter_mut().for_each(|v| *v += bv);
        }
        if let Some(z) = z {
            for (v, &zv) in seg.iter_mut().zip(z) {
                *v += zv;
            }
        }
        self.apply(seg);
    }

    /// `act(y + bias[r] + z)` for every element of `y`, read as rows of `row_len`
    /// (`r` is the element's row): the bias, then `z`'s element, then the
    /// activation, the order of separate Add, Add and activation ops. A large `y`
    /// is split across rayon threads in chunks that own their elements, at the
    /// size the standalone ops split at, so the thread count never changes a bit.
    ///
    /// `Err` unless `bias` holds a value per row and `z` is as long as `y`.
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
        if bias.is_some_and(|b| b.len() < y.len().div_ceil(row_len))
            || z.is_some_and(|z| z.len() != y.len())
        {
            return Err(TurbonnxError::Shape(format!(
                "apply_rows: bias or z does not match {} values in rows of {row_len}",
                y.len()
            )));
        }
        let par_min = if *self == Epilogue::Sigmoid {
            PAR_MIN
        } else {
            PAR_MIN_CHEAP
        };
        for_chunks(y, par_min, |start, chunk| {
            let (mut pos, mut rest) = (start, chunk);
            while !rest.is_empty() {
                let n = (row_len - pos % row_len).min(rest.len());
                let (seg, tail) = std::mem::take(&mut rest).split_at_mut(n);
                self.finish(
                    seg,
                    bias.map(|b| b[pos / row_len]),
                    z.map(|z| &z[pos..pos + n]),
                );
                (pos, rest) = (pos + n, tail);
            }
        });
        Ok(())
    }
}
