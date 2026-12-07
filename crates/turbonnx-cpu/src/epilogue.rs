//! The activation a fused producer applies to its own output, in place.

use crate::elementwise::{UnaryOp, unary_f32_in_place};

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
}
