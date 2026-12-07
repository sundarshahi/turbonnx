// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/erf.cpp.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Erf: the MLAS scalar polynomial approximation.

use super::elementwise::unary_float;
use crate::error::Result;
use crate::ops::Node;
use crate::tensor::Tensor;

pub(crate) fn erf(_node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    Ok(vec![unary_float(
        "Erf",
        Node::input(inputs, 0)?,
        erf_scalar,
        |v: f64| f64::from(erf_scalar(v as f32)),
    )?])
}

/// Ported from onnxruntime's `MlasErfKernel` scalar fallback path
/// (`core/mlas/lib/erf.cpp`) and its constants (`MLAS_ERF_CONSTANTS` in
/// `core/mlas/lib/elementwise_constants.h`).
///
/// This must stay `f32`, not `f64`: the "add `EXP_C` then subtract it"
/// steps are a magic-constant trick that forces `r` to round to the
/// nearest integer by exploiting `f32`'s 23-bit mantissa (`EXP_C` sits at
/// 2^23 * 1.5, where the float's own ULP is 1.0). In `f64` that addition
/// has ~29 extra bits of room and never rounds, leaving `r` fractional and
/// the result wrong by several percent -- confirmed against the oracle
/// while porting this.
// The constants below are transcribed verbatim from the ORT source,
// including their full literal precision -- rounding them to clippy's
// taste risks a transcription slip against the original.
#[allow(clippy::excessive_precision, clippy::approx_constant)]
fn erf_scalar(value: f32) -> f32 {
    const SPLIT_BOUNDARY: f32 = 0.921875;
    const UPPER_ABS_RANGE: f32 = 3.925;
    const SMALL_P: [f32; 6] = [
        -5.99104969e-4,
        4.99339588e-3,
        -2.67667342e-2,
        1.12818025e-1,
        -3.76124859e-1,
        1.28379151e-1,
    ];
    const BIG_P: [f32; 7] = [
        1.72948930e-5,
        -3.83208680e-4,
        3.88393435e-3,
        -2.42545605e-2,
        1.06777847e-1,
        6.34846687e-1,
        1.28717512e-1,
    ];
    const EXP_LOWER_RANGE: f32 = -88.3762626647949;
    const EXP_LOG2_RECIPROCAL: f32 = 1.44269504088896341;
    const EXP_C: f32 = 1.25829120e7;
    const EXP_LOG2_HI: f32 = -6.93145752e-1;
    const EXP_LOG2_LO: f32 = -1.42860677e-6;
    const EXP_P: [f32; 7] = [
        1.38319808e-3,
        8.37550033e-3,
        4.16689515e-2,
        1.66664466e-1,
        4.99999851e-1,
        1.0,
        1.0,
    ];

    let abs_value = value.abs();
    if abs_value > SPLIT_BOUNDARY {
        let abs_value = UPPER_ABS_RANGE.min(abs_value);
        let mut r_big = BIG_P[0];
        for &p in &BIG_P[1..] {
            r_big = r_big * abs_value + p;
        }
        r_big = r_big * abs_value + abs_value;

        let r_big = (-r_big).max(EXP_LOWER_RANGE);
        let r = EXP_LOG2_RECIPROCAL * r_big + EXP_C;
        let r = r - EXP_C; // Rounded to the nearest integer by the trick above.
        let fx = r * EXP_LOG2_HI + r_big;
        let fx = r * EXP_LOG2_LO + fx;

        let mut y = EXP_P[0];
        for &p in &EXP_P[1..] {
            y = y * fx + p;
        }

        let result = 1.0 - y * 2f32.powi(r as i32);
        if value <= -0.0 { -result } else { result }
    } else {
        let square = abs_value * abs_value;
        let mut r = SMALL_P[0];
        for &p in &SMALL_P[1..] {
            r = r * square + p;
        }
        r * value + value
    }
}
