//! MatMul + bias Add, as ORT's `MatMulAddFusion` but for an A of any rank: a MatMul with a
//! constant 2-D B whose output an Add alone reads, with a constant, finite `[n]` bias as the
//! Add's other input, becomes the internal `MatMulBias` (A, B, bias). The op adds the bias
//! after each output's whole sum (in Sgemm's epilogue when B is packed), so its bits are the
//! pair's; a finite bias makes the Add's operand order irrelevant.

use super::Ctx;
use crate::error::Result;
use crate::ops::INTERNAL_DOMAIN;

pub(super) fn matmul_bias_add(cx: &mut Ctx) -> Result<usize> {
    let mut fused = 0;
    for i in 0..cx.graph.node.len() {
        if !cx.is_op(i, "MatMul", 1) || !cx.arity(i, 2, 2) {
            continue;
        }
        let Some((add, slot)) = cx.sole_output(i).and_then(|y| cx.lone_reader(y)) else {
            continue;
        };
        if !cx.is_op(add, "Add", 7) || !cx.arity(add, 2, 2) {
            continue;
        }
        let Some(out) = cx.sole_output(add).map(str::to_string) else {
            continue;
        };
        let (a, b) = (cx.node(i).input[0].clone(), cx.node(i).input[1].clone());
        let bias = cx.node(add).input[1 - slot].clone();
        let n = match cx.f32_constant(&b) {
            Some(w) if w.ndim() == 2 => w.shape()[1],
            _ => continue,
        };
        let fits = cx
            .f32_constant(&bias)
            .is_some_and(|c| c.ndim() == 1 && c.len() == n && c.iter().all(|v| v.is_finite()));
        if a.is_empty() || !fits {
            continue;
        }
        cx.remove(add);
        cx.rewrite(
            i,
            (INTERNAL_DOMAIN, "MatMulBias"),
            vec![a, b, bias],
            vec![],
            &out,
        );
        fused += 1;
    }
    Ok(fused)
}
