//! The SDOT kernel: an 8x8 tile as two halves of 4 rows by 8 columns.
//!
//! A row's 8 k bytes sit twice in one register (`[r k0-7, r k0-7]`) and a column pair's in
//! another (`[c0 k0-7, c1 k0-7]`); one SDOT then adds the four products `r·c0 (k0-3)`,
//! `r·c0 (k4-7)`, `r·c1 (k0-3)`, `r·c1 (k4-7)`, and a pairwise add folds the halves at the end.
//!
//! `vdotq_s32` is stable only from Rust 1.98, above the workspace's 1.89 MSRV, while the
//! `dotprod` target feature and `asm!` are older, so SDOT is written as inline assembly.

use core::arch::aarch64::*;
use core::arch::asm;

use super::{KB, MR, NR, TILE};

/// Bytes per row per k block in the A panel: the 8 bytes twice.
const A_ROW: usize = 2 * KB;

/// `acc + Σ a·b` per 4-byte lane: one SDOT.
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn sdot(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: the caller's CPU has dotprod; the instruction reads and writes registers only.
    unsafe {
        asm!(
            "sdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// `acc[r * NR + c] = Σ a'[r]·b'[c]` over `kblocks` blocks.
///
/// # Safety
/// The CPU must support dotprod.
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn tile(kblocks: usize, a: &[i8], b: &[i8], acc: &mut [i32; TILE]) {
    assert!(a.len() >= kblocks * MR * A_ROW && b.len() >= kblocks * NR * KB);
    for half in 0..2 {
        // SAFETY: each load reads 16 bytes at most `kblocks` blocks in, which the assert keeps
        // inside `a` and `b`; each store writes 4 lanes inside one 8-wide row of `acc`.
        unsafe {
            let mut s = [[vdupq_n_s32(0); 4]; 4];
            for kb in 0..kblocks {
                let bp = b.as_ptr().add(kb * NR * KB);
                let bv = [
                    vld1q_s8(bp),
                    vld1q_s8(bp.add(16)),
                    vld1q_s8(bp.add(32)),
                    vld1q_s8(bp.add(48)),
                ];
                let ap = a.as_ptr().add(kb * MR * A_ROW + half * 4 * A_ROW);
                for (r, row) in s.iter_mut().enumerate() {
                    let av = vld1q_s8(ap.add(r * A_ROW));
                    for (acc, &bq) in row.iter_mut().zip(&bv) {
                        *acc = sdot(*acc, av, bq);
                    }
                }
            }
            for (r, row) in s.iter().enumerate() {
                let out = acc.as_mut_ptr().add((half * 4 + r) * NR);
                vst1q_s32(out, vpaddq_s32(row[0], row[1]));
                vst1q_s32(out.add(4), vpaddq_s32(row[2], row[3]));
            }
        }
    }
}
