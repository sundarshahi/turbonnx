//! The I8MM kernel: an 8x8 tile as 4x4 SMMLA blocks of 2x2.
//!
//! SMMLA multiplies a row pair `[r0 k0-7, r1 k0-7]` by a column pair `[c0 k0-7, c1 k0-7]` into
//! `[r0·c0, r0·c1, r1·c0, r1·c1]`, which is exactly how the panels are packed.
//!
//! `vmmlaq_s32` is still unstable in Rust 1.98 (`stdarch_neon_i8mm`), while the `i8mm` target
//! feature and `asm!` are stable, so the one instruction is written as inline assembly.

use core::arch::aarch64::*;
use core::arch::asm;

use super::{KB, MR, NR, TILE};

/// `acc + a · bᵀ` for a 2x8 `a` and a 2x8 `b`: one SMMLA.
#[inline]
#[target_feature(enable = "i8mm")]
unsafe fn smmla(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    // SAFETY: the caller's CPU has i8mm; the instruction reads and writes registers only.
    unsafe {
        asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// `acc[r * NR + c] = Σ a'[r]·b'[c]` (`+=` unless `first`), wrapping, over `kblocks` blocks.
///
/// # Safety
/// The CPU must support i8mm.
#[target_feature(enable = "i8mm")]
pub(super) unsafe fn tile(kblocks: usize, a: &[i8], b: &[i8], acc: &mut [i32; TILE], first: bool) {
    assert!(a.len() >= kblocks * MR * KB && b.len() >= kblocks * NR * KB);
    // SAFETY: each load reads 16 bytes at most `kblocks` blocks in, which the assert keeps
    // inside `a` and `b`; the store writes a local array.
    unsafe {
        let mut s = [[vdupq_n_s32(0); 4]; 4];
        for kb in 0..kblocks {
            let ap = a.as_ptr().add(kb * MR * KB);
            let bp = b.as_ptr().add(kb * NR * KB);
            let av = [
                vld1q_s8(ap),
                vld1q_s8(ap.add(16)),
                vld1q_s8(ap.add(32)),
                vld1q_s8(ap.add(48)),
            ];
            let bv = [
                vld1q_s8(bp),
                vld1q_s8(bp.add(16)),
                vld1q_s8(bp.add(32)),
                vld1q_s8(bp.add(48)),
            ];
            for (row, &ap) in s.iter_mut().zip(&av) {
                for (acc, &bq) in row.iter_mut().zip(&bv) {
                    *acc = smmla(*acc, ap, bq);
                }
            }
        }
        for (p, row) in s.iter().enumerate() {
            for (q, &v) in row.iter().enumerate() {
                let mut t = [0i32; 4];
                vst1q_s32(t.as_mut_ptr(), v);
                let (r0, c0) = (2 * p, 2 * q);
                let (top, bottom) = (r0 * NR + c0, (r0 + 1) * NR + c0);
                for (at, v) in [top, top + 1, bottom, bottom + 1].into_iter().zip(t) {
                    acc[at] = if first { v } else { acc[at].wrapping_add(v) };
                }
            }
        }
    }
}
