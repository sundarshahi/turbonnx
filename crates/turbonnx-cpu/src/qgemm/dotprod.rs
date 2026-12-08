// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/aarch64/QgemmU8X8KernelUdot.S and onnxruntime/core/mlas/lib/qgemm_kernel_udot.cpp. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! The SDOT kernel, MLAS's Neoverse N1 one: an 8x8 tile in 16 `int32x4_t` accumulators, one per
//! row and half (columns 0-3, 4-7).
//!
//! Per 4-deep k step (`Layout::Dot4`), B is two registers (columns 0-3 and 4-7, 4 bytes each)
//! and A two (rows 0-3 and 4-7). A by-element SDOT multiplies one row's 4 bytes, a lane of an A
//! register, into each of a B register's 4 columns: 16 per step, two steps per packed 8-deep
//! block. Row tails of 4, 2 and 1 rows run the same step on fewer accumulators.
//!
//! MLAS's kernel is unsigned (UDOT, i8 shifted to u8) and starts its accumulators from the
//! zero-point terms; here both operands are i8 and `qgemm.rs` adds the terms after.
//!
//! `vdotq_laneq_s32` is stable only from Rust 1.98, above the workspace's 1.89 MSRV, while the
//! `dotprod` target feature and `asm!` are older, so SDOT is written as inline assembly.

use core::arch::aarch64::*;
use core::arch::asm;

use super::{KB, MR, NR, TILE};

/// Bytes of one 4-deep step of a panel: 8 rows (columns) of 4.
const STEP: usize = MR * 4;

/// `acc + b · a[L]`: lane `L` of `a` (4 bytes) dotted with each of `b`'s four 4-byte columns.
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn sdot<const L: usize>(mut acc: int32x4_t, b: int8x16_t, a: int8x16_t) -> int32x4_t {
    // SAFETY: the caller's CPU has dotprod; the instruction reads and writes registers only.
    unsafe {
        asm!(
            "sdot {acc:v}.4s, {b:v}.16b, {a:v}.4b[{l}]",
            acc = inout(vreg) acc,
            b = in(vreg) b,
            a = in(vreg) a,
            l = const L,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    acc
}

/// `acc[r * NR + c] = Σ a'[r]·b'[c]` (`+=` unless `first`), wrapping, over `kblocks` blocks, for
/// the rows below `rows`: all 8 at once, else as tails of 4, 2 and 1.
///
/// # Safety
/// The CPU must support dotprod.
#[target_feature(enable = "dotprod")]
pub(super) unsafe fn tile(
    rows: usize,
    kblocks: usize,
    a: &[i8],
    b: &[i8],
    acc: &mut [i32; TILE],
    first: bool,
) {
    assert!(rows <= MR && a.len() >= kblocks * MR * KB && b.len() >= kblocks * NR * KB);
    // SAFETY: the assert bounds `kblocks`, `rows_from` reads rows r0..r0 + R with r0 + R <= 8.
    unsafe {
        if rows == MR {
            return rows_from::<8>(0, kblocks, a, b, acc, first);
        }
        let mut r0 = 0;
        if rows - r0 >= 4 {
            rows_from::<4>(r0, kblocks, a, b, acc, first);
            r0 += 4;
        }
        if rows - r0 >= 2 {
            rows_from::<2>(r0, kblocks, a, b, acc, first);
            r0 += 2;
        }
        if rows - r0 >= 1 {
            rows_from::<1>(r0, kblocks, a, b, acc, first);
        }
    }
}

/// `tile` for rows `r0..r0 + R`, R one of 8, 4, 2 and 1.
///
/// # Safety
/// The CPU must support dotprod; `a` and `b` hold `kblocks` blocks, and `r0 + R <= 8`.
#[inline]
#[target_feature(enable = "dotprod")]
unsafe fn rows_from<const R: usize>(
    r0: usize,
    kblocks: usize,
    a: &[i8],
    b: &[i8],
    acc: &mut [i32; TILE],
    first: bool,
) {
    // SAFETY: each step reads B's 32 bytes and R rows of 4 from byte r0 * 4 of A's 32, inside
    // the `kblocks` blocks of 64 the caller guarantees; `acc` rows r0..r0 + R are inside it.
    unsafe {
        let out = acc.as_mut_ptr().add(r0 * NR);
        let mut s = [[vdupq_n_s32(0); 2]; MR];
        if !first {
            for (r, row) in s.iter_mut().enumerate().take(R) {
                *row = [vld1q_s32(out.add(r * NR)), vld1q_s32(out.add(r * NR + 4))];
            }
        }
        let (ap, bp) = (a.as_ptr().add(r0 * 4), b.as_ptr());
        // k unrolled by 8: a packed block's two 4-deep steps per iteration.
        for kb in 0..kblocks {
            for step in [2 * kb, 2 * kb + 1] {
                let bv = [
                    vld1q_s8(bp.add(step * STEP)),
                    vld1q_s8(bp.add(step * STEP + 16)),
                ];
                let at = ap.add(step * STEP);
                let none = vdupq_n_s8(0);
                let av = match R {
                    8 => [vld1q_s8(at), vld1q_s8(at.add(16))],
                    4 => [vld1q_s8(at), none],
                    2 => [
                        vreinterpretq_s8_u64(vdupq_n_u64(at.cast::<u64>().read_unaligned())),
                        none,
                    ],
                    _ => [
                        vreinterpretq_s8_u32(vdupq_n_u32(at.cast::<u32>().read_unaligned())),
                        none,
                    ],
                };
                macro_rules! row {
                    ($r:literal, $reg:literal, $lane:literal) => {
                        if $r < R {
                            s[$r][0] = sdot::<$lane>(s[$r][0], bv[0], av[$reg]);
                            s[$r][1] = sdot::<$lane>(s[$r][1], bv[1], av[$reg]);
                        }
                    };
                }
                row!(0, 0, 0);
                row!(1, 0, 1);
                row!(2, 0, 2);
                row!(3, 0, 3);
                row!(4, 1, 0);
                row!(5, 1, 1);
                row!(6, 1, 2);
                row!(7, 1, 3);
            }
        }
        for (r, row) in s.iter().enumerate().take(R) {
            vst1q_s32(out.add(r * NR), row[0]);
            vst1q_s32(out.add(r * NR + 4), row[1]);
        }
    }
}
