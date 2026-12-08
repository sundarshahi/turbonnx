//! The portable kernel: plain wrapping i32 arithmetic on the packed panels.
//!
//! ponytail: about 16 GOP/s on an M2 core, below the ~22 of the naive loop it replaced
//! (Task 4): only hosts without SDOT/SMMLA run it, and x86 speed is a non-goal. If x86 int8
//! speed starts to matter, loop `t` outermost over the whole `[i32; TILE]` so it
//! auto-vectorizes, or add an AVX2/VNNI kernel beside the NEON ones.

use super::{KB, MR, NR, TILE};

/// `acc[r * NR + c] = Σ a'[r]·b'[c]` over `kblocks` blocks of 8 bytes per row (column).
pub(super) fn tile(kblocks: usize, a: &[i8], b: &[i8], acc: &mut [i32; TILE]) {
    *acc = [0; TILE];
    for kb in 0..kblocks {
        let ab = &a[kb * MR * KB..(kb + 1) * MR * KB];
        let bb = &b[kb * NR * KB..(kb + 1) * NR * KB];
        for r in 0..MR {
            for c in 0..NR {
                // At most 8 * 128 * 128 = 2^17: the block's own sum never wraps.
                let mut d = 0i32;
                for t in 0..KB {
                    d += i32::from(ab[r * KB + t]) * i32::from(bb[c * KB + t]);
                }
                acc[r * NR + c] = acc[r * NR + c].wrapping_add(d);
            }
        }
    }
}
