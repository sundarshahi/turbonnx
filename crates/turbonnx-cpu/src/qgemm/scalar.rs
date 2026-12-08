//! The portable kernel: plain wrapping i32 arithmetic on the packed panels, in either layout.
//!
//! ponytail: about 16 GOP/s on an M2 core, below the ~22 of the naive loop it replaced
//! (Task 4): only hosts without SDOT/SMMLA, and an ISA handed a layout it can't read, run it,
//! and x86 speed is a non-goal. If x86 int8 speed starts to matter, loop `t` outermost over the
//! whole `[i32; TILE]` so it auto-vectorizes, or add an AVX2/VNNI kernel beside the NEON ones.

use super::{KB, MR, NR, TILE};

/// `acc[r * NR + c] = Σ a'[r]·b'[c]` (`+=` unless `first`), wrapping, over `kblocks` blocks laid
/// out in runs of `group` bytes per row (column): byte `t` of row `r` sits at
/// `(t / group) * 8 * group + r * group + t % group` of its 64-byte block.
pub(super) fn tile(
    group: usize,
    kblocks: usize,
    a: &[i8],
    b: &[i8],
    acc: &mut [i32; TILE],
    first: bool,
) {
    if first {
        *acc = [0; TILE];
    }
    let at = |r: usize, t: usize| (t / group) * MR * group + r * group + t % group;
    for kb in 0..kblocks {
        let ab = &a[kb * MR * KB..(kb + 1) * MR * KB];
        let bb = &b[kb * NR * KB..(kb + 1) * NR * KB];
        for r in 0..MR {
            for c in 0..NR {
                // At most 8 * 128 * 128 = 2^17: the block's own sum never wraps.
                let mut d = 0i32;
                for t in 0..KB {
                    d += i32::from(ab[at(r, t)]) * i32::from(bb[at(c, t)]);
                }
                acc[r * NR + c] = acc[r * NR + c].wrapping_add(d);
            }
        }
    }
}
