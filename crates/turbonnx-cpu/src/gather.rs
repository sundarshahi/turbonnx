//! Strided gathers for column builds.
//!
//! The NEON body runs at the `neon` ISA level and above; the portable loop below it, and for the
//! tail, moves the same bits (a gather only loads and stores).

use std::mem::MaybeUninit;

/// `dst[i] = src[2 i]` for every `i`: the stride-2 row copy of an f32 im2col. Bits move
/// unchanged (NaN payloads and signed zeros included). Panics if `src` is shorter than `2 *
/// dst.len() - 1`; a longer `src` lets more of the copy run on vectors.
pub fn gather_stride2_f32(src: &[f32], dst: &mut [MaybeUninit<f32>]) {
    let n = dst.len();
    if n == 0 {
        return;
    }
    assert!(
        src.len() > 2 * (n - 1),
        "gather_stride2_f32: src has {} values, need {}",
        src.len(),
        2 * n - 1
    );
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if n > 3 && crate::isa::caps().neon {
        // SAFETY: the CPU has NEON (`caps`).
        done = unsafe { neon::gather2(src, dst) };
    }
    for (i, d) in dst.iter_mut().enumerate().skip(done) {
        d.write(src[2 * i]);
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;
    use std::mem::MaybeUninit;

    /// The even lanes of each whole 8-value chunk of `src` into `dst`, 4 at a time, while both
    /// last; returns how many of `dst` it wrote.
    #[target_feature(enable = "neon")]
    pub(super) fn gather2(src: &[f32], dst: &mut [MaybeUninit<f32>]) -> usize {
        let mut done = 0;
        for (s, d) in src
            .as_chunks::<8>()
            .0
            .iter()
            .zip(dst.as_chunks_mut::<4>().0)
        {
            // SAFETY: `s` is eight f32s and `d` four.
            unsafe { vst1q_f32(d.as_mut_ptr().cast(), vld2q_f32(s.as_ptr()).0) };
            done += 4;
        }
        done
    }
}
