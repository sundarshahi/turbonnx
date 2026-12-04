// Ported from onnxruntime v1.32.0 onnxruntime/core/util/math.h,
// onnxruntime/core/util/math_cpu.cc. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! `im2col`/`col2im`, and the single N-d window walk shared by both of
//! them and by MaxPool/AveragePool's direct loops.
//!
//! `im2col` is `pub(crate)` with the exact signature the Task 8 brief
//! specifies, so it stays reachable for ConvInteger later, passing its
//! zero point as `pad_value`. Its `pad_head` is the head pad per spatial
//! dim only (length = rank): that's all a gather needs to locate the
//! input relative to the (already-computed) output grid, matching
//! `math::Im2col`'s own N-d generic overload in `math_cpu.cc`, which
//! likewise only ever reads `pad[d]` (never the tail half) despite being
//! handed the full `ConvPadVector`. It is signed (`&[i64]`) because Conv's
//! `auto_pad` SAME_UPPER/SAME_LOWER can compute a genuinely negative head
//! pad (see geometry.rs's `conv_compute_pad` doc) that must reach this
//! gather as a literal negative offset, not be clamped to zero.
//!
//! ponytail: this is a plain gather/scatter double loop over `(channel *
//! kernel position, output position)`, not ORT's contiguous-run-copy fast
//! path -- it copies the input once per conv (`O(channels * kernel_size *
//! output_size)`, the same asymptotic cost ORT's own fallback path pays,
//! but with a real constant-factor cost: one bounds check and one branch
//! per output element, where ORT's fast path turns whole contiguous runs
//! into a single `memcpy`/pad-fill). `window_step`/`odometer_step` below
//! remove the *allocation* half of that cost (no `Vec` per element); the
//! remaining per-element bounds check is the ceiling this doesn't lift --
//! M2 ports MLAS direct/NCHWc conv if that shows up in a profile.

/// Increments `pos` (row-major, the same digit order `unravel` used to
/// produce fresh every call) by one flat step against `dims`, carrying
/// between axes like an odometer -- call once per loop iteration after
/// the first instead of materializing a new `Vec` from scratch each time.
/// `dims` must have every entry `>= 1` (guaranteed here: kernel/out/free
/// dims are always validated positive before any loop using this runs).
pub(super) fn odometer_step(pos: &mut [usize], dims: &[usize]) {
    for d in (0..dims.len()).rev() {
        pos[d] += 1;
        if pos[d] < dims[d] {
            return;
        }
        pos[d] = 0;
    }
}

/// The shared gather/scatter window-walk core used by im2col, col2im and
/// both pool cores: writes the (dilated, strided, padded) coordinate for
/// each spatial axis into `pos` (reused across every call -- the non-
/// allocating replacement for materializing a fresh position `Vec` per
/// kernel/output pair) and returns its row-major flat index into `dims`,
/// or `None` at the first axis where the window falls outside `dims`
/// (padding, for a gather; out of the scattered-into image, for a
/// scatter). `pad_head` is signed; see the module doc for why.
pub(super) fn window_step(
    o_pos: &[usize],
    k_pos: &[usize],
    strides: &[usize],
    dilations: &[usize],
    pad_head: &[i64],
    dims: &[usize],
    pos: &mut [usize],
) -> Option<usize> {
    let mut idx = 0usize;
    for d in 0..dims.len() {
        let coord = (o_pos[d] * strides[d] + k_pos[d] * dilations[d]) as i64 - pad_head[d];
        if coord < 0 || coord as usize >= dims[d] {
            return None;
        }
        let c2 = coord as usize;
        pos[d] = c2;
        idx = idx * dims[d] + c2;
    }
    Some(idx)
}

/// Fills `dst` (cleared first, then pushed to length `channels *
/// kernel_size * out_spatial`, row-major `[channel, kernel-position,
/// output-position]` -- the layout `sgemm`'s `B` operand needs against
/// `W` reshaped `[M/group, kernel_dim]`) with padding fallback. Pushing
/// (rather than pre-filling then overwriting a `&mut [T]`) means no
/// element is written twice; `dst`'s capacity is reused across calls when
/// the caller keeps the same `Vec` alive across groups/batches (Conv's
/// own usage), so this still allocates at most once per `conv()` call,
/// not once per group.
///
/// `x` must be at least `channels * in_dims.iter().product()` elements --
/// every caller here (and every caller in this file) is handed slices
/// sliced out of an already shape-validated tensor, so this is the one
/// invariant-violation panic this function is allowed, mirroring
/// `sgemm`'s own `assert!` for the same reason (a malformed *model* can
/// never trigger it; only a future caller bug could).
#[allow(clippy::too_many_arguments)]
pub(super) fn im2col_into<T: Copy>(
    dst: &mut Vec<T>,
    x: &[T],
    channels: usize,
    in_dims: &[usize],
    kernel: &[usize],
    pad_head: &[i64],
    strides: &[usize],
    dilations: &[usize],
    out_dims: &[usize],
    pad_value: T,
) {
    let rank = in_dims.len();
    let kernel_size: usize = kernel.iter().product();
    let in_spatial: usize = in_dims.iter().product();
    let out_spatial: usize = out_dims.iter().product();
    assert!(
        x.len() >= channels * in_spatial,
        "im2col_into: x is shorter than channels * product(in_dims)"
    );

    dst.clear();
    let mut k_pos = vec![0usize; rank];
    let mut o_pos = vec![0usize; rank];
    let mut scratch = vec![0usize; rank];

    for c in 0..channels {
        let x_c = &x[c * in_spatial..(c + 1) * in_spatial];
        k_pos.fill(0);
        for k in 0..kernel_size {
            if k > 0 {
                odometer_step(&mut k_pos, kernel);
            }
            o_pos.fill(0);
            for o in 0..out_spatial {
                if o > 0 {
                    odometer_step(&mut o_pos, out_dims);
                }
                let v = match window_step(
                    &o_pos,
                    &k_pos,
                    strides,
                    dilations,
                    pad_head,
                    in_dims,
                    &mut scratch,
                ) {
                    Some(idx) => x_c[idx],
                    None => pad_value,
                };
                dst.push(v);
            }
        }
    }
}

/// N-d im2col: gathers `x` (`[channels, in_dims...]`) into the column
/// matrix `sgemm` multiplies against the reshaped weights, filling any
/// position that falls outside `x` with `pad_value`. See the module doc
/// for `pad_head`'s convention and why `im2col_into` does the real work.
///
/// `Conv`/`ConvTranspose` in this module call `im2col_into`/`col2im_into`
/// directly (the reused-buffer requirement), so until ConvInteger lands
/// this has no caller outside its own unit tests below -- hence the
/// explicit `allow` rather than a false "unused" signal.
#[allow(dead_code)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn im2col<T: Copy>(
    x: &[T],
    channels: usize,
    in_dims: &[usize],
    kernel: &[usize],
    pad_head: &[i64],
    strides: &[usize],
    dilations: &[usize],
    out_dims: &[usize],
    pad_value: T,
) -> Vec<T> {
    let mut dst = Vec::new();
    im2col_into(
        &mut dst, x, channels, in_dims, kernel, pad_head, strides, dilations, out_dims, pad_value,
    );
    dst
}

/// Scatter-adds `col` (shape `[channels * kernel_size, free_spatial]`,
/// `sgemm`'s weight-term output) into `dst` (zeroed first, shape
/// `[channels, out_dims...]`) -- the transpose of `im2col`, used by
/// `ConvTranspose` (ORT's `Col2imNd`, generalized to N-d directly here
/// instead of its fast/slow-path split; see the module `ponytail` note).
/// `free_dims` is the Gemm's own free spatial dims (X's spatial shape, the
/// forward-conv input this inverts); `out_dims` is the image scattered
/// into (Y's spatial shape). Unlike `im2col_into`, this can't be a plain
/// push: multiple `(channel, kernel-position)` rows can scatter into the
/// *same* `dst` index (that's the "add" in scatter-add), so `dst` has to
/// be addressable by index, zeroed up front once rather than per-element.
#[allow(clippy::too_many_arguments)]
pub(super) fn col2im_into(
    dst: &mut [f32],
    col: &[f32],
    channels: usize,
    out_dims: &[usize],
    kernel: &[usize],
    pad_head: &[i64],
    strides: &[usize],
    dilations: &[usize],
    free_dims: &[usize],
) {
    dst.fill(0.0);
    let rank = out_dims.len();
    let kernel_size: usize = kernel.iter().product();
    let out_spatial: usize = out_dims.iter().product();
    let free_spatial: usize = free_dims.iter().product();

    let mut k_pos = vec![0usize; rank];
    let mut f_pos = vec![0usize; rank];
    let mut scratch = vec![0usize; rank];

    for c in 0..channels {
        let img_c = &mut dst[c * out_spatial..(c + 1) * out_spatial];
        k_pos.fill(0);
        for k in 0..kernel_size {
            if k > 0 {
                odometer_step(&mut k_pos, kernel);
            }
            let row = &col
                [(c * kernel_size + k) * free_spatial..(c * kernel_size + k + 1) * free_spatial];
            f_pos.fill(0);
            for (f, &val) in row.iter().enumerate() {
                if f > 0 {
                    odometer_step(&mut f_pos, free_dims);
                }
                if let Some(idx) = window_step(
                    &f_pos,
                    &k_pos,
                    strides,
                    dilations,
                    pad_head,
                    out_dims,
                    &mut scratch,
                ) {
                    img_c[idx] += val;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::im2col;
    use crate::ops::conv::geometry::row_major_flat;

    /// A 1-channel 3x3 input, kernel 2x2, stride 1, no padding: the column
    /// matrix is `[kernel_size=4, out_spatial=4]`, each row the input
    /// shifted by its kernel offset -- checked directly against a hand
    /// transcription, independent of `Conv`'s own (buffer-reusing)
    /// `im2col_into` path.
    #[test]
    fn im2col_gathers_sliding_windows() {
        let x = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // [3,3]
        let col = im2col(
            &x,
            1,
            &[3, 3],
            &[2, 2],
            &[0, 0],
            &[1, 1],
            &[1, 1],
            &[2, 2],
            -1.0,
        );
        // row k=(0,0): top-left of every 2x2 window -> x[0,0..2), x[1,0..2)
        assert_eq!(
            col,
            vec![
                0.0, 1.0, 3.0, 4.0, // k=(0,0)
                1.0, 2.0, 4.0, 5.0, // k=(0,1)
                3.0, 4.0, 6.0, 7.0, // k=(1,0)
                4.0, 5.0, 7.0, 8.0, // k=(1,1)
            ]
        );
    }

    /// Padding is filled with `pad_value`, not zero unconditionally --
    /// ConvInteger relies on this to pass its own zero point.
    #[test]
    fn im2col_fills_padding_with_pad_value() {
        let x = [5.0f32]; // [1,1]
        let col = im2col(
            &x,
            1,
            &[1, 1],
            &[2, 2],
            &[0, 0],
            &[1, 1],
            &[1, 1],
            &[1, 1],
            -7.0,
        );
        // Single output position, kernel (0,0) hits the real pixel; the
        // other 3 kernel positions fall outside the 1x1 input.
        assert_eq!(col, vec![5.0, -7.0, -7.0, -7.0]);
    }

    /// A negative `pad_head` (Conv's `auto_pad` SAME edge case) shifts the
    /// window right by `|pad_head|` instead of being clamped to zero or
    /// rejected -- `window_step`'s whole reason for taking `pad_head`
    /// signed.
    #[test]
    fn im2col_honors_negative_pad_head() {
        let x = [0.0f32, 1.0, 2.0, 3.0, 4.0]; // [1,5]
        let col = im2col(&x, 1, &[5], &[1], &[-1], &[2], &[1], &[2], -9.0);
        // k=(0,): idx = o*2 - (-1) = o*2 + 1 -> o=0 -> x[1]=1, o=1 -> x[3]=3.
        assert_eq!(col, vec![1.0, 3.0]);
    }

    /// `window_step`'s row-major decoding of `pos` matches `row_major_flat`
    /// directly (the odometer's digit order), independent of im2col.
    #[test]
    fn odometer_step_matches_row_major_order() {
        let dims = [2usize, 3];
        let mut pos = vec![0usize; 2];
        let mut seen = Vec::new();
        for i in 0..6 {
            if i > 0 {
                super::odometer_step(&mut pos, &dims);
            }
            seen.push(row_major_flat(&pos, &dims));
        }
        assert_eq!(seen, vec![0, 1, 2, 3, 4, 5]);
    }
}
