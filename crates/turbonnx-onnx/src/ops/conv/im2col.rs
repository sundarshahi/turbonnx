// Ported from onnxruntime v1.32.0 onnxruntime/core/util/math.h,
// onnxruntime/core/util/math_cpu.cc. Copyright (c) Microsoft Corporation.
// Licensed under the MIT License.

//! `im2col`/`col2im`, and the N-d window-walk helpers they share with
//! MaxPool/AveragePool's direct loops.
//!
//! `im2col` is `pub(crate)` and fallible; ConvInteger calls it with its
//! input zero point as `pad_value`. Its
//! `pad_head` is the head pad per spatial dim only (length = rank):
//! that's all a gather needs to locate the input relative to the
//! (already-computed) output grid, matching `math::Im2col`'s own N-d
//! generic overload in `math_cpu.cc`, which likewise only ever reads
//! `pad[d]` (never the tail half) despite being handed the full
//! `ConvPadVector`. It is signed (`&[i64]`) because Conv's `auto_pad`
//! SAME_UPPER/SAME_LOWER can compute a genuinely negative head pad (see
//! geometry.rs's `conv_compute_pad` doc) that must reach this gather as a
//! literal negative offset, not be clamped to zero -- and ConvInteger
//! shares the same `ConvAttributes`/`ComputePad` path, so it can produce
//! one too.
//!
//! ponytail: this is a gather/scatter double loop over `(channel * kernel
//! position, output position)`, not ORT's contiguous-run-copy fast path
//! -- it still costs one bounds check per *outer* (non-innermost) axis
//! combination, where ORT's fast path recognizes whole runs as padding or
//! real data up front. `window_step`/`odometer_step` remove the
//! allocation cost (no `Vec` per element); `inner_dim_range` removes the
//! per-element branch along the innermost axis (the one most elements
//! live on), by computing its single contiguous in-bounds `[lo, hi)`
//! range once per (channel, kernel-position, outer-axes) row and walking
//! it as a pad-fill plus a strided copy. Ranks 1 and 2 (every 1-D and 2-D
//! conv) go further in `cols_plane`: the innermost range once per kernel
//! column, the input row once per output row, no `window_step`. Rank 3 and
//! up keep the N-d walk; a direct/NCHWc MLAS-style conv port is the next
//! step up, if profiling ever calls for it.

use std::any::TypeId;
use std::mem::MaybeUninit;
use std::ops::Range;

use rayon::prelude::*;

use crate::ops::odometer_step;

/// The gather/scatter window-walk core used by im2col and col2im: writes
/// the (dilated, strided, padded) coordinate for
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
        let coord = axis_coord(o_pos[d], strides[d], k_pos[d], dilations[d], pad_head[d]);
        if coord < 0 || coord as usize >= dims[d] {
            return None;
        }
        let c2 = coord as usize;
        pos[d] = c2;
        // Bounded: `idx < product(dims[..=d])`, a prefix of a product
        // every caller already took with `checked_product`.
        idx = idx * dims[d] + c2;
    }
    Some(idx)
}

/// `o*stride + k*dilation - pad_head` as `i64`, saturating instead of
/// overflowing. `o`/`k` are bounded by a real, allocated output/kernel
/// dimension, but `stride`/`dilation` come straight from a model attribute
/// and can be as large as `i64::MAX`, so the product can
/// overflow `usize` before the cast to `i64` ever runs. Saturating is safe
/// here: a coordinate this far outside the input is already out of range
/// by any realistic `dims[d]`, so clamping it to `i64::MAX`/`i64::MIN`
/// still trips the caller's own out-of-bounds check.
pub(super) fn axis_coord(o: usize, stride: usize, k: usize, dilation: usize, pad_head: i64) -> i64 {
    let o_term = i64::try_from(o.saturating_mul(stride)).unwrap_or(i64::MAX);
    let k_term = i64::try_from(k.saturating_mul(dilation)).unwrap_or(i64::MAX);
    o_term.saturating_add(k_term).saturating_sub(pad_head)
}

/// Ceiling division for a signed numerator over a positive denominator,
/// treating any non-positive numerator as `0` -- the two call shapes
/// `inner_dim_range` needs (`ceil(-base/step)` and `ceil((limit-base)/step)`)
/// both want "no earlier than index 0" when the raw quotient would be
/// non-positive. Written as `(a - 1) / b + 1` rather than the more common
/// `(a + b - 1) / b` because `a + b` can overflow `i64` even when `a`
/// itself is small, whenever `b` (the stride or dilation) is near
/// `i64::MAX`; `a - 1` can't underflow (`a > 0` here) and the quotient is
/// at most `a - 1`, so the final `+ 1` can't overflow either.
fn div_ceil_i64(a: i64, b: i64) -> i64 {
    if a <= 0 { 0 } else { (a - 1) / b + 1 }
}

/// For a linear sequence `coord(i) = i*step + base` (`i` in `[0, n)`,
/// `step > 0`, and `n`, `step`, `limit` all `<= i64::MAX`), returns the
/// single contiguous `[lo, hi)` subrange of `i` where `coord` falls inside
/// `[0, limit)`. Every `i` in the range has `i*step < i64::MAX` and `0 <=
/// i*step + base < limit`, so callers compute `coord` unchecked.
/// `step > 0` makes `coord` strictly increasing in `i`, so the two
/// inequalities `coord >= 0` and `coord < limit` each cut `i` at one
/// point -- the valid set is always
/// one contiguous range, never a scattered one, which is what lets a
/// caller replace a per-`i` bounds check with a single pad-fill plus a
/// single strided copy.
///
/// Shared by every window walk in this module that has one axis varying
/// against a fixed base: im2col/col2im step the innermost *output*
/// position (`step` = stride, `base` = `k*dilation - pad_head`) and the
/// pool walk steps the *kernel* position on every axis (`step` =
/// dilation, `base` = `o*stride - pad_head`) -- same question, which
/// samples of a stepped sequence land inside a window, asked with the
/// two roles swapped.
pub(super) fn inner_dim_range(n: usize, step: usize, base: i64, limit: usize) -> (usize, usize) {
    // `base` can be `i64::MIN` (saturated by `axis_coord`'s callers), so
    // negating or subtracting it directly could overflow; `checked_neg`/
    // `saturating_sub` turn that into "no valid position" instead of a
    // panic or a wrapped value.
    let lo = if base >= 0 {
        0
    } else {
        div_ceil_i64(base.checked_neg().unwrap_or(i64::MAX), step as i64)
    };
    let hi = div_ceil_i64((limit as i64).saturating_sub(base), step as i64);
    let lo = lo.clamp(0, n as i64) as usize;
    let hi = hi.clamp(lo as i64, n as i64) as usize;
    (lo, hi)
}

/// Fills `dst` (cleared first, then pushed to length `channels *
/// kernel_size * out_spatial`, row-major `[channel, kernel-position,
/// output-position]` -- the layout `sgemm`'s `B` operand needs against
/// `W` reshaped `[M/group, kernel_dim]`) with padding fallback. For a
/// fixed `(channel, kernel-position, outer-axes)` row, the innermost
/// output axis's in-bounds range is computed once via `inner_dim_range`
/// and walked as a pad-fill plus a strided copy, instead of one
/// `window_step` call per element. Pushing (rather than pre-filling then
/// overwriting a `&mut [T]`) means no element is written twice; `dst`'s
/// capacity is reused across calls when the caller keeps the same `Vec`
/// alive across groups/batches (Conv's own usage), so this still
/// allocates at most once per `conv()` call, not once per group.
///
/// `x` must be at least `channels * in_dims.iter().product()` elements --
/// every caller here (and every caller in this file) is handed slices
/// sliced out of an already shape-validated tensor, so this is the one
/// invariant-violation panic this function is allowed, mirroring
/// `sgemm`'s own `assert!` for the same reason (a malformed *model* can
/// never trigger it; only a future caller bug could). The public
/// `im2col` wrapper below checks this itself and returns `Err` instead.
#[allow(clippy::too_many_arguments)]
pub(super) fn im2col_into<T: Copy + Send + Sync + 'static>(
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
    // Bounded: every caller has already taken `checked_product` of
    // `kernel` and `out_dims`, and `channels * kernel_size * out_spatial`
    // (the column matrix it sizes, or Conv's `col_len`).
    let kernel_size: usize = kernel.iter().product();
    let row_len: usize = out_dims.iter().product();
    let total = channels * kernel_size * row_len;
    // A buffer already `total` long (Conv's, reused across groups) is
    // written in place; every element is overwritten below.
    dst.truncate(total);
    dst.resize(total, pad_value);
    // SAFETY: `MaybeUninit<T>` has `T`'s layout, and `im2col_cols` only
    // writes initialised values, so `dst` stays initialised.
    let dst = unsafe {
        std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast::<MaybeUninit<T>>(), dst.len())
    };
    im2col_cols(
        dst,
        x,
        channels,
        in_dims,
        kernel,
        pad_head,
        strides,
        dilations,
        out_dims,
        pad_value,
        0..row_len,
        true,
    );
}

/// The columns `cols` (output positions, row-major over `out_dims`) of
/// `im2col_into`'s matrix, every row, into `dst`: row-major `[channels *
/// kernel_size, cols.len()]`, the same values `im2col_into` puts in those
/// columns. Conv fills one column tile at a time this way, so its scratch
/// is bounded by the tile, not by the image. `threaded` lets a large matrix
/// run its rows as rayon tasks (each row is written whole by one task, so
/// the values never depend on it).
///
/// `dst` must be exactly `channels * kernel_size * cols.len()` long and
/// `cols` inside `0..product(out_dims)`; `x` as for `im2col_into`. Callers
/// size all three from the same checked products, so the asserts guard an
/// internal invariant.
///
/// Every element of `dst` is written (or the call panics): each row is cut
/// into segments that cover it, and each segment into a head pad, an
/// in-bounds middle written element by element from `x` (indexing, so a
/// short `x` panics rather than skipping one) and a tail pad. So `dst` may
/// be uninitialised, and is initialised on return.
///
/// Ranks 1 and 2 take `cols_plane`, whose bounds come once per kernel
/// column and once per output row; higher ranks take the N-d walk
/// `cols_nd`. Both write the same values.
#[allow(clippy::too_many_arguments)]
pub(super) fn im2col_cols<T: Copy + Send + Sync + 'static>(
    dst: &mut [MaybeUninit<T>],
    x: &[T],
    channels: usize,
    in_dims: &[usize],
    kernel: &[usize],
    pad_head: &[i64],
    strides: &[usize],
    dilations: &[usize],
    out_dims: &[usize],
    pad_value: T,
    cols: Range<usize>,
    threaded: bool,
) {
    // Bounded: as in `im2col_into`.
    let kernel_size: usize = kernel.iter().product();
    let in_spatial: usize = in_dims.iter().product();
    let out_spatial: usize = out_dims.iter().product();
    assert!(
        x.len() >= channels * in_spatial,
        "im2col_cols: x is shorter than channels * product(in_dims)"
    );
    assert!(
        cols.end <= out_spatial && dst.len() == channels * kernel_size * cols.len(),
        "im2col_cols: dst or cols do not match the column matrix"
    );
    if dst.is_empty() {
        return;
    }
    match Plane::new(in_dims, kernel, pad_head, strides, dilations, out_dims) {
        Some(p) => cols_plane(dst, x, &p, pad_value, cols, threaded),
        None => cols_nd(
            dst, x, in_dims, kernel, pad_head, strides, dilations, out_dims, pad_value, cols,
            threaded,
        ),
    }
}

/// The bounds of a rank-1 or rank-2 column build (rank 1 as height 1),
/// with no element type in them, so any column builder can use them: per
/// kernel column, the output columns that read inside an input row
/// (`x_range`), and per output row and kernel row, the input row (`iy`).
#[derive(Clone, Copy, Debug)]
pub(super) struct Plane {
    pub(super) in_h: usize,
    pub(super) in_w: usize,
    pub(super) out_w: usize,
    pub(super) kh: usize,
    pub(super) kw: usize,
    /// `[y, x]`.
    stride: [usize; 2],
    dilation: [usize; 2],
    pad_head: [i64; 2],
}

impl Plane {
    /// The plane of a rank-1 or rank-2 geometry; `None` for any other rank.
    /// The slices are as `im2col_cols` takes them.
    pub(super) fn new(
        in_dims: &[usize],
        kernel: &[usize],
        pad_head: &[i64],
        strides: &[usize],
        dilations: &[usize],
        out_dims: &[usize],
    ) -> Option<Plane> {
        let (y, x) = match in_dims.len() {
            1 => (None, 0),
            2 => (Some(0), 1),
            _ => return None,
        };
        let at = |v: &[usize]| y.map_or(1, |d| v[d]);
        Some(Plane {
            in_h: at(in_dims),
            in_w: in_dims[x],
            out_w: out_dims[x],
            kh: at(kernel),
            kw: kernel[x],
            stride: [at(strides), strides[x]],
            dilation: [at(dilations), dilations[x]],
            pad_head: [y.map_or(0, |d| pad_head[d]), pad_head[x]],
        })
    }

    /// `(lo, hi, first)`: at kernel column `kx`, output columns `[lo, hi)`
    /// read inside an input row, output column `lo + i` at input column
    /// `first + i * stride`; the rest are padding. `first` is 0 when the
    /// range is empty.
    pub(super) fn x_range(&self, kx: usize) -> (usize, usize, usize) {
        let base = axis_coord(0, 0, kx, self.dilation[1], self.pad_head[1]);
        let (lo, hi) = inner_dim_range(self.out_w, self.stride[1], base, self.in_w);
        // Bounded per `inner_dim_range`'s contract (`lo` is in the range).
        let first = if lo < hi {
            (base + (lo * self.stride[1]) as i64) as usize
        } else {
            0
        };
        (lo, hi, first)
    }

    /// The input row output row `oy` reads at kernel row `ky`; `None` when
    /// it is padding.
    pub(super) fn iy(&self, oy: usize, ky: usize) -> Option<usize> {
        let y = axis_coord(oy, self.stride[0], ky, self.dilation[0], self.pad_head[0]);
        (0..self.in_h as i64).contains(&y).then_some(y as usize)
    }
}

/// `im2col_cols` for ranks 1 and 2. Row `(channel, ky, kx)` is, per output
/// row of the tile, one pad fill when `iy` is padding, else a pad fill, a
/// copy of `x_range(kx)` clipped to the tile, and a pad fill.
fn cols_plane<T: Copy + Send + Sync + 'static>(
    dst: &mut [MaybeUninit<T>],
    x: &[T],
    p: &Plane,
    pad_value: T,
    cols: Range<usize>,
    threaded: bool,
) {
    let kernel_size = p.kh * p.kw;
    let in_spatial = p.in_h * p.in_w;
    let x_ranges: Vec<_> = (0..p.kw).map(|kx| p.x_range(kx)).collect();
    let pad = MaybeUninit::new(pad_value);
    let fill_row = |r: usize, dst: &mut [MaybeUninit<T>], _: &mut ()| {
        let (c, k) = (r / kernel_size, r % kernel_size);
        let (ky, kx) = (k / p.kw, k % p.kw);
        let (lo, hi, first) = x_ranges[kx];
        let x_c = &x[c * in_spatial..(c + 1) * in_spatial];
        let (mut oy, mut a, mut rest) = (cols.start / p.out_w, cols.start % p.out_w, dst);
        while !rest.is_empty() {
            let n = (p.out_w - a).min(rest.len());
            let (seg, tail) = std::mem::take(&mut rest).split_at_mut(n);
            match p.iy(oy, ky) {
                Some(iy) => {
                    // This segment is output columns `[a, a + n)`.
                    let (s_lo, s_hi) = (lo.clamp(a, a + n), hi.clamp(a, a + n));
                    // Most segments have no padding: no empty fill calls.
                    if s_lo > a {
                        seg[..s_lo - a].fill(pad);
                    }
                    if s_hi < a + n {
                        seg[s_hi - a..].fill(pad);
                    }
                    let mid = &mut seg[s_lo - a..s_hi - a];
                    if !mid.is_empty() {
                        let src = &x_c[iy * p.in_w + first + (s_lo - lo) * p.stride[1]..];
                        copy_strided(mid, src, p.stride[1]);
                    }
                }
                None => seg.fill(pad),
            }
            (oy, a, rest) = (oy + 1, 0, tail);
        }
    };
    for_rows(dst, cols.len(), threaded, || (), fill_row);
}

/// `dst[i] = src[i * stride]`: a plain copy at stride 1, the vector gather
/// at stride 2 for f32, a strided loop otherwise.
fn copy_strided<T: Copy + 'static>(dst: &mut [MaybeUninit<T>], src: &[T], stride: usize) {
    if stride == 1 {
        let src = &src[..dst.len()];
        for (d, &v) in dst.iter_mut().zip(src) {
            d.write(v);
        }
    } else if stride == 2 && TypeId::of::<T>() == TypeId::of::<f32>() {
        // SAFETY: `T` is `f32`, so each cast keeps its slice's type and length.
        let (src, dst) = unsafe {
            (
                std::slice::from_raw_parts(src.as_ptr().cast::<f32>(), src.len()),
                std::slice::from_raw_parts_mut(dst.as_mut_ptr().cast(), dst.len()),
            )
        };
        turbonnx_cpu::gather_stride2_f32(src, dst);
    } else {
        for (i, d) in dst.iter_mut().enumerate() {
            d.write(src[i * stride]);
        }
    }
}

/// Fills each `width`-long row of `dst` with `fill(row index, row,
/// scratch)`, as rayon tasks when `threaded` and the matrix is large
/// enough (each row whole on one task, so the values never depend on it).
fn for_rows<T: Send, S>(
    dst: &mut [MaybeUninit<T>],
    width: usize,
    threaded: bool,
    scratch: impl Fn() -> S + Sync + Send,
    fill: impl Fn(usize, &mut [MaybeUninit<T>], &mut S) + Sync + Send,
) {
    // A copy: memory speed.
    let rows = dst.len() / width.max(1);
    let parts = if threaded {
        turbonnx_cpu::par::parts(
            dst.len().saturating_mul(4),
            turbonnx_cpu::par::Work::Bytes,
            rows,
        )
    } else {
        1
    };
    if parts > 1 {
        dst.par_chunks_mut(width)
            .with_min_len(rows.div_ceil(parts))
            .enumerate()
            .for_each_init(scratch, |s, (r, row)| fill(r, row, s));
    } else {
        let mut s = scratch();
        for (r, row) in dst.chunks_exact_mut(width).enumerate() {
            fill(r, row, &mut s);
        }
    }
}

/// `im2col_cols` for any rank (`dst` not empty, sizes checked): the N-d
/// walk, one `window_step` over the outer axes per output row.
#[allow(clippy::too_many_arguments)]
fn cols_nd<T: Copy + Send + Sync>(
    dst: &mut [MaybeUninit<T>],
    x: &[T],
    in_dims: &[usize],
    kernel: &[usize],
    pad_head: &[i64],
    strides: &[usize],
    dilations: &[usize],
    out_dims: &[usize],
    pad_value: T,
    cols: Range<usize>,
    threaded: bool,
) {
    let rank = in_dims.len();
    let last = rank - 1;
    let kernel_size: usize = kernel.iter().product();
    let in_spatial: usize = in_dims.iter().product();
    let out_last = out_dims[last];

    // Row `r` is channel `r / kernel_size` at kernel position `r %
    // kernel_size` (row-major over `kernel`): one row per call, so the rows
    // can be filled in any order, on any thread, with the same values.
    let pad = MaybeUninit::new(pad_value);
    let fill_row =
        |r: usize, dst: &mut [MaybeUninit<T>], (k_pos, o_outer, scratch): &mut RowScratch| {
            let (c, mut k) = (r / kernel_size, r % kernel_size);
            for d in (0..rank).rev() {
                k_pos[d] = k % kernel[d];
                k /= kernel[d];
            }
            let x_c = &x[c * in_spatial..(c + 1) * in_spatial];
            let base = axis_coord(0, 0, k_pos[last], dilations[last], pad_head[last]);
            let (lo, hi) = inner_dim_range(out_last, strides[last], base, in_dims[last]);
            // The outer-axes position of the first column.
            let mut outer = cols.start / out_last;
            for d in (0..last).rev() {
                o_outer[d] = outer % out_dims[d];
                outer /= out_dims[d];
            }
            // Walk the columns one output row (innermost axis) segment at a time.
            let (mut j, mut rest) = (cols.start, dst);
            while !rest.is_empty() {
                if j != cols.start {
                    odometer_step(o_outer, &out_dims[..last]);
                }
                let a = j % out_last;
                let n = (out_last - a).min(rest.len());
                let (seg, tail) = std::mem::take(&mut rest).split_at_mut(n);
                let outer_idx = window_step(
                    o_outer,
                    &k_pos[..last],
                    &strides[..last],
                    &dilations[..last],
                    &pad_head[..last],
                    &in_dims[..last],
                    scratch,
                );
                // This segment is innermost positions `[a, a + n)`; the in-bounds
                // ones are `[lo, hi)` clipped to it.
                let (s_lo, s_hi) = (lo.clamp(a, a + n), hi.clamp(a, a + n));
                seg[..s_lo - a].fill(pad);
                seg[s_hi - a..].fill(pad);
                let mid = &mut seg[s_lo - a..s_hi - a];
                match outer_idx {
                    // Bounded: `outer_base < product(in_dims[..last])`; every
                    // coordinate per `inner_dim_range`'s contract, the first
                    // `base + s_lo * stride`, each next `stride` further on.
                    Some(outer_base) if s_lo < s_hi => {
                        let row = &x_c[outer_base * in_dims[last]..];
                        let first = (base + (s_lo * strides[last]) as i64) as usize;
                        if strides[last] == 1 {
                            let src = &row[first..first + mid.len()];
                            for (d, &v) in mid.iter_mut().zip(src) {
                                d.write(v);
                            }
                        } else {
                            let src = &row[first..];
                            for (i, d) in mid.iter_mut().enumerate() {
                                d.write(src[i * strides[last]]);
                            }
                        }
                    }
                    _ => mid.fill(pad),
                }
                j += n;
                rest = tail;
            }
        };
    let scratch = || (vec![0usize; rank], vec![0usize; last], vec![0usize; last]);
    for_rows(dst, cols.len(), threaded, scratch, fill_row);
}

/// One row's kernel position, outer output position and `window_step`
/// scratch.
type RowScratch = (Vec<usize>, Vec<usize>, Vec<usize>);

/// Scatter-adds `col` (shape `[channels * kernel_size, free_spatial]`,
/// `sgemm`'s weight-term output) into `dst` (zeros, from the caller, shape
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
    let rank = out_dims.len();
    let last = rank - 1;
    // Bounded: ConvTranspose has already taken `checked_product` of
    // `kernel`, `out_dims` and `free_dims` (so of every prefix too), and
    // every offset below stays inside `dst`/`col`, buffers it sized with
    // `checked_product` (`channels * out_spatial` and `channels *
    // kernel_size * free_spatial`).
    let kernel_size: usize = kernel.iter().product();
    let out_spatial: usize = out_dims.iter().product();
    let free_spatial: usize = free_dims.iter().product();
    let free_outer: usize = free_dims[..last].iter().product();

    let mut k_pos = vec![0usize; rank];
    let mut f_outer = vec![0usize; last];
    let mut scratch = vec![0usize; last];

    for c in 0..channels {
        let img_c = &mut dst[c * out_spatial..(c + 1) * out_spatial];
        k_pos.fill(0);
        for k in 0..kernel_size {
            if k > 0 {
                odometer_step(&mut k_pos, kernel);
            }
            let row = &col
                [(c * kernel_size + k) * free_spatial..(c * kernel_size + k + 1) * free_spatial];

            let base = axis_coord(0, 0, k_pos[last], dilations[last], pad_head[last]);
            let (lo, hi) = inner_dim_range(free_dims[last], strides[last], base, out_dims[last]);

            f_outer.fill(0);
            for outer in 0..free_outer {
                if outer > 0 {
                    odometer_step(&mut f_outer, &free_dims[..last]);
                }
                let Some(outer_base) = window_step(
                    &f_outer,
                    &k_pos[..last],
                    &strides[..last],
                    &dilations[..last],
                    &pad_head[..last],
                    &out_dims[..last],
                    &mut scratch,
                ) else {
                    continue;
                };
                let img_row = &mut img_c[outer_base * out_dims[last]..];
                let row_base = outer * free_dims[last];
                for f in lo..hi {
                    // Bounded per `inner_dim_range`'s contract.
                    let coord = (base + (f * strides[last]) as i64) as usize;
                    img_row[coord] += row[row_base + f];
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::mem::MaybeUninit;

    use super::{
        Plane, axis_coord, cols_nd, cols_plane, im2col_cols, im2col_into, inner_dim_range,
        window_step,
    };
    use crate::error::{Result, TurbonnxError};
    use crate::ops::odometer_step;
    use crate::ops::{checked_product, shape_overflow, try_reserved_vec};

    /// N-d im2col: gathers `x` (`[channels, in_dims...]`) into the column
    /// matrix `sgemm` multiplies against the reshaped weights, filling any
    /// position that falls outside `x` with `pad_value`. See the module doc
    /// for `pad_head`'s convention and why `im2col_into` does the real work.
    /// `Conv` and `ConvInteger` call `im2col_into` directly to reuse one buffer
    /// across groups; this checked form serves the tests.
    #[allow(clippy::too_many_arguments)]
    fn im2col<T: Copy + Send + Sync + 'static>(
        x: &[T],
        channels: usize,
        in_dims: &[usize],
        kernel: &[usize],
        pad_head: &[i64],
        strides: &[usize],
        dilations: &[usize],
        out_dims: &[usize],
        pad_value: T,
    ) -> Result<Vec<T>> {
        // `im2col_into` computes `rank - 1` unconditionally and indexes every
        // other slice by rank; an empty `in_dims` (rank 0) would underflow
        // that subtraction, and a length mismatch between the dim/kernel
        // slices would index out of bounds. Reject both up front instead.
        let rank = in_dims.len();
        if rank == 0
            || kernel.len() != rank
            || pad_head.len() != rank
            || strides.len() != rank
            || dilations.len() != rank
            || out_dims.len() != rank
        {
            return Err(TurbonnxError::Shape(format!(
                "im2col: in_dims/kernel/pad_head/strides/dilations/out_dims must all share one \
                 non-zero rank, got in_dims rank {rank}, kernel rank {}, out_dims rank {}",
                kernel.len(),
                out_dims.len()
            )));
        }
        // `inner_dim_range` divides by each stride/dilation and does its
        // math in `i64`: a zero stride/dilation would divide by zero, and an
        // output dim past `i64::MAX` would make its clamp panic.
        let fits = |v: &usize| *v <= i64::MAX as usize;
        if strides.iter().chain(dilations).any(|&v| v == 0)
            || !strides
                .iter()
                .chain(dilations)
                .chain(in_dims)
                .chain(out_dims)
                .all(fits)
        {
            return Err(TurbonnxError::Shape(format!(
                "im2col: strides and dilations must be in 1..=i64::MAX and in_dims/out_dims at \
                 most i64::MAX, got strides {strides:?}, dilations {dilations:?}, in_dims \
                 {in_dims:?}, out_dims {out_dims:?}"
            )));
        }
        let in_spatial = checked_product("im2col", in_dims)?;
        let needed = channels
            .checked_mul(in_spatial)
            .ok_or_else(|| shape_overflow("im2col"))?;
        if x.len() < needed {
            return Err(TurbonnxError::Shape(format!(
                "im2col: x has {} elements, need at least channels * product(in_dims) = {needed}",
                x.len()
            )));
        }
        let kernel_size = checked_product("im2col", kernel)?;
        let out_spatial = checked_product("im2col", out_dims)?;
        let len = checked_product("im2col", &[channels, kernel_size, out_spatial])?;

        let mut dst = try_reserved_vec("im2col", len)?;
        im2col_into(
            &mut dst, x, channels, in_dims, kernel, pad_head, strides, dilations, out_dims,
            pad_value,
        );
        Ok(dst)
    }

    /// `im2col_into` at 2015828: one element pushed at a time.
    #[allow(clippy::too_many_arguments)]
    fn im2col_previous(
        x: &[f32],
        channels: usize,
        in_dims: &[usize],
        kernel: &[usize],
        pad_head: &[i64],
        strides: &[usize],
        dilations: &[usize],
        out_dims: &[usize],
        pad_value: f32,
    ) -> Vec<f32> {
        let rank = in_dims.len();
        let last = rank - 1;
        let kernel_size: usize = kernel.iter().product();
        let in_spatial: usize = in_dims.iter().product();
        let out_outer: usize = out_dims[..last].iter().product();
        let mut dst = Vec::new();
        let mut k_pos = vec![0usize; rank];
        let mut o_outer = vec![0usize; last];
        let mut scratch = vec![0usize; last];
        for c in 0..channels {
            let x_c = &x[c * in_spatial..(c + 1) * in_spatial];
            k_pos.fill(0);
            for k in 0..kernel_size {
                if k > 0 {
                    odometer_step(&mut k_pos, kernel);
                }
                let base = axis_coord(0, 0, k_pos[last], dilations[last], pad_head[last]);
                let (lo, hi) = inner_dim_range(out_dims[last], strides[last], base, in_dims[last]);
                o_outer.fill(0);
                for outer in 0..out_outer {
                    if outer > 0 {
                        odometer_step(&mut o_outer, &out_dims[..last]);
                    }
                    let outer_idx = window_step(
                        &o_outer,
                        &k_pos[..last],
                        &strides[..last],
                        &dilations[..last],
                        &pad_head[..last],
                        &in_dims[..last],
                        &mut scratch,
                    );
                    dst.extend(std::iter::repeat_n(pad_value, lo));
                    match outer_idx {
                        Some(outer_base) => {
                            let row = &x_c[outer_base * in_dims[last]..];
                            for o in lo..hi {
                                dst.push(row[(base + (o * strides[last]) as i64) as usize]);
                            }
                        }
                        None => dst.extend(std::iter::repeat_n(pad_value, hi - lo)),
                    }
                    dst.extend(std::iter::repeat_n(pad_value, out_dims[last] - hi));
                }
            }
        }
        dst
    }

    /// The row-at-a-time, threaded `im2col_into` gives the previous
    /// element-at-a-time values, 1-D to 3-D, with strides, dilations and
    /// positive, zero and negative head pads, small and above the threading
    /// threshold, on 1 and 8 threads, into a fresh buffer and into a reused
    /// longer one; and `im2col_cols` by column tiles of 1, 3 and 7 (starting
    /// mid-row), writing every element of a buffer that holds a sentinel.
    #[test]
    fn im2col_matches_previous() {
        type Case = (
            usize,
            Vec<usize>,
            Vec<usize>,
            Vec<i64>,
            Vec<usize>,
            Vec<usize>,
        );
        let cases: Vec<Case> = vec![
            (
                3,
                vec![9, 11],
                vec![3, 3],
                vec![1, 1],
                vec![1, 1],
                vec![1, 1],
            ),
            (
                2,
                vec![9, 11],
                vec![3, 3],
                vec![1, 2],
                vec![2, 2],
                vec![1, 1],
            ),
            (
                2,
                vec![10, 13],
                vec![2, 3],
                vec![0, 3],
                vec![1, 3],
                vec![2, 1],
            ),
            (
                2,
                vec![7, 8],
                vec![3, 2],
                vec![-1, 1],
                vec![1, 2],
                vec![1, 3],
            ),
            (4, vec![17], vec![5], vec![2], vec![2], vec![2]),
            (
                2,
                vec![4, 5, 6],
                vec![2, 3, 2],
                vec![1, 0, 1],
                vec![1, 2, 1],
                vec![1, 1, 2],
            ),
            (
                16,
                vec![40, 44],
                vec![3, 3],
                vec![1, 1],
                vec![1, 1],
                vec![1, 1],
            ),
            (
                8,
                vec![61, 67],
                vec![7, 1],
                vec![3, 0],
                vec![1, 1],
                vec![1, 1],
            ),
        ];
        let pool = |t| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(t)
                .build()
                .unwrap()
        };
        for (ch, in_dims, kernel, pad, strides, dil) in cases {
            let rank = in_dims.len();
            // The output size from the head pad on both sides, as Conv's
            // explicit `pads` gives it.
            let out_dims: Vec<usize> = (0..rank)
                .map(|d| {
                    let span = (kernel[d] - 1) * dil[d] + 1;
                    let padded = in_dims[d] as i64 + 2 * pad[d];
                    ((padded - span as i64) / strides[d] as i64 + 1).max(0) as usize
                })
                .collect();
            let n: usize = ch * in_dims.iter().product::<usize>();
            let x: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 3.0).collect();
            let args = (&in_dims[..], &kernel[..], &pad[..], &strides[..], &dil[..]);
            let want = im2col_previous(
                &x, ch, args.0, args.1, args.2, args.3, args.4, &out_dims, -7.5,
            );
            for threads in [1, 8] {
                for start_len in [0, want.len() + 5] {
                    let mut got = vec![9.0f32; start_len];
                    pool(threads).install(|| {
                        im2col_into(
                            &mut got, &x, ch, args.0, args.1, args.2, args.3, args.4, &out_dims,
                            -7.5,
                        )
                    });
                    assert!(
                        got.len() == want.len()
                            && got
                                .iter()
                                .zip(&want)
                                .all(|(a, b)| a.to_bits() == b.to_bits()),
                        "im2col {in_dims:?} k{kernel:?} pad{pad:?} s{strides:?} d{dil:?} at {threads} threads"
                    );
                }
            }
            let cols: usize = out_dims.iter().product();
            let rows = want.len() / cols.max(1);
            for w in [1, 3, 7] {
                for start in (0..cols).step_by(w) {
                    let r = start..(start + w).min(cols);
                    let mut got = vec![std::mem::MaybeUninit::new(9.0f32); rows * r.len()];
                    pool(8).install(|| {
                        im2col_cols(
                            &mut got,
                            &x,
                            ch,
                            args.0,
                            args.1,
                            args.2,
                            args.3,
                            args.4,
                            &out_dims,
                            -7.5,
                            r.clone(),
                            true,
                        )
                    });
                    for (i, v) in got.iter().enumerate() {
                        // SAFETY: initialised with the sentinel above.
                        let v = unsafe { v.assume_init() };
                        let want = want[(i / r.len()) * cols + r.start + i % r.len()];
                        assert_eq!(
                            v.to_bits(),
                            want.to_bits(),
                            "tile {r:?} of {in_dims:?} k{kernel:?}"
                        );
                    }
                }
            }
        }
    }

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
        )
        .unwrap();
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
        )
        .unwrap();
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
        let col = im2col(&x, 1, &[5], &[1], &[-1], &[2], &[1], &[2], -9.0).unwrap();
        // k=(0,): idx = o*2 - (-1) = o*2 + 1 -> o=0 -> x[1]=1, o=1 -> x[3]=3.
        assert_eq!(col, vec![1.0, 3.0]);
    }

    /// `inner_dim_range` must not overflow when `step` (stride/dilation)
    /// is near `i64::MAX`: the ceiling division is `(a - 1) / b + 1`, which
    /// never adds `b`, so the single valid position comes back as `[0, 1)`.
    #[test]
    fn inner_dim_range_handles_near_max_step() {
        assert_eq!(super::inner_dim_range(1, i64::MAX as usize, 0, 4), (0, 1));
    }

    /// Rank 0 (`in_dims` empty) must be a shape error, not an underflow
    /// on `rank - 1` inside `im2col_into`.
    #[test]
    fn im2col_rejects_rank_zero() {
        let x = [1.0f32];
        assert!(im2col(&x, 1, &[], &[], &[], &[], &[], &[], 0.0).is_err());
    }

    /// A zero stride or dilation must be a shape error, not a division
    /// by zero inside `inner_dim_range`.
    #[test]
    fn im2col_rejects_zero_stride_or_dilation() {
        let x = [1.0f32, 2.0, 3.0];
        let run = |strides: &[usize], dilations: &[usize]| {
            im2col(&x, 1, &[3], &[1], &[0], strides, dilations, &[3], 0.0)
        };
        assert!(matches!(run(&[0], &[1]), Err(TurbonnxError::Shape(_))));
        assert!(matches!(run(&[1], &[0]), Err(TurbonnxError::Shape(_))));
        assert_eq!(run(&[1], &[1]).unwrap(), vec![1.0, 2.0, 3.0]);
    }

    /// An output dim past `i64::MAX` (here next to a zero dim, so the
    /// element count is still 0) must be a shape error, not a panic in
    /// `inner_dim_range`'s clamp.
    #[test]
    fn im2col_rejects_out_dim_past_i64_max() {
        let x = [1.0f32];
        let r = im2col(
            &x,
            1,
            &[1, 1],
            &[1, 1],
            &[0, 0],
            &[1, 1],
            &[1, 1],
            &[0, usize::MAX],
            0.0,
        );
        assert!(matches!(r, Err(TurbonnxError::Shape(_))));
    }

    /// A seeded xorshift64 draw in `0..n`.
    fn draws(mut s: u64) -> impl FnMut(usize) -> usize {
        move |n| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % n as u64) as usize
        }
    }

    /// One rank-1/2 geometry: channels, then per axis the input size,
    /// kernel, head pad, stride and dilation, and the output size.
    type Geom = (
        usize,
        Vec<usize>,
        Vec<usize>,
        Vec<i64>,
        Vec<usize>,
        Vec<usize>,
        Vec<usize>,
    );

    /// The rank-1/2 path (`cols_plane`, and `im2col_cols`, which takes it)
    /// writes what the N-d walk `cols_nd` writes, element for element and
    /// every element (the buffers start with different sentinels): 2,000
    /// seeded geometries of rank 1 and 2 (channels 1-5, inputs 1-13,
    /// kernels 1-7, strides 1-3, dilations 1-2, head and tail pads 0-3 and
    /// negative head pads), whole column ranges, the first and last column
    /// and random cuts, threaded or not, as f32 (by bits, with NaN and -0 in
    /// the input and pad values 0, -0 and 1.5) and as u8 with a non-zero pad;
    /// plus RTMPose's 7x7 pad-3 head on 8x6 (384 channels, so it splits over
    /// threads) and STT's kernel-3 stride-2 1-D conv, at every range kind.
    #[test]
    fn im2col_rank12_matches_generic() {
        let mut r = draws(0x9e37_79b9_7f4a_7c15);
        let mut cases: Vec<Geom> = vec![
            (
                384,
                vec![8, 6],
                vec![7, 7],
                vec![3, 3],
                vec![1, 1],
                vec![1, 1],
                vec![8, 6],
            ),
            (8, vec![101], vec![3], vec![1], vec![2], vec![1], vec![51]),
        ];
        while cases.len() < 2002 {
            let rank = 1 + r(2);
            let (mut g, mut ok): (Geom, bool) = (
                (1 + r(5), vec![], vec![], vec![], vec![], vec![], vec![]),
                true,
            );
            for _ in 0..rank {
                let (n, k, s, d) = (1 + r(13), 1 + r(7), 1 + r(3), 1 + r(2));
                let head = if r(6) == 0 {
                    -1 - r(2) as i64
                } else {
                    r(4) as i64
                };
                let padded = n as i64 + head + r(4) as i64;
                let span = ((k - 1) * d + 1) as i64;
                ok &= padded >= span;
                g.1.push(n);
                g.2.push(k);
                g.3.push(head);
                g.4.push(s);
                g.5.push(d);
                g.6.push(((padded - span).max(0) / s as i64 + 1) as usize);
            }
            if ok {
                cases.push(g);
            }
        }
        for (i, g) in cases.iter().enumerate() {
            let cols: usize = g.6.iter().product();
            let kinds: Vec<usize> = if i < 2 { vec![0, 1, 2, 3] } else { vec![r(4)] };
            for kind in kinds {
                let range = match kind {
                    0 => 0..cols,
                    1 => 0..1,
                    2 => cols - 1..cols,
                    _ => {
                        let a = r(cols);
                        a..a + 1 + r(cols - a)
                    }
                };
                let threaded = r(2) == 0;
                let n = g.0 * g.1.iter().product::<usize>();
                if i < 2 || i % 2 == 0 {
                    let x: Vec<f32> = (0..n)
                        .map(|j| match j % 7 {
                            0 => f32::from_bits(0x7fc0_0000 + j as u32),
                            3 => -0.0,
                            _ => r(1000) as f32 * 0.25 - 125.0,
                        })
                        .collect();
                    let pad = [0.0, -0.0, 1.5][r(3)];
                    let s = [f32::from_bits(0x7f80_0001), f32::from_bits(0xffff_fffe)];
                    rank12_case(g, &x, pad, s, range.clone(), threaded, f32::to_bits);
                }
                if i < 2 || i % 2 == 1 {
                    let x: Vec<u8> = (0..n).map(|_| r(256) as u8).collect();
                    let pad = 1 + r(255) as u8;
                    rank12_case(g, &x, pad, [0xa5, 0x5a], range, threaded, u32::from);
                }
            }
        }
    }

    /// One case of `im2col_rank12_matches_generic`: `cols_nd` into a buffer
    /// of `sentinel[0]`, `cols_plane` and `im2col_cols` into buffers of
    /// `sentinel[1]`, compared by `key`.
    #[allow(clippy::too_many_arguments)]
    fn rank12_case<T: Copy + Send + Sync + 'static>(
        g: &Geom,
        x: &[T],
        pad: T,
        sentinel: [T; 2],
        cols: std::ops::Range<usize>,
        threaded: bool,
        key: fn(T) -> u32,
    ) {
        let (ch, in_dims, kernel, pad_head, strides, dils, out_dims) = g;
        let len = ch * kernel.iter().product::<usize>() * cols.len();
        let buf = |s| vec![MaybeUninit::new(s); len];
        let mut want = buf(sentinel[0]);
        cols_nd(
            &mut want,
            x,
            in_dims,
            kernel,
            pad_head,
            strides,
            dils,
            out_dims,
            pad,
            cols.clone(),
            threaded,
        );
        let p = Plane::new(in_dims, kernel, pad_head, strides, dils, out_dims).unwrap();
        let mut got = buf(sentinel[1]);
        cols_plane(&mut got, x, &p, pad, cols.clone(), threaded);
        let mut via = buf(sentinel[1]);
        im2col_cols(
            &mut via,
            x,
            *ch,
            in_dims,
            kernel,
            pad_head,
            strides,
            dils,
            out_dims,
            pad,
            cols.clone(),
            threaded,
        );
        for (i, ((w, g2), v)) in want.iter().zip(&got).zip(&via).enumerate() {
            // SAFETY: every buffer starts initialised with a sentinel.
            let (w, g2, v) = unsafe {
                (
                    key(w.assume_init()),
                    key(g2.assume_init()),
                    key(v.assume_init()),
                )
            };
            assert!(
                w == g2 && w == v,
                "element {i}: generic {w:#x}, plane {g2:#x}, im2col_cols {v:#x}; {g:?} cols \
                 {cols:?} threaded {threaded}"
            );
        }
    }
}
