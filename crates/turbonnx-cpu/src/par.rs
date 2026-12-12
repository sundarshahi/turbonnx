//! The one work floor every kernel split goes through (G-R7). A kernel says how much work a
//! call holds and of which kind, and `parts` says into how many parts to split it: one part
//! per whole floor of work (so one below twice the kind's floor), at most `PARTS_PER_THREAD`
//! per pool thread. Every split is over outputs, so the part count never changes a bit.

/// What a kernel counts its work in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Work {
    /// Multiply-adds (or window reads): GEMMs, convolutions, pools, matrix-vector products.
    Macs,
    /// Values that each cost a libm call or a divide: Softmax, LayerNorm, Sigmoid, Erf, Exp,
    /// Tanh, Pow, the resize blends and GridSample.
    Elements,
    /// Bytes of the largest single buffer a memory-speed pass streams through, counted once
    /// (not reads plus writes): the output of the vectorised elementwise ops,
    /// BatchNormalization, Transpose, im2col and nearest Resize; the input of ReduceSum,
    /// DynamicQuantizeLinear and the int8 packing.
    Bytes,
}

/// Parts per pool thread at most: rayon evens out cores of unequal speed by handing the
/// parts out. On Apple M2 Pro (6 performance, 4 efficiency cores) at 10 threads, one part
/// per thread ran STT's and RF-DETR int8's int8 shapes 1.0-1.4x slower than a split per
/// tile; 8 parts per thread ran them 0.59-1.02x of it (O2 Task 8e report). G1 Task 5: 4, 8
/// and 16 summed within 0.5% on the five calibration models; 1 and 2 were slower.
pub const PARTS_PER_THREAD: usize = 8;

/// The fewest units of `kind` worth a part of its own: waking a rayon worker costs 10-30 us,
/// which a smaller part does not win back.
///
/// Calibrated on an M2 Pro (G1 Task 5) over 16 Ki, 64 Ki, 256 Ki, 1 Mi and 4 Mi of each kind,
/// on MiniFASNet, RTMPose, PP-OCRv5 det and rec and RF-DETR fp32 at 2 and default threads.
/// Elements and Bytes are clear minima. Macs from 16 Ki to 1 Mi summed within 1%; 64 Ki is
/// best at 2 threads (MiniFASNet 0.87x, RTMPose 0.95x of the old floors) but splits
/// MiniFASNet's sub-1 Mi GEMMs at 10 threads, where its default run is ~8% slower.
pub fn floor(kind: Work) -> usize {
    match kind {
        Work::Macs => 64 * 1024,
        Work::Elements => 16 * 1024,
        Work::Bytes => 64 * 1024,
    }
}

/// min(max_parts, work / floor(kind), current_num_threads() * PARTS_PER_THREAD), never below
/// 1; 1 on a 1-thread pool. The quotient rounds down, so a call first splits (into 2) at
/// `2 * floor(kind)`: anything below that, the floor itself included, runs as one part.
pub fn parts(work: usize, kind: Work, max_parts: usize) -> usize {
    parts_for(work, kind, max_parts, rayon::current_num_threads())
}

/// `parts` for a pool of `threads`.
pub(crate) fn parts_for(work: usize, kind: Work, max_parts: usize, threads: usize) -> usize {
    if threads <= 1 {
        return 1;
    }
    (work / floor(kind))
        .min(max_parts)
        .min(threads.saturating_mul(PARTS_PER_THREAD))
        .max(1)
}

/// `row` on each whole row of `row_len` in `x` (`x.len()` a multiple of `row_len`, which is
/// not 0), rows split over threads by `parts(x.len(), Elements, rows)`, each row whole on one
/// thread, so the split never changes a value.
pub fn rows(x: &mut [f32], row_len: usize, row: impl Fn(&mut [f32]) + Sync + Send) {
    rows_indexed(x, row_len, Work::Elements, |_, r| row(r));
}

/// `rows`, with each row's index passed to `row` beside it, and `x` counted as `kind` of work:
/// its bytes for `Work::Bytes`, else its elements.
pub fn rows_indexed(
    x: &mut [f32],
    row_len: usize,
    kind: Work,
    row: impl Fn(usize, &mut [f32]) + Sync + Send,
) {
    use rayon::prelude::*;
    let rows = x.len() / row_len;
    let work = match kind {
        Work::Bytes => size_of_val(x),
        Work::Macs | Work::Elements => x.len(),
    };
    let parts = parts(work, kind, rows);
    if parts > 1 {
        x.par_chunks_mut(row_len)
            .with_min_len(rows.div_ceil(parts))
            .enumerate()
            .for_each(|(i, r)| row(i, r));
    } else {
        x.chunks_mut(row_len)
            .enumerate()
            .for_each(|(i, r)| row(i, r));
    }
}

/// A batched MatMul whose entries each hold fewer multiply-adds than this runs its entries
/// as rayon tasks even when there are fewer entries than threads: gemm's own threading
/// (its threshold is 48 x 48 x 256) does not pay off below it. Not a floor: it picks which
/// level splits, once `parts` has said the batch splits at all.
///
/// Hidden, not crate-private: `turbonnx-onnx`'s batched MatMul reads it, and split policy stays
/// in this module. It is not part of the supported API.
#[doc(hidden)]
pub const SMALL_GEMM_MACS: usize = 1 << 23;
