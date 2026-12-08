// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/sgemm.cpp. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! f32 GEMM, `C = alpha·op(A)·op(B) + beta·C`, then an optional fused epilogue, on MLAS's SGEMM
//! scheme:
//! - B is packed in panels of 16 columns, each panel `k` rows of 16 values, the last panel
//!   zero-padded (`MlasSgemmCopyPackB`, `MlasSgemmTransposePackB`). A constant B is packed once
//!   (`PackedF32`, `MlasGemmPackB`); any other B a chunk of columns at a time into a buffer the
//!   call owns.
//! - A is read in place, or for a transposed A copied a few rows at a time
//!   (`MlasSgemmTransposeA`).
//! - The kernel holds up to 4 rows by 16 columns of C in registers (`SgemmKernelNeon.S`), and
//!   finishes them as MLAS's Zero and Add modes do: `alpha·acc` when `beta` is 0, else
//!   `fma(acc, alpha, beta·c)` (`c` itself when `beta` is 1).
//! - Threads split the rows or the 16-column blocks of C, as `MlasGemmBatch` does.
//!
//! k is sliced as MLAS slices it, 128 (256 for a B packed once) at a time, by a rule that
//! depends only on the whole call: each slice is a fused multiply-add chain over its k in order,
//! the first finished as above and each next added (`fma(acc, alpha, c)`). Threads never split
//! k, only the rows or columns of C. So an output's bits depend only on the call's shape (and
//! whether A is transposed or B packed once), its row of A, its column of B, `alpha`, `beta`
//! and its old value: never on the thread split, the columns a task covers, or which kernel
//! (NEON or the portable one) ran. A packed B gives a plain one's bits up to k = 128. With MLAS's slicing they are also as close to ONNX Runtime's as a
//! thread-invariant split can be.
//!
//! The epilogue (`GemmEpilogue`) runs on each finished block of up to 4 rows by one column
//! slice while it is still in cache: per element the bias, then `z`, then the activation, the
//! same operations in the same order as `Epilogue::apply_rows`.

#[cfg(target_arch = "aarch64")]
mod neon;

use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, Ordering};

use rayon::prelude::*;
use turbonnx_core::{Result, TurbonnxError};

use crate::Epilogue;

/// Columns per B panel and per kernel call (`MLAS_SGEMM_STRIDEN_THREAD_ALIGN`).
const NR: usize = 16;
/// Most rows per kernel call.
const MR: usize = 4;
/// `MLAS_SGEMM_STRIDEN` and `MLAS_SGEMM_STRIDEK`: one pass covers 128 columns of C and 128 of
/// k, traded against each other for a small k or n (`Sgemm::strides`).
const STRIDE: usize = 128;
/// `MLAS_SGEMM_PACKED_STRIDEN` and `MLAS_SGEMM_PACKED_STRIDEK`, for a B packed once.
const PACKED_STRIDE_N: usize = 128;
const PACKED_STRIDE_K: usize = 256;
/// A call with fewer multiply-adds than this runs on the calling thread
/// (`MLAS_SGEMM_THREAD_COMPLEXITY`).
const THREAD_MACS: usize = 64 * 1024;
/// A call with fewer multiply-adds than this runs on the calling thread whatever the pool: a
/// departure from MLAS, whose pool hands out work for less than rayon's. Measured on Apple M2
/// Pro at 10 threads, calls under about 0.4 M multiply-adds lost 1.3-2x to the gemm crate
/// split up, and ran as fast as it whole (Task 8e report).
const SERIAL_MACS: usize = 1 << 20;

static CALLS: AtomicU64 = AtomicU64::new(0);

/// Calls of `Sgemm::run` / `Sgemm::run_raw` with a non-empty output, process wide: the probe tests
/// use to prove a path ran this kernel.
#[doc(hidden)]
pub fn sgemm_calls() -> u64 {
    CALLS.load(Ordering::Relaxed)
}

fn shape_err(what: impl std::fmt::Display) -> TurbonnxError {
    TurbonnxError::Shape(format!("sgemm: {what}"))
}

/// `rows` rows of `cols` values with row stride `ld` fit in `len` values.
fn fits(len: usize, rows: usize, cols: usize, ld: usize) -> bool {
    rows == 0
        || cols == 0
        || (ld >= cols
            && (rows - 1)
                .checked_mul(ld)
                .and_then(|x| x.checked_add(cols))
                .is_some_and(|need| need <= len))
}

/// An empty buffer with room for `len` values, or `Err` when they can't be allocated.
fn scratch(len: usize) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| shape_err(format!("cannot allocate {len} values")))?;
    Ok(v)
}

/// A: `[m, k]` with row stride `ld`, or with `trans` its transpose `[k, m]` with row stride `ld`.
#[derive(Clone, Copy, Debug)]
pub struct MatA<'a> {
    pub data: &'a [f32],
    pub ld: usize,
    pub trans: bool,
}

/// B: `[k, n]` with row stride `ld`, or with `trans` its transpose `[n, k]`; or packed once.
#[derive(Clone, Copy, Debug)]
pub enum MatB<'a> {
    Plain {
        data: &'a [f32],
        ld: usize,
        trans: bool,
    },
    Packed(&'a PackedF32),
}

/// A `[k, n]` B packed for `Sgemm`: `ceil(n / 16)` panels of `k` rows of 16 values, the last
/// panel's missing columns 0.
#[derive(Debug)]
pub struct PackedF32 {
    k: usize,
    n: usize,
    data: Vec<f32>,
}

/// The values of a `[k, n]` packing: `ceil(n / 16)` panels of `k` rows of 16; 0 whenever
/// `k` is 0, whatever `n`.
fn packed_values(k: usize, n: usize) -> Option<usize> {
    n.div_ceil(NR).checked_mul(k)?.checked_mul(NR)
}

impl PackedF32 {
    /// Packs `b`: `[k, n]` row-major, or with `trans` its transpose `[n, k]` (a weight in
    /// `[out, in]` layout).
    pub fn new(b: &[f32], k: usize, n: usize, trans: bool) -> Result<PackedF32> {
        let len = k
            .checked_mul(n)
            .ok_or_else(|| shape_err(format!("{k} x {n} overflows")))?;
        if b.len() != len {
            return Err(shape_err(format!(
                "B has {} values, expected {k} x {n}",
                b.len()
            )));
        }
        let packed_len =
            packed_values(k, n).ok_or_else(|| shape_err(format!("{k} x {n} overflows")))?;
        let mut data = scratch(packed_len)?;
        let (ld, src) = (if trans { k } else { n }, PlainB { data: b, trans });
        pack_b(
            src,
            ld,
            0..n,
            0..k,
            &mut data.spare_capacity_mut()[..packed_len],
        );
        // SAFETY: `pack_b` wrote every one of the `packed_len` values reserved above.
        unsafe { data.set_len(packed_len) };
        Ok(PackedF32 { k, n, data })
    }

    /// `new(&b, k, n, true)` in `b`'s own buffer, so B is not packed into a second copy: panel
    /// `p` of the packing lies exactly where B's rows `16p..16p + 16` did, so each group of 16
    /// rows is transposed where it lies through a 16-row scratch, and only the last panel's
    /// padding is added. Growing the buffer for that padding (n not a multiple of 16) may still
    /// move it, a copy of B for that moment, unless the allocator grows it in place (on macOS
    /// and Linux a large block is usually remapped, not copied). `Err` gives `b` back,
    /// untouched, when its length is not `k x n` or the padding or scratch cannot be allocated.
    pub fn from_transposed(
        mut b: Vec<f32>,
        k: usize,
        n: usize,
    ) -> std::result::Result<PackedF32, Vec<f32>> {
        let Some(packed_len) = packed_values(k, n) else {
            return Err(b);
        };
        if k.checked_mul(n) != Some(b.len()) || b.try_reserve_exact(packed_len - b.len()).is_err() {
            return Err(b);
        }
        let Ok(mut rows) = scratch(NR * k) else {
            return Err(b);
        };
        b.resize(packed_len, 0.0);
        if k > 0 {
            for (p, panel) in b.chunks_exact_mut(NR * k).enumerate() {
                let w = NR.min(n - p * NR);
                rows.clear();
                rows.extend_from_slice(&panel[..w * k]);
                for (kk, row) in panel.as_chunks_mut::<NR>().0.iter_mut().enumerate() {
                    for (jj, d) in row.iter_mut().enumerate() {
                        *d = if jj < w { rows[jj * k + kk] } else { 0.0 };
                    }
                }
            }
        }
        Ok(PackedF32 { k, n, data: b })
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn n(&self) -> usize {
        self.n
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.data.len() * 4
    }
}

/// What runs on each finished block of C, in place: `act(c + bias[row] + z[row, col])`, in the
/// order of `Epilogue::apply_rows`, so a fused run gives the bits of the separate one.
#[derive(Clone, Copy, Debug)]
pub struct GemmEpilogue<'a> {
    pub act: Epilogue,
    /// One value per row of C.
    pub bias: Option<&'a [f32]>,
    /// `z[i * ldz + j]` is added to C's row `i`, column `j`.
    pub z: Option<&'a [f32]>,
    pub ldz: usize,
}

/// One f32 GEMM: `C = alpha·op(A)·op(B) + beta·C` for an `[m, n]` C, with `k` the inner
/// dimension; C is read only when `beta` is not 0. Then `epilogue`, if any, on every element.
/// With `parallel` it may split the rows or the columns of C over rayon threads; the bits are
/// the same either way.
#[derive(Clone, Copy, Debug)]
pub struct Sgemm<'a> {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub alpha: f32,
    pub a: MatA<'a>,
    pub b: MatB<'a>,
    pub beta: f32,
    pub epilogue: Option<GemmEpilogue<'a>>,
    pub parallel: bool,
}

/// C, shared by the tasks that write disjoint blocks of it.
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: every task writes only its own (row, column) block, so no two threads touch one
// element; `run_raw`'s caller keeps C alive and otherwise untouched for the call.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

#[derive(Clone, Copy)]
struct PlainB<'a> {
    data: &'a [f32],
    trans: bool,
}

impl Sgemm<'_> {
    /// Runs into `c`, `[m, n]` with row stride `ldc`.
    pub fn run(&self, c: &mut [f32], ldc: usize) -> Result<()> {
        if !fits(c.len(), self.m, self.n, ldc) {
            return Err(shape_err(format!(
                "C has {} values, too few for {} x {} with row stride {ldc}",
                c.len(),
                self.m,
                self.n
            )));
        }
        // SAFETY: checked just above; `c` is borrowed mutably for the call.
        unsafe { self.run_raw(c.as_mut_ptr(), ldc) }
    }

    /// Runs into the `[m, n]` C at `c` with row stride `ldc`.
    ///
    /// # Safety
    /// `c.add(i * ldc + j)` must be valid for reads and writes for every `i < m`, `j < n`, and
    /// nothing else may read or write those elements during the call.
    pub unsafe fn run_raw(&self, c: *mut f32, ldc: usize) -> Result<()> {
        self.check(ldc)?;
        let (m, n, k) = (self.m, self.n, self.k);
        if m == 0 || n == 0 {
            return Ok(());
        }
        CALLS.fetch_add(1, Ordering::Relaxed);
        let out = OutPtr(c);
        if k == 0 {
            for i in 0..m {
                // SAFETY: row `i`, columns `0..n`, per the caller's contract.
                let row = unsafe { std::slice::from_raw_parts_mut(out.0.add(i * ldc), n) };
                for v in row.iter_mut() {
                    *v = if self.beta == 0.0 {
                        0.0
                    } else {
                        *v * self.beta
                    };
                }
                self.finish(row, i, 0);
            }
            return Ok(());
        }
        let (row_parts, col_parts) = self.partition();
        let col_blocks = n.div_ceil(NR);
        let task = |t: usize| -> Result<()> {
            let (pr, pc) = (t / col_parts, t % col_parts);
            let rows = part(m.div_ceil(MR), row_parts, pr);
            let cols = part(col_blocks, col_parts, pc);
            // SAFETY: tasks get disjoint (row, column-block) ranges, all inside C.
            unsafe {
                self.block(
                    out,
                    ldc,
                    rows.start * MR..(rows.end * MR).min(m),
                    cols.start * NR..(cols.end * NR).min(n),
                )
            }
        };
        let tasks = row_parts * col_parts;
        if tasks == 1 {
            task(0)
        } else {
            (0..tasks).into_par_iter().try_for_each(task)
        }
    }

    fn check(&self, ldc: usize) -> Result<()> {
        let (m, n, k) = (self.m, self.n, self.k);
        if ldc < n {
            return Err(shape_err(format!("ldc {ldc} is below n {n}")));
        }
        let a = self.a;
        let a_ok = if a.trans {
            fits(a.data.len(), k, m, a.ld)
        } else {
            fits(a.data.len(), m, k, a.ld)
        };
        if !a_ok {
            return Err(shape_err(format!(
                "A has {} values, too few for {m} x {k} (trans {}) with row stride {}",
                a.data.len(),
                a.trans,
                a.ld
            )));
        }
        let b_ok = match self.b {
            MatB::Plain { data, ld, trans } => {
                if trans {
                    fits(data.len(), n, k, ld)
                } else {
                    fits(data.len(), k, n, ld)
                }
            }
            MatB::Packed(p) => p.k == k && p.n == n,
        };
        if !b_ok {
            return Err(shape_err(format!("B does not hold {k} x {n}")));
        }
        if let Some(e) = &self.epilogue {
            if e.bias.is_some_and(|b| b.len() < m) {
                return Err(shape_err(format!("bias has fewer than {m} values")));
            }
            if e.z.is_some_and(|z| !fits(z.len(), m, n, e.ldz)) {
                return Err(shape_err(format!(
                    "z is too small for {m} x {n} with row stride {}",
                    e.ldz
                )));
            }
        }
        Ok(())
    }

    /// `(row parts, column parts)`: `MlasGemmBatch`'s 1-D split. None under `SERIAL_MACS`,
    /// else about one thread per 64 K multiply-adds, at most the pool's threads, over the columns (whole 16-column blocks)
    /// when C is wider than tall, else over the rows (whole 4-row groups).
    fn partition(&self) -> (usize, usize) {
        let (m, n, k) = (self.m, self.n, self.k);
        if !self.parallel {
            return (1, 1);
        }
        let threads = rayon::current_num_threads();
        let macs = m.saturating_mul(n).saturating_mul(k);
        let target = (macs / THREAD_MACS + 1).min(threads);
        if target <= 1 || macs < SERIAL_MACS {
            (1, 1)
        } else if n > m {
            (1, target.min(n.div_ceil(NR)))
        } else {
            (target.min(m.div_ceil(MR)), 1)
        }
    }

    /// The epilogue on `seg`, row `i` of C from column `j`.
    fn finish(&self, seg: &mut [f32], i: usize, j: usize) {
        if let Some(e) = &self.epilogue {
            let z = e.z.map(|z| &z[i * e.ldz + j..i * e.ldz + j + seg.len()]);
            e.act.finish(seg, e.bias.map(|b| b[i]), z);
        }
    }

    /// C's `rows` x `cols` block (`cols.start` a multiple of 16) on this thread.
    ///
    /// # Safety
    /// As `run_raw`, for this block; `check` has passed.
    unsafe fn block(
        &self,
        out: OutPtr,
        ldc: usize,
        rows: std::ops::Range<usize>,
        cols: std::ops::Range<usize>,
    ) -> Result<()> {
        let k = self.k;
        let (stride_n, stride_k) = self.strides();
        // The ISA level, read once per block rather than per micro-tile.
        let neon = crate::isa::caps().neon;
        // A plain, untransposed B is read in place, a whole panel at a time; only its last,
        // narrower panel is copied. Any other plain B is packed a slice at a time.
        let direct = matches!(self.b, MatB::Plain { trans: false, .. });
        let copied = if direct {
            NR
        } else {
            stride_n.min(cols.len().next_multiple_of(NR))
        };
        let mut b_buf = match self.b {
            MatB::Plain { .. } => scratch(copied * stride_k.min(k))?,
            MatB::Packed(_) => Vec::new(),
        };
        let mut a_buf = if self.a.trans {
            scratch(MR * stride_k.min(k))?
        } else {
            Vec::new()
        };
        let mut j0 = cols.start;
        while j0 < cols.end {
            let w = stride_n.min(cols.end - j0);
            let full = if direct { w / NR * NR } else { 0 };
            let mut k0 = 0;
            while k0 < k {
                let kc = stride_k.min(k - k0);
                // The first slice of k finishes as the call asks; the next ones add to it
                // (MLAS's Add mode, beta 1).
                let beta = if k0 == 0 { self.beta } else { 1.0 };
                // The slice's first panel, and the distance from one panel to the next.
                let (panels, panel_step): (*const f32, usize) = match self.b {
                    // SAFETY: panel `j0 / 16`, row `k0 < k`, inside the packing (j0 < n).
                    MatB::Packed(p) => (unsafe { p.data.as_ptr().add(j0 * k + k0 * NR) }, NR * k),
                    MatB::Plain { data, ld, trans } => {
                        let len = (w - full).next_multiple_of(NR) * kc;
                        let dst = &mut b_buf.spare_capacity_mut()[..len];
                        let src = PlainB { data, trans };
                        pack_b(src, ld, j0 + full..j0 + w, k0..k0 + kc, dst);
                        // Read through a pointer only: `pack_b` wrote all `len` values.
                        (dst.as_ptr().cast(), NR * kc)
                    }
                };
                let mut i = rows.start;
                while i < rows.end {
                    let r = match rows.end - i {
                        1 => 1,
                        2 | 3 => 2,
                        _ => MR,
                    };
                    let (a, lda): (*const f32, usize) = if self.a.trans {
                        let dst = &mut a_buf.spare_capacity_mut()[..r * kc];
                        transpose_a(self.a, i, r, k0..k0 + kc, dst);
                        // Read through a pointer only: `transpose_a` wrote all `r * kc` values.
                        (dst.as_ptr().cast(), kc)
                    } else {
                        // SAFETY: row `i < m`, column `k0 < k` of A, inside it (`check`).
                        let a = unsafe { self.a.data.as_ptr().add(i * self.a.ld + k0) };
                        (a, self.a.ld)
                    };
                    let mut q = 0;
                    while q < w {
                        let cw = NR.min(w - q);
                        let (b, ldb) = match self.b {
                            // SAFETY: row `k0`, columns `j0 + q..j0 + q + 16 <= n` of B
                            // (`check`).
                            MatB::Plain { data, ld, .. } if q < full => {
                                (unsafe { data.as_ptr().add(k0 * ld + j0 + q) }, ld)
                            }
                            // SAFETY: panel `(q - full) / 16` of the copy or the packing.
                            _ => (unsafe { panels.add((q - full) / NR * panel_step) }, NR),
                        };
                        // SAFETY: rows `i..i + r` of A hold `kc` values each from `a` (`check`,
                        // or the transposed copy); B's rows `k0..k0 + kc` hold 16 values each
                        // from `b` with stride `ldb` (a whole panel in place, `check`, or a
                        // packed panel); C's rows `i..i + r`, columns `j0 + q..j0 + q + cw`,
                        // are this task's.
                        unsafe {
                            tile(
                                neon,
                                r,
                                cw,
                                kc,
                                a,
                                lda,
                                b,
                                ldb,
                                out.0.add(i * ldc + j0 + q),
                                ldc,
                                self.alpha,
                                beta,
                            );
                        }
                        q += NR;
                    }
                    if k0 + kc == k && self.epilogue.is_some() {
                        for ii in i..i + r {
                            // SAFETY: row `ii`, columns `j0..j0 + w`: this task's, just
                            // finished.
                            let seg = unsafe {
                                std::slice::from_raw_parts_mut(out.0.add(ii * ldc + j0), w)
                            };
                            self.finish(seg, ii, j0);
                        }
                    }
                    i += r;
                }
                k0 += kc;
            }
            j0 += w;
        }
        Ok(())
    }

    /// `(StrideN, StrideK)`: the columns of C and the slice of k one pass covers. A B packed
    /// once takes MLAS's packed strides (128 x 256). Any other B takes `MlasSgemmOperation`'s
    /// 128 x 128, traded against each other when k or n is small. Either way k is sliced at a
    /// rule that depends on the whole call alone. (One rule for both was tried: rfdetr_nano,
    /// whose MatMul weights are packed, then sat 2.8x further from ONNX Runtime, 2.3e-4 against
    /// 8.3e-5.)
    fn strides(&self) -> (usize, usize) {
        if let MatB::Packed(_) = self.b {
            return (PACKED_STRIDE_N, PACKED_STRIDE_K);
        }
        let (n, k) = (self.n, self.k);
        let (mut stride_n, mut stride_k) = (STRIDE, STRIDE);
        if n >= k {
            while stride_k / 2 >= k {
                stride_n *= 2;
                stride_k /= 2;
            }
        } else if !self.a.trans {
            while stride_n > NR && stride_n / 2 >= n {
                stride_k *= 2;
                stride_n /= 2;
            }
        }
        (stride_n, stride_k)
    }
}

/// Splits `0..units` into `parts` ranges as even as can be (`MlasPartitionWork`): the first
/// `units % parts` get one more.
pub(crate) fn part(units: usize, parts: usize, p: usize) -> std::ops::Range<usize> {
    let (base, extra) = (units / parts, units % parts);
    let start = p * base + p.min(extra);
    start..start + base + usize::from(p < extra)
}

/// Packs columns `cols`, rows `ks` of B into `dst`: panels of `ks.len()` rows of 16 values,
/// missing columns 0 (`MlasSgemmCopyPackB`, `MlasSgemmTransposePackB`). `dst` holds
/// `ceil(cols.len() / 16) * 16 * ks.len()` values; every one is written. B is `[k, n]` with row
/// stride `ld`, or with `trans` `[n, k]`; the caller checked it holds `ks` x `cols`.
fn pack_b(
    b: PlainB,
    ld: usize,
    cols: std::ops::Range<usize>,
    ks: std::ops::Range<usize>,
    dst: &mut [MaybeUninit<f32>],
) {
    // No rows, no values: `dst` is empty (and a chunk size of 0 panics).
    if ks.is_empty() {
        return;
    }
    for (p, panel) in dst.chunks_exact_mut(NR * ks.len()).enumerate() {
        let j0 = cols.start + p * NR;
        let w = NR.min(cols.end - j0);
        for (kk, row) in ks.clone().zip(panel.as_chunks_mut::<NR>().0) {
            if b.trans {
                for (jj, d) in row[..w].iter_mut().enumerate() {
                    d.write(b.data[(j0 + jj) * ld + kk]);
                }
            } else {
                let src = &b.data[kk * ld + j0..kk * ld + j0 + w];
                // SAFETY: `w <= 16` values from `src` (bounds-checked just above) into `row`'s
                // first `w` of 16; f32 and MaybeUninit<f32> share a layout.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.as_ptr(), row.as_mut_ptr().cast(), w);
                }
            }
            for d in &mut row[w..] {
                d.write(0.0);
            }
        }
    }
}

/// Rows `i..i + r`, columns `ks` of op(A) for a transposed A (`[k, m]`), into `dst` as
/// `[r, ks.len()]` (`MlasSgemmTransposeA`): every value written.
fn transpose_a(
    a: MatA,
    i: usize,
    r: usize,
    ks: std::ops::Range<usize>,
    dst: &mut [MaybeUninit<f32>],
) {
    if ks.is_empty() {
        return;
    }
    for (rr, row) in dst.chunks_exact_mut(ks.len()).enumerate().take(r) {
        for (kk, d) in ks.clone().zip(row.iter_mut()) {
            d.write(a.data[kk * a.ld + i + rr]);
        }
    }
}

/// MLAS's finish of one output: Zero mode `alpha·acc`; Add mode `fma(acc, alpha, beta·c)`.
#[inline(always)]
fn finish_one(acc: f32, c: &mut f32, alpha: f32, beta: f32) {
    *c = if beta == 0.0 {
        acc * alpha
    } else {
        let old = if beta == 1.0 { *c } else { *c * beta };
        acc.mul_add(alpha, old)
    };
}

/// One kernel call: `r` (1, 2 or 4) rows of A from `a` (row stride `lda`) against 16 columns of
/// B from `b` (row stride `ldb`: 16 for a panel), into the `r x cw` block of C at `c` (row
/// stride `ldc`). The NEON kernel when `neon` (the caller's read of `isa::caps().neon`), else
/// the portable one.
///
/// # Safety
/// `a.add(row * lda + kk)` for `row < r`, `kk < k`, and `b.add(kk * ldb + j)` for `kk < k`,
/// `j < 16`, are initialised and readable; `c.add(row * ldc + j)` for `row < r`, `j < cw` is
/// this thread's alone to read and write. `neon` only when `isa::caps()` has it.
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn tile(
    neon: bool,
    r: usize,
    cw: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    alpha: f32,
    beta: f32,
) {
    #[cfg(target_arch = "aarch64")]
    if neon {
        // SAFETY: the caller's contract, which `neon::tile` shares; NEON is detected.
        return unsafe { self::neon::tile(r, cw, k, a, lda, b, ldb, c, ldc, alpha, beta) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = neon;
    // SAFETY: the caller's contract, which `tile_portable` shares.
    unsafe { tile_portable(r, cw, k, a, lda, b, ldb, c, ldc, alpha, beta) }
}

/// `tile` in plain Rust, one fused multiply-add chain per output in the NEON kernel's order:
/// the same bits on every target, and what aarch64 runs below the `neon` ISA level.
///
/// ponytail: off aarch64 each `mul_add` here is a libm `fmaf` call on a baseline build (no FMA
/// instruction to lower it to), orders of magnitude slower than a vector kernel. Harmless
/// while turbonnx-onnx sends x86 f32 GEMMs to the gemm crate (`matmul.rs`); routing them here
/// needs an AVX2/FMA kernel first (milestone X1).
///
/// # Safety
/// As `tile`.
#[allow(clippy::too_many_arguments)]
unsafe fn tile_portable(
    r: usize,
    cw: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
    alpha: f32,
    beta: f32,
) {
    for row in 0..r {
        for j in 0..cw {
            let mut acc = 0.0f32;
            for kk in 0..k {
                // SAFETY: `row < r`, `kk < k` and `j < cw <= 16`: inside A's rows and the panel
                // (the caller's contract).
                let (x, y) = unsafe { (*a.add(row * lda + kk), *b.add(kk * ldb + j)) };
                acc = x.mul_add(y, acc);
            }
            // SAFETY: `row < r`, `j < cw`: inside the caller's block of C.
            finish_one(acc, unsafe { &mut *c.add(row * ldc + j) }, alpha, beta);
        }
    }
}

#[cfg(test)]
mod tests {
    // The NEON kernel itself, whatever level `TURBONNX_ISA` sets for `tile`.
    #[cfg(target_arch = "aarch64")]
    use super::neon::tile;
    #[cfg(not(target_arch = "aarch64"))]
    use super::tile_portable as tile;
    use super::{NR, tile_portable};

    fn values(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// The host's kernel and the portable one give the same bits: every row count, every
    /// panel width, k around the unroll of 4, and the three finishing modes.
    #[test]
    fn kernel_matches_portable_bits() {
        for k in [1, 2, 3, 4, 5, 7, 8, 64, 65, 300] {
            let lda = k + 3;
            let a = values(4 * lda, k as u64);
            let panel = values(NR * k, 100 + k as u64);
            for r in [1, 2, 4] {
                for cw in 1..=NR {
                    for (alpha, beta) in [(1.0, 0.0), (0.7, 1.0), (-1.3, 0.4)] {
                        let ldc = 19;
                        let c0 = values(4 * ldc, 7);
                        let (mut got, mut want) = (c0.clone(), c0.clone());
                        // SAFETY: `a` holds `r` rows of `k` with stride `lda`, the panel
                        // `16 * k` values, and C `r` rows of `cw <= 16 < ldc` values.
                        unsafe {
                            tile(
                                r,
                                cw,
                                k,
                                a.as_ptr(),
                                lda,
                                panel.as_ptr(),
                                NR,
                                got.as_mut_ptr(),
                                ldc,
                                alpha,
                                beta,
                            );
                            tile_portable(
                                r,
                                cw,
                                k,
                                a.as_ptr(),
                                lda,
                                panel.as_ptr(),
                                NR,
                                want.as_mut_ptr(),
                                ldc,
                                alpha,
                                beta,
                            );
                        }
                        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                        assert_eq!(
                            bits(&got),
                            bits(&want),
                            "k {k} r {r} cw {cw} alpha {alpha} beta {beta}"
                        );
                    }
                }
            }
        }
    }
}
