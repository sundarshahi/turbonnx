// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/qgemm.cpp and onnxruntime/core/mlas/lib/qgemm.h (the work partition). Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Packed int8 GEMM for MatMulInteger and ConvInteger:
//! `out[i][j] = Σ_k (a[i][k] − a_zero)·(b[k][j] − b_zero[j])` in wrapping i32.
//!
//! Every operand is moved to i8 first: a u8 value `x` becomes `x − 128` (its top bit flipped)
//! and its zero point drops by 128 to match, so one i8×i8 kernel serves all four sign pairs.
//! The kernels sum `a'·b'` only; the zero points come back as exact correction terms,
//! `Σ(a'−za)(b'−zb) = Σa'b' − za·Σb' − zb·Σa' + k·za·zb`. Wrapping i32 addition and
//! multiplication form a ring, so this equals the direct sum bit for bit on every ISA, for every
//! tile order and every thread split.
//!
//! Layout: k is padded with zeros to a multiple of 8. B is packed once in panels of 8 columns,
//! A per call in panels of 8 rows; within a panel, each 8-deep k block holds 8 bytes per column
//! (row). That is SMMLA's operand layout (a pair of rows fills one 16-byte register). SDOT reads
//! the same B and an A packed with each row's 8 bytes written twice.

#[cfg(target_arch = "aarch64")]
mod dotprod;
#[cfg(target_arch = "aarch64")]
mod i8mm;
mod scalar;

use rayon::prelude::*;
use turbonnx_core::{Result, TurbonnxError};

/// Rows per A panel and per output tile.
const MR: usize = 8;
/// Columns per B panel and per output tile.
const NR: usize = 8;
/// k values per packed block.
const KB: usize = 8;
const TILE: usize = MR * NR;

/// Below this many multiply-adds a call runs on the calling thread only.
const PAR_MIN_MACS: usize = 1 << 18;
/// Multiply-adds per thread a call is split for (`MLAS_QGEMM_THREAD_COMPLEXITY`).
const THREAD_MACS: usize = 64 * 1024;
/// Column panels per block a thread takes (`MLAS_QGEMM_STRIDEN_THREAD_ALIGN`, 16 columns).
const COL_ALIGN: usize = 16 / NR;
/// Parts per pool thread at most. On Apple M2 Pro (6 performance, 4 efficiency cores) at 10
/// threads, MLAS's one part per thread ran STT's and RF-DETR int8's shapes 1.0-1.4x slower than
/// a split per tile; 8 parts per thread ran them 0.59-1.02x of it (Task 8e report).
const PARTS_PER_THREAD: usize = 8;

/// An 8-bit operand, row-major unless a function says otherwise.
#[derive(Clone, Copy, Debug)]
pub enum QA<'a> {
    U8(&'a [u8]),
    I8(&'a [i8]),
}

impl QA<'_> {
    fn len(self) -> usize {
        match self {
            QA::U8(v) => v.len(),
            QA::I8(v) => v.len(),
        }
    }

    /// What packing subtracts from every value to make it i8.
    fn shift(self) -> i32 {
        match self {
            QA::U8(_) => 128,
            QA::I8(_) => 0,
        }
    }
}

/// The kernel a call runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Isa {
    /// Plain Rust, on every target.
    Scalar,
    /// aarch64 SDOT.
    Dotprod,
    /// aarch64 SMMLA (I8MM).
    I8mm,
}

impl Isa {
    /// Whether this host can run it.
    pub fn is_supported(self) -> bool {
        match self {
            Isa::Scalar => true,
            #[cfg(target_arch = "aarch64")]
            Isa::Dotprod => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[cfg(target_arch = "aarch64")]
            Isa::I8mm => std::arch::is_aarch64_feature_detected!("i8mm"),
            #[cfg(not(target_arch = "aarch64"))]
            _ => false,
        }
    }
}

/// The fastest kernel this host supports: I8MM, then dotprod, then scalar.
pub fn best_isa() -> Isa {
    [Isa::I8mm, Isa::Dotprod]
        .into_iter()
        .find(|isa| isa.is_supported())
        .unwrap_or(Isa::Scalar)
}

/// B (`[k, n]`) packed for every ISA, with its column sums.
#[derive(Debug)]
pub struct PackedB {
    k: usize,
    n: usize,
    /// 128 when B was u8, 0 when i8.
    shift: i32,
    data: Vec<i8>,
    colsum: Vec<i32>,
}

impl PackedB {
    pub fn k(&self) -> usize {
        self.k
    }

    pub fn n(&self) -> usize {
        self.n
    }

    /// Whether B was i8 (else u8).
    pub fn is_signed(&self) -> bool {
        self.shift == 0
    }
}

fn shape_err(what: &str) -> TurbonnxError {
    TurbonnxError::Shape(format!("qgemm: {what}"))
}

fn product(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .ok_or_else(|| shape_err(&format!("{a} x {b} overflows")))
}

/// `len` zeros, or `Err` when they can't be allocated: never an abort.
fn zeroed<T: Clone + Default>(len: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| shape_err(&format!("cannot allocate {len} values")))?;
    v.resize(len, T::default());
    Ok(v)
}

/// The bytes a packing of `rows` rows of `k` values takes, rows padded to panels of 8 and k to
/// blocks of 8, or `None` on overflow. `a` gives A's worst case, each block written twice (as for
/// Dotprod); B's packing never is. With k = 1 that is up to 16 bytes per input byte, so a caller
/// that caps tensor sizes checks this first.
pub fn packed_bytes(rows: usize, k: usize, a: bool) -> Option<usize> {
    rows.div_ceil(MR)
        .checked_mul(MR)?
        .checked_mul(k.div_ceil(KB))?
        .checked_mul(if a { 2 * KB } else { KB })
}

/// Packs B given row-major as `[k, n]`.
pub fn pack_b(b: QA, k: usize, n: usize) -> Result<PackedB> {
    pack_b_from(b, k, n, true)
}

/// Packs B given as its transpose `[n, k]` (a weight in `[out, in]` layout).
pub fn pack_b_transposed(b_t: QA, k: usize, n: usize) -> Result<PackedB> {
    pack_b_from(b_t, k, n, false)
}

fn pack_b_from(b: QA, k: usize, n: usize, k_major: bool) -> Result<PackedB> {
    if b.len() != product(k, n)? {
        return Err(shape_err(&format!(
            "B has {} values, expected {k} x {n}",
            b.len()
        )));
    }
    // A column of B is a packed "row": with `k_major` its values sit `n` apart.
    let (data, colsum) = pack_panels(b, n, k, k_major, false)?;
    Ok(PackedB {
        k,
        n,
        shift: b.shift(),
        data,
        colsum,
    })
}

/// Packs `rows` rows of `k` values from `src`, which holds them row-major (`[rows, k]`) or,
/// with `k_major`, as `[k, rows]`. Panels of `MR` rows; per k block, 8 bytes per row (16 with
/// `dup`: the 8 bytes twice). Padding is 0. Also returns each row's wrapping sum.
///
/// With `k == 0` it returns two empty buffers: `rows` then bounds no data, and `gemm` never
/// reads a k = 0 packing.
fn pack_panels(
    src: QA,
    rows: usize,
    k: usize,
    k_major: bool,
    dup: bool,
) -> Result<(Vec<i8>, Vec<i32>)> {
    // XOR with `mask` maps a byte to its i8 value: u8 `x` to `x − 128`, i8 to itself.
    let (bytes, mask): (&[u8], u8) = match src {
        QA::U8(s) => (s, 0x80),
        // SAFETY: i8 and u8 have the same size and alignment, and every bit pattern is valid
        // for both.
        QA::I8(s) => (
            unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), s.len()) },
            0,
        ),
    };
    if k == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let width = if dup { 2 * KB } else { KB };
    let kblocks = k.div_ceil(KB);
    let block_len = MR * width;
    let panel_len = product(kblocks, block_len)?;
    let panels = rows.div_ceil(MR);
    let mut data: Vec<i8> = zeroed(product(panels, panel_len)?)?;
    let mut sums: Vec<i32> = zeroed(product(panels, MR)?)?;
    {
        let pack_panel = |(p, (dst, sum)): (usize, (&mut [i8], &mut [i32]))| {
            let live = MR.min(rows - p * MR);
            // Writes row `r`'s k block `kb`; padding bytes arrive as `mask`, so they map to 0.
            let mut put = |kb: usize, r: usize, raw: [u8; KB]| {
                let v = raw.map(|x| (x ^ mask) as i8);
                let at = kb * block_len + r * width;
                dst[at..at + KB].copy_from_slice(&v);
                if dup {
                    dst[at + KB..at + 2 * KB].copy_from_slice(&v);
                }
            };
            if k_major {
                for kb in 0..kblocks {
                    let mut raw = [[mask; KB]; MR];
                    for t in 0..KB.min(k - kb * KB) {
                        let at = (kb * KB + t) * rows + p * MR;
                        for ((x, s), &b) in raw
                            .iter_mut()
                            .zip(sum.iter_mut())
                            .zip(&bytes[at..at + live])
                        {
                            x[t] = b;
                            *s = s.wrapping_add(i32::from((b ^ mask) as i8));
                        }
                    }
                    for (r, &x) in raw.iter().enumerate().take(live) {
                        put(kb, r, x);
                    }
                }
            } else {
                for (r, s) in sum.iter_mut().enumerate().take(live) {
                    let src = &bytes[(p * MR + r) * k..(p * MR + r + 1) * k];
                    *s = src.iter().fold(0i32, |acc, &x| {
                        acc.wrapping_add(i32::from((x ^ mask) as i8))
                    });
                    let (blocks, tail) = src.as_chunks::<KB>();
                    for (kb, &b) in blocks.iter().enumerate() {
                        put(kb, r, b);
                    }
                    if !tail.is_empty() {
                        let mut raw = [mask; KB];
                        raw[..tail.len()].copy_from_slice(tail);
                        put(k / KB, r, raw);
                    }
                }
            }
        };
        // Handing work to the pool costs microseconds: worth it only for a large operand.
        if data.len() < PAR_MIN_MACS || rayon::current_num_threads() == 1 {
            data.chunks_mut(panel_len)
                .zip(sums.chunks_mut(MR))
                .enumerate()
                .for_each(pack_panel);
        } else {
            data.par_chunks_mut(panel_len)
                .zip(sums.par_chunks_mut(MR))
                .enumerate()
                .for_each(pack_panel);
        }
    }
    sums.truncate(rows);
    Ok((data, sums))
}

/// `out = (a − a_zero)·(b − b_zero)` for `a` row-major `[m, k]` and `out` row-major `[m, n]`
/// (`k` and `n` come from `b`). `b_zero` holds one value or one per column.
///
/// An `isa` this host can't run (`Isa::is_supported`) runs the scalar kernel instead; no
/// instruction the CPU lacks is ever executed.
pub fn qgemm(
    isa: Isa,
    m: usize,
    a: QA,
    a_zero: i32,
    b: &PackedB,
    b_zero: &[i32],
    out: &mut [i32],
) -> Result<()> {
    gemm(isa, m, a, false, a_zero, b, b_zero, out, false)
}

/// `qgemm` with A given as its transpose `[k, m]` and the result written as its transpose
/// `[n, m]`: ConvInteger's `im2col` columns in, `[channels, positions]` out.
pub fn qgemm_transposed(
    isa: Isa,
    m: usize,
    a_t: QA,
    a_zero: i32,
    b: &PackedB,
    b_zero: &[i32],
    out_t: &mut [i32],
) -> Result<()> {
    gemm(isa, m, a_t, true, a_zero, b, b_zero, out_t, true)
}

/// The output, shared by the tiles that write disjoint parts of it.
#[derive(Clone, Copy)]
struct Out(*mut i32);
// SAFETY: every tile writes only its own (row, column) elements, so no two threads touch one.
unsafe impl Send for Out {}
unsafe impl Sync for Out {}

impl Out {
    /// The `len` elements from `start`.
    ///
    /// # Safety
    /// They lie inside the output, and no other thread touches them while the slice lives.
    unsafe fn run<'a>(self, start: usize, len: usize) -> &'a mut [i32] {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

#[allow(clippy::too_many_arguments)]
fn gemm(
    isa: Isa,
    m: usize,
    a: QA,
    a_t: bool,
    a_zero: i32,
    b: &PackedB,
    b_zero: &[i32],
    out: &mut [i32],
    out_t: bool,
) -> Result<()> {
    let (k, n) = (b.k, b.n);
    if a.len() != product(m, k)? {
        return Err(shape_err(&format!(
            "A has {} values, expected {m} x {k}",
            a.len()
        )));
    }
    if out.len() != product(m, n)? {
        return Err(shape_err(&format!(
            "out has {} values, expected {m} x {n}",
            out.len()
        )));
    }
    if b_zero.len() != 1 && b_zero.len() != n {
        return Err(shape_err(&format!(
            "{} B zero points for {n} columns",
            b_zero.len()
        )));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 {
        out.fill(0);
        return Ok(());
    }
    let isa = runnable(isa, Isa::is_supported);
    let (pa, rowsum) = pack_panels(a, m, k, a_t, isa == Isa::Dotprod)?;

    // Wrapping i32 is arithmetic mod 2^32, so `k` truncated to 32 bits is exact here.
    let za = a_zero.wrapping_sub(a.shift());
    let zb: Vec<i32> = (0..n)
        .map(|j| b_zero[if b_zero.len() == 1 { 0 } else { j }].wrapping_sub(b.shift))
        .collect();
    let colterm: Vec<i32> = zb
        .iter()
        .zip(&b.colsum)
        .map(|(&z, &s)| {
            (k as i32)
                .wrapping_mul(za)
                .wrapping_mul(z)
                .wrapping_sub(za.wrapping_mul(s))
        })
        .collect();

    let kblocks = k.div_ceil(KB);
    let (mp, np) = (m.div_ceil(MR), n.div_ceil(NR));
    let (a_panel, b_panel) = (pa.len() / mp, b.data.len() / np);
    let dst = Out(out.as_mut_ptr());
    // Tile t is column panel t / mp, row panel t % mp: consecutive tiles share a B panel.
    let tile = |t: usize| {
        let (q, p) = (t / mp, t % mp);
        let mut acc = [0i32; TILE];
        kernel(
            isa,
            kblocks,
            &pa[p * a_panel..(p + 1) * a_panel],
            &b.data[q * b_panel..(q + 1) * b_panel],
            &mut acc,
        );
        let (i0, j0) = (p * MR, q * NR);
        let (rows, cols) = (MR.min(m - i0), NR.min(n - j0));
        let (rowsum, zb, colterm) = (
            &rowsum[i0..i0 + rows],
            &zb[j0..j0 + cols],
            &colterm[j0..j0 + cols],
        );
        if out_t {
            for (c, (&z, &ct)) in zb.iter().zip(colterm).enumerate() {
                // SAFETY: column j0 + c, rows i0..i0 + rows of `[n, m]`: inside it, and only
                // tile t writes them.
                let row = unsafe { dst.run((j0 + c) * m + i0, rows) };
                for (r, (d, &s)) in row.iter_mut().zip(rowsum).enumerate() {
                    *d = acc[r * NR + c]
                        .wrapping_sub(z.wrapping_mul(s))
                        .wrapping_add(ct);
                }
            }
        } else {
            for (r, &s) in rowsum.iter().enumerate() {
                // SAFETY: row i0 + r, columns j0..j0 + cols of `[m, n]`: inside it, and only
                // tile t writes them.
                let row = unsafe { dst.run((i0 + r) * n + j0, cols) };
                for (((d, &a), &z), &ct) in row.iter_mut().zip(&acc[r * NR..]).zip(zb).zip(colterm)
                {
                    *d = a.wrapping_sub(z.wrapping_mul(s)).wrapping_add(ct);
                }
            }
        }
    };
    let macs = m.saturating_mul(n).saturating_mul(k);
    let threads = rayon::current_num_threads();
    if macs < PAR_MIN_MACS || threads == 1 {
        (0..mp * np).for_each(tile);
    } else {
        // `MlasGemmBatch`'s 1-D split: about one part per 64 K multiply-adds, over 16-column
        // blocks when C is wider than tall, else over its rows. Each part runs its tiles column
        // panel by column panel, so a B panel stays in cache across the part's rows. Up to
        // `PARTS_PER_THREAD` parts per thread rather than MLAS's one, so rayon can even out
        // cores of unequal speed. The split never changes a value: every output is one tile's
        // exact integer sum.
        let target = (macs / THREAD_MACS + 1).min(threads.saturating_mul(PARTS_PER_THREAD));
        let (row_parts, col_parts) = if n > m {
            (1, target.min(np.div_ceil(COL_ALIGN)))
        } else {
            (target.min(mp), 1)
        };
        (0..row_parts * col_parts).into_par_iter().for_each(|part| {
            let rows = crate::sgemm::part(mp, row_parts, part / col_parts);
            let blocks = crate::sgemm::part(np.div_ceil(COL_ALIGN), col_parts, part % col_parts);
            for q in blocks.start * COL_ALIGN..(blocks.end * COL_ALIGN).min(np) {
                rows.clone().for_each(|p| tile(q * mp + p));
            }
        });
    }
    Ok(())
}

/// `isa` when `supported` says the host runs it, else `Isa::Scalar`.
fn runnable(isa: Isa, supported: impl Fn(Isa) -> bool) -> Isa {
    if supported(isa) { isa } else { Isa::Scalar }
}

/// `acc[r * NR + c] = Σ a'[r]·b'[c]` over `kblocks` packed blocks of one A and one B panel.
fn kernel(isa: Isa, kblocks: usize, a: &[i8], b: &[i8], acc: &mut [i32; TILE]) {
    match isa {
        // SAFETY: `gemm` keeps Dotprod and I8mm only after `is_supported` detected them.
        #[cfg(target_arch = "aarch64")]
        Isa::Dotprod => unsafe { dotprod::tile(kblocks, a, b, acc) },
        #[cfg(target_arch = "aarch64")]
        Isa::I8mm => unsafe { i8mm::tile(kblocks, a, b, acc) },
        _ => scalar::tile(kblocks, a, b, acc),
    }
}

#[cfg(test)]
mod tests {
    use super::{Isa, runnable};

    /// A host missing an ISA runs the scalar kernel instead of it.
    #[test]
    fn a_host_missing_isa_is_downgraded_to_scalar() {
        for isa in [Isa::Scalar, Isa::Dotprod, Isa::I8mm] {
            assert_eq!(runnable(isa, |_| true), isa);
            assert_eq!(runnable(isa, |i| i == Isa::Scalar), Isa::Scalar);
        }
    }
}
