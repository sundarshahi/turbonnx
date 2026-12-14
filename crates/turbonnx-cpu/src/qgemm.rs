// Ported from onnxruntime v1.32.0 onnxruntime/core/mlas/lib/qgemm.cpp and onnxruntime/core/mlas/lib/qgemm.h (the work partition and cache blocking), with the SDOT strides of onnxruntime/core/mlas/lib/qgemm_kernel_udot.cpp. Copyright (c) Microsoft Corporation. Licensed under the MIT License.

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
//! A per call in panels of 8 rows (`PackedA`; `quantize_pack_a` quantises an f32 A straight
//! into them), both in B's `Layout`; each 8-deep k block of a panel is 64 bytes. `Mmla8` holds 8 bytes per column (row), SMMLA's operand layout: a pair of rows fills
//! one 16-byte register. `Dot4` holds 4 bytes per column (row) for k 0-3, then for k 4-7: one
//! register is 4 columns (rows) of a 4-deep step, MLAS's by-element SDOT layout. `pack_b` picks
//! the layout the effective level's fastest kernel reads; any ISA reads either, through the
//! scalar reader when its own kernel can't.
//!
//! `pack_a_t_tiles` packs A from k-major tiles a caller fills (ConvInteger's im2col columns): one
//! scratch tile per thread part while it packs, each at most `max(T_BLOCK, 8 * k)` bytes (1 MiB,
//! or one 8-row panel), beside the packing itself.
//!
//! Each finished tile goes to one epilogue: the corrected i32 sums (`qgemm`), or their f32
//! `sum * scale + bias` (`qgemm_f32`), written once.

#[cfg(target_arch = "aarch64")]
mod dotprod;
#[cfg(target_arch = "aarch64")]
mod i8mm;
mod scalar;

use std::mem::MaybeUninit;
use std::ops::Range;

use rayon::prelude::*;
use turbonnx_core::{Result, TurbonnxError};

/// Rows per A panel and per output tile.
const MR: usize = 8;
/// Columns per B panel and per output tile.
const NR: usize = 8;
/// k values per packed block.
const KB: usize = 8;
const TILE: usize = MR * NR;

/// The SDOT path's cache block (MLAS `MLAS_GEMM_U8X8_KERNEL_UDOT::Strides`, 24 x 128 x 256), in
/// row panels, column panels and k blocks, looped column block, row block, then k block (MLAS
/// loops k block, column block, row block). Per k block, A's 24 x 256 bytes and B's 128 x 256
/// (32 KB) are what the block's 3 x 16 tiles read, summing their part of k into i32, which is
/// exact; B's block is reused across 24 rows, so a thread re-reads B's whole column strip from
/// L2 once per 24 rows, where MLAS reads it once per part. MLAS's order measured 0.62-0.73x of
/// this one on an M2 (G1 Task 2 fix round 1) with the partial sums kept in `out`.
const DOT_PANELS_M: usize = 24 / MR;
const DOT_PANELS_N: usize = 128 / NR;
const DOT_BLOCKS_K: usize = 256 / KB;

/// The SMMLA and scalar paths' A block: about this many bytes of row panels stay in L1 while
/// every column panel passes. On an M2 at 1T, 16-64 KB ran the RF-DETR and STT shapes
/// 1.006-1.02x the unblocked loop; 32 KB is a quarter of its L1D and half a Neoverse V1's.
const A_BLOCK: usize = 32 * 1024;

/// The most bytes of A's columns `pack_a_t_tiles` holds per tile. On an M2 at 1T, RF-DETR int8's
/// convs ran fastest with the whole image in one tile (up to about 900 KB there): smaller tiles
/// repeat im2col's per-row work (32 KB tiles cost 8% of the convs' time).
const T_BLOCK: usize = 1024 * 1024;

/// Column panels per block a thread takes (`MLAS_QGEMM_STRIDEN_THREAD_ALIGN`, 16 columns).
const COL_ALIGN: usize = 16 / NR;
/// Up to this many rows, a product whose 1-D split leaves fewer than `MIN_PARTS_PER_THREAD`
/// parts per thread is split on its other axis too.
const SMALL_M: usize = 300;
const MIN_PARTS_PER_THREAD: usize = 2;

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

/// What a packing reads: 8-bit values, or f32 values it quantises as DynamicQuantizeLinear
/// does at this scale and zero point (NEON when `neon`, `caps()` read once by the caller).
#[derive(Clone, Copy)]
enum Src<'a> {
    Q(QA<'a>),
    Dql {
        x: &'a [f32],
        scale: f32,
        zero_point: u8,
        neon: bool,
    },
}

impl Src<'_> {
    fn len(self) -> usize {
        match self {
            Src::Q(q) => q.len(),
            Src::Dql { x, .. } => x.len(),
        }
    }

    /// DynamicQuantizeLinear gives u8.
    fn shift(self) -> i32 {
        match self {
            Src::Q(q) => q.shift(),
            Src::Dql { .. } => 128,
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
    /// Whether this host can run it at the effective ISA level (`isa::caps`: detected, capped
    /// by `TURBONNX_ISA`).
    pub fn is_supported(self) -> bool {
        let caps = crate::isa::caps();
        match self {
            Isa::Scalar => true,
            Isa::Dotprod => caps.dotprod,
            Isa::I8mm => caps.i8mm,
        }
    }
}

/// The fastest kernel the effective ISA level allows: I8MM, then dotprod, then scalar.
pub fn best_isa() -> Isa {
    [Isa::I8mm, Isa::Dotprod]
        .into_iter()
        .find(|isa| isa.is_supported())
        .unwrap_or(Isa::Scalar)
}

/// How a packed 8-deep k block lays out its 8 columns (or rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Layout {
    /// [k/8][8 columns][8 bytes]: SMMLA's operand layout.
    Mmla8,
    /// [k/4][8 columns][4 bytes]: by-element SDOT (MLAS N1).
    Dot4,
}

impl Layout {
    /// Bytes of one column (row) side by side: a block is `KB / group` runs of `8 x group`.
    fn group(self) -> usize {
        match self {
            Layout::Mmla8 => 8,
            Layout::Dot4 => 4,
        }
    }

    /// What the effective level's fastest kernel reads: SMMLA's with I8MM, else SDOT's.
    fn for_caps() -> Layout {
        if crate::isa::caps().i8mm {
            Layout::Mmla8
        } else {
            Layout::Dot4
        }
    }
}

/// B (`[k, n]`) packed in one `Layout`, with its column sums.
#[derive(Debug)]
pub struct PackedB {
    k: usize,
    n: usize,
    /// 128 when B was u8, 0 when i8.
    shift: i32,
    layout: Layout,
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

    pub fn layout(&self) -> Layout {
        self.layout
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.data.len() + self.colsum.len() * 4
    }
}

/// A (`[m, k]`) packed in one `Layout`, with its row sums: `pack_a` or `quantize_pack_a`.
#[derive(Debug, PartialEq, Eq)]
pub struct PackedA {
    m: usize,
    k: usize,
    /// 128 when A was u8, 0 when i8.
    shift: i32,
    layout: Layout,
    data: Vec<i8>,
    rowsum: Vec<i32>,
}

impl PackedA {
    pub fn m(&self) -> usize {
        self.m
    }

    pub fn k(&self) -> usize {
        self.k
    }

    pub fn layout(&self) -> Layout {
        self.layout
    }
}

/// Packs A given row-major as `[m, k]` in `layout`, which must be the `PackedB`'s it runs with.
pub fn pack_a(a: QA, m: usize, k: usize, layout: Layout) -> Result<PackedA> {
    pack_a_from(Src::Q(a), m, k, false, layout)
}

/// DynamicQuantizeLinear's exact u8 quantisation of `x` (`[m, k]` row-major), written straight
/// into packed panels: no `[m, k]` u8 tensor is made. Returns the packing, the scale and the
/// zero point, each the bits `dynamic_quantize_linear` gives.
pub fn quantize_pack_a(
    x: &[f32],
    m: usize,
    k: usize,
    layout: Layout,
) -> Result<(PackedA, f32, u8)> {
    let neon = crate::isa::caps().neon;
    let (scale, zero_point) = crate::dql::params(x, neon);
    let src = Src::Dql {
        x,
        scale,
        zero_point,
        neon,
    };
    Ok((pack_a_from(src, m, k, false, layout)?, scale, zero_point))
}

/// Packs A (`[m, k]`, u8, or i8 bits when `signed`) given as its transpose a tile of rows at a
/// time: `fill(rows, t)` writes all of `t`, `t[kk * rows.len() + i]` being A's value at row
/// `rows.start + i`, column `kk`. ConvInteger builds its im2col columns this way, straight into
/// the panels: no `[k, m]` column matrix outlives a tile. A tile is one thread's part of A, at
/// most about `T_BLOCK` bytes (one scratch tile per thread part, beside the packing itself), so
/// a fill's cost per column is paid once per part and the scratch stays bounded whatever A's
/// size. The result is `pack_a`'s for the same A.
///
/// # Safety
/// `fill` initialises every element of the slice it is given: the tile is not zeroed first.
pub unsafe fn pack_a_t_tiles(
    signed: bool,
    m: usize,
    k: usize,
    layout: Layout,
    fill: impl Fn(Range<usize>, &mut [MaybeUninit<u8>]) + Sync,
) -> Result<PackedA> {
    let (shift, mask) = if signed { (0, 0u8) } else { (128, 0x80u8) };
    let panels = m.div_ceil(MR);
    let (mut data, mut rowsum) = (Vec::new(), Vec::new());
    if k > 0 && m > 0 {
        let kblocks = k.div_ceil(KB);
        let panel_len = product(kblocks, MR * KB)?;
        data = zeroed(product(panels, panel_len)?)?;
        rowsum = zeroed(product(panels, MR)?)?;
        // Panels per tile: one tile per part (`par::parts`), at most about `T_BLOCK` bytes of
        // columns.
        let parts = crate::par::parts(data.len(), crate::par::Work::Bytes, panels);
        let tile = panels
            .div_ceil(parts)
            .min((T_BLOCK / product(k, MR)?).max(1));
        let fmt = BlockFmt::new(mask, layout);
        // Tile `ti`'s panels and row sums, from `t`, the tile's `[k, rows]` values.
        let pack_tile =
            |t: &mut Vec<u8>, (ti, (dst, sums)): (usize, (&mut [i8], &mut [i32]))| -> Result<()> {
                let rows = ti * tile * MR..m.min((ti + 1) * tile * MR);
                let len = rows.len();
                t.clear();
                t.try_reserve_exact(k * len)
                    .map_err(|_| shape_err(&format!("cannot allocate {} values", k * len)))?;
                fill(rows, &mut t.spare_capacity_mut()[..k * len]);
                // SAFETY: `fill` initialised these `k * len` values (the caller's contract).
                unsafe { t.set_len(k * len) };
                for kb in 0..kblocks {
                    let (cols, src) = (KB.min(k - kb * KB), &t[kb * KB * len..]);
                    for q in 0..len.div_ceil(MR) {
                        let (r0, live) = (q * MR, MR.min(len - q * MR));
                        let block = &mut dst[q * panel_len + kb * MR * KB..][..MR * KB];
                        let sum = &mut sums[q * MR..][..MR];
                        pack_block_t(&src[r0..], len, cols, live, fmt, block, sum);
                    }
                }
                Ok(())
            };
        let (tile_data, tile_sums) = (product(tile, panel_len)?, tile * MR);
        let tiles = panels.div_ceil(tile);
        if parts > 1 {
            data.par_chunks_mut(tile_data)
                .zip(rowsum.par_chunks_mut(tile_sums))
                .enumerate()
                .with_min_len(tiles.div_ceil(parts))
                .try_for_each_init(Vec::new, pack_tile)?;
        } else {
            let mut t = Vec::new();
            let items = data.chunks_mut(tile_data).zip(rowsum.chunks_mut(tile_sums));
            for item in items.enumerate() {
                pack_tile(&mut t, item)?;
            }
        }
    }
    Ok(PackedA {
        m,
        k,
        shift,
        layout,
        data,
        rowsum,
    })
}

/// How `pack_block_t` writes a block: the XOR that maps a byte to its i8 value, the layout, and
/// whether the host has NEON (`caps()` read once per packing).
#[derive(Clone, Copy)]
struct BlockFmt {
    mask: u8,
    layout: Layout,
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    neon: bool,
}

impl BlockFmt {
    fn new(mask: u8, layout: Layout) -> Self {
        let neon = crate::isa::caps().neon;
        BlockFmt { mask, layout, neon }
    }
}

/// One packed k block of a panel from k-major values: row `r < live`, column `c < cols` is
/// `src[c * stride + r]` XOR `fmt.mask` as i8; the other rows and columns are padding, 0. Writes
/// the block's 64 bytes in `fmt.layout` and adds each row's sum to `sum`.
#[inline(always)]
fn pack_block_t(
    src: &[u8],
    stride: usize,
    cols: usize,
    live: usize,
    fmt: BlockFmt,
    block: &mut [i8],
    sum: &mut [i32],
) {
    #[cfg(target_arch = "aarch64")]
    if fmt.neon && live == MR {
        let col = &src[..(cols - 1) * stride + MR];
        // SAFETY: `caps().neon` says the host has NEON.
        unsafe { neon::pack_block(col, stride, cols, fmt.mask, fmt.layout, block, sum) };
        return;
    }
    let flip = u64::from(fmt.mask) * 0x0101_0101_0101_0101;
    let mut v = [0u64; KB];
    for (c, v) in v.iter_mut().enumerate().take(cols) {
        let at = c * stride;
        let raw: [u8; MR] = if live == MR {
            src[at..at + MR].try_into().expect("8 values")
        } else {
            let mut raw = [fmt.mask; MR];
            raw[..live].copy_from_slice(&src[at..at + live]);
            raw
        };
        *v = u64::from_le_bytes(raw) ^ flip;
        for (s, b) in sum.iter_mut().zip(v.to_le_bytes()) {
            *s = s.wrapping_add(i32::from(b as i8));
        }
    }
    for (r, row) in transpose8(v).into_iter().enumerate() {
        put_block_row(block, 0, r, fmt.layout, row.to_le_bytes().map(|b| b as i8));
    }
}

/// Row `r`'s 8 k values `row` into the packed k block at `dst[at..]`, in `layout`.
#[inline(always)]
fn put_block_row(dst: &mut [i8], at: usize, r: usize, layout: Layout, row: [i8; KB]) {
    let at = at + r * layout.group();
    match layout {
        Layout::Mmla8 => dst[at..at + KB].copy_from_slice(&row),
        Layout::Dot4 => {
            dst[at..at + 4].copy_from_slice(&row[..4]);
            dst[at + MR * 4..at + MR * 4 + 4].copy_from_slice(&row[4..]);
        }
    }
}

/// The 8 x 8 bytes `v[c]` (byte `r` of each) as rows: byte `c` of row `r` is byte `r` of `v[c]`.
#[inline(always)]
fn transpose8(mut v: [u64; 8]) -> [u64; 8] {
    // Swap the off-diagonal 4 x 4 blocks, then the 2 x 2 ones in each, then the bytes.
    for (step, keep) in [
        (4usize, 0x0000_0000_ffff_ffff_u64),
        (2, 0x0000_ffff_0000_ffff),
        (1, 0x00ff_00ff_00ff_00ff),
    ] {
        let bits = 8 * step as u32;
        for c in (0..8).filter(|c| c & step == 0) {
            let (a, b) = (v[c], v[c + step]);
            v[c] = (a & keep) | ((b << bits) & !keep);
            v[c + step] = ((a >> bits) & keep) | (b & !keep);
        }
    }
    v
}

/// A packed from `[m, k]`, or from `[k, m]` with `a_t`.
fn pack_a_from(src: Src, m: usize, k: usize, a_t: bool, layout: Layout) -> Result<PackedA> {
    if src.len() != product(m, k)? {
        return Err(shape_err(&format!(
            "A has {} values, expected {m} x {k}",
            src.len()
        )));
    }
    let (data, rowsum) = pack_panels(src, m, k, a_t, layout)?;
    Ok(PackedA {
        m,
        k,
        shift: src.shift(),
        layout,
        data,
        rowsum,
    })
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

/// The bytes a packing of `rows` rows of `k` values takes, A's or B's, in either layout: rows
/// padded to panels of 8 and k to blocks of 8, or `None` on overflow. With k = 1 that is up to 64
/// bytes per input byte, so a caller that caps tensor sizes checks this first.
pub fn packed_bytes(rows: usize, k: usize) -> Option<usize> {
    rows.div_ceil(MR)
        .checked_mul(MR)?
        .checked_mul(k.div_ceil(KB))?
        .checked_mul(KB)
}

/// Packs B given row-major as `[k, n]`, in the layout of the effective level (`isa::caps`).
pub fn pack_b(b: QA, k: usize, n: usize) -> Result<PackedB> {
    pack_b_from(b, k, n, true, Layout::for_caps())
}

/// Packs B given as its transpose `[n, k]` (a weight in `[out, in]` layout), in the layout of
/// the effective level.
pub fn pack_b_transposed(b_t: QA, k: usize, n: usize) -> Result<PackedB> {
    pack_b_from(b_t, k, n, false, Layout::for_caps())
}

/// `pack_b` in a given layout, whatever the level: for tests.
#[doc(hidden)]
pub fn pack_b_with(b: QA, k: usize, n: usize, layout: Layout) -> Result<PackedB> {
    pack_b_from(b, k, n, true, layout)
}

fn pack_b_from(b: QA, k: usize, n: usize, k_major: bool, layout: Layout) -> Result<PackedB> {
    if b.len() != product(k, n)? {
        return Err(shape_err(&format!(
            "B has {} values, expected {k} x {n}",
            b.len()
        )));
    }
    // A column of B is a packed "row": with `k_major` its values sit `n` apart.
    let (data, colsum) = pack_panels(Src::Q(b), n, k, k_major, layout)?;
    Ok(PackedB {
        k,
        n,
        shift: b.shift(),
        layout,
        data,
        colsum,
    })
}

/// Packs `rows` rows of `k` values from `src`, which holds them row-major (`[rows, k]`) or,
/// with `k_major`, as `[k, rows]` (8-bit values only). Panels of `MR` rows; per k block, 8
/// bytes per row in `layout`. Padding is 0. Also returns each row's wrapping sum, padded with
/// zeros to whole panels. An f32 `src`
/// is quantised 8 values at a time straight into its row's blocks.
///
/// With `k == 0` it returns two empty buffers: `rows` then bounds no data, and `gemm` never
/// reads a k = 0 packing.
fn pack_panels(
    src: Src,
    rows: usize,
    k: usize,
    k_major: bool,
    layout: Layout,
) -> Result<(Vec<i8>, Vec<i32>)> {
    // XOR with `mask` maps a byte to its i8 value: u8 `x` to `x − 128`, i8 to itself.
    let (bytes, mask): (&[u8], u8) = match src {
        Src::Q(QA::U8(s)) => (s, 0x80),
        // SAFETY: i8 and u8 have the same size and alignment, and every bit pattern is valid
        // for both.
        Src::Q(QA::I8(s)) => (
            unsafe { std::slice::from_raw_parts(s.as_ptr().cast(), s.len()) },
            0,
        ),
        // Quantised to u8 row by row below.
        Src::Dql { .. } => (&[], 0x80),
    };
    debug_assert!(!k_major || matches!(src, Src::Q(_)));
    if k == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let kblocks = k.div_ceil(KB);
    let block_len = MR * KB;
    let panel_len = product(kblocks, block_len)?;
    let panels = rows.div_ceil(MR);
    let mut data: Vec<i8> = zeroed(product(panels, panel_len)?)?;
    let mut sums: Vec<i32> = zeroed(product(panels, MR)?)?;
    let k_fmt = BlockFmt::new(mask, layout);
    {
        let pack_panel = |(p, (dst, sum)): (usize, (&mut [i8], &mut [i32]))| {
            let live = MR.min(rows - p * MR);
            // Copied in: read through the capture, `mask` was reloaded after every store.
            let (mask, flip) = (mask, u64::from(mask) * 0x0101_0101_0101_0101);
            // Writes row `r`'s k block `kb`; padding bytes arrive as `mask`, so they map to 0.
            let mut put = |kb: usize, r: usize, raw: [u8; KB]| {
                let v = (u64::from_ne_bytes(raw) ^ flip)
                    .to_ne_bytes()
                    .map(|x| x as i8);
                put_block_row(dst, kb * block_len, r, layout, v);
            };
            if k_major {
                let fmt = k_fmt;
                for kb in 0..kblocks {
                    let block = &mut dst[kb * block_len..][..block_len];
                    let src = &bytes[kb * KB * rows + p * MR..];
                    pack_block_t(src, rows, KB.min(k - kb * KB), live, fmt, block, sum);
                }
            } else {
                // Row `r` of the panel, from its k bytes `src`.
                let mut pack_row = |r: usize, s: &mut i32, src: &[u8]| {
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
                };
                let rows = sum.iter_mut().enumerate().take(live);
                if let Src::Dql {
                    x,
                    scale,
                    zero_point,
                    neon,
                } = src
                {
                    for (r, s) in rows {
                        let x = &x[(p * MR + r) * k..][..k];
                        *s = crate::dql::quantize_blocks(x, scale, zero_point, neon, |kb, raw| {
                            put(kb, r, raw)
                        });
                    }
                } else {
                    for (r, s) in rows {
                        pack_row(r, s, &bytes[(p * MR + r) * k..][..k]);
                    }
                }
            }
        };
        // The bytes written, or the f32s read when the packing quantises.
        let work = data.len() * if matches!(src, Src::Dql { .. }) { 4 } else { 1 };
        let panels = sums.len() / MR;
        let parts = crate::par::parts(work, crate::par::Work::Bytes, panels);
        if parts > 1 {
            data.par_chunks_mut(panel_len)
                .zip(sums.par_chunks_mut(MR))
                .enumerate()
                .with_min_len(panels.div_ceil(parts))
                .for_each(pack_panel);
        } else {
            data.chunks_mut(panel_len)
                .zip(sums.chunks_mut(MR))
                .enumerate()
                .for_each(pack_panel);
        }
    }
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
    let a = pack_a_from(Src::Q(a), m, b.k, false, b.layout)?;
    let (n, len, dst) = (b.n, out.len(), Out(out.as_mut_ptr()));
    let neon = crate::isa::caps().neon;
    gemm(isa, &a, a_zero, b, b_zero, len, |i0, j0, rows, cols, t| {
        // SAFETY: rows i0..i0 + rows, columns j0..j0 + cols of `[m, n]`: inside it (`gemm`
        // checked its length), and only this tile writes them.
        unsafe { emit_i32(t, rows, cols, dst, i0 * n + j0, n, neon) }
    })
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
    let a = pack_a_from(Src::Q(a_t), m, b.k, true, b.layout)?;
    let (len, dst) = (out_t.len(), Out(out_t.as_mut_ptr()));
    gemm(isa, &a, a_zero, b, b_zero, len, |i0, j0, rows, cols, t| {
        let t: [[i32; NR]; MR] = std::array::from_fn(|r| t.row(r));
        for c in 0..cols {
            // SAFETY: column j0 + c, rows i0..i0 + rows of `[n, m]`: inside it (`gemm` checked
            // its length), and only this tile writes them.
            let col = unsafe { dst.run((j0 + c) * m + i0, rows) };
            for (d, t) in col.iter_mut().zip(&t) {
                *d = t[c];
            }
        }
    })
}

/// `out[i][j] = (Σ(a−za)(b−zb[j]) as f32) * scale[j or 0] + bias[j]`, written once: the unfused
/// graph's MatMulInteger, Cast, Mul and Add, bit for bit. `scale` (one value or one per
/// column) is the already-multiplied `a_scale * b_scale` the unfused graph's Mul uses; `out` is
/// row-major `[a.m(), b.n()]`. `a` must be packed in `b`'s layout.
#[allow(clippy::too_many_arguments)]
pub fn qgemm_f32(
    isa: Isa,
    a: &PackedA,
    a_zero: i32,
    b: &PackedB,
    b_zero: &[i32],
    scale: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
) -> Result<()> {
    let len = out.len();
    // SAFETY: `MaybeUninit<f32>` has `f32`'s layout, and only initialised values are written.
    let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), len) };
    qgemm_f32_uninit(isa, a, a_zero, b, b_zero, scale, bias, out)
}

/// `qgemm_f32` into memory not yet written, such as a `Vec`'s spare capacity: on `Ok` every
/// element of `out` holds its value, so the caller skips zero-filling a buffer it overwrites.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn qgemm_f32_uninit(
    isa: Isa,
    a: &PackedA,
    a_zero: i32,
    b: &PackedB,
    b_zero: &[i32],
    scale: &[f32],
    bias: Option<&[f32]>,
    out: &mut [MaybeUninit<f32>],
) -> Result<()> {
    let n = b.n;
    let (scale, bias) = epilogue_values(n, scale, bias)?;
    let (len, dst) = (out.len(), Out(out.as_mut_ptr()));
    let neon = crate::isa::caps().neon;
    gemm(isa, a, a_zero, b, b_zero, len, |i0, j0, rows, cols, t| {
        let tile = |v: &[f32]| -> [f32; NR] { v[j0..j0 + NR].try_into().expect("padded") };
        let (scale, bias) = (tile(&scale), bias.as_deref().map(tile));
        // SAFETY: rows i0..i0 + rows, columns j0..j0 + cols of `[m, n]`: inside it (`gemm`
        // checked its length), and only this tile writes them.
        unsafe {
            emit_f32(
                t,
                rows,
                cols,
                &scale,
                bias.as_ref(),
                dst,
                i0 * n + j0,
                n,
                neon,
            )
        }
    })
}

/// `qgemm_f32` with the result written as its transpose `[b.n(), a.m()]`: ConvInteger's
/// `[channels, positions]`, each value `qgemm_f32`'s bits. On `Ok` every element of `out_t` is
/// written, so it need not be initialised first.
#[allow(clippy::too_many_arguments)]
pub fn qgemm_f32_transposed(
    isa: Isa,
    a: &PackedA,
    a_zero: i32,
    b: &PackedB,
    b_zero: &[i32],
    scale: &[f32],
    bias: Option<&[f32]>,
    out_t: &mut [MaybeUninit<f32>],
) -> Result<()> {
    let (scale, bias) = epilogue_values(b.n, scale, bias)?;
    let (m, len, dst) = (a.m, out_t.len(), Out(out_t.as_mut_ptr()));
    let neon = crate::isa::caps().neon;
    gemm(isa, a, a_zero, b, b_zero, len, |i0, j0, rows, cols, t| {
        let tile = |v: &[f32]| -> [f32; NR] { v[j0..j0 + NR].try_into().expect("padded") };
        let (scale, bias) = (tile(&scale), bias.as_deref().map(tile));
        let mut y = [MaybeUninit::<f32>::uninit(); TILE];
        let at = Out(y.as_mut_ptr());
        // SAFETY: `y` is one whole tile at row stride NR, and only this call touches it.
        unsafe { emit_f32(t, rows, cols, &scale, bias.as_ref(), at, 0, NR, neon) };
        for c in 0..cols {
            // SAFETY: column j0 + c, rows i0..i0 + rows of `[n, m]`: inside it (`gemm` checked
            // its length), and only this tile writes them.
            let col = unsafe { dst.run((j0 + c) * m + i0, rows) };
            for (r, d) in col.iter_mut().enumerate() {
                // SAFETY: `emit_f32` wrote the tile's `rows` x `cols` values.
                d.write(unsafe { y[r * NR + c].assume_init() });
            }
        }
    })
}

/// `scale` and `bias` as one value per column, padded to whole tiles, so a tile reads 8-wide
/// arrays and its loops vectorise (padding columns are never written); `Err` unless `scale`
/// holds 1 or `n` values and `bias` `n`.
fn epilogue_values(
    n: usize,
    scale: &[f32],
    bias: Option<&[f32]>,
) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
    if scale.len() != 1 && scale.len() != n {
        return Err(shape_err(&format!(
            "{} scales for {n} columns",
            scale.len()
        )));
    }
    if let Some(bias) = bias.filter(|b| b.len() != n) {
        return Err(shape_err(&format!(
            "{} bias values for {n} columns",
            bias.len()
        )));
    }
    let padded = |v: &[f32]| -> Result<Vec<f32>> {
        let mut p = zeroed(product(n.div_ceil(NR), NR)?)?;
        for (j, d) in p.iter_mut().take(n).enumerate() {
            *d = v[if v.len() == 1 { 0 } else { j }];
        }
        Ok(p)
    };
    Ok((padded(scale)?, bias.map(padded).transpose()?))
}

/// Writes the first `rows` rows of `t`'s exact sums to `cols` elements each, row `r` from
/// `start + r * stride` of `dst`: as NEON rows when `neon` (`caps()` read once by the caller).
///
/// # Safety
/// Those elements lie inside the output, and no other thread touches them meanwhile.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn emit_i32(
    t: &Tile,
    rows: usize,
    cols: usize,
    dst: Out<i32>,
    start: usize,
    stride: usize,
    neon: bool,
) {
    #[cfg(target_arch = "aarch64")]
    if neon {
        for r in 0..rows {
            // SAFETY: the caller's contract.
            let row = unsafe { dst.run(start + r * stride, cols) };
            let [lo, hi] = t.row_neon::<true>(r);
            // SAFETY: a whole row has NR = 8 elements, two stores of 4.
            match <&mut [i32; NR]>::try_from(&mut *row) {
                Ok(whole) => unsafe {
                    use core::arch::aarch64::vst1q_s32;
                    vst1q_s32(whole.as_mut_ptr(), lo);
                    vst1q_s32(whole.as_mut_ptr().add(4), hi);
                },
                Err(_) => put_part(row, &neon::to_array([lo, hi])),
            }
        }
        return;
    }
    let _ = neon;
    for r in 0..rows {
        // SAFETY: the caller's contract.
        let row = unsafe { dst.run(start + r * stride, cols) };
        put_row(row, &t.row(r));
    }
}

/// `emit_i32` for `qgemm_f32`: each sum as `bias + (sum as f32) * scale`, or
/// `(sum as f32) * scale` with no bias (adding 0 would turn a -0 into +0). `bias + y` gives
/// the unfused Add's bits in either operand order but one: when both are NaN, IEEE keeps the
/// first one's payload. This is the order the fast path had before Task 3; `to_float`'s Add
/// takes `y + bias`.
///
/// # Safety
/// As `emit_i32`'s.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn emit_f32(
    t: &Tile,
    rows: usize,
    cols: usize,
    scale: &[f32; NR],
    bias: Option<&[f32; NR]>,
    dst: Out<MaybeUninit<f32>>,
    start: usize,
    stride: usize,
    neon: bool,
) {
    #[cfg(target_arch = "aarch64")]
    if neon {
        // SAFETY: the caller's contract. One loop per case: an `Option` tested per row became
        // a select of both sums (about 1 ns per tile at k = 384 on an M2), and B zero points
        // that are all 0 (symmetric weights) skip their term (RF-DETR int8's shapes ran
        // 1.01x).
        unsafe {
            use neon::emit_f32 as f;
            let (z, b) = (t.zb != [0; NR], bias.unwrap_or(scale));
            match (bias.is_some(), z) {
                (true, true) => f::<true, true>(t, rows, cols, scale, b, dst, start, stride),
                (true, false) => f::<true, false>(t, rows, cols, scale, b, dst, start, stride),
                (false, true) => f::<false, true>(t, rows, cols, scale, b, dst, start, stride),
                (false, false) => f::<false, false>(t, rows, cols, scale, b, dst, start, stride),
            }
        }
        return;
    }
    let _ = neon;
    for r in 0..rows {
        let t = t.row(r);
        let y: [f32; NR] = match bias {
            Some(b) => std::array::from_fn(|c| b[c] + t[c] as f32 * scale[c]),
            None => std::array::from_fn(|c| t[c] as f32 * scale[c]),
        };
        // SAFETY: the caller's contract.
        let row = unsafe { dst.run(start + r * stride, cols) };
        put_row(row, &y.map(MaybeUninit::new));
    }
}

/// `row = v[..row.len()]`: a whole row is one fixed-size store. A run-time length calls
/// `memcpy` per row, so the partial rows of edge tiles go through a separate cold function
/// (inline, LLVM merged both into one `memcpy` call: about 22 ns per tile).
fn put_row<T: Copy>(row: &mut [T], v: &[T; NR]) {
    match <&mut [T; NR]>::try_from(&mut *row) {
        Ok(whole) => *whole = *v,
        Err(_) => put_part(row, v),
    }
}

#[cold]
#[inline(never)]
fn put_part<T: Copy>(row: &mut [T], v: &[T; NR]) {
    row.copy_from_slice(&v[..row.len()]);
}

/// The output, shared by the tiles that write disjoint parts of it.
struct Out<T>(*mut T);

impl<T> Clone for Out<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for Out<T> {}

// SAFETY: every tile writes only its own (row, column) elements, so no two threads touch one.
unsafe impl<T: Send> Send for Out<T> {}
unsafe impl<T: Send> Sync for Out<T> {}

impl<T> Out<T> {
    /// The `len` elements from `start`.
    ///
    /// # Safety
    /// They lie inside the output, and no other thread touches them while the slice lives.
    unsafe fn run<'a>(self, start: usize, len: usize) -> &'a mut [T] {
        // SAFETY: the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

/// A finished tile: the kernel's sums `Σa'b'` and the terms that correct them.
struct Tile<'a> {
    acc: &'a [i32; TILE],
    rowsum: [i32; MR],
    zb: [i32; NR],
    colterm: [i32; NR],
}

impl Tile<'_> {
    /// Row `r`'s exact sums, `Σa'b' − zb·Σa' + colterm`, wrapping. Rows past the tile's own
    /// give values no one reads.
    #[inline(always)]
    fn row(&self, r: usize) -> [i32; NR] {
        let (acc, s) = (&self.acc.as_chunks::<NR>().0[r], self.rowsum[r]);
        std::array::from_fn(|c| {
            acc[c]
                .wrapping_sub(self.zb[c].wrapping_mul(s))
                .wrapping_add(self.colterm[c])
        })
    }

    /// `row(r)` as two NEON halves, columns 0-3 and 4-7: `(acc + colterm) − zb·s`, which NEON's
    /// wrapping lanes give bit for bit (LLVM made `row`'s closures half scalar: about 0.45 ns
    /// per output in `qgemm_f32`). `ZB` false says every `zb` is 0, and drops that term.
    #[cfg(target_arch = "aarch64")]
    #[inline(always)]
    fn row_neon<const ZB: bool>(&self, r: usize) -> [core::arch::aarch64::int32x4_t; 2] {
        use core::arch::aarch64::*;
        let acc = &self.acc.as_chunks::<NR>().0[r];
        // SAFETY: each load reads 4 of an 8-value array.
        unsafe {
            let s = vdupq_n_s32(self.rowsum[r]);
            let half = |h: usize| {
                let sum = vaddq_s32(
                    vld1q_s32(acc.as_ptr().add(4 * h)),
                    vld1q_s32(self.colterm.as_ptr().add(4 * h)),
                );
                if ZB {
                    vmlsq_s32(sum, vld1q_s32(self.zb.as_ptr().add(4 * h)), s)
                } else {
                    sum
                }
            };
            [half(0), half(1)]
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;
    use std::mem::MaybeUninit;

    use super::{NR, Out, Tile, put_part};

    /// `super::emit_f32`'s NEON rows, adding `bias` when `BIAS`; `ZB` as `Tile::row_neon`'s.
    ///
    /// # Safety
    /// As `super::emit_f32`'s.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) unsafe fn emit_f32<const BIAS: bool, const ZB: bool>(
        t: &Tile,
        rows: usize,
        cols: usize,
        scale: &[f32; NR],
        bias: &[f32; NR],
        dst: Out<MaybeUninit<f32>>,
        start: usize,
        stride: usize,
    ) {
        // SAFETY: each load reads 4 of an 8-value array; each store writes 4 of a whole row.
        unsafe {
            let sc = [vld1q_f32(scale.as_ptr()), vld1q_f32(scale.as_ptr().add(4))];
            let bi = [vld1q_f32(bias.as_ptr()), vld1q_f32(bias.as_ptr().add(4))];
            for r in 0..rows {
                let [lo, hi] = t.row_neon::<ZB>(r);
                let mut y = [
                    vmulq_f32(vcvtq_f32_s32(lo), sc[0]),
                    vmulq_f32(vcvtq_f32_s32(hi), sc[1]),
                ];
                if BIAS {
                    y = [vaddq_f32(bi[0], y[0]), vaddq_f32(bi[1], y[1])];
                }
                let row = dst.run(start + r * stride, cols);
                match <&mut [MaybeUninit<f32>; NR]>::try_from(&mut *row) {
                    Ok(whole) => {
                        let p = whole.as_mut_ptr().cast::<f32>();
                        vst1q_f32(p, y[0]);
                        vst1q_f32(p.add(4), y[1]);
                    }
                    Err(_) => {
                        let mut v = [0f32; NR];
                        vst1q_f32(v.as_mut_ptr(), y[0]);
                        vst1q_f32(v.as_mut_ptr().add(4), y[1]);
                        put_part(row, &v.map(MaybeUninit::new));
                    }
                }
            }
        }
    }

    /// `pack_a_t_tiles`'s block: columns `c < cols` of 8 rows at `col[c * stride..][..8]` (the
    /// rest padding, 0), each byte XOR `mask` as i8, written as 8 rows of 8 k values in `layout`
    /// to `block`, each row's sum added to `sum`: `transpose8`'s and the scalar loop's bytes.
    ///
    /// # Safety
    /// The host has NEON (`caps().neon`).
    #[inline(always)]
    pub(super) unsafe fn pack_block(
        col: &[u8],
        stride: usize,
        cols: usize,
        mask: u8,
        layout: super::Layout,
        block: &mut [i8],
        sum: &mut [i32],
    ) {
        assert!(
            cols >= 1
                && col.len() >= (cols - 1) * stride + NR
                && block.len() == 64
                && sum.len() == NR
        );
        // SAFETY: column `c < cols` reads `col[c * stride..][..8]`, inside `col` (asserted);
        // the stores write `block`'s 64 bytes and `sum`'s 8 values.
        unsafe {
            let m = vdup_n_u8(mask);
            let r: [uint8x8_t; 8] = std::array::from_fn(|c| {
                if c < cols {
                    veor_u8(vld1_u8(col.as_ptr().add(c * stride)), m)
                } else {
                    vdup_n_u8(0)
                }
            });
            let mut s16 = vdupq_n_s16(0);
            for v in r {
                s16 = vaddw_s8(s16, vreinterpret_s8_u8(v));
            }
            let sp = sum.as_mut_ptr();
            vst1q_s32(sp, vaddw_s16(vld1q_s32(sp), vget_low_s16(s16)));
            vst1q_s32(sp.add(4), vaddw_high_s16(vld1q_s32(sp.add(4)), s16));
            // Bytes, then 16-bit pairs, then 32-bit halves: row `i` is `rows[i]`.
            let b = [
                vtrn_u8(r[0], r[1]),
                vtrn_u8(r[2], r[3]),
                vtrn_u8(r[4], r[5]),
                vtrn_u8(r[6], r[7]),
            ];
            let h = vreinterpret_u16_u8;
            let c = [
                vtrn_u16(h(b[0].0), h(b[1].0)),
                vtrn_u16(h(b[0].1), h(b[1].1)),
                vtrn_u16(h(b[2].0), h(b[3].0)),
                vtrn_u16(h(b[2].1), h(b[3].1)),
            ];
            let w = vreinterpret_u32_u16;
            let d = [
                vtrn_u32(w(c[0].0), w(c[2].0)),
                vtrn_u32(w(c[1].0), w(c[3].0)),
                vtrn_u32(w(c[0].1), w(c[2].1)),
                vtrn_u32(w(c[1].1), w(c[3].1)),
            ];
            let pair = |a: uint32x2_t, b: uint32x2_t| vcombine_u32(a, b);
            let q = [
                pair(d[0].0, d[1].0),
                pair(d[2].0, d[3].0),
                pair(d[0].1, d[1].1),
                pair(d[2].1, d[3].1),
            ];
            let out = match layout {
                super::Layout::Mmla8 => q,
                super::Layout::Dot4 => [
                    vuzp1q_u32(q[0], q[1]),
                    vuzp1q_u32(q[2], q[3]),
                    vuzp2q_u32(q[0], q[1]),
                    vuzp2q_u32(q[2], q[3]),
                ],
            };
            let p = block.as_mut_ptr().cast::<u8>();
            for (i, v) in out.into_iter().enumerate() {
                vst1q_u8(p.add(16 * i), vreinterpretq_u8_u32(v));
            }
        }
    }

    /// Two halves as one row.
    #[inline(always)]
    pub(super) fn to_array([lo, hi]: [int32x4_t; 2]) -> [i32; NR] {
        let mut v = [0; NR];
        // SAFETY: two stores of 4 into an 8-value array.
        unsafe {
            vst1q_s32(v.as_mut_ptr(), lo);
            vst1q_s32(v.as_mut_ptr().add(4), hi);
        }
        v
    }
}

/// `(a − a_zero)·(b − b_zero)`: each finished tile goes to `emit(i0, j0, rows, cols, tile)`
/// once, `tile.row(r)[c]` being row i0 + r, column j0 + c, from whichever thread computed it.
/// `out_len` is the length of the output `emit` writes, checked to be m x n.
fn gemm(
    isa: Isa,
    a: &PackedA,
    a_zero: i32,
    b: &PackedB,
    b_zero: &[i32],
    out_len: usize,
    emit: impl Fn(usize, usize, usize, usize, &Tile) + Sync,
) -> Result<()> {
    let (m, k, n) = (a.m, b.k, b.n);
    if a.k != k {
        return Err(shape_err(&format!("A has k = {}, B has k = {k}", a.k)));
    }
    if a.layout != b.layout {
        return Err(shape_err(&format!(
            "A is packed {:?}, B {:?}",
            a.layout, b.layout
        )));
    }
    if out_len != product(m, n)? {
        return Err(shape_err(&format!(
            "out has {out_len} values, expected {m} x {n}"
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
    let (mp, np) = (m.div_ceil(MR), n.div_ceil(NR));
    let tile_size = |p: usize, q: usize| (MR.min(m - p * MR), NR.min(n - q * NR));
    if k == 0 {
        // Every sum is empty: 0.
        for p in 0..mp {
            for q in 0..np {
                let (rows, cols) = tile_size(p, q);
                let tile = Tile {
                    acc: &[0; TILE],
                    rowsum: [0; MR],
                    zb: [0; NR],
                    colterm: [0; NR],
                };
                emit(p * MR, q * NR, rows, cols, &tile);
            }
        }
        return Ok(());
    }
    // The ISA's own kernel when it reads B's layout, else that layout's scalar reader; decided
    // once per call, not per tile.
    let isa = match (runnable(isa, Isa::is_supported), b.layout) {
        (Isa::I8mm, Layout::Mmla8) => Isa::I8mm,
        (Isa::Dotprod, Layout::Dot4) => Isa::Dotprod,
        _ => Isa::Scalar,
    };

    // Wrapping i32 is arithmetic mod 2^32, so `k` truncated to 32 bits is exact here.
    let za = a_zero.wrapping_sub(a.shift);
    // Padded to whole tiles with zeros, so a tile reads them as 8-wide arrays.
    let zb: Vec<i32> = (0..np * NR)
        .map(
            |j| match b_zero.get(if b_zero.len() == 1 { 0 } else { j }) {
                Some(&z) if j < n => z.wrapping_sub(b.shift),
                _ => 0,
            },
        )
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
    let (a_panel, b_panel) = (a.data.len() / mp, b.data.len() / np);
    let group = b.layout.group();
    // Tile (p, q)'s sum over k blocks k0..k0 + kc, into `acc` when `k0` is 0, else onto it.
    let sum = |p: usize, q: usize, k0: usize, kc: usize, acc: &mut [i32; TILE]| {
        let span = kc.min(kblocks - k0) * MR * KB;
        let a = &a.data[p * a_panel + k0 * MR * KB..][..span];
        let b = &b.data[q * b_panel + k0 * NR * KB..][..span];
        let rows = MR.min(m - p * MR);
        kernel(isa, group, rows, span / (MR * KB), a, b, acc, k0 == 0);
    };
    // Tile (p, q)'s sum and its zero-point terms, emitted.
    let store = |p: usize, q: usize, acc: &[i32; TILE]| {
        let (i0, j0) = (p * MR, q * NR);
        let (rows, cols) = tile_size(p, q);
        let tile = |v: &[i32]| -> [i32; NR] { v[j0..j0 + NR].try_into().expect("padded") };
        let tile = Tile {
            acc,
            rowsum: a.rowsum[i0..i0 + MR].try_into().expect("padded"),
            zb: tile(&zb),
            colterm: tile(&colterm),
        };
        emit(i0, j0, rows, cols, &tile);
    };
    // Row panels `ps` by column panels `qs`. SMMLA and the scalar reader: one tile at a time
    // over all of k, row panels in `A_BLOCK` blocks, each block across the columns.
    // SDOT: MLAS-sized blocks of 3 x 16 tiles, each summed k block by k block, a row panel
    // across the columns (not MLAS's loop order; see `DOT_PANELS_M`).
    let run = |ps: Range<usize>, qs: Range<usize>| {
        if isa != Isa::Dotprod {
            let mut acc = [0i32; TILE];
            let pb = (A_BLOCK / a_panel).max(1);
            for p0 in ps.clone().step_by(pb) {
                for q in qs.clone() {
                    for p in p0..(p0 + pb).min(ps.end) {
                        sum(p, q, 0, kblocks, &mut acc);
                        store(p, q, &acc);
                    }
                }
            }
            return;
        }
        let mut acc = [[0i32; TILE]; DOT_PANELS_M * DOT_PANELS_N];
        for q0 in qs.clone().step_by(DOT_PANELS_N) {
            let qb = q0..(q0 + DOT_PANELS_N).min(qs.end);
            for p0 in ps.clone().step_by(DOT_PANELS_M) {
                let pb = p0..(p0 + DOT_PANELS_M).min(ps.end);
                let tiles = || pb.clone().flat_map(|p| qb.clone().map(move |q| (p, q)));
                for k0 in (0..kblocks).step_by(DOT_BLOCKS_K) {
                    for ((p, q), acc) in tiles().zip(&mut acc) {
                        sum(p, q, k0, DOT_BLOCKS_K, acc);
                    }
                }
                for ((p, q), acc) in tiles().zip(&acc) {
                    store(p, q, acc);
                }
            }
        }
    };
    let (row_parts, col_parts) = grid(m, k, n, rayon::current_num_threads());
    if row_parts * col_parts == 1 {
        run(0..mp, 0..np);
    } else {
        // The split never changes a value: every output is one tile's exact integer sum,
        // emitted once.
        (0..row_parts * col_parts).into_par_iter().for_each(|part| {
            let rows = crate::sgemm::part(mp, row_parts, part / col_parts);
            let blocks = crate::sgemm::part(np.div_ceil(COL_ALIGN), col_parts, part % col_parts);
            run(
                rows,
                blocks.start * COL_ALIGN..(blocks.end * COL_ALIGN).min(np),
            );
        });
    }
    Ok(())
}

/// How `gemm` splits an `[m, k] x [k, n]` product over `threads` pool threads: `(row parts,
/// column parts)`, rows in whole row panels and columns in `COL_ALIGN`-panel blocks; `(1, 1)`
/// runs it on the calling thread.
///
/// `MlasGemmBatch`'s 1-D split: `par::parts_for` parts (about one per floor of multiply-adds,
/// up to `PARTS_PER_THREAD` per thread rather than MLAS's one, so rayon can even out cores of
/// unequal speed), over 16-column blocks when C is wider than tall, else over its rows. Up to
/// `SMALL_M` rows, when that split leaves fewer than `MIN_PARTS_PER_THREAD` parts per thread
/// (a short, narrow C), the other axis is split too.
fn grid(m: usize, k: usize, n: usize, threads: usize) -> (usize, usize) {
    let macs = m.saturating_mul(n).saturating_mul(k);
    let target = crate::par::parts_for(macs, crate::par::Work::Macs, usize::MAX, threads);
    if target <= 1 {
        return (1, 1);
    }
    let (mp, blocks) = (m.div_ceil(MR), n.div_ceil(NR).div_ceil(COL_ALIGN));
    let (mut rows, mut cols) = if n > m {
        (1, target.min(blocks))
    } else {
        (target.min(mp), 1)
    };
    let want = target.min(threads.saturating_mul(MIN_PARTS_PER_THREAD));
    if m <= SMALL_M && rows * cols < want {
        if cols == 1 {
            cols = want.div_ceil(rows).min(blocks);
        } else {
            rows = want.div_ceil(cols).min(mp);
        }
    }
    (rows, cols)
}

/// `isa` when `supported` says the host runs it, else `Isa::Scalar`.
fn runnable(isa: Isa, supported: impl Fn(Isa) -> bool) -> Isa {
    if supported(isa) { isa } else { Isa::Scalar }
}

/// `acc[r * NR + c] = Σ a'[r]·b'[c]` (`+=` unless `first`, which only SDOT's k blocking
/// clears), wrapping, over `kblocks` packed blocks of one A and one B panel in the layout of
/// `group` bytes; rows from `rows` on may be skipped.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "aarch64"), allow(unused_variables))]
fn kernel(
    isa: Isa,
    group: usize,
    rows: usize,
    kblocks: usize,
    a: &[i8],
    b: &[i8],
    acc: &mut [i32; TILE],
    first: bool,
) {
    debug_assert!(first || isa == Isa::Dotprod);
    match isa {
        // SAFETY: `gemm` keeps Dotprod (for a `Dot4` B) and I8mm (for `Mmla8`) only when
        // `is_supported` says `isa::caps`, which never exceeds what was detected, has them.
        #[cfg(target_arch = "aarch64")]
        Isa::Dotprod => unsafe { dotprod::tile(rows, kblocks, a, b, acc, first) },
        #[cfg(target_arch = "aarch64")]
        Isa::I8mm => unsafe { i8mm::tile(kblocks, a, b, acc) },
        _ if group == 8 => scalar::tile::<8>(kblocks, a, b, acc),
        _ => scalar::tile::<4>(kblocks, a, b, acc),
    }
}

#[cfg(test)]
mod tests {
    use super::{COL_ALIGN, Isa, MR, NR, grid, runnable};
    use crate::par::{PARTS_PER_THREAD, Work, floor};

    /// A host missing an ISA runs the scalar kernel instead of it.
    #[test]
    fn a_host_missing_isa_is_downgraded_to_scalar() {
        for isa in [Isa::Scalar, Isa::Dotprod, Isa::I8mm] {
            assert_eq!(runnable(isa, |_| true), isa);
            assert_eq!(runnable(isa, |i| i == Isa::Scalar), Isa::Scalar);
        }
    }

    /// Up to 300 rows, a product big enough to split gets at least 2 parts per thread wherever
    /// its row panels and column blocks allow, and never more parts than either axis holds.
    #[test]
    fn small_m_grid_gives_each_thread_two_parts() {
        for threads in [2, 8, 10] {
            for m in (1..=300).step_by(13) {
                for (k, n) in [(4096, 8), (4096, 40), (384, 40), (1024, 1024), (256, 520)] {
                    let (rows, cols) = grid(m, k, n, threads);
                    let (mp, blocks) = (m.div_ceil(MR), n.div_ceil(NR).div_ceil(COL_ALIGN));
                    let label = format!("m={m} k={k} n={n} {threads} threads: {rows} x {cols}");
                    assert!(rows <= mp && cols <= blocks, "{label}");
                    let macs = m * k * n;
                    if macs < 2 * floor(Work::Macs) {
                        assert_eq!((rows, cols), (1, 1), "{label}");
                        continue;
                    }
                    let target = (macs / floor(Work::Macs)).min(threads * PARTS_PER_THREAD);
                    let want = target.min(2 * threads).min(mp * blocks);
                    assert!(rows * cols >= want, "{label}: want {want}");
                }
            }
        }
    }
}
