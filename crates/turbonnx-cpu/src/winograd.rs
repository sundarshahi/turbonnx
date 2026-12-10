//! Winograd F(2x2, 3x3) for dense 3x3 convolutions over NCHW f32 (G-R13): every 2x2 block of
//! outputs ("tile") from a 4x4 block of inputs in 16 products instead of 36.
//!
//! - The weights go through `G g G^T` once, at load (`winograd_pack`): 16 matrices
//!   `U[xi][c_out, c_in]`.
//! - A run takes the tiles a block at a time. Each input tile goes through `B^T d B` into 16
//!   matrices `V[xi][c_in, tiles]`; the 16 products `U[xi] . V[xi]` run on `Sgemm`; each output
//!   tile is `A^T M A` of its 16 products, then the bias, `z` and the activation, in the order of
//!   `Epilogue::apply_rows`.
//! - The transforms are additions and subtractions only, in one fixed order per value: the NEON
//!   arm (four tiles per vector, at the `neon` ISA level and above) and the portable one give the
//!   same bits (X-R4). `Sgemm`'s bits depend on its call's shape alone, and the blocks depend on
//!   the conv's shape alone, so neither the thread count nor the level changes a bit.
//! - Blocks hold `block_tiles` tiles. A worker's whole working set (the 16 products' inputs
//!   and outputs, the four padded input rows a block row reads, and the B panel `Sgemm` copies
//!   for a product: `winograd_working_set`) is at most 256 KiB per thread: G-R8's N1-sized
//!   blocking, a quarter of Neoverse N1's private 1 MiB L2. A conv whose blocks would hold fewer
//!   than `MIN_TILES` tiles is outside the class and takes im2col: the census's 256-channel classes
//!   (5 to 8 tiles) measured 0.78-1.07x of im2col at 1 thread, under G-R13's 1.15x.
//!   Rejected: 32 KiB (N1's L1 share), 1 to 7 tiles a block, measured 0.13-0.60x of im2col at
//!   1 thread on every census class (G1 Task 7 fix round 1).
//!
//! The values differ from the direct sum's by the transforms' roundings (F(2,3) multiplies the
//! error by a small constant; X-R21 rejected F(4,3) for its larger growth).

use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use turbonnx_core::{Result, TurbonnxError};

use crate::conv2d::Conv2dGeom;
use crate::{Epilogue, MatA, MatB, Sgemm};

/// The 16 transformed weight matrices `U[xi] = (G g G^T)[xi]`, each `[c_out, c_in]` row-major:
/// `Sgemm`'s A, read in place.
///
/// Not a `PackedF32`: that type is a packed B, and `Sgemm` packs B only. U is the A of
/// `U[xi] . V[xi]`, which `Sgemm` reads row-major in place, so plain rows are already its
/// fastest form. Making U a B would mean computing `V^T . U^T`, with the block's tiles as the
/// rows and the output tiles transposed after: more work for no gain.
#[derive(Debug)]
pub struct WinogradWeights {
    c_out: usize,
    c_in: usize,
    u: Vec<f32>,
}

impl WinogradWeights {
    pub fn c_out(&self) -> usize {
        self.c_out
    }

    pub fn c_in(&self) -> usize {
        self.c_in
    }

    /// Bytes held.
    pub fn bytes(&self) -> usize {
        self.u.len() * 4
    }
}

fn shape_err(what: impl std::fmt::Display) -> TurbonnxError {
    TurbonnxError::Shape(format!("winograd: {what}"))
}

/// Whether a conv of geometry `g` (`g.c` its input channels), `c_out` output channels and
/// `group` groups takes Winograd (G-R13): a 3x3 kernel at stride 1 and dilation 1, one group,
/// at least 32 input and output channels and few enough that one tile fits the working set
/// (`block_tiles`), an output of at least 8x8, and no negative leading pad. Whether the node
/// feeds a dynamic quantize is the caller's to check.
pub fn winograd_applies(g: &Conv2dGeom, c_out: usize, group: usize) -> bool {
    g.kh == 3
        && g.kw == 3
        && g.sh == 1
        && g.sw == 1
        && g.dh == 1
        && g.dw == 1
        && group == 1
        && g.c >= 32
        && c_out >= 32
        && block_tiles(g.c, c_out) > 0
        && g.oh >= 8
        && g.ow >= 8
        && g.pad_top >= 0
        && g.pad_left >= 0
}

/// `G g G^T` for each `[c_out, c_in, 3, 3]` filter of `w`. `Err` when `w` is not that long or
/// the packing cannot be allocated.
pub fn winograd_pack(w: &[f32], c_out: usize, c_in: usize) -> Result<WinogradWeights> {
    let filters = c_out
        .checked_mul(c_in)
        .filter(|&f| f.checked_mul(16).is_some())
        .ok_or_else(|| shape_err(format!("{c_out} x {c_in} overflows")))?;
    if block_tiles(c_in, c_out) == 0 {
        return Err(shape_err(format!(
            "{c_in} + {c_out} channels leave blocks under {MIN_TILES} tiles in 256 KiB"
        )));
    }
    if Some(w.len()) != filters.checked_mul(9) {
        return Err(shape_err(format!(
            "W has {} values, expected {c_out} x {c_in} x 3 x 3",
            w.len()
        )));
    }
    let mut u = Vec::new();
    u.try_reserve_exact(16 * filters)
        .map_err(|_| shape_err("cannot allocate the packed weights"))?;
    u.resize(16 * filters, 0.0);
    // Blocks of filters through a small buffer: writing each filter's 16 values straight to 16
    // planes a power of two apart thrashed the cache (94 ns a filter at 64 x 64, G1 Task 7).
    const BLOCK: usize = 64;
    let mut buf = [[0.0f32; BLOCK]; 16];
    for (b, block) in w.as_chunks::<9>().0.chunks(BLOCK).enumerate() {
        for (f, g) in block.iter().enumerate() {
            // G g: rows g0, (g0 + g1 + g2) / 2, (g0 - g1 + g2) / 2, g2, of three columns each.
            let mut gg = [[0.0f32; 3]; 4];
            for j in 0..3 {
                let (a, b, c) = (g[j], g[3 + j], g[6 + j]);
                gg[0][j] = a;
                gg[1][j] = 0.5 * (a + b + c);
                gg[2][j] = 0.5 * (a - b + c);
                gg[3][j] = c;
            }
            // (G g) G^T, the same on each row.
            for (i, r) in gg.iter().enumerate() {
                let row = [
                    r[0],
                    0.5 * (r[0] + r[1] + r[2]),
                    0.5 * (r[0] - r[1] + r[2]),
                    r[2],
                ];
                for (j, v) in row.into_iter().enumerate() {
                    buf[i * 4 + j][f] = v;
                }
            }
        }
        let f0 = b * BLOCK;
        for (xi, vals) in buf.iter().enumerate() {
            u[xi * filters + f0..][..block.len()].copy_from_slice(&vals[..block.len()]);
        }
    }
    Ok(WinogradWeights { c_out, c_in, u })
}

/// A worker's buffers for blocks of `tb` tiles, in values: the 16 products' inputs `V`
/// (`16 c_in tb`), their outputs `M` (`16 c_out tb`), and four padded input rows of `2 tb + 2`.
fn buffers(c_in: usize, c_out: usize, tb: usize) -> [usize; 3] {
    let per = |c: usize| c.saturating_mul(16).saturating_mul(tb);
    [
        per(c_in),
        per(c_out),
        tb.saturating_mul(8).saturating_add(8),
    ]
}

/// The values of the B panel a product's `Sgemm` copies (an untransposed plain B: one panel of
/// 16 columns, at most `k` = `c_in` rows), counted against the worker's 256 KiB.
fn sgemm_panel(c_in: usize) -> usize {
    c_in.saturating_mul(16)
}

/// The bytes of a worker's working set for a `c_in -> c_out` conv, its buffers (`buffers`) and
/// the `Sgemm` B panel (`sgemm_panel`), or `None` outside the class (`block_tiles` 0). The probe
/// tests use to check the 256 KiB bound.
#[doc(hidden)]
pub fn winograd_working_set(c_in: usize, c_out: usize) -> Option<usize> {
    let tb = block_tiles(c_in, c_out);
    (tb > 0).then(|| {
        (buffers(c_in, c_out, tb).iter().sum::<usize>() + sgemm_panel(c_in)) * size_of::<f32>()
    })
}

/// The fewest tiles a block may hold. At 256 KiB, 128 -> 256 (10 tiles) measured 1.24x of
/// im2col at 1 thread; 256 -> 64 (8), 256 -> 256 (7) and 256 -> 512 (5) 1.03x, 1.07x and 0.78x
/// (G1 Task 7 fix round 1): each of the 16 products is then too narrow an `Sgemm`.
const MIN_TILES: usize = 10;

/// Tiles per block: the most whose buffers (`buffers`) and `Sgemm` panel fit 256 KiB, with one
/// product's `c_in x tiles` inputs within 8 KiB, at most 256, a multiple of 16 (`Sgemm`'s panel)
/// from 16 up; 0 below `MIN_TILES`. The shape alone sets it, never the thread count. (512 KiB
/// measured 1.3-1.8x slower on 32-channel convs and AuraFace's 64- and 128-channel ones at 1
/// thread, and no faster elsewhere; 32 KiB 2-7x slower than im2col: G1 Task 7.)
fn block_tiles(c_in: usize, c_out: usize) -> usize {
    const VALUES: usize = (256 << 10) / size_of::<f32>();
    // `buffers` is `per_tile * tb + 8` values.
    let per_tile = c_in
        .saturating_add(c_out)
        .saturating_mul(16)
        .saturating_add(8);
    let room = VALUES.saturating_sub(8).saturating_sub(sgemm_panel(c_in));
    let tb = (room / per_tile).min(2048 / c_in.max(1)).min(256);
    match tb {
        16.. => tb / 16 * 16,
        MIN_TILES.. => tb,
        _ => 0,
    }
}

/// The conv's output, a block of tiles at a time.
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: each block writes only its own tiles' outputs (see `run_block`), and `out` outlives
// the call.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

/// The conv with Winograd F(2x2, 3x3): `x` `[n, c_in, h, w]`, `out` `[n, c_out, oh, ow]`, each
/// output `act(sum + bias[c] + z)` (`z` as long as `out`), as `depthwise_conv2d_f32` and
/// `Epilogue::apply_rows`.
///
/// `Err` when `g` is outside `winograd_applies` or a length does not match.
pub fn winograd_3x3_f32(
    x: &[f32],
    w: &WinogradWeights,
    bias: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: &Epilogue,
    out: &mut [f32],
) -> Result<()> {
    let len = out.len();
    // SAFETY: `MaybeUninit<f32>` has `f32`'s layout, and only initialised values are written.
    let out = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast(), len) };
    winograd_3x3_f32_uninit(x, w, bias, z, g, ep, out)
}

/// `winograd_3x3_f32` into memory not yet written, such as a `Vec`'s spare capacity: on `Ok`
/// every element of `out` holds its value, so the caller skips zero-filling it.
pub fn winograd_3x3_f32_uninit(
    x: &[f32],
    w: &WinogradWeights,
    bias: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: &Epilogue,
    out: &mut [std::mem::MaybeUninit<f32>],
) -> Result<()> {
    let (c_in, c_out) = (w.c_in, w.c_out);
    if !winograd_applies(g, c_out, 1) || g.c != c_in {
        return Err(shape_err(format!(
            "{g:?} with {c_out} outputs is not its class"
        )));
    }
    let mul = |a: usize, b: usize| a.checked_mul(b);
    let x_len = mul(g.h, g.w)
        .and_then(|p| mul(p, c_in))
        .and_then(|p| mul(p, g.n));
    let out_plane = mul(g.oh, g.ow);
    let out_len = out_plane
        .and_then(|p| mul(p, c_out))
        .and_then(|p| mul(p, g.n));
    let (ty, tx) = (g.oh.div_ceil(2), g.ow.div_ceil(2));
    // The padded columns a tile row reads (`2 tx + 2`) must be addressable.
    let cols_ok =
        (2 * tx).checked_add(2).is_some() && g.w.checked_add(g.pad_left as usize).is_some();
    if x_len != Some(x.len()) || out_len != Some(out.len()) || !cols_ok {
        return Err(shape_err(format!(
            "x ({}) or out ({}) does not match {g:?}",
            x.len(),
            out.len()
        )));
    }
    if bias.is_some_and(|b| b.len() != c_out) || z.is_some_and(|z| z.len() != out.len()) {
        return Err(shape_err("bias or z does not match the output"));
    }
    ep.check_channels(c_out)?;
    let tiles = ty * tx;
    let tb = block_tiles(c_in, c_out);
    let blocks = tiles.div_ceil(tb);
    let units = g.n * blocks;
    if units == 0 {
        return Ok(());
    }
    let job = Job {
        x,
        w,
        bias,
        z,
        g,
        ep,
        tb,
        tiles: (ty, tx),
        units,
        out: OutPtr(out.as_mut_ptr().cast()),
    };
    let threads = rayon::current_num_threads();
    let macs = units
        .saturating_mul(tb)
        .saturating_mul(16)
        .saturating_mul(c_in)
        .saturating_mul(c_out);
    let workers = crate::par::parts(macs, crate::par::Work::Macs, units.min(threads));
    // Products split over threads only while blocks alone leave threads idle.
    let inner = units < threads;
    let next = AtomicUsize::new(0);
    if workers > 1 {
        (0..workers)
            .into_par_iter()
            .try_for_each(|_| job.worker(&next, inner))
    } else {
        job.worker(&next, inner)
    }
}

struct Job<'a> {
    x: &'a [f32],
    w: &'a WinogradWeights,
    bias: Option<&'a [f32]>,
    z: Option<&'a [f32]>,
    g: &'a Conv2dGeom,
    ep: &'a Epilogue,
    tb: usize,
    tiles: (usize, usize),
    units: usize,
    out: OutPtr,
}

/// `len` zeros, or `Err` when they cannot be allocated.
fn scratch(len: usize) -> Result<Vec<f32>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| shape_err(format!("cannot allocate {len} values")))?;
    v.resize(len, 0.0);
    Ok(v)
}

impl Job<'_> {
    /// Claims blocks one at a time until none is left, with one set of buffers.
    fn worker(&self, next: &AtomicUsize, inner: bool) -> Result<()> {
        let (c_in, c_out, tb) = (self.w.c_in, self.w.c_out, self.tb);
        let [v_len, m_len, rows_len] = buffers(c_in, c_out, tb);
        let mut v = scratch(v_len)?;
        let mut m = scratch(m_len)?;
        // Four padded rows of the columns one block row's tiles read: `2 tb + 2` at most.
        let mut rows = scratch(rows_len)?;
        loop {
            let u = next.fetch_add(1, Ordering::Relaxed);
            if u >= self.units {
                return Ok(());
            }
            self.run_block(u, inner, (&mut v, &mut m, &mut rows))?;
        }
    }

    /// Block `u`: image `u / blocks`, tiles `t0..t1` of it in raster order.
    fn run_block(
        &self,
        u: usize,
        inner: bool,
        (v, m, rows): (&mut [f32], &mut [f32], &mut [f32]),
    ) -> Result<()> {
        let g = self.g;
        let (c_in, c_out, tb) = (self.w.c_in, self.w.c_out, self.tb);
        let (ty, tx) = self.tiles;
        let blocks = (ty * tx).div_ceil(tb);
        let (img, b) = (u / blocks, u % blocks);
        let t0 = b * tb;
        let nb = tb.min(ty * tx - t0);
        let x_img = &self.x[img * c_in * g.h * g.w..][..c_in * g.h * g.w];
        // Input transforms: V[xi][c][t], t the tile's place in the block.
        for c in 0..c_in {
            let plane = &x_img[c * g.h * g.w..][..g.h * g.w];
            for_tile_rows(t0, nb, tx, |row, a, b, at| {
                let len = 2 * (b - a) + 2;
                let rows = &mut rows[..4 * len];
                fill_rows(plane, g, (row, a), rows, len);
                input_tiles(rows, len, a..b, v, c * nb + at, c_in * nb);
            });
        }
        // The 16 products: M[xi][c_out, nb] = U[xi] . V[xi]; on threads of their own while
        // blocks alone leave threads idle.
        let filters = c_out * c_in;
        let (v, w) = (&*v, &self.w.u);
        let product = |xi: usize, mx: &mut [f32]| {
            Sgemm {
                m: c_out,
                n: nb,
                k: c_in,
                alpha: 1.0,
                a: MatA {
                    data: &w[xi * filters..(xi + 1) * filters],
                    ld: c_in,
                    trans: false,
                },
                b: MatB::Plain {
                    data: &v[xi * c_in * nb..(xi + 1) * c_in * nb],
                    ld: nb,
                    trans: false,
                },
                beta: 0.0,
                epilogue: None,
                parallel: false,
            }
            .run(mx, nb)
        };
        let m = &mut m[..16 * c_out * nb];
        let macs = filters.saturating_mul(nb).saturating_mul(16);
        if inner && crate::par::parts(macs, crate::par::Work::Macs, 16) > 1 {
            m.par_chunks_mut(c_out * nb)
                .enumerate()
                .try_for_each(|(xi, mx)| product(xi, mx))?;
        } else {
            for (xi, mx) in m.chunks_mut(c_out * nb).enumerate() {
                product(xi, mx)?;
            }
        }
        // Output transforms, then the epilogue on each finished output row segment.
        let out_plane = g.oh * g.ow;
        let base = img * c_out * out_plane;
        let finish = *self.ep != Epilogue::None || self.bias.is_some() || self.z.is_some();
        for co in 0..c_out {
            let off = base + co * out_plane;
            for_tile_rows(t0, nb, tx, |row, a, b, place| {
                // SAFETY: this block alone writes its tiles' outputs, rows `2 row..2 row + 2`,
                // columns `2a..2b` (clipped to the plane) of channel `co` of image `img`, which
                // lie inside `out` (its length was checked against `g`).
                let plane = unsafe { self.out.0.add(off) };
                unsafe { output_tiles(m, co * nb + place, c_out * nb, (row, a..b), g, plane) };
                if !finish {
                    return;
                }
                let (x0, x1) = (2 * a, (2 * b).min(g.ow));
                for oy in 2 * row..(2 * row + 2).min(g.oh) {
                    let start = oy * g.ow + x0;
                    // SAFETY: as above; this block's own outputs, just written.
                    let seg = unsafe { std::slice::from_raw_parts_mut(plane.add(start), x1 - x0) };
                    let z = self.z.map(|z| &z[off + start..off + start + x1 - x0]);
                    self.ep.finish(seg, co, self.bias.map(|b| b[co]), z);
                }
            });
        }
        Ok(())
    }
}

/// Calls `f(tile row, first tile column, end tile column, place in block)` for each tile row
/// that tiles `t0..t0 + nb` (raster order, `tx` per row) touch.
fn for_tile_rows(t0: usize, nb: usize, tx: usize, mut f: impl FnMut(usize, usize, usize, usize)) {
    let mut t = t0;
    while t < t0 + nb {
        let (row, a) = (t / tx, t % tx);
        let b = tx.min(a + (t0 + nb - t));
        f(row, a, b, t - t0);
        t += b - a;
    }
}

/// Rows `2 row .. 2 row + 4` of the zero-padded input plane, columns `2 a ..` (`len` of them:
/// tile columns `a ..` read `2 a .. 2 b + 2`), into `rows` (four rows of `len`).
fn fill_rows(
    plane: &[f32],
    g: &Conv2dGeom,
    (row, a): (usize, usize),
    rows: &mut [f32],
    len: usize,
) {
    // Padded column `2a + k` is input column `2a + k - pad_left`: `k` in `lo..hi` is inside.
    let first = (2 * a) as isize - g.pad_left;
    let lo = (-first).clamp(0, len as isize) as usize;
    // Saturating: a public caller's `pad_left` near `isize::MAX` makes `w - first` overflow.
    let hi = (g.w as isize)
        .saturating_sub(first)
        .clamp(lo as isize, len as isize) as usize;
    for (r, dst) in rows.chunks_exact_mut(len).enumerate() {
        let iy = (2 * row + r) as isize - g.pad_top;
        if !(0..g.h as isize).contains(&iy) {
            dst.fill(0.0);
            continue;
        }
        dst[..lo].fill(0.0);
        // `lo == hi` when the whole segment lies in a pad: nothing to copy, and the source
        // start may then be outside the row.
        if lo < hi {
            let src = &plane[iy as usize * g.w..][..g.w];
            dst[lo..hi].copy_from_slice(&src[(first + lo as isize) as usize..][..hi - lo]);
        }
        dst[hi..].fill(0.0);
    }
}

/// `B^T d B` of one 4x4 tile `d` (rows of four), in the order both arms use.
#[inline(always)]
fn input_tile(d: [[f32; 4]; 4]) -> [f32; 16] {
    let col = |a: [f32; 4]| [a[0] - a[2], a[1] + a[2], a[2] - a[1], a[1] - a[3]];
    let w = [
        std::array::from_fn::<f32, 4, _>(|j| d[0][j] - d[2][j]),
        std::array::from_fn(|j| d[1][j] + d[2][j]),
        std::array::from_fn(|j| d[2][j] - d[1][j]),
        std::array::from_fn(|j| d[1][j] - d[3][j]),
    ];
    let mut v = [0.0; 16];
    for (i, r) in w.iter().enumerate() {
        v[4 * i..4 * i + 4].copy_from_slice(&col(*r));
    }
    v
}

/// The input transforms of tiles `cols` of one tile row from its four padded `rows` (rows of
/// `len`, from column `2 cols.start`), into `v[xi * xs + at + (tile - cols.start)]`.
fn input_tiles(
    rows: &[f32],
    len: usize,
    cols: std::ops::Range<usize>,
    v: &mut [f32],
    at: usize,
    xs: usize,
) {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut t = cols.start;
    #[cfg(target_arch = "aarch64")]
    if crate::isa::caps().neon {
        while t + 4 <= cols.end {
            // SAFETY: tiles `t..t + 4` read row columns `2 (t - start) .. + 10`, inside `len`
            // (`2 (end - start) + 2`, and `t + 4 <= end`); they write
            // `v[xi * xs + at + (t - start)..][..4]`, inside `v`.
            let c = 2 * (t - cols.start);
            unsafe { neon::input4(rows.as_ptr(), len, c, v, at + t - cols.start, xs) };
            t += 4;
        }
    }
    for t in t..cols.end {
        let c = 2 * (t - cols.start);
        let d = std::array::from_fn(|r| std::array::from_fn(|j| rows[r * len + c + j]));
        for (xi, val) in input_tile(d).into_iter().enumerate() {
            v[xi * xs + at + t - cols.start] = val;
        }
    }
}

/// `A^T M A` of one tile's 16 products (rows of four), in the order both arms use: rows
/// `[y00, y01]` and `[y10, y11]`.
#[inline(always)]
fn output_tile(m: [f32; 16]) -> [f32; 4] {
    let s0: [f32; 4] = std::array::from_fn(|j| m[j] + m[4 + j] + m[8 + j]);
    let s1: [f32; 4] = std::array::from_fn(|j| m[4 + j] - m[8 + j] - m[12 + j]);
    [
        s0[0] + s0[1] + s0[2],
        s0[1] - s0[2] - s0[3],
        s1[0] + s1[1] + s1[2],
        s1[1] - s1[2] - s1[3],
    ]
}

/// The output transforms of tiles `cols` of tile row `row` from `m[xi * xs + at + ..]`, into one
/// output channel's plane at `plane`, outputs past the plane's edge dropped.
///
/// # Safety
/// `plane` must be `g.oh * g.ow` values, those of these tiles writable by this call alone.
unsafe fn output_tiles(
    m: &[f32],
    at: usize,
    xs: usize,
    (row, cols): (usize, std::ops::Range<usize>),
    g: &Conv2dGeom,
    plane: *mut f32,
) {
    let (oy, two_rows) = (2 * row, 2 * row + 1 < g.oh);
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut t = cols.start;
    #[cfg(target_arch = "aarch64")]
    if crate::isa::caps().neon && two_rows {
        // Whole vectors of four tiles whose eight output columns lie inside the row.
        while t + 4 <= cols.end && 2 * t + 8 <= g.ow {
            // SAFETY: reads `m[xi * xs + at + (t - start)..][..4]`, inside `m`; writes rows
            // `oy, oy + 1` (both inside the plane, `two_rows`), columns `2t..2t + 8` (inside
            // the row, just checked), these tiles' outputs.
            unsafe {
                neon::output4(
                    m.as_ptr().add(at + t - cols.start),
                    xs,
                    plane.add(oy * g.ow + 2 * t),
                    g.ow,
                );
            }
            t += 4;
        }
    }
    for t in t..cols.end {
        let y = output_tile(std::array::from_fn(|xi| m[xi * xs + at + t - cols.start]));
        for (r, pair) in y.as_chunks::<2>().0.iter().enumerate() {
            if r == 1 && !two_rows {
                break;
            }
            for (j, &val) in pair.iter().enumerate() {
                if 2 * t + j < g.ow {
                    // SAFETY: row `oy + r < oh`, column `2t + j < ow`: this tile's output.
                    unsafe { *plane.add((oy + r) * g.ow + 2 * t + j) = val };
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    /// `input_tile` for four tiles side by side, one per lane: columns `c..c + 10` of four rows
    /// of `len` at `rows`, into `v[xi * xs + at..][..4]`.
    ///
    /// # Safety
    /// Those reads and writes must lie inside `rows` and `v`.
    #[inline(always)]
    pub(super) unsafe fn input4(
        rows: *const f32,
        len: usize,
        c: usize,
        v: &mut [f32],
        at: usize,
        xs: usize,
    ) {
        unsafe {
            // d[r][j]: row r, column j of each lane's tile (lane l starts at column c + 2l).
            let d: [[float32x4_t; 4]; 4] = core::array::from_fn(|r| {
                let p = rows.add(r * len + c);
                let (a, b) = (vld2q_f32(p), vld2q_f32(p.add(2)));
                [a.0, a.1, b.0, b.1]
            });
            let w: [[float32x4_t; 4]; 4] = [
                core::array::from_fn(|j| vsubq_f32(d[0][j], d[2][j])),
                core::array::from_fn(|j| vaddq_f32(d[1][j], d[2][j])),
                core::array::from_fn(|j| vsubq_f32(d[2][j], d[1][j])),
                core::array::from_fn(|j| vsubq_f32(d[1][j], d[3][j])),
            ];
            let vp = v.as_mut_ptr();
            for (i, r) in w.iter().enumerate() {
                let out = [
                    vsubq_f32(r[0], r[2]),
                    vaddq_f32(r[1], r[2]),
                    vsubq_f32(r[2], r[1]),
                    vsubq_f32(r[1], r[3]),
                ];
                for (j, o) in out.into_iter().enumerate() {
                    vst1q_f32(vp.add((4 * i + j) * xs + at), o);
                }
            }
        }
    }

    /// `output_tile` for four tiles side by side: the products at `m + xi * xs`, outputs
    /// interleaved into rows `out` and `out + ld`, eight columns each.
    ///
    /// # Safety
    /// Those reads and writes must be valid.
    #[inline(always)]
    pub(super) unsafe fn output4(m: *const f32, xs: usize, out: *mut f32, ld: usize) {
        unsafe {
            let p: [float32x4_t; 16] = core::array::from_fn(|xi| vld1q_f32(m.add(xi * xs)));
            let s0: [float32x4_t; 4] =
                core::array::from_fn(|j| vaddq_f32(vaddq_f32(p[j], p[4 + j]), p[8 + j]));
            let s1: [float32x4_t; 4] =
                core::array::from_fn(|j| vsubq_f32(vsubq_f32(p[4 + j], p[8 + j]), p[12 + j]));
            for (r, s) in [s0, s1].iter().enumerate() {
                let y0 = vaddq_f32(vaddq_f32(s[0], s[1]), s[2]);
                let y1 = vsubq_f32(vsubq_f32(s[1], s[2]), s[3]);
                vst2q_f32(out.add(r * ld), float32x4x2_t(y0, y1));
            }
        }
    }
}
