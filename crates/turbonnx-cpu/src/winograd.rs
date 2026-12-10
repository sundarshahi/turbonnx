//! Winograd F(2x2, 3x3) for dense 3x3 convolutions over NCHW f32 (G-R13): every 2x2 block of
//! outputs ("tile") from a 4x4 block of inputs in 16 products instead of 36.
//!
//! - The filters go through `G g G^T` into 16 matrices `U[xi][c_out, c_in]`, either once at
//!   load (`winograd_pack`, the precompute strategy) or a block at a time inside the run from
//!   W itself (`WinogradFilters::Raw`, the compute strategy: NNPACK's
//!   `nnp_convolution_transform_strategy_compute`), each worker transforming the blocks of
//!   output channels it owns, for each block of tiles it takes. Inside the bound below, the
//!   compute strategy re-transforms each input block once per block of output channels and
//!   each filter once per block of tiles: AuraFace's 256 -> 256 at 14x14 measured 6.7 ms
//!   against the precompute strategy's 2.7 and im2col's 4.2 at 1 thread (G1 Task 7b), so
//!   sessions take precompute or im2col.
//! - A run takes the tiles a block at a time. Each input tile goes through `B^T d B` into 16
//!   matrices `V[xi][c_in, tiles]`; the 16 products `U[xi] . V[xi]` run on `Sgemm`; each output
//!   tile is `A^T M A` of its 16 products, then the bias, `z` and the activation, in the order of
//!   `Epilogue::apply_rows`.
//! - Wide convs block their channels (`Plan`): each product covers a block of output channels
//!   (`Sgemm`'s m) and a block of input channels (its k), the input channel blocks adding up in
//!   order (`beta` 1 after the first), so a block keeps 16 tiles inside the bound below.
//! - The transforms are additions and subtractions only, in one fixed order per value: the NEON
//!   arm (four tiles per vector, at the `neon` ISA level and above) and the portable one give the
//!   same bits (X-R4). `Sgemm`'s bits depend on its call's n and k alone, and the tile and input
//!   channel blocks depend on the conv's shape alone, so neither the thread count, the level nor
//!   the strategy changes a bit.
//! - A worker's whole working set (the 16 products' inputs and outputs, the compute strategy's
//!   transformed filter block, the four padded input rows a block row reads, and the B panel
//!   `Sgemm` copies for a product: `winograd_working_set`) is at most 256 KiB per thread (U
//!   packed at load aside, the operand a product streams from memory, as a GEMM's A): G-R8's
//!   N1-sized blocking, a quarter of Neoverse N1's private 1 MiB L2. Rejected: 32 KiB (N1's L1
//!   share), 1 to 7 tiles a block, measured 0.13-0.60x of im2col at 1 thread on every census
//!   class (G1 Task 7 fix round 1).
//!
//! The values differ from the direct sum's by the transforms' roundings (F(2,3) multiplies the
//! error by a small constant; X-R21 rejected F(4,3) for its larger growth).

use std::ops::Range;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::prelude::*;
use turbonnx_core::{Result, TurbonnxError};

use crate::conv2d::Conv2dGeom;
use crate::{Epilogue, MatA, MatB, Sgemm};

/// The 16 transformed weight matrices `U[xi] = (G g G^T)[xi]`, each `[c_out, c_in]` row-major:
/// `Sgemm`'s A, read in place.
///
/// Two allocations: planes 0-8 in one exactly W's size, planes 9-15 in another. A session
/// packs its convs one by one and drops each W after, and the allocator keeps a freed W for a
/// later request of its size, not a larger one: the next same-size conv's nine planes take
/// the W just dropped, so it adds 7/9 W. One block of 16/9 W, or 16 of W/9, fit no freed W,
/// and every dropped W stayed resident (AuraFace's load peaked 125 MiB over its weights where
/// 62 MiB were planned, G1 Task 7b).
///
/// Not a `PackedF32`: that type is a packed B, and `Sgemm` packs B only. U is the A of
/// `U[xi] . V[xi]`, which `Sgemm` reads row-major in place, so plain rows are already its
/// fastest form. Making U a B would mean computing `V^T . U^T`, with the block's tiles as the
/// rows and the output tiles transposed after: more work for no gain.
#[derive(Debug)]
pub struct WinogradWeights {
    c_out: usize,
    c_in: usize,
    head: Vec<f32>,
    tail: Vec<f32>,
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
        (self.head.len() + self.tail.len()) * 4
    }

    /// The 16 planes.
    fn planes(&self) -> [&[f32]; 16] {
        let f = (self.c_out * self.c_in).max(1);
        let mut planes = self.head.chunks(f);
        let mut tail = self.tail.chunks(f);
        std::array::from_fn(|_| planes.next().or_else(|| tail.next()).unwrap_or_default())
    }
}

/// The filters a Winograd run reads: transformed at load, or W itself, transformed a block at a
/// time inside the run. Both give the same bits.
#[derive(Clone, Copy, Debug)]
pub enum WinogradFilters<'a> {
    /// `winograd_pack`'s U (the precompute strategy).
    Packed(&'a WinogradWeights),
    /// W, `[c_out, c_in, 3, 3]` with `c_in` the geometry's channels (the compute strategy).
    Raw { w: &'a [f32], c_out: usize },
}

impl WinogradFilters<'_> {
    pub fn c_out(&self) -> usize {
        match self {
            WinogradFilters::Packed(u) => u.c_out,
            WinogradFilters::Raw { c_out, .. } => *c_out,
        }
    }
}

fn shape_err(what: impl std::fmt::Display) -> TurbonnxError {
    TurbonnxError::Shape(format!("winograd: {what}"))
}

/// Whether the kernel takes a conv of geometry `g` (`g.c` its input channels), `c_out` output
/// channels and `group` groups (G-R13): a 3x3 kernel at stride 1 and dilation 1, one group, at
/// least 32 input and output channels and no negative leading pad, at any output size (edge
/// tiles past the output are computed and dropped). Whether the output is large enough to pay,
/// and whether the node feeds a dynamic quantize, are the caller's to check.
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
        && g.pad_top >= 0
        && g.pad_left >= 0
}

/// `G g G^T` of each 3x3 filter of `g` (at most `FILTER_BLOCK`) into `buf[xi][f]`, in the one
/// order both arms use.
fn transform_filters(g: &[[f32; 9]], buf: &mut [[f32; FILTER_BLOCK]; 16]) {
    #[cfg_attr(not(target_arch = "aarch64"), allow(unused_mut))]
    let mut f0 = 0;
    #[cfg(target_arch = "aarch64")]
    if crate::isa::caps().neon {
        while f0 + 4 <= g.len() {
            // SAFETY: filters `f0..f0 + 4` are 36 values of `g`; `f0 + 4 <= g.len() <=
            // FILTER_BLOCK`, so `buf[xi][f0..f0 + 4]` is inside each row.
            unsafe { neon::filters4(g[f0..].as_ptr().cast(), buf, f0) };
            f0 += 4;
        }
    }
    for (f, g) in g.iter().enumerate().skip(f0) {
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
}

/// Filters transformed at a time through a small buffer: writing each filter's 16 values
/// straight to 16 planes a power of two apart thrashed the cache (94 ns a filter at 64 x 64,
/// G1 Task 7).
const FILTER_BLOCK: usize = 64;

/// `U[xi][co][ci]` for output channels `co` and input channels `ci` of W (`[_, c_in, 3, 3]`)
/// into `u[xi]`, `co.len() x ci.len()` row-major.
fn transform_block(
    w: &[f32],
    c_in: usize,
    co: std::ops::Range<usize>,
    ci: std::ops::Range<usize>,
    u: &mut [&mut [f32]; 16],
) {
    let cols = ci.len();
    let mut buf = [[0.0f32; FILTER_BLOCK]; 16];
    for (r, o) in co.enumerate() {
        let filters = &w[(o * c_in + ci.start) * 9..][..cols * 9];
        for (b, block) in filters.as_chunks::<9>().0.chunks(FILTER_BLOCK).enumerate() {
            transform_filters(block, &mut buf);
            let at = r * cols + b * FILTER_BLOCK;
            for (xi, vals) in buf.iter().enumerate() {
                u[xi][at..][..block.len()].copy_from_slice(&vals[..block.len()]);
            }
        }
    }
}

/// `G g G^T` for each `[c_out, c_in, 3, 3]` filter of `w`. `Err` when `w` is not that long or
/// the packing cannot be allocated.
pub fn winograd_pack(w: &[f32], c_out: usize, c_in: usize) -> Result<WinogradWeights> {
    let filters = c_out
        .checked_mul(c_in)
        .filter(|&f| f.checked_mul(16).is_some())
        .ok_or_else(|| shape_err(format!("{c_out} x {c_in} overflows")))?;
    if Some(w.len()) != filters.checked_mul(9) {
        return Err(shape_err(format!(
            "W has {} values, expected {c_out} x {c_in} x 3 x 3",
            w.len()
        )));
    }
    let (mut head, mut tail) = (scratch(9 * filters)?, scratch(7 * filters)?);
    let mut planes = head
        .chunks_mut(filters.max(1))
        .chain(tail.chunks_mut(filters.max(1)));
    let mut u = std::array::from_fn(|_| planes.next().unwrap_or_default());
    transform_block(w, c_in, 0..c_out, 0..c_in, &mut u);
    Ok(WinogradWeights {
        c_out,
        c_in,
        head,
        tail,
    })
}

/// 256 KiB, in values: a worker's whole working set (G-R8).
const VALUES: usize = (256 << 10) / size_of::<f32>();
/// The most input channels one product takes (its k).
const CI_MAX: usize = 64;
/// Tiles per block when the channels are blocked: one `Sgemm` panel.
const TB_BLOCKED: usize = 16;
/// The compute strategy's most tiles a block.
const COMPUTE_TB: usize = 24;

/// How a run cuts the work: blocks of `tb` tiles, products over `ci_b` input channels (both
/// from the shape alone: they set the bits), and `co_b` output channels a unit (the products'
/// m, which never changes a bit).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Plan {
    tb: usize,
    ci_b: usize,
    co_b: usize,
}

impl Plan {
    /// The plan for a `c_in -> c_out` conv (both at least 1).
    ///
    /// - `ci_b`: `c_in` in even blocks of at most `CI_MAX`.
    /// - `tb`: the most tiles, a multiple of 16 up to 256, whose `V` and `M` with every output
    ///   channel fit, with one product's `ci_b x tb` inputs within 8 KiB (G1 Task 7's rule);
    ///   when that is under 16, 16 tiles and blocks of output channels instead.
    /// - `co_b`: the fewest even blocks of output channels that fit beside them.
    fn new(c_in: usize, c_out: usize) -> Plan {
        let ci_b = c_in.div_ceil(c_in.div_ceil(CI_MAX));
        let room = VALUES - 8 - 16 * ci_b;
        let full = room / (16 * (ci_b + c_out) + 8);
        let tb = full.min(2048 / ci_b).min(256) / 16 * 16;
        let tb = if tb >= 16 { tb } else { TB_BLOCKED };
        let most = room.saturating_sub(16 * ci_b * tb + 8 * tb) / (16 * tb);
        let co_b = even(c_out, most);
        Plan { tb, ci_b, co_b }
    }

    /// A precompute worker's buffers, in values: `V` (`16 ci_b tb`), `M` (`16 co_b tb`) and four
    /// padded input rows of `2 tb + 2`.
    fn buffers(&self) -> [usize; 3] {
        [
            16 * self.ci_b * self.tb,
            16 * self.co_b * self.tb,
            8 * self.tb + 8,
        ]
    }

    /// The compute strategy's cut of `tiles` tiles, `(tb, co_b)`: the tiles in even blocks of
    /// at most `COMPUTE_TB`, and the fewest even blocks of output channels whose filter block
    /// (`16 co_b ci_b`) and `M` (`16 co_b tb`) fit beside `V`, the rows and the B panel. Each
    /// unit transforms its filters for one tile block and its inputs for one channel block, so
    /// the two are kept about equal.
    fn compute(&self, tiles: usize, c_out: usize) -> (usize, usize) {
        let tb = even(tiles.max(1), COMPUTE_TB);
        let room = VALUES - 16 * self.ci_b - (8 * tb + 8) - 16 * self.ci_b * tb;
        (tb, even(c_out, room / (16 * (self.ci_b + tb))))
    }

    /// The working set in values, `[precompute, compute]`: the buffers and the B panel a
    /// product's `Sgemm` copies (an untransposed plain B: one panel of 16 columns, at most
    /// `k` = `ci_b` rows); the compute strategy's at its largest over the tile counts.
    fn working_sets(&self, c_out: usize) -> [usize; 2] {
        let panel = 16 * self.ci_b;
        let compute = (1..=COMPUTE_TB)
            .map(|tiles| {
                let (tb, co_b) = self.compute(tiles, c_out);
                16 * (self.ci_b * tb + co_b * tb + co_b * self.ci_b) + 8 * tb + 8 + panel
            })
            .max()
            .unwrap_or(0);
        [self.buffers().iter().sum::<usize>() + panel, compute]
    }
}

/// `c` in the fewest even blocks of at most `most` (at least 1).
fn even(c: usize, most: usize) -> usize {
    c.div_ceil(c.div_ceil(most.clamp(1, c)))
}

/// The bytes of a worker's working set for a `c_in -> c_out` conv, `[precompute, compute]`
/// (each worker's own `V` included): the probe tests use to check the 256 KiB bound.
#[doc(hidden)]
pub fn winograd_working_set(c_in: usize, c_out: usize) -> [usize; 2] {
    let (c_in, c_out) = (c_in.max(1), c_out.max(1));
    Plan::new(c_in, c_out)
        .working_sets(c_out)
        .map(|v| v * size_of::<f32>())
}

/// The conv's output, a block of tiles at a time.
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: each unit writes only its own tiles' outputs of its own channels (see `finish`), and
// `out` outlives the call.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

/// The conv with Winograd F(2x2, 3x3): `x` `[n, c_in, h, w]`, `out` `[n, c_out, oh, ow]`, each
/// output `act(sum + bias[c] + z)` (`z` as long as `out`), as `depthwise_conv2d_f32` and
/// `Epilogue::apply_rows`.
///
/// `Err` when `g` is outside `winograd_applies` or a length does not match.
pub fn winograd_3x3_f32(
    x: &[f32],
    w: WinogradFilters,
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
    w: WinogradFilters,
    bias: Option<&[f32]>,
    z: Option<&[f32]>,
    g: &Conv2dGeom,
    ep: &Epilogue,
    out: &mut [std::mem::MaybeUninit<f32>],
) -> Result<()> {
    let (c_in, c_out) = (g.c, w.c_out());
    let w_ok = match w {
        WinogradFilters::Packed(u) => u.c_in == c_in,
        WinogradFilters::Raw { w, .. } => c_out
            .checked_mul(c_in)
            .and_then(|f| f.checked_mul(16))
            .is_some_and(|f| f / 16 * 9 == w.len()),
    };
    if !winograd_applies(g, c_out, 1) || !w_ok {
        return Err(shape_err(format!(
            "{g:?} with {c_out} outputs is not its class, or W does not match"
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
    let job = Job {
        x,
        bias,
        z,
        g,
        ep,
        plan: Plan::new(c_in, c_out),
        c_out,
        tiles: (ty, tx),
        out: OutPtr(out.as_mut_ptr().cast()),
    };
    if ty * tx * g.n == 0 {
        return Ok(());
    }
    let cut = match w {
        WinogradFilters::Packed(_) => (job.plan.tb, job.plan.co_b),
        WinogradFilters::Raw { .. } => job.plan.compute(ty * tx, c_out),
    };
    job.units(w, cut)
}

struct Job<'a> {
    x: &'a [f32],
    bias: Option<&'a [f32]>,
    z: Option<&'a [f32]>,
    g: &'a Conv2dGeom,
    ep: &'a Epilogue,
    plan: Plan,
    c_out: usize,
    tiles: (usize, usize),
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

/// Runs `unit(i, state)` for `0..units` on `workers` threads (`par::parts`), each claiming
/// units one at a time with its own `state`.
fn claim<S>(
    units: usize,
    work: usize,
    state: impl Fn() -> Result<S> + Sync,
    unit: impl Fn(usize, &mut S) -> Result<()> + Sync,
) -> Result<()> {
    let threads = rayon::current_num_threads();
    let workers = crate::par::parts(work, crate::par::Work::Macs, units.min(threads));
    let next = AtomicUsize::new(0);
    let worker = |_| {
        let mut s = state()?;
        loop {
            let u = next.fetch_add(1, Ordering::Relaxed);
            if u >= units {
                return Ok(());
            }
            unit(u, &mut s)?;
        }
    };
    if workers > 1 {
        (0..workers).into_par_iter().try_for_each(worker)
    } else {
        worker(0)
    }
}

impl Job<'_> {
    fn macs(&self) -> usize {
        let g = self.g;
        (g.n * self.tiles.0 * self.tiles.1)
            .saturating_mul(16)
            .saturating_mul(g.c)
            .saturating_mul(self.c_out)
    }

    /// The input transforms of channels `ci` of image `img`, tiles `t0..t0 + nb`, into
    /// `v[xi][c][t]` (`16 ci.len() nb` values), `rows` four padded rows' room (`2 nb + 2` long
    /// at most).
    fn input_block(
        &self,
        img: usize,
        (t0, nb): (usize, usize),
        ci: Range<usize>,
        v: &mut [f32],
        rows: &mut [f32],
    ) {
        let g = self.g;
        let plane_len = g.h * g.w;
        let x_img = &self.x[img * g.c * plane_len..][..g.c * plane_len];
        let ci_len = ci.len();
        for (c, ch) in ci.enumerate() {
            let src = &x_img[ch * plane_len..][..plane_len];
            for_tile_rows(t0, nb, self.tiles.1, |row, a, b, at| {
                let len = 2 * (b - a) + 2;
                let rows = &mut rows[..4 * len];
                fill_rows(src, g, (row, a), rows, len);
                input_tiles(rows, len, a..b, v, c * nb + at, ci_len * nb);
            });
        }
    }

    /// The 16 products `M[xi] (+)= U[xi] . V[xi]` of one tile block: U's planes from `a[xi]`,
    /// row stride `lda`; `beta` 0 for the first input channel block, else 1.
    #[allow(clippy::too_many_arguments)]
    fn products(
        &self,
        (a, lda): ([&[f32]; 16], usize),
        v: &[f32],
        m: &mut [f32],
        (co_len, ci_len, nb): (usize, usize, usize),
        beta: f32,
        inner: bool,
    ) -> Result<()> {
        let product = |xi: usize, mx: &mut [f32]| {
            Sgemm {
                m: co_len,
                n: nb,
                k: ci_len,
                alpha: 1.0,
                a: MatA {
                    data: a[xi],
                    ld: lda,
                    trans: false,
                },
                b: MatB::Plain {
                    data: &v[xi * ci_len * nb..(xi + 1) * ci_len * nb],
                    ld: nb,
                    trans: false,
                },
                beta,
                epilogue: None,
                parallel: false,
            }
            .run(mx, nb)
        };
        let m = &mut m[..16 * co_len * nb];
        let macs = (co_len * ci_len).saturating_mul(nb).saturating_mul(16);
        // On threads of their own while units alone leave threads idle.
        if inner && crate::par::parts(macs, crate::par::Work::Macs, 16) > 1 {
            m.par_chunks_mut(co_len * nb)
                .enumerate()
                .try_for_each(|(xi, mx)| product(xi, mx))
        } else {
            m.chunks_mut(co_len * nb)
                .enumerate()
                .try_for_each(|(xi, mx)| product(xi, mx))
        }
    }

    /// The output transforms of tiles `t0..t0 + nb` of image `img`, channels
    /// `co0..co0 + co_len`, from `m` (`M[xi][co][t]`), then the epilogue on each finished
    /// output row segment.
    fn finish(&self, img: usize, (t0, nb): (usize, usize), co0: usize, co_len: usize, m: &[f32]) {
        let g = self.g;
        let out_plane = g.oh * g.ow;
        let base = img * self.c_out * out_plane;
        let finish = *self.ep != Epilogue::None || self.bias.is_some() || self.z.is_some();
        for co in 0..co_len {
            let ch = co0 + co;
            let off = base + ch * out_plane;
            for_tile_rows(t0, nb, self.tiles.1, |row, a, b, place| {
                // SAFETY: only this unit writes these tiles' outputs, rows `2 row..2 row + 2`,
                // columns `2a..2b` (clipped to the plane) of channel `ch` of image `img`, which
                // lie inside `out` (its length was checked against `g`).
                let plane = unsafe { self.out.0.add(off) };
                unsafe { output_tiles(m, co * nb + place, co_len * nb, (row, a..b), g, plane) };
                if !finish {
                    return;
                }
                let (x0, x1) = (2 * a, (2 * b).min(g.ow));
                for oy in 2 * row..(2 * row + 2).min(g.oh) {
                    let start = oy * g.ow + x0;
                    // SAFETY: as above; this unit's own outputs, just written.
                    let seg = unsafe { std::slice::from_raw_parts_mut(plane.add(start), x1 - x0) };
                    let z = self.z.map(|z| &z[off + start..off + start + x1 - x0]);
                    self.ep.finish(seg, ch, self.bias.map(|b| b[ch]), z);
                }
            });
        }
    }

    /// Units of (image, block of `tb` tiles, block of `co_b` output channels), each worker with
    /// its own `V`, `M`, rows and, in the compute strategy (NNPACK's `compute`), filter block,
    /// all inside the 256 KiB bound. A unit takes the input channels a block (`ci_b`) at a
    /// time: it transforms their inputs, and in the compute strategy their filters from W, then
    /// adds the 16 products. An output's bits do not depend on a product's n while k (`ci_b`,
    /// at most `CI_MAX`) is one `Sgemm` slice (any k up to 128), so the two strategies' tile
    /// blocks may differ and give the same bits.
    fn units(&self, w: WinogradFilters, (tb, co_b): (usize, usize)) -> Result<()> {
        let (g, ci_b) = (self.g, self.plan.ci_b);
        let (c_in, c_out) = (g.c, self.c_out);
        let tiles = self.tiles.0 * self.tiles.1;
        let (blocks, n_co) = (tiles.div_ceil(tb), c_out.div_ceil(co_b));
        let units = g.n * blocks * n_co;
        let inner = units < rayon::current_num_threads();
        let uf_len = match w {
            WinogradFilters::Packed(_) => 0,
            WinogradFilters::Raw { .. } => 16 * co_b * ci_b,
        };
        let state = || {
            let [v, m, rows] = [16 * ci_b * tb, 16 * co_b * tb, 8 * tb + 8];
            Ok([scratch(v)?, scratch(m)?, scratch(rows)?, scratch(uf_len)?])
        };
        claim(units, self.macs(), state, |unit, [v, m, rows, uf]| {
            let (img, b, cb) = (unit / (blocks * n_co), unit / n_co % blocks, unit % n_co);
            let co0 = cb * co_b;
            let co_len = co_b.min(c_out - co0);
            let t0 = b * tb;
            let nb = tb.min(tiles - t0);
            let mut ci0 = 0;
            while ci0 < c_in {
                let ci_len = ci_b.min(c_in - ci0);
                let v = &mut v[..16 * ci_len * nb];
                self.input_block(img, (t0, nb), ci0..ci0 + ci_len, v, rows);
                let a = match w {
                    WinogradFilters::Packed(u) => {
                        (u.planes().map(|p| &p[co0 * c_in + ci0..]), c_in)
                    }
                    WinogradFilters::Raw { w, .. } => {
                        let plane = co_len * ci_len;
                        let mut planes = uf.chunks_mut(plane);
                        let mut ufp: [&mut [f32]; 16] =
                            std::array::from_fn(|_| planes.next().expect("16 planes"));
                        transform_block(w, c_in, co0..co0 + co_len, ci0..ci0 + ci_len, &mut ufp);
                        (std::array::from_fn(|xi| &uf[xi * plane..][..plane]), ci_len)
                    }
                };
                let beta = if ci0 == 0 { 0.0 } else { 1.0 };
                self.products(a, v, m, (co_len, ci_len, nb), beta, inner)?;
                ci0 += ci_len;
            }
            self.finish(img, (t0, nb), co0, co_len, m);
            Ok(())
        })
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

    use super::FILTER_BLOCK;

    /// `transform_filters` for four filters, one per lane: the 36 values at `g`, into
    /// `buf[xi][f..f + 4]`.
    ///
    /// # Safety
    /// `g` must point to 36 readable values, and `f + 4 <= FILTER_BLOCK`.
    #[inline(always)]
    pub(super) unsafe fn filters4(g: *const f32, buf: &mut [[f32; FILTER_BLOCK]; 16], f: usize) {
        unsafe {
            let at = |k: usize| [*g.add(k), *g.add(9 + k), *g.add(18 + k), *g.add(27 + k)];
            let v: [float32x4_t; 9] = core::array::from_fn(|k| vld1q_f32(at(k).as_ptr()));
            let half = vdupq_n_f32(0.5);
            for (i, r) in (0..4)
                .map(|i| -> [float32x4_t; 3] {
                    core::array::from_fn(|j| {
                        let (a, b, c) = (v[j], v[3 + j], v[6 + j]);
                        match i {
                            0 => a,
                            1 => vmulq_f32(half, vaddq_f32(vaddq_f32(a, b), c)),
                            2 => vmulq_f32(half, vaddq_f32(vsubq_f32(a, b), c)),
                            _ => c,
                        }
                    })
                })
                .enumerate()
            {
                let row = [
                    r[0],
                    vmulq_f32(half, vaddq_f32(vaddq_f32(r[0], r[1]), r[2])),
                    vmulq_f32(half, vaddq_f32(vsubq_f32(r[0], r[1]), r[2])),
                    r[2],
                ];
                for (j, val) in row.into_iter().enumerate() {
                    vst1q_f32(buf[i * 4 + j][f..].as_mut_ptr(), val);
                }
            }
        }
    }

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
