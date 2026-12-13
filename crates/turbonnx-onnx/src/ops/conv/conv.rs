// Ported from onnxruntime v1.32.0 onnxruntime/core/providers/cpu/nn/conv.cc.
// Copyright (c) Microsoft Corporation. Licensed under the MIT License.

//! Conv: grouped im2col + `sgemm`, N-d, F32 only; 2-D depthwise runs a
//! direct kernel.

use std::mem::MaybeUninit;
use std::ops::Range;

use ndarray::{ArrayD, IxDyn};
use rayon::prelude::*;
use turbonnx_cpu::{
    Epilogue, GemmEpilogue, MatA, MatB, Sgemm, WinogradWeights, depthwise_conv2d_f32_uninit,
    winograd_3x3_f32_uninit, winograd_applies, winograd_pack, winograd_pack_owned,
};

use super::geometry::{
    check_bias_shape, check_conv_channels, conv_pads_and_output_shape, conv_prelude, parse_group,
    window_2d,
};
use super::im2col::im2col_cols;
use crate::error::{Result, TurbonnxError};
use crate::onnx::NodeProto;
use crate::ops::matmul::{own_sgemm, sgemm_cols};
use crate::ops::quant::cpu_err;
use crate::ops::{Node, checked_product, try_reserved_vec};
use crate::tensor::Tensor;

/// Bytes of im2col column matrix one conv task fills at a time. A conv's
/// output columns are cut into tiles of at most this much (ORT/MLAS likewise
/// expand a fixed-size block per thread), so its scratch no longer grows
/// with the image.
pub(crate) const CONV_COL_BUDGET: usize = 1 << 20;
/// A conv whose `(batch, group)` pairs' whole column matrices together are
/// at most this many bytes is not tiled: each pair fills one buffer and
/// runs one gemm on every thread, as before tiling. A set of per-thread
/// tiles would hold more at once than matrices this small, and macOS keeps
/// freed blocks below 8 MiB resident (RTMPose: 45 MiB run RSS tiled, 41
/// untiled, as at 29fbf53). Counting every pair keeps the buffers in use at
/// once (at most one per pair) within this, whatever the batch, the groups
/// or the thread count.
pub(crate) const CONV_WHOLE_MAX: usize = 8 << 20;
/// Fewest output columns a tile targets, unless the conv has fewer: a very
/// deep `kernel_dim` takes a tile past the budget rather than below this
/// (for a kernel deeper than 2016, 130 columns of it pass 1 MiB).
/// Tiles of one conv are cut evenly, so each is wider than half its target,
/// and 130 keeps every tile past the 64 columns where the gemm crate changes
/// its depth blocking (see `sgemm_cols`): the bits stay those of one gemm
/// over the whole conv. A floor of 256 measured no faster (inside the
/// noise) and held ~25 MiB more run RSS on PP-OCRv6 det.
const MIN_TILE_COLS: usize = 130;

/// The output columns `0..cols` cut into `count` tiles as even as can be:
/// the first `cols % count` are one column wider. The cut depends on the
/// shape alone, never on the thread count.
#[derive(Clone, Copy, Debug, PartialEq)]
struct ColTiles {
    cols: usize,
    count: usize,
}

impl ColTiles {
    fn whole(cols: usize) -> Self {
        ColTiles {
            cols,
            count: usize::from(cols > 0),
        }
    }

    /// Tiles of at most `budget` bytes of a `kernel_dim`-row column matrix,
    /// but more than `MIN_TILE_COLS / 2` columns each: `count` is
    /// `ceil(cols / target)`, so every tile is wider than `target / 2`.
    fn new(kernel_dim: usize, cols: usize, budget: usize) -> Self {
        let target = (budget / 4 / kernel_dim.max(1)).max(MIN_TILE_COLS);
        ColTiles {
            cols,
            count: cols.div_ceil(target),
        }
    }

    fn range(&self, t: usize) -> Range<usize> {
        let (base, extra) = (self.cols / self.count, self.cols % self.count);
        let start = t * base + t.min(extra);
        start..start + base + usize::from(t < extra)
    }

    fn max_width(&self) -> usize {
        if self.count == 0 {
            0
        } else {
            self.cols.div_ceil(self.count)
        }
    }
}

/// The bytes a task's column buffer holds, counted by
/// `ops::conv_scratch_peak` until dropped.
struct InUse(usize);

impl InUse {
    fn new(bytes: usize) -> Self {
        crate::ops::scratch_allocated();
        crate::ops::scratch_taken(bytes);
        InUse(bytes)
    }
}

impl Drop for InUse {
    fn drop(&mut self) {
        crate::ops::scratch_given_back(self.0);
    }
}

/// `y`'s data, shared by the units that each write their own elements.
#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
// SAFETY: units write disjoint elements (see `unit`), and `y` outlives them.
unsafe impl Send for SyncPtr {}
unsafe impl Sync for SyncPtr {}

impl SyncPtr {
    /// # Safety
    ///
    /// `off` must be inside the allocation.
    unsafe fn at(self, off: usize) -> *mut f32 {
        // SAFETY: per the caller.
        unsafe { self.0.add(off) }
    }
}

/// Whether a Conv's or FusedConv's static attributes and input 1 fit Winograd's class (G-R13):
/// a `[M, C, 3, 3]` F32 weight with M and C at least 32, one group, strides and dilations of 1.
/// Whether the node's output is large enough to pay is the session's to check
/// (`ops::winograd_stored`).
pub(crate) fn winograd_fits(proto: &NodeProto, weight: &Tensor) -> bool {
    let Tensor::F32(w) = weight else {
        return false;
    };
    let &[m, c, 3, 3] = w.shape() else {
        return false;
    };
    let attr = |name: &str| proto.attribute.iter().find(|a| a.name == name);
    let ones = |name: &str| attr(name).is_none_or(|a| a.ints.iter().all(|&v| v == 1));
    m >= 32
        && c >= 32
        && attr("group").is_none_or(|a| a.i == 1)
        && ones("strides")
        && ones("dilations")
        && attr("kernel_shape").is_none_or(|a| a.ints == [3, 3])
        && attr("pads").is_none_or(|a| a.ints.iter().all(|&p| p >= 0))
}

/// The geometry of a 2-D 3x3 stride-1 conv for Winograd at any size and pad (`window_2d`'s
/// limits are the im2col-free kernels' own, and a node without W has no other path), or `None`
/// for another rank or a negative pad.
fn winograd_geom(
    n: usize,
    c: usize,
    in_dims: &[usize],
    pad_head: &[i64],
    out_dims: &[usize],
) -> Option<turbonnx_cpu::Conv2dGeom> {
    let (&[h, w], &[pt, pl], &[oh, ow]) = (in_dims, pad_head, out_dims) else {
        return None;
    };
    Some(turbonnx_cpu::Conv2dGeom {
        n,
        c,
        h,
        w,
        kh: 3,
        kw: 3,
        sh: 1,
        sw: 1,
        dh: 1,
        dw: 1,
        pad_top: isize::try_from(pt).ok().filter(|&p| p >= 0)?,
        pad_left: isize::try_from(pl).ok().filter(|&p| p >= 0)?,
        oh,
        ow,
    })
}

/// A `[M, C, 3, 3]` F32 `weight` in Winograd's form, or `None` when `winograd_pack` refuses it
/// (a wrong length, or no memory).
pub(crate) fn pack_winograd(weight: &Tensor) -> Option<WinogradWeights> {
    let Tensor::F32(w) = weight else {
        return None;
    };
    let &[m, c, 3, 3] = w.shape() else {
        return None;
    };
    let w = w.as_standard_layout();
    winograd_pack(w.as_slice()?, m, c).ok()
}

/// `pack_winograd` for a weight the caller gives up: U's first nine planes take W's own buffer
/// (`winograd_pack_owned`), so the two are never held at once. `Err` gives the weight back.
pub(crate) fn pack_winograd_owned(
    w: ArrayD<f32>,
) -> std::result::Result<WinogradWeights, ArrayD<f32>> {
    let shape = w.shape().to_vec();
    let (&[m, c, 3, 3], true) = (&shape[..], w.is_standard_layout()) else {
        return Err(w);
    };
    let (mut v, offset) = w.into_raw_vec_and_offset();
    // Standard layout: the values are the `m c 9` from the offset on (`pack_gemm_b_owned`'s).
    v.drain(..offset.unwrap_or(0));
    v.truncate(m * c * 9);
    winograd_pack_owned(v, m, c)
        .map_err(|v| ArrayD::from_shape_vec(IxDyn(&shape), v).expect("the weight's own values"))
}

/// The `[h, w]` output of 2-D conv `proto` with a `kernel` weight over an `in_hw` input, by the
/// op's own pad, stride and dilation rules, or `None` when its attributes do not resolve.
pub(crate) fn conv_output_hw(
    proto: &NodeProto,
    in_hw: [usize; 2],
    kernel: [usize; 2],
) -> Option<[usize; 2]> {
    let node = Node::new(&proto.op_type, 0, proto);
    let ones = |name: &str| -> Option<Vec<usize>> {
        match proto.attribute.iter().find(|a| a.name == name) {
            None => Some(vec![1, 1]),
            Some(a) => a.ints.iter().map(|&v| usize::try_from(v).ok()).collect(),
        }
    };
    let (strides, dilations) = (ones("strides")?, ones("dilations")?);
    if strides.len() != 2 || dilations.len() != 2 || strides.contains(&0) || dilations.contains(&0)
    {
        return None;
    }
    let (_, _, out) =
        conv_pads_and_output_shape("Conv", &node, &in_hw, &kernel, &strides, &dilations).ok()?;
    out.try_into().ok()
}

/// The first `len` values of `y`'s spare capacity, which `try_reserved_vec` reserved.
fn spare(y: &mut Vec<f32>, len: usize) -> &mut [MaybeUninit<f32>] {
    &mut y.spare_capacity_mut()[..len]
}

pub(crate) fn conv(node: &Node, inputs: &[Option<&Tensor>]) -> Result<Vec<Tensor>> {
    let (y, _) = conv_epilogue(node, inputs, None, Epilogue::None)?;
    Ok(vec![y])
}

/// `Conv<float>::Compute` (`conv.cc`): grouped im2col + `sgemm`, N-d
/// through the shared `im2col_cols`. The work is cut into units, a
/// `(batch, group)` pair by a tile of output columns (`ColTiles`): a unit
/// im2cols only its tile into a buffer of at most `CONV_COL_BUDGET` bytes
/// and runs one `sgemm_cols` for those columns, so the scratch stays
/// bounded however large the image (MLAS's segmented expand-then-gemm does
/// the same). When all pairs' whole matrices together fit `CONV_WHOLE_MAX`,
/// each pair is one tile. When the kernel is all-1s with unit
/// stride/dilation and no padding, `im2col` is skipped entirely and the input slice is handed to
/// the gemm directly -- ORT's own fast path (`conv.cc`'s
/// `HasStridesOneAndNoPadding` check).
///
/// Each group's output rows get `act(y + bias + z)` after its gemm calls
/// (`Epilogue::apply_rows`, threaded over independent chunks like
/// the standalone ops): the bias, then `z`'s element, then the activation,
/// the same f32 operations in the same order as separate Conv, Add and
/// activation nodes. `z` applies only when it has
/// exactly the output's shape and the output is 4-D (ORT's FusedConv
/// condition); otherwise neither `z` nor `act` is applied and the flag
/// returned is false, so the caller can run them unfused.
///
/// A 2-D depthwise conv (`group == C == M`) that `window_2d` covers skips
/// all of that for `turbonnx_cpu::depthwise_conv2d_f32`: a direct sliding
/// window, threaded over `(n, c)` planes or bands of output rows, applying
/// the same bias, `z` and activation to each few rows as they finish.
pub(crate) fn conv_epilogue(
    node: &Node,
    inputs: &[Option<&Tensor>],
    z: Option<&ArrayD<f32>>,
    act: Epilogue,
) -> Result<(Tensor, bool)> {
    conv_with_budget(node, inputs, z, act, CONV_COL_BUDGET, CONV_WHOLE_MAX)
}

/// `conv_epilogue` with `budget` bytes of column matrix per tile, or one
/// tile when the whole matrix is at most `whole_max` bytes.
fn conv_with_budget(
    node: &Node,
    inputs: &[Option<&Tensor>],
    z: Option<&ArrayD<f32>>,
    act: Epilogue,
    budget: usize,
    whole_max: usize,
) -> Result<(Tensor, bool)> {
    // A node holding U in Winograd's form dropped W at load: it runs from U alone.
    let held = node
        .cache
        .winograd
        .as_ref()
        .map(|_| &node.cache.weight_shape[..]);
    let p = conv_prelude("Conv", node, inputs, held)?;

    let x_shape = p.xa.shape().to_vec();
    let w_shape = p.w_shape.clone();
    let (n, c, m) = (x_shape[0], x_shape[1], w_shape[0]);
    let group = parse_group("Conv", node)?;
    check_conv_channels("Conv", c, w_shape[1], m, group)?;
    check_bias_shape("Conv", p.bias, m)?;

    let (pad_head, pad_tail, out_dims) = conv_pads_and_output_shape(
        "Conv",
        node,
        &p.in_dims,
        &p.kernel_shape,
        &p.strides,
        &p.dilations,
    )?;

    let mut shape = vec![n, m];
    shape.extend_from_slice(&out_dims);
    let fused = z.is_none_or(|z| shape.len() == 4 && z.shape() == shape.as_slice());
    let z = z.filter(|_| fused).map(|z| z.as_standard_layout());
    let z_data = z
        .as_ref()
        .map(|z| z.as_slice().expect("standard layout is contiguous"));
    let act = if fused { act } else { Epilogue::None };

    let c_per_group = c / group;
    let m_per_group = m / group;
    let in_spatial = checked_product("Conv", &p.in_dims)?;
    let out_spatial = checked_product("Conv", &out_dims)?;
    let kernel_size = checked_product("Conv", &p.kernel_shape)?;
    let kernel_dim = checked_product("Conv", &[c_per_group, kernel_size])?;
    let w_group_size = checked_product("Conv", &[m_per_group, kernel_dim])?;

    let y_len = checked_product("Conv", &[n, m, out_spatial])?;
    // Never zero-filled: every path below writes each element once, then sets the length.
    let mut y: Vec<f32> = try_reserved_vec("Conv", y_len)?;

    let x_cow = p.xa.as_standard_layout();
    let x_data = x_cow.as_slice().expect("standard layout is contiguous");
    let w_cow = p.wa.map(|w| w.as_standard_layout());
    let w_data = w_cow
        .as_ref()
        .map(|w| w.as_slice().expect("standard layout is contiguous"));
    let b_cow = p.bias.map(|b| b.as_standard_layout());
    let b_data = b_cow
        .as_ref()
        .map(|b| b.as_slice().expect("standard layout is contiguous"));

    // Winograd (G-R13), from U at every output size. The session dropped W (it stores U only
    // where every reader of W runs from U), so a shape U cannot take is an error, not im2col.
    if let Some(u) = &node.cache.winograd {
        let g = (group == 1 && u.c_in() == c && u.c_out() == m)
            .then(|| winograd_geom(n, c, &p.in_dims, &pad_head, &out_dims))
            .flatten()
            .filter(|g| winograd_applies(g, m, group))
            .ok_or_else(|| {
                TurbonnxError::Shape(format!(
                    "Conv: X {x_shape:?} does not fit the weight packed for Winograd"
                ))
            })?;
        winograd_3x3_f32_uninit(x_data, u, b_data, z_data, &g, &act, spare(&mut y, y_len))
            .map_err(cpu_err)?;
        // SAFETY: on `Ok` the kernel has written all `y_len` values.
        unsafe { y.set_len(y_len) };
        crate::ops::count_winograd();
        let y = ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape");
        return Ok((Tensor::F32(y), fused));
    }
    let w_data = w_data.ok_or_else(|| TurbonnxError::Model("Conv: no W".to_string()))?;

    // Depthwise (one filter per channel) 2-D: the direct kernel, with the
    // epilogue fused per few output rows.
    let depthwise = group == c && m == c;
    if let Some(g) = depthwise
        .then(|| {
            window_2d(
                n,
                c,
                &p.in_dims,
                &p.kernel_shape,
                &p.strides,
                &p.dilations,
                &pad_head,
                &pad_tail,
                &out_dims,
            )
        })
        .flatten()
    {
        depthwise_conv2d_f32_uninit(
            x_data,
            w_data,
            b_data,
            z_data,
            &g,
            &act,
            spare(&mut y, y_len),
        )
        .map_err(cpu_err)?;
        // SAFETY: on `Ok` the kernel has written all `y_len` values.
        unsafe { y.set_len(y_len) };
        crate::ops::count_direct();
        let y = ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape");
        return Ok((Tensor::F32(y), fused));
    }

    let fast_path = kernel_size == 1
        && p.strides.iter().all(|&s| s == 1)
        && pad_head.iter().all(|&ph| ph == 0)
        && pad_tail.iter().all(|&pt| pt == 0)
        && p.dilations.iter().all(|&d| d == 1);
    // The pointwise fast path reads x in place: no column buffer, one tile.
    // Small matrices are one tile too (see `CONV_WHOLE_MAX`).
    let whole = [kernel_dim, out_spatial, 4, n, group]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .is_some_and(|b| b <= whole_max);
    let tiles = if fast_path || whole {
        ColTiles::whole(out_spatial)
    } else {
        ColTiles::new(kernel_dim, out_spatial, budget)
    };
    // `turbonnx_cpu::Sgemm` reads im2col's row-major tile (or x itself) in
    // place and fuses the epilogue per block; on the gemm crate the epilogue
    // runs after. (im2col writing straight into Sgemm's 16-column panels
    // measured 8-15% slower at 1 thread and up to 2.5x at 10: Task 8e.)
    let own = own_sgemm(node, m_per_group, tiles.max_width());
    let col_len = checked_product("Conv", &[kernel_dim, tiles.max_width()])?;
    let y_group_len = m_per_group * out_spatial;
    let pairs = n * group;
    let units = checked_product("Conv", &[pairs, tiles.count])?;
    let w_len = checked_product("Conv", &[group, w_group_size])?;
    if w_data.len() < w_len
        || x_data.len() < checked_product("Conv", &[pairs, c_per_group, in_spatial])?
    {
        return Err(TurbonnxError::Shape(
            "Conv: X or W is smaller than its shape says".to_string(),
        ));
    }
    if y_len == 0 {
        let y = ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape");
        return Ok((Tensor::F32(y), fused));
    }
    let y_ptr = SyncPtr(y.as_mut_ptr());
    // Each group's activation: its own channels' PRelu slopes.
    let acts = (0..group)
        .map(|g| act.from_channel(g * m_per_group))
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(cpu_err)?;

    // The epilogue's operands for a pair's rows from column `start`.
    let epilogue = |pair: usize, start: usize| {
        let g = pair % group;
        let y_off = pair * y_group_len;
        (act != Epilogue::None || b_data.is_some() || z_data.is_some()).then(|| GemmEpilogue {
            act: acts[g].clone(),
            bias: b_data.map(|b| &b[g * m_per_group..(g + 1) * m_per_group]),
            z: z_data.map(|z| &z[y_off + start..y_off + y_group_len]),
            ldz: out_spatial,
        })
    };
    // One unit, `(batch, group)` pair by column tile: im2col of the tile
    // (unless the fast path reads x directly), then one GEMM into that
    // pair's rows of `y`, those columns. Every output element is written by
    // exactly one unit, whose one GEMM call computes its whole sum.
    // Bounded: each offset below ends at most at the full length of its
    // buffer -- `x` (`pairs * c_per_group * in_spatial`, checked above), `W`
    // (`group * w_group_size`, checked above) or `y` (`y_len`, checked
    // above: a pair's rows end at `(pair + 1) * y_group_len`).
    let unit = |u: usize, col: &mut [MaybeUninit<f32>]| -> Result<()> {
        let (pair, t) = (u / tiles.count, u % tiles.count);
        let g = pair % group;
        let cols = tiles.range(t);
        let width = cols.len();
        let x_off = pair * c_per_group * in_spatial;
        let x_group = &x_data[x_off..x_off + c_per_group * in_spatial];
        let (b, ldb): (&[f32], usize) = if fast_path {
            (&x_group[cols.start..], in_spatial)
        } else {
            let col = &mut col[..kernel_dim * width];
            im2col_cols(
                col,
                x_group,
                c_per_group,
                &p.in_dims,
                &p.kernel_shape,
                &pad_head,
                &p.strides,
                &p.dilations,
                &out_dims,
                0.0,
                cols.clone(),
                true,
            );
            // SAFETY: `im2col_cols` has written every element of `col`.
            let col = unsafe { std::slice::from_raw_parts(col.as_ptr().cast::<f32>(), col.len()) };
            (col, width)
        };
        let w_group = &w_data[g * w_group_size..(g + 1) * w_group_size];
        // SAFETY: rows `0..m_per_group` of this pair, columns `cols`, lie
        // inside `y` (see above), and no other unit writes them: units
        // differ in their pair (disjoint rows) or their tile (disjoint
        // columns). `y` is not otherwise touched until every unit is done.
        let dst = unsafe { y_ptr.at(pair * y_group_len + cols.start) };
        if own {
            let gemm = Sgemm {
                m: m_per_group,
                n: width,
                k: kernel_dim,
                alpha: 1.0,
                a: MatA {
                    data: w_group,
                    ld: kernel_dim,
                    trans: false,
                },
                b: MatB::Plain {
                    data: b,
                    ld: ldb,
                    trans: false,
                },
                beta: 0.0,
                epilogue: epilogue(pair, cols.start),
                // Threads inside a unit only while units alone leave
                // threads idle: a split of one tile's columns re-reads
                // all of W per part (1.3x slower on PP-OCRv6's
                // 64 x 2304 x 130 tiles at 10 threads, Task 8e).
                parallel: units < rayon::current_num_threads(),
            };
            // SAFETY: as above: this unit's block of `y`, row stride
            // `out_spatial`.
            return unsafe { gemm.run_raw(dst, out_spatial) }.map_err(cpu_err);
        }
        // SAFETY: as above.
        unsafe {
            sgemm_cols(
                m_per_group,
                width,
                kernel_dim,
                w_group,
                kernel_dim,
                b,
                ldb,
                dst,
                out_spatial,
                gemm::Parallelism::Rayon(0),
            );
        }
        Ok(())
    };
    // Units run as rayon tasks when there are at least two and the conv is
    // big enough, otherwise one by one; either way each unit's im2col and
    // gemm may thread inside too, so a few large units still use every
    // thread. At most one task per thread claims units one at a time and
    // owns one column buffer (one tile) for all of them: a conv holds at
    // most `threads` buffers, nested rayon steals included, and frees them
    // all before it returns. Letting each rayon split take its own buffer
    // instead measured 3-6% faster on the PP-OCR detectors (a thread blocked
    // in the gemm's `join` steals a pending unit) at 10-25 MiB more run RSS.
    // Only the one-by-one path's buffer is a session slot (`slot`): a rayon
    // task may or may not run on the run's own thread, where the slots are,
    // so its buffer is a plain allocation and each run asks the slots for
    // the same buffers. Keeping one tile per worker across convs instead
    // (G-R6's per-worker scratch) measured 2-13 MiB more RSS at default
    // threads on YuNet, PP-OCRv5/v6 det and AuraFace (G1 Task 4 report).
    // The buffer is
    // never zero-filled; im2col writes each unit's columns whole before its
    // gemm reads them. The tiles depend on the shape alone and each output
    // is written by one gemm call, so the schedule never changes a bit.
    let col_len = if fast_path { 0 } else { col_len };
    let next = std::sync::atomic::AtomicUsize::new(0);
    let run_units = |slot: bool| -> Result<()> {
        let mut col: Vec<f32> = if slot {
            try_reserved_vec("Conv", col_len)?
        } else {
            let mut v = Vec::new();
            v.try_reserve_exact(col_len)
                .map_err(|_| crate::ops::shape_overflow("Conv"))?;
            v
        };
        let in_use = (col_len > 0).then(|| InUse::new(col_len * 4));
        loop {
            let u = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if u >= units {
                drop(in_use);
                crate::ops::arena::give_back(col);
                return Ok(());
            }
            unit(u, &mut col.spare_capacity_mut()[..col_len])?;
        }
    };
    // At most one task per thread: each holds a column buffer.
    let tasks = turbonnx_cpu::par::parts(
        y_len.saturating_mul(kernel_dim),
        turbonnx_cpu::par::Work::Macs,
        units.min(rayon::current_num_threads()),
    );
    if tasks > 1 {
        (0..tasks)
            .into_par_iter()
            .try_for_each(|_| run_units(false))?;
    } else {
        run_units(true)?;
    }
    // SAFETY: every unit has run, each writing its block of `y` whole (see `unit`), and the
    // blocks cover all `y_len` values.
    unsafe { y.set_len(y_len) };
    // The epilogue, pair by pair, over the finished rows (fused into the
    // GEMM blocks on `turbonnx_cpu::Sgemm`).
    let fused_rows = if own { 0 } else { pairs };
    for (pair, y_group) in y
        .chunks_mut(y_group_len.max(1))
        .enumerate()
        .take(fused_rows)
    {
        let g = pair % group;
        let y_off = pair * y_group_len;
        acts[g]
            .apply_rows(
                y_group,
                out_spatial,
                b_data.map(|b| &b[g * m_per_group..(g + 1) * m_per_group]),
                z_data.map(|z| &z[y_off..y_off + y_group_len]),
            )
            .map_err(cpu_err)?;
    }

    let y = ArrayD::from_shape_vec(IxDyn(&shape), y).expect("length matches shape");
    Ok((Tensor::F32(y), fused))
}

#[cfg(test)]
mod tests {
    use ndarray::{ArrayD, Axis, IxDyn, Slice};
    use turbonnx_cpu::Epilogue;

    use super::{ColTiles, MIN_TILE_COLS, conv_with_budget, pack_winograd_owned};
    use crate::onnx::{AttributeProto, NodeProto};
    use crate::ops::Node;
    use crate::tensor::Tensor;

    fn ints(name: &str, v: &[i64]) -> AttributeProto {
        AttributeProto {
            name: name.to_string(),
            ints: v.to_vec(),
            r#type: 7,
            ..Default::default()
        }
    }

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

    fn tensor(shape: &[usize], seed: u64) -> Tensor {
        let n = shape.iter().product();
        Tensor::F32(ArrayD::from_shape_vec(IxDyn(shape), values(n, seed)).unwrap())
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        match t {
            Tensor::F32(a) => a.iter().map(|v| v.to_bits()).collect(),
            _ => panic!("F32 expected"),
        }
    }

    /// Every tile is wider than 64 columns (where the gemm crate's depth
    /// blocking would change) unless the conv has 64 or fewer, the tiles
    /// cover the columns once in order, and none exceeds its target.
    #[test]
    fn col_tiles_cover_and_stay_wide() {
        for kernel_dim in [1, 9, 27, 144, 576, 4608, 1 << 20] {
            for cols in [
                0, 1, 63, 64, 65, 129, 131, 255, 256, 257, 1000, 4097, 65536, 1_000_003,
            ] {
                for budget in [1 << 12, 1 << 20, 1 << 24] {
                    let t = ColTiles::new(kernel_dim, cols, budget);
                    let target = (budget / 4 / kernel_dim).max(MIN_TILE_COLS);
                    let mut next = 0;
                    for i in 0..t.count {
                        let r = t.range(i);
                        assert_eq!(r.start, next, "{kernel_dim} {cols} {budget}");
                        assert!(r.len() <= target && r.len() <= t.max_width());
                        assert!(
                            r.len() > 64 || t.count == 1,
                            "{kernel_dim} {cols} {budget}: {r:?}"
                        );
                        next = r.end;
                    }
                    assert_eq!(next, cols, "{kernel_dim} {cols} {budget}");
                }
            }
        }
    }

    /// Tiled convs (a small budget: many tiles, odd widths) give the bits of
    /// the untiled one (a budget no column matrix here reaches), at 1, 8 and
    /// 3 threads: 1-D to 3-D, strides, pads, dilations, groups, a batch, the
    /// pointwise fast path, tiles that start inside a long trailing pad, one
    /// output channel per group, and a bias with a fused activation.
    #[test]
    fn tiled_conv_matches_untiled() {
        struct Case {
            x: Vec<usize>,
            w: Vec<usize>,
            attrs: Vec<AttributeProto>,
        }
        let case = |x: &[usize], w: &[usize], attrs: Vec<AttributeProto>| Case {
            x: x.to_vec(),
            w: w.to_vec(),
            attrs,
        };
        let cases = [
            case(
                &[1, 3, 61, 67],
                &[8, 3, 3, 3],
                vec![ints("pads", &[1, 1, 1, 1])],
            ),
            case(
                &[2, 8, 40, 37],
                &[16, 8, 3, 3],
                vec![ints("strides", &[2, 1]), ints("pads", &[0, 1, 2, 1])],
            ),
            case(
                &[1, 4, 33, 47],
                &[6, 2, 5, 3],
                vec![
                    ints("dilations", &[2, 1]),
                    ints("pads", &[4, 1, 4, 1]),
                    AttributeProto {
                        name: "group".into(),
                        i: 2,
                        r#type: 2,
                        ..Default::default()
                    },
                ],
            ),
            case(&[1, 5, 3001], &[7, 5, 3], vec![ints("pads", &[1, 1])]),
            case(
                &[1, 2, 9, 17, 19],
                &[3, 2, 3, 3, 3],
                vec![ints("pads", &[1, 1, 1, 1, 1, 1])],
            ),
            case(&[1, 32, 50, 50], &[24, 32, 1, 1], vec![]),
            // Tiles that start inside a long trailing pad: all pad, no input.
            case(&[1, 2, 50], &[3, 2, 3], vec![ints("pads", &[0, 400])]),
            case(
                &[1, 2, 7, 20],
                &[3, 2, 3, 3],
                vec![ints("pads", &[0, 0, 0, 300])],
            ),
            case(
                &[1, 64, 30, 30],
                &[70, 64, 3, 3],
                vec![ints("pads", &[1, 1, 1, 1])],
            ),
            // One output channel per group: gemm's matrix-vector path.
            case(
                &[1, 4, 40, 37],
                &[1, 4, 3, 3],
                vec![ints("pads", &[1, 1, 1, 1])],
            ),
            case(
                &[1, 6, 40, 37],
                &[3, 2, 3, 3],
                vec![
                    ints("pads", &[1, 1, 1, 1]),
                    AttributeProto {
                        name: "group".into(),
                        i: 3,
                        r#type: 2,
                        ..Default::default()
                    },
                ],
            ),
        ];
        let pool = |n| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
        };
        for (ci, c) in cases.iter().enumerate() {
            let x = tensor(&c.x, ci as u64 + 1);
            let w = tensor(&c.w, ci as u64 + 100);
            let b = tensor(&[c.w[0]], ci as u64 + 200);
            let proto = NodeProto {
                op_type: "Conv".into(),
                attribute: c.attrs.clone(),
                ..Default::default()
            };
            let node = Node::new("Conv", 11, &proto);
            let inputs = [Some(&x), Some(&w), Some(&b)];
            let run = |budget: usize| {
                conv_with_budget(&node, &inputs, None, Epilogue::Relu, budget, 0)
                    .unwrap()
                    .0
            };
            let whole = pool(1).install(|| run(usize::MAX / 2));
            for budget in [1 << 12, 1 << 16, 1 << 20] {
                for threads in [1, 8, 3] {
                    let got = pool(threads).install(|| run(budget));
                    assert!(
                        bits(&got) == bits(&whole),
                        "case {ci}, budget {budget}, {threads} threads"
                    );
                }
            }
        }
    }

    /// A standard-layout weight whose buffer holds values before or after its own (an offset,
    /// or spare values) packs from its own values, never a panic.
    #[test]
    fn pack_winograd_owned_takes_a_view_with_spare_values() {
        let c = 32;
        let full = ArrayD::from_shape_vec(
            IxDyn(&[3, c, 3, 3]),
            (0..3 * c * 9).map(|v| v as f32 / 97.0).collect(),
        )
        .expect("shape");
        for (from, to) in [(0, 1), (1, 2), (1, 3), (0, 3)] {
            let mut w = full.clone();
            w.slice_axis_inplace(Axis(0), Slice::from(from..to));
            let u = pack_winograd_owned(w).expect("packs");
            assert_eq!((u.c_out(), u.c_in()), (to - from, c), "{from}..{to}");
            assert_eq!(u.bytes(), 16 * (to - from) * c * 4, "{from}..{to}");
        }
    }
}
