//! A session's activation arena: buffers freed during a run are kept, by
//! element type, and handed to later allocations of a compatible size, in
//! that run and the next ones, instead of going back to the allocator.
//!
//! Why: macOS libmalloc serves blocks above 8 MiB from its large cache,
//! which keeps freed regions resident but hands each one only to a request
//! of about its own size, so a run's large buffers of varying sizes pile up
//! in it (PP-OCRv6 det: ~100 MiB over the live peak). Keeping and reusing
//! our own large blocks bounds them by what the runs need at once, as ORT's
//! arena does. Smaller blocks are left to libmalloc (`MIN_BLOCK`).
//!
//! How: `Session::run` checks an `Arena` out of its session and installs it
//! on the thread that runs the nodes (`scoped`). `ops::try_reserved_vec` and
//! `try_filled_vec` take a block from the installed arena when one fits
//! (`alloc`), and the session gives each value back at its last use
//! (`recycle`). Off that thread, or with no arena installed (an op run
//! outside a `Session`), every call is plain allocation. A block always
//! leaves the arena as an empty `Vec` (length 0), so nothing stale can be
//! read through it in safe code; the caller writes what it reads, as with a
//! fresh one.
//!
//! A kernel that allocates a large buffer around the arena (`vec!`, ndarray's
//! own constructors) needs new memory while the arena may hold a block it
//! could have used: stt_int8 peaked 41 MiB higher until its Cast copy and
//! LayerNormalization output came through `try_reserved_vec`.

use std::any::{Any, TypeId};
use std::borrow::Cow;
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

use ndarray::ArrayD;

use crate::tensor::Tensor;

/// The smallest block, in bytes, the arena handles. Up to 8 MiB libmalloc's
/// tiny, small and medium zones already reuse a freed block for any later
/// request, splitting it; an arena holding such blocks keeps them from the
/// gemm packing buffers and other allocations that would have reused them,
/// and was measured to raise RSS (RTMPose +3.5 MiB with a 4 MiB floor,
/// PP-OCRv5 det +17 MiB with 16 KiB).
pub(crate) const MIN_BLOCK: usize = (8 << 20) + 1;

/// The default cap on the bytes an arena holds free.
pub const DEFAULT_ARENA_CAP: usize = 1 << 30;

/// The environment variable that overrides the arena cap, in bytes; `0`
/// turns the arena off.
pub const ARENA_BYTES_ENV: &str = "TURBONNX_ARENA_BYTES";

/// The cap, read from the environment once per process. A value that is
/// not a plain byte count is ignored (the default holds): the arena moves
/// no bits, so a typo must not stop a run.
pub(crate) fn arena_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var(ARENA_BYTES_ENV)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(DEFAULT_ARENA_CAP)
    })
}

/// One element type's free blocks, each with the run it was freed in.
struct Pool<T>(Vec<(Vec<T>, u64)>);

impl<T> Default for Pool<T> {
    fn default() -> Self {
        Pool(Vec::new())
    }
}

impl<T> Pool<T> {
    /// A free block of exactly `cap` elements when `exact`, else the
    /// smallest free block of at least `cap`. Any larger block will do (a
    /// tighter fit was measured to keep more blocks): a graph output that
    /// lands in a much larger one is copied out by `fit`.
    fn take(&mut self, cap: usize, exact: bool) -> Option<Vec<T>> {
        let (i, _) = self
            .0
            .iter()
            .enumerate()
            .filter(|(_, (v, _))| {
                if exact {
                    v.capacity() == cap
                } else {
                    v.capacity() >= cap
                }
            })
            .min_by_key(|(_, (v, _))| v.capacity())?;
        Some(self.0.swap_remove(i).0)
    }

    /// Frees the blocks freed before run `run`, adding their count and
    /// bytes to `stats`.
    fn evict(&mut self, run: u64, stats: &mut ArenaStats) {
        self.0.retain(|(v, freed)| {
            let keep = *freed >= run;
            if !keep {
                stats.evicted += 1;
                stats.held -= v.capacity() * std::mem::size_of::<T>();
            }
            keep
        });
    }
}

/// What an arena has done since it was made, for the probe tests.
#[doc(hidden)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ArenaStats {
    /// Allocations served from a free block.
    pub reused: u64,
    /// Allocations of a pooled type and size that no free block could
    /// serve, left to the allocator.
    pub fresh: u64,
    /// Blocks given back and kept.
    pub kept: u64,
    /// Blocks given back but freed instead, because the cap was reached.
    pub over_cap: u64,
    /// Blocks freed at the end of a run because no allocation took them
    /// during it.
    pub evicted: u64,
    /// Bytes held free now.
    pub held: usize,
}

/// Free blocks of the element types activations come in.
#[derive(Default)]
pub(crate) struct Arena {
    f32: Pool<f32>,
    i32: Pool<i32>,
    i64: Pool<i64>,
    i8: Pool<i8>,
    u8: Pool<u8>,
    cap: usize,
    /// Runs this arena has ended (`end_run`).
    runs: u64,
    /// The blocks this arena handed out in this run (by address): only
    /// these come back to it. Any other buffer (a caller's input, an
    /// output ndarray built itself) is freed, so what the arena holds is
    /// what its own allocations need, not whatever passes through.
    out: std::collections::HashSet<usize>,
    /// This run's requests so far, in order: (type, length, capacity of the
    /// block given). At the end of the run it becomes `plan`.
    seen: Vec<(TypeId, usize, usize)>,
    /// The last run's requests. A run whose request number `k` has the
    /// same type and length as the last run's takes a block of the same
    /// capacity (making one if none is free), so the same input shapes give
    /// every run the same blocks: nothing is allocated or freed after the
    /// first run. Any other request takes the smallest free block that
    /// holds it.
    plan: Vec<(TypeId, usize, usize)>,
    stats: ArenaStats,
}

impl std::fmt::Debug for Arena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Arena")
            .field("cap", &self.cap)
            .field("stats", &self.stats)
            .finish()
    }
}

impl Arena {
    pub(crate) fn new(cap: usize) -> Arena {
        Arena {
            cap,
            ..Default::default()
        }
    }

    pub(crate) fn stats(&self) -> ArenaStats {
        self.stats
    }

    /// Ends a run: frees each block that was free all through it, since
    /// the runs do not need it. Without this a block freed every run that
    /// no allocation fits (a caller's input, say) would pile up to the cap.
    pub(crate) fn end_run(&mut self) {
        let (run, stats) = (self.runs, &mut self.stats);
        self.f32.evict(run, stats);
        self.i32.evict(run, stats);
        self.i64.evict(run, stats);
        self.i8.evict(run, stats);
        self.u8.evict(run, stats);
        // What is still out is the caller's now (a graph output).
        self.out.clear();
        self.plan = std::mem::take(&mut self.seen);
        self.runs += 1;
    }

    /// The pool of `T`, when `T` is one of the pooled element types.
    fn pool<T: 'static>(&mut self) -> Option<&mut Pool<T>> {
        let t = TypeId::of::<T>();
        let pool: &mut dyn Any = if t == TypeId::of::<f32>() {
            &mut self.f32
        } else if t == TypeId::of::<i32>() {
            &mut self.i32
        } else if t == TypeId::of::<i64>() {
            &mut self.i64
        } else if t == TypeId::of::<i8>() {
            &mut self.i8
        } else if t == TypeId::of::<u8>() {
            &mut self.u8
        } else {
            return None;
        };
        pool.downcast_mut()
    }

    /// A free block with room for `len` elements, else a new one; `None`
    /// when `T` is not pooled or the allocation fails.
    fn alloc<T: 'static>(&mut self, len: usize) -> Option<Vec<T>> {
        let ty = TypeId::of::<T>();
        let planned = self
            .plan
            .get(self.seen.len())
            .filter(|&&(t, l, _)| t == ty && l == len)
            .map(|&(_, _, cap)| cap);
        let cap = planned.unwrap_or(len);
        let v = match self.pool::<T>()?.take(cap, planned.is_some()) {
            Some(v) => {
                self.stats.reused += 1;
                self.stats.held -= v.capacity() * std::mem::size_of::<T>();
                v
            }
            None => {
                let mut v = Vec::new();
                v.try_reserve_exact(cap).ok()?;
                self.stats.fresh += 1;
                v
            }
        };
        self.seen.push((ty, len, v.capacity()));
        self.out.insert(v.as_ptr() as usize);
        Some(v)
    }

    fn put<T: Copy + 'static>(&mut self, mut v: Vec<T>) {
        let bytes = v.capacity() * std::mem::size_of::<T>();
        if bytes < MIN_BLOCK || !self.out.remove(&(v.as_ptr() as usize)) {
            return;
        }
        if self.stats.held.saturating_add(bytes) > self.cap {
            self.stats.over_cap += 1;
            return;
        }
        poison(&mut v);
        v.clear();
        let run = self.runs;
        if let Some(pool) = self.pool::<T>() {
            pool.0.push((v, run));
            self.stats.held += bytes;
            self.stats.kept += 1;
        }
    }
}

thread_local! {
    /// The arena of the run whose nodes this thread is running, if any.
    static CURRENT: RefCell<Option<Arena>> = const { RefCell::new(None) };
}

/// Runs `f` with `arena` installed on this thread, then returns `f`'s result
/// and the arena. A run nested inside another on one pool worker installs
/// its own and puts the outer one back after; if `f` panics, the outer one
/// is put back and `arena` is dropped.
pub(crate) fn scoped<R>(arena: Arena, f: impl FnOnce() -> R) -> (R, Arena) {
    struct Restore(Option<Arena>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let saved = self.0.take();
            let _ = CURRENT.try_with(|c| {
                if let Ok(mut c) = c.try_borrow_mut() {
                    *c = saved;
                }
            });
        }
    }
    let restore = Restore(CURRENT.with(|c| c.borrow_mut().replace(arena)));
    let r = f();
    let mine = CURRENT.with(|c| c.borrow_mut().take());
    drop(restore);
    (r, mine.unwrap_or_default())
}

/// A free block of the installed arena with room for `len` elements of `T`
/// (an empty `Vec`), or `None` for the caller to allocate.
pub(crate) fn alloc<T: 'static>(len: usize) -> Option<Vec<T>> {
    if len.saturating_mul(std::mem::size_of::<T>()) < MIN_BLOCK {
        return None;
    }
    CURRENT
        .try_with(|c| c.try_borrow_mut().ok()?.as_mut()?.alloc(len))
        .ok()
        .flatten()
}

/// Gives `v`'s block to the installed arena, or frees it.
pub(crate) fn give_back<T: Copy + 'static>(v: Vec<T>) {
    let _ = CURRENT.try_with(|c| {
        if let Ok(mut c) = c.try_borrow_mut()
            && let Some(arena) = c.as_mut()
        {
            arena.put(v);
        }
    });
}

/// Gives `t`'s buffer to the installed arena, or frees it.
pub(crate) fn recycle(t: Tensor) {
    match t {
        Tensor::F32(a) => give_back(a.into_raw_vec_and_offset().0),
        Tensor::I32(a) => give_back(a.into_raw_vec_and_offset().0),
        Tensor::I64(a) => give_back(a.into_raw_vec_and_offset().0),
        Tensor::I8(a) => give_back(a.into_raw_vec_and_offset().0),
        Tensor::U8(a) => give_back(a.into_raw_vec_and_offset().0),
        Tensor::F64(_) | Tensor::Bool(_) => {}
    }
}

/// `t` in a buffer of its own size when it sits in a much larger block of
/// the arena (a graph output about to go to the caller): copied out, and
/// the block given back. Anything else is returned as it is.
pub(crate) fn fit(t: Tensor) -> Tensor {
    fn fit<T: Copy + 'static>(a: ArrayD<T>) -> ArrayD<T> {
        if !a.is_standard_layout() {
            return a;
        }
        let (dim, n) = (a.raw_dim(), a.len());
        let (v, off) = a.into_raw_vec_and_offset();
        let off = off.unwrap_or(0);
        let data = if off == 0 && v.len() == n && v.capacity() <= n.saturating_add(n / 8) {
            v
        } else {
            let exact = v[off..off + n].to_vec();
            give_back(v);
            exact
        };
        ArrayD::from_shape_vec(dim, data).expect("length matches shape")
    }
    match t {
        Tensor::F32(a) => Tensor::F32(fit(a)),
        Tensor::I32(a) => Tensor::I32(fit(a)),
        Tensor::I64(a) => Tensor::I64(fit(a)),
        Tensor::I8(a) => Tensor::I8(fit(a)),
        Tensor::U8(a) => Tensor::U8(fit(a)),
        t @ (Tensor::F64(_) | Tensor::Bool(_)) => t,
    }
}

/// `recycle` for each input an op owned and did not keep.
pub(crate) fn recycle_owned<'t>(inputs: impl IntoIterator<Item = Option<Cow<'t, Tensor>>>) {
    for t in inputs.into_iter().flatten() {
        if let Cow::Owned(t) = t {
            recycle(t);
        }
    }
}

/// `a.clone()`, into a free block when `a` is in standard layout (the
/// copy then has `a`'s layout either way).
pub(crate) fn clone_array<T: Copy + 'static>(a: &ArrayD<T>) -> ArrayD<T> {
    let Some(src) = a.as_slice() else {
        return a.clone();
    };
    match alloc::<T>(src.len()) {
        Some(mut v) => {
            v.extend_from_slice(src);
            ArrayD::from_shape_vec(a.raw_dim(), v).expect("length matches shape")
        }
        None => a.clone(),
    }
}

/// `a.as_standard_layout().into_owned()`, into a free block when one fits.
pub(crate) fn standard_copy<T: Copy + 'static>(a: &ArrayD<T>) -> ArrayD<T> {
    match alloc::<T>(a.len()) {
        Some(mut v) => {
            match a.as_slice() {
                Some(src) => v.extend_from_slice(src),
                None => v.extend(a.iter().copied()),
            }
            ArrayD::from_shape_vec(a.raw_dim(), v).expect("length matches shape")
        }
        None => a.as_standard_layout().into_owned(),
    }
}

static POISON: AtomicBool = AtomicBool::new(false);

/// While on, every block given to an arena is first filled with garbage
/// (NaN, or `0x5A` bytes) over its whole capacity, so a test can show that
/// no kernel reads a reused block before writing it: the outputs must not
/// change.
#[doc(hidden)]
pub fn set_arena_poison(on: bool) {
    POISON.store(on, Ordering::Relaxed);
}

fn poison<T: Copy + 'static>(v: &mut Vec<T>) {
    if !POISON.load(Ordering::Relaxed) {
        return;
    }
    let garbage: [&dyn Any; 5] = [
        &f32::NAN,
        &0x5A5A_5A5Ai32,
        &0x5A5A_5A5A_5A5A_5A5Ai64,
        &0x5Ai8,
        &0x5Au8,
    ];
    if let Some(&g) = garbage.iter().find_map(|g| g.downcast_ref::<T>()) {
        v.clear();
        v.resize(v.capacity(), g);
    }
}
