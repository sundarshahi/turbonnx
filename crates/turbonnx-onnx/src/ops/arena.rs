//! A session's activation arena: large buffers freed during a run are kept,
//! by element type, and handed to later allocations of a compatible size
//! instead of going back to the allocator.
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
//! outside a `Session`, or `TURBONNX_ARENA_BYTES=0`), every call is plain
//! allocation and every arena-only path is skipped (`active`). A block
//! always leaves the arena as an empty `Vec` (length 0), so nothing stale can
//! be read through it in safe code; the caller writes what it reads, as with
//! a fresh one.
//!
//! What it must never do is make memory worse than plain allocation. A
//! kernel that allocates a large buffer around the arena (`vec!`, ndarray's
//! own constructors) cannot use a block the arena holds, where libmalloc
//! would have handed it the freed region; stt_int8 peaked 41 MiB higher
//! that way. Hence:
//! - every node output of at least `MIN_BLOCK` bytes the arena did not hand
//!   out is counted (`ArenaStats::foreign`) and makes the arena free its
//!   smallest held block at least as large and at most 1/8 larger (the
//!   sizes libmalloc would have reused for it), so the process does not go
//!   on holding both (`note_outputs`). The node and size are remembered, and in
//!   later runs that block is freed just before that node runs
//!   (`before_node`), so its own allocation gets the freed region from
//!   libmalloc, as without the arena. Only the first run of a shape can pay
//!   for such a kernel, at most one block per such output
//!   (`ArenaStats::foreign_held`);
//! - the common large-output kernels allocate through the arena.
//!
//! Keeping blocks from the first run on is what makes the arena pay: a first
//! run that gave its blocks back (to learn the foreign outputs first) left
//! them in libmalloc's large cache under the arena's own, and measured
//! 6-9 MiB over plain allocation on PP-OCRv5/v6 det at 10 runs.

use std::any::{Any, TypeId};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;

use ndarray::{ArrayD, ArrayViewD};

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
/// turns the arena off: no arena is made and every allocation is plain.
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
    /// smallest free block of at least `cap` and at most twice it. A far
    /// larger block is left for a request of its own size: serving a small
    /// one from it makes the next large one allocate afresh beside it, every
    /// run, over plain allocation's peak (a 9 MiB value in a 64 MiB block,
    /// +55 MiB). Measured on the ten models (load + 1 run): a 1/8 bound
    /// raised PP-OCRv5 det to 95 MiB against 85 without the arena, and gave
    /// up PP-OCRv6 det's 15 MiB saving; 2x keeps both at or under plain.
    ///
    /// ponytail: a size heuristic. STT int8 still loses ~20 MiB of the
    /// unbounded reuse; the planned activation buffer (G1) replaces it.
    fn take(&mut self, cap: usize, exact: bool) -> Option<Vec<T>> {
        let (i, _) = self
            .0
            .iter()
            .enumerate()
            .filter(|(_, (v, _))| {
                if exact {
                    v.capacity() == cap
                } else {
                    (cap..=cap.saturating_mul(2)).contains(&v.capacity())
                }
            })
            .min_by_key(|(_, (v, _))| v.capacity())?;
        Some(self.0.swap_remove(i).0)
    }

    /// The smallest free block of at least `bytes`: its index and bytes.
    fn smallest_from(&self, bytes: usize) -> Option<(usize, usize)> {
        self.0
            .iter()
            .enumerate()
            .map(|(i, (v, _))| (i, v.capacity() * std::mem::size_of::<T>()))
            .filter(|&(_, b)| b >= bytes)
            .min_by_key(|&(_, b)| b)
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
    /// Blocks freed again: at the end of a run because no allocation took
    /// them during it, or for a `foreign` output.
    pub evicted: u64,
    /// Node outputs of at least `MIN_BLOCK` bytes in buffers the arena did
    /// not hand out (a kernel that allocated around it).
    pub foreign: u64,
    /// `foreign` outputs made while the arena held a free block at least as
    /// large that it had not freed ahead of their node: a region the
    /// kernel's allocation could have reused. Only a shape's first run should
    /// add to it, unless the held block is over 1/8 larger than the output:
    /// that one is never freed for it (`free_one`), so it counts every run.
    pub foreign_held: u64,
    /// Bytes held free now.
    pub held: usize,
}

/// Whether `p` falls in one of the `[start, end)` byte ranges of `spans`.
fn within(spans: &BTreeMap<usize, usize>, p: usize) -> bool {
    spans
        .range(..=p)
        .next_back()
        .is_some_and(|(_, &end)| p < end)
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
    /// The blocks this arena handed out in this run, as byte ranges
    /// `[start, end)` of their capacity: only these come back to it. Any
    /// other buffer (a caller's input, an output ndarray built itself) is
    /// freed, so what the arena holds is what its own allocations need, not
    /// whatever passes through.
    ///
    /// Keyed by address alone, so the accounting can be skewed, never the
    /// memory safety (each block is a `Vec` with one owner): a block freed
    /// outside `give_back` whose address libmalloc then reuses for an
    /// outside buffer that comes back is adopted as the arena's; and a pool
    /// worker running a nested run while stealing another run's work gives
    /// that work's allocations and frees to its own installed arena.
    ///
    /// The same blind spot hides outputs from `note_output`: a block dropped
    /// outside `give_back` keeps its range here until `end_run`, and a
    /// kernel's own allocation that libmalloc places in it in the same run
    /// is taken for the arena's, so it is not counted `foreign` and plans no
    /// eviction. Only the probe and the eviction plan can miss it.
    out: BTreeMap<usize, usize>,
    /// Byte ranges of this run's feeds and `foreign` outputs, so an op
    /// that works in place on one is not counted again.
    known: BTreeMap<usize, usize>,
    /// The position of the node running now (`before_node`).
    node: usize,
    /// How many of the running node's `foreign` outputs already had a block
    /// freed for them before it ran. Known gap: a block the node itself
    /// gives back after that (an op that recycles an input before
    /// allocating) can sit beside such an output without being counted
    /// `foreign_held`.
    freed_ahead: usize,
    /// This run's `foreign` outputs: (node position, bytes). At the end of
    /// the run it becomes `foreign_plan`.
    foreign_seen: Vec<(usize, usize)>,
    /// The last run's `foreign` outputs, freed for ahead of their node.
    foreign_plan: Vec<(usize, usize)>,
    /// This run's requests so far, in order: (type, length, capacity of the
    /// block given). At the end of the run it becomes `plan`.
    seen: Vec<(TypeId, usize, usize)>,
    /// The last run's requests. A run whose request number `k` has the
    /// same type and length as the last run's takes a free block of the
    /// same capacity, so the same input shapes give every run the same
    /// blocks. Any other request takes the smallest free block that holds
    /// it, or a new one of its own length.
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
    /// no allocation fits would pile up to the cap.
    pub(crate) fn end_run(&mut self) {
        hooks::count_call();
        let (run, stats) = (self.runs, &mut self.stats);
        self.f32.evict(run, stats);
        self.i32.evict(run, stats);
        self.i64.evict(run, stats);
        self.i8.evict(run, stats);
        self.u8.evict(run, stats);
        // What is still out is the caller's now (a graph output).
        self.out.clear();
        self.known.clear();
        self.plan = std::mem::take(&mut self.seen);
        self.foreign_plan = std::mem::take(&mut self.foreign_seen);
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

    /// A free block with room for `len` elements, else a new one of `len`;
    /// `None` when `T` is not pooled or the allocation fails.
    fn alloc<T: 'static>(&mut self, len: usize) -> Option<Vec<T>> {
        hooks::count_call();
        let ty = TypeId::of::<T>();
        let planned = self
            .plan
            .get(self.seen.len())
            .filter(|&&(t, l, _)| t == ty && l == len)
            .map(|&(_, _, cap)| cap);
        let taken = self
            .pool::<T>()?
            .take(planned.unwrap_or(len), planned.is_some());
        let v = match taken {
            Some(v) => {
                self.stats.reused += 1;
                self.stats.held -= v.capacity() * std::mem::size_of::<T>();
                v
            }
            None => {
                let mut v = Vec::new();
                v.try_reserve_exact(len).ok()?;
                self.stats.fresh += 1;
                v
            }
        };
        self.seen.push((ty, len, v.capacity()));
        let start = v.as_ptr() as usize;
        let bytes = v.capacity() * std::mem::size_of::<T>();
        self.out.insert(start, start.saturating_add(bytes));
        Some(v)
    }

    fn put<T: Copy + 'static>(&mut self, mut v: Vec<T>) {
        hooks::count_call();
        let bytes = v.capacity() * std::mem::size_of::<T>();
        if bytes < MIN_BLOCK || self.out.remove(&(v.as_ptr() as usize)).is_none() {
            return;
        }
        if self.stats.held.saturating_add(bytes) > self.cap {
            self.stats.over_cap += 1;
            return;
        }
        hooks::poison(&mut v);
        v.clear();
        let run = self.runs;
        if let Some(pool) = self.pool::<T>() {
            pool.0.push((v, run));
            self.stats.held += bytes;
            self.stats.kept += 1;
        }
    }

    /// A node output of `bytes` at `start`: when the arena did not hand it
    /// out (and it is not a feed or an output already counted), count it as
    /// `foreign` and free a held block of about its size (`free_one`), of
    /// any type, for libmalloc to give the next such request.
    fn note_output(&mut self, start: usize, bytes: usize) {
        hooks::count_call();
        if bytes < MIN_BLOCK || within(&self.out, start) || within(&self.known, start) {
            return;
        }
        self.known.insert(start, start.saturating_add(bytes));
        self.stats.foreign += 1;
        self.foreign_seen.push((self.node, bytes));
        if self.freed_ahead > 0 {
            self.freed_ahead -= 1;
        } else if self.free_one(bytes).is_some() {
            self.stats.foreign_held += 1;
        }
    }

    /// Node `pos` is about to run: for each `foreign` output it made last
    /// run, free a held block of about its size now (`free_one`), for its
    /// own allocation.
    fn before_node(&mut self, pos: usize) {
        self.node = pos;
        self.freed_ahead = 0;
        let ahead: Vec<usize> = self
            .foreign_plan
            .iter()
            .filter(|&&(p, _)| p == pos)
            .map(|&(_, b)| b)
            .collect();
        for bytes in ahead {
            if self.free_one(bytes) == Some(true) {
                self.freed_ahead += 1;
            }
        }
    }

    /// Frees the smallest held block of at least `bytes`, of any type, when
    /// it is at most 1/8 larger (`fit`'s slack): libmalloc's large cache
    /// hands a freed region only to a request of about its size, so freeing
    /// a far larger block would not serve `bytes` and would only make the
    /// next request that planned on it allocate afresh. Returns `None` when
    /// no held block is at least `bytes`, else whether it was freed.
    fn free_one(&mut self, bytes: usize) -> Option<bool> {
        let best = [
            self.f32.smallest_from(bytes),
            self.i32.smallest_from(bytes),
            self.i64.smallest_from(bytes),
            self.i8.smallest_from(bytes),
            self.u8.smallest_from(bytes),
        ]
        .into_iter()
        .enumerate()
        .filter_map(|(k, c)| c.map(|(i, b)| (k, i, b)))
        .min_by_key(|&(_, _, b)| b);
        let (k, i, b) = best?;
        if b > bytes.saturating_add(bytes / 8) {
            return Some(false);
        }
        match k {
            0 => drop(self.f32.0.swap_remove(i)),
            1 => drop(self.i32.0.swap_remove(i)),
            2 => drop(self.i64.0.swap_remove(i)),
            3 => drop(self.i8.0.swap_remove(i)),
            _ => drop(self.u8.0.swap_remove(i)),
        }
        self.stats.held -= b;
        self.stats.evicted += 1;
        Some(true)
    }
}

thread_local! {
    /// The arena of the run whose nodes this thread is running, if any.
    static CURRENT: RefCell<Option<Arena>> = const { RefCell::new(None) };
}

/// Runs `f` with `arena` installed on this thread, then returns `f`'s result
/// and the arena. A run nested inside another on one pool worker installs
/// its own and puts the outer one back after; if `f` panics, the outer one
/// is put back and `arena` is dropped. When the thread-local cannot be
/// reached (thread teardown), `f` runs with no arena: plain allocation.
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
    let mut mine = Some(arena);
    let outer = CURRENT
        .try_with(|c| {
            let mut c = c.try_borrow_mut().ok()?;
            Some(c.replace(mine.take()?))
        })
        .ok()
        .flatten();
    let Some(outer) = outer else {
        return (f(), mine.unwrap_or_default());
    };
    let restore = Restore(outer);
    let r = f();
    let back = CURRENT
        .try_with(|c| c.try_borrow_mut().ok()?.take())
        .ok()
        .flatten();
    drop(restore);
    (r, back.unwrap_or_default())
}

/// Whether an arena is installed on this thread: the arena-only paths
/// (`fit`, and the ops that build their output in an arena block) take the
/// plain path when it is not.
pub(crate) fn active() -> bool {
    CURRENT
        .try_with(|c| c.try_borrow().is_ok_and(|c| c.is_some()))
        .unwrap_or(false)
}

/// Runs `f` on the installed arena, if any.
fn with_arena(f: impl FnOnce(&mut Arena)) {
    let _ = CURRENT.try_with(|c| {
        if let Ok(mut c) = c.try_borrow_mut()
            && let Some(arena) = c.as_mut()
        {
            f(arena);
        }
    });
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
    if v.capacity().saturating_mul(std::mem::size_of::<T>()) < MIN_BLOCK {
        return;
    }
    with_arena(|a| a.put(v));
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

/// The first element's address and the bytes of `t`'s elements.
fn span(t: &Tensor) -> (usize, usize) {
    fn of<T>(a: &ArrayD<T>) -> (usize, usize) {
        (
            a.as_ptr() as usize,
            a.len().saturating_mul(std::mem::size_of::<T>()),
        )
    }
    match t {
        Tensor::F32(a) => of(a),
        Tensor::F64(a) => of(a),
        Tensor::I64(a) => of(a),
        Tensor::I32(a) => of(a),
        Tensor::I8(a) => of(a),
        Tensor::U8(a) => of(a),
        Tensor::Bool(a) => of(a),
    }
}

/// Records a run's feeds: buffers the arena did not make, but not made by
/// a kernel either.
pub(crate) fn note_inputs<'t>(feeds: impl IntoIterator<Item = &'t Tensor>) {
    with_arena(|a| {
        for t in feeds {
            let (start, bytes) = span(t);
            if bytes >= MIN_BLOCK {
                a.known.insert(start, start.saturating_add(bytes));
            }
        }
    });
}

/// Node `pos` of the run is about to run (`Arena::before_node`).
pub(crate) fn before_node(pos: usize) {
    with_arena(|a| a.before_node(pos));
}

/// Checks a node's outputs for large buffers made around the arena
/// (`Arena::note_output`).
pub(crate) fn note_outputs(outputs: &[Tensor]) {
    if outputs.iter().all(|t| span(t).1 < MIN_BLOCK) {
        return;
    }
    with_arena(|a| {
        for t in outputs {
            let (start, bytes) = span(t);
            a.note_output(start, bytes);
        }
    });
}

/// `t` in a buffer of its own size when it sits in a much larger block of
/// the arena (a graph output about to go to the caller): copied out, and
/// the block given back. Anything else, and everything when no arena is
/// installed, is returned as it is.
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
    if !active() {
        return t;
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

/// `t.clone()`, through `clone_array` for the pooled types.
pub(crate) fn clone_tensor(t: &Tensor) -> Tensor {
    match t {
        Tensor::F32(a) => Tensor::F32(clone_array(a)),
        Tensor::I32(a) => Tensor::I32(clone_array(a)),
        Tensor::I64(a) => Tensor::I64(clone_array(a)),
        Tensor::I8(a) => Tensor::I8(clone_array(a)),
        Tensor::U8(a) => Tensor::U8(clone_array(a)),
        t @ (Tensor::F64(_) | Tensor::Bool(_)) => t.clone(),
    }
}

/// `a.as_standard_layout().into_owned()`, into a free block when one fits.
pub(crate) fn standard_copy<T: Copy + 'static>(a: ArrayViewD<'_, T>) -> ArrayD<T> {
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

/// `a.mapv(f)`, into a free block when `a` is in standard layout (the
/// result then has `a`'s layout either way).
pub(crate) fn map_array<T: Copy, U: Copy + 'static>(
    a: &ArrayD<T>,
    f: impl Fn(T) -> U,
) -> ArrayD<U> {
    if let Some(src) = a.as_slice()
        && let Some(mut v) = alloc::<U>(src.len())
    {
        v.extend(src.iter().map(|&x| f(x)));
        return ArrayD::from_shape_vec(a.raw_dim(), v).expect("length matches shape");
    }
    a.mapv(f)
}

/// Test probes, compiled only with the `test-hooks` feature (the crate's
/// own dev-dependency turns it on); without it they are no-ops.
#[cfg(feature = "test-hooks")]
mod hooks {
    use std::any::Any;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    static POISON: AtomicBool = AtomicBool::new(false);
    static CALLS: AtomicU64 = AtomicU64::new(0);

    /// While on, every block given to an arena is first filled with
    /// garbage (NaN, or `0x5A` bytes) over its whole capacity, so a test
    /// can show that no kernel reads a reused block before writing it: the
    /// outputs must not change.
    pub fn set_arena_poison(on: bool) {
        POISON.store(on, Ordering::Relaxed);
    }

    /// Calls into an installed arena so far, in this process.
    pub fn arena_calls() -> u64 {
        CALLS.load(Ordering::Relaxed)
    }

    pub(super) fn count_call() {
        CALLS.fetch_add(1, Ordering::Relaxed);
    }

    pub(super) fn poison<T: Copy + 'static>(v: &mut Vec<T>) {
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
}

#[cfg(not(feature = "test-hooks"))]
mod hooks {
    pub(super) fn count_call() {}
    pub(super) fn poison<T>(_: &mut Vec<T>) {}
}

#[cfg(feature = "test-hooks")]
pub use hooks::{arena_calls, set_arena_poison};

#[cfg(test)]
mod tests {
    use super::{Arena, MIN_BLOCK};

    /// An arena holding one free f32 block of `bytes`, made and given back.
    fn holding(bytes: usize) -> Arena {
        let mut a = Arena::new(1 << 30);
        let v = a.alloc::<f32>(bytes / 4).expect("alloc");
        a.put(v);
        assert_eq!(a.stats().held, bytes);
        a
    }

    /// A foreign output frees a held block of about its size, but not one
    /// far larger: that one is counted as held beside it, and kept.
    #[test]
    fn foreign_output_frees_only_a_block_of_about_its_size() {
        let out = 9 << 20;
        assert!(out >= MIN_BLOCK);
        let near = out + out / 8;
        let mut a = holding(near);
        a.note_output(1, out);
        let s = a.stats();
        assert_eq!((s.foreign, s.foreign_held, s.evicted, s.held), (1, 1, 1, 0));

        let far = 4 * out;
        let mut a = holding(far);
        a.note_output(1, out);
        let s = a.stats();
        assert_eq!((s.foreign, s.foreign_held, s.evicted), (1, 1, 0));
        assert_eq!(s.held, far, "a block 4x the output stays held");
        // The next run plans to free a block for the output but frees
        // nothing, so the far block is counted again.
        a.end_run();
        a.before_node(0);
        a.note_output(1, out);
        let s = a.stats();
        assert_eq!((s.foreign, s.foreign_held, s.evicted), (2, 2, 0));
        assert_eq!(s.held, far);
    }
}
