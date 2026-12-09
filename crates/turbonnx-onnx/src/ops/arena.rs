//! A session's activation slots: ONNX Runtime's "memory pattern" (G1 spec
//! G-R6). Every activation and routed kernel buffer of at least
//! `SLOT_MIN_BYTES` lives in a slot, a block the session keeps between runs,
//! with the blocks of each element type apart. Per input-shape key there are
//! three phases:
//! - **learn**, the key's first run: each request takes a free slot by
//!   bounded best fit (at least the request, at most `LEARN_FIT` times
//!   it), else a new slot. No slot is freed during the run, so no block
//!   goes back to the allocator mid-run. Each request's size, birth and
//!   death (in requests made so far, at its allocation and when its block
//!   comes back) is kept.
//!
//!   G-R6 set the learn bound at 2x; it is 4x by the 2026-12-09 ruling on
//!   Task 4 (I2): at 2x the learn run made a new slot whenever a value
//!   missed every free slot's window, and held more than plain allocation
//!   (see `LEARN_FIT`).
//! - **plan**, at the end of that run: greedy-by-size interval packing of
//!   the values that came back, largest first, each into the smallest slot
//!   large enough that holds no value alive with it: the slots the other
//!   keys' plans use first, else a new slot of the value's own size. The
//!   learned assignment is itself a feasible plan, and it is the plan unless
//!   the packing takes fewer bytes, so the planned bytes never exceed the
//!   learned bytes. A new slot takes the block of a learned slot of its size.
//!   Slots no plan uses are freed.
//! - **replay**, later runs of the key: request `k` takes its planned slot,
//!   after a check that it has the plan's type and length and that the slot
//!   is free. A mismatch (a data-dependent size, a value living longer than
//!   planned) takes the learn path for that request, and the key is planned
//!   again at the end of the run. A wrong-sized or shared block is never
//!   handed out.
//!
//! The spec packed the plan into the learned slots (first-fit decreasing).
//! The learn rule sizes those slots for the run's first requests, so on the
//! fixtures that plan held up to 2.2x the run's peak of live values
//! (PP-OCRv5 det: 48 MiB of slots against 22 MiB); packing afresh holds
//! 1.07-1.54x it.
//!
//! The spec also took each value's death from the session's drop plan
//! (`compute_drop_plan`). Deaths here are recorded where the block really
//! comes back (`put`, `give_back`), deliberately: that is when the slot is
//! free, and it covers the kernel buffers the drop plan does not know of.
//! The spec's per-worker conv scratch (`turbonnx_cpu::scratch`) was not
//! built: it measured more RSS (see `ops::conv::conv`).

//! Why: macOS libmalloc keeps freed blocks resident and hands them only to
//! later requests that fit, so a run whose buffers come and go at many sizes
//! piles them up (YuNet: 45 MiB after load + 1 run against 24 MiB for ONNX
//! Runtime). Slots bound a run's large buffers by what it holds at once.
//!
//! How: `Session::run` checks the slots out of its session and installs them
//! on the thread that runs the nodes (`scoped`). `ops::try_reserved_vec` and
//! `try_filled_vec` take a block from the installed slots (`alloc`), and the
//! session gives each value back at its last use (`recycle`). Off that
//! thread, or with no slots installed (an op run outside a `Session`, a run
//! while another run has the slots, `TURBONNX_ARENA_BYTES=0`), every call is
//! plain allocation (`active`). A block always leaves as an empty `Vec`
//! (length 0), so nothing stale can be read through it in safe code; the
//! caller writes what it reads, as with a fresh one. A graph output leaves
//! with its block: the slot is made again when it is next needed, and a
//! value that never comes back (an output) is planned as a plain allocation.
//!
//! A kernel that allocates a large output around the slots (`vec!`,
//! ndarray's own constructors) cannot use a block a slot holds, where
//! libmalloc would have handed it the freed region. Every such node output
//! of at least `SLOT_MIN_BYTES` is counted (`ArenaStats::foreign`) and frees
//! the smallest free slot block at least as large and at most 1/8 larger
//! (`note_outputs`); later runs free it just before that node runs
//! (`before_node`). The census of the ten fixture models routes every such
//! output it found, so this is for the kernels it did not see.

use std::any::{Any, TypeId};
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;

use ndarray::{ArrayD, ArrayViewD, IxDyn};

use crate::tensor::Tensor;

/// The smallest request, in bytes, that takes a slot. Smaller ones go to
/// libmalloc's tiny and small zones, which reuse a freed block for any later
/// request. G1 Task 4 searched 64 KiB to 8 MiB, last with the 4x learn rule:
/// no value held every fixture model within 1 MiB of plain allocation in
/// every cell, and 64 KiB missed fewest (2 cells, both within 1.3 MiB).
pub(crate) const SLOT_MIN_BYTES: usize = 64 << 10;

/// How much larger than a request a free slot may be and still serve it in
/// a learn run. The learn run frees nothing, so its slots, not the plan, set
/// a key's first-run RSS. At 2x a value missing every free slot's window
/// made a new slot: STT int8 learned 76 MiB of slots for 37.5 MiB alive at
/// once (its 9.4/18.8 MiB pairs against 4.7 and 2.3 MiB values), 10-16 MiB
/// over plain allocation, which reuses those regions. 4x learns 52 MiB
/// there and less than 2x on every fixture (YuNet -15%, PP-OCRv5 det -14%);
/// the plan repacks either way.
const LEARN_FIT: usize = 4;

/// Input-shape keys a session keeps a plan for; the least recent goes.
pub(crate) const MAX_KEYS: usize = 4;

/// The default cap on the bytes of a session's slots.
pub const DEFAULT_ARENA_CAP: usize = 1 << 30;

/// The environment variable that overrides the slot cap, in bytes; `0`
/// turns slots off: none are made and every allocation is plain.
pub const ARENA_BYTES_ENV: &str = "TURBONNX_ARENA_BYTES";

/// The cap, read from the environment once per process. A value that is
/// not a plain byte count is ignored (the default holds): slots move no
/// bits, so a typo must not stop a run.
pub(crate) fn arena_cap() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var(ARENA_BYTES_ENV)
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(DEFAULT_ARENA_CAP)
    })
}

/// One slot: a block of `cap` elements, held (`buf`), out with a live value
/// (`out`), or neither (it left with a graph output, or was freed for a
/// foreign output): made again, `cap` long, when a plan next needs it.
struct Slot<T> {
    buf: Option<Vec<T>>,
    cap: usize,
    out: bool,
}

/// One element type's slots.
struct Slots<T>(Vec<Slot<T>>);

impl<T> Default for Slots<T> {
    fn default() -> Self {
        Slots(Vec::new())
    }
}

/// The type-free view of `Slots<T>` the planner and the stats work through.
trait AnySlots {
    fn count(&self) -> usize;
    /// Slot `i`'s capacity in bytes.
    fn bytes(&self, i: usize) -> usize;
    /// Slot `i`'s bytes when it holds a free block.
    fn held(&self, i: usize) -> Option<usize>;
    /// Frees slot `i`'s block, keeping the slot.
    fn free_block(&mut self, i: usize);
    /// The run is over: a slot still out lost its block to whoever holds it.
    fn release_out(&mut self);
    /// Keeps the slots `keep` marks, in order.
    fn retain(&mut self, keep: &[bool]);
    /// A new slot of `len` elements, not yet made; its index.
    fn push(&mut self, len: usize) -> usize;
    /// Moves slot `from`'s block to slot `to`.
    fn move_block(&mut self, from: usize, to: usize);
}

impl<T> AnySlots for Slots<T> {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn bytes(&self, i: usize) -> usize {
        self.0[i].cap * size_of::<T>()
    }
    fn held(&self, i: usize) -> Option<usize> {
        let s = &self.0[i];
        (s.buf.is_some() && !s.out).then(|| self.bytes(i))
    }
    fn free_block(&mut self, i: usize) {
        self.0[i].buf = None;
    }
    fn release_out(&mut self) {
        for s in self.0.iter_mut().filter(|s| s.out) {
            s.out = false;
            s.buf = None;
        }
    }
    fn retain(&mut self, keep: &[bool]) {
        let mut i = 0;
        self.0.retain(|_| {
            i += 1;
            keep[i - 1]
        });
    }
    fn push(&mut self, len: usize) -> usize {
        self.0.push(Slot {
            buf: None,
            cap: len,
            out: false,
        });
        self.0.len() - 1
    }
    fn move_block(&mut self, from: usize, to: usize) {
        self.0[to].buf = self.0[from].buf.take();
    }
}

/// The element types that take slots, in `Arena::all` order.
const KINDS: usize = 5;

fn kind_of<T: 'static>() -> Option<u8> {
    let t = TypeId::of::<T>();
    [
        TypeId::of::<f32>(),
        TypeId::of::<i32>(),
        TypeId::of::<i64>(),
        TypeId::of::<i8>(),
        TypeId::of::<u8>(),
    ]
    .iter()
    .position(|&k| k == t)
    .map(|k| k as u8)
}

/// One request of a run: its type and length, the slot it took (`None`:
/// a plain allocation), and its birth and death in requests made so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Req {
    kind: u8,
    len: usize,
    slot: Option<usize>,
    birth: u32,
    /// `u32::MAX` while out, and for a block that never came back.
    death: u32,
}

impl Req {
    fn overlaps(&self, o: &Req) -> bool {
        self.birth < o.death && o.birth < self.death
    }
}

/// A run's input shapes and element types, in graph-input order.
pub(crate) type Key = Vec<(i32, Vec<usize>)>;

/// What a session's slots have done since they were made, for the probe
/// tests.
#[doc(hidden)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ArenaStats {
    /// Requests served from a block a slot held.
    pub reused: u64,
    /// Requests the allocator served: a new slot, a slot made again, or a
    /// plain allocation.
    pub fresh: u64,
    /// Blocks given back to their slot.
    pub kept: u64,
    /// Values a plan left plain, as a slot for them would pass the cap.
    pub over_cap: u64,
    /// Slots freed (no plan uses them) or blocks freed for a `foreign`
    /// output.
    pub evicted: u64,
    /// Node outputs of at least `SLOT_MIN_BYTES` in buffers the slots did
    /// not hand out (a kernel that allocated around them).
    pub foreign: u64,
    /// `foreign` outputs made while a free slot block at least as large was
    /// held that had not been freed ahead of their node.
    pub foreign_held: u64,
    /// Bytes of free blocks held now.
    pub held: usize,
    /// Slots, of every type.
    pub slots: usize,
    /// Their capacity in bytes, held or not.
    pub slot_bytes: usize,
    /// Input-shape keys with a plan.
    pub keys: usize,
    /// The last planned run's values that came back, each in a block of its
    /// own (as its learn run allocated them).
    pub learned_bytes: usize,
    /// Bytes of the slots its plan uses.
    pub planned_bytes: usize,
    /// Bytes of the slots the packing used, before the plan kept the
    /// learned assignment instead (when the packing was no smaller).
    pub packed_bytes: usize,
    /// Runs that followed their key's plan throughout.
    pub replays: u64,
    /// Runs that strayed from their key's plan, which was then made again.
    pub replans: u64,
    /// The last planned run's slot requests whose block never came back:
    /// graph outputs, and any buffer a kernel dropped instead of giving it
    /// back (which then costs a plain allocation every run).
    pub lost: usize,
}

/// Whether `p` falls in one of the `[start, end)` byte ranges of `spans`.
fn within<V>(spans: &BTreeMap<usize, V>, p: usize, end: impl Fn(&V) -> usize) -> bool {
    spans
        .range(..=p)
        .next_back()
        .is_some_and(|(_, v)| p < end(v))
}

/// A session's slots and plans.
#[derive(Default)]
pub(crate) struct Arena {
    f32: Slots<f32>,
    i32: Slots<i32>,
    i64: Slots<i64>,
    i8: Slots<i8>,
    u8: Slots<u8>,
    cap: usize,
    /// The blocks handed out this run, by start address: (end, request).
    /// Only these come back to a slot; any other buffer is freed.
    ///
    /// Keyed by address alone, so the accounting can be skewed, never the
    /// memory safety (each block is a `Vec` with one owner): a block freed
    /// outside `give_back` whose address libmalloc reuses for an outside
    /// buffer that comes back is taken for the slot's, and refused there
    /// unless it has the slot's capacity.
    out: BTreeMap<usize, (usize, usize)>,
    /// Byte ranges of this run's feeds and `foreign` outputs, so an op
    /// that works in place on one is not counted again.
    known: BTreeMap<usize, usize>,
    /// The position of the node running now (`before_node`).
    node: usize,
    /// How many of the running node's `foreign` outputs already had a block
    /// freed for them before it ran.
    freed_ahead: usize,
    /// This run's `foreign` outputs: (node position, bytes).
    foreign_seen: Vec<(usize, usize)>,
    /// The last run's, freed for ahead of their node.
    foreign_plan: Vec<(usize, usize)>,
    /// The running key, and its plan when it has one.
    key: Key,
    plan: Option<Vec<Req>>,
    /// Whether a request strayed from `plan`.
    strayed: bool,
    /// Plans of the other keys, most recent first.
    plans: Vec<(Key, Vec<Req>)>,
    /// This run's requests so far.
    seen: Vec<Req>,
    stats: ArenaStats,
}

impl std::fmt::Debug for Arena {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Arena")
            .field("cap", &self.cap)
            .field("stats", &self.stats())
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

    fn all(&self) -> [&dyn AnySlots; KINDS] {
        [&self.f32, &self.i32, &self.i64, &self.i8, &self.u8]
    }

    fn all_mut(&mut self) -> [&mut dyn AnySlots; KINDS] {
        [
            &mut self.f32,
            &mut self.i32,
            &mut self.i64,
            &mut self.i8,
            &mut self.u8,
        ]
    }

    pub(crate) fn stats(&self) -> ArenaStats {
        let all = self.all();
        let each = || all.iter().flat_map(|s| (0..s.count()).map(move |i| (s, i)));
        ArenaStats {
            held: each().filter_map(|(s, i)| s.held(i)).sum(),
            slots: each().count(),
            slot_bytes: each().map(|(s, i)| s.bytes(i)).sum(),
            keys: self.plans.len(),
            ..self.stats
        }
    }

    /// The slots of `T`, when `T` takes slots.
    fn slots<T: 'static>(&mut self) -> Option<&mut Slots<T>> {
        let s: &mut dyn Any = match kind_of::<T>()? {
            0 => &mut self.f32,
            1 => &mut self.i32,
            2 => &mut self.i64,
            3 => &mut self.i8,
            _ => &mut self.u8,
        };
        s.downcast_mut()
    }

    /// A run of `key` starts: it replays the key's plan, if it has one.
    pub(crate) fn begin_run(&mut self, key: Key) {
        hooks::count_call();
        self.plan = self
            .plans
            .iter()
            .position(|(k, _)| *k == key)
            .map(|i| self.plans.remove(i).1);
        self.key = key;
        self.strayed = false;
    }

    /// Ends a run. A run that succeeded and strayed from its plan, or had
    /// none, plans its key; a failed run keeps the plan it had. Slots no
    /// plan uses are freed.
    pub(crate) fn end_run(&mut self, ok: bool) {
        hooks::count_call();
        for s in self.all_mut() {
            s.release_out();
        }
        let seen = std::mem::take(&mut self.seen);
        let plan = match self.plan.take() {
            Some(p) if !ok || !self.strayed => {
                if ok {
                    self.stats.replays += 1;
                }
                Some(p)
            }
            had => {
                if had.is_some() {
                    self.stats.replans += 1;
                }
                ok.then(|| self.make_plan(seen))
            }
        };
        if let Some(p) = plan {
            self.plans.insert(0, (std::mem::take(&mut self.key), p));
            self.plans.truncate(MAX_KEYS);
        }
        self.free_unplanned();
        self.out.clear();
        self.known.clear();
        self.foreign_plan = std::mem::take(&mut self.foreign_seen);
    }

    /// The plan for a run that made `seen`: greedy-by-size packing of the
    /// values that came back, largest first, each into the smallest slot at
    /// least its size that holds no value alive with it (the other keys'
    /// slots, then the new ones), else a new slot of its size while the slots
    /// stay under the cap; or the run's own assignment, unless the packing
    /// takes fewer bytes. A value that never came back (a graph output) is
    /// planned as a plain allocation.
    fn make_plan(&mut self, seen: Vec<Req>) -> Vec<Req> {
        let bytes_of = |all: [&dyn AnySlots; KINDS], reqs: &[Req]| -> usize {
            let mut used: Vec<(u8, usize)> = reqs
                .iter()
                .filter_map(|r| r.slot.map(|s| (r.kind, s)))
                .collect();
            used.sort_unstable();
            used.dedup();
            used.iter().map(|&(k, s)| all[k as usize].bytes(s)).sum()
        };
        let back = |r: &Req| r.death != u32::MAX;
        let mut learned = seen;
        for r in learned.iter_mut().filter(|r| !back(r)) {
            r.slot = None;
        }
        let learned_bytes = bytes_of(self.all(), &learned);
        // The slots the other keys' plans use: free during this key's runs.
        let mut others: [Vec<bool>; KINDS] =
            std::array::from_fn(|k| vec![false; self.all()[k].count()]);
        for (_, p) in &self.plans {
            for r in p.iter() {
                if let Some(s) = r.slot {
                    others[r.kind as usize][s] = true;
                }
            }
        }
        let counts: [usize; KINDS] = std::array::from_fn(|k| self.all()[k].count());
        let mut plan = learned.clone();
        for r in &mut plan {
            r.slot = None;
        }
        let bytes = |r: &Req| r.len * elem_bytes(r.kind);
        // Under the cap: the other keys' slots and the new ones (the learned
        // ones this plan does not use are freed).
        let all = self.all();
        let mut total: usize = (0..KINDS)
            .map(|k| {
                (0..counts[k])
                    .filter(|&i| others[k][i])
                    .map(|i| all[k].bytes(i))
                    .sum::<usize>()
            })
            .sum();
        // Counted into the stats only if the packing becomes the plan.
        let mut over_cap = 0;
        for kind in 0..KINDS as u8 {
            let k = kind as usize;
            // (slot, its bytes, the values placed in it)
            let mut bins: Vec<(usize, usize, Vec<usize>)> = (0..counts[k])
                .filter(|&s| others[k][s])
                .map(|s| (s, self.all()[k].bytes(s), Vec::new()))
                .collect();
            let mut items: Vec<usize> = (0..plan.len())
                .filter(|&i| plan[i].kind == kind && back(&plan[i]))
                .collect();
            items.sort_by_key(|&i| (std::cmp::Reverse(plan[i].len), plan[i].birth));
            for i in items {
                let need = bytes(&plan[i]);
                let fit = bins
                    .iter_mut()
                    .filter(|(_, b, held)| {
                        *b >= need && held.iter().all(|&j| !plan[j].overlaps(&plan[i]))
                    })
                    .min_by_key(|(s, b, _)| (*b, *s));
                let bin = match fit {
                    Some(bin) => bin,
                    None if total.saturating_add(need) <= self.cap => {
                        total += need;
                        let s = self.all_mut()[k].push(plan[i].len);
                        bins.push((s, need, Vec::new()));
                        bins.last_mut().expect("just pushed")
                    }
                    None => {
                        over_cap += 1;
                        continue;
                    }
                };
                bin.2.push(i);
                plan[i].slot = Some(bin.0);
            }
        }
        let mut planned_bytes = bytes_of(self.all(), &plan);
        self.stats.packed_bytes = planned_bytes;
        if planned_bytes >= learned_bytes {
            // The learned assignment is itself a plan: keep it, and drop the
            // new slots (pushed after every existing one).
            for (k, s) in self.all_mut().into_iter().enumerate() {
                let keep: Vec<bool> = (0..s.count()).map(|i| i < counts[k]).collect();
                s.retain(&keep);
            }
            plan = learned;
            planned_bytes = learned_bytes;
        } else {
            self.stats.over_cap += over_cap;
            // A new slot takes the block of a learned slot of its size that
            // no plan uses, so the next run makes fewer.
            for (k, s) in self.all_mut().into_iter().enumerate() {
                for new in counts[k]..s.count() {
                    let old =
                        (0..counts[k]).find(|&o| !others[k][o] && s.held(o) == Some(s.bytes(new)));
                    if let Some(old) = old {
                        s.move_block(old, new);
                    }
                }
            }
        }
        self.stats.learned_bytes = learned_bytes;
        self.stats.lost = plan.iter().filter(|r| !back(r)).count();
        self.stats.planned_bytes = planned_bytes;
        plan
    }

    /// Frees the slots no plan uses, and renumbers the plans' slots.
    fn free_unplanned(&mut self) {
        let mut used: [Vec<bool>; KINDS] =
            std::array::from_fn(|k| vec![false; self.all()[k].count()]);
        for (_, p) in &self.plans {
            for r in p {
                if let Some(s) = r.slot {
                    used[r.kind as usize][s] = true;
                }
            }
        }
        let mut freed = 0;
        let mut renumber: [Vec<usize>; KINDS] = Default::default();
        for (k, s) in self.all_mut().into_iter().enumerate() {
            freed += used[k].iter().filter(|&&u| !u).count();
            let mut next = 0;
            renumber[k] = used[k]
                .iter()
                .map(|&u| {
                    next += usize::from(u);
                    next.wrapping_sub(1)
                })
                .collect();
            s.retain(&used[k]);
        }
        self.stats.evicted += freed as u64;
        for (_, p) in &mut self.plans {
            for r in p.iter_mut() {
                if let Some(s) = r.slot.as_mut() {
                    *s = renumber[r.kind as usize][*s];
                }
            }
        }
    }

    /// A block with room for `len` elements: the planned slot's when the
    /// request is the one planned and its slot is free; else (learning) a
    /// free slot's by bounded best fit, else a new slot's, else (past the
    /// cap) a plain one. `None` when `T` takes no slots or the allocation
    /// fails.
    fn alloc<T: 'static>(&mut self, len: usize) -> Option<Vec<T>> {
        hooks::count_call();
        let kind = kind_of::<T>()?;
        let k = self.seen.len();
        // The plan's slot for request `k` (`Some(None)`: a plain allocation),
        // when the request is the one planned.
        let planned = self
            .plan
            .as_ref()
            .and_then(|p| p.get(k))
            .filter(|r| r.kind == kind && r.len == len)
            .map(|r| r.slot);
        let slot_bytes = self.stats().slot_bytes;
        let cap = self.cap;
        let slots = self.slots::<T>()?;
        let mut took = match planned {
            Some(Some(s)) => slots
                .0
                .get(s)
                .filter(|sl| !sl.out && sl.cap >= len)
                .map(|_| s),
            _ => None,
        };
        let strayed = planned.is_none() || planned.is_some_and(|p| p.is_some() && took.is_none());
        // Learning: a free held slot by bounded best fit (at least `len`, at
        // most `LEARN_FIT` times it), else a new slot while under the cap.
        if took.is_none() && planned != Some(None) {
            took = slots
                .0
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    !s.out
                        && s.buf.is_some()
                        && (len..=len.saturating_mul(LEARN_FIT)).contains(&s.cap)
                })
                .min_by_key(|(_, s)| s.cap)
                .map(|(i, _)| i);
            if took.is_none() {
                if slot_bytes.saturating_add(len.saturating_mul(size_of::<T>())) <= cap {
                    took = Some(slots.push(len));
                } else {
                    self.stats.over_cap += 1;
                }
            }
        }
        let slots = self.slots::<T>()?;
        let (v, reused) = match took {
            Some(s) => {
                let sl = &mut slots.0[s];
                let v = match sl.buf.take() {
                    Some(v) => (v, true),
                    None => {
                        let mut v = Vec::new();
                        v.try_reserve_exact(sl.cap).ok()?;
                        (v, false)
                    }
                };
                sl.out = true;
                v
            }
            None => {
                let mut v = Vec::new();
                v.try_reserve_exact(len).ok()?;
                (v, false)
            }
        };
        self.strayed |= strayed && self.plan.is_some();
        if reused {
            self.stats.reused += 1;
        } else {
            self.stats.fresh += 1;
        }
        self.seen.push(Req {
            kind,
            len,
            slot: took,
            birth: u32::try_from(k).unwrap_or(u32::MAX - 1),
            death: u32::MAX,
        });
        let start = v.as_ptr() as usize;
        let bytes = v.capacity() * size_of::<T>();
        self.out.insert(start, (start.saturating_add(bytes), k));
        Some(v)
    }

    /// `v` comes back: to its slot, when the slots handed it out of one;
    /// otherwise it is freed, and a feed or `foreign` output it was is
    /// forgotten, so an allocation libmalloc places at its address later in
    /// the run is not taken for it.
    fn put<T: Copy + 'static>(&mut self, mut v: Vec<T>) {
        hooks::count_call();
        let start = v.as_ptr() as usize;
        let Some((_, k)) = self.out.remove(&start) else {
            self.known.remove(&start);
            return;
        };
        let now = u32::try_from(self.seen.len()).unwrap_or(u32::MAX - 1);
        let Some(r) = self.seen.get_mut(k) else {
            return;
        };
        r.death = now;
        let (Some(s), true) = (r.slot, kind_of::<T>() == Some(r.kind)) else {
            return;
        };
        let Some(sl) = self.slots::<T>().and_then(|x| x.0.get_mut(s)) else {
            return;
        };
        if !sl.out || v.capacity() != sl.cap {
            return;
        }
        hooks::poison(&mut v);
        v.clear();
        sl.buf = Some(v);
        sl.out = false;
        self.stats.kept += 1;
    }

    /// A node output of `bytes` at `start`: when the slots did not hand it
    /// out (and it is not a feed or an output already counted), count it as
    /// `foreign` and free a held block of about its size (`free_one`), of
    /// any type, for libmalloc to give the next such request.
    fn note_output(&mut self, start: usize, bytes: usize) {
        hooks::count_call();
        if bytes < SLOT_MIN_BYTES
            || within(&self.out, start, |v| v.0)
            || within(&self.known, start, |&e| e)
        {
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
    /// it is at most 1/8 larger: libmalloc hands a freed region only to a
    /// request of about its size, so freeing a far larger block would not
    /// serve `bytes`. The slot stays, made again when next needed. Returns
    /// `None` when no held block is at least `bytes`, else whether it was
    /// freed.
    fn free_one(&mut self, bytes: usize) -> Option<bool> {
        let all = self.all();
        let (k, i, b) = (0..KINDS)
            .flat_map(|k| (0..all[k].count()).map(move |i| (k, i)))
            .filter_map(|(k, i)| all[k].held(i).map(|b| (k, i, b)))
            .filter(|&(_, _, b)| b >= bytes)
            .min_by_key(|&(_, _, b)| b)?;
        if b > bytes.saturating_add(bytes / 8) {
            return Some(false);
        }
        self.all_mut()[k].free_block(i);
        self.stats.evicted += 1;
        Some(true)
    }
}

fn elem_bytes(kind: u8) -> usize {
    [4, 4, 8, 1, 1][kind as usize]
}

thread_local! {
    /// The arena of the run whose nodes this thread is running, if any.
    static CURRENT: RefCell<Option<Arena>> = const { RefCell::new(None) };
}

/// Runs `f` with `arena` installed on this thread (`None`: none, plain
/// allocation), then returns `f`'s result and the arena. A run nested inside
/// another on one pool worker installs its own (or none) and puts the outer
/// one back after; if `f` panics, the outer one is put back and `arena` is
/// dropped. When the thread-local cannot be reached (thread teardown), `f`
/// runs with no arena: plain allocation.
pub(crate) fn scoped<R>(arena: Option<Arena>, f: impl FnOnce() -> R) -> (R, Option<Arena>) {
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
            Some(std::mem::replace(&mut *c, mine.take()?))
        })
        .ok()
        .flatten();
    let Some(outer) = outer else {
        return (f(), mine.flatten());
    };
    let restore = Restore(outer);
    let r = f();
    let back = CURRENT
        .try_with(|c| c.try_borrow_mut().ok()?.take())
        .ok()
        .flatten();
    drop(restore);
    (r, back)
}

/// Whether slots are installed on this thread: the slot-only paths (`fit`,
/// and the ops that build their output in a slot's block) take the plain
/// path when they are not.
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

/// A block of the installed slots with room for `len` elements of `T` (an
/// empty `Vec`), or `None` for the caller to allocate.
pub(crate) fn alloc<T: 'static>(len: usize) -> Option<Vec<T>> {
    if len.saturating_mul(size_of::<T>()) < SLOT_MIN_BYTES {
        return None;
    }
    CURRENT
        .try_with(|c| c.try_borrow_mut().ok()?.as_mut()?.alloc(len))
        .ok()
        .flatten()
}

/// Gives `v`'s block back to its slot, or frees it.
pub(crate) fn give_back<T: Copy + 'static>(v: Vec<T>) {
    if v.capacity().saturating_mul(size_of::<T>()) < SLOT_MIN_BYTES {
        return;
    }
    with_arena(|a| a.put(v));
}

/// Gives `t`'s buffer back to its slot, or frees it.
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
        (a.as_ptr() as usize, a.len().saturating_mul(size_of::<T>()))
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
            if bytes >= SLOT_MIN_BYTES {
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
    if outputs.iter().all(|t| span(t).1 < SLOT_MIN_BYTES) {
        return;
    }
    with_arena(|a| {
        for t in outputs {
            let (start, bytes) = span(t);
            a.note_output(start, bytes);
        }
    });
}

/// `t` in a buffer of its own size when it sits in a much larger slot block
/// (a graph output about to go to the caller): copied out, and the block
/// given back. Anything else, and everything when no slots are installed, is
/// returned as it is (an output in a block of about its size leaves with it).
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

/// An array of `shape` from `it`'s elements in row-major order, in a block
/// from the slots when one fits.
pub(crate) fn from_iter<T: Copy + 'static>(
    shape: &[usize],
    it: impl IntoIterator<Item = T>,
) -> ArrayD<T> {
    let v = match alloc::<T>(shape.iter().product()) {
        Some(mut v) => {
            v.extend(it);
            v
        }
        None => it.into_iter().collect(),
    };
    ArrayD::from_shape_vec(IxDyn(shape), v).expect("length matches shape")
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
