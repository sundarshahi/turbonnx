//! turbonnx patch: Python semantics the transformers chat-template sandbox relies on, and a guard
//! against namespaces that would hold themselves. Errors whose detail starts with `unsupported: `
//! mean Python would have produced output that this engine refuses to.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};

use crate::error::{Error, ErrorKind};
use crate::value::merge_object::MergeSeq;
use crate::value::namespace_object::Namespace;
use crate::value::{DynObject, ObjectRepr, Tuple, Value, ValueKind, ValueMap};

type AddrSet = HashSet<usize, BuildHasherDefault<AddrHasher>>;

/// Hashes object addresses; they are already well spread, so one multiply mixes them enough.
#[derive(Default)]
struct AddrHasher(u64);

impl Hasher for AddrHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }

    fn write_usize(&mut self, n: usize) {
        self.0 = (n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// Render-local memo for [`check_no_cycle`]. Each cached object is kept alive so its address
/// cannot be reused by a different object while it is cached.
#[derive(Default)]
pub(crate) struct CycleMemo {
    /// Objects that hold no namespace. Only namespaces change after they are built, so this
    /// stays true.
    no_namespace: AddrSet,
    /// Objects that hold a namespace but cannot reach `target`. Storing into `target` cannot
    /// give them a path to it; storing into any other namespace can, so that starts a new set.
    no_target: AddrSet,
    target: Option<DynObject>,
    keep: Vec<Value>,
    /// Items (plus one per object) held by `keep`.
    kept: usize,
}

/// Items the memo may keep alive before it starts over. Past it, the next walk revisits what
/// it needs, so memory stays bounded and a loop that rebuilds a large value on every store
/// (`ns.h = ns.h + [m]`) still walks each item only a few times.
const MEMO_ITEMS: usize = 1 << 20;

/// Fuel units charged per object or item [`check_no_cycle`] looks at: about its cost in time
/// relative to an instruction (64 units).
pub(crate) const LOOK_COST: u64 = 640;

/// Fails when storing `value` in the namespace `target` would make `target` hold itself.
/// Returns how many objects and items it looked at, for the caller to charge as work.
///
/// Printing, comparing, hashing and iterating only follow the items a value yields, so the walk
/// follows those: lists, maps, tuples, namespaces and other re-iterable objects of known length.
/// It skips iterables of unknown length, which in this engine's sandbox are one-shot generators
/// that every traversal uses up, and plain objects (cyclers, macros, loops), which print, compare
/// and hash without looking inside. Holding the namespace through those cannot make any
/// operation recurse without end.
pub(crate) fn check_no_cycle(
    value: &Value,
    target: &DynObject,
    memo: &mut CycleMemo,
) -> Result<u64, Error> {
    struct Frame {
        obj: Value,
        pending: Vec<Value>,
        has_ns: bool,
    }
    if memo.kept > MEMO_ITEMS {
        *memo = CycleMemo::default();
    }
    if !memo
        .target
        .as_ref()
        .is_some_and(|t| t.is_same_object(target))
    {
        memo.no_target.clear();
        memo.target = Some(target.clone());
    }
    let mut visited = AddrSet::default();
    let mut looked = 0u64;
    // `Ok(None)`: nothing to walk; `Ok(Some(frame))`: walk its pending items.
    let mut open =
        |v: &Value, memo: &CycleMemo, has_ns: &mut bool| -> Result<Option<Frame>, Error> {
            looked += 1;
            let Some(obj) = v.as_object() else {
                return Ok(None);
            };
            if obj.is_same_object(target) {
                return Err(Error::new(
                    ErrorKind::InvalidOperation,
                    "unsupported: a namespace that holds itself",
                ));
            }
            if memo.no_namespace.contains(&obj.addr()) {
                return Ok(None);
            }
            if memo.no_target.contains(&obj.addr()) {
                *has_ns = true;
                return Ok(None);
            }
            // the walk sees a DAG; a node seen earlier in it and not memoised holds a namespace.
            if !visited.insert(obj.addr()) {
                *has_ns = true;
                return Ok(None);
            }
            let mut frame = Frame {
                obj: v.clone(),
                pending: Vec::new(),
                has_ns: obj.downcast_ref::<Namespace>().is_some(),
            };
            let mut push = |c: &Value| {
                looked += 1;
                if let Some(o) = c.as_object() {
                    if o.is_same_object(target) || !memo.no_namespace.contains(&o.addr()) {
                        frame.pending.push(c.clone());
                    }
                }
            };
            if let Some(seq) = obj.downcast_ref::<MergeSeq>() {
                // `a + b` yields the items of `a` and `b`; walking the operands finds the same
                // values without visiting every item of a long `a` again.
                seq.operands().iter().for_each(&mut push);
            } else if let Some(items) = obj.downcast_ref::<Vec<Value>>() {
                items.iter().for_each(&mut push);
            } else if let Some(items) = obj.downcast_ref::<Tuple>() {
                items.iter().for_each(&mut push);
            } else if let Some(map) = obj.downcast_ref::<ValueMap>() {
                for (k, v) in map {
                    push(k);
                    push(v);
                }
            } else if obj.enumerator_len().is_some() {
                match obj.repr() {
                    ObjectRepr::Map => {
                        for (k, v) in obj.try_iter_pairs().into_iter().flatten() {
                            push(&k);
                            push(&v);
                        }
                    }
                    ObjectRepr::Seq | ObjectRepr::Iterable => {
                        obj.try_iter().into_iter().flatten().for_each(|c| push(&c));
                    }
                    ObjectRepr::Plain => {}
                }
            }
            Ok(Some(frame))
        };
    let mut ignored = false;
    let Some(root) = open(value, memo, &mut ignored)? else {
        return Ok(looked);
    };
    let mut frames = vec![root];
    while let Some(top) = frames.last_mut() {
        if let Some(child) = top.pending.pop() {
            if let Some(frame) = open(&child, memo, &mut top.has_ns)? {
                frames.push(frame);
            }
            continue;
        }
        let done = frames.pop().unwrap();
        if let Some(parent) = frames.last_mut() {
            parent.has_ns |= done.has_ns;
        }
        // the walk would have failed had `done` reached `target`.
        let obj = done.obj.as_object().unwrap();
        if done.has_ns {
            memo.no_target.insert(obj.addr());
        } else {
            memo.no_namespace.insert(obj.addr());
        }
        memo.kept += 1 + obj.enumerator_len().unwrap_or(0);
        memo.keep.push(done.obj);
    }
    Ok(looked)
}

/// Python's `<`, `<=`, `>` and `>=` raise `TypeError` unless both sides are numbers (bools
/// count), both strings, or both lists or both tuples whose first unequal items can be ordered.
pub fn check_orderable(a: &Value, b: &Value) -> Result<(), Error> {
    let number = |v: &Value| matches!(v.kind(), ValueKind::Number | ValueKind::Bool);
    let list = |v: &Value| v.is_tuple() || v.downcast_object_ref::<Vec<Value>>().is_some();
    let (mut a, mut b) = (a.clone(), b.clone());
    loop {
        if (number(&a) && number(&b))
            || (a.kind() == ValueKind::String && b.kind() == ValueKind::String)
        {
            return Ok(());
        }
        if !(list(&a) && list(&b) && a.is_tuple() == b.is_tuple()) {
            break;
        }
        let (Ok(xs), Ok(ys)) = (a.try_iter(), b.try_iter()) else {
            break;
        };
        match xs.zip(ys).find(|(x, y)| x != y) {
            Some((x, y)) => (a, b) = (x, y),
            None => return Ok(()),
        }
    }
    Err(Error::new(
        ErrorKind::InvalidOperation,
        format!(
            "ordering is not supported between {} and {}",
            a.kind(),
            b.kind()
        ),
    ))
}

/// How deep printing, comparing, hashing and serializing follow nested values. Python 3.13
/// stops near 9,995 levels (older versions near 1,000), so a template that goes deeper does not
/// render under transformers either.
pub const MAX_VALUE_DEPTH: usize = 10_000;

thread_local! {
    static DEPTH: Cell<usize> = const { Cell::new(0) };
    static TOO_DEEP: Cell<bool> = const { Cell::new(false) };
}

/// Runs `body` one nesting level deeper. Past [`MAX_VALUE_DEPTH`] it returns `neutral()` instead
/// and records that the result is incomplete; see [`take_too_deep`]. It never panics, so hosts
/// built with `panic = "abort"` stay up.
pub(crate) fn nested<R>(neutral: impl FnOnce() -> R, body: impl FnOnce() -> R) -> R {
    let depth = DEPTH.get();
    if depth >= MAX_VALUE_DEPTH {
        TOO_DEEP.set(true);
        return neutral();
    }
    DEPTH.set(depth + 1);
    let _restore = Restore(&DEPTH, depth);
    body()
}

/// Whether an operation on this thread gave up on a too deeply nested value since the last call.
/// Output produced meanwhile is incomplete. Clears the flag.
pub fn take_too_deep() -> bool {
    TOO_DEEP.replace(false)
}

/// The most a render may hold in one value or allocation, in fuel units (a byte is 1, a list
/// slot 32: 256 MiB of text or 8M list items), and the most bytes it may write, captured output
/// included. Fuel alone would allow hundreds of gigabytes, and a value that doubles on every
/// loop step reaches that within a second.
pub const MAX_SIZE: u64 = 1 << 28;

thread_local! {
    static TOO_LARGE: Cell<bool> = const { Cell::new(false) };
    /// Bytes written by the outermost object being printed on this thread; `None` outside one.
    static PRINTED: Cell<Option<u64>> = const { Cell::new(None) };
}

/// Fails, and records it for [`take_too_large`], if `units` is more than [`MAX_SIZE`].
pub fn check_size(units: u64) -> Result<(), Error> {
    if units <= MAX_SIZE {
        return Ok(());
    }
    TOO_LARGE.set(true);
    Err(Error::new(
        ErrorKind::InvalidOperation,
        "unsupported: chat template value is too large",
    ))
}

/// [`check_size`] for a list of `len` items.
pub fn check_len(len: usize) -> Result<(), Error> {
    check_size((len as u64).saturating_mul(crate::value::ops::SLOT_COST))
}

/// [`check_size`] for the string that replacing `from` with `to` in `value`, at most `count`
/// times, would make. A replacement is built in one step, so its size is worked out first:
/// from the lengths alone when it fits even if every place matches, by counting the matches
/// otherwise.
pub fn check_replace(value: &str, from: &str, to: &str, count: usize) -> Result<(), Error> {
    let grow = to.len().saturating_sub(from.len());
    let size = |hits: usize| hits.saturating_mul(grow).saturating_add(value.len()) as u64;
    if size((value.len() / from.len().max(1) + 1).min(count)) <= MAX_SIZE {
        return Ok(());
    }
    check_size(size(value.matches(from).take(count).count()))
}

/// Whether [`check_size`] failed on this thread since the last call. Clears the flag.
pub fn take_too_large() -> bool {
    TOO_LARGE.replace(false)
}

/// Fuel units per byte of a printed list or map, as the engine charges for turning a container
/// into a string: walking the value is far slower than copying text. So [`MAX_SIZE`] is 16 MiB
/// of it.
pub const PRINT_COST: u64 = 16;

/// Prints an object through `body`. The outermost object printed on a thread counts every byte
/// written through it, the objects inside it included, at [`PRINT_COST`]. Past [`MAX_SIZE`] the
/// rest is dropped and the failure is recorded for [`take_too_large`]; from then until that is
/// called objects print as nothing, so even a value that shares its items many times over is
/// left quickly. `to_string` and `format!` panic when `Display` fails, so the render goes on
/// with a cut-off string and whoever reads the flag afterwards reports the failure. The
/// outermost object keeps `{:#}` but not a width or precision.
pub(crate) fn printed(
    f: &mut fmt::Formatter<'_>,
    body: impl Fn(&mut fmt::Formatter<'_>) -> fmt::Result,
) -> fmt::Result {
    struct Capped<'a, 'b>(&'a mut fmt::Formatter<'b>);
    impl fmt::Write for Capped<'_, '_> {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            let written = PRINTED.get().unwrap_or(0).saturating_add(s.len() as u64);
            PRINTED.set(Some(written));
            match check_size(written.saturating_mul(PRINT_COST)) {
                Ok(()) => self.0.write_str(s),
                Err(_) => Ok(()),
            }
        }
    }
    struct Body<F>(F);
    impl<F: Fn(&mut fmt::Formatter<'_>) -> fmt::Result> fmt::Display for Body<F> {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            (self.0)(f)
        }
    }
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            PRINTED.set(None);
        }
    }
    if TOO_LARGE.get() {
        return Ok(());
    }
    if PRINTED.get().is_some() {
        return body(f);
    }
    PRINTED.set(Some(0));
    let _done = Done;
    if f.alternate() {
        fmt::write(&mut Capped(f), format_args!("{:#}", Body(body)))
    } else {
        fmt::write(&mut Capped(f), format_args!("{}", Body(body)))
    }
}

/// The most a render may build in total, in bytes: every string, list, map and other object,
/// counted when it is made and never given back, and every byte of output. [`MAX_SIZE`] bounds
/// one value; a render can keep many of them.
///
/// ponytail: the count never goes down, so a template that rebuilds a growing string on every
/// loop step counts the square of its size. Giving bytes back needs a drop hook on every
/// string and object; add it if such templates need more room.
pub const MAX_ALLOC: u64 = 1 << 30;

/// What a heap string or an object costs on top of its contents: its reference counts, its
/// header and the allocator's rounding.
pub(crate) const ALLOC_BASE: u64 = 64;

thread_local! {
    static ALLOCATED: Cell<u64> = const { Cell::new(0) };
    static UNPRINTABLE: Cell<bool> = const { Cell::new(false) };
}

/// Counts `bytes` toward [`MAX_ALLOC`]. Values are made where no error can be returned, so this
/// only counts; [`check_alloc`] fails once the total is past the limit.
pub fn count_alloc(bytes: u64) {
    ALLOCATED.set(ALLOCATED.get().saturating_add(bytes));
}

/// Counts a heap string of `len` bytes.
pub(crate) fn count_string(len: usize) {
    count_alloc(ALLOC_BASE.saturating_add(len as u64));
}

/// What a map entry costs: two values and a hash, in a table that is up to half empty.
pub(crate) const MAP_ENTRY: usize = 96;

/// Counts an object that is about to become a value: itself and, for a list, tuple or map, the
/// slots it holds. What any other object holds is for whoever builds it to count.
pub(crate) fn count_object<T: 'static>(obj: &T) {
    let slot = std::mem::size_of::<Value>();
    let any = obj as &dyn std::any::Any;
    let held = if let Some(items) = any.downcast_ref::<Vec<Value>>() {
        items.capacity().saturating_mul(slot)
    } else if let Some(items) = any.downcast_ref::<Tuple>() {
        items.len().saturating_mul(slot)
    } else if let Some(map) = any.downcast_ref::<ValueMap>() {
        map.len().saturating_mul(MAP_ENTRY)
    } else {
        0
    };
    count_alloc(ALLOC_BASE.saturating_add(std::mem::size_of::<T>().saturating_add(held) as u64));
}

/// Fails once the bytes counted on this thread are past [`MAX_ALLOC`], and keeps failing until
/// [`take_allocated`]. The engine checks before every instruction and every item it visits.
pub fn check_alloc() -> Result<(), Error> {
    if ALLOCATED.get() <= MAX_ALLOC {
        return Ok(());
    }
    Err(Error::new(
        ErrorKind::InvalidOperation,
        "unsupported: chat template exceeds its memory limit",
    ))
}

/// [`count_alloc`], then [`check_alloc`]: for code that builds something and can fail.
pub fn charge_alloc(bytes: u64) -> Result<(), Error> {
    count_alloc(bytes);
    check_alloc()
}

/// The bytes counted on this thread since the last call. Starts the count again.
pub fn take_allocated() -> u64 {
    ALLOCATED.replace(0)
}

/// Records that an object with no faithful text form was printed; see [`take_unprintable`].
/// `Display` cannot fail, so the object prints as nothing and the render goes on.
pub fn refuse_print() {
    UNPRINTABLE.set(true);
}

/// Whether [`refuse_print`] was called on this thread since the last call. Output produced
/// meanwhile is wrong. Clears the flag.
pub fn take_unprintable() -> bool {
    UNPRINTABLE.replace(false)
}

struct Restore(&'static std::thread::LocalKey<Cell<usize>>, usize);

impl Drop for Restore {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

/// Objects nested deeper than this inside a value being dropped are queued instead.
const DROP_DEPTH: usize = 64;

type Release = (*const (), fn(*const ()));

thread_local! {
    static DROPPING: Cell<usize> = const { Cell::new(0) };
    static DROP_QUEUE: RefCell<Vec<Release>> = const { RefCell::new(Vec::new()) };
}

/// Releases one reference to an object (`decref(ptr)`). Releases nested more than [`DROP_DEPTH`]
/// deep go to a queue that the outermost release empties, so dropping a value of any depth uses
/// bounded stack.
pub(crate) fn release(ptr: *const (), decref: fn(*const ())) {
    let depth = DROPPING.get();
    if depth >= DROP_DEPTH {
        if DROP_QUEUE
            .try_with(|q| q.borrow_mut().push((ptr, decref)))
            .is_err()
        {
            // ponytail: the thread is exiting and its queue is gone; values minijinja keeps in
            // thread-locals are shallow, so this drops in place.
            decref(ptr);
        }
        return;
    }
    DROPPING.set(depth + 1);
    let _restore = Restore(&DROPPING, depth);
    decref(ptr);
    if depth == 0 {
        while let Some((ptr, decref)) = DROP_QUEUE.try_with(|q| q.borrow_mut().pop()).ok().flatten()
        {
            decref(ptr);
        }
    }
}
