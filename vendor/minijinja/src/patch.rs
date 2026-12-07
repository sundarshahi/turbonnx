//! turbonnx patch: Python semantics the transformers chat-template sandbox relies on, and a guard
//! against namespaces that would hold themselves. Errors whose detail starts with `unsupported: `
//! mean Python would have produced output that this engine refuses to.

use std::cell::{Cell, RefCell};
use std::collections::HashSet;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;

use crate::error::{Error, ErrorKind};
use crate::value::argtypes::KwargsValues;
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
    /// Values (plus one per object) the objects in `keep` hold themselves. An `a + b` holds
    /// its two operands, not their items: counting the items would start the memo over, and
    /// walk a long list again, every few steps of `ns.h = ns.h + [m]`.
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
        /// Values `obj` itself holds: its items, or the two operands of an `a + b`.
        slots: usize,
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
                slots: 0,
            };
            let mut push = |c: &Value| {
                looked += 1;
                frame.slots += 1;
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
        memo.kept += 1 + done.slots;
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

/// The most a render may hold at one time, in bytes: every string, list, map and other object
/// it has built and still keeps, and every byte it has written. [`MAX_SIZE`] bounds one value;
/// a render can keep many of them.
///
/// A value is counted when it is made and given back when its last reference drops: strings by
/// `HeapStr`, objects by `DynObject`, and what an object keeps out of the engine's sight by a
/// [`Held`] it owns. What a render has written is given back when the render ends.
///
/// ponytail: only the `DynObject` an object was made with gives its count back. An object whose
/// last reference is a bare `Arc` or a handle made from one (an iterator over a map's keys, say)
/// keeps what `object_bytes` counted for it to the end of the render; its values and
/// [`Held`]s still give theirs back. That is more than is held, never less, and values that
/// hold themselves stay counted as they stay allocated. Moving the count into the allocation
/// would close it.
pub const MAX_ALLOC: u64 = 1 << 30;

/// What a heap string or an object costs on top of its contents: its reference counts, its
/// header and the allocator's rounding.
pub(crate) const ALLOC_BASE: u64 = 64;

thread_local! {
    static ALLOCATED: Cell<u64> = const { Cell::new(0) };
    static UNPRINTABLE: Cell<bool> = const { Cell::new(false) };
    static UNORDERED: Cell<bool> = const { Cell::new(false) };
    static SORTING: Cell<bool> = const { Cell::new(false) };
    static IN_SORT: Cell<bool> = const { Cell::new(false) };
}

/// Counts `bytes` toward [`MAX_ALLOC`]. Values are made where no error can be returned, so this
/// only counts; [`check_alloc`] fails once the total is past the limit.
///
/// ponytail: the count is per thread, and a value gives back to the thread that drops its last
/// reference. `turbonnx` makes and drops every value of a render on the render's own thread;
/// a host that moves values between renders would need the count kept with the value.
pub fn count_alloc(bytes: u64) {
    ALLOCATED.set(ALLOCATED.get().saturating_add(bytes));
}

/// Gives back `bytes` counted with [`count_alloc`].
pub(crate) fn uncount_alloc(bytes: u64) {
    ALLOCATED.set(ALLOCATED.get().saturating_sub(bytes));
}

/// What a heap string of `len` bytes counts.
fn string_bytes(len: usize) -> u64 {
    ALLOC_BASE.saturating_add(len as u64)
}

/// Bytes that count toward [`MAX_ALLOC`] for as long as this lives. An object owns one for
/// what it keeps that the engine cannot see, such as a list of values in a field.
#[derive(Debug)]
pub struct Held(u64);

impl Held {
    /// Counts `bytes` until the result is dropped.
    pub fn new(bytes: u64) -> Held {
        count_alloc(bytes);
        Held(bytes)
    }
}

impl Drop for Held {
    fn drop(&mut self) {
        uncount_alloc(self.0);
    }
}

/// The text of a string value on the heap. It counts toward [`MAX_ALLOC`] from when it is made
/// until its last copy drops.
#[derive(Clone)]
pub(crate) struct HeapStr {
    text: Arc<str>,
}

impl HeapStr {
    /// Text something else also holds is copied: that holder may outlive every value and give
    /// nothing back, or give back what it counted while the values still hold the text.
    pub(crate) fn new(text: Arc<str>) -> HeapStr {
        let text = match Arc::strong_count(&text) {
            1 => text,
            _ => Arc::from(&*text),
        };
        count_alloc(string_bytes(text.len()));
        HeapStr { text }
    }

    /// The text for a holder outside the value engine. The bytes stay counted until the last
    /// value holding the text drops while no such holder does, so they may stay counted for
    /// the rest of the render, never less than they are held.
    pub(crate) fn into_arc(self) -> Arc<str> {
        self.text.clone()
    }
}

impl std::ops::Deref for HeapStr {
    type Target = str;

    fn deref(&self) -> &str {
        &self.text
    }
}

impl Drop for HeapStr {
    fn drop(&mut self) {
        if Arc::strong_count(&self.text) == 1 {
            uncount_alloc(string_bytes(self.text.len()));
        }
    }
}

/// What a map entry costs: two values and a hash, in a table that is up to half empty.
pub(crate) const MAP_ENTRY: usize = 96;

/// What an object counts: itself and, for a list, tuple, map or keyword arguments, the slots
/// it holds. What any other object holds is for whoever builds it to count, with a [`Held`].
pub(crate) fn object_bytes<T: 'static>(obj: &T) -> u64 {
    let slot = std::mem::size_of::<Value>();
    let any = obj as &dyn std::any::Any;
    let held = if let Some(items) = any.downcast_ref::<Vec<Value>>() {
        items.capacity().saturating_mul(slot)
    } else if let Some(items) = any.downcast_ref::<Tuple>() {
        items.len().saturating_mul(slot)
    } else if let Some(map) = any.downcast_ref::<ValueMap>() {
        map.len().saturating_mul(MAP_ENTRY)
    } else if let Some(map) = any.downcast_ref::<KwargsValues>() {
        map.len().saturating_mul(MAP_ENTRY)
    } else {
        0
    };
    ALLOC_BASE.saturating_add(std::mem::size_of::<T>().saturating_add(held) as u64)
}

/// Fails while the bytes counted on this thread are past [`MAX_ALLOC`]. The engine checks
/// before every instruction and every item it visits.
pub fn check_alloc() -> Result<(), Error> {
    if ALLOCATED.get() <= MAX_ALLOC {
        return Ok(());
    }
    Err(Error::new(
        ErrorKind::InvalidOperation,
        "unsupported: chat template exceeds its memory limit",
    ))
}

/// The bytes counted on this thread and not given back.
pub fn allocated() -> u64 {
    ALLOCATED.get()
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

/// Whether a value is an object Python cannot order: a macro, cycler, joiner or loop, or a
/// namespace.
fn no_order(v: &Value) -> bool {
    v.as_object()
        .is_some_and(|o| o.repr() == ObjectRepr::Plain || o.downcast_ref::<Namespace>().is_some())
}

/// Orders `a` and `b` with `cmp` where `sort`, `min`, `max`, `groupby` and `dictsort` compare
/// two values. Python raises `TypeError` for two different objects that have no order, here or
/// inside lists it compares, and outside `sort` for one such object against itself; here they
/// would be ordered by where they are in memory, which changes from run to run. The comparison
/// cannot fail, so this records it; see [`take_unordered`].
pub(crate) fn ordering<R>(a: &Value, b: &Value, cmp: impl FnOnce() -> R) -> R {
    let same = || {
        a.as_object()
            .zip(b.as_object())
            .is_some_and(|(a, b)| a.is_same_object(b))
    };
    if no_order(a) && no_order(b) && !(IN_SORT.get() && same()) {
        UNORDERED.set(true);
    }
    let outer = SORTING.replace(true);
    let rv = cmp();
    SORTING.set(outer);
    rv
}

/// Runs the comparisons of the `sort` filter. Jinja2's `sort` compares `[key]` lists, and a
/// list compares an object equal to itself before it tries `<`.
pub(crate) fn in_sort<R>(sort: impl FnOnce() -> R) -> R {
    IN_SORT.set(true);
    let rv = sort();
    IN_SORT.set(false);
    rv
}

/// Called where two different objects are ordered by address; see [`ordering`].
pub(crate) fn note_address_order() {
    if SORTING.get() {
        UNORDERED.set(true);
    }
}

/// Whether [`ordering`] saw objects without an order on this thread since the last call.
/// Output produced meanwhile is wrong. Clears the flag.
pub fn take_unordered() -> bool {
    UNORDERED.replace(false)
}

/// How a namespace compares: equal only to itself, as in Python, and after every other object.
/// `None` when neither side is a namespace.
pub(crate) fn namespace_order(a: &DynObject, b: &DynObject) -> Option<std::cmp::Ordering> {
    let is_ns = |o: &DynObject| o.downcast_ref::<Namespace>().is_some();
    match (is_ns(a), is_ns(b)) {
        (false, false) => None,
        (true, true) => Some(a.addr().cmp(&b.addr())),
        (a, b) => Some(a.cmp(&b)),
    }
}

/// `a + b` for two strings. In Jinja2 a safe string is `Markup`, and `Markup.__add__` and
/// `__radd__` give a safe string in which the other side is HTML-escaped as
/// `markupsafe.escape` does, even with autoescape off. The size is checked before the string is
/// built: a filter such as `sum` adds many times between the engine's own checks.
pub(crate) fn add_strings(a: &str, a_safe: bool, b: &str, b_safe: bool) -> Result<Value, Error> {
    if !a_safe && !b_safe {
        ok!(check_size(a.len().saturating_add(b.len()) as u64));
        return Ok(Value::from([a, b].concat()));
    }
    const ESCAPES: [(char, &str); 5] = [
        ('&', "&amp;"),
        ('>', "&gt;"),
        ('<', "&lt;"),
        ('\'', "&#39;"),
        ('"', "&#34;"),
    ];
    let escape = |c: char| ESCAPES.iter().find(|e| e.0 == c).map(|e| e.1);
    let escaped_len = |s: &str, safe: bool| {
        let grown = |c: char| escape(c).map_or(0, |e| e.len() - 1);
        s.len() + s.chars().map(grown).filter(|_| !safe).sum::<usize>()
    };
    let len = escaped_len(a, a_safe).saturating_add(escaped_len(b, b_safe));
    ok!(check_size(len as u64));
    let mut out = String::with_capacity(len);
    for (s, safe) in [(a, a_safe), (b, b_safe)] {
        for c in s.chars() {
            match escape(c).filter(|_| !safe) {
                Some(e) => out.push_str(e),
                None => out.push(c),
            }
        }
    }
    Ok(Value::from_safe_string(out))
}

/// The filters whose result for a safe string is the same here as in Jinja2, where the string
/// is `Markup`: it stays safe (`safe`, `default`, `string`) or is no longer one.
const SAFE_INPUT_FILTERS: [&str; 12] = [
    "count", "d", "default", "float", "int", "join", "length", "list", "replace", "safe", "string",
    "tojson",
];

/// Fails when the filter `name` is given a safe string it would not treat as Jinja2 treats
/// `Markup`: most filters keep the result `Markup` there, which changes what `+` and string
/// methods do with it later.
pub(crate) fn check_filter_input(name: &str, args: &[Value]) -> Result<(), Error> {
    if args.first().is_some_and(Value::is_safe) && !SAFE_INPUT_FILTERS.contains(&name) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            format!("unsupported: the {name} filter on a safe string in chat template"),
        ));
    }
    Ok(())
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

// Namespaces made on this thread, for `clear_namespaces`. A namespace can hold itself through
// a loop or cycler stored in it (`{% set ns.l = loop %}`), which the cycle check on namespaces
// does not walk, and reference counting never frees such a cycle.
thread_local! {
    static NAMESPACES: RefCell<Vec<std::sync::Weak<Namespace>>> =
        const { RefCell::new(Vec::new()) };
    static NAMESPACES_LIVE: Cell<usize> = const { Cell::new(0) };
}

pub(crate) fn track_namespace(ns: &Arc<Namespace>) {
    NAMESPACES.with_borrow_mut(|list| {
        // Forget the namespaces already gone once the list doubles, so it stays within twice
        // the live ones.
        if list.len() >= 2 * NAMESPACES_LIVE.get().max(32) {
            list.retain(|w| w.strong_count() > 0);
            NAMESPACES_LIVE.set(list.len());
        }
        list.push(Arc::downgrade(ns));
    });
}

/// Empties every namespace made on this thread that is still alive and forgets them all.
/// Called when a render ends, it frees what cycles through namespaces kept, so one render's
/// values cannot outlive it.
pub fn clear_namespaces() {
    let list = NAMESPACES.with_borrow_mut(std::mem::take);
    NAMESPACES_LIVE.set(0);
    for ns in list.iter().filter_map(std::sync::Weak::upgrade) {
        ns.clear();
    }
}
