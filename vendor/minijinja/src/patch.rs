//! turbonnx patch: Python semantics the transformers chat-template sandbox relies on, and a bound
//! on how deeply values nest so the engine's recursive printing, comparing, hashing and dropping
//! stay within a 2 MiB thread stack. Errors whose detail starts with `unsupported: ` mean Python
//! would have produced output that this engine refuses to.

use std::collections::HashMap;

use crate::error::{Error, ErrorKind};
use crate::value::{DynObject, ObjectRepr, Value, ValueKind};

/// The deepest nesting of lists, maps, tuples and namespaces a template may build.
pub const MAX_NESTING: usize = 256;

/// Fails when `value` nests containers more than [`MAX_NESTING`] deep.
pub fn check_nesting(value: &Value) -> Result<(), Error> {
    height(value, None, true, 0, &mut HashMap::new()).map(|_| ())
}

/// [`check_nesting`] for the items of a new lazy iterable (a generator), which also fails when
/// they hold another lazy iterable: the walk cannot see inside one, so generators nested in
/// generators could hide values nested without limit.
pub fn check_generator_items(items: &Value) -> Result<(), Error> {
    height(items, None, false, 0, &mut HashMap::new()).map(|_| ())
}

/// [`check_nesting`] for a value about to be stored in the namespace `target`, which also
/// fails when the value reaches `target`: a namespace may not hold itself.
pub(crate) fn check_nesting_into(value: &Value, target: &DynObject) -> Result<(), Error> {
    height(value, Some(target), true, 0, &mut HashMap::new()).map(|_| ())
}

fn too_deep() -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        format!("unsupported: values nested more than {MAX_NESTING} levels deep"),
    )
}

/// Containers on the longest path down from `value`. `depth` counts the containers above it,
/// so the walk never recurses deeper than [`MAX_NESTING`]; `seen` keeps shared parts from
/// being walked twice.
fn height(
    value: &Value,
    target: Option<&DynObject>,
    lazy_ok: bool,
    depth: usize,
    seen: &mut HashMap<usize, usize>,
) -> Result<usize, Error> {
    let Some(obj) = value.as_object() else {
        return Ok(0);
    };
    if target.is_some_and(|t| t.is_same_object(obj)) {
        return Err(Error::new(
            ErrorKind::InvalidOperation,
            "unsupported: a namespace that holds itself",
        ));
    }
    if let Some(&h) = seen.get(&obj.addr()) {
        return if depth + h > MAX_NESTING {
            Err(too_deep())
        } else {
            Ok(h)
        };
    }
    let children: Box<dyn Iterator<Item = Value>> = match obj.repr() {
        ObjectRepr::Map => match obj.try_iter_pairs() {
            Some(pairs) => Box::new(pairs.flat_map(|(k, v)| [k, v])),
            None => return Ok(0),
        },
        // an iterable of unknown length may be a one-shot generator: walking it would use it up.
        ObjectRepr::Seq | ObjectRepr::Iterable if obj.enumerator_len().is_some() => {
            match obj.try_iter() {
                Some(items) => items,
                None => return Ok(0),
            }
        }
        ObjectRepr::Seq | ObjectRepr::Iterable if !lazy_ok => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "unsupported: a generator inside a generator",
            ));
        }
        _ => return Ok(0),
    };
    if depth >= MAX_NESTING {
        return Err(too_deep());
    }
    let mut deepest = 0;
    for child in children {
        deepest = deepest.max(height(&child, target, lazy_ok, depth + 1, seen)?);
    }
    seen.insert(obj.addr(), deepest + 1);
    Ok(deepest + 1)
}

/// Python's `<`, `<=`, `>` and `>=` raise `TypeError` unless both sides are numbers (bools
/// count), both strings, or both lists or both tuples whose first unequal items can be ordered.
pub fn check_orderable(a: &Value, b: &Value) -> Result<(), Error> {
    let number = |v: &Value| matches!(v.kind(), ValueKind::Number | ValueKind::Bool);
    let list = |v: &Value| v.is_tuple() || v.downcast_object_ref::<Vec<Value>>().is_some();
    if (number(a) && number(b)) || (a.kind() == ValueKind::String && b.kind() == ValueKind::String)
    {
        return Ok(());
    }
    if list(a) && list(b) && a.is_tuple() == b.is_tuple() {
        if let (Ok(xs), Ok(ys)) = (a.try_iter(), b.try_iter()) {
            return match xs.zip(ys).find(|(x, y)| x != y) {
                Some((x, y)) => check_orderable(&x, &y),
                None => Ok(()),
            };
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
