//! The Python half of `transformers`' chat-template environment on minijinja: Python
//! `str`/`repr` printing, `json.dumps`, Jinja2 filters that differ from minijinja's, Python
//! `range`, dict views, generators, `cycler`/`joiner` and a libc-like `strftime_now`.

use std::borrow::Cow;
use std::fmt::{self, Write as _};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use fancy_regex::Regex;
use minijinja::patch::Held;
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{
    Enumerator, Kwargs, Object, ObjectRepr, Rest, StringInput, Tuple, ValueKind, ValueOrKwargs,
};
use minijinja::{Environment, Error, ErrorKind, State, Value as Jv};

type R<T> = std::result::Result<T, Error>;

/// Deepest nesting `str`, `repr` and `tojson` print, the same as the engine's own operations;
/// Python 3.13 prints up to about 9,995 levels.
const MAX_DEPTH: usize = minijinja::patch::MAX_VALUE_DEPTH;
/// What one nested namespace counts toward `MAX_DEPTH` when printed.
const NAMESPACE_REPR_COST: usize = 10;
/// minijinja's recursion budget. A macro call costs about 6, so macros nest 195 deep (Python:
/// 198). A recursive loop level costs 1, so loops nest about 1,180 deep where Python raises
/// `RecursionError` near 247; loops run in the VM without Rust recursion, so this is safe.
const MAX_RECURSION: usize = 1180;
/// The sandbox's `MAX_RANGE`.
const MAX_RANGE: i128 = 100_000;

pub(crate) const UNSUPPORTED_PREFIX: &str = "unsupported: ";

/// An error the caller reports as `Unsupported`: HF's output exists but cannot be reproduced.
pub(crate) fn unsupported(feature: &str) -> Error {
    Error::new(
        ErrorKind::InvalidOperation,
        format!("{UNSUPPORTED_PREFIX}{feature} in chat template"),
    )
}

fn too_deep() -> Error {
    unsupported(&format!(
        "printing values nested more than {MAX_DEPTH} levels deep"
    ))
}

/// Fails once a string being built from a list or dict is longer than the engine lets a
/// printed one be: 16 MiB, the same limit as its own string conversions.
fn check_len(out: &str) -> R<()> {
    minijinja::patch::check_size((out.len() as u64).saturating_mul(minijinja::patch::PRINT_COST))
}

/// Stops a string that is being escaped once it is past the size of one value: an escape is
/// up to six times its character, so the whole result can be far over the limit.
fn fits(out: &str) -> R<()> {
    if out.len() as u64 > minijinja::patch::MAX_SIZE {
        minijinja::patch::check_size(out.len() as u64)?;
    }
    Ok(())
}

/// Counts a list or string an object of this module keeps toward the memory a render may use
/// (`minijinja::patch::MAX_ALLOC`) for as long as the object keeps the result; the engine counts
/// the object itself.
fn held(bytes: usize) -> R<Held> {
    let held = Held::new(bytes as u64);
    minijinja::patch::check_alloc()?;
    Ok(held)
}

fn type_error(msg: impl Into<Cow<'static, str>>) -> Error {
    Error::new(ErrorKind::InvalidOperation, msg)
}

/// Jinja2's `lt`-style tests use Python's operators, which refuse most mixed types.
fn ordering_test(env: &mut Environment<'static>, names: &[&'static str], op: fn(&Jv, &Jv) -> bool) {
    for &name in names {
        env.add_test(name, move |a: Jv, b: Jv| -> R<bool> {
            minijinja::patch::check_orderable(&a, &b)?;
            Ok(op(&a, &b))
        });
    }
}

const ENGINE_ONLY_FILTERS: [&str; 5] = ["bool", "chain", "lines", "split", "zip"];
const ENGINE_ONLY_TESTS: [&str; 4] = ["endingwith", "int", "safe", "startingwith"];
const JINJA2_ONLY_FILTERS: [&str; 13] = [
    "center",
    "e",
    "escape",
    "filesizeformat",
    "forceescape",
    "random",
    "striptags",
    "truncate",
    "urlencode",
    "urlize",
    "wordcount",
    "wordwrap",
    "xmlattr",
];

/// The source of an error a template raises itself, through `raise_exception`.
#[derive(Debug)]
pub(crate) struct Raised;

impl fmt::Display for Raised {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("raise_exception")
    }
}

impl std::error::Error for Raised {}

/// Jinja settings and helpers matching `transformers`' sandboxed environment.
pub(crate) fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    let syntax = SyntaxConfig::builder()
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build();
    env.set_syntax(syntax.expect("static syntax config is valid"));
    env.set_recursion_limit(MAX_RECURSION);
    env.set_unknown_method_callback(methods);
    env.set_formatter(|out, _, v| {
        let mut s = String::new();
        py_str(&mut s, v)?;
        out.write_str(&s).map_err(Error::from)
    });
    env.add_filter("string", |v: Jv| -> R<Jv> {
        // `soft_str` leaves `Markup` as it is.
        if v.is_safe() {
            return Ok(v);
        }
        let mut s = String::new();
        py_str(&mut s, &v)?;
        Ok(Jv::from(s))
    });
    env.add_filter("tojson", tojson);
    env.add_filter(
        "join",
        |s: &State, v: Jv, d: Option<String>, attribute: Option<Jv>, kwargs: Kwargs| {
            join(Some(s), v, d, attribute, kwargs)
        },
    );
    env.add_filter("int", int);
    env.add_filter("float", float);
    env.add_filter("length", length);
    env.add_filter("count", length);
    env.add_filter("last", last);
    env.add_filter("attr", attr);
    env.add_filter("dictsort", |v: Jv, kwargs: Kwargs| -> R<Jv> {
        if !is_dict(&v) {
            return Err(type_error(format!(
                "dictsort needs a dict, not {}",
                v.kind()
            )));
        }
        minijinja::filters::dictsort(&v, kwargs)
    });
    env.add_filter("pprint", |_: Jv| -> R<Jv> {
        Err(unsupported("the pprint filter"))
    });
    env.add_filter("select", select);
    env.add_filter("reject", reject);
    env.add_filter("selectattr", selectattr);
    env.add_filter("rejectattr", rejectattr);
    env.add_filter("map", map);
    env.add_filter("unique", unique);
    env.add_filter("batch", batch);
    env.add_filter("slice", slice);
    env.add_filter("items", items);
    env.add_filter("reverse", reverse);
    env.add_filter("sort", |s: &State, v: Jv, kwargs: Kwargs| -> R<Jv> {
        minijinja::filters::sort(s, v, attr_kwargs(kwargs)?)
    });
    env.add_filter("min", |s: &State, v: Jv, kwargs: Kwargs| -> R<Jv> {
        minijinja::filters::min(s, v, attr_kwargs(kwargs)?)
    });
    env.add_filter("max", |s: &State, v: Jv, kwargs: Kwargs| -> R<Jv> {
        minijinja::filters::max(s, v, attr_kwargs(kwargs)?)
    });
    env.add_filter("sum", sum);
    env.add_filter(
        "trim",
        |value: StringInput<'_>, chars: Option<Cow<'_, str>>| -> Jv {
            if chars.is_some() {
                return minijinja::filters::trim(value, chars);
            }
            value.preserve_safety(value.as_str().trim_matches(is_py_space).to_string())
        },
    );
    env.add_filter("groupby", groupby);
    // The engine's own names. Jinja2 has none of them, so HF fails on a template that uses one.
    for name in ENGINE_ONLY_FILTERS {
        env.remove_filter(name);
    }
    for name in ENGINE_ONLY_TESTS {
        env.remove_test(name);
    }
    env.remove_global("debug");
    // Jinja2's names that are not implemented here: known, as `is filter` and Jinja2's compiler
    // see them, and unsupported when used.
    for name in JINJA2_ONLY_FILTERS {
        env.add_filter(name, move |_: Rest<Jv>| -> R<Jv> {
            Err(unsupported(&format!("the {name} filter")))
        });
    }
    env.add_test("callable", |_: Rest<Jv>| -> R<bool> {
        Err(unsupported("the callable test"))
    });
    env.add_test("sequence", is_sequence);
    // Python can call `iter()` on a loop object, though nothing here can iterate one.
    env.add_test("iterable", |v: Jv| {
        is_sequence(v.clone())
            || v.kind() == ValueKind::Iterable
            || matches!(engine_kind(&v), Engine::Loop)
    });
    env.add_test("mapping", |v: Jv| is_dict(&v));
    ordering_test(&mut env, &["lt", "lessthan", "<"], |a, b| a < b);
    ordering_test(&mut env, &["le", "<="], |a, b| a <= b);
    ordering_test(&mut env, &["gt", "greaterthan", ">"], |a, b| a > b);
    ordering_test(&mut env, &["ge", ">="], |a, b| a >= b);
    env.add_function("range", range);
    env.add_function("namespace", |defaults: Option<ValueOrKwargs>| -> R<Jv> {
        let ns = minijinja::functions::namespace(defaults)?;
        if ns
            .try_iter()?
            .any(|k| k.as_str().is_some_and(|k| k.starts_with('_')))
        {
            return Err(type_error(
                "chat templates cannot store underscore-prefixed attributes on a namespace",
            ));
        }
        Ok(ns)
    });
    env.add_function("cycler", |items: Rest<Jv>| -> R<Jv> {
        if items.is_empty() {
            return Err(type_error("at least one item has to be provided"));
        }
        Ok(Jv::from_object(Cycler {
            _held: held(std::mem::size_of_val(items.as_slice()))?,
            items: items.0,
            pos: Mutex::new(0),
        }))
    });
    env.add_function("joiner", |sep: Option<Jv>| -> R<Jv> {
        // a joiner gives its separator back as it is, `Markup` included; this one keeps text.
        if sep.as_ref().is_some_and(Jv::is_safe) {
            return Err(unsupported("a joiner of a safe string"));
        }
        let sep = <Option<String> as minijinja::value::ArgType>::from_value(sep.as_ref())?
            .unwrap_or_else(|| ", ".into());
        Ok(Jv::from_object(Joiner {
            _held: held(sep.len())?,
            sep,
            used: AtomicBool::new(false),
        }))
    });
    env.add_function("lipsum", |_: Rest<Jv>| -> R<Jv> {
        Err(unsupported("lipsum"))
    });
    env.add_function("raise_exception", |msg: String| -> R<Jv> {
        Err(Error::new(ErrorKind::InvalidOperation, msg).with_source(Raised))
    });
    set_clock(&mut env, None);
    env
}

pub(crate) fn set_clock(env: &mut Environment<'static>, fixed: Option<jiff::civil::DateTime>) {
    env.add_function("strftime_now", move |format: String| -> R<String> {
        let now = fixed.unwrap_or_else(|| jiff::ZonedDateTime::now().datetime());
        strftime(&format, now)
    });
}

/// Python's `datetime.strftime` on a naive datetime, as macOS and glibc print it in the C locale.
/// Directives whose output differs between the two, or that jiff cannot express, are unsupported.
fn strftime(format: &str, now: jiff::civil::DateTime) -> R<String> {
    let fmt_with = |f: &str| {
        jiff::fmt::strtime::format(f, now)
            .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("strftime_now: {e}")))
    };
    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let mut d = chars.next();
        let flag = d.filter(|f| matches!(f, '-' | '_' | '0'));
        if flag.is_some() {
            d = chars.next();
        }
        let piece = match (flag, d) {
            (None, Some('%')) => "%".to_string(),
            (None, Some('c')) => fmt_with("%a %b %e %H:%M:%S %Y")?,
            (None, Some('x')) => fmt_with("%m/%d/%y")?,
            (None, Some('r')) => fmt_with("%I:%M:%S %p")?,
            (None, Some('f')) => format!("{:06}", now.subsec_nanosecond() / 1000),
            // A naive datetime has no zone.
            (None, Some('Z' | 'z')) => String::new(),
            (
                None,
                Some(
                    d @ ('a' | 'A' | 'b' | 'B' | 'C' | 'd' | 'D' | 'e' | 'F' | 'g' | 'G' | 'h'
                    | 'H' | 'I' | 'j' | 'k' | 'l' | 'm' | 'M' | 'n' | 'p' | 'R' | 'S' | 't'
                    | 'T' | 'u' | 'U' | 'V' | 'w' | 'W' | 'X' | 'y' | 'Y'),
                ),
            ) => fmt_with(&format!("%{d}"))?,
            (
                Some(f),
                Some(
                    d @ ('C' | 'd' | 'e' | 'g' | 'G' | 'H' | 'I' | 'j' | 'k' | 'l' | 'm' | 'M'
                    | 'S' | 'u' | 'U' | 'V' | 'w' | 'W' | 'y' | 'Y'),
                ),
            ) => fmt_with(&format!("%{f}{d}"))?,
            (f, d) => {
                let spec: String = f.into_iter().chain(d).collect();
                return Err(unsupported(&format!("strftime_now directive %{spec}")));
            }
        };
        out.push_str(&piece);
    }
    Ok(out)
}

/// minijinja's own object types the templates can reach, told apart by the start of their
/// `Debug` output because the types are private (minijinja 3.1.0 is pinned for this).
enum Engine {
    Namespace,
    Macro,
    GroupTuple,
    Loop,
    Other,
}

thread_local! {
    /// Set while `engine_kind` reads a `Debug` prefix, so `DictView` skips printing itself.
    static PROBING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn engine_kind(v: &Jv) -> Engine {
    struct Prefix(String);
    impl fmt::Write for Prefix {
        fn write_str(&mut self, s: &str) -> fmt::Result {
            for c in s.chars() {
                if self.0.len() >= 16 {
                    return Err(fmt::Error);
                }
                self.0.push(c);
            }
            Ok(())
        }
    }
    let Some(obj) = v.as_object() else {
        return Engine::Other;
    };
    let mut p = Prefix(String::new());
    // an object's `Debug` may probe another object; the outer probe is still running after.
    let outer = PROBING.replace(true);
    // a list or dict that holds a loop object prints it here; the template did not.
    let printed = minijinja::patch::take_unprintable();
    let _ = write!(p, "{obj:?}");
    minijinja::patch::take_unprintable();
    if printed {
        minijinja::patch::refuse_print();
    }
    PROBING.set(outer);
    match p.0.as_str() {
        s if s.starts_with("Namespace {") => Engine::Namespace,
        s if s.starts_with("<macro ") => Engine::Macro,
        s if s.starts_with("GroupTuple {") => Engine::GroupTuple,
        s if s.starts_with("Loop {") => Engine::Loop,
        _ => Engine::Other,
    }
}

/// A Python `dict`: a map that is not a namespace or a macro.
fn is_dict(v: &Jv) -> bool {
    v.kind() == ValueKind::Map
        && (v.as_object().is_none() || matches!(engine_kind(v), Engine::GroupTuple | Engine::Other))
}

/// Jinja2's `sequence` test: strings, lists, tuples, ranges, dicts and undefined.
fn is_sequence(v: Jv) -> bool {
    match v.kind() {
        ValueKind::String | ValueKind::Seq | ValueKind::Undefined => true,
        _ => is_dict(&v),
    }
}

/// Python `str(value)`.
pub(crate) fn py_str(out: &mut String, v: &Jv) -> R<()> {
    match v.kind() {
        ValueKind::Undefined => Ok(()),
        ValueKind::String => {
            out.push_str(v.as_str().unwrap_or_default());
            Ok(())
        }
        _ => py_repr(out, v, 0),
    }
}

/// Python `repr(value)`. Values never hold themselves (the engine refuses to build them), so
/// Python's `[...]` and `{...}` markers are never needed.
fn py_repr(out: &mut String, v: &Jv, depth: usize) -> R<()> {
    match v.kind() {
        ValueKind::Undefined => out.push_str("Undefined"),
        ValueKind::None => out.push_str("None"),
        ValueKind::Bool => out.push_str(if v.is_true() { "True" } else { "False" }),
        ValueKind::Number if v.is_integer() => {
            let _ = write!(out, "{v}");
        }
        ValueKind::Number => py_float(out, f64::try_from(v.clone()).unwrap_or(f64::NAN)),
        // a safe string is `Markup` in Jinja2.
        ValueKind::String if v.is_safe() => {
            out.push_str("Markup(");
            py_str_repr(out, v.as_str().unwrap_or_default())?;
            out.push(')');
        }
        ValueKind::String => py_str_repr(out, v.as_str().unwrap_or_default())?,
        _ => return py_repr_object(out, v, depth),
    }
    Ok(())
}

fn py_repr_object(out: &mut String, v: &Jv, depth: usize) -> R<()> {
    if let Some(r) = v.downcast_object_ref::<Range>() {
        out.push_str(&r.to_string());
        return Ok(());
    }
    if v.downcast_object_ref::<PyIter>().is_some() {
        return Err(unsupported("printing a generator"));
    }
    if v.downcast_object_ref::<Cycler>().is_some() || v.downcast_object_ref::<Joiner>().is_some() {
        return Err(unsupported("printing a cycler or joiner"));
    }
    if depth >= MAX_DEPTH {
        return Err(too_deep());
    }
    let depth = depth + 1;
    if let Some(view) = v.downcast_object_ref::<DictView>() {
        return view.py_repr(out, depth);
    }
    let engine = if v.as_object().is_some() && !v.is_tuple() {
        engine_kind(v)
    } else {
        Engine::Other
    };
    match (engine, v.kind()) {
        (Engine::Macro, _) => {
            // the macro of a call block has no name.
            match v.get_attr("name")? {
                name if name.is_none() => out.push_str("<Macro anonymous>"),
                name => {
                    out.push_str("<Macro ");
                    py_repr(out, &name, depth)?;
                    out.push('>');
                }
            }
        }
        (Engine::Loop, _) => return Err(unsupported("printing a loop")),
        (Engine::Namespace, _) => {
            out.push_str("<Namespace ");
            // a namespace's repr runs in Python, so Python stops near 995 nested namespaces.
            py_repr_map(out, v, depth + NAMESPACE_REPR_COST - 1)?;
            out.push('>');
        }
        (_, ValueKind::Map) => py_repr_map(out, v, depth)?,
        (Engine::GroupTuple, _) => {
            py_repr_items(out, v.try_iter()?, "(", ")", depth)?;
        }
        (_, ValueKind::Seq) if v.is_tuple() => {
            let items: Vec<Jv> = v.try_iter()?.collect();
            let close = if items.len() == 1 { ",)" } else { ")" };
            py_repr_items(out, items.into_iter(), "(", close, depth)?;
        }
        (_, ValueKind::Seq | ValueKind::Iterable) => {
            py_repr_items(out, v.try_iter()?, "[", "]", depth)?;
        }
        _ => return Err(unsupported("printing an engine object")),
    }
    Ok(())
}

fn py_repr_items(
    out: &mut String,
    items: impl Iterator<Item = Jv>,
    open: &str,
    close: &str,
    depth: usize,
) -> R<()> {
    out.push_str(open);
    for (i, item) in items.enumerate() {
        check_len(out)?;
        if i > 0 {
            out.push_str(", ");
        }
        py_repr(out, &item, depth)?;
    }
    out.push_str(close);
    Ok(())
}

fn py_repr_map(out: &mut String, v: &Jv, depth: usize) -> R<()> {
    out.push('{');
    for (i, key) in v.try_iter()?.enumerate() {
        check_len(out)?;
        if i > 0 {
            out.push_str(", ");
        }
        py_repr(out, &key, depth)?;
        out.push_str(": ");
        py_repr(out, &v.get_item(&key)?, depth)?;
    }
    out.push('}');
    Ok(())
}

/// Characters Python's `str.isprintable()` rejects (other than space), which `repr` escapes.
static NON_PRINTABLE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\p{C}\p{Z}]").expect("static regex is valid"));

fn py_str_repr(out: &mut String, s: &str) -> R<()> {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    let mut buf = [0u8; 4];
    for c in s.chars() {
        fits(out)?;
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            ' ' => out.push(' '),
            c if NON_PRINTABLE
                .is_match(c.encode_utf8(&mut buf))
                .unwrap_or(false) =>
            {
                let n = u32::from(c);
                let _ = match n {
                    0..=0xff => write!(out, "\\x{n:02x}"),
                    0x100..=0xffff => write!(out, "\\u{n:04x}"),
                    _ => write!(out, "\\U{n:08x}"),
                };
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    Ok(())
}

/// Python `repr(float)`: shortest round-trip digits, exponent form outside `1e-4 <= |x| < 1e16`.
fn py_float(out: &mut String, f: f64) {
    if f.is_nan() {
        out.push_str("nan");
    } else if f.is_infinite() {
        out.push_str(if f > 0.0 { "inf" } else { "-inf" });
    } else if f == 0.0 {
        out.push_str(if f.is_sign_negative() { "-0.0" } else { "0.0" });
    } else {
        let sci = format!("{f:e}");
        let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
        let exp: i32 = exp.parse().unwrap_or(0);
        if (-4..16).contains(&exp) {
            let s = f.to_string();
            out.push_str(&s);
            if !s.contains('.') {
                out.push_str(".0");
            }
        } else {
            let _ = write!(
                out,
                "{mantissa}e{}{:02}",
                if exp < 0 { '-' } else { '+' },
                exp.abs()
            );
        }
    }
}

/// HF's `tojson`: Python `json.dumps(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False)`.
fn tojson(v: Jv, kwargs: Kwargs) -> R<Jv> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let indent: Option<usize> = kwargs.get("indent")?;
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    kwargs.assert_all_used()?;
    let (item_sep, key_sep) = match separators.as_deref() {
        Some([item, key]) => (item.clone(), key.clone()),
        Some(_) => return Err(type_error("tojson separators must be a pair")),
        None if indent.is_some() => (",".into(), ": ".into()),
        None => (", ".into(), ": ".into()),
    };
    let opts = JsonOpts {
        ensure_ascii: ensure_ascii.unwrap_or(false),
        indent,
        item_sep,
        key_sep,
        sort_keys: sort_keys.unwrap_or(false),
    };
    let mut out = String::new();
    json_dump(&mut out, &v, &opts, 0)?;
    Ok(Jv::from(out))
}

struct JsonOpts {
    ensure_ascii: bool,
    indent: Option<usize>,
    item_sep: String,
    key_sep: String,
    sort_keys: bool,
}

fn not_serializable(v: &Jv) -> Error {
    type_error(format!("tojson: {} is not JSON serializable", v.kind()))
}

fn json_dump(out: &mut String, v: &Jv, o: &JsonOpts, depth: usize) -> R<()> {
    if depth >= MAX_DEPTH {
        return Err(too_deep());
    }
    let newline = |out: &mut String, depth: usize| {
        if let Some(n) = o.indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * depth));
        }
    };
    if v.as_object().is_some()
        && !v.is_tuple()
        && (v.downcast_object_ref::<Range>().is_some()
            || v.downcast_object_ref::<DictView>().is_some()
            || v.downcast_object_ref::<PyIter>().is_some()
            || !matches!(engine_kind(v), Engine::Other | Engine::GroupTuple))
    {
        return Err(not_serializable(v));
    }
    match v.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number => json_number(out, v)?,
        ValueKind::String => json_str(out, v.as_str().unwrap_or_default(), o.ensure_ascii)?,
        ValueKind::Seq | ValueKind::Iterable => {
            let mut items = v.try_iter()?.peekable();
            if items.peek().is_none() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, item) in items.enumerate() {
                check_len(out)?;
                if i > 0 {
                    out.push_str(&o.item_sep);
                }
                newline(out, depth + 1);
                json_dump(out, &item, o, depth + 1)?;
            }
            newline(out, depth);
            out.push(']');
        }
        ValueKind::Map => {
            let mut keys: Vec<Jv> = v.try_iter()?.collect();
            if keys.is_empty() {
                out.push_str("{}");
                return Ok(());
            }
            if o.sort_keys {
                sort_json_keys(&mut keys)?;
            }
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                check_len(out)?;
                if i > 0 {
                    out.push_str(&o.item_sep);
                }
                newline(out, depth + 1);
                let mut k = String::new();
                json_key(&mut k, key)?;
                json_str(out, &k, o.ensure_ascii)?;
                out.push_str(&o.key_sep);
                json_dump(out, &v.get_item(key)?, o, depth + 1)?;
            }
            newline(out, depth);
            out.push('}');
        }
        _ => return Err(not_serializable(v)),
    }
    Ok(())
}

fn json_number(out: &mut String, v: &Jv) -> R<()> {
    if v.is_integer() {
        let _ = write!(out, "{v}");
        return Ok(());
    }
    match f64::try_from(v.clone())? {
        f if f.is_nan() => out.push_str("NaN"),
        f if f.is_infinite() => out.push_str(if f > 0.0 { "Infinity" } else { "-Infinity" }),
        f => py_float(out, f),
    }
    Ok(())
}

/// `json.dumps` turns `True`, `None` and number keys into strings.
fn json_key(out: &mut String, k: &Jv) -> R<()> {
    match k.kind() {
        ValueKind::String => out.push_str(k.as_str().unwrap_or_default()),
        ValueKind::Bool => out.push_str(if k.is_true() { "true" } else { "false" }),
        ValueKind::None => out.push_str("null"),
        ValueKind::Number => json_number(out, k)?,
        _ => {
            return Err(type_error(format!(
                "tojson: keys must be str, int, float, bool or None, not {}",
                k.kind()
            )));
        }
    }
    Ok(())
}

/// `sort_keys=True` sorts with Python's `<`, which refuses to compare strings with numbers.
fn sort_json_keys(keys: &mut [Jv]) -> R<()> {
    let num = |k: &Jv| match k.kind() {
        ValueKind::Bool => Some(f64::from(u8::from(k.is_true()))),
        ValueKind::Number => f64::try_from(k.clone()).ok(),
        _ => None,
    };
    if keys.len() < 2 {
        return Ok(());
    }
    if keys.iter().all(|k| k.kind() == ValueKind::String) {
        keys.sort_by(|a, b| a.as_str().cmp(&b.as_str()));
    } else if keys.iter().all(|k| num(k).is_some()) {
        keys.sort_by(|a, b| {
            num(a)
                .partial_cmp(&num(b))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
    } else {
        return Err(type_error(
            "tojson: sort_keys cannot order keys of different types",
        ));
    }
    Ok(())
}

fn json_str(out: &mut String, s: &str, ensure_ascii: bool) -> R<()> {
    out.push('"');
    for c in s.chars() {
        fits(out)?;
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (ensure_ascii && !(' '..='~').contains(&c)) => {
                let mut units = [0u16; 2];
                for u in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{u:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
    Ok(())
}

/// Jinja2 `join(value, d='', attribute=None)`, printing items with Python `str`. Each item is
/// work, charged to `state`, even when it adds nothing to the result.
fn join(
    state: Option<&State>,
    v: Jv,
    d: Option<String>,
    attribute: Option<Jv>,
    kwargs: Kwargs,
) -> R<String> {
    let d = match d {
        Some(d) => d,
        None => kwargs.get::<Option<String>>("d")?.unwrap_or_default(),
    };
    let attribute = match attribute {
        Some(a) => Some(a),
        None => kwargs.get("attribute")?,
    };
    kwargs.assert_all_used()?;
    let mut out = String::new();
    for (i, item) in v.try_iter()?.enumerate() {
        check_len(&out)?;
        state.map_or(Ok(()), |s| s.consume_fuel(1))?;
        if i > 0 {
            out.push_str(&d);
        }
        let item = match &attribute {
            Some(path) => attribute_of(item, path)?,
            None => item,
        };
        py_str(&mut out, &item)?;
    }
    Ok(out)
}

/// Jinja2's `make_attrgetter`: a dotted path whose digit parts are indexes.
fn attribute_of(mut item: Jv, path: &Jv) -> R<Jv> {
    let Some(path) = path.as_str() else {
        return item.get_item(path);
    };
    for part in path.split('.') {
        item = match part.parse::<i64>() {
            Ok(n) if part.bytes().all(|b| b.is_ascii_digit()) => item.get_item(&Jv::from(n))?,
            _ => item.get_attr(part)?,
        };
    }
    Ok(item)
}

/// Jinja2 `int(value, default=0, base=10)`: `int(value)`, else `int(float(value))`, else `default`.
fn int(v: Jv, default: Option<Jv>, base: Option<u32>, kwargs: Kwargs) -> R<Jv> {
    let default = match default {
        Some(d) => d,
        None => kwargs.get::<Option<Jv>>("default")?.unwrap_or(Jv::from(0)),
    };
    let base = match base {
        Some(b) => b,
        None => kwargs.get::<Option<u32>>("base")?.unwrap_or(10),
    };
    kwargs.assert_all_used()?;
    let n = match v.kind() {
        ValueKind::Undefined => return Err(Error::from(ErrorKind::UndefinedError)),
        ValueKind::String => {
            let s = v.as_str().unwrap_or_default();
            match py_int_str(s, base)? {
                Some(n) => Some(n),
                None => py_float_str(s)?.map(float_to_int).transpose()?.flatten(),
            }
        }
        ValueKind::Bool => Some(i128::from(v.is_true())),
        ValueKind::Number if v.is_integer() => i128::try_from(v.clone()).ok(),
        ValueKind::Number => match f64::try_from(v.clone())? {
            f if f.is_infinite() => {
                return Err(type_error("cannot convert float infinity to integer"));
            }
            f => float_to_int(f)?,
        },
        _ => None,
    };
    Ok(n.map(Jv::from).unwrap_or(default))
}

/// Jinja2 `float(value, default=0.0)`.
fn float(v: Jv, default: Option<Jv>, kwargs: Kwargs) -> R<Jv> {
    let default = match default {
        Some(d) => d,
        None => kwargs
            .get::<Option<Jv>>("default")?
            .unwrap_or(Jv::from(0.0)),
    };
    kwargs.assert_all_used()?;
    let f = match v.kind() {
        ValueKind::Undefined => return Err(Error::from(ErrorKind::UndefinedError)),
        ValueKind::String => py_float_str(v.as_str().unwrap_or_default())?,
        ValueKind::Bool => Some(f64::from(u8::from(v.is_true()))),
        ValueKind::Number => f64::try_from(v.clone()).ok(),
        _ => None,
    };
    Ok(f.map(Jv::from).unwrap_or(default))
}

/// Python truncates; `nan` and `inf` have no int (Jinja2 falls back to the default for both when
/// parsing a string, but lets `int(inf)` of a float raise).
fn float_to_int(f: f64) -> R<Option<i128>> {
    if !f.is_finite() {
        return Ok(None);
    }
    let t = f.trunc();
    if t.abs() >= 2f64.powi(127) {
        return Err(unsupported("integers beyond 128 bits"));
    }
    Ok(Some(t as i128))
}

/// Python refuses strings whose digits are not ASCII in a way we cannot follow.
fn refuse_unicode_digits(s: &str) -> R<()> {
    if s.chars().any(|c| !c.is_ascii() && c.is_numeric()) {
        return Err(unsupported("non-ASCII digits in an int or float filter"));
    }
    Ok(())
}

/// Python `int(s, base)`: surrounding whitespace, a sign, a base prefix and `_` between digits.
fn py_int_str(s: &str, base: u32) -> R<Option<i128>> {
    refuse_unicode_digits(s)?;
    let s = s.trim();
    let (neg, s) = match s.as_bytes().first() {
        Some(b'-') => (true, &s[1..]),
        Some(b'+') => (false, &s[1..]),
        _ => (false, s),
    };
    let prefix_base = match s.get(..2).map(str::to_ascii_lowercase).as_deref() {
        Some("0x") => 16,
        Some("0o") => 8,
        Some("0b") => 2,
        _ => 0,
    };
    let (base, digits) = match base {
        0 if prefix_base != 0 => (prefix_base, &s[2..]),
        0 if s.len() > 1 && s.starts_with('0') && s.bytes().any(|b| b != b'0' && b != b'_') => {
            return Ok(None);
        }
        0 => (10, s),
        b if b == prefix_base => (b, &s[2..]),
        b if (2..=36).contains(&b) => (b, s),
        _ => return Ok(None),
    };
    let digits = if prefix_base != 0 && digits.len() < s.len() {
        digits.strip_prefix('_').unwrap_or(digits)
    } else {
        digits
    };
    if digits.is_empty()
        || digits.starts_with('_')
        || digits.ends_with('_')
        || digits.contains("__")
    {
        return Ok(None);
    }
    let mut n: i128 = 0;
    for c in digits.chars().filter(|&c| c != '_') {
        let Some(d) = c.to_digit(base) else {
            return Ok(None);
        };
        n = n
            .checked_mul(i128::from(base))
            .and_then(|n| n.checked_add(i128::from(d)))
            .ok_or_else(|| unsupported("integers beyond 128 bits"))?;
    }
    Ok(Some(if neg { -n } else { n }))
}

/// Python `float(s)`: surrounding whitespace, `inf`/`nan` and `_` between digits.
fn py_float_str(s: &str) -> R<Option<f64>> {
    refuse_unicode_digits(s)?;
    let s = s.trim();
    let b = s.as_bytes();
    let underscores_ok = b.iter().enumerate().all(|(i, &c)| {
        c != b'_'
            || (i > 0 && b[i - 1].is_ascii_digit() && b.get(i + 1).is_some_and(u8::is_ascii_digit))
    });
    if !underscores_ok {
        return Ok(None);
    }
    Ok(s.replace('_', "").parse::<f64>().ok())
}

/// Python `len()`: generators, namespaces, functions and the like have none.
fn length(v: Jv) -> R<usize> {
    if let Some(r) = v.downcast_object_ref::<Range>() {
        return Ok(r.len);
    }
    let sized = v.as_object().is_none()
        || v.is_tuple()
        || v.downcast_object_ref::<DictView>().is_some()
        || (v.downcast_object_ref::<PyIter>().is_none()
            && matches!(
                v.kind(),
                ValueKind::Map | ValueKind::Seq | ValueKind::Iterable
            )
            && matches!(engine_kind(&v), Engine::Other | Engine::GroupTuple));
    if !sized {
        return Err(type_error(format!(
            "object of type {} has no len()",
            v.kind()
        )));
    }
    minijinja::filters::length(&v)
}

/// Jinja2 `last` reverses its input, which a generator cannot do.
fn last(v: Jv) -> R<Jv> {
    if v.downcast_object_ref::<PyIter>().is_some() {
        return Err(type_error("'generator' object is not reversible"));
    }
    minijinja::filters::last(v)
}

/// Jinja2 `attr(obj, name)`: attribute lookup only, never item lookup.
fn attr(v: Jv, name: String) -> R<Jv> {
    const DICT_METHODS: [&str; 11] = [
        "clear",
        "copy",
        "fromkeys",
        "get",
        "items",
        "keys",
        "pop",
        "popitem",
        "setdefault",
        "update",
        "values",
    ];
    if v.as_object().is_some() && matches!(engine_kind(&v), Engine::Namespace | Engine::Macro) {
        return v.get_attr(&name);
    }
    if is_dict(&v) && !DICT_METHODS.contains(&name.as_str()) {
        return Ok(Jv::UNDEFINED);
    }
    Err(unsupported("the attr filter on this value"))
}

/// `dict.items()`, `.keys()` and `.values()` return views; other methods are minijinja-contrib's.
fn methods(state: &mut State, v: &Jv, method: &str, args: &[Jv]) -> R<Jv> {
    // `Markup` has its own methods: they escape their arguments and give `Markup` back.
    if v.is_safe() {
        return Err(unsupported("a method of a safe string"));
    }
    if v.kind() == ValueKind::Map && matches!(method, "items" | "keys" | "values") {
        if !is_dict(v) {
            return Err(Error::from(ErrorKind::UnknownMethod));
        }
        if !args.is_empty() {
            return Err(Error::from(ErrorKind::TooManyArguments));
        }
        let mut items = Vec::new();
        for key in v.try_iter()? {
            items.push(match method {
                "keys" => key,
                "values" => v.get_item(&key)?,
                _ => {
                    let value = v.get_item(&key)?;
                    Jv::from(Tuple::from([key, value]))
                }
            });
        }
        let name = match method {
            "keys" => "dict_keys",
            "values" => "dict_values",
            _ => "dict_items",
        };
        let _held = held(std::mem::size_of_val(items.as_slice()))?;
        return Ok(Jv::from_object(DictView { name, items, _held }));
    }
    // a split makes at most one more item than it has places to cut: stop before a list past
    // the size limit is built, not after.
    if let (Some(s), "split" | "splitlines") = (v.as_str(), method) {
        let cuts = match args.first().and_then(Jv::as_str) {
            Some(sep) if method == "split" && !sep.is_empty() => s.matches(sep).count(),
            _ => s
                .chars()
                .filter(|c| c.is_whitespace() || c.is_control())
                .count(),
        };
        minijinja::patch::check_len(cuts.saturating_add(1))?;
    }
    // a replacement is built in one step too: its size is checked first.
    if let (Some(s), "replace", [old, new, rest @ ..]) = (v.as_str(), method, args)
        && let (Some(old), Some(new)) = (old.as_str(), new.as_str())
    {
        let count = rest.first().and_then(|c| usize::try_from(c.clone()).ok());
        minijinja::patch::check_replace(s, old, new, count.unwrap_or(usize::MAX))?;
    }
    // `sep.join(items)`, as the engine's own but stopping at the size limit as it grows: there
    // the separator and the items are only paid for as work, which allows a 500 GB string.
    if let (Some(sep), "join", [items]) = (v.as_str(), method, args)
        && !items.is_kwargs()
    {
        let mut out = String::new();
        for (i, item) in items.try_iter()?.checked().enumerate() {
            state.consume_fuel(1)?;
            if i > 0 {
                out.push_str(sep);
            }
            let _ = write!(out, "{}", item?);
            minijinja::patch::check_size(out.len() as u64)?;
        }
        return Ok(Jv::from(out));
    }
    if let Some(s) = v.as_str()
        && let Some(out) = py_str_method(s, method, args)?
    {
        return Ok(out);
    }
    minijinja_contrib::pycompat::unknown_method_callback(state, v, method, args)
}

/// Python's `str.isspace()`: Unicode White_Space plus the separators U+001C..=U+001F.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Where Python's `str.splitlines()` breaks a line.
fn is_py_line_break(c: char) -> bool {
    matches!(
        c,
        '\n' | '\r'
            | '\u{b}'
            | '\u{c}'
            | '\u{1c}'
            | '\u{1d}'
            | '\u{1e}'
            | '\u{85}'
            | '\u{2028}'
            | '\u{2029}'
    )
}

/// The `str` methods whose rules for whitespace, line breaks or case differ between Rust and
/// Python, as Python has them; `None` leaves a method (or a form of it, such as `strip` with
/// characters) to minijinja-contrib.
fn py_str_method(s: &str, method: &str, args: &[Jv]) -> R<Option<Jv>> {
    if args.iter().any(Jv::is_kwargs) {
        return Ok(None);
    }
    let none_or_absent = |i: usize| args.get(i).is_none_or(Jv::is_none);
    let list = |items: Vec<&str>| {
        Some(Jv::from(
            items.into_iter().map(Jv::from).collect::<Vec<_>>(),
        ))
    };
    Ok(match method {
        "strip" | "lstrip" | "rstrip" if args.len() <= 1 && none_or_absent(0) => {
            Some(Jv::from(match method {
                "strip" => s.trim_matches(is_py_space),
                "lstrip" => s.trim_start_matches(is_py_space),
                _ => s.trim_end_matches(is_py_space),
            }))
        }
        "isspace" if args.is_empty() => Some(Jv::from(!s.is_empty() && s.chars().all(is_py_space))),
        "split" | "rsplit" if args.len() <= 2 => {
            let max = match args.get(1) {
                None => -1,
                Some(m) => i64::try_from(m.clone())?,
            };
            let max = usize::try_from(max).ok();
            let sep = args.first().filter(|a| !a.is_none());
            match sep.map(|a| a.as_str().ok_or_else(|| type_error("must be str or None"))) {
                Some(Err(e)) => return Err(e),
                Some(Ok("")) => return Err(type_error("empty separator")),
                Some(Ok(sep)) => list(match (method, max) {
                    ("split", None) => s.split(sep).collect(),
                    ("split", Some(n)) => s.splitn(n.saturating_add(1), sep).collect(),
                    (_, None) => s
                        .rsplit(sep)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect(),
                    (_, Some(n)) => s
                        .rsplitn(n.saturating_add(1), sep)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect(),
                }),
                None if method == "split" => list(split_py_space(s, max)),
                None => list(rsplit_py_space(s, max)),
            }
        }
        "splitlines" if args.len() <= 1 => {
            let keep = args.first().is_some_and(Jv::is_true);
            let mut lines = Vec::new();
            let mut rest = s;
            while let Some(i) = rest.find(is_py_line_break) {
                let end = if rest[i..].starts_with("\r\n") {
                    i + 2
                } else {
                    i + rest[i..].chars().next().map_or(1, char::len_utf8)
                };
                lines.push(&rest[..if keep { end } else { i }]);
                rest = &rest[end..];
            }
            if !rest.is_empty() {
                lines.push(rest);
            }
            list(lines)
        }
        // Python title-cases a letter after any character that is not a cased letter (`_`,
        // digits, apostrophes included); its Unicode titlecase and final-sigma rules are not
        // ported, so only ASCII text is cased here.
        "title" | "capitalize" if args.is_empty() => {
            if !s.is_ascii() {
                return Err(unsupported(&format!("str.{method}() of non-ASCII text")));
            }
            let mut out = String::with_capacity(s.len());
            let mut after_cased = false;
            for (i, c) in s.chars().enumerate() {
                let upper = if method == "title" {
                    !after_cased
                } else {
                    i == 0
                };
                out.push(if upper {
                    c.to_ascii_uppercase()
                } else {
                    c.to_ascii_lowercase()
                });
                after_cased = c.is_ascii_alphabetic();
            }
            Some(Jv::from(out))
        }
        _ => None,
    })
}

/// Python's `str.split()` without a separator: runs of whitespace separate, and after
/// `max` splits the rest is one item without its leading whitespace.
fn split_py_space(s: &str, max: Option<usize>) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = s.trim_start_matches(is_py_space);
    while !rest.is_empty() {
        if max.is_some_and(|m| out.len() == m) {
            out.push(rest);
            break;
        }
        let end = rest.find(is_py_space).unwrap_or(rest.len());
        out.push(&rest[..end]);
        rest = rest[end..].trim_start_matches(is_py_space);
    }
    out
}

/// Python's `str.rsplit()` without a separator, `split_py_space` from the right.
fn rsplit_py_space(s: &str, max: Option<usize>) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = s.trim_end_matches(is_py_space);
    while !rest.is_empty() {
        if max.is_some_and(|m| out.len() == m) {
            out.push(rest);
            break;
        }
        let start = rest.rfind(is_py_space).map_or(0, |i| {
            i + rest[i..].chars().next().map_or(1, char::len_utf8)
        });
        out.push(&rest[start..]);
        rest = rest[..start].trim_end_matches(is_py_space);
    }
    out.reverse();
    out
}

fn generator(v: Jv) -> R<Jv> {
    let items: Vec<Jv> = v.try_iter()?.collect();
    Ok(Jv::from_object(PyIter {
        _held: held(std::mem::size_of_val(items.as_slice()))?,
        items: Mutex::new(Some(items)),
    }))
}

/// Jinja2's `select`, `reject` and `map` yield nothing for a false value such as `none`.
fn falsy_is_empty(v: Jv, f: impl FnOnce(Jv) -> R<Jv>) -> R<Jv> {
    generator(if v.is_true() {
        f(v)?
    } else {
        Jv::from(Vec::<Jv>::new())
    })
}

fn select(s: &mut State, v: Jv, test: Option<Cow<'_, str>>, a: Rest<ValueOrKwargs>) -> R<Jv> {
    falsy_is_empty(v, |v| {
        minijinja::filters::select(s, v, test, a).map(Jv::from)
    })
}

fn reject(s: &mut State, v: Jv, test: Option<Cow<'_, str>>, a: Rest<ValueOrKwargs>) -> R<Jv> {
    falsy_is_empty(v, |v| {
        minijinja::filters::reject(s, v, test, a).map(Jv::from)
    })
}

fn selectattr(
    s: &mut State,
    v: Jv,
    attr: Cow<'_, str>,
    test: Option<Cow<'_, str>>,
    a: Rest<ValueOrKwargs>,
) -> R<Jv> {
    falsy_is_empty(v, |v| {
        minijinja::filters::selectattr(s, v, attr, test, a).map(Jv::from)
    })
}

fn rejectattr(
    s: &mut State,
    v: Jv,
    attr: Cow<'_, str>,
    test: Option<Cow<'_, str>>,
    a: Rest<ValueOrKwargs>,
) -> R<Jv> {
    falsy_is_empty(v, |v| {
        minijinja::filters::rejectattr(s, v, attr, test, a).map(Jv::from)
    })
}

fn map(s: &mut State, v: Jv, a: Rest<ValueOrKwargs>) -> R<Jv> {
    // the engine drops the keyword arguments of the filter it maps.
    let kwargs = a.last().and_then(|k| Kwargs::try_from((**k).clone()).ok());
    if kwargs.is_some_and(|k| k.args().next().is_some() && !k.has("attribute")) {
        return Err(unsupported("keyword arguments for a mapped filter"));
    }
    falsy_is_empty(v, |v| minijinja::filters::map(s, v, a).map(Jv::from))
}

fn unique(s: &State, v: Jv, kwargs: Kwargs) -> R<Jv> {
    generator(minijinja::filters::unique(s, v, attr_kwargs(kwargs)?)?)
}

fn batch(s: &State, v: Jv, count: usize, fill: Option<Jv>) -> R<Jv> {
    generator(minijinja::filters::batch(s, v, count, fill)?)
}

fn slice(s: &State, v: Jv, count: usize, fill: Option<Jv>) -> R<Jv> {
    generator(minijinja::filters::slice(s, v, count, fill)?)
}

fn items(v: Jv) -> R<Jv> {
    generator(minijinja::filters::items(&v)?)
}

/// An `attribute` argument as the engine's filters take it. Jinja2's `make_attrgetter` takes an
/// index as well as a dotted path, and `0` reads what `'0'` does.
fn attr_path(v: Jv) -> R<Jv> {
    match v.kind() {
        ValueKind::String | ValueKind::None => Ok(v),
        ValueKind::Number if v.is_integer() && u64::try_from(v.clone()).is_ok() => {
            Ok(Jv::from(v.to_string()))
        }
        _ => Err(unsupported("an attribute that is not a name or an index")),
    }
}

fn attr_kwargs(kwargs: Kwargs) -> R<Kwargs> {
    let pair = |k: &str| -> R<(String, Jv)> {
        let v: Jv = kwargs.get(k)?;
        Ok((
            k.to_string(),
            if k == "attribute" { attr_path(v)? } else { v },
        ))
    };
    kwargs.args().map(pair).collect()
}

fn sum(s: &State, v: Jv, attribute: Option<Jv>, start: Option<Jv>, kwargs: Kwargs) -> R<Jv> {
    let attribute = attribute.map(attr_path).transpose()?;
    let attribute = attribute.as_ref().and_then(Jv::as_str);
    minijinja::filters::sum(s, v, attribute, start, attr_kwargs(kwargs)?)
}

fn groupby(s: &State, v: Jv, attribute: Option<Jv>, kwargs: Kwargs) -> R<Jv> {
    let attribute = attribute.map(attr_path).transpose()?;
    let attribute = attribute.as_ref().and_then(Jv::as_str);
    minijinja::filters::groupby_fueled(s, v, attribute, attr_kwargs(kwargs)?)
}

/// Jinja2 reverses strings in place and anything else lazily.
fn reverse(v: Jv) -> R<Jv> {
    let reversed = minijinja::filters::reverse(&v)?;
    if v.kind() == ValueKind::String {
        return Ok(reversed);
    }
    generator(reversed)
}

/// Python `range`, as the sandbox limits it.
fn range(a: i64, b: Option<i64>, step: Option<i64>) -> R<Jv> {
    let (start, stop) = match b {
        Some(b) => (a, b),
        None => (0, a),
    };
    let step = step.unwrap_or(1);
    if step == 0 {
        return Err(type_error("range() arg 3 must not be zero"));
    }
    let (lo, hi, by) = if step > 0 {
        (i128::from(start), i128::from(stop), i128::from(step))
    } else {
        (i128::from(stop), i128::from(start), -i128::from(step))
    };
    let len = if hi > lo { (hi - lo - 1) / by + 1 } else { 0 };
    if len > MAX_RANGE {
        return Err(type_error(
            "range too big: the sandbox allows at most 100000 items",
        ));
    }
    Ok(Jv::from_object(Range {
        start,
        stop,
        step,
        len: len as usize,
    }))
}

#[derive(Debug)]
struct Range {
    start: i64,
    stop: i64,
    step: i64,
    len: usize,
}

impl fmt::Display for Range {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.step {
            1 => write!(f, "range({}, {})", self.start, self.stop),
            s => write!(f, "range({}, {}, {s})", self.start, self.stop),
        }
    }
}

impl Object for Range {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Seq
    }

    fn get_value(self: &Arc<Self>, key: &Jv) -> Option<Jv> {
        let len = i64::try_from(self.len).ok()?;
        // minijinja has already turned a negative index into a positive one.
        let i = key.as_i64()?;
        (0..len)
            .contains(&i)
            .then(|| Jv::from(self.start + i * self.step))
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Seq(self.len)
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

/// `dict_items`, `dict_keys` or `dict_values`.
#[derive(Debug)]
struct DictView {
    name: &'static str,
    items: Vec<Jv>,
    _held: Held,
}

impl DictView {
    fn py_repr(&self, out: &mut String, depth: usize) -> R<()> {
        out.push_str(self.name);
        py_repr_items(out, self.items.iter().cloned(), "([", "])", depth)
    }
}

impl Object for DictView {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Iterable
    }

    /// Python cannot index these; minijinja would iterate to the index instead.
    fn get_value(self: &Arc<Self>, _: &Jv) -> Option<Jv> {
        Some(Jv::UNDEFINED)
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        Enumerator::Values(self.items.clone())
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if PROBING.get() {
            return write!(f, "<{}>", self.name);
        }
        let mut s = String::new();
        match self.py_repr(&mut s, 0) {
            Ok(()) => f.write_str(&s),
            Err(_) => write!(f, "<{} object>", self.name),
        }
    }
}

/// A generator: iterates once, has no length and is always true.
#[derive(Debug)]
struct PyIter {
    items: Mutex<Option<Vec<Jv>>>,
    _held: Held,
}

impl Object for PyIter {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Iterable
    }

    /// Python cannot index these; minijinja would iterate to the index instead.
    fn get_value(self: &Arc<Self>, _: &Jv) -> Option<Jv> {
        Some(Jv::UNDEFINED)
    }

    fn enumerate(self: &Arc<Self>) -> Enumerator {
        let items = self.items.lock().map(|mut g| g.take()).unwrap_or_default();
        Enumerator::Values(items.unwrap_or_default())
    }

    fn enumerator_len(self: &Arc<Self>) -> Option<usize> {
        None
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<generator object>")
    }
}

/// Jinja2's `cycler(*items)`.
#[derive(Debug)]
struct Cycler {
    items: Vec<Jv>,
    pos: Mutex<usize>,
    _held: Held,
}

impl Object for Cycler {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Plain
    }

    fn get_value(self: &Arc<Self>, key: &Jv) -> Option<Jv> {
        let pos = *self.pos.lock().ok()?;
        (key.as_str() == Some("current")).then(|| self.items[pos].clone())
    }

    fn call_method(self: &Arc<Self>, _: &mut State, method: &str, args: &[Jv]) -> R<Jv> {
        if !args.is_empty() {
            return Err(Error::from(ErrorKind::TooManyArguments));
        }
        let mut pos = self
            .pos
            .lock()
            .map_err(|_| type_error("cycler lock poisoned"))?;
        match method {
            "next" => {
                let item = self.items[*pos].clone();
                *pos = (*pos + 1) % self.items.len();
                Ok(item)
            }
            "reset" => {
                *pos = 0;
                Ok(Jv::from(()))
            }
            _ => Err(Error::from(ErrorKind::UnknownMethod)),
        }
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<jinja2.utils.Cycler object>")
    }
}

/// Jinja2's `joiner(sep=', ')`: empty on the first call, `sep` after.
#[derive(Debug)]
struct Joiner {
    sep: String,
    used: AtomicBool,
    _held: Held,
}

impl Object for Joiner {
    fn repr(self: &Arc<Self>) -> ObjectRepr {
        ObjectRepr::Plain
    }

    fn call(self: &Arc<Self>, _: &mut State, args: &[Jv]) -> R<Jv> {
        if !args.is_empty() {
            return Err(Error::from(ErrorKind::TooManyArguments));
        }
        Ok(Jv::from(if self.used.swap(true, Ordering::Relaxed) {
            self.sep.as_str()
        } else {
            ""
        }))
    }

    fn render(self: &Arc<Self>, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("<jinja2.utils.Joiner object>")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// While one object is probed, its `Debug` may probe another; dict views still skip printing
    /// themselves for the rest of the outer probe.
    #[test]
    fn a_probe_inside_a_probe_leaves_the_outer_one_running() {
        struct Nosy {
            view: Jv,
            seen: Mutex<String>,
        }
        impl fmt::Debug for Nosy {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                engine_kind(&self.view);
                *self.seen.lock().unwrap() = self.view.to_string();
                f.write_str("Nosy")
            }
        }
        impl Object for Nosy {}
        let view = Jv::from_object(DictView {
            name: "dict_items",
            items: vec![Jv::from(1)],
            _held: Held::new(0),
        });
        assert_eq!(view.to_string(), "dict_items([1])");
        let nosy = Arc::new(Nosy {
            view,
            seen: Mutex::new(String::new()),
        });
        engine_kind(&Jv::from_dyn_object(nosy.clone()));
        assert_eq!(*nosy.seen.lock().unwrap(), "<dict_items>");
        assert_eq!(nosy.view.to_string(), "dict_items([1])");
    }

    /// Printing, `tojson` and `join` stop once the string they build passes the size limit.
    #[test]
    fn builders_stop_at_the_size_limit() {
        use minijinja::patch::{MAX_SIZE, PRINT_COST};
        let full = || "x".repeat((MAX_SIZE / PRINT_COST) as usize + 1);
        let too_large = |r: R<()>| r.is_err_and(|e| e.to_string().contains("too large"));
        let list = Jv::from(vec![Jv::from(1)]);
        let map = Jv::from(std::collections::BTreeMap::from([("k", 1)]));
        assert_eq!(map.kind(), ValueKind::Map);
        let opts = JsonOpts {
            ensure_ascii: false,
            indent: None,
            item_sep: ", ".into(),
            key_sep: ": ".into(),
            sort_keys: false,
        };
        assert!(too_large(py_repr(&mut full(), &list, 0)), "repr list");
        assert!(too_large(py_repr(&mut full(), &map, 0)), "repr map");
        assert!(
            too_large(json_dump(&mut full(), &list, &opts, 0)),
            "json list"
        );
        assert!(
            too_large(json_dump(&mut full(), &map, &opts, 0)),
            "json map"
        );
        let items = Jv::from(vec![Jv::from(full()), Jv::from("y")]);
        let kwargs = Kwargs::from_iter(std::iter::empty::<(&str, Jv)>());
        assert!(
            too_large(join(None, items, None, None, kwargs).map(drop)),
            "join"
        );
        assert!(minijinja::patch::take_too_large());
    }

    /// Everything a template can build or keep counts toward the memory limit while it is
    /// kept: each line is one kind of value and the least it must add to what `held()` reads.
    #[test]
    fn what_a_template_keeps_is_counted() {
        let mut env = environment();
        // output is counted by the work limit's tracker.
        env.set_fuel(Some(u64::MAX / 2));
        env.add_function("held", |_: Kwargs| minijinja::patch::allocated());
        let keys: std::collections::BTreeMap<String, u32> =
            (0..1000).map(|i| (format!("key{i}"), i)).collect();
        let counted = |src: &str| -> u64 {
            let out = env
                .render_str(src, minijinja::context! { d => &keys })
                .unwrap();
            let digits = out.trim_start_matches(|c: char| !c.is_ascii_digit());
            digits.parse().unwrap()
        };
        let s = "{% set s = 'x' * 1000000 %}";
        let l = "{% set l = [1] * 100000 %}";
        let each = |body: &str| format!("{{% for i in range(1000) %}}{body}{{% endfor %}}");
        let cases = [
            ("string", s.to_string(), String::new(), 1_000_000),
            ("list", l.to_string(), String::new(), 2_400_000),
            (
                "output",
                format!("{s}{{{{ s }}}}"),
                s.to_string(),
                1_000_000,
            ),
            (
                "captured block",
                format!("{s}{{% set c %}}{{{{ s }}}}{{% endset %}}"),
                s.to_string(),
                2_000_000,
            ),
            (
                "dict",
                "{% set x = dict(a=1, b=2, c=3, d=4) %}".to_string(),
                "{% set x = dict() %}".to_string(),
                384,
            ),
            (
                "loop",
                "{% for j in [1] %}{{ held() }}{% endfor %}".to_string(),
                "{% set j = [1] %}".to_string(),
                128,
            ),
            // a macro that defines one reading its argument makes a closure on every call.
            (
                "closure",
                "{% macro o(x) %}{% macro m() %}{{ x }}{% endmacro %}{% endmacro %}".to_string()
                    + &each("{{ o(i) }}"),
                "{% macro o(x) %}{% macro m() %}{% endmacro %}{% endmacro %}".to_string()
                    + &each("{{ o(i) }}"),
                512_000,
            ),
            (
                "safe string",
                format!("{s}{{% set t = s | safe %}}"),
                s.to_string(),
                1_000_000,
            ),
            (
                "namespace attribute",
                "{% set ns = namespace() %}{% set ns.key = 1 %}".to_string(),
                "{% set ns = namespace() %}{% set key = 1 %}".to_string(),
                64,
            ),
            (
                "joiner",
                format!("{s}{{% set j = joiner(s) %}}"),
                s.to_string(),
                1_000_000,
            ),
            (
                "cycler",
                format!("{l}{{% set c = cycler(*l) %}}"),
                l.to_string(),
                2_400_000,
            ),
            (
                "dict view",
                "{% set v = d.keys() %}".to_string(),
                "{% set v = d %}".to_string(),
                24_000,
            ),
            (
                "group",
                "{% set l = [[1]] * 100000 %}{% set g = l | groupby(0) %}".to_string(),
                "{% set l = [[1]] * 100000 %}".to_string(),
                2_400_000,
            ),
            (
                "generator",
                format!("{l}{{% set g = l | select %}}"),
                l.to_string(),
                2_400_000,
            ),
        ];
        let at_end = |src: &str| {
            if src.contains("held()") {
                counted(src)
            } else {
                counted(&format!("{src}{{{{ held() }}}}"))
            }
        };
        for (what, more, less, least) in cases {
            let got = at_end(&more).saturating_sub(at_end(&less));
            assert!(got >= least, "{what}: counted {got}, want at least {least}");
        }
        let got = counted("{{ held(a=1, b=2, c=3, d=4) }}").saturating_sub(counted("{{ held() }}"));
        assert!(got >= 384, "keyword arguments: counted {got}");
        let view = "{% for k in d.keys() %}{% if loop.first %}{{ held() }}{% endif %}{% endfor %}";
        let got = counted(view).saturating_sub(counted("{% set v = d.keys() %}{{ held() }}"));
        assert!(got >= 23_000, "dict view being iterated: counted {got}");
    }

    /// A value stops counting when the template lets go of it: after a render, whether it
    /// ends or fails (here also when the limit is reached midway), the count is where it was.
    /// More would refuse templates that fit; less would let one hold more than the limit.
    #[test]
    fn a_render_gives_back_what_it_counted() {
        let mut env = environment();
        env.set_fuel(Some(u64::MAX / 2));
        let long = "x".repeat(100);
        let messages: Vec<_> = (0..50)
            .map(|i| minijinja::context! { role => "user", content => format!("{long}{i}") })
            .collect();
        let templates = [
            "{% set ns = namespace(s='', h=[]) %}{% for m in messages %}\
             {% set ns.s = ns.s + '<|' + m.role + '|>' + m.content + '\n' %}\
             {% set ns.h = ns.h + [m] %}{% endfor %}{{ ns.s }}{{ ns.h | length }}",
            "{% for m in messages[1:] %}{{ m.content[:120] ~ loop.index }}{% endfor %}",
            "{% for c in messages[0].content + 'tail' * 20 %}{{ c | upper }}{% endfor %}",
            "{% for k, v in messages[0].items() %}{{ k }}{{ v }}{% endfor %}\
             {% for k in messages[0] | items | list + [1] %}{{ k }}{% endfor %}",
            "{% for k in dict(a='b' * 100, c=messages) %}{{ k }}{% endfor %}",
            "{% macro show(m, pre='<' * 50) %}{{ pre ~ m.content }}{% endmacro %}\
             {% for m in messages %}{{ show(m) }}{{ show(m, pre=m.role * 30) }}{% endfor %}",
            "{% set ns = namespace(l=[]) %}{% for m in messages %}{% set ns.l = ns.l + [loop] %}\
             {% endfor %}{{ ns.l | length }}",
            "{% set ns = namespace() %}{% for m in messages %}{% set ns.kept = loop %}{% endfor %}\
             {% set j = joiner('-' * 100) %}{% set c = cycler(*messages) %}{{ j() }}{{ c.next() }}",
            "{% set g = messages | map(attribute='content') %}{% set v = messages[0].keys() %}\
             {{ g | list | length }}{% for k in v %}{{ k }}{% endfor %}{{ g | list }}",
            "{% set ns = namespace(a=messages) %}{% for k in ns %}{{ k * 40 }}{% endfor %}",
            "{% set t = (messages[0].content * 2) | safe %}{{ t ~ t }}{{ t | tojson }}\
             {{ messages | tojson(indent=2) | length }}{{ t.split('x') | length }}",
            "{% set parts = (messages[0].content * 3).split('0') %}{{ '--' * 60 ~ parts | join }}\
             {{ (messages[0].content * 2).replace('x', 'yy').upper().strip('Y') }}",
            "{% for m in messages %}{% for x in [m, m] + [loop.index] %}{{ x }}{% endfor %}\
             {% endfor %}",
            "{% macro o(x) %}{% macro m() %}{{ x }}{% endmacro %}{{ m() }}{% endmacro %}\
             {% for m in messages %}{{ o(m.content) }}{% endfor %}",
            "{% set s = 'y' * 5000 %}{{ raise_exception(s) }}",
            "{% set ns = namespace(l=[]) %}{% for i in range(200) %}\
             {% set ns.l = ns.l + ['x' * 10000000] %}{% endfor %}",
            "{% set d = {'k' * 100: [1, 2, 3], 'j': messages} %}{{ d | dictsort | length }}\
             {{ d.items() | list }}{{ d | items | map('first') | join(',') }}",
            "{{ messages | map(attribute='content') | map('upper') | select | list | sort }}\
             {{ messages | groupby('role') | length }}{{ messages | batch(7) | list | length }}\
             {% set l = (messages | groupby('role'))[0].list %}{{ l | length }}",
            "{% macro m(a, b=none) %}{{ a ~ b }}{% endmacro %}{% for x in messages %}\
             {{ m(x.content, b=x.role) }}{{ x | tojson(indent=2) | length }}\
             {{ '{:>40}'.format(x.role) }}{{ x.content | indent(4) | length }}{% endfor %}",
            "{% macro m() %}{{ caller(messages[0].content * 2) }}{% endmacro %}\
             {% call(t) m() %}{{ t | trim }}{% endcall %}{% for x in messages %}\
             {{ loop.cycle('a' * 50, 'b' * 50) }}{{ loop.previtem is defined }}{% endfor %}",
            "{% set ns = namespace() %}{% set ns.k = 'v' %}{% set keys = ns | list %}\
             {% set ns = none %}{{ keys }}{% for c in 'abc' * 40 %}{{ c }}{% endfor %}",
            "{% for x in [messages] recursive %}{% if x is mapping %}{{ x.content[:5] }}\
             {% else %}{{ loop(x) }}{% endif %}{% endfor %}",
            "{% set t = ('<' * 30) | safe %}{{ t + '>' * 30 }}{{ t[1:] + 'x' }}{{ (t * 2) | length }}\
             {{ ['<' * 30 | safe] }}{{ (messages | first).content.split('1') }}",
        ];
        // a count far below the limit, and one just under it, which fails most of these renders
        // partway through.
        let mut stopped = [0, 0];
        for (i, base) in [1 << 20, minijinja::patch::MAX_ALLOC - 2048]
            .into_iter()
            .enumerate()
        {
            let base = Held::new(base.saturating_sub(minijinja::patch::allocated()));
            let before = minijinja::patch::allocated();
            for src in templates {
                let out = env.render_str(src, minijinja::context! { messages => &messages });
                if out.is_err_and(|e| e.to_string().contains("memory limit")) {
                    stopped[i] += 1;
                }
                assert_eq!(minijinja::patch::allocated(), before, "{src}");
            }
            drop(base);
        }
        assert_eq!(stopped[0], 1);
        assert!(stopped[1] > templates.len() / 2, "{stopped:?}");
    }

    /// `join` and `str.join` charge each item as work, even one that adds nothing: a million
    /// one-character items cost more than the half million units allowed here.
    #[test]
    fn joining_charges_each_item() {
        let mut env = environment();
        env.set_fuel(Some(500_000));
        let ctx = || minijinja::context! { s => " ".repeat(1_000_000) };
        for src in ["{{ s | join | length }}", "{{ ''.join(s) | length }}"] {
            let err = env.render_str(src, ctx()).unwrap_err();
            assert_eq!(err.kind(), ErrorKind::OutOfFuel, "{src}");
        }
        assert_eq!(
            env.render_str("{{ s | length }}", ctx()).unwrap(),
            "1000000"
        );
    }

    /// The count is checked as the template runs, not only when it ends, and it is the bytes
    /// kept at one time: 2 GB of strings, or of lists, stop when all are kept and render when
    /// each replaces the last.
    #[test]
    fn the_memory_limit_stops_a_render_that_keeps_too_much() {
        let mut env = environment();
        env.set_fuel(Some(u64::MAX / 2));
        let detail = |make: &str, keep: &str| {
            let src = format!(
                "{{% set ns = namespace(l=[]) %}}{{% for i in range(200) %}}\
                 {{% set x = {make} %}}{keep}{{% endfor %}}\
                 {{{{ raise_exception('reached the end') }}}}"
            );
            env.render_str(&src, ()).unwrap_err().to_string()
        };
        // 10 MB of text, or a list of 500,000 slots.
        for make in ["'x' * 10000000", "[none] * 500000"] {
            let kept = detail(make, "{% set ns.l = ns.l + [x] %}");
            assert!(kept.contains("memory limit"), "{make}: {kept}");
            let replaced = detail(make, "");
            assert!(replaced.contains("reached the end"), "{make}: {replaced}");
        }
    }
}
