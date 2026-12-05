use std::fmt::Write as _;
use std::path::Path;
use std::sync::LazyLock;

use fancy_regex::Regex;
use minijinja::syntax::SyntaxConfig;
use minijinja::value::{Kwargs, ValueKind};
use minijinja::{Environment, Error, ErrorKind, Value as Jv};
use serde_json::{Map, Value};

use crate::tokenizer::{read_json, special_tokens};
use crate::{Result, TurbonnxError};

/// One chat message as HF sees it: `role`, `content` and any other fields the template reads
/// (`tool_calls`, `reasoning_content`, `name`, ...), in insertion order.
#[derive(Debug, Clone, PartialEq)]
pub struct Message(pub Map<String, Value>);

impl Message {
    pub fn new(role: &str, content: &str) -> Message {
        let mut m = Map::new();
        m.insert("role".into(), role.into());
        m.insert("content".into(), content.into());
        Message(m)
    }
}

/// A model's chat template, rendered the way `transformers` `apply_chat_template(tokenize=False)` does.
pub struct ChatTemplate {
    env: Environment<'static>,
    specials: Map<String, Value>,
    has_tool_use: bool,
}

const DEFAULT: &str = "default";
const TOOL_USE: &str = "tool_use";

impl ChatTemplate {
    /// Uses `chat_template.jinja`, otherwise `tokenizer_config.json`'s `chat_template`
    /// (a string, or a list of named templates).
    pub fn from_dir(dir: &Path) -> Result<ChatTemplate> {
        let config = read_json(&dir.join("tokenizer_config.json"))?.unwrap_or_default();
        let file = dir.join("chat_template.jinja");
        let mut sources = Vec::new();
        if file.is_file() {
            sources.push((DEFAULT.to_string(), std::fs::read_to_string(&file)?));
        } else {
            match config.get("chat_template") {
                Some(Value::String(s)) => sources.push((DEFAULT.to_string(), s.clone())),
                Some(Value::Array(named)) => {
                    for t in named {
                        if let (Some(name), Some(src)) = (
                            t.get("name").and_then(Value::as_str),
                            t.get("template").and_then(Value::as_str),
                        ) {
                            sources.push((name.to_string(), src.to_string()));
                        }
                    }
                }
                _ => {}
            }
        }
        if !sources.iter().any(|(n, _)| n == DEFAULT) {
            return Err(TurbonnxError::Model(format!(
                "no default chat template in {}",
                dir.display()
            )));
        }
        let mut env = environment();
        set_clock(&mut env, None);
        let has_tool_use = sources.iter().any(|(n, _)| n == TOOL_USE);
        for (name, src) in sources {
            env.add_template_owned(name, src).map_err(template_error)?;
        }
        Ok(ChatTemplate {
            env,
            specials: special_tokens(dir, &config)?,
            has_tool_use,
        })
    }

    /// Pins what `strftime_now` sees (a naive local time, like Python's `datetime.now()`).
    pub fn with_now(mut self, now: jiff::civil::DateTime) -> ChatTemplate {
        set_clock(&mut self.env, Some(now));
        self
    }

    pub fn render(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
        tools: Option<&Value>,
    ) -> Result<String> {
        let mut ctx = self.specials.clone();
        ctx.insert(
            "messages".into(),
            Value::Array(messages.iter().map(normalize).collect()),
        );
        ctx.insert("tools".into(), tools.cloned().unwrap_or(Value::Null));
        ctx.insert("documents".into(), Value::Null);
        ctx.insert("add_generation_prompt".into(), add_generation_prompt.into());
        let name = if tools.is_some() && self.has_tool_use {
            TOOL_USE
        } else {
            DEFAULT
        };
        self.env
            .get_template(name)
            .and_then(|t| t.render(Jv::from(minijinja::value::Serde(&ctx))))
            .map_err(template_error)
    }
}

/// Drops null fields and copies reasoning under `thinking` and `reasoning_content`, as
/// `transformers` does before rendering.
fn normalize(m: &Message) -> Value {
    let fields: Map<String, Value> =
        m.0.iter()
            .filter(|(_, v)| !v.is_null())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
    let reasoning = ["reasoning_content", "thinking", "reasoning"]
        .iter()
        .find_map(|k| fields.get(*k))
        .cloned();
    let Some(reasoning) = reasoning else {
        return Value::Object(fields);
    };
    let mut out = Map::new();
    out.insert("thinking".into(), reasoning.clone());
    out.extend(fields);
    out.insert("reasoning_content".into(), reasoning);
    Value::Object(out)
}

fn template_error(e: Error) -> TurbonnxError {
    match e.kind() {
        ErrorKind::SyntaxError
        | ErrorKind::UnknownFilter
        | ErrorKind::UnknownTest
        | ErrorKind::UnknownFunction
        | ErrorKind::UnknownMethod => TurbonnxError::Unsupported(format!(
            "unsupported: chat template feature in config ({e})"
        )),
        _ => TurbonnxError::Model(format!("chat template: {e}")),
    }
}

/// Jinja settings and helpers matching `transformers`' sandboxed environment.
fn environment() -> Environment<'static> {
    let mut env = Environment::new();
    let syntax = SyntaxConfig::builder()
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build();
    env.set_syntax(syntax.expect("static syntax config is valid"));
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.set_formatter(|out, _, v| {
        let mut s = String::new();
        py_str(&mut s, v);
        out.write_str(&s).map_err(Error::from)
    });
    env.add_filter("string", |v: Jv| {
        let mut s = String::new();
        py_str(&mut s, &v);
        s
    });
    env.add_filter("tojson", tojson);
    // Jinja2: strings, lists, dicts and undefined are sequences and iterables; none is neither.
    let pyseq = |v: Jv| {
        matches!(
            v.kind(),
            ValueKind::String | ValueKind::Seq | ValueKind::Map | ValueKind::Undefined
        )
    };
    env.add_test("sequence", pyseq);
    env.add_test("iterable", move |v: Jv| {
        pyseq(v.clone()) || v.kind() == ValueKind::Iterable
    });
    env.add_function(
        "raise_exception",
        |msg: String| -> std::result::Result<Jv, Error> {
            Err(Error::new(ErrorKind::InvalidOperation, msg))
        },
    );
    env
}

fn set_clock(env: &mut Environment<'static>, fixed: Option<jiff::civil::DateTime>) {
    env.add_function(
        "strftime_now",
        move |format: String| -> std::result::Result<String, Error> {
            let now = fixed.unwrap_or_else(|| jiff::ZonedDateTime::now().datetime());
            jiff::fmt::strtime::format(format.as_str(), now)
                .map_err(|e| Error::new(ErrorKind::InvalidOperation, format!("strftime_now: {e}")))
        },
    );
}

/// Python `str(value)`.
fn py_str(out: &mut String, v: &Jv) {
    match v.kind() {
        ValueKind::Undefined => {}
        ValueKind::String => out.push_str(v.as_str().unwrap_or_default()),
        _ => py_repr(out, v),
    }
}

/// Python `repr(value)` for the JSON-like values templates see.
fn py_repr(out: &mut String, v: &Jv) {
    match v.kind() {
        ValueKind::None | ValueKind::Undefined => out.push_str("None"),
        ValueKind::Bool => out.push_str(if v.is_true() { "True" } else { "False" }),
        ValueKind::Number if !v.is_integer() => {
            py_float(out, f64::try_from(v.clone()).unwrap_or(f64::NAN))
        }
        ValueKind::String => py_str_repr(out, v.as_str().unwrap_or_default()),
        ValueKind::Seq => {
            out.push('[');
            for (i, item) in v.try_iter().into_iter().flatten().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_repr(out, &item);
            }
            out.push(']');
        }
        ValueKind::Map => {
            out.push('{');
            for (i, key) in v.try_iter().into_iter().flatten().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                py_repr(out, &key);
                out.push_str(": ");
                py_repr(out, &v.get_item(&key).unwrap_or_default());
            }
            out.push('}');
        }
        _ => {
            let _ = write!(out, "{v}");
        }
    }
}

/// Characters Python's `str.isprintable()` rejects (other than space), which `repr` escapes.
static NON_PRINTABLE: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"[\p{C}\p{Z}]").expect("static regex is valid"));

fn py_str_repr(out: &mut String, s: &str) {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    out.push(quote);
    let mut buf = [0u8; 4];
    for c in s.chars() {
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
fn tojson(v: Jv, kwargs: Kwargs) -> std::result::Result<Jv, Error> {
    let ensure_ascii: Option<bool> = kwargs.get("ensure_ascii")?;
    let indent: Option<usize> = kwargs.get("indent")?;
    let separators: Option<Vec<String>> = kwargs.get("separators")?;
    let sort_keys: Option<bool> = kwargs.get("sort_keys")?;
    kwargs.assert_all_used()?;
    let (item_sep, key_sep) = match separators.as_deref() {
        Some([item, key]) => (item.clone(), key.clone()),
        Some(_) => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                "tojson separators must be a pair",
            ));
        }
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

fn json_dump(
    out: &mut String,
    v: &Jv,
    o: &JsonOpts,
    depth: usize,
) -> std::result::Result<(), Error> {
    let newline = |out: &mut String, depth: usize| {
        if let Some(n) = o.indent {
            out.push('\n');
            out.push_str(&" ".repeat(n * depth));
        }
    };
    match v.kind() {
        ValueKind::None => out.push_str("null"),
        ValueKind::Bool => out.push_str(if v.is_true() { "true" } else { "false" }),
        ValueKind::Number if v.is_integer() => {
            let _ = write!(out, "{v}");
        }
        ValueKind::Number => {
            let f = f64::try_from(v.clone())?;
            match f {
                f if f.is_nan() => out.push_str("NaN"),
                f if f.is_infinite() => {
                    out.push_str(if f > 0.0 { "Infinity" } else { "-Infinity" })
                }
                f => py_float(out, f),
            }
        }
        ValueKind::String => json_str(out, v.as_str().unwrap_or_default(), o.ensure_ascii),
        ValueKind::Seq | ValueKind::Iterable => {
            let items: Vec<Jv> = v.try_iter()?.collect();
            if items.is_empty() {
                out.push_str("[]");
                return Ok(());
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(&o.item_sep);
                }
                newline(out, depth + 1);
                json_dump(out, item, o, depth + 1)?;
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
                keys.sort();
            }
            out.push('{');
            for (i, key) in keys.iter().enumerate() {
                if i > 0 {
                    out.push_str(&o.item_sep);
                }
                newline(out, depth + 1);
                let mut k = String::new();
                py_str(&mut k, key);
                json_str(out, &k, o.ensure_ascii);
                out.push_str(&o.key_sep);
                json_dump(out, &v.get_item(key)?, o, depth + 1)?;
            }
            newline(out, depth);
            out.push('}');
        }
        _ => {
            return Err(Error::new(
                ErrorKind::InvalidOperation,
                format!("tojson: {} is not JSON serializable", v.kind()),
            ));
        }
    }
    Ok(())
}

fn json_str(out: &mut String, s: &str, ensure_ascii: bool) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 || (ensure_ascii && !c.is_ascii()) => {
                let mut units = [0u16; 2];
                for u in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{u:04x}");
                }
            }
            c => out.push(c),
        }
    }
    out.push('"');
}
