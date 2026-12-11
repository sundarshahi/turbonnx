//! Chat templates rendered the way `transformers` `apply_chat_template(tokenize=False)` does.
//!
//! Output matches HF byte for byte, or rendering fails with `Unsupported` where HF's output
//! cannot be reproduced (missing filters and tests, `%` string formatting, printing functions,
//! generators, cyclers and joiners, platform-specific `strftime_now` directives, the `e` and
//! `escape` filters, whose markup escapes what is joined to it).
//!
//! Every error from the engine, when a template loads or renders, is `Unsupported`: HF may
//! render where the engine fails (Jinja2 runs `map` and `select` lazily, accepts extra macro
//! arguments, and so on), and nothing here can tell. The one `Model` error from a template is
//! the one it raises itself through `raise_exception`.
//!
//! The filters, tests and functions a template can name are Jinja2's and HF's. The engine's own
//! (`split`, `lines`, `bool`, `chain`, `zip`, `is startingwith`, `is endingwith`, `is int`,
//! `is safe`, `debug()`) are removed, and a template that names an unknown filter or test fails
//! to load where Jinja2 fails to compile it: anywhere but directly inside an `if`.
//!
//! Syntax HF refuses or renders differently fails when the template loads, even in a branch
//! that never runs: the `do`, `include`, `import`, `from`, `extends` and `autoescape` tags
//! (HF has no `do` tag and no loader, and nothing here escapes), `self`, `varargs` and `kwargs`
//! inside a macro, and a macro argument named `caller`. A macro's `arguments`, `catch_kwargs`,
//! `catch_varargs` and `explicit_caller` fail when run.
//!
//! A loop object and a macro answer what Jinja2's do (`loop.index`, `loop.last`, `m.name`,
//! `caller()`, `loop is iterable`, equality by identity), and `{{ m }}`, `m | string` and a
//! list or dict holding a macro print `<Macro 'm'>`. Anything else that would print or iterate
//! one is `Unsupported`: Jinja2 prints `<LoopContext 1/2>` and iterates a loop as the items
//! still to come, and Python refuses a macro where it wants a string. So `loop ~ ''`,
//! `loop | list`, `1 in loop`, `m ~ ''` and `m | lower` fail where HF renders. So does a list
//! plus a generator (`[1] + (x | select)`), where Python raises `TypeError`, and `sort`, `min`,
//! `max`, `groupby` or `dictsort` ordering macros, cyclers, joiners, loops or namespaces, which
//! Python cannot order. A namespace equals only itself.
//!
//! A safe string (`x | safe`) is Jinja2's `Markup`: `+` HTML-escapes the other side, and an
//! item, slice or repeat of one stays safe; `~`, macros, captured blocks, `join`, `replace`
//! and `tojson` give plain strings. Its methods (which escape their arguments and return
//! `Markup`) and the filters that would keep it `Markup` (all but `count`, `default`, `float`,
//! `int`, `join`, `length`, `list`, `replace`, `safe`, `string` and `tojson`) are
//! `Unsupported`, as is a joiner of a safe string.
//!
//! Untrusted templates cannot crash the process, in debug or release, whatever the caller's
//! stack, and with `panic = "abort"`: parsing and rendering run on a thread with their own
//! stack, and every engine path that recurses is bounded. Past a bound rendering fails with
//! `Unsupported`:
//! - printing, comparing, hashing or serialising a value nested more than
//!   `minijinja::patch::MAX_VALUE_DEPTH` (10,000) levels; Python 3.13 fails past about 9,995.
//!   Nested namespaces print to about 1,000 levels, as in Python;
//! - lazy iterables reading from one another more than that many levels deep. `x * n` builds
//!   a list, as in Python, so this bounds what the engine or its host still builds lazily;
//! - a namespace that would hold itself; one that holds itself through a loop or cycler stored
//!   in it is emptied when the render ends, so nothing a render makes outlives it;
//! - a single value, or all output written (captured output included), past
//!   `minijinja::patch::MAX_SIZE` (256 MiB of text, 8M list items); HF renders such sizes
//!   given the memory, far beyond any real prompt;
//! - a list or dict past 16 MiB as text, however it is printed: `{{ v }}`, `string`, `tojson`,
//!   `join`, `~`, `format`, and filters that take a string, such as `trim`. HF prints these
//!   too;
//! - macro calls nested more than 195 deep (Python: 198);
//! - expressions chained (`a + b + ...`, `x|f|g`, `x.a.b`) more than 1,000 deep, or nested
//!   (parentheses, `not not`) more than 150 deep; Python fails on some of these sooner;
//! - more than `minijinja::patch::MAX_ALLOC` (1 GiB) held at once. Every string, list, dict,
//!   loop and macro a render keeps counts, the caller's messages included, until its last
//!   reference goes, and so does the output until the render ends: the count bounds what a
//!   render can hold, where the limit above bounds one value. A template that rebuilds a
//!   growing prompt on every message (`ns.s = ns.s + m.content`) counts the prompt and the copy
//!   being made, not every copy it has made. The five model templates this crate is tested
//!   with hold at most 9 MB for 10,000 messages of 20 bytes, and 44 MB for 10,000 of 1 KB;
//! - more than [`FUEL`] units of work, a ceiling against runaway templates.
//!
//! Dropping values of any depth uses bounded stack. `vendor/minijinja/PATCHES.md` lists the
//! engine changes behind this.
//!
//! One limit is time rather than a crash: a value that shares its items many times over
//! (`{% set ns.v = [ns.v, ns.v] %}`, 40 times, stands for 2^40 items) prints up to the size
//! limit, but comparing, ordering or hashing two of them walks every item and does not finish.
//! Python does the same, and `FUEL` does not count it.
//!
//! Known deviations:
//! - Recursive loops nest about 1,180 deep; Python raises `RecursionError` near 247.
//! - Namespace attributes print in sorted key order (Python: insertion order), and
//!   `{% set ns._x = ... %}` is allowed (HF raises `SecurityError`).
//! - `~` and minijinja's own string conversions (`format`, string-argument filters) print a
//!   float like `2.5e20` as `250000000000000000000.0`, a namespace as a dict, a generator as
//!   `<generator object>`, and a cycler or joiner as `<jinja2.utils.Cycler object>` or
//!   `<jinja2.utils.Joiner object>` (HF adds an address).
//! - `sort`, `min`, `max` and `groupby` order values of types Python cannot order
//!   (`[1, 'a'] | sort`, or items without the attribute to order by); HF raises `TypeError` or
//!   `UndefinedError`. A `groupby` group does not equal a plain tuple.
//! - An unknown filter or test behind a constant `and` or `or` (`{{ false and (x | nosuch) }}`)
//!   is `Unsupported`; Jinja2 folds the expression away and renders.
//! - Slicing a `range` gives a list, a `range` equals a list of the same items, and generators
//!   compare by content where Python compares by identity.
//! - A generator read in part (`first`) is used up entirely.
//! - The guarantees cover templates, not the caller's own input: `messages` or `tools` the
//!   caller builds thousands of levels deep can overflow the caller's stack, because
//!   `serde_json` values clone and drop recursively. JSON parsed by `serde_json` stops at 128
//!   levels.

use std::collections::HashMap;
use std::path::Path;

use minijinja::{Environment, Error, ErrorKind, Value as Jv};
use serde_json::{Map, Value};

use crate::pyjinja::{Raised, UNSUPPORTED_PREFIX, environment, set_clock};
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
    names: Vec<String>,
    /// Templates that failed to compile, reported when selected, as HF compiles on use.
    broken: HashMap<String, String>,
}

const DEFAULT: &str = "default";

/// `apply_chat_template`'s and `render_jinja_template`'s own parameters (transformers 5.26): an
/// extra variable by one of these names never reaches the template there.
const RESERVED: [&str; 17] = [
    "conversation",
    "conversations",
    "messages",
    "tools",
    "documents",
    "chat_template",
    "add_generation_prompt",
    "continue_final_message",
    "tokenize",
    "sanitize_control_tokens",
    "padding",
    "truncation",
    "max_length",
    "return_tensors",
    "return_dict",
    "return_assistant_tokens_mask",
    "tokenizer_kwargs",
];
const TOOL_USE: &str = "tool_use";

impl ChatTemplate {
    /// Uses `chat_template.jinja` and `additional_chat_templates/*.jinja` when present, otherwise
    /// `tokenizer_config.json`'s `chat_template` (a string, or a list of named templates).
    pub fn from_dir(dir: &Path) -> Result<ChatTemplate> {
        let config = read_json(&dir.join("tokenizer_config.json"))?.unwrap_or_default();
        let mut sources: Vec<(String, String)> = Vec::new();
        fn add(sources: &mut Vec<(String, String)>, name: String, src: String) {
            sources.retain(|(n, _)| *n != name);
            sources.push((name, src));
        }
        let file = dir.join("chat_template.jinja");
        if file.is_file() {
            add(
                &mut sources,
                DEFAULT.to_string(),
                std::fs::read_to_string(&file)?,
            );
        }
        let extra = dir.join("additional_chat_templates");
        if extra.is_dir() {
            let mut files: Vec<_> = std::fs::read_dir(&extra)?
                .map(|e| e.map(|e| e.path()))
                .collect::<std::io::Result<_>>()?;
            files.sort();
            for path in files {
                if let (Some(name), Some("jinja")) = (
                    path.file_stem().and_then(|n| n.to_str()),
                    path.extension().and_then(|e| e.to_str()),
                ) {
                    add(
                        &mut sources,
                        name.to_string(),
                        std::fs::read_to_string(&path)?,
                    );
                }
            }
        }
        if sources.is_empty() {
            match config.get("chat_template") {
                Some(Value::String(s)) => add(&mut sources, DEFAULT.to_string(), s.clone()),
                Some(Value::Array(named)) => {
                    for t in named {
                        if let (Some(name), Some(src)) = (
                            t.get("name").and_then(Value::as_str),
                            t.get("template").and_then(Value::as_str),
                        ) {
                            add(&mut sources, name.to_string(), src.to_string());
                        }
                    }
                }
                _ => {}
            }
        }
        if sources.is_empty() {
            return Err(TurbonnxError::Model(format!(
                "no chat template in {}",
                dir.display()
            )));
        }
        let names = sources.iter().map(|(n, _)| n.clone()).collect();
        let (env, broken) = on_render_stack(move || {
            let mut env = environment();
            let mut broken = HashMap::new();
            for (name, src) in sources {
                let added = env.add_template_owned(name.clone(), src);
                let checked = added.and_then(|()| env.get_template(&name)?.check_names());
                if let Err(e) = checked {
                    broken.insert(name, template_error(e).to_string());
                }
            }
            (env, broken)
        })?;
        Ok(ChatTemplate {
            env,
            specials: special_tokens(dir, &config)?,
            names,
            broken,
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
        self.render_with(messages, add_generation_prompt, tools, &Map::new())
    }

    /// `render` with extra template variables, as `apply_chat_template(..., **extra)`:
    /// `enable_thinking`, `reasoning_effort` and the like. One named like a special token
    /// replaces it. A name `apply_chat_template` takes as its own parameter (`messages`,
    /// `tools`, `tokenize`, ...) is a `Model` error: transformers never hands it to the template.
    pub fn render_with(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
        tools: Option<&Value>,
        extra: &Map<String, Value>,
    ) -> Result<String> {
        if let Some(name) = extra.keys().find(|k| RESERVED.contains(&k.as_str())) {
            return Err(TurbonnxError::Model(format!(
                "template variable {name} is a parameter of apply_chat_template, not a template variable"
            )));
        }
        let mut ctx = self.specials.clone();
        ctx.extend(extra.iter().map(|(k, v)| (k.clone(), v.clone())));
        ctx.insert(
            "messages".into(),
            Value::Array(messages.iter().map(normalize).collect()),
        );
        ctx.insert("tools".into(), tools.cloned().unwrap_or(Value::Null));
        ctx.insert("documents".into(), Value::Null);
        ctx.insert("add_generation_prompt".into(), add_generation_prompt.into());
        let name = self.select(tools.is_some())?;
        if let Some(msg) = self.broken.get(name) {
            return Err(TurbonnxError::Unsupported(msg.clone()));
        }
        let mut env = self.env.clone();
        env.set_fuel(Some(FUEL));
        on_render_stack(move || {
            let ctx = Jv::from(minijinja::value::Serde(&ctx));
            let out = env
                .get_template(name)
                .and_then(|t| t.render(ctx))
                .map_err(template_error);
            // a namespace that holds itself through a loop or cycler outlives the render.
            minijinja::patch::clear_namespaces();
            // the engine records these where it cannot return an error; the output is wrong
            // or cut off when one is set.
            let refused = if minijinja::patch::take_too_large() {
                "value is too large"
            } else if minijinja::patch::take_too_deep() {
                "value nests too deeply"
            } else if minijinja::patch::take_unprintable() {
                "prints a loop or macro object"
            } else if minijinja::patch::take_unordered() {
                "orders objects that have no order"
            } else {
                return out;
            };
            Err(TurbonnxError::Unsupported(format!(
                "unsupported: chat template {refused}"
            )))
        })?
    }

    /// HF's `get_chat_template`: `tool_use` when tools are given and it exists, else `default`.
    fn select(&self, has_tools: bool) -> Result<&str> {
        let has = |n: &str| self.names.iter().any(|m| m == n);
        if has_tools && has(TOOL_USE) {
            Ok(TOOL_USE)
        } else if has(DEFAULT) {
            Ok(DEFAULT)
        } else {
            Err(TurbonnxError::Model(format!(
                "chat template: no default among named templates {:?}",
                self.names
            )))
        }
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

/// Work a single render may do, in minijinja fuel (about one unit per instruction, 64 output
/// bytes or two visited items; the namespace cycle check counts too). The costliest supported
/// template, gemma's, uses about 440M at 10,000 messages; this is 20 times that. Memory is capped
/// separately by `minijinja::patch::MAX_SIZE`. ponytail: a ceiling against runaway templates
/// only; request deadlines replace it once the server lands.
#[cfg(not(test))]
const FUEL: u64 = 9_000_000_000;
/// Small enough for this crate's unit tests to run out of.
#[cfg(test)]
const FUEL: u64 = 1_000_000;

/// Stack for parsing and rendering. Debug builds need about 16 MiB for values nested to
/// `minijinja::patch::MAX_VALUE_DEPTH` and 5 MiB for `MAX_RECURSION` macro calls; release needs
/// far less. Only the pages a template touches are committed.
const RENDER_STACK: usize = 64 << 20;

/// Runs `job` on a thread with [`RENDER_STACK`], so deep templates do not depend on the caller's
/// stack.
fn on_render_stack<T: Send>(job: impl FnOnce() -> T + Send) -> Result<T> {
    std::thread::scope(|s| {
        let h = std::thread::Builder::new()
            .stack_size(RENDER_STACK)
            .spawn_scoped(s, job)?;
        h.join()
            .map_err(|_| TurbonnxError::Model("chat template: rendering panicked".into()))
    })
}

/// An engine error is `Unsupported`: HF may render where the engine fails, and nothing here can
/// tell. Only an error the template raises itself, through `raise_exception`, is the model's.
fn template_error(e: Error) -> TurbonnxError {
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(&e);
    while let Some(c) = cause {
        if c.is::<Raised>() {
            return TurbonnxError::Model(format!("chat template: {e}"));
        }
        if let Some(detail) = c.downcast_ref::<Error>().and_then(Error::detail)
            && detail.starts_with(UNSUPPORTED_PREFIX)
        {
            return TurbonnxError::Unsupported(detail.to_string());
        }
        cause = c.source();
    }
    if e.kind() == ErrorKind::OutOfFuel {
        return TurbonnxError::Unsupported(
            "unsupported: chat template exceeds its work limit".into(),
        );
    }
    TurbonnxError::Unsupported(format!("unsupported: chat template ({e})"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn running_out_of_fuel_is_unsupported() {
        let mut env = environment();
        env.set_fuel(Some(10));
        env.add_template("t", "{% for i in range(1000) %}x{% endfor %}")
            .unwrap();
        let e = env.get_template("t").unwrap().render(()).unwrap_err();
        assert!(
            matches!(template_error(e), TurbonnxError::Unsupported(m) if m.contains("work limit"))
        );
    }

    #[test]
    fn a_render_stops_at_the_work_limit() {
        let render = |src: &str| {
            let dir = tempfile::tempdir().unwrap();
            std::fs::write(dir.path().join("chat_template.jinja"), src).unwrap();
            ChatTemplate::from_dir(dir.path())
                .unwrap()
                .render(&[], false, None)
        };
        assert_eq!(
            render("{% for i in range(1000) %}x{% endfor %}")
                .unwrap()
                .len(),
            1000
        );
        let busy = "{% for i in range(100000) %}{% for j in range(100) %}{% endfor %}{% endfor %}x";
        assert!(
            matches!(render(busy), Err(TurbonnxError::Unsupported(m)) if m.contains("work limit"))
        );
        // a repeated list is built, so it is work like the items it holds.
        let wide = "{% set x = [1] * 4000000 %}x";
        assert!(
            matches!(render(wide), Err(TurbonnxError::Unsupported(m)) if m.contains("work limit"))
        );
        // each `+` of a sum copies what is summed so far, and is charged for it.
        let sum = |n| format!("{{{{ ([range(100) | list] * {n}) | sum(start=[]) | length }}}}");
        assert_eq!(render(&sum(30)).unwrap(), "3000");
        assert!(
            matches!(render(&sum(300)), Err(TurbonnxError::Unsupported(m)) if m.contains("work limit"))
        );
    }

    /// The namespace check keeps what it has looked at alive, and lets go of it all once that
    /// is more than about a million items.
    #[test]
    fn the_namespace_check_forgets_what_it_kept() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        #[derive(Debug)]
        struct Tracked(Arc<AtomicUsize>);
        impl Drop for Tracked {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        impl minijinja::value::Object for Tracked {}
        let dropped = Arc::new(AtomicUsize::new(0));
        let (made, seen) = (dropped.clone(), dropped.clone());
        let mut env = environment();
        env.add_function("tracked", move || Jv::from_object(Tracked(made.clone())));
        env.add_function("dropped", move || seen.load(Ordering::Relaxed));
        // each store of a fresh 100,000-item list adds 100,001 to what is kept.
        let store = "{% set ns.v = range(100000) | list %}";
        let src = format!(
            "{{% set ns = namespace() %}}{{% set ns.v = [tracked()] %}}{{% set ns.v = 0 %}}\
             {}{{{{ dropped() }}}}{}{{{{ dropped() }}}}",
            store.repeat(10),
            store.repeat(2)
        );
        assert_eq!(env.render_str(&src, ()).unwrap(), "01");
    }

    #[test]
    fn the_namespace_check_counts_as_work() {
        let mut env = environment();
        env.set_fuel(Some(2_000));
        env.add_template("t", "{% set ns = namespace() %}{% set ns.v = items %}x")
            .unwrap();
        let t = env.get_template("t").unwrap();
        assert!(t.render(minijinja::context! { items => [[1]] }).is_ok());
        let items: Vec<[u32; 1]> = (0..10_000).map(|i| [i]).collect();
        let e = t.render(minijinja::context! { items }).unwrap_err();
        assert!(
            matches!(template_error(e), TurbonnxError::Unsupported(m) if m.contains("work limit"))
        );
    }
}
