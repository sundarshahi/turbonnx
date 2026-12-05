//! Chat templates rendered the way `transformers` `apply_chat_template(tokenize=False)` does.
//!
//! Output matches HF byte for byte, or rendering fails with `Unsupported` where HF's output
//! cannot be reproduced (missing filters and tests, `%` string formatting, printing functions,
//! generators, cyclers and joiners, platform-specific `strftime_now` directives), or where
//! Python would recurse or nest further than turbonnx allows: values nested more than
//! `minijinja::patch::MAX_NESTING` levels, a namespace that would hold itself, a generator
//! (`select`, `map`, `batch`, ...) over items that hold another generator, templates nested
//! past the parser's limit, and recursion past `MAX_RECURSION` (about 200 loop levels or 40
//! macro calls; Python stops near 250 and 200). `vendor/minijinja/PATCHES.md` lists the engine
//! changes behind these. Known deviations:
//! - Namespace attributes print in sorted key order (Python: insertion order), and
//!   `{% set ns._x = ... %}` is allowed (HF raises `SecurityError`).
//! - `~` and minijinja's own string conversions (`format`, string-argument filters) print a
//!   float like `2.5e20` as `250000000000000000000.0`, a namespace as a dict and a generator as
//!   `<generator object>` (HF adds an address).
//! - `sort`, `min` and `max` order values of types Python cannot order (`[1, 'a'] | sort`);
//!   HF raises `TypeError`.
//! - Slicing a `range` gives a list, a `range` equals a list of the same items, and namespaces
//!   and generators compare by content where Python compares by identity.
//! - A generator read in part (`first`) is used up entirely.
//! - Caller-built `messages` or `tools` nested thousands of levels deep can overflow the stack
//!   while being converted; JSON parsed by `serde_json` stops at 128 levels.

use std::collections::HashMap;
use std::path::Path;

use minijinja::{Environment, Error, ErrorKind, Value as Jv};
use serde_json::{Map, Value};

use crate::pyjinja::{UNSUPPORTED_PREFIX, environment, set_clock};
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
    broken: HashMap<String, (bool, String)>,
}

const DEFAULT: &str = "default";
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
        let mut env = environment();
        let mut broken = HashMap::new();
        let names = sources.iter().map(|(n, _)| n.clone()).collect();
        for (name, src) in sources {
            if let Err(e) = env.add_template_owned(name.clone(), src) {
                let e = template_error(e);
                broken.insert(
                    name,
                    (matches!(e, TurbonnxError::Unsupported(_)), e.to_string()),
                );
            }
        }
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
        let mut ctx = self.specials.clone();
        ctx.insert(
            "messages".into(),
            Value::Array(messages.iter().map(normalize).collect()),
        );
        ctx.insert("tools".into(), tools.cloned().unwrap_or(Value::Null));
        ctx.insert("documents".into(), Value::Null);
        ctx.insert("add_generation_prompt".into(), add_generation_prompt.into());
        let name = self.select(tools.is_some())?;
        if let Some((unsupported, msg)) = self.broken.get(name) {
            return Err(if *unsupported {
                TurbonnxError::Unsupported(msg.clone())
            } else {
                TurbonnxError::Model(msg.clone())
            });
        }
        self.env
            .get_template(name)
            .and_then(|t| t.render(Jv::from(minijinja::value::Serde(&ctx))))
            .map_err(template_error)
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

fn template_error(e: Error) -> TurbonnxError {
    let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(&e);
    while let Some(c) = cause {
        if let Some(detail) = c.downcast_ref::<Error>().and_then(Error::detail) {
            if detail.starts_with(UNSUPPORTED_PREFIX) {
                return TurbonnxError::Unsupported(detail.to_string());
            }
            if detail.contains("% operator on unsupported types string") {
                return TurbonnxError::Unsupported(
                    "unsupported: % string formatting in chat template".into(),
                );
            }
            if detail == "recursion limit exceeded" {
                return TurbonnxError::Unsupported(
                    "unsupported: recursion this deep in chat template".into(),
                );
            }
        }
        cause = c.source();
    }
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
