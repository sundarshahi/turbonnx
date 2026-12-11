//! `turbonnx generate`, `chat` and `verify` over a local safetensors LLM directory.

use std::io::{BufRead, Write};
use std::path::Path;

use serde_json::{Map, Value, json};
use turbonnx_llm::verify::compare;
use turbonnx_llm::{
    ChatTemplate, Control, Decoder, KvCache, Message, Sampler, SamplerConfig, Stop, StopStrings,
    ThinkBudget, Tokenizer, TurbonnxError, first_stop,
};

use crate::CliError;

impl From<TurbonnxError> for CliError {
    fn from(e: TurbonnxError) -> Self {
        match e {
            TurbonnxError::Unsupported(m) => CliError::Unsupported(m),
            other => CliError::Runtime(other.to_string()),
        }
    }
}

fn io(e: std::io::Error) -> CliError {
    CliError::Runtime(e.to_string())
}

fn template(model: &Decoder) -> Result<&ChatTemplate, CliError> {
    model
        .chat_template()
        .ok_or_else(|| CliError::Runtime("the model has no chat template".into()))
}

/// `name=value` for `--template-arg`: the value is JSON when it parses as JSON, Python's `True`,
/// `False` and `None` are `true`, `false` and `null`, and anything else is the text as a string.
pub(crate) fn parse_template_arg(s: &str) -> Result<(String, Value), String> {
    let (name, value) = s
        .split_once('=')
        .ok_or_else(|| format!("expected NAME=VALUE, got {s:?}"))?;
    if name.is_empty() {
        return Err(format!("expected NAME=VALUE, got {s:?}"));
    }
    let value = match value {
        "True" => Value::Bool(true),
        "False" => Value::Bool(false),
        "None" => Value::Null,
        _ => serde_json::from_str(value).unwrap_or_else(|_| Value::String(value.into())),
    };
    Ok((name.to_string(), value))
}

/// The `--tools` file: a JSON array of tool objects, as transformers takes `tools`.
pub(crate) fn read_tools(path: &Path) -> Result<Value, CliError> {
    let bad = |why: String| CliError::Runtime(format!("--tools {}: {why}", path.display()));
    let text = std::fs::read_to_string(path).map_err(|e| bad(e.to_string()))?;
    let tools: Value = serde_json::from_str(&text).map_err(|e| bad(format!("not JSON: {e}")))?;
    match tools.as_array() {
        Some(list) if list.iter().all(Value::is_object) => Ok(tools),
        _ => Err(bad("expected a JSON array of tool objects".into())),
    }
}

/// Chat-template variables and tools, a thinking budget and stop strings.
#[derive(Default)]
pub(crate) struct Controls {
    pub template_args: Map<String, Value>,
    pub tools: Option<Value>,
    pub think_budget: Option<usize>,
    pub stops: Vec<String>,
}

impl Controls {
    fn render(
        &self,
        template: &ChatTemplate,
        messages: &[Message],
    ) -> Result<String, TurbonnxError> {
        template.render_with(messages, true, self.tools.as_ref(), &self.template_args)
    }

    /// The control hook for one generation from `prompt`: stop strings first, then the budget.
    fn hook<'a>(
        &self,
        model: &Decoder,
        tok: &'a Tokenizer,
        prompt: &[u32],
    ) -> Result<impl FnMut(&[u32]) -> Result<Control, TurbonnxError> + use<'a>, TurbonnxError> {
        let stops = StopStrings::new(tok, self.stops.clone())?;
        let mut budget = (self.think_budget)
            .map(|n| ThinkBudget::for_model(model, n, prompt))
            .transpose()?;
        Ok(move |ids: &[u32]| match stops.check(ids)? {
            Control::Continue => Ok(budget.as_mut().map_or(Control::Continue, |b| b.check(ids))),
            stop => Ok(stop),
        })
    }
}

/// Writes the decoded text of `ids` as it grows. Token-by-token decoding can split a character
/// across tokens, so the whole tail is decoded each time and only the new suffix is written.
/// Nothing past the first stop string is written.
// ponytail: O(n^2) decoding over the reply; fine for chat-length replies.
struct Streamer<'a, W: Write> {
    tok: &'a Tokenizer,
    out: W,
    ids: Vec<u32>,
    shown: String,
    stops: &'a [String],
}

impl<'a, W: Write> Streamer<'a, W> {
    fn new(tok: &'a Tokenizer, out: W, stops: &'a [String]) -> Self {
        Streamer {
            tok,
            out,
            ids: Vec::new(),
            shown: String::new(),
            stops,
        }
    }

    fn push(&mut self, id: u32) -> Result<(), TurbonnxError> {
        if self.tok.eos_ids.contains(&id) {
            return Ok(());
        }
        self.ids.push(id);
        // A later token can still change the end of the text: a ByteFallback decoder turns a
        // whole run of byte tokens into U+FFFDs once one byte in it is invalid (even characters
        // the run already completed), so a trailing run waits for a token that ends it; a
        // character whose bytes are not all in yet decodes to U+FFFD; and clean-up rules
        // (` .` -> `.`, ` ' ` -> `'`) delete the whitespace they start at, so text from the last
        // whitespace on waits too. A skipped special token decodes to nothing, so the byte
        // tokens on either side of it are one run.
        let run = self
            .ids
            .iter()
            .rev()
            .take_while(|&&id| self.tok.is_byte_token(id) || self.tok.is_skipped_special(id))
            .count();
        let text = self.tok.decode(&self.ids[..self.ids.len() - run], true)?;
        let ready = match first_stop(&text, self.stops) {
            Some((end, _)) => &text[..end],
            None => {
                let ready = text.trim_end_matches('\u{FFFD}');
                ready
                    .rfind(char::is_whitespace)
                    .map_or(ready, |i| &ready[..i])
            }
        };
        if let Some(new) = ready.strip_prefix(self.shown.as_str())
            && !new.is_empty()
        {
            write!(self.out, "{new}")?;
            self.out.flush()?;
            self.shown = ready.to_string();
        }
        Ok(())
    }

    /// Writes the rest of the reply, then ends the line. Returns the reply. If a decoder rewrote
    /// text already written (no rule above foresees it), the whole reply follows on a new line.
    fn finish(mut self) -> Result<String, TurbonnxError> {
        let mut text = self.tok.decode(&self.ids, true)?;
        if let Some((end, _)) = first_stop(&text, self.stops) {
            text.truncate(end);
        }
        match text.strip_prefix(self.shown.as_str()) {
            Some(rest) => write!(self.out, "{rest}")?,
            None => write!(self.out, "\n{text}")?,
        }
        writeln!(self.out)?;
        Ok(text)
    }
}

pub(crate) struct GenerateArgs<'a> {
    pub prompt: Option<&'a str>,
    pub chat: Option<&'a str>,
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    pub json: bool,
    pub controls: Controls,
}

pub(crate) fn generate_cmd(dir: &Path, a: GenerateArgs) -> Result<(), CliError> {
    let c = &a.controls;
    if a.chat.is_none() && (!c.template_args.is_empty() || c.tools.is_some()) {
        return Err(CliError::Runtime(
            "--template-arg and --tools apply to --chat only".into(),
        ));
    }
    let mut sampler = Sampler::new(a.sampler)?;
    let model = Decoder::load(dir)?;
    let tok = model.tokenizer()?;
    let prompt_ids = match (a.prompt, a.chat) {
        // A raw prompt gets the tokenizer's special tokens, as HF's tokenizer(prompt) does; a
        // rendered chat already holds them, as apply_chat_template(tokenize=True).
        (Some(p), None) => tok.encode(p, true)?,
        (None, Some(chat)) => {
            let text = c.render(template(&model)?, &[Message::new("user", chat)])?;
            tok.encode(&text, false)?
        }
        _ => {
            return Err(CliError::Runtime(
                "give exactly one of --prompt or --chat".into(),
            ));
        }
    };
    let hook = c.hook(&model, tok, &prompt_ids)?;
    let mut streamer = Streamer::new(tok, std::io::stdout(), &c.stops);
    let mut cache = KvCache::new(&model);
    let generation = model.generate_controlled(
        &prompt_ids,
        a.max_tokens,
        &mut sampler,
        &mut cache,
        hook,
        |id| if a.json { Ok(()) } else { streamer.push(id) },
    )?;
    if a.json {
        let stop_reason = match &generation.stop {
            Stop::String(s) => json!(s),
            _ => Value::Null,
        };
        let out = json!({
            "prompt_ids": prompt_ids,
            "ids": generation.ids,
            "text": generation.text(tok)?,
            "stop": generation.stop.as_str(),
            "stop_reason": stop_reason,
        });
        println!("{out}");
    } else {
        streamer.finish()?;
        if generation.stop == Stop::MaxPosition {
            eprintln!("(stopped: the model's max_position_embeddings is reached)");
        }
    }
    Ok(())
}

/// A REPL: each line is a user turn, and end of input quits; blank lines are skipped. Every
/// turn renders the whole conversation through the chat template; the KV cache keeps the
/// positions the new render starts with, so only the rest runs. A turn that fails is reported
/// and dropped from the conversation.
pub(crate) fn chat_cmd(
    dir: &Path,
    max_tokens: usize,
    sampler: SamplerConfig,
    controls: Controls,
) -> Result<(), CliError> {
    let mut sampler = Sampler::new(sampler)?;
    let model = Decoder::load(dir)?;
    let tok = model.tokenizer()?;
    let template = template(&model)?;
    // an unsupported family or a bad stop string fails before the first turn.
    drop(controls.hook(&model, tok, &[])?);
    let mut messages: Vec<Message> = Vec::new();
    let mut cache = KvCache::new(&model);
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        std::io::stdout().flush().map_err(io)?;
        let mut line = Vec::new();
        if stdin.lock().read_until(b'\n', &mut line).map_err(io)? == 0 {
            println!();
            return Ok(());
        }
        let Ok(line) = String::from_utf8(line) else {
            eprintln!("error: that line is not valid UTF-8; nothing was sent");
            continue;
        };
        if line.trim().is_empty() {
            continue;
        }
        messages.push(Message::new("user", line.trim_end_matches(['\n', '\r'])));
        let mut turn = || -> Result<String, TurbonnxError> {
            let text = controls.render(template, &messages)?;
            let ids = tok.encode(&text, false)?;
            let hook = controls.hook(&model, tok, &ids)?;
            let mut streamer = Streamer::new(tok, std::io::stdout(), &controls.stops);
            let generation = model.generate_controlled(
                &ids,
                max_tokens,
                &mut sampler,
                &mut cache,
                hook,
                |id| streamer.push(id),
            )?;
            let reply = streamer.finish()?;
            if generation.stop == Stop::MaxPosition {
                eprintln!("(stopped: the model's max_position_embeddings is reached)");
            }
            Ok(reply)
        };
        match turn() {
            Ok(reply) => messages.push(Message::new("assistant", &reply)),
            Err(e) => {
                println!();
                eprintln!("error: {e}");
                messages.pop();
            }
        }
    }
}

/// Compares the model's layers with an oracle dump; any layer off the bar fails the command.
pub(crate) fn verify_cmd(dir: &Path, oracle: &Path, json: bool) -> Result<(), CliError> {
    let model = Decoder::load(dir)?;
    let report = compare(&model, oracle)?;
    if json {
        let layers: Vec<_> = report
            .layers
            .iter()
            .map(|l| {
                json!({"name": l.name, "cosine": l.cosine, "norm_max_abs": l.norm_max_abs,
                    "max_abs": l.max_abs, "worst_row": l.worst_row, "pass": l.passes()})
            })
            .collect();
        println!("{}", json!({"pass": report.pass, "layers": layers}));
    } else {
        for l in &report.layers {
            println!(
                "{:<12} cosine {:.9}  norm_max_abs {:.3e}  max_abs {:.3e}  worst row {}  {}",
                l.name,
                l.cosine,
                l.norm_max_abs,
                l.max_abs,
                l.worst_row,
                if l.passes() { "ok" } else { "FAIL" }
            );
        }
    }
    if report.pass {
        return Ok(());
    }
    let failing: Vec<String> = report
        .layers
        .iter()
        .filter(|l| !l.passes())
        .map(|l| format!("{} (worst row {})", l.name, l.worst_row))
        .collect();
    Err(CliError::Runtime(format!(
        "verify failed: {}",
        failing.join(", ")
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer(decoder: serde_json::Value) -> (tempfile::TempDir, Tokenizer) {
        let dir = tempfile::tempdir().unwrap();
        let vocab = json!({
            "a": 0, " '": 1, " b": 2, " do": 3, " no": 4, "t": 5, " .": 6, "x": 7,
            "<0xE2>": 8, "<0x82>": 9, "<0xAC>": 10, "b": 11, "中文": 12, "好": 13,
            "<0xF0>": 14, "<0x9F>": 15, "<0x98>": 16, "<0x80>": 17, "<|turn>": 18
        });
        let tokenizer = json!({
            "version": "1.0", "truncation": null, "padding": null, "added_tokens": [
                {"id": 18, "content": "<|turn>", "single_word": false, "lstrip": false,
                 "rstrip": false, "normalized": false, "special": true}
            ],
            "normalizer": null, "pre_tokenizer": null, "post_processor": null,
            "decoder": decoder, "model": {"type": "WordLevel", "unk_token": "a", "vocab": vocab}
        });
        std::fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
        std::fs::write(
            dir.path().join("tokenizer_config.json"),
            r#"{"tokenizer_class": "TokenizersBackend"}"#,
        )
        .unwrap();
        let tok = Tokenizer::from_dir(dir.path()).unwrap();
        (dir, tok)
    }

    fn stream(tok: &Tokenizer, ids: &[u32]) -> (String, String) {
        let mut out = Vec::new();
        let mut s = Streamer::new(tok, &mut out, &[]);
        for &id in ids {
            s.push(id).unwrap();
        }
        let reply = s.finish().unwrap();
        assert_eq!(reply, tok.decode(ids, true).unwrap());
        (String::from_utf8(out).unwrap(), reply)
    }

    /// Clean-up over the fused text rewrites what earlier tokens decoded to (`a '` then
    /// `a ' b` -> `a'b`), and byte tokens decode to U+FFFD until a character is whole.
    #[test]
    fn streamed_text_equals_the_final_decode() {
        let (_dir, tok) = tokenizer(json!({"type": "Sequence", "decoders": [
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "WordPiece", "prefix": "##", "cleanup": true}
        ]}));
        for (ids, want) in [
            (vec![0, 1, 2], "a'b"),
            (vec![7, 3, 4, 5, 6], "x don't."),
            (vec![7, 8, 9, 10, 1, 2], "x\u{20AC}'b"),
            (vec![0, 2, 6, 1, 2, 1], "a b.'b '"),
        ] {
            let (out, reply) = stream(&tok, &ids);
            assert_eq!(reply, want);
            assert_eq!(out, format!("{reply}\n"), "{ids:?}");
        }
    }

    /// Gemma's decoder turns a whole run of byte tokens into U+FFFDs once one byte in it is
    /// invalid, including a character the run had already completed: 中文, then 😀 as four
    /// byte tokens, then a stray continuation byte, then 好. A special token that decoding skips
    /// leaves the bytes on either side of it in one run.
    #[test]
    fn a_byte_run_is_held_until_it_ends() {
        let (_dir, tok) = tokenizer(json!({"type": "Sequence", "decoders": [
            {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
            {"type": "ByteFallback"}, {"type": "Fuse"},
            {"type": "Strip", "content": " ", "start": 1, "stop": 0}
        ]}));
        for (ids, want) in [
            (
                vec![12, 14, 15, 16, 17, 17, 13],
                "中文\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}好",
            ),
            (vec![12, 14, 15, 16, 17, 13], "中文\u{1F600}好"),
            (vec![12, 14, 15, 16, 17], "中文\u{1F600}"),
            (
                vec![12, 14, 15, 16, 17, 18, 17, 13],
                "中文\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}好",
            ),
            (vec![12, 14, 15, 16, 17, 18, 13], "中文\u{1F600}好"),
        ] {
            let (out, reply) = stream(&tok, &ids);
            assert_eq!(reply, want);
            assert_eq!(out, format!("{reply}\n"), "{ids:?}");
        }
    }

    /// A rewrite no streaming can foresee (here a replace over the fused text) still leaves the
    /// whole reply on the last line.
    #[test]
    fn an_unforeseeable_rewrite_ends_with_the_reply() {
        let (_dir, tok) = tokenizer(json!({"type": "Sequence", "decoders": [
            {"type": "Fuse"}, {"type": "Replace", "pattern": {"String": "ab"}, "content": "X"}
        ]}));
        let (out, reply) = stream(&tok, &[0, 11]);
        assert_eq!(reply, "X");
        assert_eq!(out, "a\nX\n");
    }
}
