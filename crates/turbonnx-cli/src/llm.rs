//! `turbonnx generate`, `chat` and `verify` over a local safetensors LLM directory.

use std::io::{BufRead, Write};
use std::path::Path;
use std::time::Instant;

use serde_json::{Map, Value, json};
use turbonnx_llm::verify::compare;
use turbonnx_llm::{
    ChatTemplate, Control, Decoder, Generation, KvCache, Message, ModelFingerprint, Sampler,
    SamplerConfig, Stop, StopStrings, ThinkBudget, Tokenizer, TurbonnxError, first_stop,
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

/// Test hook, compiled only with the `test-hooks` feature. Set (to anything), the run stops
/// between the fingerprint and the model's load until a line arrives on stdin, so a test can
/// replace the weights in that window.
#[cfg(feature = "test-hooks")]
const PAUSE_BEFORE_LOAD: &str = "TURBONNX_TEST_PAUSE_BEFORE_LOAD";

/// The model and, with `--prompt-cache`, its fingerprint, taken once and before the load. The
/// same value checks FILE and labels the cache saved later, so weights replaced at any point
/// after it can only label the new weights' keys and values with the old fingerprint, which a
/// run on the weights then on disk refuses.
fn load_model(
    dir: &Path,
    prompt_cache: Option<&Path>,
) -> Result<(Decoder, Option<ModelFingerprint>), CliError> {
    let fp = (prompt_cache.map(|_| ModelFingerprint::of_dir(dir))).transpose()?;
    #[cfg(feature = "test-hooks")]
    if fp.is_some() && std::env::var_os(PAUSE_BEFORE_LOAD).is_some() {
        eprintln!("fingerprinted");
        let mut line = String::new();
        std::io::stdin()
            .read_line(&mut line)
            .map_err(TurbonnxError::from)?;
    }
    Ok((Decoder::load(dir)?, fp))
}

/// `--prompt-cache FILE`: the cache in FILE, checked against the fingerprint [`load_model`]
/// took, when it exists, else an empty one. A file for another model or turbonnx version, a
/// damaged file or one that is not a cache is an error, never ignored: its keys and values
/// would give wrong output.
fn open_prompt_cache(
    model: &Decoder,
    path: Option<&Path>,
    fp: Option<&ModelFingerprint>,
) -> Result<KvCache, CliError> {
    let (Some(path), Some(fp)) = (path, fp) else {
        return Ok(KvCache::new(model));
    };
    let bad = |e: String| {
        let delete = if e.contains("delete the file") {
            ""
        } else {
            "; delete the file to start a new cache"
        };
        CliError::Runtime(format!("--prompt-cache {}: {e}{delete}", path.display()))
    };
    let mut file = match std::fs::File::open(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Ok(KvCache::new(model));
        }
        file => file.map_err(|e| bad(e.to_string()))?,
    };
    KvCache::load_file(model, &mut file, fp).map_err(|e| bad(e.to_string()))
}

/// Writes `cache` to `path` through a temp file of a name no other run uses, in the same
/// directory, synced and renamed over it (and the directory synced after, on unix), so `path`
/// always holds a whole cache or none. A run killed while writing leaves its `FILE.tmp*`.
fn save_prompt_cache(path: &Path, cache: &KvCache, fp: &ModelFingerprint) -> Result<(), CliError> {
    let fail = |e: String| CliError::Runtime(format!("--prompt-cache {}: {e}", path.display()));
    let name = path
        .file_name()
        .ok_or_else(|| fail("not a file name".into()))?;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let mut tmp_name = name.to_os_string();
    tmp_name.push(format!(".tmp{}-{nanos}", std::process::id()));
    let tmp = path.with_file_name(tmp_name);
    let write = || -> Result<(), TurbonnxError> {
        let file = std::fs::File::create_new(&tmp)?;
        let mut w = std::io::BufWriter::new(file);
        cache.save(&mut w, fp)?;
        w.into_inner().map_err(|e| e.into_error())?.sync_all()?;
        Ok(std::fs::rename(&tmp, path)?)
    };
    write().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        fail(e.to_string())
    })?;
    // the rename's durability, not its atomicity: best effort.
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        let parent = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let _ = std::fs::File::open(parent).and_then(|d| d.sync_all());
    }
    Ok(())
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
    pub prompt_cache: Option<&'a Path>,
    /// `--lookup K`; 0 is off.
    pub lookup: usize,
}

/// `config`'s sampler, refused with `--lookup` unless it is greedy.
fn sampler_for(config: SamplerConfig, lookup: usize) -> Result<Sampler, CliError> {
    let sampler = Sampler::new(config)?;
    if lookup > 0 && !sampler.is_greedy() {
        return Err(CliError::Runtime(
            "--lookup needs greedy decoding: add --greedy, or drop the sampling flags (and \
             generation_config.json samples)"
                .into(),
        ));
    }
    Ok(sampler)
}

/// `--json`'s object for one generation; `ttft` and `last` are ms from the start to the first
/// and last tokens, `lookup` is `--lookup K`.
fn generation_json(
    prompt_ids: &[u32],
    generation: &Generation,
    tok: &Tokenizer,
    ttft: Option<f64>,
    last: f64,
    lookup: usize,
) -> Result<Value, TurbonnxError> {
    let stop_reason = match &generation.stop {
        Stop::String(s) => json!(s),
        _ => Value::Null,
    };
    Ok(json!({
        "prompt_ids": prompt_ids,
        "ids": generation.ids,
        "text": generation.text(tok)?,
        "stop": generation.stop.as_str(),
        "stop_reason": stop_reason,
        "reused": generation.reused,
        "ttft_ms": ttft,
        "decode_ms": ttft.map(|t| last - t),
        "lookup": generation.lookup.map(|l| json!({
            "k": lookup,
            "drafted": l.drafted,
            "accepted": l.accepted,
            "acceptance": (l.drafted > 0).then(|| l.accepted as f64 / l.drafted as f64),
            "verifies": l.verifies,
            "cool_downs": l.cool_downs,
        })),
    }))
}

pub(crate) fn generate_cmd(dir: &Path, a: GenerateArgs) -> Result<(), CliError> {
    let c = &a.controls;
    if a.chat.is_none() && (!c.template_args.is_empty() || c.tools.is_some()) {
        return Err(CliError::Runtime(
            "--template-arg and --tools apply to --chat only".into(),
        ));
    }
    let mut sampler = sampler_for(a.sampler, a.lookup)?;
    let (model, fp) = load_model(dir, a.prompt_cache)?;
    let start = Instant::now();
    let mut cache = open_prompt_cache(&model, a.prompt_cache, fp.as_ref())?;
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
    let (mut ttft, mut last) = (None, 0.0);
    let generation = model.generate_lookup(
        &prompt_ids,
        a.max_tokens,
        &mut sampler,
        &mut cache,
        a.lookup,
        hook,
        |id| {
            last = start.elapsed().as_secs_f64() * 1e3;
            ttft.get_or_insert(last);
            if a.json { Ok(()) } else { streamer.push(id) }
        },
    )?;
    if a.json {
        let out = generation_json(&prompt_ids, &generation, tok, ttft, last, a.lookup)?;
        println!("{out}");
    } else {
        streamer.finish()?;
        if generation.stop == Stop::MaxPosition {
            eprintln!("(stopped: the model's max_position_embeddings is reached)");
        }
    }
    // after the output, so a cache that cannot be written loses only itself.
    match a.prompt_cache.zip(fp) {
        Some((path, fp)) => save_prompt_cache(path, &cache, &fp),
        None => Ok(()),
    }
}

/// A REPL: each line is a user turn, and end of input quits; blank lines are skipped. Every
/// turn renders the whole conversation through the chat template; the KV cache keeps the
/// positions the new render starts with, so only the rest runs. A turn that fails is reported
/// and dropped from the conversation. With `json`, each turn prints `generate --json`'s object
/// on one line instead of the streamed reply, and no `> ` prompt is printed.
#[allow(clippy::too_many_arguments)]
pub(crate) fn chat_cmd(
    dir: &Path,
    max_tokens: usize,
    sampler: SamplerConfig,
    controls: Controls,
    prompt_cache: Option<&Path>,
    lookup: usize,
    json: bool,
) -> Result<(), CliError> {
    let mut sampler = sampler_for(sampler, lookup)?;
    let (model, fp) = load_model(dir, prompt_cache)?;
    let mut cache = open_prompt_cache(&model, prompt_cache, fp.as_ref())?;
    let tok = model.tokenizer()?;
    let template = template(&model)?;
    // an unsupported family or a bad stop string fails before the first turn.
    drop(controls.hook(&model, tok, &[])?);
    let mut messages: Vec<Message> = Vec::new();
    let stdin = std::io::stdin();
    loop {
        if !json {
            print!("> ");
            std::io::stdout().flush().map_err(io)?;
        }
        let mut line = Vec::new();
        if stdin.lock().read_until(b'\n', &mut line).map_err(io)? == 0 {
            if !json {
                println!();
            }
            // ponytail: written once, at the end of input; a killed chat keeps the old file.
            return match prompt_cache.zip(fp) {
                Some((path, fp)) => save_prompt_cache(path, &cache, &fp),
                None => Ok(()),
            };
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
            // with --json the reply is still cut as the streamed one is, but not shown.
            let shown: Box<dyn Write> = if json {
                Box::new(std::io::sink())
            } else {
                Box::new(std::io::stdout())
            };
            let mut streamer = Streamer::new(tok, shown, &controls.stops);
            let start = Instant::now();
            let (mut ttft, mut last) = (None, 0.0);
            let generation = model.generate_lookup(
                &ids,
                max_tokens,
                &mut sampler,
                &mut cache,
                lookup,
                hook,
                |id| {
                    last = start.elapsed().as_secs_f64() * 1e3;
                    ttft.get_or_insert(last);
                    streamer.push(id)
                },
            )?;
            let reply = streamer.finish()?;
            if json {
                let out = generation_json(&ids, &generation, tok, ttft, last, lookup)?;
                println!("{out}");
                return Ok(reply);
            }
            if generation.stop == Stop::MaxPosition {
                eprintln!("(stopped: the model's max_position_embeddings is reached)");
            }
            Ok(reply)
        };
        match turn() {
            Ok(reply) => messages.push(Message::new("assistant", &reply)),
            // as `generate --json`: the error on stderr only, nothing on stdout.
            Err(e) => {
                if !json {
                    println!();
                }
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
