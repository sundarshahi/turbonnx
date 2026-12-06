//! `turbonnx generate`, `chat` and `verify` over a local safetensors LLM directory.

use std::io::{BufRead, Write};
use std::path::Path;

use serde_json::json;
use turbonnx_llm::verify::compare;
use turbonnx_llm::{ChatTemplate, Decoder, Message, Sampler, SamplerConfig, TurbonnxError};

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

/// Prints the decoded text of `ids` as it grows. Token-by-token decoding can split a character
/// across tokens, so the whole tail is decoded each time and only the new suffix is printed.
// ponytail: O(n^2) decoding over the reply; fine for chat-length replies.
struct Streamer<'a> {
    model: &'a Decoder,
    ids: Vec<u32>,
    shown: String,
}

impl Streamer<'_> {
    fn push(&mut self, id: u32) -> Result<(), TurbonnxError> {
        if self.model.tokenizer().eos_ids.contains(&id) {
            return Ok(());
        }
        self.ids.push(id);
        let text = self.model.tokenizer().decode(&self.ids, true)?;
        if let Some(new) = text.strip_prefix(self.shown.as_str())
            && !new.is_empty()
            && !new.ends_with('\u{FFFD}')
        {
            print!("{new}");
            std::io::stdout().flush()?;
            self.shown = text;
        }
        Ok(())
    }

    /// Prints whatever the last tokens left pending, then ends the line.
    fn finish(&mut self) -> Result<(), TurbonnxError> {
        let text = self.model.tokenizer().decode(&self.ids, true)?;
        if let Some(new) = text.strip_prefix(self.shown.as_str()) {
            print!("{new}");
        }
        println!();
        self.shown = text;
        Ok(())
    }
}

pub(crate) struct GenerateArgs<'a> {
    pub prompt: Option<&'a str>,
    pub chat: Option<&'a str>,
    pub max_tokens: usize,
    pub sampler: SamplerConfig,
    pub json: bool,
}

pub(crate) fn generate_cmd(dir: &Path, a: GenerateArgs) -> Result<(), CliError> {
    let mut sampler = Sampler::new(a.sampler)?;
    let model = Decoder::load(dir)?;
    let tok = model.tokenizer();
    let prompt_ids = match (a.prompt, a.chat) {
        // A raw prompt gets the tokenizer's special tokens, as HF's tokenizer(prompt) does; a
        // rendered chat already holds them, as apply_chat_template(tokenize=True).
        (Some(p), None) => tok.encode(p, true)?,
        (None, Some(c)) => {
            let text = template(&model)?.render(&[Message::new("user", c)], true, None)?;
            tok.encode(&text, false)?
        }
        _ => {
            return Err(CliError::Runtime(
                "give exactly one of --prompt or --chat".into(),
            ));
        }
    };
    let mut streamer = Streamer {
        model: &model,
        ids: Vec::new(),
        shown: String::new(),
    };
    let generation = model.generate(&prompt_ids, a.max_tokens, &mut sampler, |id| {
        if a.json { Ok(()) } else { streamer.push(id) }
    })?;
    if a.json {
        let text_ids: Vec<u32> = generation
            .ids
            .iter()
            .copied()
            .filter(|id| !tok.eos_ids.contains(id))
            .collect();
        let out = json!({
            "prompt_ids": prompt_ids,
            "ids": generation.ids,
            "text": tok.decode(&text_ids, true)?,
            "stop": if generation.stopped_at_eos { "eos" } else { "max_tokens" },
        });
        println!("{out}");
    } else {
        streamer.finish()?;
    }
    Ok(())
}

/// A REPL: each line is a user turn; the whole conversation is re-rendered through the chat
/// template every turn. An empty line or end of input quits.
// ponytail: each turn re-runs the whole conversation; keeping the KV cache across turns needs a
// template-aware prefix check.
pub(crate) fn chat_cmd(
    dir: &Path,
    max_tokens: usize,
    sampler: SamplerConfig,
) -> Result<(), CliError> {
    let mut sampler = Sampler::new(sampler)?;
    let model = Decoder::load(dir)?;
    let template = template(&model)?;
    let mut messages: Vec<Message> = Vec::new();
    let stdin = std::io::stdin();
    loop {
        print!("> ");
        std::io::stdout().flush().map_err(io)?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(io)? == 0 || line.trim().is_empty() {
            return Ok(());
        }
        messages.push(Message::new("user", line.trim_end_matches(['\n', '\r'])));
        let text = template.render(&messages, true, None)?;
        let ids = model.tokenizer().encode(&text, false)?;
        let mut streamer = Streamer {
            model: &model,
            ids: Vec::new(),
            shown: String::new(),
        };
        model.generate(&ids, max_tokens, &mut sampler, |id| streamer.push(id))?;
        streamer.finish()?;
        messages.push(Message::new("assistant", &streamer.shown));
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
