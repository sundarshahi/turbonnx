//! Controls for [`Decoder::generate_controlled`]: stop strings, and a thinking budget that
//! closes the think segment with the model family's own text.

use crate::decoder::{Control, Decoder, Stop};
use crate::{Result, Tokenizer, TurbonnxError};

/// Ends generation once the decoded text holds one of `stops`.
pub struct StopStrings<'a> {
    tok: &'a Tokenizer,
    stops: Vec<String>,
}

impl<'a> StopStrings<'a> {
    /// An empty stop string is a `Model` error: it would stop before the first token.
    pub fn new(tok: &'a Tokenizer, stops: Vec<String>) -> Result<StopStrings<'a>> {
        if stops.iter().any(String::is_empty) {
            return Err(TurbonnxError::Model("a stop string is empty".into()));
        }
        Ok(StopStrings { tok, stops })
    }

    /// `Stop(Stop::String)` once the text of `ids`, decoded as [`crate::Generation::text`]
    /// decodes it, holds a stop string: the one whose first match ends first. With no stop
    /// strings nothing is decoded.
    // ponytail: decodes the whole reply per token, as the chat Streamer does, so O(n^2) over
    // the reply; decode a window of the tail if replies grow to tens of thousands of tokens.
    pub fn check(&self, ids: &[u32]) -> Result<Control> {
        if self.stops.is_empty() {
            return Ok(Control::Continue);
        }
        let text = self.tok.decode(ids, true)?;
        Ok(match first_stop(&text, &self.stops) {
            Some((_, s)) => Control::Stop(Stop::String(s.clone())),
            None => Control::Continue,
        })
    }
}

/// The end of the first stop string in `text` (the one whose first match ends first), and
/// which one it is.
pub fn first_stop<'s>(text: &str, stops: &'s [String]) -> Option<(usize, &'s String)> {
    stops
        .iter()
        .filter_map(|s| text.find(s.as_str()).map(|i| (i + s.len(), s)))
        .min_by_key(|&(end, _)| end)
}

/// Qwen's early-stop text for a thinking budget: what its recipe appends to the truncated
/// reasoning, `"\n\nConsidering ... directly now."`, then closes as `"\n</think>\n\n"`. From
/// QwenLM/Qwen3 `docs/source/getting_started/thinking_budget.md`
/// (<https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/thinking_budget.md>).
pub const QWEN3_EARLY_STOP: &str = "\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>\n\n";

/// One family's thinking format.
struct ThinkFormat {
    /// `config.json` architecture.
    arch: &'static str,
    open: &'static str,
    close: &'static str,
    /// What a generation prompt that opens thinking itself may write after `open`, besides
    /// whitespace (Gemma 4: `<|channel>thought\n`).
    opened: &'static str,
    /// Forced when the budget runs out.
    splice: &'static str,
}

/// Qwen3's forced text is Qwen's documented early stop; the others are the text their own chat
/// template renders between a turn's reasoning and its answer. Families not listed (Llama,
/// Mistral, Phi-3, and gpt-oss's Harmony channels) are refused.
const THINK_FORMATS: [ThinkFormat; 4] = [
    ThinkFormat {
        arch: "Qwen3ForCausalLM",
        open: "<think>",
        close: "</think>",
        opened: "",
        splice: QWEN3_EARLY_STOP,
    },
    ThinkFormat {
        arch: "GraniteForCausalLM",
        open: "<think>",
        close: "</think>",
        opened: "",
        splice: "\n</think>\n",
    },
    ThinkFormat {
        arch: "SeedOssForCausalLM",
        open: "<seed:think>",
        close: "</seed:think>",
        opened: "",
        splice: "</seed:think>",
    },
    ThinkFormat {
        arch: "Gemma4UnifiedForConditionalGeneration",
        open: "<|channel>",
        close: "<channel|>",
        opened: "thought",
        splice: "\n<channel|>",
    },
];

/// Caps the tokens a model thinks for. Once `budget` tokens have been generated inside think
/// segments (after an open marker and before its close, counted over every segment), the
/// family's close-of-thinking text is forced and the model goes on to answer.
#[derive(Debug, Clone)]
pub struct ThinkBudget {
    open: Vec<u32>,
    close: Vec<u32>,
    splice: Vec<u32>,
    budget: usize,
    inside: bool,
    spent: usize,
}

impl ThinkBudget {
    /// [`ThinkBudget::for_family`] for `model`'s architecture and tokenizer.
    pub fn for_model(model: &Decoder, budget: usize, prompt: &[u32]) -> Result<ThinkBudget> {
        let arch = &model.spec().architecture;
        ThinkBudget::for_family(arch, model.tokenizer()?, budget, prompt)
    }

    /// The markers and text from the family table for `architecture` (`config.json`'s),
    /// tokenized by `tok`. `Unsupported` for a family not in the table, or a tokenizer that
    /// does not hold each marker as one token (a model of the family trained without them).
    ///
    /// Generation starts inside a think segment only when the generation prompt opens one:
    /// `prompt` ends with the open marker and, after it, nothing but whitespace (or the
    /// family's own channel name and whitespace). An open marker anywhere earlier (a user turn holding a
    /// literal `<think>`, a past turn's thinking) does not count.
    pub fn for_family(
        architecture: &str,
        tok: &Tokenizer,
        budget: usize,
        prompt: &[u32],
    ) -> Result<ThinkBudget> {
        let unsupported = |why: &str| {
            TurbonnxError::Unsupported(format!(
                "unsupported: a thinking budget for {architecture}: {why}"
            ))
        };
        let f = THINK_FORMATS
            .iter()
            .find(|f| f.arch == architecture)
            .ok_or_else(|| unsupported("its thinking format is not known"))?;
        let (open, close) = (tok.encode(f.open, false)?, tok.encode(f.close, false)?);
        let [open_id] = open[..] else {
            return Err(unsupported("its tokenizer lacks the think markers"));
        };
        if close.len() != 1 {
            return Err(unsupported("its tokenizer lacks the think markers"));
        }
        let inside = match prompt.iter().rposition(|&id| id == open_id) {
            Some(at) => {
                let tail = tok.decode(&prompt[at + 1..], false)?;
                [f.opened, ""].contains(&tail.trim())
            }
            None => false,
        };
        ThinkBudget::new(open, close, tok.encode(f.splice, false)?, budget, inside)
    }

    /// A budget over explicit marker ids; `inside` when generation starts inside a think
    /// segment. A zero budget or empty marker is a `Model` error.
    pub fn new(
        open: Vec<u32>,
        close: Vec<u32>,
        splice: Vec<u32>,
        budget: usize,
        inside: bool,
    ) -> Result<ThinkBudget> {
        if budget == 0 || open.is_empty() || close.is_empty() || splice.is_empty() {
            return Err(TurbonnxError::Model(
                "a thinking budget needs at least one token and non-empty markers".into(),
            ));
        }
        Ok(ThinkBudget {
            open,
            close,
            splice,
            budget,
            inside,
            spent: 0,
        })
    }

    /// The control for the ids generated so far. The close is forced once; after it the
    /// model answers unchecked, as in Qwen's recipe (think up to the budget, append the text,
    /// generate the rest).
    pub fn check(&mut self, ids: &[u32]) -> Control {
        if self.spent == self.budget {
            return Control::Continue;
        }
        if !self.inside {
            self.inside = ids.ends_with(&self.open);
        } else if ids.ends_with(&self.close) {
            self.inside = false;
        } else {
            self.spent += 1;
            if self.spent == self.budget {
                return Control::Force(self.splice.clone());
            }
        }
        Control::Continue
    }
}
