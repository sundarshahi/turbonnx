//! Controls for [`crate::Decoder::generate_controlled`]: stop strings.

use crate::decoder::{Control, Stop};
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
