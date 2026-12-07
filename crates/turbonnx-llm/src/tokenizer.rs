use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use aho_corasick::{AhoCorasick, MatchKind};
use base64::Engine;
use fancy_regex::Regex;
use serde_json::{Map, Value};

use crate::{Result, TurbonnxError};

const UNSUPPORTED_PATTERN: &str = "unsupported: tokenizer pattern in config";

/// A model's tokenizer, matching Hugging Face `AutoTokenizer` ids and text.
pub struct Tokenizer {
    inner: Inner,
    /// `bos_token` from `tokenizer_config.json`, as HF's `bos_token_id`; `None` when the model has none.
    pub bos_id: Option<u32>,
    /// `generation_config.json`'s `eos_token_id` (an int or a list) when present, else `eos_token`.
    pub eos_ids: Vec<u32>,
}

enum Inner {
    Hf(Box<tokenizers::Tokenizer>),
    Tiktoken(Box<Tiktoken>),
}

impl Tokenizer {
    /// Loads `tokenizer.json`, or else `tiktoken.model` with `pat_str` and added tokens from
    /// `tokenizer_config.json`.
    pub fn from_dir(dir: &Path) -> Result<Tokenizer> {
        let config = read_json(&dir.join("tokenizer_config.json"))?.unwrap_or_default();
        let json_path = dir.join("tokenizer.json");
        let inner = if json_path.is_file() {
            let text = fs::read_to_string(&json_path)?;
            let json: Value = serde_json::from_str(&text).map_err(|e| model(&json_path, e))?;
            check_patterns(&json)?;
            let mut tok: tokenizers::Tokenizer = text.parse().map_err(|e| model(&json_path, e))?;
            // transformers turns these off unless a call asks for truncation or padding.
            tok.with_truncation(None)
                .map_err(|e| model(&json_path, e))?
                .with_padding(None);
            Inner::Hf(Box::new(tok))
        } else if dir.join("tiktoken.model").is_file() {
            Inner::Tiktoken(Box::new(Tiktoken::load(dir, &config)?))
        } else {
            return Err(TurbonnxError::Model(format!(
                "no tokenizer.json or tiktoken.model in {}",
                dir.display()
            )));
        };
        let specials = special_tokens(dir, &config)?;
        let id_of = |name: &str| {
            specials
                .get(name)
                .and_then(Value::as_str)
                .and_then(|t| inner.token_to_id(t))
        };
        let bos_id = id_of("bos_token");
        let eos_ids = match read_json(&dir.join("generation_config.json"))?
            .and_then(|g| g.get("eos_token_id").cloned())
            .filter(|v| !v.is_null())
        {
            Some(v) => token_ids(&v).ok_or_else(|| {
                TurbonnxError::Model(format!("generation_config.json: bad eos_token_id {v}"))
            })?,
            None => id_of("eos_token").into_iter().collect(),
        };
        Ok(Tokenizer {
            inner,
            bos_id,
            eos_ids,
        })
    }

    /// Token ids for `text`. `add_special` applies the model's post-processor, as HF's
    /// `add_special_tokens`. Added-token strings in `text` always map to their ids.
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        match &self.inner {
            Inner::Hf(t) => Ok(t
                .encode(text, add_special)
                .map_err(|e| TurbonnxError::Model(format!("tokenizer: {e}")))?
                .get_ids()
                .to_vec()),
            Inner::Tiktoken(t) => t.encode(text),
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        match &self.inner {
            Inner::Hf(t) => t
                .decode(ids, skip_special)
                .map_err(|e| TurbonnxError::Model(format!("tokenizer: {e}"))),
            Inner::Tiktoken(t) => t.decode(ids, skip_special),
        }
    }
}

impl Tokenizer {
    /// Whether `id` is a byte token (`<0xNN>`), which a ByteFallback decoder decodes together
    /// with the byte tokens around it.
    pub fn is_byte_token(&self, id: u32) -> bool {
        match &self.inner {
            Inner::Hf(t) => t.id_to_token(id).is_some_and(|t| {
                t.len() == 6
                    && t.starts_with("<0x")
                    && t.ends_with('>')
                    && u8::from_str_radix(&t[3..5], 16).is_ok()
            }),
            Inner::Tiktoken(_) => false,
        }
    }

    /// Whether `decode(.., true)` drops `id`.
    pub fn is_skipped_special(&self, id: u32) -> bool {
        match &self.inner {
            Inner::Hf(t) => t
                .id_to_token(id)
                .is_some_and(|token| t.get_added_vocabulary().is_special_token(&token)),
            Inner::Tiktoken(t) => t.special.contains(&id),
        }
    }
}

impl Inner {
    fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Inner::Hf(t) => t.token_to_id(token),
            Inner::Tiktoken(t) => t
                .added
                .get(token)
                .copied()
                .or_else(|| t.ranks.get(token.as_bytes()).copied()),
        }
    }
}

fn model(path: &Path, e: impl std::fmt::Display) -> TurbonnxError {
    TurbonnxError::Model(format!("{}: {e}", path.display()))
}

pub(crate) fn read_json(path: &Path) -> Result<Option<Map<String, Value>>> {
    if !path.is_file() {
        return Ok(None);
    }
    let text = fs::read_to_string(path)?;
    match serde_json::from_str(&text).map_err(|e| model(path, e))? {
        Value::Object(map) => Ok(Some(map)),
        _ => Err(model(path, "expected a JSON object")),
    }
}

/// The named special tokens HF passes to chat templates: every `*_token` and every
/// `extra_special_tokens` entry in `tokenizer_config.json`. A legacy `special_tokens_map.json`
/// overrides them only when the config has no `added_tokens_decoder`.
///
/// A token is a string or a serialized `AddedToken` (`{"__type": "AddedToken", "content": ...}`;
/// the legacy file may drop `__type`). Like HF, a standard token (`bos_token`, ...) or an
/// `extra_special_tokens` entry of any other type is an error, and other `*_token` keys of
/// another type are ignored.
pub(crate) fn special_tokens(
    dir: &Path,
    config: &Map<String, Value>,
) -> Result<Map<String, Value>> {
    const STANDARD: [&str; 7] = [
        "bos_token",
        "eos_token",
        "unk_token",
        "sep_token",
        "pad_token",
        "cls_token",
        "mask_token",
    ];
    fn token(v: &Value, any_dict: bool) -> Option<&str> {
        match v {
            Value::String(s) => Some(s),
            Value::Object(o) if any_dict || o.get("__type") == Some(&"AddedToken".into()) => {
                o.get("content").and_then(Value::as_str)
            }
            _ => None,
        }
    }
    fn bad(key: &str) -> TurbonnxError {
        TurbonnxError::Model(format!(
            "special token {key} must be a string or an AddedToken"
        ))
    }
    fn add(out: &mut Map<String, Value>, src: &Map<String, Value>, legacy: bool) -> Result<()> {
        for (key, value) in src.iter().filter(|(k, _)| k.ends_with("_token")) {
            match token(value, legacy) {
                Some(t) => {
                    out.insert(key.clone(), t.into());
                }
                None if value.is_null() && legacy => {
                    out.remove(key);
                }
                None if value.is_null() || !STANDARD.contains(&key.as_str()) => {}
                None => return Err(bad(key)),
            }
        }
        match src.get("extra_special_tokens") {
            Some(Value::Object(named)) => {
                for (key, value) in named {
                    let t = token(value, false).ok_or_else(|| bad(key))?;
                    out.insert(key.clone(), t.into());
                }
            }
            None | Some(Value::Null | Value::Array(_)) => {}
            Some(_) => {
                return Err(TurbonnxError::Model(
                    "extra_special_tokens must be a list or a dict of named tokens".into(),
                ));
            }
        }
        Ok(())
    }
    let mut out = Map::new();
    add(&mut out, config, false)?;
    if !config.contains_key("added_tokens_decoder")
        && let Some(legacy) = read_json(&dir.join("special_tokens_map.json"))?
    {
        add(&mut out, &legacy, true)?;
    }
    Ok(out)
}

fn token_ids(v: &Value) -> Option<Vec<u32>> {
    let one = |x: &Value| x.as_u64().and_then(|n| u32::try_from(n).ok());
    match v {
        Value::Array(items) => items.iter().map(one).collect(),
        other => one(other).map(|id| vec![id]),
    }
}

/// Refuses a `tokenizer.json` whose split or replace regexes fancy-regex cannot compile.
fn check_patterns(v: &Value) -> Result<()> {
    match v {
        Value::Object(map) => {
            if let Some(re) = map
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(Value::as_str)
            {
                Regex::new(re)
                    .map_err(|_| TurbonnxError::Unsupported(UNSUPPORTED_PATTERN.into()))?;
            }
            map.values().try_for_each(check_patterns)
        }
        Value::Array(items) => items.iter().try_for_each(check_patterns),
        _ => Ok(()),
    }
}

/// tiktoken BPE: base64 token ranks, a split regex and added tokens matched before splitting.
struct Tiktoken {
    ranks: HashMap<Vec<u8>, u32>,
    bytes: HashMap<u32, Vec<u8>>,
    added: HashMap<String, u32>,
    /// Finds added tokens in text: earliest match, longest at that position.
    added_matcher: AhoCorasick,
    added_ids: Vec<u32>,
    special: HashSet<u32>,
    pattern: Regex,
}

impl Tiktoken {
    fn load(dir: &Path, config: &Map<String, Value>) -> Result<Tiktoken> {
        let path = dir.join("tiktoken.model");
        let mut ranks = HashMap::new();
        for line in fs::read_to_string(&path)?
            .lines()
            .filter(|l| !l.trim().is_empty())
        {
            let (token, rank) = line
                .split_once(' ')
                .ok_or_else(|| model(&path, "expected `<base64> <rank>`"))?;
            let token = base64::engine::general_purpose::STANDARD
                .decode(token)
                .map_err(|e| model(&path, e))?;
            ranks.insert(
                token,
                rank.trim().parse::<u32>().map_err(|e| model(&path, e))?,
            );
        }
        let pattern = config
            .get("pat_str")
            .and_then(Value::as_str)
            .and_then(|p| Regex::new(p).ok())
            .ok_or_else(|| TurbonnxError::Unsupported(UNSUPPORTED_PATTERN.into()))?;
        let mut bytes: HashMap<u32, Vec<u8>> = ranks.iter().map(|(t, r)| (*r, t.clone())).collect();
        let (mut added, mut special) = (HashMap::new(), HashSet::new());
        for (id, token) in config
            .get("added_tokens_decoder")
            .and_then(Value::as_object)
            .into_iter()
            .flatten()
        {
            let id: u32 = id
                .parse()
                .map_err(|_| model(&dir.join("tokenizer_config.json"), "bad added token id"))?;
            let Some(content) = token.get("content").and_then(Value::as_str) else {
                continue;
            };
            if content.is_empty() {
                return Err(model(
                    &dir.join("tokenizer_config.json"),
                    format!("added token {id} is empty"),
                ));
            }
            if token
                .get("special")
                .and_then(Value::as_bool)
                .unwrap_or(false)
            {
                special.insert(id);
            }
            added.insert(content.to_string(), id);
            bytes.insert(id, content.as_bytes().to_vec());
        }
        let (tokens, added_ids): (Vec<&String>, Vec<u32>) = added.iter().unzip();
        let added_matcher = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(tokens)
            .map_err(|e| model(&dir.join("tokenizer_config.json"), e))?;
        Ok(Tiktoken {
            ranks,
            bytes,
            added,
            added_matcher,
            added_ids,
            special,
            pattern,
        })
    }

    fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut plain_start = 0;
        for m in self.added_matcher.find_iter(text) {
            self.encode_plain(&text[plain_start..m.start()], &mut ids)?;
            ids.push(self.added_ids[m.pattern().as_usize()]);
            plain_start = m.end();
        }
        self.encode_plain(&text[plain_start..], &mut ids)?;
        Ok(ids)
    }

    fn encode_plain(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        for piece in self.pattern.find_iter(text) {
            let piece =
                piece.map_err(|e| TurbonnxError::Model(format!("tokenizer pattern: {e}")))?;
            self.bpe(piece.as_str().as_bytes(), ids)?;
        }
        Ok(())
    }

    /// Merges the adjacent pair with the lowest rank until no pair has one, as tiktoken does.
    // ponytail: O(n^2) rank lookups in the piece's byte length, and the split patterns leave
    // runs of letters, spaces or punctuation unbounded, so one long run (a 100 KB word) is slow.
    // A min-heap of pair ranks over a linked list of parts makes it O(n log n) if that matters.
    fn bpe(&self, piece: &[u8], ids: &mut Vec<u32>) -> Result<()> {
        if let Some(&id) = self.ranks.get(piece) {
            ids.push(id);
            return Ok(());
        }
        let mut cuts: Vec<usize> = (0..=piece.len()).collect();
        while cuts.len() > 2 {
            let best = (0..cuts.len() - 2)
                .filter_map(|i| {
                    self.ranks
                        .get(&piece[cuts[i]..cuts[i + 2]])
                        .map(|&r| (r, i))
                })
                .min();
            let Some((_, i)) = best else { break };
            cuts.remove(i + 1);
        }
        for w in cuts.windows(2) {
            let part = &piece[w[0]..w[1]];
            ids.push(*self.ranks.get(part).ok_or_else(|| {
                TurbonnxError::Model(format!("tiktoken.model has no rank for bytes {part:?}"))
            })?);
        }
        Ok(())
    }

    fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        let mut out = Vec::new();
        for id in ids
            .iter()
            .filter(|id| !(skip_special && self.special.contains(id)))
        {
            out.extend_from_slice(
                self.bytes
                    .get(id)
                    .ok_or_else(|| TurbonnxError::Model(format!("unknown token id {id}")))?,
            );
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }
}
