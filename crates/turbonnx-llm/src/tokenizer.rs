use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use aho_corasick::{AhoCorasick, MatchKind};
use base64::Engine;
use fancy_regex::Regex;
use serde_json::{Map, Value};
use tokenizers::{OffsetReferential, OffsetType};

use crate::{Result, TurbonnxError};

const UNSUPPORTED_PATTERN: &str = "unsupported: tokenizer pattern in config";

/// A model's tokenizer, matching Hugging Face `AutoTokenizer` ids and text.
pub struct Tokenizer {
    inner: Inner,
    /// `bos_token` from `tokenizer_config.json`, as HF's `bos_token_id`; `None` when the model has none.
    pub bos_id: Option<u32>,
    /// The ids `generate` stops on, as HF's: `eos_token_id` (an int or a list) from
    /// `generation_config.json`, else from `config.json` (or its `text_config`), else
    /// `eos_token`.
    pub eos_ids: Vec<u32>,
}

enum Inner {
    /// The tokenizer and its split regexes, run again before each encode (see `encode`).
    Hf(Box<tokenizers::Tokenizer>, Vec<Regex>),
    Tiktoken(Box<Tiktoken>),
}

/// Tokenizer classes transformers 5.26 builds from `tokenizer.json` as written.
const VERBATIM_CLASSES: [&str; 2] = ["PreTrainedTokenizerFast", "TokenizersBackend"];

/// Classes transformers rebuilds from the vocabulary and merges with a pipeline of their own.
/// Each entry holds the `tokenizer.json` pipeline and config keys of the model whose ids were
/// compared with transformers; the class is accepted only with exactly that pipeline.
const PROVEN_PIPELINES: &str = include_str!("proven_tokenizers.json");

/// The split regex of a `ByteLevel` pre-tokenizer with `use_regex` (GPT-2's).
const BYTE_LEVEL_REGEX: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

impl Tokenizer {
    /// Loads `tokenizer.json`, or else `tiktoken.model` with `pat_str` and added tokens from
    /// `tokenizer_config.json`.
    pub fn from_dir(dir: &Path) -> Result<Tokenizer> {
        let config = read_json(&dir.join("tokenizer_config.json"))?.unwrap_or_default();
        if config.get("sanitize_control_tokens") == Some(&Value::Bool(true)) {
            return Err(TurbonnxError::Unsupported(
                "unsupported: sanitize_control_tokens in tokenizer_config.json".into(),
            ));
        }
        let model_config = read_json(&dir.join("config.json"))?;
        let json_path = dir.join("tokenizer.json");
        let inner = if json_path.is_file() {
            let text = fs::read_to_string(&json_path)?;
            let json: Value = serde_json::from_str(&text).map_err(|e| model(&json_path, e))?;
            check_class(&config, model_config.as_ref(), &json)?;
            let mut patterns = Vec::new();
            check_patterns(&json, false, &mut patterns)?;
            let mut tok: tokenizers::Tokenizer = text.parse().map_err(|e| model(&json_path, e))?;
            // transformers turns these off unless a call asks for truncation or padding.
            tok.with_truncation(None)
                .map_err(|e| model(&json_path, e))?
                .with_padding(None);
            Inner::Hf(Box::new(tok), patterns)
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
        let generation = read_json(&dir.join("generation_config.json"))?;
        let text_config = model_config.as_ref().and_then(|c| c.get("text_config"));
        let declared = [
            (
                "generation_config.json",
                generation.as_ref().and_then(|g| g.get("eos_token_id")),
            ),
            (
                "config.json",
                model_config.as_ref().and_then(|c| c.get("eos_token_id")),
            ),
            (
                "config.json",
                text_config.and_then(|c| c.get("eos_token_id")),
            ),
        ];
        let eos_ids = match declared
            .into_iter()
            .find_map(|(file, v)| v.filter(|v| !v.is_null()).map(|v| (file, v)))
        {
            Some((file, v)) => token_ids(v)
                .ok_or_else(|| TurbonnxError::Model(format!("{file}: bad eos_token_id {v}")))?,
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
    ///
    /// tokenizers ends a regex split silently where fancy-regex gives up on backtracking (about
    /// a million whitespace characters in a row), which changes the split; such text is refused.
    pub fn encode(&self, text: &str, add_special: bool) -> Result<Vec<u32>> {
        match &self.inner {
            Inner::Hf(t, patterns) => {
                // ponytail: the pieces checked are what the first split sees, as tokenizers makes
                // them (added tokens cut out, the rest normalized); a later split in a sequence
                // sees parts of them, so it can only backtrack less.
                let gives_up = !patterns.is_empty() && {
                    let pieces = t
                        .get_added_vocabulary()
                        .extract_and_normalize(t.get_normalizer(), text);
                    pieces
                        .get_splits(OffsetReferential::Original, OffsetType::None)
                        .iter()
                        .any(|(piece, _, _)| {
                            patterns
                                .iter()
                                .any(|re| re.find_iter(piece).any(|m| m.is_err()))
                        })
                };
                if gives_up {
                    return Err(TurbonnxError::Unsupported(
                        "unsupported: text the tokenizer's split regex gives up on \
                         (a run of about a million similar characters)"
                            .into(),
                    ));
                }
                Ok(t.encode(text, add_special)
                    .map_err(|e| TurbonnxError::Model(format!("tokenizer: {e}")))?
                    .get_ids()
                    .to_vec())
            }
            Inner::Tiktoken(t) => t.encode(text),
        }
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> Result<String> {
        match &self.inner {
            Inner::Hf(t, _) => t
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
            Inner::Hf(t, _) => t.id_to_token(id).is_some_and(|t| {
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
            Inner::Hf(t, _) => t
                .id_to_token(id)
                .is_some_and(|token| t.get_added_vocabulary().is_special_token(&token)),
            Inner::Tiktoken(t) => t.special.contains(&id),
        }
    }
}

impl Inner {
    fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            Inner::Hf(t, _) => t.token_to_id(token),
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

/// Refuses a `tokenizer.json` whose split or replace regexes fancy-regex cannot compile, or
/// with a `Precompiled` normalizer (tokenizers panics on a malformed one), and collects every
/// regex it runs over text, `ByteLevel` pre-tokenizer splits included.
fn check_patterns(v: &Value, in_pre_tokenizer: bool, out: &mut Vec<Regex>) -> Result<()> {
    match v {
        Value::Object(map) => {
            let kind = map.get("type").and_then(Value::as_str);
            if kind == Some("Precompiled") {
                return Err(TurbonnxError::Unsupported(
                    "unsupported: Precompiled normalizer in tokenizer.json".into(),
                ));
            }
            let regex = map
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(Value::as_str)
                .or_else(|| {
                    (kind == Some("ByteLevel")
                        && in_pre_tokenizer
                        && map.get("use_regex") != Some(&Value::Bool(false)))
                    .then_some(BYTE_LEVEL_REGEX)
                });
            if let Some(re) = regex {
                out.push(
                    Regex::new(re)
                        .map_err(|_| TurbonnxError::Unsupported(UNSUPPORTED_PATTERN.into()))?,
                );
            }
            map.iter().try_for_each(|(key, v)| {
                check_patterns(v, in_pre_tokenizer || key == "pre_tokenizer", out)
            })
        }
        Value::Array(items) => items
            .iter()
            .try_for_each(|v| check_patterns(v, in_pre_tokenizer, out)),
        _ => Ok(()),
    }
}

/// The model types in transformers 5.26's `MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS` that
/// register a class of their own: transformers loads that class whatever is declared.
// ponytail: keyed on model_type only. transformers also forces the class when config.model_name
// is in that set and model_type registers a specialised class; mirroring that needs its whole
// model-type → class table. Decoder refuses those architectures anyway.
const FORCED_CLASSES: [(&str, &str); 7] = [
    ("hyperclovax_vision_v2", "GPT2Tokenizer"),
    ("qwen2", "Qwen2Tokenizer"),
    ("qwen3_5", "Qwen3_5Tokenizer"),
    ("qwen3_5_moe", "Qwen3_5Tokenizer"),
    ("qwen3_5_moe_text", "Qwen3_5Tokenizer"),
    ("qwen4_exp", "Qwen3_5Tokenizer"),
    ("siglip2", "Siglip2Tokenizer"),
];

/// Refuses a tokenizer transformers would not build from `tokenizer.json` as written: a class
/// outside [`VERBATIM_CLASSES`] that rebuilds a pipeline other than the one proven for it, or
/// added tokens listed only in `tokenizer_config.json`, which transformers adds and we would not.
fn check_class(
    config: &Map<String, Value>,
    model_config: Option<&Map<String, Value>>,
    json: &Value,
) -> Result<()> {
    fn str_of<'a>(m: Option<&'a Map<String, Value>>, key: &str) -> Option<&'a str> {
        m?.get(key)?.as_str()
    }
    let declared =
        str_of(Some(config), "tokenizer_class").or_else(|| str_of(model_config, "tokenizer_class"));
    // transformers 5.26 takes the class from the model type for FORCED_CLASSES whatever is
    // declared, and for qwen3 when nothing is; any other undeclared class depends on its
    // model-type table.
    let model_type = str_of(model_config, "model_type");
    let forced = FORCED_CLASSES
        .iter()
        .find(|(t, _)| Some(*t) == model_type)
        .map(|(_, class)| *class);
    let class = match (forced, model_type, declared) {
        (Some(class), _, _) => class,
        (None, Some("qwen3"), None) => "Qwen2Tokenizer",
        (None, _, Some(class)) => class,
        (None, _, None) => {
            return Err(TurbonnxError::Unsupported(
                "unsupported: no tokenizer class in config".into(),
            ));
        }
    };
    if !VERBATIM_CLASSES.contains(&class) {
        let proven: Value =
            serde_json::from_str(PROVEN_PIPELINES).expect("proven_tokenizers.json is JSON");
        let Some(want) = proven.get(class.strip_suffix("Fast").unwrap_or(class)) else {
            return Err(TurbonnxError::Unsupported(format!(
                "unsupported: tokenizer class {class} in config"
            )));
        };
        if pipeline(json, config) != want["pipeline"] {
            return Err(TurbonnxError::Unsupported(format!(
                "unsupported: tokenizer class {class} in config, with a tokenizer.json pipeline \
                 other than the one proven for it"
            )));
        }
    }
    let listed: HashSet<(u64, &str)> = json
        .get("added_tokens")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|t| Some((t.get("id")?.as_u64()?, t.get("content")?.as_str()?)))
        .collect();
    if let Some(Value::Object(decoder)) = config.get("added_tokens_decoder") {
        for (id, token) in decoder {
            let content = token.get("content").and_then(Value::as_str).unwrap_or("");
            if !id
                .parse::<u64>()
                .is_ok_and(|id| listed.contains(&(id, content)))
            {
                return Err(TurbonnxError::Unsupported(format!(
                    "unsupported: added token {content:?} only in tokenizer_config.json"
                )));
            }
        }
    }
    Ok(())
}

/// What a rebuilding tokenizer class keeps or reads: the `tokenizer.json` pipeline without its
/// vocabulary and merges, and the config keys that change the rebuilt pipeline.
fn pipeline(json: &Value, config: &Map<String, Value>) -> Value {
    let part = |key: &str| json.get(key).cloned().unwrap_or(Value::Null);
    let model: Map<String, Value> = json
        .get("model")
        .and_then(Value::as_object)
        .into_iter()
        .flatten()
        .filter(|(k, _)| *k != "vocab" && *k != "merges")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let keys = [
        "add_prefix_space",
        "add_bos_token",
        "add_eos_token",
        "unk_token",
    ];
    let config: Map<String, Value> = keys
        .iter()
        .map(|&k| (k.to_owned(), config.get(k).cloned().unwrap_or(Value::Null)))
        .collect();
    serde_json::json!({
        "normalizer": part("normalizer"),
        "pre_tokenizer": part("pre_tokenizer"),
        "post_processor": part("post_processor"),
        "decoder": part("decoder"),
        "model": model,
        "config": config,
    })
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
