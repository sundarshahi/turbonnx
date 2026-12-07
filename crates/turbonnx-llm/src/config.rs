//! `config.json` → per-layer decoder spec for the L1 dense families. Each field follows the
//! transformers class of the architecture (its defaults, its rope handling, its multipliers);
//! anything the decoder does not implement is refused, never approximated.

use serde_json::{Map, Value, json};
use turbonnx_cpu::RopeKind;

use crate::{Result, TurbonnxError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Activation {
    Silu,
    /// transformers `gelu_pytorch_tanh`.
    GeluTanh,
    /// transformers `gelu` (exact, erf).
    GeluErf,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LayerSpec {
    pub head_dim: usize,
    pub n_kv_heads: usize,
    /// Sliding-window size (keys a query sees, its own included); `None` is full attention.
    pub window: Option<usize>,
    pub rope: RopeKind,
    pub rope_theta: f64,
    /// Dims carrying a non-zero frequency (`RopeTable::new`'s `rotary_dim`).
    pub rotary_dim: usize,
    /// Multiplies `q . k`.
    pub attn_scale: f32,
    /// RMSNorm over each q and k head before rope (Qwen3, Gemma 4).
    pub qk_norm: bool,
    /// Scale-free RMSNorm over each v head (Gemma 4).
    pub v_norm: bool,
    /// No v_proj: v is k_proj's output before k_norm and rope (Gemma 4 full layers).
    pub k_eq_v: bool,
    /// The layer output is multiplied by a stored `layer_scalar` (Gemma 4).
    pub layer_scalar: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    pub architecture: String,
    /// Prefix of the decoder's tensor names (`model.`, or `model.language_model.` for Gemma 4).
    pub prefix: &'static str,
    /// Tensor-name prefixes of the checkpoint that the text decoder skips on purpose.
    pub skipped_prefixes: &'static [&'static str],
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub n_heads: usize,
    pub max_position_embeddings: usize,
    /// Every L1 family uses `x * rsqrt(mean(x^2) + eps) * w` (Gemma 4's norm is not the
    /// offset-by-one kind of Gemma 1-3).
    pub rms_norm_eps: f32,
    pub activation: Activation,
    /// Multiplies the embedding rows (Granite's embedding_multiplier, Gemma's sqrt(hidden)).
    pub embed_scale: Option<f32>,
    /// Granite: each sublayer's output is multiplied before the residual add.
    pub residual_multiplier: Option<f32>,
    /// Granite: logits are divided by this.
    pub logits_scaling: Option<f32>,
    /// `tanh(logits / cap) * cap` (Gemma).
    pub final_logit_softcap: Option<f32>,
    pub tie_word_embeddings: bool,
    /// Phi-3: one `qkv_proj` and one `gate_up_proj` per layer.
    pub fused_qkv_gate_up: bool,
    /// Gemma 4: post-attention, pre- and post-feedforward norms around the sublayers.
    pub sandwich_norms: bool,
    pub attention_bias: bool,
    pub attention_out_bias: bool,
    pub mlp_bias: bool,
    pub layers: Vec<LayerSpec>,
}

#[derive(Clone, Copy, PartialEq)]
enum Family {
    Llama,
    Mistral,
    Qwen3,
    Granite,
    SeedOss,
    Phi3,
    Gemma4,
}

/// Far above any real dimension (the largest L1 one is a 524,288-position context).
const MAX_DIM: usize = 1 << 24;
/// Far above any real decoder depth (the deepest L1 target has 64 layers), so a config alone
/// cannot make the spec allocate much.
const MAX_LAYERS: usize = 1 << 12;

fn unsupported(what: impl std::fmt::Display, layer: Option<usize>) -> TurbonnxError {
    TurbonnxError::Unsupported(match layer {
        Some(n) => format!("unsupported: {what} in layer {n}"),
        None => format!("unsupported: {what} in config"),
    })
}

fn bad(key: &str, why: impl std::fmt::Display) -> TurbonnxError {
    TurbonnxError::Model(format!("config.json: {key} {why}"))
}

/// A config object. An explicit JSON `null` is refused unless `nulls` lists the key: the
/// fields whose transformers class reads `None` as the field's absence. A null that the class
/// maps to a value of its own is read by the caller (`is_null`) before the field.
#[derive(Clone, Copy)]
struct Cfg<'a> {
    map: &'a Map<String, Value>,
    nulls: &'a [&'a str],
    /// The layer an error names (Gemma 4's per-layer dicts).
    at: Option<usize>,
}

impl<'a> Cfg<'a> {
    fn new(map: &'a Map<String, Value>) -> Self {
        Cfg {
            map,
            nulls: &[],
            at: None,
        }
    }

    fn get(&self, key: &str) -> Result<Option<&'a Value>> {
        match self.map.get(key) {
            Some(Value::Null) if self.nulls.contains(&key) => Ok(None),
            Some(Value::Null) => Err(unsupported(format_args!("{key} null"), self.at)),
            v => Ok(v),
        }
    }

    fn is_null(&self, key: &str) -> bool {
        self.map.get(key) == Some(&Value::Null)
    }

    fn usize_or(&self, key: &str, default: Option<usize>) -> Result<usize> {
        match self.get(key)? {
            Some(v) => v
                .as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .ok_or_else(|| bad(key, format_args!("is not a non-negative integer: {v}"))),
            None => default.ok_or_else(|| bad(key, "is missing")),
        }
    }

    /// A size in `1..=MAX_DIM`, so products of a few sizes cannot overflow.
    fn positive(&self, key: &str, default: Option<usize>) -> Result<usize> {
        match self.usize_or(key, default)? {
            0 => Err(bad(key, "must be positive")),
            n if n > MAX_DIM => Err(bad(key, format_args!("{n} is larger than {MAX_DIM}"))),
            n => Ok(n),
        }
    }

    fn opt_usize(&self, key: &str) -> Result<Option<usize>> {
        self.get(key)?.map(|_| self.usize_or(key, None)).transpose()
    }

    fn f64_or(&self, key: &str, default: f64) -> Result<f64> {
        match self.get(key)? {
            Some(v) => v
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| bad(key, format_args!("is not a finite number: {v}"))),
            None => Ok(default),
        }
    }

    fn opt_f64(&self, key: &str) -> Result<Option<f64>> {
        self.get(key)?.map(|_| self.f64_or(key, 0.0)).transpose()
    }

    /// A number the decoder computes with in f32: finite there too, and inside `ok`.
    fn f32_or(&self, key: &str, default: f64, ok: impl Fn(f32) -> bool) -> Result<f32> {
        let v = self.f64_or(key, default)?;
        let x = v as f32;
        if x.is_finite() && ok(x) {
            Ok(x)
        } else {
            Err(unsupported(format_args!("{key} {v}"), None))
        }
    }

    fn bool_or(&self, key: &str, default: bool) -> Result<bool> {
        match self.get(key)? {
            Some(v) => v
                .as_bool()
                .ok_or_else(|| bad(key, format_args!("is not a boolean: {v}"))),
            None => Ok(default),
        }
    }

    fn str_or(&self, key: &str, default: &'a str) -> Result<&'a str> {
        match self.get(key)? {
            Some(v) => v
                .as_str()
                .ok_or_else(|| bad(key, format_args!("is not a string: {v}"))),
            None => Ok(default),
        }
    }

    /// The object at `key`, whose own nulls are read by `nulls`.
    fn object(&self, key: &str, nulls: &'a [&'a str]) -> Result<Option<Cfg<'a>>> {
        match self.get(key)? {
            Some(v) => v
                .as_object()
                .map(|map| {
                    Some(Cfg {
                        map,
                        nulls,
                        at: self.at,
                    })
                })
                .ok_or_else(|| bad(key, format_args!("is not an object: {v}"))),
            None => Ok(None),
        }
    }
}

fn as_object<'a>(v: &'a Value, what: &str) -> Result<Cfg<'a>> {
    v.as_object()
        .map(Cfg::new)
        .ok_or_else(|| bad(what, "is not a JSON object"))
}

/// The decoder spec for `config.json`, dispatched on `architectures[0]`.
pub fn spec_from_config(config: &Value) -> Result<ModelSpec> {
    let top = as_object(config, "config")?;
    let arch = top
        .get("architectures")?
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .ok_or_else(|| bad("architectures", "has no first entry"))?;
    let family = match arch {
        "LlamaForCausalLM" => Family::Llama,
        "MistralForCausalLM" => Family::Mistral,
        "Qwen3ForCausalLM" => Family::Qwen3,
        "GraniteForCausalLM" => Family::Granite,
        "SeedOssForCausalLM" => Family::SeedOss,
        "Phi3ForCausalLM" => Family::Phi3,
        "Gemma4UnifiedForConditionalGeneration" => Family::Gemma4,
        other => return Err(unsupported(format_args!("architecture {other}"), None)),
    };
    let c = if family == Family::Gemma4 {
        // The text decoder of the multimodal checkpoint, run text-only.
        top.object("text_config", nulls(family))?
            .ok_or_else(|| bad("text_config", "is missing"))?
    } else {
        Cfg {
            nulls: nulls(family),
            ..top
        }
    };
    build(arch, family, &c)
}

/// The top-level fields whose null transformers reads as absent, per config class.
fn nulls(family: Family) -> &'static [&'static str] {
    match family {
        Family::Llama | Family::Mistral | Family::Granite => &[
            "head_dim",
            "rope_scaling",
            "rope_parameters",
            "partial_rotary_factor",
            "original_max_position_embeddings",
        ],
        Family::Qwen3 => &[
            "layer_types",
            "rope_scaling",
            "rope_parameters",
            "partial_rotary_factor",
            "original_max_position_embeddings",
        ],
        Family::SeedOss => &[
            "rope_scaling",
            "rope_parameters",
            "partial_rotary_factor",
            "original_max_position_embeddings",
        ],
        Family::Phi3 => &[
            "head_dim",
            "sliding_window",
            "rope_scaling",
            "rope_parameters",
        ],
        Family::Gemma4 => &[
            "layer_types",
            "rope_parameters",
            "num_global_key_value_heads",
            "final_logit_softcapping",
            "use_bidirectional_attention",
            "hidden_size_per_layer_input",
            "enable_moe_block",
            "rope_theta",
            "partial_rotary_factor",
            "original_max_position_embeddings",
        ],
    }
}

fn build(arch: &str, family: Family, c: &Cfg) -> Result<ModelSpec> {
    let gemma = family == Family::Gemma4;
    let hidden_size = c.positive("hidden_size", None)?;
    let n_heads = c.positive("num_attention_heads", None)?;
    let n_layers = c.positive("num_hidden_layers", None)?;
    if n_layers > MAX_LAYERS {
        return Err(bad(
            "num_hidden_layers",
            format_args!("{n_layers} is larger than {MAX_LAYERS}"),
        ));
    }
    let vocab_size = c.positive("vocab_size", None)?;
    let intermediate_size = c.positive("intermediate_size", None)?;
    // Absent is the class default; an explicit null is one kv head per head (the config's
    // __post_init__), except where the class types the field `int` and refuses the null.
    let mapped_kv = !matches!(family, Family::Mistral | Family::Gemma4);
    let n_kv_heads = if mapped_kv && c.is_null("num_key_value_heads") {
        n_heads
    } else {
        let default_kv = match family {
            Family::Qwen3 => 32,
            Family::Mistral | Family::SeedOss => 8,
            Family::Gemma4 => 4,
            _ => n_heads,
        };
        c.positive("num_key_value_heads", Some(default_kv))?
    };
    // SeedOssConfig: a null head_dim is hidden_size / num_attention_heads.
    let head_dim = if family == Family::SeedOss && c.is_null("head_dim") {
        hidden_size / n_heads
    } else {
        let default_head_dim = match family {
            Family::Qwen3 | Family::SeedOss => 128,
            Family::Gemma4 => 256,
            _ => hidden_size / n_heads,
        };
        c.positive("head_dim", Some(default_head_dim))?
    };
    let max_pos = c.positive(
        "max_position_embeddings",
        Some(match family {
            Family::Llama | Family::Granite => 2048,
            Family::Mistral => 131_072,
            Family::Qwen3 => 32_768,
            Family::SeedOss => 524_288,
            Family::Phi3 => 4096,
            Family::Gemma4 => 262_144,
        }),
    )?;
    let eps_default = if family == Family::Phi3 { 1e-5 } else { 1e-6 };
    let rms_norm_eps = c.f32_or("rms_norm_eps", eps_default, |x| x >= 0.0)?;
    let (act_key, act_default) = if gemma {
        ("hidden_activation", "gelu_pytorch_tanh")
    } else {
        ("hidden_act", "silu")
    };
    let activation = match c.str_or(act_key, act_default)? {
        "silu" | "swish" => Activation::Silu,
        "gelu_pytorch_tanh" => Activation::GeluTanh,
        "gelu" => Activation::GeluErf,
        other => return Err(unsupported(format_args!("activation {other}"), None)),
    };
    let tie_word_embeddings = c.bool_or("tie_word_embeddings", gemma)?;
    let has_bias = matches!(
        family,
        Family::Llama | Family::Qwen3 | Family::Granite | Family::SeedOss | Family::Gemma4
    );
    let attention_bias = has_bias && c.bool_or("attention_bias", family == Family::SeedOss)?;
    let attention_out_bias = if family == Family::SeedOss {
        c.bool_or("attention_out_bias", false)?
    } else {
        attention_bias
    };
    let mlp_bias = matches!(family, Family::Llama | Family::Granite | Family::SeedOss)
        && c.bool_or("mlp_bias", false)?;

    if gemma {
        refuse_gemma_extras(c)?;
    }
    let windows = windows(family, c, n_layers)?;

    let granite = family == Family::Granite;
    let multiplier = |key: &str| -> Result<Option<f32>> {
        Ok(if granite {
            // logits are divided by logits_scaling.
            Some(c.f32_or(key, 1.0, |x| x.is_normal() || key != "logits_scaling")?)
        } else {
            None
        })
    };
    let embed_scale = if gemma {
        // transformers: torch.tensor(hidden_size ** 0.5) in f32.
        Some((hidden_size as f64).sqrt() as f32)
    } else {
        multiplier("embedding_multiplier")?
    };
    let attention_multiplier = multiplier("attention_multiplier")?;

    let mut layers = Vec::with_capacity(n_layers);
    let gemma_layers = if gemma {
        Some(gemma_per_layer(c, &windows, head_dim, n_kv_heads)?)
    } else {
        None
    };
    for (i, (window, layer_type)) in windows.iter().enumerate() {
        let (head_dim, n_kv_heads) = match &gemma_layers {
            Some(per_layer) => per_layer[i],
            None => (head_dim, n_kv_heads),
        };
        if !n_heads.is_multiple_of(n_kv_heads) {
            return Err(bad(
                "num_key_value_heads",
                format_args!("{n_kv_heads} does not divide num_attention_heads {n_heads}"),
            ));
        }
        let rope = rope(family, c, layer_type, i, head_dim, max_pos)?;
        let attn_scale = match (attention_multiplier, gemma) {
            (Some(m), _) => m,
            (None, true) => 1.0,
            (None, false) => (head_dim as f64).powf(-0.5) as f32,
        };
        let full_gemma = gemma && window.is_none();
        layers.push(LayerSpec {
            head_dim,
            n_kv_heads,
            window: *window,
            rope: rope.0,
            rope_theta: rope.1,
            rotary_dim: rope.2,
            attn_scale,
            qk_norm: matches!(family, Family::Qwen3 | Family::Gemma4),
            v_norm: gemma,
            k_eq_v: full_gemma && c.bool_or("attention_k_eq_v", false)?,
            layer_scalar: gemma,
        });
    }

    Ok(ModelSpec {
        architecture: arch.to_string(),
        prefix: if gemma {
            "model.language_model."
        } else {
            "model."
        },
        skipped_prefixes: if gemma {
            &[
                "model.vision_embedder",
                "model.embed_vision",
                "model.embed_audio",
            ]
        } else {
            &[]
        },
        vocab_size,
        hidden_size,
        intermediate_size,
        n_heads,
        max_position_embeddings: max_pos,
        rms_norm_eps,
        activation,
        embed_scale,
        residual_multiplier: multiplier("residual_multiplier")?,
        logits_scaling: multiplier("logits_scaling")?,
        final_logit_softcap: match gemma && c.get("final_logit_softcapping")?.is_some() {
            true => Some(c.f32_or("final_logit_softcapping", 0.0, |x| x.is_normal() && x > 0.0)?),
            false => None,
        },
        tie_word_embeddings,
        fused_qkv_gate_up: family == Family::Phi3,
        sandwich_norms: gemma,
        attention_bias,
        attention_out_bias,
        mlp_bias,
        layers,
    })
}

const FULL: &str = "full_attention";
const SLIDING: &str = "sliding_attention";

/// Each layer's window and transformers layer type, from the family's rule.
fn windows(family: Family, c: &Cfg, n_layers: usize) -> Result<Vec<(Option<usize>, &'static str)>> {
    let explicit = |c: &Cfg| -> Result<Option<Vec<String>>> {
        let Some(v) = c.get("layer_types")? else {
            return Ok(None);
        };
        let list = v
            .as_array()
            .and_then(|a| {
                a.iter()
                    .map(|t| t.as_str().map(str::to_string))
                    .collect::<Option<Vec<_>>>()
            })
            .ok_or_else(|| bad("layer_types", "is not a list of strings"))?;
        if list.len() != n_layers {
            return Err(bad(
                "layer_types",
                format_args!("has {} entries for {n_layers} layers", list.len()),
            ));
        }
        Ok(Some(list))
    };
    let typed = |types: Vec<String>, window: Option<usize>| {
        types
            .into_iter()
            .enumerate()
            .map(|(i, t)| match (t.as_str(), window) {
                (FULL, _) => Ok((None, FULL)),
                (SLIDING, Some(w)) => Ok((Some(w), SLIDING)),
                (SLIDING, None) => Err(unsupported(
                    "sliding layer without a sliding_window",
                    Some(i),
                )),
                (other, _) => Err(unsupported(format_args!("layer type {other}"), Some(i))),
            })
            .collect::<Result<Vec<_>>>()
    };
    let positive_window = |w: Option<usize>| match w {
        Some(0) => Err(bad("sliding_window", "must be positive")),
        w => Ok(w),
    };
    match family {
        Family::Llama | Family::Granite | Family::SeedOss => Ok(vec![(None, FULL); n_layers]),
        Family::Mistral | Family::Phi3 => {
            let window = match c.map.get("sliding_window") {
                // MistralConfig's class default; Phi3Config's is None, and both read null as None.
                None if family == Family::Mistral => Some(4096),
                Some(Value::Null) => None,
                _ => c.opt_usize("sliding_window")?,
            };
            let window = positive_window(window)?;
            Ok(vec![
                (window, if window.is_some() { SLIDING } else { FULL });
                n_layers
            ])
        }
        Family::Qwen3 => {
            // Qwen3Config reads a null sliding_window as no window.
            let window = if c.bool_or("use_sliding_window", false)? && !c.is_null("sliding_window")
            {
                positive_window(Some(c.usize_or("sliding_window", Some(4096))?))?
            } else {
                None
            };
            let types = match explicit(c)? {
                Some(t) => t,
                None => {
                    let from = c.usize_or("max_window_layers", Some(28))?;
                    (0..n_layers)
                        .map(|i| {
                            if window.is_some() && i >= from {
                                SLIDING
                            } else {
                                FULL
                            }
                            .to_string()
                        })
                        .collect()
                }
            };
            typed(types, window)
        }
        Family::Gemma4 => {
            let window = positive_window(Some(c.usize_or("sliding_window", Some(1024))?))?;
            let mut types = match explicit(c)? {
                Some(t) => t,
                None => (0..n_layers)
                    .map(|i| if (i + 1) % 6 == 0 { FULL } else { SLIDING }.to_string())
                    .collect(),
            };
            // Gemma4UnifiedTextConfig forces the last layer to full attention.
            if let Some(last) = types.last_mut() {
                *last = FULL.to_string();
            }
            typed(types, window)
        }
    }
}

fn refuse_gemma_extras(c: &Cfg) -> Result<()> {
    let per_layer_input = c.usize_or("hidden_size_per_layer_input", Some(0))?;
    if per_layer_input > 0 {
        return Err(unsupported(
            format_args!("per-layer embeddings (hidden_size_per_layer_input {per_layer_input})"),
            None,
        ));
    }
    let shared = c.usize_or("num_kv_shared_layers", Some(0))?;
    if shared > 0 {
        return Err(unsupported(
            format_args!("kv-shared layers (num_kv_shared_layers {shared})"),
            None,
        ));
    }
    if c.bool_or("enable_moe_block", false)? {
        return Err(unsupported("enable_moe_block", None));
    }
    let bidirectional = c.str_or("use_bidirectional_attention", "vision")?;
    if bidirectional != "vision" {
        // "vision" only changes the mask between image tokens; text-only is causal.
        return Err(unsupported(
            format_args!("use_bidirectional_attention {bidirectional}"),
            None,
        ));
    }
    Ok(())
}

/// Gemma 4's per-layer (head_dim, kv heads): `per_layer_config` overrides when the config
/// carries one (as transformers saves it), else full layers take `global_head_dim` (default 512)
/// and, with `attention_k_eq_v`, `num_global_key_value_heads`.
fn gemma_per_layer(
    c: &Cfg,
    windows: &[(Option<usize>, &str)],
    head_dim: usize,
    n_kv_heads: usize,
) -> Result<Vec<(usize, usize)>> {
    let mut out = vec![(head_dim, n_kv_heads); windows.len()];
    // transformers stores a null per_layer_config as no overrides at all.
    if c.is_null("per_layer_config") {
        return Ok(out);
    }
    if let Some(per_layer) = c.object("per_layer_config", &[])? {
        for (key, overrides) in per_layer.map {
            let i: usize = key
                .parse()
                .ok()
                .filter(|&i| i < windows.len())
                .ok_or_else(|| {
                    bad(
                        "per_layer_config",
                        format_args!("has a bad layer index {key}"),
                    )
                })?;
            if overrides.is_null() {
                return Err(unsupported(
                    format_args!("per_layer_config {key} null"),
                    Some(i),
                ));
            }
            let o = Cfg {
                at: Some(i),
                ..as_object(overrides, "per_layer_config entry")?
            };
            for k in o.map.keys() {
                if k != "head_dim" && k != "num_key_value_heads" {
                    return Err(unsupported(format_args!("per_layer_config {k}"), Some(i)));
                }
            }
            out[i] = (
                o.positive("head_dim", Some(head_dim))?,
                o.positive("num_key_value_heads", Some(n_kv_heads))?,
            );
        }
        return Ok(out);
    }
    let global_head_dim = c.positive("global_head_dim", Some(512))?;
    let global_kv = match c.get("num_global_key_value_heads")? {
        Some(_) if c.bool_or("attention_k_eq_v", false)? => {
            c.positive("num_global_key_value_heads", None)?
        }
        _ => n_kv_heads,
    };
    for (o, (window, _)) in out.iter_mut().zip(windows) {
        if window.is_none() {
            *o = (global_head_dim, global_kv);
        }
    }
    Ok(out)
}

/// (kind, theta, rotary_dim) for one layer, after transformers' `convert_rope_params_to_dict`:
/// a non-empty `rope_scaling` wins over `rope_parameters`; `rope_theta` and
/// `partial_rotary_factor` fall back to the top level; Gemma 4 nests one dict per layer type.
fn rope(
    family: Family,
    c: &Cfg,
    layer_type: &str,
    layer: usize,
    head_dim: usize,
    max_pos: usize,
) -> Result<(RopeKind, f64, usize)> {
    let empty = Map::new();
    let gemma_defaults;
    let scaling = c.object("rope_scaling", &[])?.filter(|s| !s.map.is_empty());
    let params = match scaling {
        Some(s) => Some(s),
        None => c.object("rope_parameters", &[])?,
    };
    // Gemma 4 errors name the layer; the loop meets the first layer of each type first.
    let params = if family == Family::Gemma4 {
        let outer = match params {
            Some(p) => p,
            None => {
                // Gemma4UnifiedTextConfig's default for an absent or null rope_parameters.
                gemma_defaults = json!({
                    "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
                    "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25,
                        "rope_theta": 1_000_000.0},
                });
                as_object(&gemma_defaults, "rope_parameters")?
            }
        };
        Cfg {
            at: Some(layer),
            ..outer
        }
        .object(layer_type, &[])?
        .ok_or_else(|| bad("rope_parameters", format_args!("has no {layer_type} entry")))?
    } else {
        params.unwrap_or(Cfg::new(&empty))
    };
    let at = params.at;
    let rope_type = match params.get("rope_type")? {
        Some(_) => params.str_or("rope_type", "default")?,
        None => params.str_or("type", "default")?,
    };
    // The dict's nulls transformers reads as absent: yarn's optional numbers, and
    // partial_rotary_factor where only Phi-3 and Gemma 4 read it from the dict.
    let partial_ignored = !matches!(family, Family::Phi3 | Family::Gemma4);
    let params = Cfg {
        nulls: match (rope_type == "yarn", partial_ignored) {
            (true, true) => &[
                "factor",
                "attention_factor",
                "mscale",
                "mscale_all_dim",
                "beta_fast",
                "beta_slow",
                "partial_rotary_factor",
            ],
            (true, false) => &[
                "factor",
                "attention_factor",
                "mscale",
                "mscale_all_dim",
                "beta_fast",
                "beta_slow",
            ],
            (false, true) => &["partial_rotary_factor"],
            (false, false) => &[],
        },
        ..params
    };
    // The rope table is built and applied in f32: each number must stay finite there, and be a
    // normal number > 0 where it divides or is a logarithm's argument.
    let in_f32 = |key: &str, v: f64, positive: bool| -> Result<f64> {
        let x = v as f32;
        if x.is_finite() && (!positive || (x.is_normal() && x > 0.0)) {
            Ok(v)
        } else {
            Err(unsupported(format_args!("{key} {v}"), at))
        }
    };
    let opt_in_f32 = |key: &str, positive: bool| -> Result<Option<f64>> {
        params
            .opt_f64(key)?
            .map(|v| in_f32(key, v, positive))
            .transpose()
    };
    let theta = match params.get("rope_theta")? {
        Some(_) => params.f64_or("rope_theta", 0.0)?,
        None => c.f64_or("rope_theta", 10_000.0)?,
    };
    let theta = in_f32("rope_theta", theta, true)?;
    let partial = match params.get("partial_rotary_factor")? {
        Some(_) => params.f64_or("partial_rotary_factor", 1.0)?,
        None => c.f64_or("partial_rotary_factor", 1.0)?,
    };
    // A fraction of the head; this also keeps the rotary sizes below within head_dim.
    if !(partial > 0.0 && partial <= 1.0) {
        return Err(bad(
            "partial_rotary_factor",
            format_args!("{partial} is not in (0, 1]"),
        ));
    }
    // transformers: `int(head_dim * partial_rotary_factor)`.
    let scaled_dim = (head_dim as f64 * partial) as usize;
    let partial_refused = || unsupported(format_args!("partial_rotary_factor {partial}"), at);
    // A top-level original_max_position_embeddings wins over the dict's (Phi-3's exception in
    // standardize_rope_params), then the dict's, then max_position_embeddings. A top-level null
    // is put in the dict when the dict has none, where transformers then fails on it.
    let original = || -> Result<usize> {
        const KEY: &str = "original_max_position_embeddings";
        match c.opt_usize(KEY)? {
            Some(n) => Ok(n),
            None if c.is_null(KEY) && params.get(KEY)?.is_none() => {
                Err(unsupported(format_args!("{KEY} null"), at))
            }
            None => params.usize_or(KEY, Some(max_pos)),
        }
    };
    let required =
        |key: &str| -> Result<f64> { opt_in_f32(key, true)?.ok_or_else(|| bad(key, "is missing")) };
    let beta = |key: &str| -> Result<Option<f64>> {
        match params.opt_f64(key)? {
            Some(0.0) => Ok(Some(0.0)),
            _ => opt_in_f32(key, true),
        }
    };
    // dynamic (NTK) and longrope are not ported.
    if !matches!(
        rope_type,
        "default" | "linear" | "llama3" | "yarn" | "proportional"
    ) {
        return Err(unsupported(format_args!("rope_type {rope_type}"), at));
    }
    let kind = match rope_type {
        "default" if partial == 1.0 => (RopeKind::Default, head_dim),
        // Only Phi-3 slices the rotary part out of each head; Llama-style models would fail to
        // broadcast and Gemma 4's default rope ignores the factor.
        "default" if family == Family::Phi3 && scaled_dim < head_dim => {
            (RopeKind::Partial, scaled_dim)
        }
        "default" => return Err(partial_refused()),
        _ if family == Family::Phi3 => {
            // Phi3Config accepts only default and longrope (and renames yarn to longrope).
            let shown = if rope_type == "yarn" {
                "longrope"
            } else {
                rope_type
            };
            return Err(unsupported(format_args!("rope_type {shown}"), at));
        }
        "proportional" => {
            // transformers: rope_angles = int(partial_rotary_factor * head_dim // 2).
            let angles = (partial * head_dim as f64 / 2.0).floor() as usize;
            let factor = opt_in_f32("factor", true)?.unwrap_or(1.0);
            (RopeKind::Proportional { factor }, 2 * angles)
        }
        _ if partial != 1.0 => return Err(partial_refused()),
        "linear" => (
            RopeKind::Linear {
                factor: required("factor")?,
            },
            head_dim,
        ),
        "llama3" => (
            RopeKind::Llama3 {
                factor: required("factor")?,
                low_freq_factor: required("low_freq_factor")?,
                high_freq_factor: required("high_freq_factor")?,
                original_max_position_embeddings: original()?,
            },
            head_dim,
        ),
        // yarn_apply_mscale (mscale_all_dim folded into the softmax scale) is only called by
        // MLA models, none of which are in this table.
        "yarn" => (
            RopeKind::Yarn {
                factor: opt_in_f32("factor", true)?,
                original_max_position_embeddings: original()?,
                // 0 means the default, as None does.
                beta_fast: beta("beta_fast")?,
                beta_slow: beta("beta_slow")?,
                attention_factor: opt_in_f32("attention_factor", false)?,
                mscale: opt_in_f32("mscale", false)?,
                mscale_all_dim: opt_in_f32("mscale_all_dim", false)?,
                // A null truncate is falsy in transformers: no truncation.
                truncate: !params.is_null("truncate") && params.bool_or("truncate", true)?,
            },
            head_dim,
        ),
        other => return Err(unsupported(format_args!("rope_type {other}"), at)),
    };
    Ok((kind.0, theta, kind.1))
}
