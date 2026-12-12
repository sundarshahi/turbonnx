use std::collections::BTreeMap;
use std::path::Path;

use safetensors::Dtype;
use safetensors::tensor::TensorView;
use serde_json::json;
use sha2::Digest;
use turbonnx_llm::{
    Control, Decoder, KvCache, Message, ModelFingerprint, Sampler, SamplerConfig, Stop,
    StopStrings, ThinkBudget, Tokenizer, TurbonnxError,
};

fn greedy() -> SamplerConfig {
    SamplerConfig {
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        min_p: 0.0,
        repetition_penalty: 1.0,
        seed: 0,
    }
}

#[test]
fn greedy_sampler_is_argmax() {
    let mut s = Sampler::new(greedy()).unwrap();
    assert_eq!(s.sample(&[0.1, 3.0, -2.0, 2.9], &[]), 1);
    // The first of tied maxima, as torch.argmax; NaN is never picked.
    assert_eq!(s.sample(&[f32::NAN, 5.0, 5.0, 1.0], &[]), 1);
    // A repetition penalty applies before the argmax, as in transformers.
    let mut s = Sampler::new(SamplerConfig {
        repetition_penalty: 2.0,
        ..greedy()
    })
    .unwrap();
    assert_eq!(s.sample(&[0.1, 3.0, -2.0, 2.9], &[1]), 3);
    // A negative logit is multiplied, pushing it further down.
    assert_eq!(s.sample(&[-1.0, -1.5], &[0]), 1);
    // A token repeated in the history is penalised once.
    assert_eq!(s.sample(&[0.1, 3.0, -2.0, 1.0], &[1, 1]), 1);
}

fn sampled(cfg: SamplerConfig, logits: &[f32], n: usize) -> Vec<u32> {
    let mut s = Sampler::new(cfg).unwrap();
    (0..n).map(|_| s.sample(logits, &[])).collect()
}

fn hot(seed: u64) -> SamplerConfig {
    SamplerConfig {
        temperature: 1.0,
        seed,
        ..greedy()
    }
}

#[test]
fn seeded_sampler_reproducible() {
    let logits: Vec<f32> = (0..50).map(|i| ((i * 7) % 11) as f32 * 0.3).collect();
    let a = sampled(hot(42), &logits, 100);
    assert_eq!(a, sampled(hot(42), &logits, 100));
    assert_ne!(a, sampled(hot(43), &logits, 100));
    // Not stuck on one token: flat-ish logits spread the draws.
    let distinct: std::collections::BTreeSet<_> = a.iter().collect();
    assert!(distinct.len() > 10, "{distinct:?}");
}

#[test]
fn top_p_excludes_tail() {
    // softmax: tokens 0 and 1 hold ~0.88 between them; with top_p 0.8 only they survive.
    let logits = [3.0f32, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let cfg = SamplerConfig {
        top_p: 0.8,
        ..hot(7)
    };
    let draws = sampled(cfg, &logits, 2000);
    assert!(draws.iter().all(|&t| t < 2), "tail sampled");
    assert!(draws.contains(&0) && draws.contains(&1));
    // Without top_p the tail does appear.
    assert!(sampled(hot(7), &logits, 2000).iter().any(|&t| t >= 2));
}

#[test]
fn top_k_and_min_p_cut_the_tail() {
    let logits = [1.0f32, 0.9, 0.8, 0.7, 0.6, -3.0];
    let k2 = sampled(SamplerConfig { top_k: 2, ..hot(1) }, &logits, 1000);
    assert!(k2.iter().all(|&t| t < 2) && k2.contains(&1));
    // min_p 0.5: keep tokens with p >= 0.5 * p_max; exp(-3 - 1) is far below.
    let mp = sampled(
        SamplerConfig {
            min_p: 0.5,
            ..hot(1)
        },
        &logits,
        1000,
    );
    assert!(mp.iter().all(|&t| t != 5) && mp.contains(&4));
}

#[test]
fn bad_sampler_settings_are_errors() {
    for cfg in [
        SamplerConfig {
            temperature: -1.0,
            ..greedy()
        },
        SamplerConfig {
            temperature: f32::NAN,
            ..greedy()
        },
        SamplerConfig {
            top_p: 0.0,
            ..greedy()
        },
        SamplerConfig {
            min_p: 1.5,
            ..greedy()
        },
        SamplerConfig {
            repetition_penalty: 0.0,
            ..greedy()
        },
    ] {
        assert!(Sampler::new(cfg).is_err(), "{cfg:?}");
    }
}

// A tiny Llama checkpoint written by hand: hidden 8, 2 layers, 2 heads of 4 (1 kv head), vocab 16.
const H: usize = 8;
const VOCAB: usize = 16;
const INTER: usize = 12;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.8
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next()).collect()
    }
}

type Tensors = BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>;

fn f32_tensor(shape: Vec<usize>, v: &[f32]) -> (Dtype, Vec<usize>, Vec<u8>) {
    (
        Dtype::F32,
        shape,
        v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    )
}

fn llama_tensors(tied: bool) -> Tensors {
    let mut rng = Rng(11);
    let mut t = Tensors::new();
    let mut put = |name: String, shape: Vec<usize>, rng: &mut Rng| {
        let n = shape.iter().product();
        t.insert(name, f32_tensor(shape, &rng.vec(n)));
    };
    put("model.embed_tokens.weight".into(), vec![VOCAB, H], &mut rng);
    put("model.norm.weight".into(), vec![H], &mut rng);
    if !tied {
        put("lm_head.weight".into(), vec![VOCAB, H], &mut rng);
    }
    for l in 0..2 {
        let p = format!("model.layers.{l}.");
        put(format!("{p}input_layernorm.weight"), vec![H], &mut rng);
        put(
            format!("{p}post_attention_layernorm.weight"),
            vec![H],
            &mut rng,
        );
        put(format!("{p}self_attn.q_proj.weight"), vec![8, H], &mut rng);
        put(format!("{p}self_attn.k_proj.weight"), vec![4, H], &mut rng);
        put(format!("{p}self_attn.v_proj.weight"), vec![4, H], &mut rng);
        put(format!("{p}self_attn.o_proj.weight"), vec![H, 8], &mut rng);
        put(format!("{p}mlp.gate_proj.weight"), vec![INTER, H], &mut rng);
        put(format!("{p}mlp.up_proj.weight"), vec![INTER, H], &mut rng);
        put(format!("{p}mlp.down_proj.weight"), vec![H, INTER], &mut rng);
    }
    t
}

fn write_model(dir: &Path, tensors: &Tensors, tied: bool) {
    let config = json!({
        "architectures": ["LlamaForCausalLM"], "hidden_size": H, "intermediate_size": INTER,
        "num_hidden_layers": 2, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        "vocab_size": VOCAB, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "max_position_embeddings": 64, "rope_theta": 10000.0, "tie_word_embeddings": tied
    });
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let vocab: serde_json::Map<String, serde_json::Value> =
        (0..VOCAB).map(|i| (format!("w{i}"), json!(i))).collect();
    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null, "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "w0"}
    });
    std::fs::write(dir.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    std::fs::write(
        dir.join("tokenizer_config.json"),
        json!({"eos_token": "w1", "tokenizer_class": "TokenizersBackend"}).to_string(),
    )
    .unwrap();
    let views: Vec<(String, TensorView)> = tensors
        .iter()
        .map(|(n, (d, s, b))| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()))
        .collect();
    safetensors::serialize_to_file(views, None, &dir.join("model.safetensors")).unwrap();
}

fn model(tensors: &Tensors, tied: bool) -> (tempfile::TempDir, turbonnx_llm::Result<Decoder>) {
    let dir = tempfile::tempdir().unwrap();
    write_model(dir.path(), tensors, tied);
    let decoder = Decoder::load(dir.path());
    (dir, decoder)
}

/// `model` with `patch`'s keys set in config.json.
fn model_with(
    tensors: &Tensors,
    patch: serde_json::Value,
) -> (tempfile::TempDir, turbonnx_llm::Result<Decoder>) {
    let dir = tempfile::tempdir().unwrap();
    write_model(dir.path(), tensors, false);
    let path = dir.path().join("config.json");
    let mut config: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    for (k, v) in patch.as_object().unwrap() {
        config[k] = v.clone();
    }
    std::fs::write(&path, config.to_string()).unwrap();
    let decoder = Decoder::load(dir.path());
    (dir, decoder)
}

fn load_error(tensors: &Tensors, tied: bool) -> TurbonnxError {
    match model(tensors, tied).1 {
        Err(e) => e,
        Ok(_) => panic!("expected the model to be refused"),
    }
}

#[test]
fn decode_steps_match_one_prefill() {
    let (_dir, decoder) = model(&llama_tensors(false), false);
    let decoder = decoder.unwrap();
    let ids = [3u32, 7, 1, 12, 5, 9];

    let mut names = Vec::new();
    let mut cache = KvCache::new(&decoder);
    let mut hook = |name: &str, v: &[f32]| names.push((name.to_string(), v.len()));
    let full = decoder.forward(&ids, &mut cache, Some(&mut hook)).unwrap();
    assert_eq!(cache.len(), ids.len());
    assert_eq!(
        names,
        [
            ("embed".to_string(), 6 * H),
            ("layer.0".to_string(), 6 * H),
            ("layer.1".to_string(), 6 * H),
            ("final_norm".to_string(), 6 * H),
            ("logits".to_string(), VOCAB),
        ]
    );

    let mut cache = KvCache::new(&decoder);
    decoder.forward(&ids[..2], &mut cache, None).unwrap();
    let mut last = Vec::new();
    for &id in &ids[2..] {
        last = decoder.forward(&[id], &mut cache, None).unwrap();
    }
    assert_eq!(cache.len(), ids.len());
    let worst = full
        .iter()
        .zip(&last)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(worst < 1e-5, "prefill vs decode differ by {worst}");
}

#[test]
fn bad_ids_are_errors_and_leave_the_cache_alone() {
    let (_dir, decoder) = model(&llama_tensors(false), false);
    let decoder = decoder.unwrap();
    let mut cache = KvCache::new(&decoder);
    decoder.forward(&[2, 3], &mut cache, None).unwrap();
    assert!(matches!(
        decoder.forward(&[], &mut cache, None),
        Err(TurbonnxError::Shape(_))
    ));
    match decoder.forward(&[4, VOCAB as u32], &mut cache, None) {
        Err(TurbonnxError::Model(m)) => assert!(m.contains("16"), "{m}"),
        other => panic!("expected Model error, got {other:?}"),
    }
    assert_eq!(cache.len(), 2);
    // Past max_position_embeddings (64) forward refuses before running anything.
    let long = vec![3u32; 63];
    assert!(decoder.forward(&long, &mut cache, None).is_err());
    assert_eq!(cache.len(), 2);
    decoder.forward(&[5], &mut cache, None).unwrap();
    assert_eq!(cache.len(), 3);
}

/// An error part-way through a forward rolls back the keys and values already appended: a
/// token whose embedding is infinite runs through every layer, then fails on its logits.
#[test]
fn a_failed_forward_rolls_the_cache_back() {
    let mut t = llama_tensors(false);
    let embed = &mut t.get_mut("model.embed_tokens.weight").unwrap().2;
    for b in embed[15 * H * 4..].as_chunks_mut::<4>().0 {
        *b = f32::INFINITY.to_le_bytes();
    }
    let (_dir, a) = model(&t, false);
    let a = a.unwrap();

    let mut cache = KvCache::new(&a);
    a.forward(&[2, 3], &mut cache, None).unwrap();
    assert!(matches!(
        a.forward(&[15], &mut cache, None),
        Err(TurbonnxError::Model(_))
    ));
    assert_eq!(cache.ids(), [2, 3]);
    let after = a.forward(&[4], &mut cache, None).unwrap();
    let clean = a.forward(&[2, 3, 4], &mut KvCache::new(&a), None).unwrap();
    let worst = after
        .iter()
        .zip(&clean)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    assert!(worst < 1e-5, "logits after the rollback differ by {worst}");
}

/// A cache built for another model is refused, even when its rows would happen to line up:
/// two kv heads of 4 hold twice as many values per position as this model's one.
#[test]
fn a_cache_from_another_model_is_refused() {
    let (_dir, a) = model(&llama_tensors(false), false);
    let a = a.unwrap();
    let mut t = llama_tensors(false);
    let mut rng = Rng(5);
    for l in 0..2 {
        for proj in ["k_proj", "v_proj"] {
            t.insert(
                format!("model.layers.{l}.self_attn.{proj}.weight"),
                f32_tensor(vec![8, H], &rng.vec(8 * H)),
            );
        }
    }
    let (_dir2, b) = model_with(&t, json!({"num_key_value_heads": 2}));
    let b = b.unwrap();

    let mut cache = KvCache::new(&b);
    b.forward(&[2, 3], &mut cache, None).unwrap();
    match a.forward(&[4], &mut cache, None) {
        Err(TurbonnxError::Shape(m)) => assert!(m.contains("another model"), "{m}"),
        other => panic!("expected Shape error, got {other:?}"),
    }
    assert_eq!(cache.ids(), [2, 3]);
}

/// Generation that reaches max_position_embeddings stops with that reason and keeps its tokens.
#[test]
fn generate_stops_at_max_position() {
    let (dir, _) = model_with(&llama_tensors(false), json!({"max_position_embeddings": 6}));
    // No end-of-sequence id, so only the position limit can stop it early.
    std::fs::write(
        dir.path().join("generation_config.json"),
        r#"{"eos_token_id": []}"#,
    )
    .unwrap();
    let decoder = Decoder::load(dir.path()).unwrap();
    let mut sampler = Sampler::new(greedy()).unwrap();
    let out = decoder
        .generate(&[3, 4, 5, 6], 5, &mut sampler, |_| Ok(()))
        .unwrap();
    assert_eq!(out.ids.len(), 3);
    assert_eq!(out.stop, Stop::MaxPosition);
    let out = decoder
        .generate(&[3, 4, 5, 6], 2, &mut sampler, |_| Ok(()))
        .unwrap();
    assert_eq!((out.ids.len(), out.stop), (2, Stop::MaxTokens));
    // A prompt that is already too long is refused before anything runs.
    match decoder.generate(&[3; 7], 1, &mut sampler, |_| Ok(())) {
        Err(TurbonnxError::Shape(m)) => assert_eq!(
            m,
            "7 tokens after position 0 would pass max_position_embeddings 6"
        ),
        other => panic!("expected Shape error, got {other:?}"),
    }
}

/// generate sizes the cache once for the prompt and every new token, instead of letting the
/// rows double (up to twice the memory) as they grow.
#[test]
fn generate_reserves_the_cache_once() {
    let (dir, _) = model_with(&llama_tensors(false), json!({}));
    std::fs::write(
        dir.path().join("generation_config.json"),
        r#"{"eos_token_id": []}"#,
    )
    .unwrap();
    let decoder = Decoder::load(dir.path()).unwrap();
    let mut cache = KvCache::new(&decoder);
    let mut sampler = Sampler::new(greedy()).unwrap();
    decoder
        .generate_with_cache(&[3, 4, 5], 6, &mut sampler, &mut cache, |_| Ok(()))
        .unwrap();
    assert_eq!(cache.len(), 8);
    assert_eq!(cache.capacity(), 9);
}

/// A chat keeps its cache across turns, as `turbonnx chat` does: each turn renders the whole
/// conversation, keeps the cached positions the render starts with and runs only the rest. The
/// ids equal a fresh run of the same render, and so do the logits up to prefill-vs-decode
/// rounding.
#[test]
fn chat_turns_reuse_the_cache() {
    let dir = tempfile::tempdir().unwrap();
    write_model(dir.path(), &llama_tensors(false), false);
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{% for m in messages %}{{ 'w2' if m.role == 'user' else 'w3' }} {{ m.content }} w4 \
         {% endfor %}{% if add_generation_prompt %}w3{% endif %}",
    )
    .unwrap();
    let decoder = Decoder::load(dir.path()).unwrap();
    let (tok, template) = (
        decoder.tokenizer().unwrap(),
        decoder.chat_template().unwrap(),
    );

    let mut messages = vec![Message::new("user", "w7 w8")];
    let mut cache = KvCache::new(&decoder);
    for (turn, next_user) in ["w9 w10", "w11", "w12 w13 w14"].into_iter().enumerate() {
        let ids = tok
            .encode(&template.render(&messages, true, None).unwrap(), false)
            .unwrap();
        let held = cache.ids().to_vec();
        let mut sampler = Sampler::new(greedy()).unwrap();
        let chat = decoder
            .generate_with_cache(&ids, 4, &mut sampler, &mut cache, |_| Ok(()))
            .unwrap();
        let mut sampler = Sampler::new(greedy()).unwrap();
        let fresh = decoder.generate(&ids, 4, &mut sampler, |_| Ok(())).unwrap();
        assert_eq!(chat.ids, fresh.ids, "turn {turn}");

        let common = held.iter().zip(&ids).take_while(|(a, b)| a == b).count();
        assert_eq!(chat.reused, common.min(ids.len() - 1), "turn {turn}");
        assert!(
            turn == 0 || chat.reused > 0,
            "turn {turn} ran everything again"
        );
        let all: Vec<u32> = ids.iter().chain(&chat.ids).copied().collect();
        assert_eq!(cache.ids(), &all[..all.len() - 1], "turn {turn}");

        let last = decoder
            .forward(&all[all.len() - 1..], &mut cache, None)
            .unwrap();
        let clean = decoder
            .forward(&all, &mut KvCache::new(&decoder), None)
            .unwrap();
        let worst = last
            .iter()
            .zip(&clean)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-5, "turn {turn}: logits differ by {worst}");

        let reply: Vec<u32> = chat
            .ids
            .iter()
            .copied()
            .filter(|id| !tok.eos_ids.contains(id))
            .collect();
        messages.push(Message::new(
            "assistant",
            &tok.decode(&reply, true).unwrap(),
        ));
        messages.push(Message::new("user", next_user));
    }
}

/// Logits that are not finite are an error, not a value for the sampler; the cache stays as it was.
#[test]
fn non_finite_logits_are_an_error() {
    let mut t = llama_tensors(false);
    t.insert(
        "model.norm.weight".into(),
        f32_tensor(vec![H], &[f32::INFINITY; H]),
    );
    let (_dir, decoder) = model(&t, false);
    let decoder = decoder.unwrap();
    let mut cache = KvCache::new(&decoder);
    match decoder.forward(&[2, 3], &mut cache, None) {
        Err(TurbonnxError::Model(m)) => assert!(m.contains("non-finite logits"), "{m}"),
        other => panic!("expected Model error, got {other:?}"),
    }
    assert_eq!(cache.len(), 0);
}

/// A config naming more layers than the weights hold is refused before any layer is widened.
#[test]
fn layer_count_is_checked_against_the_weights() {
    let start = std::time::Instant::now();
    match model_with(
        &llama_tensors(false),
        json!({"num_hidden_layers": 16_777_216}),
    )
    .1
    {
        Err(TurbonnxError::Model(m)) => assert!(m.contains("num_hidden_layers"), "{m}"),
        other => panic!("expected Model error, got {:?}", other.err()),
    }
    match model_with(&llama_tensors(false), json!({"num_hidden_layers": 3})).1 {
        Err(TurbonnxError::Model(m)) => assert_eq!(
            m,
            "config.json: num_hidden_layers is 3, but the weights hold no tensors for layer 2"
        ),
        other => panic!("expected Model error, got {:?}", other.err()),
    }
    assert!(start.elapsed().as_secs() < 5, "took {:?}", start.elapsed());
}

#[test]
fn unconsumed_tensors_are_refused() {
    let mut t = llama_tensors(false);
    t.insert(
        "model.layers.1.self_attn.mystery.weight".into(),
        f32_tensor(vec![2], &[1.0, 2.0]),
    );
    let m = load_error(&t, false).to_string();
    assert_eq!(
        m,
        "unsupported: tensor model.layers.1.self_attn.mystery.weight in layer 1"
    );

    let mut t = llama_tensors(false);
    t.insert("model.extra.weight".into(), f32_tensor(vec![1], &[1.0]));
    let m = load_error(&t, false).to_string();
    assert_eq!(m, "unsupported: tensor model.extra.weight in config");

    // A layer past num_hidden_layers is unconsumed too.
    let mut t = llama_tensors(false);
    t.insert(
        "model.layers.2.input_layernorm.weight".into(),
        f32_tensor(vec![H], &[1.0; H]),
    );
    let m = load_error(&t, false).to_string();
    assert_eq!(
        m,
        "unsupported: tensor model.layers.2.input_layernorm.weight in layer 2"
    );
}

#[test]
fn missing_and_misshapen_tensors_are_errors() {
    let mut t = llama_tensors(false);
    t.remove("model.layers.0.mlp.up_proj.weight");
    assert!(
        load_error(&t, false)
            .to_string()
            .contains("model.layers.0.mlp.up_proj.weight")
    );
    let mut t = llama_tensors(false);
    t.insert(
        "model.layers.0.self_attn.k_proj.weight".into(),
        f32_tensor(vec![H, 4], &[0.0; 32]),
    );
    match load_error(&t, false) {
        TurbonnxError::Shape(m) => assert!(m.contains("k_proj"), "{m}"),
        other => panic!("expected Shape, got {other:?}"),
    }
}

#[test]
fn integer_weights_are_refused() {
    let mut t = llama_tensors(false);
    t.insert(
        "model.layers.0.mlp.down_proj.weight".into(),
        (Dtype::I8, vec![H, INTER], vec![1u8; H * INTER]),
    );
    let m = load_error(&t, false).to_string();
    assert!(
        m.starts_with("unsupported: dtype I8 of tensor model.layers.0.mlp.down_proj.weight"),
        "{m}"
    );
}

#[test]
fn tied_head_reuses_the_embeddings() {
    let t = llama_tensors(true);
    let (_dir, tied) = model(&t, true);
    let tied = tied.unwrap();
    // The same weights with an explicit lm_head equal to the embeddings give the same logits.
    let mut untied = t.clone();
    untied.insert(
        "lm_head.weight".into(),
        t["model.embed_tokens.weight"].clone(),
    );
    let (_dir2, explicit) = model(&untied, false);
    let explicit = explicit.unwrap();
    let ids = [3u32, 4, 5];
    let a = tied.forward(&ids, &mut KvCache::new(&tied), None).unwrap();
    let b = explicit
        .forward(&ids, &mut KvCache::new(&explicit), None)
        .unwrap();
    assert_eq!(a, b);

    // A tied checkpoint that also stores lm_head is fine when it is a copy of the embeddings...
    let (_dir3, copy) = model(&untied, true);
    copy.unwrap();
    // ...and refused when it differs.
    let mut differs = untied.clone();
    differs.get_mut("lm_head.weight").unwrap().2[0] ^= 1;
    let m = load_error(&differs, true).to_string();
    assert!(
        m.contains("unsupported: tensor lm_head.weight") && m.contains("in config"),
        "{m}"
    );
    // An untied model needs its head.
    assert!(load_error(&t, false).to_string().contains("lm_head.weight"));
}

#[test]
fn generate_stops_at_eos_or_max_tokens() {
    let (_dir, decoder) = model(&llama_tensors(false), false);
    let decoder = decoder.unwrap();
    let mut sampler = Sampler::new(greedy()).unwrap();
    let mut streamed = Vec::new();
    let out = decoder
        .generate(&[3, 4], 5, &mut sampler, |t| {
            streamed.push(t);
            Ok(())
        })
        .unwrap();
    assert_eq!(out.ids, streamed);
    assert!(out.ids.len() <= 5);
    let eos = decoder.tokenizer().unwrap().eos_ids.clone();
    assert_eq!(eos, [1]);
    match out.ids.iter().position(|t| eos.contains(t)) {
        Some(i) => {
            assert_eq!(i + 1, out.ids.len());
            assert_eq!(out.stop, Stop::Eos);
        }
        None => {
            assert_eq!(out.ids.len(), 5);
            assert_eq!(out.stop, Stop::MaxTokens);
        }
    }
    // Greedy ids equal a manual argmax loop over full forwards.
    let mut seq = vec![3u32, 4];
    for _ in 0..out.ids.len() {
        let logits = decoder
            .forward(&seq, &mut KvCache::new(&decoder), None)
            .unwrap();
        seq.push(Sampler::new(greedy()).unwrap().sample(&logits, &[]));
    }
    assert_eq!(&seq[2..], out.ids.as_slice());
}

/// A missing model dir or oracle file names the path it looked for.
#[test]
fn missing_files_are_named() {
    let dir = tempfile::tempdir().unwrap();
    let gone = dir.path().join("gone");
    let err = Decoder::load(&gone).err().unwrap().to_string();
    assert!(
        err.contains(&gone.join("config.json").display().to_string()),
        "{err}"
    );
    let oracle = dir.path().join("oracle.safetensors");
    let err = turbonnx_llm::verify::compare_layers(&[], &oracle)
        .unwrap_err()
        .to_string();
    assert!(err.contains(&oracle.display().to_string()), "{err}");
}

/// A tokenizer class turbonnx refuses stops only what needs the tokenizer: `verify` runs on
/// the oracle's ids, while `generate` and `tokenizer()` give the refusal.
#[test]
fn verify_runs_on_ids_when_the_tokenizer_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    write_model(dir.path(), &llama_tensors(false), false);
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({"eos_token": "w1", "tokenizer_class": "LlamaTokenizerFast"}).to_string(),
    )
    .unwrap();
    let decoder = Decoder::load(dir.path()).unwrap();

    let ids = [3u32, 7, 1, 12];
    let mut captured = Vec::new();
    let mut keep = |name: &str, v: &[f32]| captured.push((name.to_string(), v.to_vec()));
    decoder
        .forward(&ids, &mut KvCache::new(&decoder), Some(&mut keep))
        .unwrap();
    let id_bytes: Vec<u8> = ids
        .iter()
        .flat_map(|&i| i64::from(i).to_le_bytes())
        .collect();
    let mut tensors = vec![("ids".to_string(), (Dtype::I64, vec![ids.len()], id_bytes))];
    for (name, v) in &captured {
        let shape = if name == "logits" {
            vec![v.len()]
        } else {
            vec![ids.len(), v.len() / ids.len()]
        };
        tensors.push((name.clone(), f32_tensor(shape, v)));
    }
    let views: Vec<(String, TensorView)> = tensors
        .iter()
        .map(|(n, (d, s, b))| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()))
        .collect();
    let oracle = dir.path().join("oracle.safetensors");
    safetensors::serialize_to_file(views, None, &oracle).unwrap();

    assert!(
        turbonnx_llm::verify::compare(&decoder, &oracle)
            .unwrap()
            .pass
    );

    let refusal = "unsupported: tokenizer class LlamaTokenizerFast in config";
    let mut sampler = Sampler::new(greedy()).unwrap();
    match decoder.generate(&ids, 2, &mut sampler, |_| Ok(())) {
        Err(TurbonnxError::Unsupported(m)) => assert_eq!(m, refusal),
        other => panic!("expected the tokenizer refusal, got {other:?}"),
    }
    match decoder.tokenizer() {
        Err(TurbonnxError::Unsupported(m)) => assert_eq!(m, refusal),
        Err(e) => panic!("expected the tokenizer refusal, got {e:?}"),
        Ok(_) => panic!("expected the tokenizer refusal"),
    }
}

/// A template that rewrites an earlier turn: the generation prompt opens with "thinking"
/// (`w6 w5`), kept on the latest assistant turn and dropped from older ones, as Qwen3's template
/// drops past reasoning. On the third turn the render leaves the cache part-way through, so the
/// cache rolls back to the common prefix, and the ids and logits still match a fresh run.
#[test]
fn chat_rolls_back_when_the_template_rewrites_an_earlier_turn() {
    let dir = tempfile::tempdir().unwrap();
    write_model(dir.path(), &llama_tensors(false), false);
    std::fs::write(
        dir.path().join("chat_template.jinja"),
        "{% for m in messages %}{% if m.role == 'user' %}w2 {{ m.content }} w4 \
         {% elif loop.index0 == messages | length - 2 %}w3 w6 w5 {{ m.content }} w4 \
         {% else %}w3 {{ m.content }} w4 {% endif %}{% endfor %}\
         {% if add_generation_prompt %}w3 w6 w5{% endif %}",
    )
    .unwrap();
    let decoder = Decoder::load(dir.path()).unwrap();
    let (tok, template) = (
        decoder.tokenizer().unwrap(),
        decoder.chat_template().unwrap(),
    );

    let mut messages = vec![Message::new("user", "w7 w8")];
    let mut cache = KvCache::new(&decoder);
    let mut rolled_back = false;
    for (turn, next_user) in ["w9 w10", "w11", "w12 w13"].into_iter().enumerate() {
        let ids = tok
            .encode(&template.render(&messages, true, None).unwrap(), false)
            .unwrap();
        let held = cache.ids().to_vec();
        let common = held.iter().zip(&ids).take_while(|(a, b)| a == b).count();
        rolled_back |= common < held.len();

        let mut sampler = Sampler::new(greedy()).unwrap();
        let chat = decoder
            .generate_with_cache(&ids, 4, &mut sampler, &mut cache, |_| Ok(()))
            .unwrap();
        let mut sampler = Sampler::new(greedy()).unwrap();
        let fresh = decoder.generate(&ids, 4, &mut sampler, |_| Ok(())).unwrap();
        assert_eq!(chat.ids, fresh.ids, "turn {turn}");
        assert_eq!(chat.reused, common.min(ids.len() - 1), "turn {turn}");

        let all: Vec<u32> = ids.iter().chain(&chat.ids).copied().collect();
        let last = decoder
            .forward(&all[all.len() - 1..], &mut cache, None)
            .unwrap();
        let clean = decoder
            .forward(&all, &mut KvCache::new(&decoder), None)
            .unwrap();
        let worst = last
            .iter()
            .zip(&clean)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(worst < 1e-5, "turn {turn}: logits differ by {worst}");
        cache.truncate(all.len() - 1);

        let reply: Vec<u32> = chat
            .ids
            .iter()
            .copied()
            .filter(|id| !tok.eos_ids.contains(id))
            .collect();
        messages.push(Message::new(
            "assistant",
            &tok.decode(&reply, true).unwrap(),
        ));
        messages.push(Message::new("user", next_user));
    }
    assert!(rolled_back, "no turn left the cache part-way through");
}

/// generation_config.json's sampling is the default only when it samples; a value it leaves out
/// or sets to null takes transformers' global default (temperature 1, top_k 50, top_p 1), and one
/// of the wrong type is an error.
#[test]
fn sampling_defaults_come_from_generation_config() {
    let dir = tempfile::tempdir().unwrap();
    let defaults = |config: Option<serde_json::Value>| {
        let path = dir.path().join("generation_config.json");
        match config {
            Some(c) => std::fs::write(&path, c.to_string()).unwrap(),
            None => {
                let _ = std::fs::remove_file(&path);
            }
        }
        SamplerConfig::from_model_dir(dir.path())
    };
    assert_eq!(defaults(None).unwrap(), SamplerConfig::GREEDY);
    let qwen = json!({"do_sample": true, "temperature": 0.6, "top_k": 20, "top_p": 0.95});
    assert_eq!(
        defaults(Some(qwen)).unwrap(),
        SamplerConfig {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            ..SamplerConfig::GREEDY
        }
    );
    let no_sample = json!({"do_sample": false, "temperature": 0.6, "top_k": 20});
    assert_eq!(defaults(Some(no_sample)).unwrap(), SamplerConfig::GREEDY);
    let unset = json!({"temperature": 0.6, "top_p": 0.9});
    assert_eq!(defaults(Some(unset)).unwrap(), SamplerConfig::GREEDY);
    let null_k = json!({"do_sample": true, "top_p": 0.8, "top_k": null});
    assert_eq!(
        defaults(Some(null_k)).unwrap(),
        SamplerConfig {
            temperature: 1.0,
            top_k: 50,
            top_p: 0.8,
            ..SamplerConfig::GREEDY
        }
    );
    assert_eq!(
        defaults(Some(json!({"do_sample": true}))).unwrap(),
        SamplerConfig {
            temperature: 1.0,
            top_k: 50,
            top_p: 1.0,
            ..SamplerConfig::GREEDY
        }
    );
    for bad in [
        json!({"do_sample": true, "top_k": -1}),
        json!({"do_sample": true, "top_k": 2.5}),
        json!({"do_sample": true, "temperature": "hot"}),
    ] {
        let e = defaults(Some(bad.clone())).unwrap_err().to_string();
        assert!(e.contains("generation_config.json"), "{bad}: {e}");
    }
}

/// The tiny model with room for long generations and no end-of-sequence id.
fn long_model() -> (tempfile::TempDir, Decoder) {
    let (dir, _) = model_with(
        &llama_tensors(false),
        json!({"max_position_embeddings": 512}),
    );
    std::fs::write(
        dir.path().join("generation_config.json"),
        r#"{"eos_token_id": []}"#,
    )
    .unwrap();
    let decoder = Decoder::load(dir.path()).unwrap();
    (dir, decoder)
}

/// The generation loop as it was before control hooks: sample, run the token, repeat.
fn reference_generate(d: &Decoder, prompt: &[u32], n: usize, cfg: SamplerConfig) -> Vec<u32> {
    let mut sampler = Sampler::new(cfg).unwrap();
    let mut cache = KvCache::new(d);
    let mut history = prompt.to_vec();
    let mut logits = d.forward(prompt, &mut cache, None).unwrap();
    let mut out = Vec::new();
    loop {
        let token = sampler.sample(&logits, &history);
        history.push(token);
        out.push(token);
        if out.len() == n {
            return out;
        }
        logits = d.forward(&[token], &mut cache, None).unwrap();
    }
}

/// With no controls, generation is token for token what it was: greedy, and seeded sampling,
/// over 256 tokens, through `generate` and through `generate_controlled` with a hook that only
/// continues (and with an empty set of stop strings).
#[test]
fn no_controls_generate_as_before() {
    let (_dir, d) = long_model();
    let tok = d.tokenizer().unwrap();
    let prompt = [3u32, 7, 1, 12];
    for cfg in [greedy(), hot(7), hot(8)] {
        let want = reference_generate(&d, &prompt, 256, cfg);
        let mut sampler = Sampler::new(cfg).unwrap();
        let plain = d.generate(&prompt, 256, &mut sampler, |_| Ok(())).unwrap();
        assert_eq!((&plain.ids, &plain.stop), (&want, &Stop::MaxTokens));
        let stops = StopStrings::new(tok, Vec::new()).unwrap();
        let mut sampler = Sampler::new(cfg).unwrap();
        let mut seen = Vec::new();
        let controlled = d
            .generate_controlled(
                &prompt,
                256,
                &mut sampler,
                &mut KvCache::new(&d),
                |ids| stops.check(ids),
                |id| {
                    seen.push(id);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(controlled, plain);
        assert_eq!(seen, want);
    }
    // the sampled runs are not one repeated token.
    let distinct: std::collections::BTreeSet<_> = reference_generate(&d, &prompt, 256, hot(7))
        .into_iter()
        .collect();
    assert!(distinct.len() > 4, "{distinct:?}");
}

/// The first `n` ids of `ids` whose decoded text holds `stop`, and that text cut after it.
fn first_completion(tok: &Tokenizer, ids: &[u32], stop: &str) -> (usize, String) {
    for n in 1..=ids.len() {
        let text = tok.decode(&ids[..n], true).unwrap();
        if let Some(i) = text.find(stop) {
            return (n, text[..i + stop.len()].to_string());
        }
    }
    panic!("{stop:?} never appears");
}

/// A stop string ends generation on the token that completes it, whether it spans two tokens or
/// three, or begins like an earlier stretch of text that did not finish it; the text ends with
/// the stop string even when the last token decodes past it.
#[test]
fn stop_strings_end_on_the_completing_token() {
    let (_dir, d) = long_model();
    let tok = d.tokenizer().unwrap();
    // the tokenizer decodes ids 0..16 as `w0`..`w15`, joined by spaces.
    let ids = [3u32, 7, 12, 3, 8, 5];
    assert_eq!(tok.decode(&ids, true).unwrap(), "w3 w7 w12 w3 w8 w5");
    let stopped = |stop: &str| {
        let stops = StopStrings::new(tok, vec![stop.to_string()]).unwrap();
        (1..=ids.len())
            .find(|&n| stops.check(&ids[..n]).unwrap() != Control::Continue)
            .map(|n| {
                let g = turbonnx_llm::Generation {
                    ids: ids[..n].to_vec(),
                    stop: Stop::String(stop.into()),
                    reused: 0,
                    lookup: None,
                };
                (n, g.text(tok).unwrap())
            })
    };
    // across two tokens, ending inside the second.
    assert_eq!(stopped("3 w7"), Some((2, "w3 w7".into())));
    assert_eq!(stopped("7 w1"), Some((3, "w3 w7 w1".into())));
    // across three tokens.
    assert_eq!(stopped("3 w7 w"), Some((3, "w3 w7 w".into())));
    // `w3 w` first matches inside `w3 w7`, which does not finish `w3 w8`.
    assert_eq!(stopped("w3 w8"), Some((5, "w3 w7 w12 w3 w8".into())));
    assert_eq!(stopped("w9"), None);
    // of two stop strings, the one that ends first.
    let both = StopStrings::new(tok, vec!["w5".into(), "w12".into()]).unwrap();
    assert_eq!(
        both.check(&ids).unwrap(),
        Control::Stop(Stop::String("w12".into()))
    );
    assert!(StopStrings::new(tok, vec![String::new()]).is_err());

    // In a real generation: the output stops at the first token completing a stop string taken
    // from the middle of an unstopped run, and its text ends with it.
    let prompt = [3u32, 7, 1, 12];
    let free = d
        .generate(&prompt, 40, &mut Sampler::new(hot(3)).unwrap(), |_| Ok(()))
        .unwrap();
    let full = tok.decode(&free.ids, true).unwrap();
    // a stop string that starts in the 20th token's text and ends in the 22nd's.
    let start = tok.decode(&free.ids[..19], true).unwrap().len() + 2;
    let end = tok.decode(&free.ids[..21], true).unwrap().len() + 2;
    let stop = full[start..end].to_string();
    let (n, text) = first_completion(tok, &free.ids, &stop);
    let stops = StopStrings::new(tok, vec![stop.clone()]).unwrap();
    let out = d
        .generate_controlled(
            &prompt,
            40,
            &mut Sampler::new(hot(3)).unwrap(),
            &mut KvCache::new(&d),
            |ids| stops.check(ids),
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(out.ids, free.ids[..n]);
    assert_eq!(out.stop, Stop::String(stop.clone()));
    assert_eq!(out.text(tok).unwrap(), text);
    assert!(text.ends_with(&stop), "{text:?} {stop:?}");
}

/// A thinking budget of 64: generation that starts inside a think segment gets 64 model tokens
/// of thinking, then exactly the forced close, then the model's answer, which is what the model
/// says when prompted with all of that. Generation that starts outside one, and whose model
/// never opens one, gets nothing forced.
#[test]
fn a_thinking_budget_forces_the_close_after_n_tokens() {
    let (_dir, d) = long_model();
    // greedy never emits 13 from these prompts, so the model opens no segment by itself.
    const OPEN: u32 = 13;
    let prompt = [3u32, 4, OPEN];
    let free = d
        .generate(&prompt, 100, &mut Sampler::new(greedy()).unwrap(), |_| {
            Ok(())
        })
        .unwrap();
    // a close marker the model never emits by itself, so only the budget can end the thinking.
    let close = (0..VOCAB as u32)
        .find(|id| !free.ids.contains(id) && *id != OPEN)
        .expect("an id greedy never picks");
    let splice = vec![9, 10, close];
    let mut budget = ThinkBudget::new(vec![OPEN], vec![close], splice.clone(), 64, true).unwrap();
    let mut cache = KvCache::new(&d);
    let out = d
        .generate_controlled(
            &prompt,
            80,
            &mut Sampler::new(greedy()).unwrap(),
            &mut cache,
            |ids| Ok(budget.check(ids)),
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(out.ids.len(), 80);
    assert_eq!(out.ids[..64], free.ids[..64]);
    assert_eq!(out.ids[64..67], splice);
    let spliced: Vec<u32> = prompt.iter().chain(&out.ids[..67]).copied().collect();
    let answer = d
        .generate(&spliced, 13, &mut Sampler::new(greedy()).unwrap(), |_| {
            Ok(())
        })
        .unwrap();
    assert_eq!(out.ids[67..], answer.ids);
    let all: Vec<u32> = prompt.iter().chain(&out.ids).copied().collect();
    assert_eq!(cache.ids(), &all[..all.len() - 1]);

    let off = [3u32, OPEN, close, 4];
    let mut budget = ThinkBudget::new(vec![OPEN], vec![close], splice, 64, false).unwrap();
    let out = d
        .generate_controlled(
            &off,
            80,
            &mut Sampler::new(greedy()).unwrap(),
            &mut KvCache::new(&d),
            |ids| Ok(budget.check(ids)),
            |_| Ok(()),
        )
        .unwrap();
    let want = d
        .generate(&off, 80, &mut Sampler::new(greedy()).unwrap(), |_| Ok(()))
        .unwrap();
    assert_eq!(out.ids, want.ids);
}

/// The budget counts think tokens across segments, from an open marker the model emits up to
/// its close, and forces the close once; forced ids are cut to `max_new_tokens`.
#[test]
fn a_thinking_budget_counts_only_think_tokens() {
    let (open, close, splice) = (5u32, 6u32, vec![9u32, 6]);
    let mut b = ThinkBudget::new(vec![open], vec![close], splice.clone(), 3, false).unwrap();
    let mut ids = Vec::new();
    let mut step = |id: u32, b: &mut ThinkBudget| {
        ids.push(id);
        b.check(&ids)
    };
    // outside: nothing counts.
    for id in [1, 2, 3] {
        assert_eq!(step(id, &mut b), Control::Continue);
    }
    // a segment of two that closes by itself.
    for id in [open, 7, 8, close, 4] {
        assert_eq!(step(id, &mut b), Control::Continue);
    }
    // a second segment: the third think token in all forces the close.
    assert_eq!(step(open, &mut b), Control::Continue);
    assert_eq!(step(7, &mut b), Control::Force(splice.clone()));
    // forced once: a later segment runs unchecked.
    for id in [4, open, 7, 8, 7, 8] {
        assert_eq!(step(id, &mut b), Control::Continue);
    }

    for bad in [
        ThinkBudget::new(vec![open], vec![close], splice.clone(), 0, false),
        ThinkBudget::new(vec![], vec![close], splice.clone(), 3, false),
        ThinkBudget::new(vec![open], vec![close], vec![], 3, false),
    ] {
        assert!(matches!(bad, Err(TurbonnxError::Model(_))));
    }

    // a forced close past max_new_tokens is cut to fit.
    let (_dir, d) = long_model();
    let mut b = ThinkBudget::new(vec![open], vec![15], vec![9, 10, 11, 15], 2, true).unwrap();
    let out = d
        .generate_controlled(
            &[3, open],
            4,
            &mut Sampler::new(greedy()).unwrap(),
            &mut KvCache::new(&d),
            |ids| Ok(b.check(ids)),
            |_| Ok(()),
        )
        .unwrap();
    assert_eq!(
        (out.ids[2..].to_vec(), out.stop),
        (vec![9, 10], Stop::MaxTokens)
    );
}

/// The family table: an unknown family, or a family's tokenizer without the markers, is
/// `Unsupported`, never a guess.
#[test]
fn a_thinking_budget_needs_a_known_family() {
    let (_dir, d) = long_model();
    match ThinkBudget::for_model(&d, 64, &[]) {
        Err(TurbonnxError::Unsupported(m)) => {
            assert!(m.contains("LlamaForCausalLM"), "{m}")
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
    // Qwen3's markers are not single tokens of this tokenizer.
    match ThinkBudget::for_family("Qwen3ForCausalLM", d.tokenizer().unwrap(), 64, &[]) {
        Err(TurbonnxError::Unsupported(m)) => assert!(m.contains("markers"), "{m}"),
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

/// A tokenizer holding Qwen3's think markers as added tokens: `hi` 1, `assistant` 2, `<think>`
/// 3, `</think>` 4, `<|im_end|>` 5 (special), a newline 6.
fn think_tokenizer() -> (tempfile::TempDir, Tokenizer) {
    let dir = tempfile::tempdir().unwrap();
    let added = |id: u32, content: &str, special: bool| {
        json!({"id": id, "content": content, "single_word": false, "lstrip": false,
               "rstrip": false, "normalized": false, "special": special})
    };
    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null,
        "added_tokens": [added(3, "<think>", false), added(4, "</think>", false),
                         added(5, "<|im_end|>", true), added(6, "\n", false)],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null,
        "model": {"type": "WordLevel", "unk_token": "<unk>",
                  "vocab": {"<unk>": 0, "hi": 1, "assistant": 2}}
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

/// Generation starts inside a think segment only when the generation prompt opens one: the
/// prompt ends with the open marker and then whitespace at most. An open marker earlier in the
/// prompt, as a user turn's literal `<think>` encodes, does not start one, nor does thinking the
/// prompt opens and closes (`enable_thinking=false`).
#[test]
fn a_thinking_budget_starts_inside_only_when_the_generation_prompt_opens_thinking() {
    let (_dir, tok) = think_tokenizer();
    assert_eq!(tok.encode("hi <think>\n", false).unwrap(), [1, 3, 6]);
    let inside = |prompt: &[u32]| {
        let mut b = ThinkBudget::for_family("Qwen3ForCausalLM", &tok, 1, prompt).unwrap();
        // with a budget of 1, the first token inside a segment forces the close.
        matches!(b.check(&[1]), Control::Force(_))
    };
    assert!(inside(&[1, 3]));
    assert!(inside(&[1, 3, 6]));
    assert!(inside(&[1, 3, 4, 6, 2, 6, 3, 6]));
    // a user turn ending in a literal `<think>`, then the generation prompt.
    assert!(!inside(&[1, 3, 5, 6, 2, 6]));
    assert!(!inside(&[3, 1, 5, 6, 2, 6]));
    // thinking off: `<think>\n\n</think>\n\n`.
    assert!(!inside(&[2, 6, 3, 6, 6, 4, 6, 6]));
    assert!(!inside(&[]));
    // outside, a segment the model opens itself still counts.
    let mut b = ThinkBudget::for_family("Qwen3ForCausalLM", &tok, 1, &[1, 3, 5, 6, 2, 6]).unwrap();
    assert_eq!(b.check(&[3]), Control::Continue);
    assert!(matches!(b.check(&[3, 1]), Control::Force(_)));
}

/// Forced ids never pass the model's context: near its end they are cut to the positions left
/// and generation stops with `MaxPosition`; a close that just fits runs, and the model goes on
/// until the context is full.
#[test]
fn forced_ids_fit_the_context() {
    let open = 13u32;
    let splice = vec![9u32, 10, 0];
    let run = |max_position: usize| {
        let (dir, _) = model_with(
            &llama_tensors(false),
            json!({"max_position_embeddings": max_position}),
        );
        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"eos_token_id": []}"#,
        )
        .unwrap();
        let d = Decoder::load(dir.path()).unwrap();
        let mut b = ThinkBudget::new(vec![open], vec![0], splice.clone(), 3, true).unwrap();
        let mut cache = KvCache::new(&d);
        let out = d
            .generate_controlled(
                &[3, 4, open],
                20,
                &mut Sampler::new(greedy()).unwrap(),
                &mut cache,
                |ids| Ok(b.check(ids)),
                |_| Ok(()),
            )
            .unwrap();
        (out, cache.len())
    };
    // when the 3rd think token is sampled the cache holds 3 prompt + 2 think positions of 8,
    // which leaves room for that token and 2 of the 3 forced ids.
    let (out, held) = run(8);
    assert_eq!(out.stop, Stop::MaxPosition);
    assert_eq!((out.ids.len(), &out.ids[3..]), (5, &splice[..2]));
    assert_eq!(held, 5);
    // with 9 positions the whole close fits and runs; one answer token fills the context.
    let (out, held) = run(9);
    assert_eq!(out.stop, Stop::MaxPosition);
    assert_eq!((out.ids.len(), &out.ids[3..6]), (7, &splice[..]));
    assert_eq!(held, 9);
}

/// A stop string whose last character arrives as byte tokens (`€` as `<0xE2> <0x82> <0xAC>`,
/// decoded through ByteFallback) stops on the byte that completes it, never on the bytes before,
/// while those still decode to U+FFFD.
#[test]
fn a_stop_string_completed_by_byte_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": null, "post_processor": null,
        "decoder": {"type": "Sequence", "decoders": [{"type": "ByteFallback"}, {"type": "Fuse"}]},
        "model": {"type": "WordLevel", "unk_token": "x", "vocab": {
            "x": 0, "<0xE2>": 1, "<0x82>": 2, "<0xAC>": 3, "y": 4}}
    });
    std::fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"tokenizer_class": "TokenizersBackend"}"#,
    )
    .unwrap();
    let tok = Tokenizer::from_dir(dir.path()).unwrap();
    let ids = [0u32, 1, 2, 3, 4];
    assert_eq!(tok.decode(&ids[..3], true).unwrap(), "x\u{FFFD}\u{FFFD}");
    assert_eq!(tok.decode(&ids, true).unwrap(), "x\u{20AC}y");
    for (stop, n) in [("x\u{20AC}", 4), ("\u{20AC}", 4), ("\u{20AC}y", 5)] {
        let stops = StopStrings::new(&tok, vec![stop.to_string()]).unwrap();
        let first = (1..=ids.len()).find(|&k| stops.check(&ids[..k]).unwrap() != Control::Continue);
        assert_eq!(first, Some(n), "{stop:?}");
        let g = turbonnx_llm::Generation {
            ids: ids[..n].to_vec(),
            stop: Stop::String(stop.into()),
            reused: 0,
            lookup: None,
        };
        let text = g.text(&tok).unwrap();
        assert!(text.ends_with(stop), "{text:?}");
    }
}

fn saved(cache: &KvCache, fp: &ModelFingerprint) -> Vec<u8> {
    let mut bytes = Vec::new();
    cache.save(&mut bytes, fp).unwrap();
    bytes
}

/// A prompt cache read back gives, for the next tokens, the logits of the cache it was saved
/// from bit for bit, and saves to the same bytes again; an empty cache reads back empty.
#[test]
fn a_loaded_prompt_cache_gives_the_saved_caches_logits() {
    let (dir, d) = model(&llama_tensors(false), false);
    let d = d.unwrap();
    let fp = ModelFingerprint::of_dir(dir.path()).unwrap();
    let mut cache = KvCache::new(&d);
    d.forward(&[3, 7, 1, 12, 5], &mut cache, None).unwrap();
    d.forward(&[9], &mut cache, None).unwrap();
    let bytes = saved(&cache, &fp);
    let loaded = KvCache::load(&d, &mut bytes.as_slice(), &fp).unwrap();
    assert_eq!(loaded.ids(), cache.ids());
    assert_eq!(saved(&loaded, &fp), bytes);
    for next in [&[2u32][..], &[4, 6, 8]] {
        let want = d.forward(next, &mut cache.clone(), None).unwrap();
        let got = d.forward(next, &mut loaded.clone(), None).unwrap();
        let same = want
            .iter()
            .zip(&got)
            .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same && want.len() == got.len(), "{next:?}");
    }
    let empty = saved(&KvCache::new(&d), &fp);
    assert!(
        KvCache::load(&d, &mut empty.as_slice(), &fp)
            .unwrap()
            .is_empty()
    );
}

/// A run from a warm prompt cache file generates token for token what the cold run did, for
/// 64 greedy and 64 seeded-sampled tokens, and with a stop string and a thinking budget in the
/// control hook; only the last prompt token runs again.
#[test]
fn a_warm_prompt_cache_generates_what_the_cold_run_did() {
    let (dir, d) = long_model();
    let tok = d.tokenizer().unwrap();
    let fp = ModelFingerprint::of_dir(dir.path()).unwrap();
    let prompt: Vec<u32> = (0..24).map(|i| (i * 5 + 3) % VOCAB as u32).collect();
    for cfg in [greedy(), hot(5)] {
        let run = |cache: &mut KvCache, stops: &[String], budget: Option<u32>| {
            let stops = StopStrings::new(tok, stops.to_vec()).unwrap();
            let mut think = budget
                .map(|close| ThinkBudget::new(vec![3], vec![close], vec![9, close], 8, true))
                .transpose()
                .unwrap();
            d.generate_controlled(
                &prompt,
                64,
                &mut Sampler::new(cfg).unwrap(),
                cache,
                |ids| match stops.check(ids)? {
                    Control::Continue => {
                        Ok(think.as_mut().map_or(Control::Continue, |b| b.check(ids)))
                    }
                    stop => Ok(stop),
                },
                |_| Ok(()),
            )
            .unwrap()
        };
        let mut cold_cache = KvCache::new(&d);
        let cold = run(&mut cold_cache, &[], None);
        assert_eq!((cold.ids.len(), cold.reused), (64, 0));
        let file = saved(&cold_cache, &fp);
        let mut warm_cache = KvCache::load(&d, &mut file.as_slice(), &fp).unwrap();
        let warm = run(&mut warm_cache, &[], None);
        assert_eq!(warm.ids, cold.ids, "{cfg:?}");
        assert_eq!((&warm.stop, warm.reused), (&cold.stop, prompt.len() - 1));
        assert_eq!(warm_cache.ids(), cold_cache.ids());

        // a stop string from the middle of the run, and a budget of 8 closing with an id not in the
        // first 10.
        let stop = [tok.decode(&cold.ids[30..32], true).unwrap()];
        let close = (0..VOCAB as u32).find(|id| !cold.ids[..10].contains(id) && *id != 3);
        assert!(close.is_some());
        for (stops, budget) in [(&stop[..], None), (&[][..], close)] {
            let cold = run(&mut KvCache::new(&d), stops, budget);
            assert!(budget.is_none_or(|c| cold.ids[8..10] == [9, c]), "{cfg:?}");
            assert_eq!(matches!(cold.stop, Stop::String(_)), !stops.is_empty());
            let mut warm_cache = KvCache::load(&d, &mut file.as_slice(), &fp).unwrap();
            let warm = run(&mut warm_cache, stops, budget);
            assert_eq!((&warm.ids, &warm.stop), (&cold.ids, &cold.stop), "{cfg:?}");
            assert_eq!(warm.reused, prompt.len() - 1);
        }
    }
}

/// A truncated file, any one bit flipped, a byte added, and a file from a model with the same
/// shapes but another weight value, or the same weights but another tokenizer: each is an
/// error, never a panic or a cache.
#[test]
fn a_damaged_or_foreign_prompt_cache_is_an_error() {
    let tensors = llama_tensors(false);
    let (dir, d) = model(&tensors, false);
    let d = d.unwrap();
    let fp = ModelFingerprint::of_dir(dir.path()).unwrap();
    let mut cache = KvCache::new(&d);
    d.forward(&[3, 7, 1, 12, 5, 9], &mut cache, None).unwrap();
    let bytes = saved(&cache, &fp);
    let load = |b: &[u8], d: &Decoder, fp: &ModelFingerprint| KvCache::load(d, &mut &b[..], fp);
    for n in 0..bytes.len() {
        assert!(load(&bytes[..n], &d, &fp).is_err(), "cut at {n}");
    }
    for bit in 0..bytes.len() * 8 {
        let mut b = bytes.clone();
        b[bit / 8] ^= 1 << (bit % 8);
        assert!(load(&b, &d, &fp).is_err(), "bit {bit} flipped");
    }
    let mut longer = bytes.clone();
    longer.push(0);
    assert!(load(&longer, &d, &fp).is_err());

    let mut other = tensors.clone();
    let w = other
        .get_mut("model.layers.1.mlp.down_proj.weight")
        .unwrap();
    w.2[0] ^= 1;
    let (other_dir, other_d) = model(&other, false);
    let other_d = other_d.unwrap();
    let other_fp = ModelFingerprint::of_dir(other_dir.path()).unwrap();
    assert_ne!(other_fp, fp);
    match load(&bytes, &other_d, &other_fp) {
        Err(TurbonnxError::Model(m)) => assert!(m.contains("another model"), "{m}"),
        other => panic!(
            "expected the other model's cache refused, got {:?}",
            other.map(|c| c.len())
        ),
    }

    let tok_dir = tempfile::tempdir().unwrap();
    write_model(tok_dir.path(), &tensors, false);
    let path = tok_dir.path().join("tokenizer.json");
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(
        &path,
        text.replace("\"w2\":2,\"w3\":3", "\"w2\":3,\"w3\":2"),
    )
    .unwrap();
    assert_ne!(std::fs::read_to_string(&path).unwrap(), text);
    let tok_d = Decoder::load(tok_dir.path()).unwrap();
    let tok_fp = ModelFingerprint::of_dir(tok_dir.path()).unwrap();
    assert_ne!(tok_fp, fp);
    assert!(load(&bytes, &tok_d, &tok_fp).is_err());
}

/// The fingerprint covers the weights, the config and the tokenizer, not the generation config
/// or the chat template.
#[test]
fn the_model_fingerprint_covers_what_the_cache_depends_on() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    write_model(p, &llama_tensors(false), false);
    let fp = || ModelFingerprint::of_dir(p).unwrap();
    let base = fp();
    assert_eq!(fp(), base);
    std::fs::write(p.join("generation_config.json"), r#"{"eos_token_id": [2]}"#).unwrap();
    std::fs::write(p.join("chat_template.jinja"), "{{ messages }}").unwrap();
    assert_eq!(fp(), base);
    // each listed file, changed or added (an index that names the same one shard), changes it.
    let map: serde_json::Map<String, serde_json::Value> = (llama_tensors(false).keys())
        .map(|n| (n.clone(), json!("model.safetensors")))
        .collect();
    let index = json!({ "weight_map": map }).to_string();
    for name in turbonnx_llm::fetch::FINGERPRINT_FILES {
        let path = p.join(name);
        let old = std::fs::read_to_string(&path).ok();
        let new = match (&old, name) {
            (Some(text), _) => format!("{text} "),
            (None, "model.safetensors.index.json") => index.clone(),
            (None, _) => "x".to_string(),
        };
        std::fs::write(&path, new).unwrap();
        assert_ne!(fp(), base, "{name}");
        match &old {
            Some(text) => std::fs::write(&path, text).unwrap(),
            None => std::fs::remove_file(&path).unwrap(),
        }
        assert_eq!(fp(), base, "{name}");
    }
}

/// A model whose fetch record holds the weight file's sha256 and stamp, its fingerprint, and the
/// weight bytes. An old record without a stamp gets one the first time the file is hashed, and
/// from then on the record's sha256 is what the fingerprint uses.
#[cfg(unix)]
fn stamped_model() -> (tempfile::TempDir, ModelFingerprint, Vec<u8>) {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    write_model(p, &llama_tensors(false), false);
    let base = ModelFingerprint::of_dir(p).unwrap();
    let bytes = std::fs::read(p.join("model.safetensors")).unwrap();
    let sha: String = sha2::Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let manifest = p.join(".turbonnx-fetch.json");
    let files = json!({"model.safetensors": {"size": bytes.len(), "sha256": sha}});
    std::fs::write(&manifest, json!({ "files": files }).to_string()).unwrap();
    assert_eq!(ModelFingerprint::of_dir(p).unwrap(), base);
    let set_sha = |sha: &str| {
        let mut rec: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
        rec["files"]["model.safetensors"]["sha256"] = sha.into();
        std::fs::write(&manifest, rec.to_string()).unwrap();
    };
    // the record is what is used: a wrong sha256 in it changes the fingerprint.
    set_sha(&"0".repeat(64));
    assert_ne!(ModelFingerprint::of_dir(p).unwrap(), base);
    set_sha(&sha);
    assert_eq!(ModelFingerprint::of_dir(p).unwrap(), base);
    (dir, base, bytes)
}

/// An old fetch record, without stamps, gets the weight file's device, inode and ctime once
/// the file hashes to the recorded sha256; a record that does not match it stays as it was.
#[cfg(unix)]
#[test]
fn an_old_fetch_record_gets_the_weight_files_stamp() {
    use std::os::unix::fs::MetadataExt;
    let (dir, _, _) = stamped_model();
    let manifest = dir.path().join(".turbonnx-fetch.json");
    let rec: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
    let entry = &rec["files"]["model.safetensors"];
    let meta = std::fs::metadata(dir.path().join("model.safetensors")).unwrap();
    assert_eq!(entry["ino"], meta.ino(), "{rec}");
    assert_eq!(entry["dev"], meta.dev(), "{rec}");
    assert_eq!(
        entry["ctime"],
        json!([meta.ctime(), meta.ctime_nsec()]),
        "{rec}"
    );
    let wrong =
        json!({"files": {"model.safetensors": {"size": meta.len(), "sha256": "0".repeat(64)}}});
    std::fs::write(&manifest, wrong.to_string()).unwrap();
    ModelFingerprint::of_dir(dir.path()).unwrap();
    assert_eq!(
        std::fs::read_to_string(&manifest).unwrap(),
        wrong.to_string()
    );
}

/// `path` with its modification time set back to 2000, as `touch -t` does.
#[cfg(unix)]
fn backdate(path: &Path) {
    let out = std::process::Command::new("touch")
        .args(["-t", "200001010000"])
        .arg(path)
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
}

/// The weights with their last byte flipped: the same size, another sha256.
#[cfg(unix)]
fn flipped(bytes: &[u8]) -> Vec<u8> {
    let mut changed = bytes.to_vec();
    *changed.last_mut().unwrap() ^= 1;
    changed
}

/// A same-size weight file copied over the recorded one with `cp -p` (an old mtime kept) is
/// hashed, not taken from the record.
#[cfg(unix)]
#[test]
fn a_fetch_record_misses_a_weight_file_copied_over_it() {
    let (dir, base, bytes) = stamped_model();
    let staged = dir.path().join("staged.bin");
    std::fs::write(&staged, flipped(&bytes)).unwrap();
    backdate(&staged);
    let out = std::process::Command::new("cp")
        .arg("-p")
        .arg(&staged)
        .arg(dir.path().join("model.safetensors"))
        .output()
        .unwrap();
    assert!(out.status.success(), "{out:?}");
    assert_ne!(ModelFingerprint::of_dir(dir.path()).unwrap(), base);
}

/// A same-size weight file with an old mtime moved onto the recorded one is hashed.
#[cfg(unix)]
#[test]
fn a_fetch_record_misses_a_weight_file_moved_over_it() {
    let (dir, base, bytes) = stamped_model();
    let staged = dir.path().join("staged.bin");
    std::fs::write(&staged, flipped(&bytes)).unwrap();
    backdate(&staged);
    std::fs::rename(&staged, dir.path().join("model.safetensors")).unwrap();
    assert_ne!(ModelFingerprint::of_dir(dir.path()).unwrap(), base);
}

/// A weight file written in place and then given an old mtime with `touch -t` is hashed; so is
/// one only touched, which hashes to the record's sha256 and gets its new stamp recorded.
#[cfg(unix)]
#[test]
fn a_fetch_record_misses_a_weight_file_edited_and_backdated() {
    let (dir, base, bytes) = stamped_model();
    let weights = dir.path().join("model.safetensors");
    backdate(&weights);
    assert_eq!(ModelFingerprint::of_dir(dir.path()).unwrap(), base);
    std::fs::write(&weights, flipped(&bytes)).unwrap();
    backdate(&weights);
    assert_ne!(ModelFingerprint::of_dir(dir.path()).unwrap(), base);
}

/// The fingerprint covers each shard the index names, as the loader opens it, even one whose
/// name lacks the `.safetensors` suffix.
#[test]
fn the_model_fingerprint_covers_a_shard_the_index_names() {
    let dir = tempfile::tempdir().unwrap();
    let p = dir.path();
    let tensors = llama_tensors(false);
    write_model(p, &tensors, false);
    std::fs::rename(p.join("model.safetensors"), p.join("shard1")).unwrap();
    let map: serde_json::Map<String, serde_json::Value> = tensors
        .keys()
        .map(|n| (n.clone(), json!("shard1")))
        .collect();
    std::fs::write(
        p.join("model.safetensors.index.json"),
        json!({ "weight_map": map }).to_string(),
    )
    .unwrap();
    Decoder::load(p).unwrap();
    let before = ModelFingerprint::of_dir(p).unwrap();
    let mut bytes = std::fs::read(p.join("shard1")).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(p.join("shard1"), bytes).unwrap();
    Decoder::load(p).unwrap();
    assert_ne!(ModelFingerprint::of_dir(p).unwrap(), before);
}

/// The bytes of a prompt cache header before the id count, for a model of `layers` layers.
fn cache_header_len(layers: usize) -> usize {
    8 + 4 + 1 + env!("CARGO_PKG_VERSION").len() + 32 + 4 + layers * 8
}

/// `bytes` with the sha256 at its end made right again.
fn resealed(mut bytes: Vec<u8>) -> Vec<u8> {
    let body = bytes.len() - 32;
    let sum = sha2::Sha256::digest(&bytes[..body]);
    bytes[body..].copy_from_slice(&sum);
    bytes
}

/// A cache written by another turbonnx version, its checksum otherwise right, is refused with
/// a message that names both versions and says to delete the file.
#[test]
fn a_prompt_cache_from_another_turbonnx_version_is_refused() {
    let (dir, d) = model(&llama_tensors(false), false);
    let d = d.unwrap();
    let fp = ModelFingerprint::of_dir(dir.path()).unwrap();
    let mut cache = KvCache::new(&d);
    d.forward(&[3, 7, 1], &mut cache, None).unwrap();
    let mut bytes = saved(&cache, &fp);
    let ours = env!("CARGO_PKG_VERSION");
    assert_eq!(&bytes[13..13 + ours.len()], ours.as_bytes());
    let other: String = ours
        .chars()
        .map(|c| if c == '.' { '.' } else { '9' })
        .collect();
    assert_ne!(other, ours);
    bytes[13..13 + ours.len()].copy_from_slice(other.as_bytes());
    match KvCache::load(&d, &mut resealed(bytes).as_slice(), &fp) {
        Err(TurbonnxError::Model(m)) => {
            assert!(m.contains(&format!("written by turbonnx {other}")), "{m}");
            assert!(m.contains(ours) && m.contains("delete the file"), "{m}");
        }
        other => panic!("expected a version error, got {:?}", other.map(|c| c.len())),
    }
}

/// A cache in the first format (no engine text: the fingerprint follows the format number) gets
/// the version message, not "truncated", read from a stream or from a file.
#[test]
fn a_prompt_cache_in_an_older_format_gets_the_version_message() {
    let (dir, d) = model(&llama_tensors(false), false);
    let d = d.unwrap();
    let fp = ModelFingerprint::of_dir(dir.path()).unwrap();
    let mut old = saved(&KvCache::new(&d), &fp)[..8].to_vec();
    old.extend(1u32.to_le_bytes());
    old.extend([0xC8; 32]);
    let path = dir.path().join("v1.cache");
    std::fs::write(&path, &old).unwrap();
    let from_file = KvCache::load_file(&d, &mut std::fs::File::open(&path).unwrap(), &fp);
    for got in [KvCache::load(&d, &mut old.as_slice(), &fp), from_file] {
        match got {
            Err(TurbonnxError::Model(m)) => {
                assert!(
                    m.contains("(format 1)") && m.contains("delete the file"),
                    "{m}"
                )
            }
            other => panic!("expected a version error, got {:?}", other.map(|c| c.len())),
        }
    }
}

/// An id count past the model's positions is refused by name, before the file's length or any
/// row is looked at; read from a file, a cache loads as from a stream.
#[test]
fn a_prompt_cache_with_more_ids_than_positions_is_refused() {
    let (dir, d) = model(&llama_tensors(false), false);
    let d = d.unwrap();
    let fp = ModelFingerprint::of_dir(dir.path()).unwrap();
    let mut cache = KvCache::new(&d);
    d.forward(&[3, 7, 1], &mut cache, None).unwrap();
    let good = saved(&cache, &fp);
    let path = dir.path().join("p.cache");
    std::fs::write(&path, &good).unwrap();
    let loaded = KvCache::load_file(&d, &mut std::fs::File::open(&path).unwrap(), &fp).unwrap();
    assert_eq!(saved(&loaded, &fp), good);

    let at = cache_header_len(2);
    let mut bytes = good;
    bytes[at..at + 8].copy_from_slice(&65u64.to_le_bytes());
    let bytes = resealed(bytes);
    std::fs::write(&path, &bytes).unwrap();
    let file = KvCache::load_file(&d, &mut std::fs::File::open(&path).unwrap(), &fp);
    for got in [KvCache::load(&d, &mut bytes.as_slice(), &fp), file] {
        match got {
            Err(TurbonnxError::Model(m)) => {
                assert!(m.contains("65 ids, past the model's 64 positions"), "{m}")
            }
            other => panic!(
                "expected the id count refused, got {:?}",
                other.map(|c| c.len())
            ),
        }
    }
}

/// A Qwen3-shaped model past gemm's small products, as the synthetic Qwen3-0.6B is: hidden 320,
/// 4 heads of 80 (q and o: 320 rows, on the multi-row kernel), 2 kv heads (k and v: 160 rows, one
/// row at a time), intermediate 640, 2 layers, q/k norms, and a tied bf16 vocabulary of 1300
/// (head chunks of 512, 512 and 276). Small layer weights (|w| < 0.04) make greedy text repeat
/// tokens in runs, as the synthetic Qwen3-0.6B's does. No end-of-sequence id.
#[cfg(target_arch = "aarch64")]
fn qwen3_shaped() -> (tempfile::TempDir, Decoder) {
    let (h, heads, kv, dim, inter, vocab) =
        (320usize, 4usize, 2usize, 80usize, 640usize, 1300usize);
    let mut rng = Rng(5);
    let mut t = Tensors::new();
    let mut put = |name: String, shape: Vec<usize>, scale: f32, rng: &mut Rng| {
        let n = shape.iter().product();
        let v: Vec<f32> = (0..n).map(|_| rng.next() * scale).collect();
        t.insert(name, f32_tensor(shape, &v));
    };
    let embed: Vec<u8> = (0..vocab * h)
        .flat_map(|_| half::bf16::from_f32(rng.next() * 0.1).to_le_bytes())
        .collect();
    let ones = |n: usize| f32_tensor(vec![n], &vec![1.0; n]);
    for l in 0..2 {
        let p = format!("model.layers.{l}.");
        put(
            format!("{p}self_attn.q_proj.weight"),
            vec![heads * dim, h],
            0.1,
            &mut rng,
        );
        put(
            format!("{p}self_attn.k_proj.weight"),
            vec![kv * dim, h],
            0.1,
            &mut rng,
        );
        put(
            format!("{p}self_attn.v_proj.weight"),
            vec![kv * dim, h],
            0.1,
            &mut rng,
        );
        put(
            format!("{p}self_attn.o_proj.weight"),
            vec![h, heads * dim],
            0.1,
            &mut rng,
        );
        put(
            format!("{p}mlp.gate_proj.weight"),
            vec![inter, h],
            0.1,
            &mut rng,
        );
        put(
            format!("{p}mlp.up_proj.weight"),
            vec![inter, h],
            0.1,
            &mut rng,
        );
        put(
            format!("{p}mlp.down_proj.weight"),
            vec![h, inter],
            0.1,
            &mut rng,
        );
    }
    for l in 0..2 {
        for (name, n) in [
            ("self_attn.q_norm", dim),
            ("self_attn.k_norm", dim),
            ("input_layernorm", h),
            ("post_attention_layernorm", h),
        ] {
            t.insert(format!("model.layers.{l}.{name}.weight"), ones(n));
        }
    }
    t.insert("model.norm.weight".into(), ones(h));
    t.insert(
        "model.embed_tokens.weight".into(),
        (Dtype::BF16, vec![vocab, h], embed),
    );
    let dir = tempfile::tempdir().unwrap();
    let config = json!({
        "architectures": ["Qwen3ForCausalLM"], "hidden_size": h, "intermediate_size": inter,
        "num_hidden_layers": 2, "num_attention_heads": heads, "num_key_value_heads": kv,
        "head_dim": dim, "vocab_size": vocab, "rms_norm_eps": 1e-6, "hidden_act": "silu",
        "max_position_embeddings": 512, "rope_theta": 1000000.0, "tie_word_embeddings": true,
        "attention_bias": false
    });
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    let words: serde_json::Map<String, serde_json::Value> =
        (0..vocab).map(|i| (format!("w{i}"), json!(i))).collect();
    let tokenizer = json!({
        "version": "1.0", "truncation": null, "padding": null, "added_tokens": [],
        "normalizer": null, "pre_tokenizer": {"type": "Whitespace"}, "post_processor": null,
        "decoder": null, "model": {"type": "WordLevel", "vocab": words, "unk_token": "w0"}
    });
    std::fs::write(dir.path().join("tokenizer.json"), tokenizer.to_string()).unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        json!({"tokenizer_class": "TokenizersBackend"}).to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("generation_config.json"),
        r#"{"eos_token_id": []}"#,
    )
    .unwrap();
    let views: Vec<(String, TensorView)> = t
        .iter()
        .map(|(n, (d, s, b))| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()))
        .collect();
    safetensors::serialize_to_file(views, None, &dir.path().join("model.safetensors")).unwrap();
    let d = Decoder::load(dir.path()).unwrap();
    (dir, d)
}

/// Seeded ids below `vocab`.
#[cfg(target_arch = "aarch64")]
fn some_ids(n: usize, vocab: usize, seed: u64) -> Vec<u32> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|_| ((rng.next() / 0.8 + 0.5) * vocab as f32) as u32 % vocab as u32)
        .collect()
}

/// Bar (vi): each row of a verify forward of m tokens (`forward_rows`) has the logits, bit for
/// bit, that running the tokens one `forward` at a time gives, and the cache the same keys and
/// values; for m = 2, 5 and 16 after `context` cached positions.
#[cfg(target_arch = "aarch64")]
fn verify_rows_have_single_step_bits(d: &Decoder, context: usize, what: &str) {
    let vocab = d.spec().vocab_size;
    let fp = ModelFingerprint([7; 32]);
    let ids = some_ids(context + 16, vocab, 3);
    let mut base = KvCache::new(d);
    d.forward(&ids[..context], &mut base, None).unwrap();
    for m in [2, 5, 16] {
        let step = &ids[context..context + m];
        let mut rows_cache = base.clone();
        let rows = d.forward_rows(step, &mut rows_cache, 0).unwrap();
        assert_eq!(rows.len(), m * vocab);
        let mut one_cache = base.clone();
        for (r, &id) in step.iter().enumerate() {
            let one = d.forward(&[id], &mut one_cache, None).unwrap();
            let row = &rows[r * vocab..][..vocab];
            let first = (row.iter().zip(&one)).position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(
                first, None,
                "{what}: m {m}, row {r}: first logit whose bits differ"
            );
        }
        assert!(
            saved(&rows_cache, &fp) == saved(&one_cache, &fp),
            "{what}: m {m}: keys and values differ"
        );
        // rows from the middle on are the same rows.
        let tail = d.forward_rows(step, &mut base.clone(), m - 1).unwrap();
        assert!(
            tail.iter()
                .zip(&rows[(m - 1) * vocab..])
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}

/// Bar (vi) on the Qwen3-shaped model (multi-row kernel, per-row products and a three-chunk
/// head) and on the tiny Llama (every product per row), after 37 cached positions: not a
/// multiple of any block or chunk size.
#[cfg(target_arch = "aarch64")]
#[test]
fn verify_rows_have_single_step_bits_on_small_models() {
    let (_dir, d) = qwen3_shaped();
    verify_rows_have_single_step_bits(&d, 37, "qwen3-shaped");
    let (_dir, d) = model(&llama_tensors(false), false);
    verify_rows_have_single_step_bits(&d.unwrap(), 37, "tiny llama");
}

/// Bar (vi) on a model directory, `TURBONNX_LOOKUP_MODEL` (the full-depth synthetic Qwen3-0.6B
/// of G1 Task 9j), after 523 cached positions.
#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "needs TURBONNX_LOOKUP_MODEL, a model directory"]
fn verify_rows_have_single_step_bits_on_a_model_dir() {
    let dir = std::env::var_os("TURBONNX_LOOKUP_MODEL").expect("TURBONNX_LOOKUP_MODEL");
    let d = Decoder::load(Path::new(&dir)).unwrap();
    verify_rows_have_single_step_bits(&d, 523, "model dir");
    let stats = lookup_generates_a_plain_runs_ids(&d, 523, 128);
    println!("{stats:?}");
}

/// A greedy generation with lookup gives a plain run's ids, stop, cache (saved bytes), and
/// `on_token` and hook streams; returns what lookup did. On aarch64 only: each verify row has a
/// plain step's bits (bar vi).
#[cfg(target_arch = "aarch64")]
fn lookup_generates_a_plain_runs_ids(
    d: &Decoder,
    prompt_len: usize,
    n: usize,
) -> turbonnx_llm::LookupStats {
    let fp = ModelFingerprint([7; 32]);
    let vocab = d.spec().vocab_size;
    // a prompt that repeats itself, so drafts start early.
    let mut prompt = some_ids(prompt_len.div_ceil(2), vocab, 9);
    prompt.extend_from_within(..prompt_len - prompt.len());
    let run = |lookup: usize| {
        let mut cache = KvCache::new(d);
        let (mut tokens, mut hooks) = (Vec::new(), Vec::new());
        let mut sampler = Sampler::new(greedy()).unwrap();
        let g = d
            .generate_lookup(
                &prompt,
                n,
                &mut sampler,
                &mut cache,
                lookup,
                |ids| {
                    hooks.push(ids.to_vec());
                    Ok(Control::Continue)
                },
                |id| {
                    tokens.push(id);
                    Ok(())
                },
            )
            .unwrap();
        (g, saved(&cache, &fp), tokens, hooks)
    };
    let plain = run(0);
    let spec = run(15);
    assert_eq!((&spec.0.ids, &spec.0.stop), (&plain.0.ids, &plain.0.stop));
    assert!(spec.1 == plain.1, "the caches differ");
    assert_eq!((&spec.2, &spec.3), (&plain.2, &plain.3));
    spec.0.lookup.unwrap()
}

/// Bar (vi) end to end on the Qwen3-shaped model: 160 greedy tokens with lookup are a plain
/// run's, cache included, across accepted and rejected drafts.
#[cfg(target_arch = "aarch64")]
#[test]
fn lookup_generates_a_plain_runs_ids_on_a_small_model() {
    let (_dir, d) = qwen3_shaped();
    let stats = lookup_generates_a_plain_runs_ids(&d, 40, 160);
    assert!(
        stats.accepted > 0 && stats.accepted < stats.drafted,
        "needs accepted and rejected drafts: {stats:?}"
    );
}

/// Task 9f end to end on the Qwen3-shaped model: stop strings and a thinking budget (its
/// forced close cancelling the draft) see a plain run's stream, so a run with lookup stops,
/// forces and caches exactly as the plain run does, wherever the stop or the budget lands.
#[cfg(target_arch = "aarch64")]
#[test]
fn stop_strings_and_a_thinking_budget_see_a_plain_runs_stream() {
    let (_dir, d) = qwen3_shaped();
    let tok = d.tokenizer().unwrap();
    let fp = ModelFingerprint([7; 32]);
    const OPEN: u32 = 1299;
    let mut prompt: Vec<u32> = some_ids(20, 1299, 9);
    prompt.extend_from_within(..);
    prompt.push(OPEN);
    let free = d
        .generate(&prompt, 120, &mut Sampler::new(greedy()).unwrap(), |_| {
            Ok(())
        })
        .unwrap();
    let close = (0..1299u32).find(|id| !free.ids.contains(id)).unwrap();
    let run = |lookup: usize, budget: Option<usize>, stop: Option<String>| {
        let stops = StopStrings::new(tok, stop.into_iter().collect()).unwrap();
        let mut budget = budget.map(|n| {
            ThinkBudget::new(vec![OPEN], vec![close], vec![5, 6, close], n, true).unwrap()
        });
        let (mut tokens, mut hooks) = (Vec::new(), Vec::new());
        let mut cache = KvCache::new(&d);
        let g = d
            .generate_lookup(
                &prompt,
                120,
                &mut Sampler::new(greedy()).unwrap(),
                &mut cache,
                lookup,
                |ids| {
                    hooks.push(ids.to_vec());
                    Ok(match stops.check(ids)? {
                        Control::Continue => {
                            budget.as_mut().map_or(Control::Continue, |b| b.check(ids))
                        }
                        stop => stop,
                    })
                },
                |id| {
                    tokens.push(id);
                    Ok(())
                },
            )
            .unwrap();
        (g, tokens, hooks, saved(&cache, &fp))
    };
    let mut accepted = 0;
    let mut check = |budget: Option<usize>, stop: Option<String>| {
        let what = format!("budget {budget:?}, stop {stop:?}");
        let plain = run(0, budget, stop.clone());
        let spec = run(15, budget, stop);
        assert_eq!(
            (&spec.0.ids, &spec.0.stop),
            (&plain.0.ids, &plain.0.stop),
            "{what}"
        );
        assert_eq!((&spec.1, &spec.2), (&plain.1, &plain.2), "{what}");
        assert!(spec.3 == plain.3, "{what}: the caches differ");
        accepted += spec.0.lookup.unwrap().accepted;
        plain.0
    };
    for n in (5..80).step_by(4) {
        let g = check(Some(n), None);
        assert_eq!(g.ids[n..n + 3], [5, 6, close], "budget {n}");
    }
    for j in (3..110).step_by(5) {
        let stop = tok.decode(&free.ids[j..j + 2], true).unwrap();
        assert!(matches!(check(None, Some(stop)).stop, Stop::String(_)));
    }
    assert!(accepted > 0);
}

/// Lookup is greedy only: temperature, top-k, top-p, min-p or a repetition penalty is an error
/// that says so (a seed alone is greedy), as is a draft past 15; nothing is generated.
#[test]
fn lookup_refuses_sampling() {
    let (_dir, d) = long_model();
    let generate = |cfg: SamplerConfig, lookup: usize| {
        let mut sampler = Sampler::new(cfg).unwrap();
        let mut seen = 0;
        let r = d.generate_lookup(
            &[3, 7],
            8,
            &mut sampler,
            &mut KvCache::new(&d),
            lookup,
            |_| Ok(Control::Continue),
            |_| {
                seen += 1;
                Ok(())
            },
        );
        (r, seen)
    };
    for cfg in [
        hot(7),
        SamplerConfig {
            top_k: 5,
            ..greedy()
        },
        SamplerConfig {
            top_p: 0.9,
            ..greedy()
        },
        SamplerConfig {
            min_p: 0.1,
            ..greedy()
        },
        SamplerConfig {
            repetition_penalty: 1.1,
            ..greedy()
        },
    ] {
        match generate(cfg, 4) {
            (Err(TurbonnxError::Model(m)), 0) => assert!(m.contains("greedy"), "{m}"),
            (other, seen) => panic!("{cfg:?}: {:?} after {seen} tokens", other.map(|g| g.ids)),
        }
        assert!(generate(cfg, 0).0.is_ok(), "{cfg:?} without lookup");
    }
    let seeded = SamplerConfig {
        seed: 9,
        ..greedy()
    };
    let g = generate(seeded, 4).0.unwrap();
    assert_eq!(g.ids.len(), 8);
    assert!(g.lookup.is_some());
    assert!(matches!(
        generate(greedy(), 16).0,
        Err(TurbonnxError::Model(_))
    ));
}
