use serde_json::{Value, json};
use turbonnx_cpu::RopeKind;
use turbonnx_llm::{Activation, ModelSpec, TurbonnxError, spec_from_config};

fn qwen3() -> Value {
    json!({
        "architectures": ["Qwen3ForCausalLM"],
        "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "vocab_size": 128,
        "rms_norm_eps": 1e-6, "hidden_act": "silu", "max_position_embeddings": 512,
        "rope_theta": 1000000, "rope_scaling": null, "tie_word_embeddings": true
    })
}

fn with(mut base: Value, patch: Value) -> Value {
    for (k, v) in patch.as_object().unwrap() {
        base[k] = v.clone();
    }
    base
}

fn unsupported(config: &Value) -> String {
    match spec_from_config(config) {
        Err(TurbonnxError::Unsupported(m)) => m,
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn unknown_architecture_is_refused() {
    let m = unsupported(&with(
        qwen3(),
        json!({"architectures": ["NovelForCausalLM"]}),
    ));
    assert!(
        m.contains("unsupported: architecture NovelForCausalLM in config"),
        "{m}"
    );
}

#[test]
fn unknown_layer_type_is_refused() {
    let m = unsupported(&with(
        qwen3(),
        json!({"layer_types": ["full_attention", "mystery"]}),
    ));
    assert!(
        m.contains("unsupported: layer type mystery in layer 1"),
        "{m}"
    );
}

/// Every rope type transformers has but the decoder does not port is refused, whichever
/// config key carries it.
#[test]
fn unknown_rope_scaling_is_refused() {
    for (patch, want) in [
        (
            json!({"rope_scaling": {"rope_type": "dynamic", "factor": 2.0}}),
            "unsupported: rope_type dynamic in config",
        ),
        (
            json!({"rope_scaling": {"type": "longrope", "short_factor": [1.0], "long_factor": [1.0]}}),
            "unsupported: rope_type longrope in config",
        ),
        (
            json!({"rope_parameters": {"rope_type": "mystery", "rope_theta": 10000.0}}),
            "unsupported: rope_type mystery in config",
        ),
        (
            json!({"rope_scaling": {"rope_type": "default", "partial_rotary_factor": 0.5}}),
            "unsupported: partial_rotary_factor 0.5 in config",
        ),
    ] {
        let m = unsupported(&with(qwen3(), patch.clone()));
        assert!(m.contains(want), "{patch}: {m}");
    }
    let mut gemma = gemma_12b();
    gemma["text_config"]["rope_parameters"]["full_attention"]["rope_type"] = json!("dynamic");
    let m = unsupported(&gemma);
    assert!(
        m.contains("unsupported: rope_type dynamic in layer 5"),
        "{m}"
    );
}

#[test]
fn rope_kinds_are_parsed() {
    let spec = spec_from_config(&qwen3()).unwrap();
    assert_eq!(spec.layers[0].rope, RopeKind::Default);
    assert_eq!(spec.layers[0].rope_theta, 1e6);
    assert_eq!(spec.layers[0].rotary_dim, 16);

    let llama3 = json!({"rope_parameters": {"rope_type": "llama3", "rope_theta": 5e5, "factor": 8.0,
        "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 64}});
    let spec = spec_from_config(&with(qwen3(), llama3)).unwrap();
    assert_eq!(
        spec.layers[1].rope,
        RopeKind::Llama3 {
            factor: 8.0,
            low_freq_factor: 1.0,
            high_freq_factor: 4.0,
            original_max_position_embeddings: 64
        }
    );
    assert_eq!(spec.layers[1].rope_theta, 5e5);

    // rope_scaling wins over rope_parameters, and its theta comes from the top level.
    let yarn = json!({"rope_scaling": {"type": "yarn", "factor": 4.0, "original_max_position_embeddings": 128},
        "rope_parameters": {"rope_type": "default", "rope_theta": 1.0}, "rope_theta": 20000.0});
    let spec = spec_from_config(&with(qwen3(), yarn)).unwrap();
    assert_eq!(
        spec.layers[0].rope,
        RopeKind::Yarn {
            factor: Some(4.0),
            original_max_position_embeddings: 128,
            beta_fast: None,
            beta_slow: None,
            attention_factor: None,
            mscale: None,
            mscale_all_dim: None,
            truncate: true
        }
    );
    assert_eq!(spec.layers[0].rope_theta, 20000.0);

    let phi3 = json!({"architectures": ["Phi3ForCausalLM"], "rope_parameters":
        {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5}});
    let spec = spec_from_config(&with(qwen3(), phi3)).unwrap();
    assert_eq!(spec.layers[0].rope, RopeKind::Partial);
    assert_eq!(spec.layers[0].rotary_dim, 8);
    assert!(spec.fused_qkv_gate_up);
}

#[test]
fn granite_multipliers_parsed() {
    let spec = spec_from_config(&with(
        qwen3(),
        json!({"architectures": ["GraniteForCausalLM"], "embedding_multiplier": 12.0,
            "residual_multiplier": 0.22, "attention_multiplier": 0.0625, "logits_scaling": 8.0}),
    ))
    .unwrap();
    assert_eq!(spec.embed_scale, Some(12.0));
    assert_eq!(spec.residual_multiplier, Some(0.22));
    assert_eq!(spec.logits_scaling, Some(8.0));
    assert!(spec.layers.iter().all(|l| l.attn_scale == 0.0625));
    assert!(!spec.layers[0].qk_norm);

    let llama = spec_from_config(&with(
        qwen3(),
        json!({"architectures": ["LlamaForCausalLM"]}),
    ))
    .unwrap();
    assert_eq!(llama.embed_scale, None);
    assert_eq!(llama.residual_multiplier, None);
    assert_eq!(llama.logits_scaling, None);
    assert_eq!(llama.layers[0].attn_scale, 0.25);
}

/// The fields `spec_from_config` reads from google/gemma-4-12B-it `config.json`
/// (revision main, fetched 2026-12-06, sha256 478c46e8d2c52d5c2d85bf67e3b3e8c90e7c9d91086cee27e3c267907e936bd9).
fn gemma_12b() -> Value {
    let layer_types: Vec<&str> = (0..48)
        .map(|i| {
            if i % 6 == 5 {
                "full_attention"
            } else {
                "sliding_attention"
            }
        })
        .collect();
    json!({
        "architectures": ["Gemma4UnifiedForConditionalGeneration"],
        "model_type": "gemma4_unified",
        "tie_word_embeddings": true,
        "text_config": {
            "attention_bias": false, "attention_k_eq_v": true, "enable_moe_block": false,
            "final_logit_softcapping": 30.0, "global_head_dim": 512, "head_dim": 256,
            "hidden_activation": "gelu_pytorch_tanh", "hidden_size": 3840,
            "hidden_size_per_layer_input": 0, "intermediate_size": 15360,
            "layer_types": layer_types, "max_position_embeddings": 262144,
            "model_type": "gemma4_unified_text", "num_attention_heads": 16,
            "num_global_key_value_heads": 1, "num_hidden_layers": 48, "num_key_value_heads": 8,
            "num_kv_shared_layers": 0, "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "sliding_window": 1024, "tie_word_embeddings": true,
            "use_bidirectional_attention": "vision", "use_double_wide_mlp": false,
            "vocab_size": 262144
        }
    })
}

#[test]
fn gemma_pattern_parsed() {
    let spec: ModelSpec = spec_from_config(&gemma_12b()).unwrap();
    assert_eq!(spec.prefix, "model.language_model.");
    assert_eq!(spec.layers.len(), 48);
    for (i, l) in spec.layers.iter().enumerate() {
        let full = i % 6 == 5;
        assert_eq!(l.window, if full { None } else { Some(1024) }, "layer {i}");
        assert_eq!(l.head_dim, if full { 512 } else { 256 }, "layer {i}");
        assert_eq!(l.n_kv_heads, if full { 1 } else { 8 }, "layer {i}");
        assert_eq!(l.k_eq_v, full, "layer {i}");
        if full {
            assert_eq!(l.rope, RopeKind::Proportional { factor: 1.0 });
            assert_eq!((l.rope_theta, l.rotary_dim), (1e6, 128));
        } else {
            assert_eq!(l.rope, RopeKind::Default);
            assert_eq!((l.rope_theta, l.rotary_dim), (1e4, 256));
        }
        assert!(l.qk_norm && l.v_norm && l.layer_scalar, "layer {i}");
        assert_eq!(l.attn_scale, 1.0);
    }
    assert_eq!(spec.embed_scale, Some(3840f64.sqrt() as f32));
    assert_eq!(spec.final_logit_softcap, Some(30.0));
    assert!(spec.tie_word_embeddings && spec.sandwich_norms);
    assert_eq!(spec.activation, Activation::GeluTanh);
    assert_eq!((spec.hidden_size, spec.n_heads), (3840, 16));
}

/// As Gemma4UnifiedTextConfig: without layer_types the pattern is 5 sliding : 1 full, and the
/// last layer is always full.
#[test]
fn gemma_layer_types_follow_transformers_defaults() {
    let mut config = gemma_12b();
    let text = config["text_config"].as_object_mut().unwrap();
    text.remove("layer_types");
    text.insert("num_hidden_layers".into(), json!(8));
    let spec = spec_from_config(&config).unwrap();
    let full: Vec<bool> = spec.layers.iter().map(|l| l.window.is_none()).collect();
    assert_eq!(full, [false, false, false, false, false, true, false, true]);

    let mut config = gemma_12b();
    config["text_config"]["layer_types"][47] = json!("sliding_attention");
    let spec = spec_from_config(&config).unwrap();
    assert_eq!(spec.layers[47].window, None);
    assert_eq!(spec.layers[47].head_dim, 512);
}

#[test]
fn gemma_features_outside_l1_are_refused() {
    for (key, value, want) in [
        (
            "hidden_size_per_layer_input",
            json!(256),
            "unsupported: per-layer embeddings (hidden_size_per_layer_input 256) in config",
        ),
        (
            "num_kv_shared_layers",
            json!(12),
            "unsupported: kv-shared layers (num_kv_shared_layers 12) in config",
        ),
        (
            "enable_moe_block",
            json!(true),
            "unsupported: enable_moe_block in config",
        ),
        (
            "use_bidirectional_attention",
            json!("all"),
            "unsupported: use_bidirectional_attention all in config",
        ),
        // Any rope_scaling replaces rope_parameters in transformers, even an empty one.
        (
            "rope_scaling",
            json!({}),
            "unsupported: rope_scaling in config",
        ),
        (
            "rope_scaling",
            json!({"rope_type": "linear", "factor": 2.0, "rope_theta": 1e4}),
            "unsupported: rope_scaling in config",
        ),
        (
            "rope_scaling",
            gemma_12b()["text_config"]["rope_parameters"].clone(),
            "unsupported: rope_scaling in config",
        ),
    ] {
        let mut config = gemma_12b();
        config["text_config"][key] = value;
        let m = unsupported(&config);
        assert!(m.contains(want), "{key}: {m}");
    }
    // The multimodal config's own rope_scaling never reaches the text decoder.
    let mut outer = gemma_12b();
    outer["rope_scaling"] = json!({});
    assert_eq!(
        spec_from_config(&outer).unwrap(),
        spec_from_config(&gemma_12b()).unwrap()
    );
}

#[test]
fn unknown_activation_is_refused() {
    let m = unsupported(&with(qwen3(), json!({"hidden_act": "relu2"})));
    assert!(m.contains("unsupported: activation relu2 in config"), "{m}");
}

#[test]
fn sliding_windows_follow_each_family() {
    let mistral = spec_from_config(&with(
        qwen3(),
        json!({"architectures": ["MistralForCausalLM"], "sliding_window": 5}),
    ))
    .unwrap();
    assert!(mistral.layers.iter().all(|l| l.window == Some(5)));
    // MistralConfig's class default when the key is absent; an explicit null is no window.
    let mistral = spec_from_config(&with(
        qwen3(),
        json!({"architectures": ["MistralForCausalLM"]}),
    ))
    .unwrap();
    assert!(mistral.layers.iter().all(|l| l.window == Some(4096)));
    let mistral = spec_from_config(&with(
        qwen3(),
        json!({"architectures": ["MistralForCausalLM"], "sliding_window": null}),
    ))
    .unwrap();
    assert!(mistral.layers.iter().all(|l| l.window.is_none()));
    // Qwen3 ignores sliding_window unless use_sliding_window is set.
    let qwen = spec_from_config(&with(qwen3(), json!({"sliding_window": 5}))).unwrap();
    assert!(qwen.layers.iter().all(|l| l.window.is_none()));
    let qwen = spec_from_config(&with(
        qwen3(),
        json!({"sliding_window": 5, "use_sliding_window": true, "max_window_layers": 1}),
    ))
    .unwrap();
    assert_eq!(qwen.layers[0].window, None);
    assert_eq!(qwen.layers[1].window, Some(5));
    // Explicit sliding layers without use_sliding_window: Qwen3Config drops the window, and
    // transformers 5.26 then fails building the cache (DynamicSlidingWindowLayer) or the mask
    // (create_sliding_window_causal_mask), so there is no transformers result to match.
    let m = unsupported(&with(
        qwen3(),
        json!({"sliding_window": 5, "layer_types": ["full_attention", "sliding_attention"]}),
    ));
    assert_eq!(
        m,
        "unsupported: sliding layer without a sliding_window in layer 1"
    );
}

/// A null num_key_value_heads means one kv head per attention head where the config class
/// allows None (its `__post_init__`); MistralConfig and Gemma4UnifiedTextConfig type it `int`
/// and refuse a null. An absent one is the class default (Qwen3 32, Seed-OSS 8).
#[test]
fn null_kv_heads_follow_transformers() {
    let m = unsupported(&with(
        qwen3(),
        json!({"architectures": ["MistralForCausalLM"], "num_key_value_heads": null}),
    ));
    assert_eq!(m, "unsupported: num_key_value_heads null in config");
    let mut gemma = gemma_12b();
    gemma["text_config"]["num_key_value_heads"] = json!(null);
    assert_eq!(
        unsupported(&gemma),
        "unsupported: num_key_value_heads null in config"
    );
    for arch in [
        "Qwen3ForCausalLM",
        "SeedOssForCausalLM",
        "LlamaForCausalLM",
        "GraniteForCausalLM",
        "Phi3ForCausalLM",
    ] {
        let spec = spec_from_config(&with(
            qwen3(),
            json!({"architectures": [arch], "num_key_value_heads": null}),
        ))
        .unwrap();
        assert!(spec.layers.iter().all(|l| l.n_kv_heads == 4), "{arch}");
    }
    let mut config = qwen3();
    config
        .as_object_mut()
        .unwrap()
        .remove("num_key_value_heads");
    config["num_attention_heads"] = json!(64);
    config["hidden_size"] = json!(1024);
    let spec = spec_from_config(&config).unwrap();
    assert!(spec.layers.iter().all(|l| l.n_kv_heads == 32));
}

/// A config float the decoder uses in f32 must stay finite there, and be a normal (non-zero,
/// non-subnormal) number wherever it divides; otherwise the config is unsupported.
#[test]
fn config_floats_must_survive_f32() {
    let seed = |rope: Value| {
        with(
            qwen3(),
            json!({"architectures": ["SeedOssForCausalLM"], "rope_scaling": rope}),
        )
    };
    let yarn = |extra: Value| {
        let mut rope = json!(
            {"rope_type": "yarn", "factor": 4.0, "original_max_position_embeddings": 128}
        );
        for (k, v) in extra.as_object().unwrap() {
            rope[k] = v.clone();
        }
        seed(rope)
    };
    let llama3 = |factor: f64, low: f64| {
        with(
            qwen3(),
            json!({"rope_scaling": {"rope_type": "llama3", "factor": factor,
                "low_freq_factor": low, "high_freq_factor": 4.0,
                "original_max_position_embeddings": 64}}),
        )
    };
    let mut configs = vec![
        yarn(json!({"attention_factor": 1e39})),
        yarn(json!({"attention_factor": 1e300})),
        yarn(json!({"factor": 1e-300})),
        yarn(json!({"mscale": 1e300, "mscale_all_dim": 1.0})),
        with(
            qwen3(),
            json!({"rope_scaling": {"rope_type": "linear", "factor": 1e-300}}),
        ),
        llama3(1e-300, 1.0),
        llama3(8.0, 1e-300),
        with(qwen3(), json!({"rope_theta": 1e-300})),
        with(qwen3(), json!({"rope_theta": 1e39})),
        with(
            qwen3(),
            json!({"architectures": ["GraniteForCausalLM"], "logits_scaling": 1e-40}),
        ),
    ];
    let mut gemma = gemma_12b();
    gemma["text_config"]["rope_parameters"]["full_attention"]["factor"] = json!(1e-300);
    configs.push(gemma);
    let mut gemma = gemma_12b();
    gemma["text_config"]["rope_parameters"]["sliding_attention"]["rope_theta"] = json!(1e-300);
    configs.push(gemma);
    let mut gemma = gemma_12b();
    gemma["text_config"]["final_logit_softcapping"] = json!(1e-40);
    configs.push(gemma);
    for config in configs {
        match spec_from_config(&config) {
            Err(TurbonnxError::Unsupported(_)) => {}
            Ok(_) => panic!("{config}: accepted"),
            Err(e) => panic!("{config}: expected Unsupported, got {e:?}"),
        }
    }
}

/// Hostile numbers are Model or Unsupported errors: never a panic (the tests run in debug, so
/// an overflow panics), never an infinite or NaN value reaching the decoder.
#[test]
fn hostile_numbers_are_errors() {
    let mut configs = Vec::new();
    let mut gemma = gemma_12b();
    gemma["text_config"]["rope_parameters"]["full_attention"] = json!(
        {"rope_type": "proportional", "rope_theta": 1e6, "partial_rotary_factor": 1e300}
    );
    configs.push(gemma);
    for factor in [-1.0, 0.0, 3.0] {
        let mut gemma = gemma_12b();
        gemma["text_config"]["rope_parameters"]["full_attention"]["partial_rotary_factor"] =
            json!(factor);
        configs.push(gemma);
    }
    for cap in [0.0, -1.0, 1e300] {
        let mut gemma = gemma_12b();
        gemma["text_config"]["final_logit_softcapping"] = json!(cap);
        configs.push(gemma);
    }
    let mut gemma = gemma_12b();
    gemma["text_config"]["num_global_key_value_heads"] = json!(u64::MAX);
    configs.push(gemma);
    let granite = |patch: Value| {
        with(
            with(qwen3(), json!({"architectures": ["GraniteForCausalLM"]})),
            patch,
        )
    };
    for patch in [
        json!({"embedding_multiplier": 1e300}),
        json!({"residual_multiplier": -1e300}),
        json!({"attention_multiplier": 1e39}),
        json!({"logits_scaling": 0.0}),
        json!({"logits_scaling": 1e300}),
    ] {
        configs.push(granite(patch));
    }
    for patch in [
        json!({"rms_norm_eps": 1e300}),
        json!({"rms_norm_eps": -1e-6}),
        json!({"architectures": ["Phi3ForCausalLM"], "partial_rotary_factor": 1e300}),
        json!({"architectures": ["Phi3ForCausalLM"], "partial_rotary_factor": -0.5}),
        json!({"architectures": ["Phi3ForCausalLM"], "partial_rotary_factor": 0.0}),
        json!({"num_hidden_layers": 16_777_216}),
    ] {
        configs.push(with(qwen3(), patch));
    }
    for config in configs {
        match spec_from_config(&config) {
            Err(TurbonnxError::Model(_) | TurbonnxError::Unsupported(_)) => {}
            Ok(spec) => panic!("{config}: accepted, with {} layers", spec.layers.len()),
            Err(e) => panic!("{config}: expected Model or Unsupported, got {e:?}"),
        }
    }
}

#[test]
fn bad_config_values_are_errors() {
    for patch in [
        json!({"hidden_size": "big"}),
        json!({"num_attention_heads": 0}),
        json!({"num_key_value_heads": 3}),
        json!({"layer_types": ["full_attention"]}),
        json!({"architectures": []}),
    ] {
        assert!(
            spec_from_config(&with(qwen3(), patch.clone())).is_err(),
            "{patch}"
        );
    }
    assert!(spec_from_config(&json!(null)).is_err());
}

/// An explicit null in a field the decoder reads is refused, except where the transformers
/// config class maps that null: to the field's absence, or to a value of its own.
#[test]
fn null_fields_follow_transformers() {
    let gemma_with = |path: &[&str], v: Value| {
        let mut g = gemma_12b();
        let mut at = &mut g["text_config"];
        for k in path {
            at = &mut at[*k];
        }
        *at = v;
        g
    };
    let llama = |patch: Value| {
        with(
            with(qwen3(), json!({"architectures": ["LlamaForCausalLM"]})),
            patch,
        )
    };
    let refused = [
        (
            with(qwen3(), json!({"rms_norm_eps": null})),
            "rms_norm_eps null in config",
        ),
        (
            with(qwen3(), json!({"hidden_size": null})),
            "hidden_size null in config",
        ),
        (
            with(qwen3(), json!({"head_dim": null})),
            "head_dim null in config",
        ),
        (
            with(qwen3(), json!({"use_sliding_window": null})),
            "use_sliding_window null in config",
        ),
        (
            with(qwen3(), json!({"tie_word_embeddings": null})),
            "tie_word_embeddings null in config",
        ),
        (
            with(qwen3(), json!({"rope_theta": null})),
            "rope_theta null in config",
        ),
        (llama(json!({"mlp_bias": null})), "mlp_bias null in config"),
        (
            llama(
                json!({"rope_parameters": {"rope_type": "linear", "rope_theta": 1e4, "factor": null}}),
            ),
            "factor null in config",
        ),
        (
            llama(
                json!({"rope_parameters": {"rope_type": "llama3", "rope_theta": 1e4, "factor": 8.0,
                "low_freq_factor": null, "high_freq_factor": 4.0}}),
            ),
            "low_freq_factor null in config",
        ),
        (
            llama(json!({"rope_parameters": {"rope_type": null, "rope_theta": 1e4}})),
            "rope_type null in config",
        ),
        (
            llama(json!({"original_max_position_embeddings": null,
                "rope_parameters": {"rope_type": "yarn", "rope_theta": 1e4, "factor": 4.0}})),
            "original_max_position_embeddings null in config",
        ),
        // standardize_rope_params copies the top-level null over the dict's own value.
        (
            llama(json!({"original_max_position_embeddings": null,
                "rope_parameters": {"rope_type": "llama3", "rope_theta": 5e5, "factor": 8.0,
                "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                "original_max_position_embeddings": 64}})),
            "original_max_position_embeddings null in config",
        ),
        (
            llama(
                json!({"rope_parameters": {"rope_type": "linear", "rope_theta": 1e4,
                "factor": 2.0, "partial_rotary_factor": null}}),
            ),
            "partial_rotary_factor null in config",
        ),
        (
            llama(
                json!({"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e4,
                "factor": 4.0, "partial_rotary_factor": null}}),
            ),
            "partial_rotary_factor null in config",
        ),
        (
            with(
                qwen3(),
                json!({"architectures": ["GraniteForCausalLM"], "head_dim": null}),
            ),
            "head_dim null in config",
        ),
        (
            with(
                qwen3(),
                json!({"architectures": ["Phi3ForCausalLM"], "head_dim": null}),
            ),
            "head_dim null in config",
        ),
        (
            with(
                qwen3(),
                json!({"architectures": ["GraniteForCausalLM"], "logits_scaling": null}),
            ),
            "logits_scaling null in config",
        ),
        (
            with(
                qwen3(),
                json!({"architectures": ["Phi3ForCausalLM"], "partial_rotary_factor": null}),
            ),
            "partial_rotary_factor null in config",
        ),
        (
            gemma_with(&["rope_scaling"], json!(null)),
            "rope_scaling null in config",
        ),
        (
            gemma_with(&["sliding_window"], json!(null)),
            "sliding_window null in config",
        ),
        (
            gemma_with(&["global_head_dim"], json!(null)),
            "global_head_dim null in config",
        ),
        (
            gemma_with(
                &["rope_parameters", "full_attention", "partial_rotary_factor"],
                json!(null),
            ),
            "partial_rotary_factor null in layer 5",
        ),
        (
            gemma_with(&["per_layer_config"], json!({"5": {"head_dim": null}})),
            "head_dim null in layer 5",
        ),
    ];
    for (config, want) in &refused {
        assert_eq!(unsupported(config), format!("unsupported: {want}"));
    }

    let same = |a: Value, b: Value| {
        assert_eq!(spec_from_config(&a).unwrap(), spec_from_config(&b).unwrap())
    };
    let absent = |mut v: Value, key: &str| {
        let obj = match v.get("text_config") {
            Some(_) => v["text_config"].as_object_mut(),
            None => v.as_object_mut(),
        };
        obj.unwrap().remove(key);
        v
    };
    // Null reads as the field's absence.
    same(
        llama(json!({"head_dim": null})),
        absent(llama(json!({})), "head_dim"),
    );
    let mistral = |patch: Value| {
        with(
            with(qwen3(), json!({"architectures": ["MistralForCausalLM"]})),
            patch,
        )
    };
    same(
        mistral(json!({"head_dim": null})),
        absent(mistral(json!({})), "head_dim"),
    );
    same(llama(json!({"rope_parameters": null})), llama(json!({})));
    same(
        llama(
            json!({"rope_parameters": {"rope_type": "default", "rope_theta": 1e4, "partial_rotary_factor": null}}),
        ),
        llama(json!({"rope_parameters": {"rope_type": "default", "rope_theta": 1e4}})),
    );
    // Gemma 4's default rope ignores the factor.
    same(
        gemma_with(
            &[
                "rope_parameters",
                "sliding_attention",
                "partial_rotary_factor",
            ],
            json!(null),
        ),
        gemma_12b(),
    );
    // Gemma 4 reads original_max_position_embeddings from each rope dict only, and requires it
    // there; the top-level value is never read, null or not.
    let gemma_scaled = |dict: Value, top: Value| {
        let mut g = gemma_with(&["rope_parameters", "sliding_attention"], dict);
        g["text_config"]["original_max_position_embeddings"] = top;
        g
    };
    for rope in [
        json!({"rope_type": "yarn", "rope_theta": 1e4, "factor": 4.0}),
        json!({"rope_type": "llama3", "rope_theta": 1e4, "factor": 8.0, "low_freq_factor": 1.0,
            "high_freq_factor": 4.0}),
    ] {
        let kind = rope["rope_type"].as_str().unwrap().to_owned();
        let own = with(
            rope.clone(),
            json!({"original_max_position_embeddings": 128}),
        );
        let base = gemma_with(&["rope_parameters", "sliding_attention"], own.clone());
        same(gemma_scaled(own.clone(), json!(256)), base.clone());
        same(gemma_scaled(own, json!(null)), base);
        for top in [json!(128), json!(null)] {
            assert_eq!(
                unsupported(&gemma_scaled(rope.clone(), top)),
                format!("unsupported: {kind} without original_max_position_embeddings in layer 0")
            );
        }
        assert_eq!(
            unsupported(&gemma_with(
                &["rope_parameters", "sliding_attention"],
                rope.clone()
            )),
            format!("unsupported: {kind} without original_max_position_embeddings in layer 0")
        );
    }
    let phi3 = |patch: Value| {
        with(
            with(qwen3(), json!({"architectures": ["Phi3ForCausalLM"]})),
            patch,
        )
    };
    same(phi3(json!({"sliding_window": null})), phi3(json!({})));
    for key in [
        "layer_types",
        "final_logit_softcapping",
        "use_bidirectional_attention",
        "rope_parameters",
    ] {
        same(gemma_with(&[key], json!(null)), absent(gemma_12b(), key));
    }
    // Gemma's default rope dicts are the ones the 12B checkpoint saves.
    same(gemma_with(&["rope_parameters"], json!(null)), gemma_12b());
    let yarn = |extra: Value| {
        let mut rope = json!({"rope_type": "yarn", "rope_theta": 1e4,
            "original_max_position_embeddings": 128});
        for (k, v) in extra.as_object().unwrap() {
            rope[k] = v.clone();
        }
        spec_from_config(&llama(json!({"rope_parameters": rope})))
            .unwrap()
            .layers[0]
            .rope
    };
    for key in [
        "factor",
        "attention_factor",
        "mscale",
        "mscale_all_dim",
        "beta_fast",
        "beta_slow",
    ] {
        let mut null = json!({});
        null[key] = json!(null);
        assert_eq!(yarn(null), yarn(json!({})), "{key}");
    }

    // Null maps to a value of its own.
    let RopeKind::Yarn { truncate, .. } = yarn(json!({"truncate": null})) else {
        panic!("not yarn")
    };
    assert!(!truncate);
    let seed = spec_from_config(&with(
        qwen3(),
        json!({"architectures": ["SeedOssForCausalLM"], "hidden_size": 128, "head_dim": null}),
    ))
    .unwrap();
    assert!(seed.layers.iter().all(|l| l.head_dim == 32));
    let qwen_window = |w: Value| {
        let c = with(
            qwen3(),
            json!({"use_sliding_window": true, "max_window_layers": 1, "sliding_window": w}),
        );
        spec_from_config(&c)
            .unwrap()
            .layers
            .iter()
            .map(|l| l.window)
            .collect::<Vec<_>>()
    };
    assert_eq!(qwen_window(json!(null)), [None, None]);
    assert_eq!(qwen_window(json!(8)), [None, Some(8)]);
    let g = spec_from_config(&gemma_with(&["per_layer_config"], json!(null))).unwrap();
    assert!(
        g.layers
            .iter()
            .all(|l| (l.head_dim, l.n_kv_heads) == (256, 8))
    );
}
