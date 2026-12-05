use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use turbonnx_core::TurbonnxError;
use turbonnx_llm::{ChatTemplate, Message};

const MODELS: [&str; 5] = [
    "Qwen/Qwen3-0.6B",
    "google/gemma-4-12B-it",
    "ibm-granite/granite-4.2-3b",
    "ByteDance-Seed/Seed-OSS-36B-Instruct",
    "openai/gpt-oss-20b",
];

fn home() -> PathBuf {
    std::env::var_os("TURBONNX_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("~/.turbonnx/home"))
}

/// The instant `tools/llm_oracle.py` pins `strftime_now` to.
fn fixed_now() -> jiff::civil::DateTime {
    jiff::civil::date(2026, 3, 14).at(9, 26, 53, 0)
}

fn messages(v: &Value) -> Vec<Message> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|m| Message(m.as_object().unwrap().clone()))
        .collect()
}

#[test]
#[ignore = "needs $TURBONNX_HOME tokenizer files and oracle output"]
fn template_matches_hf() {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/template_conversations.json");
    let bytes = fs::read(&path).unwrap();
    let sha: String = Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    let spec: Value = serde_json::from_slice(&bytes).unwrap();
    let conversations = spec["conversations"].as_array().unwrap();
    assert_eq!(conversations.len(), 20);
    let mut failures = Vec::new();
    for repo in MODELS {
        let oracle_path = home().join("oracle").join(repo).join("templates.json");
        let text = fs::read_to_string(&oracle_path).unwrap_or_else(|e| {
            panic!(
                "{}: {e}. Run `turbonnx fetch {repo} --no-weights` and \
                 `tools/.venv/bin/python -I tools/llm_oracle.py template {repo}` with TURBONNX_HOME set",
                oracle_path.display()
            )
        });
        let oracle: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(
            oracle["meta"]["source_sha256"].as_str(),
            Some(sha.as_str()),
            "{repo}: oracle is stale; rerun `tools/.venv/bin/python -I tools/llm_oracle.py template {repo}`"
        );
        let template = ChatTemplate::from_dir(&home().join("models").join(repo))
            .unwrap()
            .with_now(fixed_now());
        for (conv, want) in conversations
            .iter()
            .zip(oracle["renders"].as_array().unwrap())
        {
            let name = conv["name"].as_str().unwrap();
            assert_eq!(want["name"].as_str(), Some(name));
            let tools = conv["tools"]
                .as_bool()
                .unwrap_or(false)
                .then_some(&spec["tools"]);
            let got = template.render(
                &messages(&conv["messages"]),
                conv["add_generation_prompt"].as_bool().unwrap(),
                tools,
            );
            match (got, want["text"].as_str()) {
                (Ok(got), Some(want)) if got == want => {}
                (Err(_), None) => {}
                (got, want) => failures.push(format!(
                    "{repo} {name}:\n--- got\n{}\n--- want\n{}",
                    got.unwrap_or_else(|e| format!("Err({e})")),
                    want.map(str::to_string)
                        .unwrap_or_else(|| format!("Err({})", want_error(&oracle, name)))
                )),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} mismatches\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn want_error(oracle: &Value, name: &str) -> String {
    oracle["renders"]
        .as_array()
        .unwrap()
        .iter()
        .find(|r| r["name"] == name)
        .map(|r| r["error"].to_string())
        .unwrap_or_default()
}

fn template_dir(source: &str, config: Value) -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("chat_template.jinja"), source).unwrap();
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    dir
}

fn render_with(source: &str, messages: &[Message]) -> turbonnx_llm::Result<String> {
    let dir = template_dir(
        source,
        json!({"bos_token": {"content": "<s>"}, "eos_token": "</s>", "pad_token": null}),
    );
    ChatTemplate::from_dir(dir.path())?
        .with_now(fixed_now())
        .render(messages, false, None)
}

fn render(source: &str) -> String {
    render_with(source, &[]).unwrap()
}

#[test]
fn values_print_like_python() {
    let src = "{{ true }} {{ none }} {{ {'a': 1, 'b': [1, 2.5, 'x', none, true]} }} {{ 1.0 }} {{ 2.5e20 }} \
               {{ 1e-7 }} {{ ['a', 1] }} {{ 3 | string }} {{ none | string }} {{ [1, 2] | string }}";
    assert_eq!(
        render(src),
        "True None {'a': 1, 'b': [1, 2.5, 'x', None, True]} 1.0 2.5e+20 1e-07 ['a', 1] 3 None [1, 2]"
    );
}

#[test]
fn string_filter_is_python_str() {
    assert_eq!(
        render("{{ true | string }} {{ {'a': 'x'} | string }} {{ ['b', none] | string }} {{ 2.5e20 | string }}"),
        "True {'a': 'x'} ['b', None] 2.5e+20"
    );
}

#[test]
fn strings_inside_containers_use_python_repr() {
    let src = "{{ [\"it's\"] }} {{ {'k': 'a\"b\\\\c\\n'} }} {{ ['z\u{200b}w\u{e9}\u{7}\u{a0}'] }}";
    assert_eq!(
        render(src),
        r#"["it's"] {'k': 'a"b\\c\n'} ['z\u200bwé\x07\xa0']"#
    );
}

#[test]
fn tojson_matches_python_json_dumps() {
    let src = "{% set x = {'b': '\u{e9}<\"\\n', 'a': [1, 2.5]} %}{{ x | tojson }}|{{ x | tojson(indent=2) }}|\
               {{ x | tojson(sort_keys=true) }}|{{ 'a' | tojson }} {{ none | tojson }} {{ true | tojson }}|\
               {{ '\u{e9}' | tojson(ensure_ascii=true) }}|{{ [1, {}] | tojson(separators=[',', ':']) }}";
    assert_eq!(
        render(src),
        "{\"b\": \"\u{e9}<\\\"\\n\", \"a\": [1, 2.5]}|{\n  \"b\": \"\u{e9}<\\\"\\n\",\n  \"a\": [\n    1,\n    2.5\n  ]\n}|\
         {\"a\": [1, 2.5], \"b\": \"\u{e9}<\\\"\\n\"}|\"a\" null true|\"\\u00e9\"|[1,{}]"
    );
}

#[test]
fn strftime_now_uses_the_pinned_clock() {
    assert_eq!(
        render("{{ strftime_now('%d %b %Y') }} {{ strftime_now('%Y-%m-%d %H:%M:%S %A %B %j') }}"),
        "14 Mar 2026 2026-03-14 09:26:53 Saturday March 073"
    );
}

#[test]
fn raise_exception_is_an_error_with_its_message() {
    let err = render_with("{{ raise_exception('bad role') }}", &[]).unwrap_err();
    assert!(
        matches!(&err, TurbonnxError::Model(m) if m.contains("bad role")),
        "{err:?}"
    );
}

#[test]
fn context_matches_apply_chat_template() {
    assert_eq!(
        render(
            "{{ tools is none }} {{ documents is none }} {{ add_generation_prompt }} [{{ bos_token }}{{ eos_token }}] {{ pad_token is defined }}"
        ),
        "True True False [<s></s>] False"
    );
}

#[test]
fn messages_drop_null_fields_and_alias_reasoning() {
    let msgs = [
        Message(
            json!({"role": "user", "content": null})
                .as_object()
                .unwrap()
                .clone(),
        ),
        Message(
            json!({"role": "assistant", "reasoning_content": "why", "content": "x"})
                .as_object()
                .unwrap()
                .clone(),
        ),
    ];
    let out = render_with(
        "{% for m in messages %}{{ m.content is defined }} {{ m.thinking }} {{ m | tojson }};{% endfor %}",
        &msgs,
    )
    .unwrap();
    assert_eq!(
        out,
        "False  {\"role\": \"user\"};True why {\"thinking\": \"why\", \"role\": \"assistant\", \"reasoning_content\": \"why\", \"content\": \"x\"};"
    );
}

#[test]
fn blocks_trim_like_hf() {
    assert_eq!(
        render("A\n  {% if true %}\n  B\n  {% endif %}\nC\n"),
        "A\n  B\nC"
    );
}

#[test]
fn python_string_methods_work() {
    assert_eq!(
        render(
            "{{ ' a b '.strip() }}|{{ 'x</think>y'.split('</think>')[0] }}|{{ 'ab'.startswith('a') }}|{{ {'k': 1}.get('k') }}"
        ),
        "a b|x|True|1"
    );
}

#[test]
fn sequence_and_iterable_tests_follow_jinja2() {
    assert_eq!(
        render(
            "{{ none is iterable }} {{ none is sequence }} {{ 1 is iterable }} {{ 'abc' is sequence }} \
             {{ {'a': 1} is sequence }} {{ 'abc' is iterable }} {{ x is sequence }} {{ x is iterable }} {{ [1] is sequence }}"
        ),
        "False False False True True True True True True"
    );
}

#[test]
fn unknown_filters_are_unsupported() {
    assert!(matches!(
        render_with("{{ 1 | no_such_filter }}", &[]),
        Err(TurbonnxError::Unsupported(_))
    ));
    assert!(matches!(
        render_with("{% generation %}x{% endgeneration %}", &[]),
        Err(TurbonnxError::Unsupported(_))
    ));
}

#[test]
fn chat_template_jinja_wins_over_tokenizer_config() {
    let dir = template_dir("file", json!({"chat_template": "config"}));
    assert_eq!(
        ChatTemplate::from_dir(dir.path())
            .unwrap()
            .render(&[], false, None)
            .unwrap(),
        "file"
    );
    fs::remove_file(dir.path().join("chat_template.jinja")).unwrap();
    assert_eq!(
        ChatTemplate::from_dir(dir.path())
            .unwrap()
            .render(&[], false, None)
            .unwrap(),
        "config"
    );
}

#[test]
fn named_templates_pick_tool_use_when_tools_are_given() {
    let dir = tempfile::tempdir().unwrap();
    let config = json!({"chat_template": [
        {"name": "default", "template": "plain"},
        {"name": "tool_use", "template": "tools {{ tools | length }}"},
    ]});
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, None).unwrap(), "plain");
    assert_eq!(
        t.render(&[], false, Some(&json!([1, 2]))).unwrap(),
        "tools 2"
    );
}

#[test]
fn a_directory_without_a_template_is_a_model_error() {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
    assert!(matches!(
        ChatTemplate::from_dir(dir.path()),
        Err(TurbonnxError::Model(_))
    ));
}

#[test]
fn message_new_builds_role_and_content() {
    let out = render_with(
        "{% for m in messages %}{{ m.role }}={{ m.content }}{% endfor %}",
        &[Message::new("user", "hi")],
    );
    assert_eq!(out.unwrap(), "user=hi");
}
