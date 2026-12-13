use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use turbonnx_core::TurbonnxError;
use turbonnx_llm::{ChatTemplate, Control, Message, ThinkBudget, Tokenizer};

const MODELS: [&str; 5] = [
    "Qwen/Qwen3-0.6B",
    "google/gemma-4-12B-it",
    "ibm-granite/granite-4.2-3b",
    "ByteDance-Seed/Seed-OSS-36B-Instruct",
    "openai/gpt-oss-20b",
];

fn home() -> PathBuf {
    turbonnx_llm::turbonnx_home().expect("set TURBONNX_HOME or HOME")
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
    assert_eq!(conversations.len(), 21);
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
            let (msgs, prompt) = (
                messages(&conv["messages"]),
                conv["add_generation_prompt"].as_bool().unwrap(),
            );
            let got = template.render(&msgs, prompt, tools);
            // no extra variables renders exactly as `render`.
            let with = template.render_with(&msgs, prompt, tools, &serde_json::Map::new());
            assert_eq!(
                format!("{with:?}"),
                format!("{got:?}"),
                "{repo} {name}: render_with differs from render"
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

/// Extra template variables (`enable_thinking`, `reasoning_effort`, `thinking_budget`, a
/// special token's override) render as transformers 5.26's `apply_chat_template(..., **args)`.
/// The expected text is committed: `tools/llm_oracle.py template-args` renders the cases in
/// `tools/template_args_cases.json` from the local tokenizer files.
#[test]
#[ignore = "needs $TURBONNX_HOME tokenizer files"]
fn template_args_match_hf() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let sha = |p: &Path| -> String {
        Sha256::digest(fs::read(p).unwrap())
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect()
    };
    let spec: Value = serde_json::from_slice(
        &fs::read(root.join("../../tools/template_conversations.json")).unwrap(),
    )
    .unwrap();
    let oracle: Value =
        serde_json::from_slice(&fs::read(root.join("tests/data/template_args.json")).unwrap())
            .unwrap();
    let stale = "rerun `tools/.venv/bin/python -I tools/llm_oracle.py template-args`";
    assert_eq!(
        oracle["meta"]["source_sha256"].as_str(),
        Some(sha(&root.join("../../tools/template_args_cases.json")).as_str()),
        "{stale}"
    );
    assert_eq!(
        oracle["conversations_sha256"].as_str(),
        Some(sha(&root.join("../../tools/template_conversations.json")).as_str()),
        "{stale}"
    );
    let renders = oracle["renders"].as_array().unwrap();
    assert!(renders.len() >= 3);
    for case in renders {
        let repo = case["repo"].as_str().unwrap();
        let conv = spec["conversations"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["name"] == case["conversation"])
            .unwrap();
        let tools = conv["tools"]
            .as_bool()
            .unwrap_or(false)
            .then_some(&spec["tools"]);
        let got = ChatTemplate::from_dir(&home().join("models").join(repo))
            .unwrap()
            .with_now(fixed_now())
            .render_with(
                &messages(&conv["messages"]),
                conv["add_generation_prompt"].as_bool().unwrap(),
                tools,
                case["args"].as_object().unwrap(),
            )
            .unwrap();
        assert_eq!(
            got,
            case["text"].as_str().unwrap(),
            "{repo} {}",
            case["args"]
        );
    }
}

/// The thinking-budget table against each family's own local files: both markers are single
/// tokens of its tokenizer, the forced text decodes back exactly, and the chat template renders
/// a turn's reasoning between the same markers, closing it with exactly the forced text (Qwen3:
/// with `</think>`; its forced text is Qwen's documented early stop). gpt-oss is refused.
#[test]
#[ignore = "needs $TURBONNX_HOME tokenizer files"]
fn think_budget_table_matches_the_local_templates() {
    // Qwen's recipe (Qwen3 thinking_budget.md): the early-stop sentence after a blank line, then
    // the close its template writes after reasoning, `\n</think>\n\n`.
    let qwen_stop = "\n\nConsidering the limited time by the user, I have to give the solution \
                     based on the thinking directly now.\n</think>\n\n";
    assert_eq!(turbonnx_llm::QWEN3_EARLY_STOP, qwen_stop);
    for (repo, arch, open, splice, closed) in [
        (
            "Qwen/Qwen3-0.6B",
            "Qwen3ForCausalLM",
            "<think>",
            qwen_stop,
            "R\n</think>\n\n",
        ),
        (
            "ibm-granite/granite-4.2-3b",
            "GraniteForCausalLM",
            "<think>",
            "\n</think>\n",
            "",
        ),
        (
            "ByteDance-Seed/Seed-OSS-36B-Instruct",
            "SeedOssForCausalLM",
            "<seed:think>",
            "</seed:think>",
            "",
        ),
        (
            "google/gemma-4-12B-it",
            "Gemma4UnifiedForConditionalGeneration",
            "<|channel>",
            "\n<channel|>",
            "",
        ),
    ] {
        let dir = home().join("models").join(repo);
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let prompt = tok.encode(open, false).unwrap();
        assert_eq!(prompt.len(), 1, "{repo}");
        let mut budget = ThinkBudget::for_family(arch, &tok, 1, &prompt).unwrap();
        let Control::Force(ids) = budget.check(&prompt) else {
            panic!("{repo}: nothing forced");
        };
        assert_eq!(tok.decode(&ids, false).unwrap(), splice, "{repo}");

        let mut answer = Message::new("assistant", "A");
        answer.0.insert("reasoning_content".into(), "R".into());
        let text = ChatTemplate::from_dir(&dir)
            .unwrap()
            .with_now(fixed_now())
            .render(&[Message::new("user", "Q"), answer], false, None)
            .unwrap();
        let closed = if closed.is_empty() {
            format!("R{splice}")
        } else {
            // the forced text closes thinking as the template closes a turn's reasoning.
            assert!(splice.ends_with(&closed[1..]), "{repo}");
            closed.to_string()
        };
        let at = text
            .find(&closed)
            .unwrap_or_else(|| panic!("{repo}: {text:?}"));
        assert!(text[..at].contains(open), "{repo}: {text:?}");
    }
    // Generation starts inside a think segment only when the generation prompt opens one.
    let starts_inside = |repo: &str, arch: &str, user: &str, args: Value| {
        let dir = home().join("models").join(repo);
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let text = ChatTemplate::from_dir(&dir)
            .unwrap()
            .with_now(fixed_now())
            .render_with(
                &[Message::new("user", user)],
                true,
                None,
                args.as_object().unwrap(),
            )
            .unwrap();
        let prompt = tok.encode(&text, false).unwrap();
        let mut b = ThinkBudget::for_family(arch, &tok, 1, &prompt).unwrap();
        matches!(b.check(&prompt[prompt.len() - 1..]), Control::Force(_))
    };
    let (qwen, granite) = ("Qwen/Qwen3-0.6B", "ibm-granite/granite-4.2-3b");
    // Qwen3-0.6B's prompt leaves `<think>` to the model, even after a user's literal one.
    assert!(!starts_inside(
        qwen,
        "Qwen3ForCausalLM",
        "Q <think>",
        json!({})
    ));
    let off = json!({"enable_thinking": false});
    assert!(!starts_inside(qwen, "Qwen3ForCausalLM", "Q", off.clone()));
    // Granite 4's prompt opens `<think>\n` itself.
    assert!(starts_inside(granite, "GraniteForCausalLM", "Q", json!({})));
    assert!(!starts_inside(granite, "GraniteForCausalLM", "Q", off));
    // Gemma 4's template opens `<|channel>thought\n` after a tool response when thinking is on.
    let spec: Value = serde_json::from_slice(
        &fs::read(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/template_conversations.json"),
        )
        .unwrap(),
    )
    .unwrap();
    let conv = (spec["conversations"].as_array().unwrap().iter())
        .find(|c| c["name"] == "tool_call_and_result")
        .unwrap();
    let gemma = |thinking: bool| {
        let dir = home().join("models/google/gemma-4-12B-it");
        let text = ChatTemplate::from_dir(&dir)
            .unwrap()
            .with_now(fixed_now())
            .render_with(
                &messages(&conv["messages"]),
                true,
                Some(&spec["tools"]),
                json!({ "enable_thinking": thinking }).as_object().unwrap(),
            )
            .unwrap();
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let prompt = tok.encode(&text, false).unwrap();
        let arch = "Gemma4UnifiedForConditionalGeneration";
        let mut b = ThinkBudget::for_family(arch, &tok, 1, &prompt).unwrap();
        let inside = matches!(b.check(&prompt[prompt.len() - 1..]), Control::Force(_));
        (text, inside)
    };
    let (text, inside) = gemma(true);
    assert!(
        text.ends_with("<tool_response|><|channel>thought\n"),
        "{text:?}"
    );
    assert!(inside);
    let (text, inside) = gemma(false);
    assert!(text.ends_with("<tool_response|>"), "{text:?}");
    assert!(!inside);

    let tok = Tokenizer::from_dir(&home().join("models/openai/gpt-oss-20b")).unwrap();
    assert!(matches!(
        ThinkBudget::for_family("GptOssForCausalLM", &tok, 64, &[]),
        Err(TurbonnxError::Unsupported(_))
    ));
}

/// An extra variable reaches the template and overrides a special token of the same name, as
/// transformers' `{**special_tokens_map, **kwargs}` does; the names `apply_chat_template` takes
/// for itself are refused, where transformers would never pass them to the template.
#[test]
fn extra_template_variables() {
    let dir = template_dir(
        "{{ bos_token }}{% if enable_thinking is defined and enable_thinking is false %}off{% endif %}\
         {{ effort | default('none') }}",
        json!({"bos_token": "<s>"}),
    );
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    let extra = |v: Value| v.as_object().unwrap().clone();
    let msgs = [Message::new("user", "hi")];
    assert_eq!(t.render(&msgs, true, None).unwrap(), "<s>none");
    assert_eq!(
        t.render_with(&msgs, true, None, &serde_json::Map::new())
            .unwrap(),
        "<s>none"
    );
    let got = t
        .render_with(
            &msgs,
            true,
            None,
            &extra(json!({"enable_thinking": false, "effort": "high", "bos_token": "<B>"})),
        )
        .unwrap();
    assert_eq!(got, "<B>offhigh");
    for name in [
        "messages",
        "tools",
        "documents",
        "add_generation_prompt",
        "tokenize",
    ] {
        match t.render_with(&msgs, true, None, &extra(json!({ name: 1 }))) {
            Err(TurbonnxError::Model(m)) => assert!(m.contains(name), "{m}"),
            other => panic!("{name}: expected a Model error, got {other:?}"),
        }
    }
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
        json!({"bos_token": {"__type": "AddedToken", "content": "<s>"}, "eos_token": "</s>", "pad_token": null}),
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
        render(
            "{{ true | string }} {{ {'a': 'x'} | string }} {{ ['b', none] | string }} {{ 2.5e20 | string }}"
        ),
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

const STRFTIME_ALL: &str = "%c|%x|%r|%f|%Z|%z|%-H %-I %-j %-M %-S %-y %-Y %_H %0d %-e %-m %-d|\
    %X %p %D %F %T %R %e %k %l %C %g %G %V %u %w %U %W %h %a %A %B %b %j %y %m %d %H %I %M %S %Y %n%t%%";

#[test]
fn strftime_now_directives_match_python() {
    let src = format!("{{{{ strftime_now('{STRFTIME_ALL}') }}}}");
    assert_eq!(
        render(&src),
        "Sat Mar 14 09:26:53 2026|03/14/26|09:26:53 AM|000000|||9 9 73 26 53 26 2026  9 14 14 3 14|\
         09:26:53 AM 03/14/26 2026-03-14 09:26:53 09:26 14  9  9 20 26 2026 11 6 6 10 10 Mar Sat Saturday \
         March Mar 073 26 03 14 09 09 26 53 2026 \n\t%"
    );
    let dir = template_dir(&src, json!({}));
    let later = jiff::civil::date(2026, 11, 5).at(21, 4, 3, 120_000);
    let out = ChatTemplate::from_dir(dir.path())
        .unwrap()
        .with_now(later)
        .render(&[], false, None)
        .unwrap();
    assert_eq!(
        out,
        "Thu Nov  5 21:04:03 2026|11/05/26|09:04:03 PM|000120|||21 9 309 4 3 26 2026 21 05 5 11 5|\
         21:04:03 PM 11/05/26 2026-11-05 21:04:03 21:04  5 21  9 20 26 2026 45 4 4 44 44 Nov Thu Thursday \
         November Nov 309 26 11 05 21 09 04 03 2026 \n\t%"
    );
}

#[test]
fn platform_specific_strftime_directives_are_unsupported() {
    for d in [
        "%s", "%+", "%v", "%Ec", "%Oy", "%q", "%P", "%N", "%i", "%5d", "%#d", "%^a", "%-f", "%",
    ] {
        let src = format!("{{{{ strftime_now('a {d}') }}}}");
        assert!(
            matches!(render_with(&src, &[]), Err(TurbonnxError::Unsupported(_))),
            "{d}: {:?}",
            render_with(&src, &[])
        );
    }
}

/// `(template, HF output)`; `!ERR` is any error, `!UNSUPPORTED` an `Unsupported` error.
fn check(cases: &[(&str, &str)]) {
    let msgs = [Message::new("user", "hi")];
    let bad: Vec<String> = cases
        .iter()
        .filter_map(|(src, want)| {
            let got = render_with(src, &msgs);
            let ok = match (*want, &got) {
                ("!ERR", Err(_)) => true,
                ("!UNSUPPORTED", Err(TurbonnxError::Unsupported(_))) => true,
                (want, Ok(got)) => got == want,
                _ => false,
            };
            (!ok).then(|| format!("{src}\n    got  {got:?}\n    want {want:?}"))
        })
        .collect();
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

#[test]
fn join_prints_items_with_python_str() {
    check(&[
        (
            "{{ [1, true, none, 2.5e20, 'a'] | join(',') }}",
            "1,True,None,2.5e+20,a",
        ),
        (
            "{{ [[1, 'x'], {'a': 1}] | join(';') }}",
            "[1, 'x'];{'a': 1}",
        ),
        ("{{ messages | join(',', attribute='role') }}", "user"),
        ("{{ ['a', 'b'] | join }}", "ab"),
        ("{{ 'abc' | join('-') }}", "a-b-c"),
    ]);
}

#[test]
fn tojson_keys_follow_json_dumps() {
    check(&[
        (
            "{{ {true: 1, none: 2, 2.5: 4, 'k': 5} | tojson }}",
            "{\"true\": 1, \"null\": 2, \"2.5\": 4, \"k\": 5}",
        ),
        ("{{ {false: 1} | tojson }}", "{\"false\": 1}"),
        (
            "{{ {1: 'a', 2: 'b'} | tojson(sort_keys=true) }}",
            "{\"1\": \"a\", \"2\": \"b\"}",
        ),
        ("{{ {1: 'a', 'b': 2} | tojson(sort_keys=true) }}", "!ERR"),
        ("{{ (1, [2]) | tojson }}", "[1, [2]]"),
        (
            "{{ 'caf\u{e9}\u{7f}~' | tojson(ensure_ascii=true) }} {{ '\u{7f}' | tojson }}",
            "\"caf\\u00e9\\u007f~\" \"\u{7f}\"",
        ),
    ]);
}

#[test]
fn namespaces_and_macros_print_like_python() {
    check(&[
        (
            "{% set ns = namespace(a=1, b='x') %}{{ ns }}",
            "<Namespace {'a': 1, 'b': 'x'}>",
        ),
        ("{{ namespace(a=1) | string }}", "<Namespace {'a': 1}>"),
        (
            "{% set ns = namespace(a=1) %}{{ [ns] }}",
            "[<Namespace {'a': 1}>]",
        ),
        ("{% set ns = namespace() %}{{ ns }}", "<Namespace {}>"),
        ("{% set ns = namespace(a=1) %}{{ ns | tojson }}", "!ERR"),
        ("{{ [namespace(a=1)] | tojson }}", "!ERR"),
        ("{% set ns = namespace(a=1) %}{{ ns | length }}", "!ERR"),
        (
            "{% set ns = namespace(a=1) %}{{ ns is mapping }} {{ ns is iterable }} {{ ns is sequence }}",
            "False False False",
        ),
        ("{% set ns = namespace(a=1) %}{{ ns | attr('a') }}", "1"),
        ("{% set ns = namespace(a=1) %}{{ ns.items() }}", "!ERR"),
        ("{{ namespace(_x=1) }}", "!ERR"),
        ("{{ namespace({'_x': 1}) }}", "!ERR"),
        (
            "{% macro m() %}x{% endmacro %}{{ m }} {{ [m] }}",
            "<Macro 'm'> [<Macro 'm'>]",
        ),
    ]);
}

#[test]
fn a_namespace_that_would_hold_itself_is_unsupported() {
    check(&[
        (
            "{% set ns = namespace(a=1) %}{% set ns.x = ns %}{{ 'x' ~ ns }}",
            "!UNSUPPORTED",
        ),
        (
            "{% set ns = namespace(a=1) %}{% set ns.x = {'k': [ns]} %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% set ns = namespace(a=1) %}{% set ns.x = {ns: 1} %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% set a = namespace() %}{% set a.l = [a] %}{{ 'x' ~ a.l }}",
            "!UNSUPPORTED",
        ),
        (
            "{% set a = namespace(v=1) %}{% set b = namespace(a=a) %}{% set a.b = b %}{{ 'x' ~ a }}",
            "!UNSUPPORTED",
        ),
        (
            "{% set a = namespace(v=1) %}{% set b = namespace(a=[a]) %}{{ b }}",
            "<Namespace {'a': [<Namespace {'v': 1}>]}>",
        ),
        (
            "{% set ns = namespace(a=[1]) %}{% set ns.b = ns.a %}{{ ns }}",
            "<Namespace {'a': [1], 'b': [1]}>",
        ),
        (
            "{% set ns = namespace(v=[]) %}{% for i in range(64) %}{% set ns.v = [ns.v, ns.v] %}{% endfor %}{{ ns.v | length }}",
            "2",
        ),
        (
            "{% set ns = namespace(a=1) %}{% set ns.x = [ns] + ([1] | select) %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% set ns = namespace(a=1) %}{% set ns.x = ([1] + [2]) + [[ns]] %}x",
            "!UNSUPPORTED",
        ),
    ]);
}

/// Runs `f` on a thread with the 2 MiB stack `cargo test` gives its test threads.
fn on_small_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(2 << 20)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

/// How deep transformers (Python 3.13) prints, compares, hashes and serialises nested values.
const DEPTH: usize = 9_990;

/// `{% set ns.v = <wrap> %}` and `{% set ns.w = <wrap> %}` `n` times (`X` is the old value),
/// then `tail`.
fn grow(wrap: &str, n: usize, tail: &str) -> String {
    let (v, w) = (wrap.replace('X', "ns.v"), wrap.replace('X', "ns.w"));
    format!(
        "{{% set ns = namespace(v=[], w=[]) %}}{{% for i in range({n}) %}}{{% set ns.v = {v} %}}\
         {{% set ns.w = {w} %}}{{% endfor %}}{tail}"
    )
}

fn owned(cases: &[(String, String)]) -> Vec<(&str, &str)> {
    cases
        .iter()
        .map(|(a, b)| (a.as_str(), b.as_str()))
        .collect()
}

#[test]
fn values_nest_as_deep_as_python_handles_them() {
    on_small_stack(|| {
        let lists = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        let cases = [
            (
                grow(
                    "[X]",
                    DEPTH - 1,
                    "{{ ns.v }}|{{ ns.v | tojson }}|{{ 'x' ~ ns.v }}",
                ),
                format!("{0}|{0}|x{0}", lists(DEPTH)),
            ),
            (
                grow(
                    "[X]",
                    DEPTH,
                    "{{ ns.v == ns.w }} {{ ns.v < ns.w }} {{ ns.v in [ns.w] }} \
                     {{ {ns.v | string: 1} | length }} {{ [ns.v, ns.w] | sort | length }}",
                ),
                "True False True 1 2".to_string(),
            ),
            (
                grow(
                    "{'k': X}",
                    DEPTH - 1,
                    "{{ ns.v == ns.w }} {{ ns.v | tojson | length }}",
                ),
                format!("True {}", 7 * (DEPTH - 1) + 2),
            ),
            // Python prints namespaces through Python code, which stops near 995 levels.
            (
                grow("namespace(p=X)", 990, "{{ ns.v }}"),
                format!("{}[]{}", "<Namespace {'p': ".repeat(990), "}>".repeat(990)),
            ),
            (
                grow("namespace(p=X)", 1000, "{{ ns.v }}"),
                "!UNSUPPORTED".to_string(),
            ),
        ];
        check(&owned(&cases));
    });
}

/// Values, lists and output past the size limit are unsupported, so a value that doubles on
/// every loop step cannot use up memory (transformers runs out of it there).
#[test]
fn values_and_output_past_the_size_limit_are_unsupported() {
    let double = |start: &str, step: &str| {
        format!(
            "{{% set ns = namespace(v={start}) %}}{{% for i in range(40) %}}\
             {{% set ns.v = {step} %}}{{% endfor %}}x"
        )
    };
    let big = "{% set big = 'x' * 100000000 %}";
    let cases = [
        double("'x'", "ns.v ~ ns.v"),
        format!("{big}{{% set x = (big, big, big) | tojson %}}x"),
        format!("{big}{{{{ big | replace('x', 'y' * 10000) }}}}"),
        "{{ ([1] * 5000000) + ([1] * 5000000) }}".to_string(),
        "{{ [1] * 10000000 }}".to_string(),
        // minijinja's own cap on `*`.
        "{{ 'x' * 200000000 }}".to_string(),
        format!(
            "{big}{{% set c %}}{{% for i in range(4) %}}{{{{ big }}}}{{% endfor %}}\
             {{% endset %}}{{{{ c | length }}}}"
        ),
        format!("{big}{{% for i in range(4) %}}{{{{ big }}}}{{% endfor %}}"),
        format!("{big}{{{{ big }}}}{{{{ big }}}}{{{{ big }}}}"),
        // `~` prints through `Display`, which cannot fail, so the error is only recorded.
        r"{% set b = '\\' * 100000000 %}{% set x = '' ~ {'a': b, 'b': b, 'c': b}.items() %}x"
            .to_string(),
    ];
    for src in &cases {
        match render_with(src, &[]) {
            Err(TurbonnxError::Unsupported(m)) if m.contains("too large") => {}
            other => panic!("{src}\n    got {:?}", other.map(|s| s.len())),
        }
    }
}

/// The size limit is 256 MiB of text exactly.
#[test]
fn a_value_of_exactly_the_size_limit_renders() {
    let quarter = "{% set a = 'x' * 67108864 %}{% set b = a ~ a ~ a ~ a %}";
    assert_eq!(
        render(&format!("{quarter}{{{{ b | length }}}}")),
        "268435456"
    );
    assert!(matches!(
        render_with(&format!("{quarter}{{% set c = b ~ 'y' %}}x"), &[]),
        Err(TurbonnxError::Unsupported(m)) if m.contains("too large")
    ));
}

/// A list that holds itself twice, 40 levels deep, has 2^40 items when printed. Everything that
/// turns it into text stops at one size limit instead of filling memory: output, `string`,
/// `tojson`, `join`, and the engine's own conversions (`~`, `format`, string arguments of
/// filters and tests).
#[test]
fn every_printer_stops_at_the_size_limit() {
    let shared = |start: &str, step: &str, tail: &str| {
        format!(
            "{{% set ns = namespace(v={start}) %}}{{% for i in range(40) %}}\
             {{% set ns.v = {step} %}}{{% endfor %}}{tail}"
        )
    };
    let list = |tail: &str| shared("[1]", "[ns.v, ns.v]", tail);
    let cases = [
        list("{% set s = '' ~ ns.v %}x"),
        list("{% set s = ns.v ~ '' %}x"),
        list("{% set s = ns.v | trim %}x"),
        list("{% set s = ns.v | lower %}x"),
        list("{% set s = '%s' | format(ns.v) %}x"),
        shared(
            "{'a': 1}",
            "{'a': ns.v, 'b': ns.v}",
            "{% set s = '' ~ ns.v %}x",
        ),
        shared("(1,)", "(ns.v, ns.v)", "{% set s = '' ~ ns.v %}x"),
        list("{{ ns.v | tojson | length }}"),
    ];
    let n = cases.len();
    let (done, wait) = std::sync::mpsc::channel();
    for src in cases {
        let done = done.clone();
        std::thread::spawn(move || {
            let got = render_with(&src, &[]);
            let _ = done.send((src, got));
        });
    }
    drop(done);
    for _ in 0..n {
        let (src, got) = wait
            .recv_timeout(std::time::Duration::from_secs(120))
            .expect("printing a shared list finishes or fails promptly");
        match got {
            Err(TurbonnxError::Unsupported(m)) if m.contains("too large") => {}
            other => panic!("{src}\n    got {:?}", other.map(|s| s.len())),
        }
    }
    // 16 MiB of a list or dict prints, in fuel units the same limit as 256 MiB of text.
    for printed in ["('' ~ v)", "(v | tojson)"] {
        let wide = format!("{{% set v = ['x' * 1000] * 16000 %}}{{{{ {printed} | length }}}}");
        assert_eq!(render_with(&wide, &[]).unwrap(), "16064000", "{printed}");
        let wider = format!("{{% set v = ['x' * 1000] * 17000 %}}{{{{ {printed} | length }}}}");
        assert!(
            matches!(
                render_with(&wider, &[]),
                Err(TurbonnxError::Unsupported(m)) if m.contains("too large")
            ),
            "{printed}"
        );
    }
}

/// Applies `step` to a list `per` times on each of `levels` nested loop levels (`X` is the
/// list), then renders `tail`.
fn stacked(start: &str, step: &str, levels: usize, per: usize, tail: &str) -> String {
    let steps = format!("{{% set x = {} %}}", step.replace('X', "x")).repeat(per);
    format!(
        "{{% for x in [{start}] recursive %}}{{% if loop.depth < {levels} %}}{steps}\
         {{{{ loop([x]) }}}}{{% else %}}{tail}{{% endif %}}{{% endfor %}}"
    )
}

/// `x * n` builds a new list, as in Python. Applied a million times over it leaves a list, not
/// a million views of views that overflow the stack when read.
#[test]
fn repeated_lists_are_new_lists() {
    check(&[(
        "{{ [1, 2] * 2 }} {{ 2 * (1, 2) }} {{ [1] * 0 }} {{ [1] * -1 }} {{ ([1] * 2) is sequence }}",
        "[1, 2, 1, 2] (1, 2, 1, 2) [] [] True",
    )]);
    on_small_stack(|| {
        let start = std::time::Instant::now();
        let cases = [
            (
                format!(
                    "{{% for x in [[1]] recursive %}}{{% if loop.depth < 1100 %}}\
                     {{{{ loop([x{}]) }}}}{{% else %}}{{{{ x }}}} {{{{ x | list | length }}}}\
                     {{% endif %}}{{% endfor %}}",
                    " * 1".repeat(900)
                ),
                "[1] 1",
            ),
            (
                stacked("[1]", "(X + []) * 1", 25, 900, "{{ x }} {{ x == [1] }}"),
                "[1] True",
            ),
            // a namespace check that walked a view of a view of ... was quadratic.
            (
                "{% set ns = namespace(v=[1]) %}{% for i in range(20000) %}\
                 {% set ns.v = ns.v * 1 %}{% endfor %}{{ ns.v }}"
                    .to_string(),
                "[1]",
            ),
        ];
        check(&owned(&cases.map(|(src, want)| (src, want.to_string()))));
        assert!(
            start.elapsed() < std::time::Duration::from_secs(30),
            "{:?}",
            start.elapsed()
        );
    });
}

const JINJA2_FILTERS: [&str; 54] = [
    "abs",
    "attr",
    "batch",
    "capitalize",
    "center",
    "count",
    "d",
    "default",
    "dictsort",
    "e",
    "escape",
    "filesizeformat",
    "first",
    "float",
    "forceescape",
    "format",
    "groupby",
    "indent",
    "int",
    "items",
    "join",
    "last",
    "length",
    "list",
    "lower",
    "map",
    "max",
    "min",
    "pprint",
    "random",
    "reject",
    "rejectattr",
    "replace",
    "reverse",
    "round",
    "safe",
    "select",
    "selectattr",
    "slice",
    "sort",
    "string",
    "striptags",
    "sum",
    "title",
    "tojson",
    "trim",
    "truncate",
    "unique",
    "upper",
    "urlencode",
    "urlize",
    "wordcount",
    "wordwrap",
    "xmlattr",
];
const JINJA2_TESTS: [&str; 39] = [
    "!=",
    "<",
    "<=",
    "==",
    ">",
    ">=",
    "boolean",
    "callable",
    "defined",
    "divisibleby",
    "eq",
    "equalto",
    "escaped",
    "even",
    "false",
    "filter",
    "float",
    "ge",
    "greaterthan",
    "gt",
    "in",
    "integer",
    "iterable",
    "le",
    "lessthan",
    "lt",
    "mapping",
    "ne",
    "none",
    "number",
    "odd",
    "sameas",
    "sequence",
    "string",
    "test",
    "true",
    "undefined",
    "upper",
    "lower",
];

/// The engine's own filters, tests and `debug` function are unknown here, as they are to
/// Jinja2, so HF fails on a template that uses one. Jinja2's names are all known.
#[test]
fn only_jinja2_names_are_known() {
    let engine_only = [
        ("filter", "bool", "1 | bool"),
        ("filter", "chain", "[1] | chain([2])"),
        ("filter", "lines", "'a' | lines"),
        ("filter", "split", "'a b' | split"),
        ("filter", "zip", "[1] | zip([2])"),
        ("test", "endingwith", "'ab' is endingwith('b')"),
        ("test", "int", "1 is int"),
        ("test", "safe", "1 is safe"),
        ("test", "startingwith", "'ab' is startingwith('a')"),
        ("function", "debug", "debug()"),
    ];
    for (kind, name, expr) in engine_only {
        let src = format!("{{{{ {expr} }}}}");
        match render_with(&src, &[]) {
            Err(TurbonnxError::Unsupported(m))
                if m.contains(&format!("unknown {kind}")) && m.contains(name) => {}
            other => panic!("{src}\n    got {other:?}"),
        }
        if kind != "function" {
            let known = format!("{{{{ '{name}' is {kind} }}}}");
            assert_eq!(render(&known), "False", "{known}");
        }
    }
    assert_eq!(render("{{ debug is defined }}|{{ debug }}"), "False|");
    for (kind, names) in [("filter", &JINJA2_FILTERS[..]), ("test", &JINJA2_TESTS[..])] {
        for name in names {
            let known = format!("{{{{ '{name}' is {kind} }}}}");
            assert_eq!(render(&known), "True", "{known}");
        }
    }
    check(&[
        ("{{ 'abc' | truncate(2) }}", "!UNSUPPORTED"),
        ("{{ 1 is callable }}", "!UNSUPPORTED"),
        // Jinja2 gives `it&#39;s &lt;b&gt;` and `&lt;` as markup, which escapes what joins it.
        ("{{ \"it's <b>\" | e }}", "!UNSUPPORTED"),
        ("{{ '<' | escape }}", "!UNSUPPORTED"),
        ("{{ '<' | safe }}", "<"),
    ]);
}

/// Jinja2 looks a filter or test up when it compiles the template, so HF fails on an unknown
/// one in code that never runs. Directly inside an `if` it waits until the code runs.
#[test]
fn unknown_names_fail_where_jinja2_compiles_them() {
    check(&[
        ("{% if false %}{{ [1] | zip }}{% endif %}x", "x"),
        ("{% if false %}{{ 'a b' | split }}{% endif %}x", "x"),
        ("{% if true %}x{% else %}{{ 1 is int }}{% endif %}", "x"),
        ("{{ 'x' if true else (1 | nosuch) }}", "x"),
        ("{% if false %}{% set y = 1 | nosuch %}{% endif %}x", "x"),
        (
            "{% if false %}{% for i in [1] | nosuch %}{% endfor %}{% endif %}x",
            "x",
        ),
        (
            "{% if false %}{% with a = 1 | nosuch %}{% endwith %}{% endif %}x",
            "x",
        ),
        (
            "{% if false %}{% call m(1 | nosuch) %}{% endcall %}{% endif %}x",
            "x",
        ),
        (
            "{% for i in [] %}{% if true %}{{ 1 | nosuch }}{% endif %}{% endfor %}x",
            "x",
        ),
        ("{% if 1 | nosuch %}{% endif %}x", "!UNSUPPORTED"),
        (
            "{% for i in [] %}{{ 1 | nosuch }}{% endfor %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% macro m() %}{{ 1 is nosuch }}{% endmacro %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% for i in [] %}{% filter nosuch %}a{% endfilter %}{% endfor %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% if false %}{% for i in [1] %}{{ 'a b' | split }}{% endfor %}{% endif %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% if false %}{% for i in [1] if i is nosuch %}{% endfor %}{% endif %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% if false %}{% set y %}{{ 1 | zip }}{% endset %}{% endif %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% if false %}{% set y | nosuch %}a{% endset %}{% endif %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% if false %}{% filter nosuch %}a{% endfilter %}{% endif %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% if false %}{% with a = 1 %}{{ a | nosuch }}{% endwith %}{% endif %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% if false %}{% macro m(a=1 | nosuch) %}{% endmacro %}{% endif %}x",
            "!UNSUPPORTED",
        ),
        (
            "{% if false %}{% autoescape 1 | nosuch %}{% endautoescape %}{% endif %}x",
            "!UNSUPPORTED",
        ),
    ]);
}

/// Jinja2 runs `map`, `select` and their kin lazily, so HF renders a template whose error sits
/// in one that is never read. They run at once here, and the error is `Unsupported`.
#[test]
fn errors_inside_lazy_filters_are_unsupported() {
    check(&[
        ("{% set f = [1] | map('list') %}x", "!UNSUPPORTED"),
        ("{% set f = 5 | select %}x", "!UNSUPPORTED"),
        ("{% set f = [1] | batch(0) %}x", "!UNSUPPORTED"),
        ("{% set f = [1] | slice('a') %}x", "!UNSUPPORTED"),
        ("{% set f = [1] | selectattr() %}x", "!UNSUPPORTED"),
        ("{% set f = 5 | unique %}x", "!UNSUPPORTED"),
        ("{% set f = 5 | items %}x", "!UNSUPPORTED"),
        (
            "{{ ['a'] | map('float', default='q') | list }}",
            "!UNSUPPORTED",
        ),
        ("{{ [1, 2] | map('string') | join(',') }}", "1,2"),
    ]);
}

/// Jinja2's `attribute` arguments take an index as well as a name.
#[test]
fn attributes_can_be_indexes() {
    let d = "{% set d = [[2, 'b'], [1, 'a'], [2, 'c']] %}";
    let cases = [
        (
            "{{ d | groupby(0) }}",
            "[(1, [[1, 'a']]), (2, [[2, 'b'], [2, 'c']])]",
        ),
        (
            "{% for k, g in d | groupby(0) %}{{ k }}:{{ g }};{% endfor %}",
            "1:[[1, 'a']];2:[[2, 'b'], [2, 'c']];",
        ),
        (
            "{{ d | groupby(attribute=1) | length }} {{ d | groupby('0') | length }}",
            "3 2",
        ),
        (
            "{% set g = (d | groupby(0))[1] %}{{ g.list is sequence }} {{ g[1] is sequence }}",
            "True True",
        ),
        (
            "{{ d | sort(attribute=0) }}",
            "[[1, 'a'], [2, 'b'], [2, 'c']]",
        ),
        (
            "{{ d | min(attribute=0) }} {{ d | max(attribute=1) }}",
            "[1, 'a'] [2, 'c']",
        ),
        (
            "{{ d | sum(attribute=0) }} {{ d | sum(0) }} {{ d | sum(attribute=0, start=10) }}",
            "5 5 15",
        ),
        (
            "{{ d | unique(attribute=0) | list }}",
            "[[2, 'b'], [1, 'a']]",
        ),
        (
            "{{ d | join(',', 0) }} {{ d | join(attribute=1) }}",
            "2,1,2 bac",
        ),
        ("{{ d | groupby(-1) }}", "!UNSUPPORTED"),
        ("{{ d | groupby(none) }}", "!UNSUPPORTED"),
        ("{{ d | groupby(true) }}", "!UNSUPPORTED"),
        ("{{ d | sort(attribute=-1) }}", "!UNSUPPORTED"),
    ]
    .map(|(src, want)| (format!("{d}{src}"), want.to_string()));
    check(&owned(&cases));
}

/// What collects an iterable into a list stops at the size limit instead of failing once the
/// list is built: an endless iterable from the host runs into it, not into the work limit.
#[test]
fn collecting_stops_at_the_size_limit() {
    use minijinja::{Environment, Value as Jv, context};
    let mut env = Environment::new();
    // enough for 16M items, twice what the size limit lets a list hold.
    env.set_fuel(Some(8_000_000));
    let err = env
        .render_str(
            "{{ endless | list | length }}",
            context! { endless => Jv::make_iterable(|| 0u64..) },
        )
        .unwrap_err();
    assert!(
        err.detail().is_some_and(|d| d.contains("too large")),
        "{err}"
    );
    assert!(minijinja::patch::take_too_large());
}

/// Telling a dict from a namespace must not print it: a growing chain of `dict_items` would
/// then take quadratic time.
#[test]
fn telling_dicts_apart_does_not_print_them() {
    let start = std::time::Instant::now();
    let out = render(&grow(
        "{'k': X}.items()",
        10_000,
        "{{ ns.v | list | length }}",
    ));
    assert_eq!(out, "1");
    assert!(
        start.elapsed() < std::time::Duration::from_secs(5),
        "{:?}",
        start.elapsed()
    );
}

#[test]
fn values_nested_deeper_than_python_handles_are_unsupported() {
    on_small_stack(|| {
        let n = 12_000;
        let mut cases = Vec::new();
        for wrap in [
            "[X]",
            "{'k': X}",
            "(X,)",
            "namespace(p=X)",
            "[X][0:]",
            "[X][::1]",
        ] {
            for tail in [
                "{{ ns.v }}",
                "{{ 'x' ~ ns.v }}",
                "{{ ns.v | string }}",
                "{{ ns.v | tojson }}",
                "{{ ns.v == ns.w }}",
                "{{ ns.v in [ns.w] }}",
                "{{ {ns.v: 1} | length }}",
                "{{ [ns.v, ns.w] | sort | length }}",
            ] {
                // Python cannot serialise a namespace at any depth, and compares two by
                // identity without looking inside.
                let ns = wrap.starts_with("namespace");
                let want = if ns && tail.contains("tojson") {
                    "!ERR"
                } else if ns && (tail.contains("==") || tail.contains(" in ")) {
                    "False"
                } else {
                    "!UNSUPPORTED"
                };
                cases.push((grow(wrap, n, tail), want.to_string()));
            }
        }
        cases.push((
            grow("[X]", n, "{{ ns.v < ns.w }}"),
            "!UNSUPPORTED".to_string(),
        ));
        check(&owned(&cases));
    });
}

#[test]
fn values_of_any_depth_drop_without_overflowing() {
    on_small_stack(|| {
        let n = 100_000;
        let mut cases = Vec::new();
        for wrap in [
            "[X]",
            "{'k': X}",
            "(X,)",
            "namespace(p=X)",
            "cycler(X)",
            "[X] | select",
            "[X][0:]",
            "[X][::1]",
            "[X][0:] + []",
            "[X][1:][0:]",
        ] {
            cases.push((grow(wrap, n, "x"), "x".to_string()));
            cases.push((
                grow(wrap, n, "{% set ns.v = [] %}{% set ns.w = [] %}{{ ns.v }}"),
                "[]".to_string(),
            ));
        }
        check(&owned(&cases));
    });
}

#[test]
fn engine_operations_stop_at_the_depth_limit() {
    use minijinja::Value as Jv;
    use minijinja::patch::take_too_deep;
    use std::hash::{DefaultHasher, Hash};
    fn deep(n: usize) -> Jv {
        (0..n).fold(Jv::from(Vec::<Jv>::new()), |v, _| Jv::from(vec![v]))
    }
    /// Renders its child with `Display`; lists render their items with `Debug`.
    #[derive(Debug)]
    struct Wrap(Jv);
    impl minijinja::value::Object for Wrap {
        fn render(
            self: &std::sync::Arc<Self>,
            f: &mut std::fmt::Formatter<'_>,
        ) -> std::fmt::Result {
            write!(f, "<{}>", self.0)
        }
    }
    on_small_stack(|| drop(deep(1_000_000)));
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let (a, b) = (deep(12_000), deep(12_000));
            assert!(!take_too_deep());
            assert!(a != b);
            assert!(take_too_deep(), "eq");
            let _ = a.cmp(&b);
            assert!(take_too_deep(), "cmp");
            a.hash(&mut DefaultHasher::new());
            assert!(take_too_deep(), "hash");
            let w = (0..12_000).fold(Jv::from(0), |v, _| Jv::from_object(Wrap(v)));
            let _ = w.to_string();
            assert!(take_too_deep(), "Display");
            let _ = format!("{a:?}");
            assert!(take_too_deep(), "Debug");
            assert!(serde_json::to_string(&a).is_err());
            assert!(take_too_deep(), "Serialize");
            let (c, d) = (deep(100), deep(100));
            assert!(c == d && c.to_string() == d.to_string());
            assert!(serde_json::to_string(&c).is_ok());
            assert!(!take_too_deep());
        })
        .unwrap()
        .join()
        .unwrap();
}

/// An iterable built from a closure can read from another one. Reading through more of them
/// than the depth limit yields nothing and is recorded, whether each makes its source's
/// iterator when it is made or on its first step.
#[test]
fn lazy_iterables_stop_at_the_depth_limit() {
    use minijinja::Value as Jv;
    use minijinja::patch::take_too_deep;
    type Items<'a> = Box<dyn Iterator<Item = Jv> + Send + Sync + 'a>;
    fn eager(v: &Jv) -> Items<'_> {
        Box::new(v.try_iter().into_iter().flatten())
    }
    fn on_first_step(v: &Jv) -> Items<'_> {
        Box::new(std::iter::once(()).flat_map(|()| v.try_iter().into_iter().flatten()))
    }
    fn stack(make: fn(&Jv) -> Items<'_>, n: usize) -> Jv {
        (0..n).fold(Jv::from(vec![1]), |v, _| Jv::make_object_iterable(v, make))
    }
    // half the stack a render gets.
    std::thread::Builder::new()
        .stack_size(32 << 20)
        .spawn(|| {
            for make in [eager, on_first_step] {
                let shallow = stack(make, 9_000);
                assert_eq!(shallow.try_iter().unwrap().count(), 1);
                assert!(!take_too_deep());
                let deep = stack(make, 1_000_000);
                assert_eq!(deep.try_iter().unwrap().count(), 0);
                assert!(take_too_deep());
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn deep_caller_values_print_or_are_unsupported() {
    fn nested(n: usize) -> Message {
        let mut v = serde_json::json!([]);
        for _ in 0..n {
            v = serde_json::json!([v]);
        }
        let mut m = Message::new("user", "hi");
        m.0.insert("x".into(), v);
        m
    }
    // serde_json clones and drops recursively, so the caller needs a large stack for this input.
    std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(|| {
            let lists = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
            for src in ["{{ messages[0].x }}", "{{ messages[0].x | tojson }}"] {
                assert_eq!(render_with(src, &[nested(2000)]).unwrap(), lists(2001));
                assert!(
                    matches!(
                        render_with(src, &[nested(12_000)]),
                        Err(TurbonnxError::Unsupported(_))
                    ),
                    "{src}"
                );
            }
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn expressions_nested_past_the_parser_limit_are_unsupported() {
    on_small_stack(|| {
        let deep = |s: String| (s, "!UNSUPPORTED".to_string());
        let n = 5000;
        let cases = [
            deep(format!("{{{{ 1{} }}}}", " + 1".repeat(n))),
            deep(format!("{{{{ 'a'{} }}}}", " ~ 'a'".repeat(n))),
            deep(format!("{{{{ x{} }}}}", "|trim".repeat(n))),
            deep(format!("{{{{ x{} }}}}", " is defined".repeat(n))),
            deep(format!("{{{{ x{} }}}}", ".a".repeat(n))),
            deep(format!("{{{{ x{} }}}}", "[0]".repeat(n))),
            deep(format!("{{{{ {}x }}}}", "not ".repeat(n))),
            deep(format!("{{{{ {}1 }}}}", "- ".repeat(n))),
            deep(format!("{{{{ 1{} }}}}", " if x else 1".repeat(n))),
            deep(format!("{{{{ 1{} }}}}", " if x".repeat(n))),
            deep(format!(
                "{{% filter {} %}}x{{% endfilter %}}",
                vec!["trim"; n].join("|")
            )),
            (
                format!("{{{{ 1{} }}}}", " + 1".repeat(400)),
                "401".to_string(),
            ),
            (
                format!("{{{{ 'x'{} }}}}", "|trim".repeat(100)),
                "x".to_string(),
            ),
        ];
        let cases: Vec<(&str, &str)> = cases
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        check(&cases);
    });
}

/// `str.join` and `str.replace` have their size worked out before the string is built; what
/// they answer is still Python's.
#[test]
fn str_join_and_replace_work_like_python() {
    check(&[
        (
            "{{ '-'.join('abc') }}|{{ ', '.join(['a', 'b']) }}|{{ ''.join([]) }}|\
             {{ 'x'.join(['a']) }}|{{ ''.join(['a', 'b'] | map('upper')) }}",
            "a-b-c|a, b||a|AB",
        ),
        (
            "{{ ','.join(['a', 'b'] | select) }}|{{ '/'.join(('a', 'b')) }}|\
             {{ '+'.join({'k': 1}.keys()) }}|{{ ','.join(nope) }}",
            "a,b|a/b|k|",
        ),
        ("{{ ','.join() }}", "!UNSUPPORTED"),
        ("{{ ','.join(['a'], ['b']) }}", "!UNSUPPORTED"),
        ("{{ ','.join(5) }}", "!UNSUPPORTED"),
        ("{{ ','.join(iterable=['a']) }}", "!UNSUPPORTED"),
        ("{{ ','.join(['a'], x=1) }}", "!UNSUPPORTED"),
        (
            "{{ 'a-b-c'.replace('-', '--') }}|{{ 'abc'.replace('', '.') }}|\
             {{ 'aaa'.replace('a', 'bb', 2) }}|{{ 'aaa'.replace('a', 'bb', -1) }}|\
             {{ 'aaa'.replace('a', 'bb', 0) }}|{{ 'abc'.replace('', '.', 2) }}",
            "a--b--c|.a.b.c.|bbbba|bbbbbb|aaa|.a.bc",
        ),
        (
            "{{ 'a-b-c' | replace('-', '--') }}|{{ 'abc' | replace('', '.') }}|\
             {{ 'aaa' | replace('a', 'bb', 2) }}|{{ 'aaa' | replace('a', '') }}|\
             {{ '' | replace('', 'x') }}",
            "a--b--c|.a.b.c.|bbbba||x",
        ),
    ]);
}

#[test]
fn escapes_and_slices_work_like_python() {
    check(&[
        (
            r"{{ '\U0001F600|\a|\v|\/|\q' }}",
            "\u{1F600}|\u{7}|\u{b}|\\/|\\q",
        ),
        (r"{{ '\U0001F6' }}", "!ERR"),
        (r"{{ '\UFFFFFFFF' }}", "!ERR"),
        ("{{ none[1:] }}|{{ none[1:] is undefined }}", "|True"),
        ("{{ nope[1:] }}", "!ERR"),
        (
            "{{ [1, 2, 3][1:] }} {{ (1, 2, 3)[::2] }} {{ [1, 2, 3][::-1] }} {{ ([1, 2] + [3])[1:] }} \
             {{ ([1] * 3)[1:] }} {{ 'abc'[1:] }}",
            "[2, 3] (1, 3) [3, 2, 1] [2, 3] [1, 1] bc",
        ),
    ]);
}

#[test]
fn generators_of_generators_render() {
    check(&[(
        "{{ [{'a': 1}] | map('items') | map('list') | list }} {{ messages | map('items') | map('list') | list }} \
         {{ [[1, 2]] | map('reverse') | map('list') | list }}",
        "[[('a', 1)]] [[('role', 'user'), ('content', 'hi')]] [[2, 1]]",
    )]);
}

#[test]
fn iterating_none_is_an_error() {
    check(&[
        ("{% for t in tools %}{{ t }}{% endfor %}x", "!ERR"),
        ("{{ none | join }}", "!ERR"),
        ("{{ none | list }}", "!ERR"),
        ("{{ none | sort }}", "!ERR"),
        ("{{ none | unique | list }}", "!ERR"),
        ("{{ none | batch(2) | list }}", "!ERR"),
        ("{{ none | min }}", "!ERR"),
        ("{{ none | sum }}", "!ERR"),
        (
            "{{ tools is none }} {{ tools == none }} {% if tools %}y{% else %}n{% endif %} {{ tools is not none }}",
            "True True n False",
        ),
        ("{% for t in nope %}{% endfor %}{{ nope | list }}", "[]"),
        (
            "{{ none | select | list }} {{ none | map('x') | list }} {{ none | rejectattr('a') | list }}",
            "[] [] []",
        ),
    ]);
}

#[test]
fn ordering_values_python_cannot_order_is_an_error() {
    check(&[
        ("{{ 'a' < 1 }}", "!ERR"),
        ("{{ none > 1 }}", "!ERR"),
        ("{{ [1] < 2 }}", "!ERR"),
        ("{{ {} < {} }}", "!ERR"),
        ("{{ none <= none }}", "!ERR"),
        ("{{ [1, 'a'] < [1, 2] }}", "!ERR"),
        ("{{ [[1]] >= [['a']] }}", "!ERR"),
        ("{{ [1] < (1,) }}", "!ERR"),
        ("{{ range(2) < range(3) }}", "!ERR"),
        ("{{ 'a' < nope }}", "!ERR"),
        (
            "{{ 1 < 2.5 }} {{ true < 2 }} {{ 'a' < 'b' }} {{ 1 >= 1.0 }} {{ [1, 'a'] < [2, 1] }} \
             {{ [1, 'a'] < [1, 'b'] }} {{ [1, 2] <= [1] }} {{ (1, 2) > (1, 1) }} {{ [{'a': 1}] < [{'a': 1}] }} \
             {{ [] < [none] }}",
            "True True True True True True False True False True",
        ),
        ("{{ 'a' < 'b' < 1 }}", "!ERR"),
        ("{% set a = 'a' %}{{ 1 < 2 < a }}", "!ERR"),
        (
            "{{ 2 < 1 < 'a' }} {{ 1 < 2 < 3 }} {{ 1 < 2 > 3 }}",
            "False True False",
        ),
        ("{{ 1 is lt('a') }}", "!ERR"),
        ("{{ none is le(1) }}", "!ERR"),
        ("{{ 'a' is gt(1) }}", "!ERR"),
        ("{{ [1] is ge(2) }}", "!ERR"),
        ("{{ 1 is lessthan('a') }}", "!ERR"),
        ("{{ 1 is greaterthan('a') }}", "!ERR"),
        (
            "{{ 1 is lt 2 }} {{ 'a' is gt 'b' }} {{ 1 is le 1.0 }} {{ 2 is greaterthan 1 }} \
             {{ 1 is ge true }} {{ 1 is lessthan 0 }}",
            "True False True True True False",
        ),
    ]);
}

/// Python cannot order macros, cyclers, joiners or namespaces: `sort`, `min`, `max`, `groupby`
/// and `dictsort` raise `TypeError` on two of them, or on two lists that differ only there.
/// The engine would order them by address, which changes from run to run.
#[test]
fn objects_python_cannot_order_are_unsupported() {
    let m = "{% macro a() %}{% endmacro %}{% macro b() %}{% endmacro %}";
    let c = "{% set c1 = cycler(1) %}{% set c2 = cycler(2) %}{% set j1 = joiner() %}{% set j2 = joiner() %}";
    let n = "{% set n1 = namespace(x=1) %}{% set n2 = namespace(x=1) %}";
    let refused = [
        format!("{m}{{{{ [b, a] | sort | map(attribute='name') | join }}}}"),
        format!("{m}{{{{ ([b, a] | min).name }}}}{{{{ ([b, a] | max).name }}}}"),
        format!("{m}{{{{ [a, a] | max }}}}"),
        format!(
            "{m}{{% for g in [{{'k': a}}, {{'k': b}}] | groupby('k') %}}{{{{ g.grouper.name }}}}{{% endfor %}}"
        ),
        format!(
            "{m}{{% for g in [{{'k': a}}, {{'k': a}}] | groupby('k') %}}{{{{ g.list | length }}}}{{% endfor %}}"
        ),
        format!("{m}{{{{ [[b], [a]] | sort | length }}}}"),
        format!("{m}{{{{ [{{'k': b}}, {{'k': a}}] | sort(attribute='k') | length }}}}"),
        format!("{m}{{{{ [{{'k': b}}, {{'k': a}}] | sort | length }}}}"),
        format!("{m}{{{{ {{'x': a, 'y': b}} | dictsort(by='value') | length }}}}"),
        format!("{c}{{{{ [c1, c2] | sort | length }}}}{{{{ [j1, j2] | sort | length }}}}"),
        format!("{n}{{{{ ([n1, n2] | max).x }}}}"),
        format!("{n}{{{{ [[n1], [n2]] | sort | length }}}}"),
    ];
    let cases: Vec<(String, String)> = refused
        .into_iter()
        .map(|src| (src, "!UNSUPPORTED".to_string()))
        .chain([
            (
                format!("{m}{{{{ [a] | sort | length }}}} {{{{ [a, a] | sort | length }}}}"),
                "1 2".into(),
            ),
            (
                format!("{m}{{{{ [[a, 1], [a, 0]] | sort | map('last') | join }}}}"),
                "01".into(),
            ),
            (
                format!("{m}{{{{ [{{'k': a}}, {{'k': a}}] | sort(attribute='k') | length }}}}"),
                "2".into(),
            ),
            (
                format!("{m}{{{{ [a, b, a] | unique | list | length }}}}"),
                "2".into(),
            ),
        ])
        .collect();
    check(&owned(&cases));
}

/// A namespace equals only itself, as in Python, whatever it holds.
#[test]
fn namespaces_are_equal_only_to_themselves() {
    check(&[
        (
            "{{ namespace(x=1) == namespace(x=1) }} {{ namespace(x=1) != namespace(x=1) }} \
             {{ [namespace()] == [namespace()] }} {{ namespace(x=1) == {'x': 1} }}",
            "False True False False",
        ),
        (
            "{% set n = namespace(x=1) %}{{ n == n }} {{ n != n }} {{ n in [namespace(x=1)] }} \
             {{ n in [n] }} {{ [n, namespace(x=1), n] | unique | list | length }}",
            "True False False True 2",
        ),
    ]);
}

/// A safe string is `Markup` in Jinja2, even with autoescape off: `+` escapes the other side,
/// and an item, slice or repeat of one is still `Markup`. `~`, macros, captured blocks and
/// filters such as `replace` and `join` give plain strings. What this engine would treat
/// differently is refused: `Markup`'s methods, which escape their arguments, and filters that
/// keep `Markup`.
#[test]
fn safe_strings_work_like_markup_or_are_unsupported() {
    check(&[
        (
            "{{ ('<b>' | safe) + '<' }}|{{ '<' + ('<b>' | safe) }}|{{ ('<' | safe) + ('>' | safe) }}|\
             {{ ('x' | safe) + '&<>\\'\"' }}|{{ ('a' | safe) + '<' + '>' }}|{{ ('\u{e9}' | safe) + '\u{e9}<' }}",
            "<b>&lt;|&lt;<b>|<>|x&amp;&lt;&gt;&#39;&#34;|a&lt;&gt;|\u{e9}\u{e9}&lt;",
        ),
        (
            "{{ ('<b>' | safe) ~ '<' }}|{{ (('<b>' | safe) ~ '<') + '<' }}|\
             {{ (('<' | safe) ~ ('>' | safe)) + '<' }}",
            "<b><|<b><<|<><",
        ),
        (
            "{{ ({'a': '<'} | tojson | safe) + '<' }}|{{ ({'a': '<'} | tojson) + '<' }}",
            "{\"a\": \"<\"}&lt;|{\"a\": \"<\"}<",
        ),
        (
            "{{ ('ab' | safe)[0] + '<' }}|{{ ('ab' | safe)[1:] + '<' }}|{{ (('a' | safe) * 2) + '<' }}|\
             {% for c in ('ab' | safe) %}{{ c + '<' }}{% endfor %}|{{ ('a<' | safe) | list }}",
            "a&lt;|b&lt;|aa&lt;|a<b<|['a', '<']",
        ),
        (
            "{{ (('a' | safe) | string) + '<' }}|{{ (('a' | safe) | default('x')) + '<' }}|\
             {{ (('a' | safe) | replace('a', '<')) + '<' }}|{{ (['a' | safe, '<'] | join) + '<' }}|\
             {{ ('<b>' | safe) | length }}",
            "a&lt;|a&lt;|<<|a<<|3",
        ),
        (
            "{{ ['<' | safe] }} {{ {'k': '<' | safe} }} {{ ['<' | safe] | tojson }}",
            "[Markup('<')] {'k': Markup('<')} [\"<\"]",
        ),
        (
            "{% set ns = namespace(s='' | safe) %}{% for x in ['<', '>'] %}\
             {% set ns.s = ns.s + x %}{% endfor %}{{ ns.s }}",
            "&lt;&gt;",
        ),
        (
            "{% macro m() %}<{% endmacro %}{% set c %}<{% endset %}{{ m() + '<' }}{{ c + '<' }}\
             {{ m() | upper }}",
            "<<<<<",
        ),
        ("{{ ('a' | safe).replace('a', '<') }}", "!UNSUPPORTED"),
        ("{{ ('<b>' | safe).join(['<', '>']) }}", "!UNSUPPORTED"),
        ("{{ ('ab' | safe).startswith('a') }}", "!UNSUPPORTED"),
        ("{{ ('a' | safe) | upper }}", "!UNSUPPORTED"),
        ("{{ ('ab' | safe) | first }}", "!UNSUPPORTED"),
        ("{{ ['a' | safe] | map('upper') | list }}", "!UNSUPPORTED"),
        (
            "{% set j = joiner('<' | safe) %}{{ j() }}{{ j() + '<' }}",
            "!UNSUPPORTED",
        ),
    ]);
}

/// The natural ways to build a prompt copy the whole text on every message. What counts
/// toward the memory limit is what a render holds, not what it has built, so these render
/// as they do under HF.
#[test]
fn a_prompt_built_message_by_message_renders() {
    let messages: Vec<Message> = (0..2000)
        .map(|i| {
            let role = if i % 2 == 0 { "user" } else { "assistant" };
            Message::new(role, &format!("{i:04}{}", "x".repeat(4092)))
        })
        .collect();
    let plus = "{%- set ns = namespace(s='') -%}{%- for m in messages -%}\
                {%- set ns.s = ns.s + '<|' + m.role + '|>' + m.content + '\\n' -%}\
                {%- endfor -%}{{ ns.s }}";
    let tilde = "{%- set ns = namespace(s='') -%}{%- for m in messages -%}\
                 {%- set ns.s = ns.s ~ m.content -%}{%- endfor -%}{{ ns.s }}";
    let content = |m: &Message| m.0["content"].as_str().unwrap().to_string();
    let role = |m: &Message| m.0["role"].as_str().unwrap().to_string();
    let want: String = messages
        .iter()
        .map(|m| format!("<|{}|>{}\n", role(m), content(m)))
        .collect();
    assert!(render_with(plus, &messages).unwrap() == want);
    let want: String = messages.iter().map(content).collect();
    assert!(render_with(tilde, &messages).unwrap() == want);
}

#[test]
fn namespaces_are_always_true() {
    check(&[(
        "{% set ns = namespace() %}{{ 'T' if ns else 'F' }}{{ ns is true }}",
        "TFalse",
    )]);
}

#[test]
fn dictsort_takes_only_dicts() {
    check(&[
        ("{{ {'b': 1, 'a': 2} | dictsort }}", "[('a', 2), ('b', 1)]"),
        ("{% set ns = namespace(a=1) %}{{ ns | dictsort }}", "!ERR"),
        ("{{ [1] | dictsort }}", "!ERR"),
    ]);
}

#[test]
fn recursion_deeper_than_supported_is_unsupported() {
    on_small_stack(|| {
        let f = |n: usize| {
            format!(
                "{{% macro f(n) %}}{{% if n %}}{{{{ f(n-1) }}}}{{% endif %}}{{% endmacro %}}{{{{ f({n}) }}}}x"
            )
        };
        let walk = |n: usize| {
            format!(
                "{{% for x in [{n}] recursive %}}{{% if x %}}{{{{ loop([x-1]) }}}}{{% endif %}}{{% endfor %}}x"
            )
        };
        let cases = [
            (f(194), "x".to_string()),
            (f(196), "!UNSUPPORTED".to_string()),
            (walk(240), "x".to_string()),
            (walk(2000), "!UNSUPPORTED".to_string()),
        ];
        check(&owned(&cases));
    });
}

#[test]
fn dict_views_print_like_python() {
    check(&[
        (
            "{{ {'a': 1}.items() }} {{ {'a': 1}.keys() }} {{ {'a': 1}.values() }} {{ {}.items() }}",
            "dict_items([('a', 1)]) dict_keys(['a']) dict_values([1]) dict_items([])",
        ),
        ("{{ 'x' ~ {'a': 1}.keys() }}", "xdict_keys(['a'])"),
        (
            "{{ {'a': 1}.items() | length }}|{{ ({'a': 1}.items())[0] }}|{{ 'a' in {'a': 1}.keys() }}",
            "1||True",
        ),
        ("{{ {'a': 1}.keys() | tojson }}", "!ERR"),
        (
            "{% for k, v in {'a': 1, 'b': 2}.items() %}{{ k }}={{ v }};{% endfor %}",
            "a=1;b=2;",
        ),
        (
            "{{ {'a': 1}.items() | first }} {{ {'a': 1}.keys() | join(',') }} {{ {'a': 1}.items() | list }}",
            "('a', 1) a [('a', 1)]",
        ),
        (
            "{{ {'a': 1}.items() is iterable }} {{ {'a': 1}.items() is sequence }}",
            "True False",
        ),
        (
            "{{ {'a': 1, 'b': 2}.values() | list }} {{ {'a': 1}.keys() | list }}",
            "[1, 2] ['a']",
        ),
        ("{{ {'a': 1}.items() | tojson }}", "!ERR"),
    ]);
}

#[test]
fn range_is_a_python_range() {
    check(&[
        (
            "{{ range(3) }} {{ range(2, 5) }} {{ range(0, 10, 2) }} {{ range(5, 1, -2) }} {{ range(0) }}",
            "range(0, 3) range(2, 5) range(0, 10, 2) range(5, 1, -2) range(0, 0)",
        ),
        (
            "{{ range(5, 1, -2) | list }} {{ range(3)[1] }} {{ range(3)[-1] }} {{ range(3) | length }} {{ range(3) | sum }} {{ 2 in range(3) }}",
            "[5, 3] 1 2 3 3 True",
        ),
        ("{% for i in range(2) %}{{ i }}{% endfor %}", "01"),
        ("{{ range(3) | tojson }}", "!ERR"),
        ("{{ range(1, 2, 0) }}", "!ERR"),
        ("{{ range(200000) | length }}", "!ERR"),
        ("{{ range(3) is sequence }}", "True"),
        ("{{ 'x' ~ range(2) }}", "xrange(0, 2)"),
        ("{{ range(3)[5] }}|{{ range(3)[-4] }}", "|"),
    ]);
}

#[test]
fn generator_filters_behave_like_generators() {
    check(&[
        ("{{ [1, 2] | select('odd') }}", "!UNSUPPORTED"),
        ("{{ [1] | map('string') }}", "!UNSUPPORTED"),
        ("{{ [1, 2] | reverse }}", "!UNSUPPORTED"),
        ("{{ [1, 1] | unique }}", "!UNSUPPORTED"),
        ("{{ [1, 2, 3] | batch(2) }}", "!UNSUPPORTED"),
        ("{{ [1, 2, 3] | slice(2) }}", "!UNSUPPORTED"),
        ("{{ messages | selectattr('role') }}", "!UNSUPPORTED"),
        ("{{ messages | rejectattr('role') }}", "!UNSUPPORTED"),
        ("{{ [1, 2] | reject('odd') }}", "!UNSUPPORTED"),
        ("{{ {'a': 1} | items }}", "!UNSUPPORTED"),
        ("{{ messages | selectattr('role') | length }}", "!ERR"),
        (
            "{{ ([1, 2] | select('odd'))[0] }}|{{ 'ab' | reverse }}",
            "|ba",
        ),
        (
            "{{ [1, 2, 3] | select('odd') | list }} {{ [1, 2, 3] | select('odd') | join(',') }} {{ [1, 2] | select('odd') | first }}",
            "[1, 3] 1,3 1",
        ),
        (
            "{% set g = [1, 2] | map('string') %}{{ g | list }}{{ g | list }}",
            "['1', '2'][]",
        ),
        ("{{ [1, 2] | select('odd') | tojson }}", "!ERR"),
        ("{{ [1, 2] | select('odd') | last }}", "!ERR"),
        (
            "{{ {'b': 1, 'a': 2} | items | list }} {{ [1, 2] | reverse | list }} {{ [3, 1] | select('odd') | sort }}",
            "[('b', 1), ('a', 2)] [2, 1] [1, 3]",
        ),
        (
            "{{ [1] | select('odd') is iterable }} {{ [1] | select('odd') is sequence }}",
            "True False",
        ),
        ("{% if [] | select('odd') %}T{% endif %}", "T"),
        (
            "{{ [1, 2, 3] | batch(2) | list }} {{ [1, 2, 3] | slice(2) | list }} {{ [1, 1, 2] | unique | list }}",
            "[[1, 2], [3]] [[1, 2], [3]] [1, 2]",
        ),
        (
            "{% for x in [1, 2, 3] | select('odd') %}{{ loop.index }}{{ loop.last }}{{ loop.length }};{% endfor %}",
            "1False2;2True2;",
        ),
        ("{{ [1, 2] | map('string') | join(',') }}", "1,2"),
        (
            "{{ ([1, 2] | reverse) is iterable }} {{ 'ab' | reverse | length }}",
            "True 2",
        ),
    ]);
}

#[test]
fn tuples_and_undefined_print_like_python() {
    check(&[
        (
            "{{ (1, 2) }} {{ (1,) }} {{ {'b': 1, 'a': 2} | dictsort }}",
            "(1, 2) (1,) [('a', 2), ('b', 1)]",
        ),
        (
            "{{ [{'a': 1}, {'a': 1}] | groupby('a') }}",
            "[(1, [{'a': 1}, {'a': 1}])]",
        ),
        ("{{ {'a': (1, 2)} }} {{ [(1,)] }}", "{'a': (1, 2)} [(1,)]"),
        ("{{ [1, x] }}", "[1, Undefined]"),
    ]);
}

#[test]
fn cycler_and_joiner_work_like_jinja2() {
    check(&[
        (
            "{% set c = cycler(1, 2) %}{{ c.next() }}{{ c.next() }}{{ c.next() }}{{ c.current }}",
            "1212",
        ),
        (
            "{% set c = cycler('a', 'b') %}{% set _ = c.next() %}{% set _ = c.reset() %}{{ c.next() }}",
            "a",
        ),
        (
            "{% set c = cycler(1, 2) %}{{ c.current }}{{ c.next() }}{{ c.current }}",
            "112",
        ),
        (
            "{% set j = joiner(',') %}{{ j() }}a{{ j() }}b{{ j() }}c",
            "a,b,c",
        ),
        ("{% set j = joiner() %}x{{ j() }}{{ j() }}", "x, "),
        ("{{ cycler() }}", "!ERR"),
        ("{{ cycler(1) }}", "!UNSUPPORTED"),
        ("{{ joiner() }}", "!UNSUPPORTED"),
    ]);
}

#[test]
fn functions_cannot_be_printed() {
    check(&[
        ("{{ lipsum() }}", "!UNSUPPORTED"),
        ("{{ lipsum }}", "!UNSUPPORTED"),
        ("{{ raise_exception }}", "!UNSUPPORTED"),
        ("{{ [dict] }}", "!UNSUPPORTED"),
        ("{{ namespace | string }}", "!UNSUPPORTED"),
        ("{{ strftime_now }}", "!UNSUPPORTED"),
    ]);
}

#[test]
fn int_and_float_filters_follow_jinja2() {
    check(&[
        (
            "{{ 'x' | int }} {{ '3' | int }} {{ 3.7 | int }} {{ 'x' | float }} {{ none | int }}",
            "0 3 3 0.0 0",
        ),
        (
            "{{ '0x1A' | int(base=16) }} {{ '3.5' | int }} {{ ' 4 ' | int }} {{ true | int }} {{ '1_000' | int }} {{ '-7' | int }}",
            "26 3 4 1 1000 -7",
        ),
        (
            "{{ 'x' | int(5) }} {{ 'x' | float(1.5) }} {{ '2.5' | float }} {{ 3 | float }} {{ ' 1e3 ' | float }} {{ none | float }}",
            "5 1.5 2.5 3.0 1000.0 0.0",
        ),
        (
            "{{ '012' | int(base=8) }} {{ '0b11' | int(base=2) }} {{ '11' | int(base=2) }} {{ '99999999999999999999' | int }}",
            "10 3 3 99999999999999999999",
        ),
        (
            "{{ 'nan' | int }} {{ 'inf' | int }} {{ -2.5 | int }}",
            "0 0 -2",
        ),
        (
            "{{ '3' | int(base=1) }} {{ '0x1A' | int(base=0) }} {{ '010' | int(base=0) }} {{ '1e30' | int }}",
            "3 26 10 1000000000000000019884624838656",
        ),
        (
            "{{ '1_0.5' | float }} {{ 'Infinity' | float }} {{ '-nan' | float }}",
            "10.5 inf nan",
        ),
        ("{{ (messages[0].role[:0] ~ 'inf') | float | int }}", "!ERR"),
        (
            "{{ (messages[0].role[:0] ~ '-inf') | float | int(7) }}",
            "!ERR",
        ),
        (
            "{{ (messages[0].role[:0] ~ 'nan') | float | int(7) }} {{ '1e400' | int(7) }}",
            "7 7",
        ),
        ("{{ x | int }}", "!ERR"),
        ("{{ x | float }}", "!ERR"),
        ("{{ '\u{663}' | int }}", "!UNSUPPORTED"),
    ]);
}

#[test]
fn percent_string_formatting_is_unsupported() {
    check(&[
        ("{{ '%s-%d' % ('a', 1) }}", "!UNSUPPORTED"),
        ("{{ '%s' % 'a' }}", "!UNSUPPORTED"),
        ("{{ 7 % 3 }}", "1"),
    ]);
}

#[test]
fn attr_and_pprint_follow_jinja2_or_are_unsupported() {
    check(&[
        ("{{ {'a': 1} | attr('a') }}|", "|"),
        ("{{ {'a': 1} | attr('items') }}", "!UNSUPPORTED"),
        ("{{ {'a': 1} | pprint }}", "!UNSUPPORTED"),
    ]);
}

/// What the template raises itself is the model's error, wherever it raises it.
#[test]
fn raise_exception_is_an_error_with_its_message() {
    for src in [
        "{{ raise_exception('bad role') }}",
        "{% macro m() %}{{ raise_exception('bad role') }}{% endmacro %}{% set x %}{{ m() }}{% endset %}",
    ] {
        let err = render_with(src, &[]).unwrap_err();
        assert!(
            matches!(&err, TurbonnxError::Model(m) if m.contains("bad role")),
            "{src}\n    got {err:?}"
        );
    }
}

/// HF may render where the engine fails, and nothing here can tell, so every other error is
/// `Unsupported`.
#[test]
fn engine_errors_are_unsupported() {
    check(&[
        ("{{ 1 / 0 }}", "!UNSUPPORTED"),
        ("{{ 'a' + 1 }}", "!UNSUPPORTED"),
        ("{{ 1 | length }}", "!UNSUPPORTED"),
        ("{{ [1] | first(2) }}", "!UNSUPPORTED"),
        ("{% if %}", "!UNSUPPORTED"),
    ]);
}

/// Syntax transformers refuses or renders differently fails when the template loads, so
/// nothing renders, even from a branch that never runs.
#[test]
fn syntax_hf_renders_differently_is_refused() {
    let at_load = [
        "{% do range(1) %}x",
        "{% if false %}{% do 1 %}{% endif %}x",
        "{% autoescape true %}{{ '<' }}{% endautoescape %}",
        "{% if false %}{% autoescape false %}{% endautoescape %}{% endif %}x",
        "{% include 'x' ignore missing %}x",
        "{% if false %}{% include 'x' %}{% endif %}x",
        "{% if false %}{% import 'x' as y %}{% endif %}x",
        "{% if false %}{% from 'x' import y %}{% endif %}x",
        "{% if false %}{% extends 'x' %}{% endif %}x",
        "{{ self is defined }}",
        "{% if false %}{{ self }}{% endif %}x",
        "{% if false %}{% macro m() %}{{ varargs }}{% endmacro %}{% endif %}x",
        "{% if false %}{% macro m() %}{{ kwargs }}{% endmacro %}{% endif %}x",
        "{% if false %}{% macro m(caller) %}{% endmacro %}{% endif %}x",
    ];
    let when_run = [
        "{{ m.arguments }}",
        "{{ m.catch_kwargs }}",
        "{{ m.catch_varargs }}",
        "{{ m(1, 2) }}",
        "{{ m(1, z=2) }}",
        "{% for k in m %}{{ k }}{% endfor %}",
        "{% for i in [1] %}{{ loop }}{% endfor %}",
    ];
    let m = "{% macro m(a) %}{{ a }}{% endmacro %}";
    let cases: Vec<(String, String)> = at_load
        .iter()
        .map(|src| src.to_string())
        .chain(when_run.iter().map(|src| format!("{m}{src}")))
        .map(|src| (src, "!UNSUPPORTED".to_string()))
        .collect();
    check(&owned(&cases));
    // what HF renders the same way still renders.
    check(&[
        (
            "{% macro m() %}{% endmacro %}{{ m.name }} {{ m.caller }}",
            "m False",
        ),
        (
            "{% macro m() %}[{{ caller() }}]{% endmacro %}{% call m() %}x{% endcall %}",
            "[x]",
        ),
        (
            "{% macro m() %}[{{ caller(1) }}]{% endmacro %}{% call(a) m() %}{{ a }}{% endcall %}",
            "[1]",
        ),
        (
            "{% set kwargs = 1 %}{{ kwargs }}{{ {'self': 2}.self }}",
            "12",
        ),
        ("{% block b %}a{% endblock %}", "a"),
        (
            "{% for i in [1] %}{{ loop.index }}{{ loop.last }}{% endfor %}",
            "1True",
        ),
    ]);
}

/// Jinja2 prints a loop object as `<LoopContext 1/2>` and iterates it as the items still to
/// come; Python refuses a macro where it wants a string. The engine's objects do neither, so
/// a render that would print or iterate one through the engine is refused. What the objects
/// answer like Jinja2's still renders.
#[test]
fn loop_and_macro_objects_match_jinja2_or_are_unsupported() {
    let in_loop = [
        "{{ loop ~ '' }}",
        "{{ '%s' | format(loop) }}",
        "{{ loop | lower }}",
        "{{ loop | trim }}",
        "{{ [loop] | join }}",
        "{{ loop | string }}",
        "{{ [loop] }}",
        "{{ loop | list }}",
        "{{ loop | first }}",
        "{% for x in loop %}{{ x }}{% endfor %}",
        "{{ 1 in loop }}",
        "{{ loop | sort }}",
        "{{ loop | map('string') | list }}",
        "{{ loop | select | list }}",
        "{{ loop | length }}",
        "{{ loop | tojson }}",
    ];
    let with_macro = [
        "{{ m ~ '' }}",
        "{{ m | lower }}",
        "{{ m | trim }}",
        "{{ '%s' | format(m) }}",
        "{{ m | indent }}",
        "{{ 'a'.join([m]) }}",
        "{{ strftime_now(m) }}",
        "{{ m | list }}",
        "{{ m | first }}",
        "{{ m | length }}",
        "{{ 'name' in m }}",
    ];
    let m = "{% macro m(a) %}{{ a }}{% endmacro %}";
    let cases: Vec<(String, String)> = in_loop
        .iter()
        .map(|src| format!("{{% for i in [1, 2] %}}{src}{{% endfor %}}"))
        .chain(with_macro.iter().map(|src| format!("{m}{src}")))
        .chain([
            "{% macro m() %}{{ caller ~ '' }}{% endmacro %}{% call m() %}x{% endcall %}".into(),
        ])
        .map(|src| (src, "!UNSUPPORTED".to_string()))
        .collect();
    check(&owned(&cases));
    check(&[
        (
            "{% for i in [1, 2] %}{{ loop is iterable }} {{ loop is mapping }} \
             {{ loop is sequence }} {{ loop is string }}|{% endfor %}",
            "True False False False|True False False False|",
        ),
        // a list or dict that holds a loop can still be measured.
        (
            "{% for i in [1, 2] %}{{ dict(l=loop) | length }}{{ [loop] | length }}\
             {{ loop.index }}{{ loop.length }}{{ loop == loop }}|{% endfor %}",
            "1112True|1122True|",
        ),
        // a loop object kept past its loop stays on the last item.
        (
            "{% set ns = namespace() %}{% for i in [1, 2] %}{% set ns.l = loop %}{% endfor %}\
             {{ ns.l.index }} {{ ns.l.index0 }} {{ ns.l.last }} {{ ns.l.first }} \
             {{ ns.l.length }} {{ ns.l.revindex }} {{ ns.l.previtem }} \
             {{ ns.l.nextitem is defined }}",
            "2 1 True False 2 1 1 False",
        ),
        (
            "{% for i in [] %}a{% else %}b{% endfor %}{% for i in [1] %}a{% else %}b{% endfor %}\
             {% for i in [1, 2] if i > 5 %}a{% else %}c{% endfor %}",
            "bac",
        ),
        (
            "{% for i in [1, 2, 3] %}{{ loop.previtem }}<{{ i }}>{{ loop.nextitem }}\
             {{ loop.changed(i) }} {% endfor %}",
            "<1>2True 1<2>3True 2<3>True ",
        ),
        (
            "{% for i in [1, 2, 3] | select %}{{ loop.index }}{{ loop.last }}\
             {{ loop.nextitem }} {% endfor %}",
            "1False2 2False3 3True ",
        ),
        (
            "{% macro m(a) %}{% endmacro %}{{ m }} {{ [m] }} {{ m | string }} {{ {'a': m} }} \
             {{ (m, 1) }} {{ [m] | length }} {{ m.name }}",
            "<Macro 'm'> [<Macro 'm'>] <Macro 'm'> {'a': <Macro 'm'>} (<Macro 'm'>, 1) 1 m",
        ),
        // two macros of one name are two objects.
        (
            "{% macro m() %}{% endmacro %}{% set a = m %}{% macro m() %}{% endmacro %}\
             {{ a == m }} {{ a == a }} {{ [a, m] | unique | list | length }} \
             {{ [a, a] | unique | list | length }} {{ m is iterable }} {{ m is mapping }}",
            "False True 2 1 False False",
        ),
        // the macro of a call block has no name.
        (
            "{% macro m() %}{{ caller }} {{ caller.name }} {{ [caller] }}{% endmacro %}\
             {% call m() %}x{% endcall %}",
            "<Macro anonymous> None [<Macro anonymous>]",
        ),
    ]);
}

/// Python raises `TypeError` for a list plus a generator. Here the sum would be a lazy list
/// that cannot be flattened, and a loop that adds to it would grow without bound.
#[test]
fn adding_a_list_and_a_generator_is_unsupported() {
    let cases = [
        "{{ [1] + ([2] | select) }}",
        "{{ ([2] | select) + [1] }}",
        "{{ [1] + ([2] | map('string')) }}",
        "{{ ([2] | select) + ([1] | select) }}",
        "{% set ns = namespace(v=[]) %}{% for i in range(3) %}\
         {% set ns.v = ns.v + ([1] | select) %}{% endfor %}x",
    ];
    for src in cases {
        match render_with(src, &[]) {
            Err(TurbonnxError::Unsupported(m)) if m.contains("a list and a generator") => {}
            other => panic!("{src}\n    got {other:?}"),
        }
    }
    check(&[
        ("{{ [1] + ([2] | select | list) }}", "[1, 2]"),
        ("{{ [1] + {'a': 1}.items() | list }}", "[1, ('a', 1)]"),
    ]);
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
fn additional_chat_templates_replace_the_config_templates() {
    let dir = tempfile::tempdir().unwrap();
    let config = json!({"chat_template": "config"});
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    fs::create_dir(dir.path().join("additional_chat_templates")).unwrap();
    fs::write(
        dir.path().join("additional_chat_templates/tool_use.jinja"),
        "extra {{ tools | length }}",
    )
    .unwrap();
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, Some(&json!([1]))).unwrap(), "extra 1");
    assert!(matches!(
        t.render(&[], false, None),
        Err(TurbonnxError::Model(_))
    ));
    fs::write(dir.path().join("chat_template.jinja"), "file").unwrap();
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, None).unwrap(), "file");
    assert_eq!(t.render(&[], false, Some(&json!([1]))).unwrap(), "extra 1");
}

#[test]
fn additional_chat_templates_include_dotfiles_as_hf_does() {
    let dir = tempfile::tempdir().unwrap();
    let config = json!({"chat_template": "config"});
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    fs::create_dir(dir.path().join("additional_chat_templates")).unwrap();
    fs::write(
        dir.path().join("additional_chat_templates/.hidden.jinja"),
        "hidden",
    )
    .unwrap();
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert!(matches!(
        t.render(&[], false, None),
        Err(TurbonnxError::Model(_))
    ));
}

#[test]
fn named_templates_without_default_serve_tool_use_only() {
    let dir = tempfile::tempdir().unwrap();
    let config = json!({"chat_template": [{"name": "tool_use", "template": "tools"}]});
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, Some(&json!([]))).unwrap(), "tools");
    assert!(matches!(
        t.render(&[], false, None),
        Err(TurbonnxError::Model(_))
    ));
}

#[test]
fn a_broken_template_fails_only_when_used() {
    let dir = tempfile::tempdir().unwrap();
    let config = json!({"chat_template": [
        {"name": "default", "template": "plain"},
        {"name": "rag", "template": "{% if %}"},
        {"name": "tool_use", "template": "{% for %}"},
    ]});
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, None).unwrap(), "plain");
    assert!(matches!(
        t.render(&[], false, Some(&json!([]))),
        Err(TurbonnxError::Unsupported(_))
    ));
}

#[test]
fn extra_special_tokens_are_template_variables() {
    let dir = template_dir(
        "{{ image_token }}|{{ audio_token }}|{{ bos_token }}",
        json!({"bos_token": "<s>", "extra_special_tokens": {"image_token": "<img>", "audio_token": {"__type": "AddedToken", "content": "<aud>"}}}),
    );
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, None).unwrap(), "<img>|<aud>|<s>");
}

#[test]
fn special_tokens_must_be_strings_or_added_tokens() {
    for config in [
        json!({"extra_special_tokens": {"image_token": {"content": "<img>"}}}),
        json!({"extra_special_tokens": {"image_token": null}}),
        json!({"extra_special_tokens": "<img>"}),
        json!({"bos_token": {"content": "<s>"}}),
    ] {
        let dir = template_dir("x", config.clone());
        assert!(
            matches!(
                ChatTemplate::from_dir(dir.path()),
                Err(TurbonnxError::Model(_))
            ),
            "{config}"
        );
    }
    let dir = template_dir(
        "{{ image_token is defined }} {{ bos_token is defined }}",
        json!({"image_token": {"content": "<img>"}, "bos_token": null, "extra_special_tokens": ["<x>"]}),
    );
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, None).unwrap(), "False False");
}

#[test]
fn special_tokens_map_overrides_only_without_added_tokens_decoder() {
    let src = "{{ bos_token }}|{{ unk_token }}|{{ eos_token is defined }}|{{ image_token }}";
    let dir = template_dir(src, json!({"bos_token": "<s>", "eos_token": "</s>"}));
    fs::write(
        dir.path().join("special_tokens_map.json"),
        json!({"bos_token": "<B>", "unk_token": {"content": "<U>"}, "eos_token": null, "image_token": {"content": "<I>"}})
            .to_string(),
    )
    .unwrap();
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, None).unwrap(), "<B>|<U>|False|<I>");
    fs::write(
        dir.path().join("special_tokens_map.json"),
        json!({"extra_special_tokens": {"image_token": {"content": "<I>"}}}).to_string(),
    )
    .unwrap();
    assert!(matches!(
        ChatTemplate::from_dir(dir.path()),
        Err(TurbonnxError::Model(_))
    ));
    fs::write(
        dir.path().join("special_tokens_map.json"),
        json!({"bos_token": "<B>", "unk_token": {"content": "<U>"}}).to_string(),
    )
    .unwrap();
    let config = json!({"bos_token": "<s>", "added_tokens_decoder": {"0": {"content": "<s>", "special": true}}});
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, None).unwrap(), "<s>||False|");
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

/// `trim` and the `str` methods use Python's whitespace (U+001C..=U+001F included), line
/// breaks and title-casing rule, as transformers renders them; message text is where the
/// differences show. Title-casing non-ASCII text, which needs Unicode titlecase tables, is
/// unsupported.
#[test]
fn string_methods_follow_python_rules() {
    let cases = [
        (
            "{{ messages[0].content | trim }}|",
            "\u{1c} a b\u{1f} ",
            "a b|",
        ),
        (
            "{{ messages[0].content.strip() }}|{{ messages[0].content.lstrip() }}|{{ messages[0].content.rstrip() }}|",
            "\u{1d} x \u{1e}",
            "x|x \u{1e}|\u{1d} x|",
        ),
        (
            "{{ messages[0].content.split() }} {{ messages[0].content.split(none, 1) }} \
             {{ messages[0].content.rsplit(none, 1) }} {{ messages[0].content.split(none, 0) }}",
            " a\u{1c}b  c\u{1f}d ",
            r"['a', 'b', 'c', 'd'] ['a', 'b  c\x1fd '] [' a\x1cb  c', 'd'] ['a\x1cb  c\x1fd ']",
        ),
        (
            "{{ 'aaa'.rsplit('aa') }} {{ 'aaa'.split('aa') }} {{ 'a,b,c'.rsplit(',', 1) }} {{ 'a,b,c'.split(',', 1) }}",
            "",
            "['a', ''] ['', 'a'] ['a,b', 'c'] ['a', 'b,c']",
        ),
        (
            "{{ messages[0].content.splitlines() }} {{ messages[0].content.splitlines(true) }}",
            "a\u{2028}b\r\nc\u{1c}d\n\ne\u{85}",
            r"['a', 'b', 'c', 'd', '', 'e'] ['a\u2028', 'b\r\n', 'c\x1c', 'd\n', '\n', 'e\x85']",
        ),
        (
            "{{ 'get_weather'.title() }} {{ 'a1b'.title() }} {{ \"they're\".title() }} \
             {{ 'hELLO wORLD'.capitalize() }} {{ ''.title() }}",
            "",
            "Get_Weather A1B They'Re Hello world ",
        ),
        (
            "{{ messages[0].content.isspace() }} {{ ''.isspace() }} {{ ' x'.isspace() }}",
            "\u{1f}  ",
            "True False False",
        ),
    ];
    for (src, content, want) in cases {
        let got = render_with(src, &[Message::new("user", content)]);
        assert_eq!(got.as_deref().ok(), Some(want), "{src}: {got:?}");
    }
    for src in ["{{ '\u{fb01}x'.title() }}", "{{ '\u{e9}'.capitalize() }}"] {
        assert!(
            matches!(render_with(src, &[]), Err(TurbonnxError::Unsupported(_))),
            "{src}"
        );
    }
}

/// Python's `sum` refuses strings, so a string start or item is unsupported rather than
/// concatenated; numbers and lists still add.
#[test]
fn sum_refuses_strings() {
    check(&[
        ("{{ ['a', 'b'] | sum(start='') }}", "!UNSUPPORTED"),
        ("{{ [['a'], 'b'] | sum(start=[]) }}", "!UNSUPPORTED"),
        ("{{ [1, 2.5, true] | sum }}", "4.5"),
        ("{{ [[1], [2, 3]] | sum(start=[]) }}", "[1, 2, 3]"),
    ]);
}
