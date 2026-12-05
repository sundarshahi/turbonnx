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

/// The deepest value a template may build is 256 containers.
const DEPTH: usize = 256;

#[test]
fn values_nested_past_the_depth_limit_are_unsupported() {
    on_small_stack(|| {
        let mut cases = Vec::new();
        let grow = |wrap: &str, n: usize, tail: &str| {
            format!(
                "{{% set ns = namespace(v=[]) %}}{{% for i in range({n}) %}}{{% set ns.v = {wrap} %}}{{% endfor %}}{tail}"
            )
        };
        for wrap in ["[ns.v]", "namespace(p=ns.v)", "{'k': ns.v}"] {
            for tail in ["x", "{{ ns.v }}", "{{ 'x' ~ ns.v }}", "{{ ns.v == [] }}"] {
                cases.push((grow(wrap, 100_000, tail), "!UNSUPPORTED".to_string()));
            }
            cases.push((grow(wrap, DEPTH, "x"), "!UNSUPPORTED".to_string()));
        }
        let lists = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        let at_limit = grow("[ns.v]", DEPTH - 1, "");
        cases.push((
            format!("{at_limit}{{{{ ns.v }}}}|{{{{ ns.v | tojson }}}}|{{{{ 'x' ~ ns.v }}}}"),
            format!("{0}|{0}|x{0}", lists(DEPTH)),
        ));
        cases.push((
            format!(
                "{at_limit}{{{{ ns.v == ns.v[0] }}}} {{{{ ns.v < [[]] }}}} {{{{ ns.v | length }}}}"
            ),
            "False False 1".to_string(),
        ));
        cases.push((
            format!("{}{{{{ ns.v }}}}", grow("namespace(p=ns.v)", DEPTH - 1, "")),
            format!(
                "{}[]{}",
                "<Namespace {'p': ".repeat(DEPTH - 1),
                "}>".repeat(DEPTH - 1)
            ),
        ));
        cases.push((
            format!("{at_limit}{{{{ [ns.v] }}}}"),
            "!UNSUPPORTED".to_string(),
        ));
        let seq = |n: usize, tail: &str| {
            format!(
                "{{% set x = [] %}}{}{tail}",
                format!("{{% set x = {}x{} %}}", "[".repeat(10), "]".repeat(10)).repeat(n)
            )
        };
        cases.push((seq(25, "{{ x | length }}"), "1".to_string()));
        cases.push((seq(300, "{{ 'a' ~ x }}"), "!UNSUPPORTED".to_string()));
        cases.push((
            format!(
                "{{% set x = [1] %}}{{{{ 'a' ~ (x{}) }}}}",
                "|batch(1)|list".repeat(3000)
            ),
            "!UNSUPPORTED".to_string(),
        ));
        cases.push((
            format!(
                "{{% set x = [[1]] %}}{{% for y in x{} %}}{{{{ 'a' ~ y }}}}{{% endfor %}}",
                "|map('batch', 1)|map('list')".repeat(3000)
            ),
            "!UNSUPPORTED".to_string(),
        ));
        // each round adds a path 11 levels deeper to a value the walk has already measured.
        cases.push((
            grow(
                &format!("[ns.v, {}ns.v{}]", "[".repeat(10), "]".repeat(10)),
                60,
                "x",
            ),
            "!UNSUPPORTED".to_string(),
        ));
        for tail in ["x", "{{ ns.v | list }}"] {
            cases.push((
                grow("[ns.v] | select", 100_000, tail),
                "!UNSUPPORTED".to_string(),
            ));
        }
        let batches = |n: usize| {
            format!(
                "{{% set ns = namespace(v=[1]) %}}{{% for i in range({n}) %}}{{% set ns.v = ns.v | batch(1) %}}\
                 {{% endfor %}}{{% for y in ns.v %}}{{{{ y }}}}{{% endfor %}}"
            )
        };
        cases.push((
            batches(DEPTH - 1),
            format!("{}1{}", "[".repeat(DEPTH - 1), "]".repeat(DEPTH - 1)),
        ));
        cases.push((batches(DEPTH + 1), "!UNSUPPORTED".to_string()));
        cases.push((
            "{% for g in [[1, 2] | select] %}{{ g | list }}{% endfor %}".to_string(),
            "[1, 2]".to_string(),
        ));
        cases.push((
            "{% for x in [[]] recursive %}{% if loop.depth < 50 %}{{ loop([[[[[[[[[[[[[x]]]]]]]]]]]]]) }}\
             {% else %}{{ 'a' ~ x }}{% endif %}{% endfor %}"
                .to_string(),
            "!UNSUPPORTED".to_string(),
        ));
        let cases: Vec<(&str, &str)> = cases
            .iter()
            .map(|(a, b)| (a.as_str(), b.as_str()))
            .collect();
        check(&cases);
    });
}

#[test]
fn deep_caller_values_print_or_are_unsupported() {
    on_small_stack(|| {
        let nested = |n: usize| {
            let mut v = serde_json::json!([]);
            for _ in 0..n {
                v = serde_json::json!([v]);
            }
            let mut m = Message::new("user", "hi");
            m.0.insert("x".into(), v);
            m
        };
        let lists = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        for src in ["{{ messages[0].x }}", "{{ messages[0].x | tojson }}"] {
            assert_eq!(render_with(src, &[nested(400)]).unwrap(), lists(401));
            assert!(
                matches!(
                    render_with(src, &[nested(600)]),
                    Err(TurbonnxError::Unsupported(_))
                ),
                "{src}"
            );
        }
    });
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
                format!("{{{{ 1{} }}}}", " + 1".repeat(100)),
                "101".to_string(),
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
        check(&[
            (
                "{% macro f(n) %}{% if n %}{{ f(n-1) }}{% endif %}{% endmacro %}{{ f(20) }}x",
                "x",
            ),
            (
                "{% for x in [100] recursive %}{% if x %}{{ loop([x-1]) }}{% endif %}{% endfor %}x",
                "x",
            ),
            (
                "{% macro f(n) %}{% if n %}{{ f(n-1) }}{% endif %}{% endmacro %}{{ f(100) }}x",
                "!UNSUPPORTED",
            ),
            (
                "{% for x in [240] recursive %}{% if x %}{{ loop([x-1]) }}{% endif %}{% endfor %}x",
                "!UNSUPPORTED",
            ),
        ]);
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
