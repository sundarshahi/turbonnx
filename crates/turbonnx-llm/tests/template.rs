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
fn self_referencing_values_print_like_python() {
    check(&[
        (
            "{% set ns = namespace(a=1) %}{% set ns.x = ns %}{{ ns }}",
            "<Namespace {'a': 1, 'x': <Namespace {...}>}>",
        ),
        (
            "{% set ns = namespace(a=1) %}{% set ns.x = ns %}{{ ns | tojson }}",
            "!ERR",
        ),
        (
            "{% set ns = namespace(a=1) %}{% set ns.x = [ns] %}{{ ns.x | string }}",
            "[<Namespace {'a': 1, 'x': [...]}>]",
        ),
        (
            "{% set ns = namespace(a=[1]) %}{% set ns.b = ns.a %}{{ ns }}",
            "<Namespace {'a': [1], 'b': [1]}>",
        ),
    ]);
}

#[test]
fn values_nested_beyond_the_depth_limit_are_errors() {
    let deep_ns = "{% set ns = namespace(cur=0) %}{% for i in range(3000) %}\
                   {% set ns.cur = namespace(p=ns.cur) %}{% endfor %}";
    let deep_list = "{% set ns = namespace(l=[]) %}{% for i in range(3000) %}{% set ns.l = [ns.l] %}{% endfor %}";
    check(&[
        (&format!("{deep_ns}{{{{ ns.cur }}}}"), "!ERR"),
        (&format!("{deep_list}{{{{ ns.l }}}}"), "!ERR"),
        (&format!("{deep_list}{{{{ ns.l | tojson }}}}"), "!ERR"),
    ]);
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
        json!({"bos_token": "<s>", "extra_special_tokens": {"image_token": "<img>", "audio_token": {"content": "<aud>"}}}),
    );
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, None).unwrap(), "<img>|<aud>|<s>");
}

#[test]
fn special_tokens_map_overrides_only_without_added_tokens_decoder() {
    let src = "{{ bos_token }}|{{ unk_token }}";
    let dir = template_dir(src, json!({"bos_token": "<s>"}));
    fs::write(
        dir.path().join("special_tokens_map.json"),
        json!({"bos_token": "<B>", "unk_token": {"content": "<U>"}}).to_string(),
    )
    .unwrap();
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, None).unwrap(), "<B>|<U>");
    let config = json!({"bos_token": "<s>", "added_tokens_decoder": {"0": {"content": "<s>", "special": true}}});
    fs::write(dir.path().join("tokenizer_config.json"), config.to_string()).unwrap();
    let t = ChatTemplate::from_dir(dir.path()).unwrap();
    assert_eq!(t.render(&[], false, None).unwrap(), "<s>|");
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
