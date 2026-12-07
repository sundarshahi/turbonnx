//! How much memory a chat template render can take. This file has its own allocator, which
//! records the most bytes held at once, so the test sees what a render takes and not only the
//! error it ends with.

use std::alloc::{GlobalAlloc, Layout, System};
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use turbonnx_core::TurbonnxError;
use turbonnx_llm::ChatTemplate;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

struct Tracking;

fn grew(by: usize) {
    PEAK.fetch_max(LIVE.fetch_add(by, Relaxed) + by, Relaxed);
}

// SAFETY: every call goes to `System` unchanged; the counters only observe the sizes.
unsafe impl GlobalAlloc for Tracking {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, layout: Layout) {
        unsafe { System.dealloc(p, layout) };
        LIVE.fetch_sub(layout.size(), Relaxed);
    }

    unsafe fn realloc(&self, p: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let q = unsafe { System.realloc(p, layout, new_size) };
        if !q.is_null() {
            LIVE.fetch_sub(layout.size(), Relaxed);
            grew(new_size);
        }
        q
    }
}

#[global_allocator]
static ALLOCATOR: Tracking = Tracking;

/// The tests share the allocator's counters, so they run one at a time.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The error of a render that must fail, and the most bytes it held at once.
fn refused(source: &str) -> (String, usize) {
    let dir = tempfile::tempdir().unwrap();
    fs::write(dir.path().join("chat_template.jinja"), source).unwrap();
    fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
    let template = ChatTemplate::from_dir(dir.path()).unwrap();
    PEAK.store(LIVE.load(Relaxed), Relaxed);
    let before = LIVE.load(Relaxed);
    match template.render(&[], false, None) {
        Err(TurbonnxError::Unsupported(m)) => (m, PEAK.load(Relaxed).saturating_sub(before)),
        other => panic!("{source}\n    got {:?}", other.map(|s| s.len())),
    }
}

/// A render may hold 1 GiB of strings, lists and dicts at once, and no single step takes much
/// more on top: a template cannot use up the memory of the process (transformers has no such
/// limit). Real templates build a few megabytes for a 10,000 message conversation.
#[test]
fn a_render_stops_at_its_memory_limit() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let big = "{% set big = 'x' * 100000000 %}";
    let bigs = ["big"; 30].join(", ");
    // 256 MiB of a character that every escape writes as four or six.
    let ctrl = "{% set ns = namespace(s='\\u0001') %}{% for i in range(28) %}\
                {% set ns.s = ns.s ~ ns.s %}{% endfor %}";
    let cases = [
        // 10 MB strings kept in a list.
        (
            "{% set ns = namespace(s=[]) %}{% for i in range(160) %}\
             {% set ns.s = ns.s + ['x' * 10000000] %}{% endfor %}x"
                .to_string(),
            "memory limit",
        ),
        // one step that would build far more than the limit: 100M list items, a 1.7 GB pad,
        // 2 or 3 GB of text.
        (
            format!("{big}{{{{ big.split('x') | length }}}}"),
            "too large",
        ),
        (
            format!("{big}{{{{ big | select | list | length }}}}"),
            "too large",
        ),
        (
            format!("{big}{{{{ big | map(attribute='x', default=1) | list | length }}}}"),
            "too large",
        ),
        (
            format!("{big}{{{{ big | map('upper') | list | length }}}}"),
            "too large",
        ),
        (
            "{{ '{:>1700000000}'.format(1) | length }}".to_string(),
            "too large",
        ),
        (
            "{{ ('a' * 100000).replace('a', 'x' * 20000) | length }}".to_string(),
            "too large",
        ),
        (
            "{{ ('a' * 100000) | replace('a', 'x' * 20000) | length }}".to_string(),
            "too large",
        ),
        (
            format!("{big}{{{{ ''.join([big] * 20) | length }}}}"),
            "too large",
        ),
        (
            format!("{big}{{{{ ([big] * 30) | sum(start=[]) | length }}}}"),
            "sum filter over strings",
        ),
        (
            format!("{ctrl}{{{{ ns.s | tojson | length }}}}"),
            "too large",
        ),
        (
            format!("{ctrl}{{{{ [ns.s] | string | length }}}}"),
            "too large",
        ),
        (
            format!("{big}{{{{ ('{{}}' * 30).format({bigs}) | length }}}}"),
            "too large",
        ),
        (
            format!("{big}{{{{ ('%s' * 30) | format({bigs}) | length }}}}"),
            "too large",
        ),
    ];
    for (src, want) in &cases {
        let (err, peak) = refused(src);
        assert!(err.contains(want), "{src}\n    got {err}");
        assert!(peak < 3 << 29, "{src}\n    held {} MiB", peak >> 20);
    }
}

/// A namespace that holds itself through a cycler or a loop is a cycle reference counting
/// never frees; it is emptied when its render ends, so 100 renders hold what one does.
#[test]
fn renders_give_back_what_they_held() {
    let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let big = "{% set ns = namespace(b='x' * 1000000) %}";
    for cycle in [
        "{% set ns.c = cycler(ns) %}",
        "{% for x in [ns] %}{% set ns.l = loop %}{% endfor %}",
        "{% set ns.c = [cycler([ns])] %}",
    ] {
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("chat_template.jinja"),
            format!("{big}{cycle}ok"),
        )
        .unwrap();
        fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
        let template = ChatTemplate::from_dir(dir.path()).unwrap();
        assert_eq!(template.render(&[], false, None).unwrap(), "ok");
        let before = LIVE.load(Relaxed);
        for _ in 0..100 {
            template.render(&[], false, None).unwrap();
        }
        let grew = LIVE.load(Relaxed).saturating_sub(before);
        assert!(
            grew < 1 << 20,
            "{cycle}: 100 renders kept {} KiB",
            grew >> 10
        );
    }
}
