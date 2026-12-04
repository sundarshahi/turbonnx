mod common;

use common::run_node_tests;

#[test]
fn all_active_node_tests_pass() {
    let summary = run_node_tests(None);
    println!(
        "node tests: active {}, passed {}, known-gap {}, inactive {}, blocked {}",
        summary.active,
        summary.passed,
        summary.known_gap,
        summary.inactive.len(),
        summary.blocked.len(),
    );

    // With `only_ops: None`, R2 says every non-active candidate lands in
    // `inactive` and `blocked` stays empty -- so this is purely a sanity
    // check on `run_node_tests`, not something Task 3's ops are on the hook
    // for (Task 11 is the one that asserts `inactive.is_empty()`).
    assert!(
        summary.blocked.is_empty(),
        "blocked must stay empty when only_ops is None: {:#?}",
        summary.blocked
    );
    assert!(
        summary.failed.is_empty(),
        "node test failures: {:#?}",
        summary.failed
    );
    assert!(summary.active > 0, "expected at least one active node test");
}
