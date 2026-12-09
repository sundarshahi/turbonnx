//! `turbonnx_cpu::par`: the one work floor every kernel split goes through (G-R7).

use turbonnx_cpu::par::{self, PARTS_PER_THREAD, Work};

const KINDS: [Work; 3] = [Work::Macs, Work::Elements, Work::Bytes];

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
}

/// Below the floor one part; at it at least one; above it one part per floor of work, capped
/// by `max_parts` and by the pool's threads times `PARTS_PER_THREAD`.
#[test]
fn parts_is_one_below_floor_and_grows_above() {
    for threads in [2, 8] {
        pool(threads).install(|| {
            let cap = threads * PARTS_PER_THREAD;
            for kind in KINDS {
                let f = par::floor(kind);
                assert!(f > 1, "{kind:?} floor {f}");
                let label = format!("{kind:?} at {threads} threads");
                assert_eq!(par::parts(0, kind, usize::MAX), 1, "{label}");
                assert_eq!(par::parts(f - 1, kind, usize::MAX), 1, "{label}");
                assert!(par::parts(f, kind, usize::MAX) >= 1, "{label}");
                assert_eq!(par::parts(2 * f, kind, usize::MAX), 2, "{label}");
                assert_eq!(par::parts(2 * f - 1, kind, usize::MAX), 1, "{label}");
                assert_eq!(par::parts(64 * f, kind, usize::MAX), 64.min(cap), "{label}");
                assert_eq!(par::parts(usize::MAX, kind, usize::MAX), cap, "{label}");
                assert_eq!(par::parts(64 * f, kind, 3), 3, "{label}: max_parts");
                assert_eq!(par::parts(64 * f, kind, 0), 1, "{label}: max_parts 0");
            }
        });
    }
}

/// Inside a 1-thread pool nothing splits, whatever the work.
#[test]
fn one_thread_means_one_part() {
    pool(1).install(|| {
        for kind in KINDS {
            let f = par::floor(kind);
            for work in [0, f - 1, f, f + 1, 2 * f, 64 * f, usize::MAX] {
                for max_parts in [1, 2, 64, usize::MAX] {
                    assert_eq!(par::parts(work, kind, max_parts), 1, "{kind:?} {work}");
                }
            }
        }
    });
}
