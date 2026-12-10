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

/// `rows_indexed` hands each row its own index, split or not: rows of 2048
/// f32 make 512 KiB, past the `Work::Bytes` floor, so 8 threads split them.
#[test]
fn rows_indexed_passes_each_row_its_index() {
    let (rows, len) = (64, 2048);
    for threads in [1, 8] {
        let mut x = vec![-1.0f32; rows * len];
        pool(threads).install(|| {
            par::rows_indexed(&mut x, len, Work::Bytes, |r, row| row.fill(r as f32));
        });
        for (r, row) in x.chunks(len).enumerate() {
            assert!(
                row.iter().all(|&v| v == r as f32),
                "row {r} at {threads} threads"
            );
        }
    }
}
