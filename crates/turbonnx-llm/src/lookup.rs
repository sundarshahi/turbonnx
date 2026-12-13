//! Prompt-lookup (n-gram) drafts for [`crate::Decoder::generate_lookup`]: the tokens that
//! followed an earlier occurrence of the text's last 3 (else 2, else 1) tokens, in the prompt
//! and everything generated so far.

/// Most draft tokens one verify step carries. With the token before them that is 16 rows, the
/// most `matmul_f32` runs on its multi-row kernel, where each row keeps a single-row product's
/// bits (aarch64; G1 Task 9i).
pub const MAX_DRAFT: usize = 15;
/// The longest suffix matched.
const MAX_NGRAM: usize = 3;
/// Once at least `FLOOR_AFTER` draft tokens were compared since drafting (re)started, fewer
/// than `FLOOR` of them accepted pauses drafting for `COOL_DOWN` plain steps; it then starts
/// again at k = 1 with a fresh count. A verify step of d drafts costs more than a plain step
/// (forward(1 + d) against forward(1)): 0.4 is the highest break-even measured (16 rows on 2
/// threads, G1 Task 9j). With every draft missing, a cycle costs 16 two-row verifies, at most
/// 16 x 0.126 forward(1) on 2 threads, which a 64-step pause keeps to 2.5% of its 80 tokens.
const FLOOR_AFTER: usize = 16;
const FLOOR: f64 = 0.4;
const COOL_DOWN: usize = 64;

/// What prompt lookup did in one generation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LookupStats {
    /// Draft tokens compared with the token the model chose there (not ones a miss, a stop or
    /// forced ids left unread).
    pub drafted: usize,
    /// Draft tokens equal to the token the model chose there.
    pub accepted: usize,
    /// Forwards that carried a draft.
    pub verifies: usize,
    /// Times the acceptance floor paused drafting.
    pub cool_downs: usize,
}

pub(crate) struct Lookup {
    max: usize,
    /// The next draft's length: 1 at first, halved after a miss, doubled after a full accept.
    k: usize,
    /// Compared and accepted draft tokens since drafting (re)started.
    window: (usize, usize),
    /// Plain steps left before drafting starts again.
    cool: usize,
    pub(crate) stats: LookupStats,
}

impl Lookup {
    /// Drafts up to `max` tokens; 0 never drafts.
    pub(crate) fn new(max: usize) -> Lookup {
        Lookup {
            max,
            k: max.min(1),
            window: (0, 0),
            cool: 0,
            stats: LookupStats::default(),
        }
    }

    /// The draft for the next step: up to `limit` (and the current k) tokens that followed an
    /// earlier occurrence of the longest suffix of `history`, 3 tokens down to 1: the latest
    /// one with k tokens after it, else the latest. Empty when none occurs, and during a
    /// cool-down, which this counts down.
    // ponytail: a backwards scan per step, O(history) (well under the forward's cost at 40k
    // positions); an n-gram index if contexts grow far past that.
    pub(crate) fn draft(&mut self, history: &[u32], limit: usize) -> Vec<u32> {
        if self.cool > 0 {
            self.cool -= 1;
            return Vec::new();
        }
        let k = self.k.min(limit);
        if k == 0 {
            return Vec::new();
        }
        let len = history.len();
        for n in (1..=MAX_NGRAM.min(len.saturating_sub(1))).rev() {
            let suffix = &history[len - n..];
            let mut hits = (0..len - n).rev().filter(|&i| &history[i..i + n] == suffix);
            let Some(latest) = hits.next() else {
                continue;
            };
            // in a repeated run the latest match sits just before the end: an earlier one
            // with k tokens after it drafts more.
            let i = std::iter::once(latest)
                .chain(hits)
                .find(|&i| i + n + k <= len)
                .unwrap_or(latest);
            return history[i + n..][..k.min(len - i - n)].to_vec();
        }
        Vec::new()
    }

    /// A draft token was compared with the token chosen there: `hit` when they are equal.
    pub(crate) fn compared(&mut self, hit: bool) {
        let a = usize::from(hit);
        self.stats.drafted += 1;
        self.stats.accepted += a;
        self.window.0 += 1;
        self.window.1 += a;
    }

    /// A verify step ended: every draft token was accepted (`full`) or one missed.
    pub(crate) fn adapt(&mut self, full: bool) {
        self.k = if full {
            (self.k * 2).min(self.max)
        } else {
            (self.k / 2).max(1)
        };
        let (drafted, accepted) = self.window;
        if drafted >= FLOOR_AFTER && (accepted as f64) < FLOOR * drafted as f64 {
            self.cool = COOL_DOWN;
            self.k = self.max.min(1);
            self.window = (0, 0);
            self.stats.cool_downs += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{COOL_DOWN, Lookup};

    /// The longest suffix wins; its latest earlier occurrence with k tokens after it is used,
    /// else its latest; and a draft stops at the end of the history, at k and at the limit.
    #[test]
    fn drafts_follow_the_longest_latest_match() {
        let mut l = Lookup::new(4);
        l.k = 4;
        // `9 3 4` occurs nowhere else; `3 4` occurs at 1 and 5, and the latest gives `5 9 3 4`.
        assert_eq!(l.draft(&[1, 3, 4, 7, 8, 3, 4, 5, 9, 3, 4], 9), [5, 9, 3, 4]);
        // `2 3 4` at 0 beats the later `3 4` at 5.
        assert_eq!(l.draft(&[2, 3, 4, 8, 8, 3, 4, 6, 2, 3, 4], 9), [8, 8, 3, 4]);
        assert_eq!(l.draft(&[2, 3, 4, 8, 8, 3, 4, 6, 2, 3, 4], 2), [8, 8]);
        assert_eq!(l.draft(&[5, 6, 5], 9), [6, 5]);
        // in a run, the latest `7 7 7` has one token after it, the one before it four.
        assert_eq!(l.draft(&[1, 7, 7, 7, 7, 7, 7, 7], 9), [7, 7, 7, 7]);
        assert!(l.draft(&[1, 2, 3], 9).is_empty());
        assert!(l.draft(&[1], 9).is_empty());
        assert!(Lookup::new(0).draft(&[5, 6, 5], 9).is_empty());
    }

    /// k halves on a miss (to 1 at least) and doubles on a full accept (to the max at most).
    /// Fewer than 40% of at least 16 compared tokens pauses drafting for `COOL_DOWN` steps,
    /// then drafting starts again at k = 1 with a fresh count; 40% or more, or fewer than 16
    /// compared, does not.
    #[test]
    fn k_adapts_and_the_floor_pauses_drafting() {
        let mut l = Lookup::new(8);
        assert_eq!(l.k, 1);
        for _ in 0..4 {
            l.adapt(true);
        }
        assert_eq!(l.k, 8);
        l.adapt(false);
        assert_eq!(l.k, 4);
        for _ in 0..3 {
            l.adapt(false);
        }
        assert_eq!(l.k, 1);

        // 0 of 15: too few compared to judge.
        for _ in 0..15 {
            l.compared(false);
        }
        l.adapt(false);
        assert_eq!(l.stats.cool_downs, 0);
        // then 7 of 9: 7 of 24 (29%) pauses.
        for i in 0..9 {
            l.compared(i < 7);
        }
        l.adapt(true);
        assert_eq!((l.stats.cool_downs, l.window, l.k), (1, (0, 0), 1));
        // 7 of 16 (43.75%) since the restart: no pause, and the count goes on.
        for i in 0..16 {
            l.compared(i < 7);
        }
        l.adapt(true);
        assert_eq!((l.stats.cool_downs, l.window), (1, (16, 7)));
        // two misses: 7 of 18 (39%) pauses again.
        l.compared(false);
        l.compared(false);
        l.adapt(false);
        assert_eq!((l.stats.cool_downs, l.window, l.k), (2, (0, 0), 1));
        assert_eq!((l.stats.drafted, l.stats.accepted), (42, 14));
        for _ in 0..COOL_DOWN {
            assert!(l.draft(&[5, 6, 5], 9).is_empty());
        }
        assert_eq!(l.draft(&[5, 6, 5], 9), [6]);
    }
}
