//! Prompt-lookup (n-gram) drafts for [`crate::Decoder::generate_lookup`]: the tokens that
//! followed an earlier occurrence of the text's last 3 (else 2, else 1) tokens, in the prompt
//! and everything generated so far.

/// Most draft tokens one verify step carries. With the token before them that is 16 rows, the
/// most `matmul_f32` runs on its multi-row kernel, where each row keeps a single-row product's
/// bits (aarch64; G1 Task 9i).
pub const MAX_DRAFT: usize = 15;
/// The longest suffix matched.
const MAX_NGRAM: usize = 3;
/// Speculation stops for the rest of a generation once at least `FLOOR_AFTER` tokens were
/// drafted and fewer than `FLOOR` of them were accepted. A verify step of d drafts costs more
/// than a plain step (forward(1 + d) against forward(1)), so a low acceptance rate is a loss.
// ponytail: off for the rest of the generation, so a reply that turns to copying late keeps
// it off; a cool-down that retries after some tokens if such replies matter.
const FLOOR_AFTER: usize = 16;
const FLOOR: f64 = 0.2;

/// What prompt lookup did in one generation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LookupStats {
    /// Draft tokens sent to a verify step.
    pub drafted: usize,
    /// Draft tokens equal to the token the model chose there.
    pub accepted: usize,
    /// Forwards that carried a draft.
    pub verifies: usize,
    /// Whether the acceptance floor turned speculation off.
    pub off: bool,
}

pub(crate) struct Lookup {
    max: usize,
    /// The next draft's length: 1 at first, halved after a miss, doubled after a full accept.
    k: usize,
    pub(crate) stats: LookupStats,
}

impl Lookup {
    /// Drafts up to `max` tokens; 0 never drafts.
    pub(crate) fn new(max: usize) -> Lookup {
        Lookup {
            max,
            k: max.min(1),
            stats: LookupStats::default(),
        }
    }

    /// Up to `limit` (and the current k) tokens that followed an earlier occurrence of the
    /// longest suffix of `history`, 3 tokens down to 1: the latest one with k tokens after it,
    /// else the latest. Empty when none occurs or speculation is off.
    // ponytail: a backwards scan per step, O(history) (well under the forward's cost at 40k
    // positions); an n-gram index if contexts grow far past that.
    pub(crate) fn draft(&self, history: &[u32], limit: usize) -> Vec<u32> {
        let k = self.k.min(limit);
        if self.stats.off || k == 0 {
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

    /// A verify step ended: every draft token was accepted (`full`) or one missed.
    pub(crate) fn adapt(&mut self, full: bool) {
        self.k = if full {
            (self.k * 2).min(self.max)
        } else {
            (self.k / 2).max(1)
        };
        let s = &mut self.stats;
        if s.drafted >= FLOOR_AFTER && (s.accepted as f64) < FLOOR * s.drafted as f64 {
            s.off = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Lookup;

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

    /// k halves on a miss (to 1 at least) and doubles on a full accept (to the max at most);
    /// the floor turns drafting off only after enough drafted tokens.
    #[test]
    fn k_adapts_and_the_floor_turns_drafting_off() {
        let mut l = Lookup::new(8);
        assert_eq!(l.k, 1);
        l.adapt(true);
        l.adapt(true);
        l.adapt(true);
        l.adapt(true);
        assert_eq!(l.k, 8);
        l.adapt(false);
        assert_eq!(l.k, 4);
        l.adapt(false);
        l.adapt(false);
        l.adapt(false);
        assert_eq!(l.k, 1);
        l.stats.drafted = 15;
        l.adapt(false);
        assert!(!l.stats.off);
        l.stats.drafted = 16;
        l.stats.accepted = 4;
        l.adapt(false);
        assert!(!l.stats.off);
        l.stats.accepted = 3;
        l.adapt(true);
        assert!(l.stats.off);
        assert!(l.draft(&[5, 6, 5], 9).is_empty());
    }
}
