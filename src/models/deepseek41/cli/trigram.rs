//! Request-local copy proposals. Based on the default DeepSeek path in
//! https://github.com/zephel01/Abyss/blob/v1.3.271/src/program/generate.cpp
//! (NgramDrafter and ng_learn). The target still verifies every proposal.
use std::collections::HashMap;

pub(super) struct Trigram {
    // Position immediately after the latest previous occurrence of each key.
    next: HashMap<[u32; 3], usize>,
    indexed: usize,
    probability: [f64; 8],
}

impl Trigram {
    pub(super) fn new() -> Self {
        Self {
            next: HashMap::new(),
            indexed: 3,
            probability: [0.8; 8],
        }
    }

    // History only grows, including when the verifier commits several tokens.
    // Keep the full candidate slice for learning even if the gate chooses DSpark.
    pub(super) fn lookup<'a>(&mut self, history: &'a [u32], max: usize, eos: u32) -> &'a [u32] {
        if max == 0 || history.len() < 4 {
            return &[];
        }
        for i in self.indexed..history.len() {
            self.next
                .insert([history[i - 3], history[i - 2], history[i - 1]], i);
        }
        self.indexed = history.len();
        let Some(&start) = self.next.get(&history[history.len() - 3..]) else {
            return &[];
        };
        let tail = &history[start..];
        let n = tail.iter().take(max).take_while(|&&t| t != eos).count();
        &tail[..n]
    }

    pub(super) fn width(&self, available: usize) -> usize {
        if self.probability[0] < 0.75 {
            return 0;
        }
        let mut joint = 1.0;
        for (i, p) in self.probability.iter().take(available).enumerate() {
            joint *= p;
            if joint < 0.5 {
                return i;
            }
        }
        available.min(self.probability.len())
    }

    pub(super) fn observe(&mut self, proposal: &[u32], committed: &[u32]) {
        for (p, (a, b)) in self
            .probability
            .iter_mut()
            .zip(proposal.iter().zip(committed))
        {
            *p *= 0.95;
            if a != b {
                break;
            }
            *p += 0.05;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latest_previous_trigram_including_multi_token_commits() {
        let mut t = Trigram::new();
        let ids = [1, 2, 3, 4, 5, 1, 2, 3, 8, 9, 1, 2, 3];
        assert!(t.lookup(&ids[..3], 5, 0).is_empty());
        assert!(t.lookup(&ids[..7], 5, 0).is_empty());
        assert_eq!(t.lookup(&ids[..8], 5, 0), [4, 5, 1, 2, 3]);
        assert_eq!(t.lookup(&ids, 5, 9), [8]);
        assert_eq!(t.lookup(&ids, 2, 0), [8, 9]);
        assert!(t.lookup(&ids, 0, 0).is_empty());
    }

    #[test]
    fn matches_reverse_scan_even_with_overlap() {
        let mut t = Trigram::new();
        let ids: Vec<u32> = (0..800).map(|i| (i * i / 7) % 5).collect();
        for n in (4..ids.len()).step_by(3) {
            let h = &ids[..n];
            let expected = h[..n - 1]
                .windows(3)
                .rposition(|w| w == &h[n - 3..])
                .map_or(&[][..], |i| &h[i + 3..n.min(i + 8)]);
            assert_eq!(t.lookup(h, 5, 99), expected);
        }
    }

    #[test]
    fn learns_from_fallback_and_stops_at_first_mismatch() {
        let mut t = Trigram::new();
        assert_eq!(t.width(5), 3);
        for _ in 0..2 {
            t.observe(&[1, 2, 3], &[0, 2, 3]);
        }
        assert_eq!(t.width(5), 0);
        assert_eq!(t.probability[1], 0.8);
        // Even when the gate is closed, target outputs can reopen it.
        for _ in 0..3 {
            t.observe(&[1, 2, 3], &[1]);
        }
        assert_eq!(t.width(5), 2);
        assert_eq!(t.probability[1], 0.8);
        for _ in 0..20 {
            t.observe(&[1; 5], &[1; 5]);
        }
        assert_eq!(t.width(5), 5);
        assert_eq!(t.width(1), 1);
    }
}
