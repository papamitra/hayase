//! Re-rank RAM-backed victims during decode, keeping the existing tier choice.
//! Adapted from llama.cpp's ClassLRU (decayed frequency and age / 2^class):
//! https://github.com/ggml-org/llama.cpp/blob/cbe12fcefd4a7380bc3fafce8b91f6309e0f79f4/src/llama-moe-cache.cpp#L49-L57

use super::{BTreeSet, SlotEntry};

const HALF_LIFE: f64 = 128.;

#[derive(Clone, Copy, Default)]
struct Usage {
    last: u64,
    count: f64,
    class: u32,
}

/// Per-layer history survives eviction. The clock counts positions processed
/// by the target, including proposals that are later rejected.
pub(super) struct ClassLru {
    position: u64,
    next: u64,
    usage: Vec<Usage>,
}

impl ClassLru {
    pub(super) fn new(experts: usize) -> Self {
        Self {
            position: 0,
            next: 1,
            usage: vec![Usage::default(); experts],
        }
    }

    pub(super) fn reset(&mut self) {
        self.position = 0;
        self.next = 1;
        self.usage.fill(Usage::default());
    }

    pub(super) fn begin_window(&mut self, rows: usize) {
        self.position = self.next;
        self.next += rows.max(1) as u64;
    }

    pub(super) fn observe(&mut self, id: usize) {
        let usage = &mut self.usage[id];
        if usage.last == self.position {
            return;
        }
        let age = self.position - usage.last;
        let decay = (-(age as f64) / HALF_LIFE).exp2();
        usage.count = usage.count.mul_add(decay, 1.);
        usage.class = (usage.count as u32).ilog2().min(7);
        usage.last = self.position;
    }

    pub(super) fn rerank(
        &self,
        original: SlotEntry,
        oldest: &BTreeSet<SlotEntry>,
        host: &[bool],
    ) -> SlotEntry {
        if host.get(original.2) != Some(&true) {
            return original;
        }
        // Scale age / 2^class by 128 for an exact integer comparison. Age
        // zero excludes this window. Keep the oldest on ties and fall back
        // to the original choice if no other RAM-backed slot is eligible.
        let mut victim = original;
        let mut best = 0;
        for &entry @ (_, _, id) in oldest {
            if !host[id] {
                continue;
            }
            let usage = self.usage[id];
            let rank = (self.position - usage.last) << (7 - usage.class);
            if rank > best {
                best = rank;
                victim = entry;
            }
        }
        victim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_use_per_window_decays_by_position() {
        let mut history = ClassLru::new(1);
        history.begin_window(128);
        history.observe(0);
        history.observe(0);
        history.begin_window(1);
        history.observe(0);
        assert_eq!(history.usage[0].count, 1.5);
        assert_eq!(history.usage[0].class, 0);
        history.begin_window(1);
        history.observe(0);
        assert_eq!(history.usage[0].class, 1);
        history.reset();
        history.begin_window(1);
        history.observe(0);
        assert_eq!(history.usage[0].count, 1.);
    }

    #[test]
    fn frequency_can_protect_an_older_entry() {
        let mut history = ClassLru::new(2);
        for _ in 0..4 {
            history.begin_window(1);
            history.observe(0);
        }
        history.begin_window(5);
        history.observe(1);
        history.begin_window(1);
        let oldest = BTreeSet::from([(1, 0, 0), (2, 1, 1)]);
        assert_eq!(history.rerank((1, 0, 0), &oldest, &[true, true]), (2, 1, 1));
    }

    #[test]
    fn preserve_tier_and_skip_current_window() {
        let slots = BTreeSet::from([(1, 0, 0), (2, 1, 1), (3, 2, 2), (4, 3, 3)]);
        let host = [false, true, true, true];
        let mut history = ClassLru::new(4);
        history.begin_window(2);
        history.observe(1);
        let pick = |h: &ClassLru, original| h.rerank(original, &slots, &host);
        assert_eq!(pick(&history, (1, 0, 0)), (1, 0, 0));
        assert_eq!(pick(&history, (2, 1, 1)), (3, 2, 2));
        history.observe(2);
        assert_eq!(pick(&history, (2, 1, 1)), (4, 3, 3));
        history.observe(3);
        assert_eq!(pick(&history, (3, 2, 2)), (3, 2, 2));
    }
}
