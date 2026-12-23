//! Rank replaceable slots without modifying slot ownership or transfer state.
use super::{Layer, SlotEntry};
use crate::packed_gpu::{PrefillExpert, PrefillUse};
use std::collections::BTreeSet;

#[cfg(feature = "hip")]
mod class_lru;

const RECENT_WINDOWS: u64 = u8::BITS as u64;

#[derive(Default)]
pub(super) struct Eviction {
    history: Option<Vec<Heat>>,
    windows: Option<Vec<LayerWindows>>,
    #[cfg(feature = "hip")]
    pub(super) decoding: bool,
}

impl Eviction {
    pub(super) fn reset_suffix(&mut self, first: usize) {
        if let Some(history) = &mut self.history {
            for layer in history.iter_mut().skip(first) {
                layer.tick = 0;
                layer.scores.fill(0.);
                layer.last.fill(0);
                #[cfg(feature = "hip")]
                layer.class_lru.reset();
            }
        }
        if let Some(windows) = &mut self.windows {
            for layer in windows.iter_mut().skip(first) {
                layer.current = 0;
                layer.uses.fill(ExpertUse::default());
                #[cfg(feature = "cuda")]
                {
                    layer.routes = 0;
                }
            }
        }
    }

    pub(super) fn enable_history(&mut self, layers: &[Layer]) {
        self.history = Some(
            layers
                .iter()
                .map(|bank| Heat::new(bank.layout.experts))
                .collect(),
        );
    }

    pub(super) fn enable_recent_windows(&mut self, layers: &[Layer]) {
        self.windows.get_or_insert_with(|| {
            layers
                .iter()
                .map(|layer| LayerWindows {
                    current: 0,
                    #[cfg(feature = "cuda")]
                    routes: 0,
                    uses: vec![ExpertUse::default(); layer.layout.experts],
                })
                .collect()
        });
    }

    /// Record both signals. Return whether recent windows are enabled for
    /// resident-first execution, even if history controls eviction.
    pub(super) fn record(
        &mut self,
        experts: &[PrefillExpert<'_>],
        uses: &[PrefillUse],
        rows: usize,
    ) -> bool {
        if let Some(history) = &mut self.history {
            let rows = rows.max(1);
            let mut started = false;
            for work in experts {
                let Some((layer, id)) = work.expert.routed else {
                    continue;
                };
                let heat = &mut history[layer];
                if !started {
                    heat.tick += 1;
                    #[cfg(feature = "hip")]
                    if self.decoding {
                        heat.class_lru.begin_window(rows);
                    }
                    started = true;
                }
                if let Some(group) = uses.get(work.uses.clone()) {
                    let sum: f32 = group.iter().map(|u| u.scale.abs()).sum();
                    heat.observe(id, sum / rows as f32);
                    #[cfg(feature = "hip")]
                    if self.decoding {
                        heat.class_lru.observe(id);
                    }
                }
            }
        }
        let Some(windows) = &mut self.windows else {
            return false;
        };
        let mut routes = experts.iter().filter_map(|work| work.expert.routed);
        if let Some((layer, first)) = routes.next() {
            windows[layer].record(
                first,
                routes.map(|(other, id)| {
                    debug_assert_eq!(other, layer);
                    id
                }),
            );
        }
        true
    }

    pub(super) fn victim(&self, layer: usize, bank: &Layer) -> Option<SlotEntry> {
        if let Some(history) = &self.history {
            #[cfg(feature = "hip")]
            let host = &bank.host[..];
            #[cfg(feature = "cuda")]
            let host = &[][..];
            let heat = &history[layer];
            let victim = heat.victim(&bank.oldest, host)?;
            #[cfg(feature = "hip")]
            if self.decoding {
                return Some(heat.class_lru.rerank(victim, &bank.oldest, host));
            }
            return Some(victim);
        }
        if let Some(windows) = &self.windows {
            let window = &windows[layer];
            #[cfg(feature = "cuda")]
            if !bank.prior.is_empty() && window.routes >= bank.prior_min_routes {
                return window.warm_victim(&bank.oldest, &bank.prior);
            }
            return window.victim(&bank.oldest);
        }
        #[cfg(feature = "hip")]
        if !bank.host.is_empty()
            && let Some(victim) = host_victim(&bank.oldest, &bank.host)
        {
            return Some(victim);
        }
        bank.oldest.first().copied()
    }
}

#[derive(Clone, Copy, Default)]
struct ExpertUse {
    window: u64,
    mask: u8,
}

impl ExpertUse {
    fn recent(self, window: u64) -> u8 {
        let age = window - self.window;
        if age < RECENT_WINDOWS {
            self.mask << age
        } else {
            0
        }
    }
}

struct LayerWindows {
    current: u64,
    #[cfg(feature = "cuda")]
    routes: usize,
    uses: Vec<ExpertUse>,
}

impl LayerWindows {
    fn record(&mut self, first: usize, remaining: impl Iterator<Item = usize>) {
        self.current += 1;
        #[cfg(feature = "cuda")]
        {
            self.routes = 0;
        }
        for expert in std::iter::once(first).chain(remaining) {
            let usage = &mut self.uses[expert];
            #[cfg(feature = "cuda")]
            if usage.window != self.current {
                self.routes += 1;
            }
            *usage = ExpertUse {
                window: self.current,
                mask: usage.recent(self.current) | 1,
            };
        }
    }

    #[cfg(feature = "cuda")]
    fn warm_victim(&self, oldest: &BTreeSet<SlotEntry>, prior: &[u8]) -> Option<SlotEntry> {
        // Recent use protects bursts. An unused expert loses priority over
        // time even if it was frequent in the warmup profile. Retain LRU ties.
        let mut victim = None;
        // Halve the profile contribution after 32 unused routing windows.
        const HALF_WEIGHT_AGE: f64 = 32.0;
        let mut lowest = f64::INFINITY;
        for &entry @ (_, _, id) in oldest {
            let usage = self.uses[id];
            let hits = usage.recent(self.current).count_ones();
            let age = self.current - usage.window;
            let score = f64::from(u32::from(prior[id]) + 8 * hits) / (HALF_WEIGHT_AGE + age as f64);
            if score < lowest {
                victim = Some(entry);
                lowest = score;
            }
        }
        victim
    }

    fn victim(&self, oldest: &BTreeSet<SlotEntry>) -> Option<SlotEntry> {
        // Scan from the oldest slot so LRU breaks ties. Stop at the first
        // expert absent from the recent windows.
        let mut victim = None;
        let mut lowest = u32::MAX;
        for &(age, slot, expert) in oldest.iter() {
            let count = self.uses[expert].recent(self.current).count_ones();
            if count < lowest {
                victim = Some((age, slot, expert));
                lowest = count;
                if count == 0 {
                    break;
                }
            }
        }
        victim
    }
}

#[cfg(feature = "hip")]
fn host_victim(oldest: &BTreeSet<SlotEntry>, host: &[bool]) -> Option<SlotEntry> {
    // Only search the older half. Even cheap host hits get a recent-use
    // window, and disk-only weights cannot monopolize every slot.
    oldest
        .iter()
        .take(oldest.len() / 2)
        .find(|&&(_, _, id)| host[id])
        .copied()
}

// Separate prompt frequency from recent decode demand. A full prompt sweep
// through nearly every expert must not count as hundreds of decode hits.
// MoE-CORE inspired the use of route history for replacement inside each layer.
// https://arxiv.org/abs/2610.01950
struct Heat {
    #[cfg(feature = "hip")]
    class_lru: class_lru::ClassLru,
    scores: Vec<f32>,
    last: Vec<u64>,
    tick: u64,
}
impl Heat {
    fn new(n: usize) -> Self {
        Self {
            #[cfg(feature = "hip")]
            class_lru: class_lru::ClassLru::new(n),
            scores: vec![0.; n],
            last: vec![0; n],
            tick: 0,
        }
    }
    fn score(&self, id: usize) -> f32 {
        self.scores[id] / (1. + (self.tick - self.last[id]) as f32 * 0.125)
    }
    fn observe(&mut self, id: usize, mass: f32) {
        self.scores[id] = self.score(id) * 0.875 + mass;
        self.last[id] = self.tick;
    }
    fn victim(&self, oldest: &BTreeSet<SlotEntry>, host: &[bool]) -> Option<SlotEntry> {
        // Keep the newest quarter protected, even after a phase change.
        let priority =
            |id: usize| (self.score(id) + 0.03) * if host.get(id) == Some(&true) { 1. } else { 3. };
        oldest
            .iter()
            .take(oldest.len() - oldest.len() / 4)
            // Route weights are nonnegative. Score each candidate once and
            // keep the oldest slot on ties.
            .map(|&entry| (entry, priority(entry.2)))
            .reduce(|best, next| if next.1 < best.1 { next } else { best })
            .map(|(entry, _)| entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer() -> Layer {
        let mut bank = Layer::new(
            super::super::Layout {
                offsets: [0, 1, 2],
                sizes: [1; 3],
                stride: 3,
                experts: 4,
            },
            4,
            0,
        );
        bank.oldest
            .extend([(1, 0, 0), (2, 1, 1), (3, 2, 2), (4, 3, 3)]);
        bank
    }

    #[test]
    fn reset_forgets_only_the_selected_layers() {
        let mut policy = Eviction::default();
        let layers = [layer(), layer()];
        policy.enable_history(&layers);
        policy.enable_recent_windows(&layers);
        for h in policy.history.as_mut().unwrap() {
            h.tick = 3;
            h.observe(1, 1.);
        }
        for w in policy.windows.as_mut().unwrap() {
            w.record(1, std::iter::empty());
        }
        policy.reset_suffix(1);
        let h = policy.history.unwrap();
        let w = policy.windows.unwrap();
        assert_eq!((h[0].tick, h[0].score(1), w[0].current), (3, 1., 1));
        assert_eq!((h[1].tick, h[1].score(1), w[1].current), (0, 0., 0));
        assert_eq!(w[1].uses[1].mask, 0);
        #[cfg(feature = "cuda")]
        assert_eq!(w[1].routes, 0);
    }

    #[test]
    fn history_takes_precedence_without_disabling_windows() {
        let bank = layer();
        let layers = std::slice::from_ref(&bank);
        let mut policy = Eviction::default();
        let work = |id: Option<usize>, uses| PrefillExpert {
            expert: crate::packed_gpu::Expert {
                sources: [("", 0); 3],
                routed: id.map(|id| (0, id)),
                scale: 1.0,
            },
            uses,
        };
        let uses = [0.5, 0.5, 0.25, 0.75].map(|scale| PrefillUse {
            token: 0,
            slot: 0,
            scale,
        });
        let groups = [
            work(None, 0..4),
            work(Some(0), 0..2),
            work(Some(1), 2..3),
            work(Some(2), 3..4),
        ];
        assert_eq!(policy.victim(0, &bank), Some((1, 0, 0)));
        assert!(!policy.record(&groups, &uses, 2));
        let mut history_only = Eviction::default();
        history_only.enable_history(layers);
        assert!(!history_only.record(&groups, &uses, 2));
        assert_eq!(history_only.victim(0, &bank), Some((2, 1, 1)));

        policy.enable_recent_windows(layers);
        assert!(policy.record(&groups, &uses, 2));
        assert_eq!(policy.victim(0, &bank), Some((4, 3, 3)));
        policy.enable_history(layers);
        assert!(policy.record(&groups, &uses, 2));
        assert_eq!(policy.victim(0, &bank), Some((2, 1, 1)));
        assert!(policy.record(&groups[..1], &uses, 2));
        assert_eq!(policy.windows.as_ref().unwrap()[0].current, 2);
        let heat = &policy.history.as_ref().unwrap()[0];
        assert_eq!(heat.tick, 1);
        assert_eq!(heat.score(0), 0.5);
        assert_eq!(heat.score(1), 0.125);
    }

    #[cfg(feature = "hip")]
    #[test]
    fn rerank_only_during_decode_with_history() {
        let mut bank = layer();
        bank.host = vec![true; 4];
        let mut policy = Eviction::default();
        policy.enable_history(std::slice::from_ref(&bank));
        let work = |id, uses| PrefillExpert {
            expert: crate::packed_gpu::Expert {
                sources: [("", 0); 3],
                routed: Some((0, id)),
                scale: 1.,
            },
            uses,
        };
        let uses = [0.1, 0.4, 0.5].map(|scale| PrefillUse {
            token: 0,
            slot: 0,
            scale,
        });
        // A short prompt is still a prompt. Its observations should only
        // affect the original score, not the decode frequency classes.
        policy.record(&[work(1, 1..2), work(2, 2..3)], &uses, 1);
        assert_eq!(policy.victim(0, &bank), Some((1, 0, 0)));
        policy.decoding = true;
        policy.record(&[work(0, 0..1)], &uses, 1);
        assert_eq!(policy.victim(0, &bank), Some((2, 1, 1)));
        policy.decoding = false;
        assert_eq!(policy.victim(0, &bank), Some((1, 0, 0)));
        policy.reset_suffix(0);
        policy.decoding = true;
        policy.record(&[work(3, 0..1)], &uses, 1);
        assert_eq!(policy.victim(0, &bank), Some((1, 0, 0)));
    }

    #[cfg(feature = "hip")]
    #[test]
    fn host_preference_falls_back_to_oldest_slot() {
        let mut bank = layer();
        let policy = Eviction::default();
        bank.host = vec![false, true, false, false];
        assert_eq!(policy.victim(0, &bank), Some((2, 1, 1)));
        bank.host = vec![false, false, false, true];
        assert_eq!(policy.victim(0, &bank), Some((1, 0, 0)));
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn warm_profile_requires_enough_distinct_routes() {
        let mut bank = layer();
        bank.prior = vec![7, 1, 2, 3];
        bank.prior_min_routes = 2;
        let mut policy = Eviction::default();
        policy.enable_recent_windows(std::slice::from_ref(&bank));
        let windows = policy.windows.as_mut().unwrap();
        windows[0].record(2, [2].into_iter());
        assert_eq!(policy.victim(0, &bank), Some((1, 0, 0)));
        policy.windows.as_mut().unwrap()[0].record(2, [3].into_iter());
        assert_eq!(policy.victim(0, &bank), Some((2, 1, 1)));
    }

    #[test]
    fn history_eviction_respects_age_and_recency() {
        let mut h = Heat::new(16);
        let mut slots = BTreeSet::new();
        assert_eq!(h.victim(&slots, &[]), None);
        for age in 0..16 {
            slots.insert((age as u64, age, 15 - age));
        }
        // Equal scores evict the oldest slot regardless of expert id.
        assert_eq!(h.victim(&slots, &[]), Some((0, 0, 15)));
        for id in 0..16 {
            h.observe(id, id as f32 / 16.);
        }
        assert_eq!(h.victim(&slots, &[]).unwrap().2, 4);
    }

    #[test]
    fn history_preserves_hot_routes_and_forgets_them() {
        let mut h = Heat::new(3);
        let slots = BTreeSet::from([(1, 0, 0), (2, 1, 1), (3, 2, 2)]);
        h.observe(0, 1.);
        h.observe(1, 0.2);
        h.observe(2, 0.3);
        assert_eq!(h.victim(&slots, &[]).unwrap().2, 1);
        assert_eq!(h.victim(&slots, &[false, false, true]).unwrap().2, 2);
        h.tick += 100;
        h.observe(1, 0.3);
        h.observe(2, 0.4);
        assert_eq!(h.victim(&slots, &[]).unwrap().2, 0);
    }

    #[cfg(feature = "hip")]
    #[test]
    fn prefer_host_victims_without_sacrificing_recent_slots() {
        let slots = BTreeSet::from([(1, 3, 2), (2, 2, 0), (3, 1, 3), (4, 0, 1)]);
        assert_eq!(
            host_victim(&slots, &[true, true, false, false]),
            Some((2, 2, 0))
        );
        assert_eq!(host_victim(&slots, &[false, true, false, true]), None);
        assert_eq!(host_victim(&slots, &[true; 4]), Some((1, 3, 2)));
        assert_eq!(host_victim(&BTreeSet::new(), &[]), None);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn session_counts_distinct_routes_in_only_the_current_window() {
        let mut windows = LayerWindows {
            current: 0,
            routes: 0,
            uses: vec![ExpertUse::default(); 5],
        };
        windows.record(0, [1, 2, 2, 0, 3].into_iter());
        assert_eq!(windows.routes, 4);
        windows.record(2, [2].into_iter());
        assert_eq!(windows.routes, 1);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn warm_priority_yields_to_recent_use_and_decays_when_idle() {
        let mut windows = LayerWindows {
            current: 0,
            routes: 0,
            uses: vec![ExpertUse::default(); 3],
        };
        let slots = BTreeSet::from([(1, 0, 0), (2, 1, 1)]);
        let victim = |w: &LayerWindows| w.warm_victim(&slots, &[7, 4, 1]).unwrap().2;
        assert_eq!(victim(&windows), 1);
        assert_eq!(windows.warm_victim(&slots, &[1, 1, 1]), Some((1, 0, 0)));
        windows.record(1, std::iter::empty());
        assert_eq!(victim(&windows), 0);
        for _ in 0..RECENT_WINDOWS {
            windows.record(2, std::iter::empty());
        }
        assert_eq!(victim(&windows), 1);
        for _ in 0..64 {
            windows.record(1, std::iter::empty());
        }
        for _ in 0..RECENT_WINDOWS {
            windows.record(2, std::iter::empty());
        }
        assert_eq!(victim(&windows), 0);
    }

    #[test]
    fn evicts_least_used_expert_and_expires_old_windows() {
        let mut windows = LayerWindows {
            current: 0,
            #[cfg(feature = "cuda")]
            routes: 0,
            uses: vec![ExpertUse::default(); 3],
        };
        windows.record(0, [1].into_iter());
        windows.record(0, std::iter::empty());
        windows.record(0, [2].into_iter());
        windows.record(2, std::iter::empty());
        let mut oldest = BTreeSet::from([(1, 0, 0), (2, 1, 1), (3, 2, 2)]);
        assert_eq!(windows.victim(&oldest), Some((2, 1, 1)));
        oldest.remove(&(2, 1, 1));

        for _ in 4..RECENT_WINDOWS {
            windows.record(2, std::iter::empty());
        }
        assert_eq!(
            windows.uses[1].recent(windows.current),
            1 << (RECENT_WINDOWS - 1)
        );
        windows.record(2, std::iter::empty());
        assert_eq!(windows.uses[1].recent(windows.current), 0);
        oldest.insert((4, 1, 1));
        assert_eq!(windows.victim(&oldest), Some((4, 1, 1)));
        oldest.remove(&(4, 1, 1));

        windows.record(0, std::iter::empty());
        assert_eq!(windows.victim(&oldest), Some((1, 0, 0)));
    }
}
