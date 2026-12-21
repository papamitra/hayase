//! Opt-in approximation for the Q8 prompt router. Keep the shared expert
//! and the original slot order so that the GPU reduction is unchanged.
use super::{EXPERTS, ROUTE_SCALE, TOP_EXPERTS};
use crate::packed_gpu::{PrefillExpert, PrefillUse};

const STRIDE: usize = TOP_EXPERTS + 1;
const KEEP_SUFFIX: usize = 192;

#[derive(Default, Clone)]
struct Row {
    weight: [f32; TOP_EXPERTS],
    priority: [f32; TOP_EXPERTS],
    multiplier: f32,
}

impl Row {
    fn observe(&mut self, rank: usize, weight: f32, available: bool) {
        self.weight[rank] = weight;
        // A weak, disk-only group costs a whole SSD read. Prefer cached
        // groups when both choices satisfy the minimum retained weight.
        self.priority[rank] = weight * if available { 1.0 } else { 0.42 };
    }

    fn select(&mut self, suffix: bool) {
        let (floor, threshold) = if suffix { (1.18, 0.153) } else { (0.87, 0.26) };
        let mut total = ROUTE_SCALE;
        for _ in 0..TOP_EXPERTS - 3 {
            let mut weakest = 0;
            for rank in 1..TOP_EXPERTS {
                if self.priority[rank] < self.priority[weakest] {
                    weakest = rank;
                }
            }
            if self.priority[weakest] >= threshold || total - self.weight[weakest] < floor {
                break;
            }
            total -= self.weight[weakest];
            self.priority[weakest] = f32::INFINITY;
        }
        // Partially compensate for lost mass without fully renormalizing.
        self.multiplier = 1.0 + 0.30 * (ROUTE_SCALE - total) / ROUTE_SCALE;
    }

    fn keep(&self, rank: usize) -> bool {
        self.priority[rank].is_finite()
    }
}

pub(super) fn prune_prompt(
    rows: usize,
    uses: &mut [PrefillUse],
    experts: &mut Vec<PrefillExpert<'_>>,
    cached: impl Fn((usize, usize)) -> bool,
) {
    let mut plan = vec![Row::default(); rows];
    for work in &experts[1..] {
        let group = &uses[work.uses.clone()];
        let route = work.expert.routed.expect("prompt route");
        debug_assert!(route.1 < EXPERTS);
        let available = cached(route) || group.iter().any(|u| u.scale >= 0.47);
        for u in group {
            plan[u.token as usize].observe(u.slot as usize % STRIDE - 1, u.scale, available);
        }
    }
    for (row, choice) in plan.iter_mut().enumerate() {
        choice.select(row >= rows.saturating_sub(KEEP_SUFFIX));
    }
    // Compact each group's input descriptors only. Do not shift any
    // contribution slot or shrink the reduction stride.
    for work in &mut experts[1..] {
        let mut next = work.uses.start;
        for i in work.uses.clone() {
            let mut u = uses[i];
            let row = &plan[u.token as usize];
            if row.keep(u.slot as usize % STRIDE - 1) {
                u.scale *= row.multiplier;
                uses[next] = u;
                next += 1;
            }
        }
        work.uses.end = next;
    }
    experts.retain(|work| !work.uses.is_empty());
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum Location {
    Device,
    Host,
    #[default]
    Disk,
}

#[derive(Default, Clone, Copy)]
struct Group {
    location: Location,
    peak: f32,
    energy: f32,
    keep: bool,
}

/// A group pays the upload cost only once per verification window. Count
/// repeated uses too, then restore groups until every row has enough mass.
pub(super) fn prune_window(
    entries: &mut Vec<(usize, PrefillUse)>,
    edge: bool,
    cold: Option<&[bool; EXPERTS]>,
    locate: impl Fn(usize) -> Location,
) {
    let mut groups = [Group::default(); EXPERTS + 1];
    groups[0].keep = true;
    for &(key, u) in entries.iter() {
        if key == 0 {
            continue;
        }
        let group = &mut groups[key];
        if group.energy == 0. {
            group.location = locate(key - 1);
        }
        group.peak = group.peak.max(u.scale);
        group.energy += u.scale * u.scale;
    }
    for &(key, _) in entries.iter() {
        let g = &mut groups[key];
        if g.keep {
            continue;
        }
        let cutoff = match g.location {
            Location::Device => 0.,
            Location::Host => 0.182,
            Location::Disk if cold.is_some_and(|c| c[key - 1]) => 0.46,
            Location::Disk => 0.38,
        } * if edge { 0.8 } else { 1. };
        g.keep = 0.4 * g.peak * g.peak + 0.6 * g.energy >= cutoff * cutoff;
    }
    for row in entries.chunks_exact(STRIDE) {
        let mut total = row[1..]
            .iter()
            .filter(|(k, _)| groups[*k].keep)
            .map(|(_, u)| u.scale)
            .sum::<f32>();
        while total < 1.0 {
            let priority = |&(key, u): &(usize, PrefillUse)| {
                u.scale
                    * if groups[key].location == Location::Host {
                        1.8
                    } else {
                        1.
                    }
            };
            let next = row[1..]
                .iter()
                .filter(|(k, _)| !groups[*k].keep)
                .max_by(|a, b| priority(a).total_cmp(&priority(b)));
            let Some(&(key, u)) = next else {
                break;
            };
            groups[key].keep = true;
            total += u.scale;
        }
    }
    entries.retain(|(k, _)| groups[*k].keep);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repeated_expert_is_paid_for_once_and_shared_slots_survive() {
        let mut entries = Vec::new();
        for token in 0..2 {
            for (rank, scale) in [1., 0.35, 0.30, 0.30, 0.25, 0.15, 0.15]
                .into_iter()
                .enumerate()
            {
                let id = if rank < 2 {
                    rank
                } else {
                    rank + token * TOP_EXPERTS
                };
                entries.push((
                    id,
                    PrefillUse {
                        token: token as u32,
                        slot: (token * STRIDE + rank) as u32,
                        scale,
                    },
                ));
            }
        }
        prune_window(&mut entries, false, None, |id| {
            if id == 0 {
                Location::Disk
            } else {
                Location::Host
            }
        });
        let slots = entries.iter().map(|(_, u)| u.slot).collect::<Vec<_>>();
        assert_eq!(slots, [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]);
    }

    #[test]
    fn each_row_recovers_enough_weight_even_with_only_cold_groups() {
        let mut entries = (0..STRIDE)
            .map(|i| {
                (
                    i,
                    PrefillUse {
                        token: 0,
                        slot: i as u32,
                        scale: if i == 0 { 1. } else { 0.25 },
                    },
                )
            })
            .collect::<Vec<_>>();
        prune_window(&mut entries, false, Some(&[true; EXPERTS]), |_| {
            Location::Disk
        });
        assert_eq!(entries.len(), 5);
        assert_eq!(entries[0].0, 0);
    }

    #[test]
    fn suffix_keeps_more_weight_and_preserves_a_dominant_route() {
        let mut row = Row::default();
        for (i, w) in [0.52, 0.30, 0.25, 0.20, 0.13, 0.10].into_iter().enumerate() {
            row.observe(i, w, i != 0);
        }
        let mut last = row.clone();
        row.select(false);
        last.select(true);
        assert!(row.keep(0) && last.keep(0));
        assert_eq!(
            std::array::from_fn(|i| row.keep(i)),
            [true, true, true, false, false, false]
        );
        assert_eq!(
            std::array::from_fn(|i| last.keep(i)),
            [true, true, true, true, false, false]
        );
        assert!(1.0 < last.multiplier && last.multiplier < row.multiplier);
    }

    #[test]
    fn pruning_keeps_slot_indices_and_reuses_a_paid_group() {
        use super::super::{LayerExperts, prefill::expert_plan};
        let names = LayerExperts::new(1);
        let mut entries = Vec::new();
        for (row, weights) in [
            [0.5, 0.3, 0.25, 0.2, 0.15, 0.1],
            [0.2, 0.3, 0.25, 0.5, 0.15, 0.1],
        ]
        .iter()
        .enumerate()
        {
            for (rank, scale) in std::iter::once(1.)
                .chain(weights.iter().copied())
                .enumerate()
            {
                entries.push((
                    rank,
                    PrefillUse {
                        token: row as u32,
                        slot: (row * STRIDE + rank) as u32,
                        scale,
                    },
                ));
            }
        }
        let (mut uses, mut plan) = expert_plan(&names, entries);
        prune_prompt(2, &mut uses, &mut plan, |_| false);
        let active = plan
            .iter()
            .flat_map(|e| &uses[e.uses.clone()])
            .map(|u| u.slot)
            .collect::<Vec<_>>();
        assert_eq!(active, [0, 7, 1, 8, 2, 9, 3, 10, 4, 11]);
        assert_eq!(uses[0].scale, 1.);
        assert_eq!(uses[1].scale, 1.);
    }

    #[test]
    fn disk_only_rows_obey_the_mass_floor() {
        for suffix in [false, true] {
            let mut row = Row::default();
            for i in 0..TOP_EXPERTS {
                row.observe(i, 0.25, false);
            }
            row.select(suffix);
            let kept = (0..TOP_EXPERTS).filter(|&i| row.keep(i)).count();
            assert_eq!(kept, if suffix { 5 } else { 4 });
        }
    }
}
