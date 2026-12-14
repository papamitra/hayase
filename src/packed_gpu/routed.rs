use std::{cmp::Reverse, collections::BTreeSet, ffi::c_void, io};

use serde::{Deserialize, Serialize};

use crate::gguf::Gguf;

use super::{Buffer, resident::ALIGNMENT};

const RECENT_WINDOWS: u64 = u8::BITS as u64;
#[cfg(feature = "cuda")]
const STARTUP_FRACTION_DENOMINATOR: usize = 5;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExpertLayerPlacement {
    pub(crate) slots: usize,
    pub(crate) pinned_experts: Vec<usize>,
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum WarmPolicy {
    #[default]
    Standard,
    Independent,
    Session,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RoutedCacheProfile<'a> {
    pub(crate) counts: Option<&'a [Vec<u32>]>,
    pub(crate) placement: Option<&'a [ExpertLayerPlacement]>,
    pub(crate) warm: bool,
    #[cfg(feature = "cuda")]
    pub(crate) warm_policy: WarmPolicy,
}

impl RoutedCacheProfile<'_> {
    fn default_fixed_slots(&self, slots: usize) -> usize {
        // A wide prefill can need most slots at once. Preserve the same
        // startup working set but leave more entries replaceable.
        #[cfg(feature = "cuda")]
        if self.warm && self.placement.is_none() {
            match self.warm_policy {
                WarmPolicy::Session => return 0,
                WarmPolicy::Independent => return slots / STARTUP_FRACTION_DENOMINATOR,
                WarmPolicy::Standard => {}
            }
        }
        slots / 2
    }
}

pub(super) fn ranked_experts(counts: &[u32]) -> Vec<usize> {
    let mut ranked = (0..counts.len())
        .filter(|&id| counts[id] != 0)
        .collect::<Vec<_>>();
    ranked.sort_unstable_by_key(|&id| (Reverse(counts[id]), id));
    ranked
}

struct Layout {
    offsets: [usize; 3],
    sizes: [usize; 3],
    stride: usize,
    experts: usize,
}

impl Layout {
    fn new(model: &Gguf, names: [&str; 3]) -> io::Result<Self> {
        let mut offsets = [0; 3];
        let mut sizes = [0; 3];
        let mut end = 0_usize;
        let mut experts = 0;
        for (i, name) in names.into_iter().enumerate() {
            let tensor = model.tensor(name)?;
            let [_, rows, count] = tensor.dimensions.as_slice() else {
                return Err(io::Error::other("expected a routed expert tensor"));
            };
            let count = usize::try_from(*count).map_err(io::Error::other)?;
            if i != 0 && count != experts {
                return Err(io::Error::other("routed expert counts disagree"));
            }
            experts = count;
            offsets[i] = end
                .checked_next_multiple_of(ALIGNMENT)
                .ok_or_else(|| io::Error::other("expert cache stride overflow"))?;
            sizes[i] = tensor
                .row_bytes
                .checked_mul(*rows)
                .and_then(|bytes| usize::try_from(bytes).ok())
                .filter(|&bytes| bytes > 0 && count > 0)
                .ok_or_else(|| io::Error::other("invalid expert matrix size"))?;
            end = offsets[i]
                .checked_add(sizes[i])
                .ok_or_else(|| io::Error::other("expert cache stride overflow"))?;
        }
        let stride = end
            .checked_next_multiple_of(ALIGNMENT)
            .ok_or_else(|| io::Error::other("expert cache stride overflow"))?;
        Ok(Self {
            offsets,
            sizes,
            stride,
            experts,
        })
    }
}

// Reserve at least half of the budget without a training profile. Assign the other
// slots by the next candidate's expected hits per byte, with a round-robin fallback.
fn capacities(layouts: &[Layout], counts: Option<&[Vec<u32>]>, budget: usize) -> Vec<usize> {
    let mut sizes = vec![0; layouts.len()];
    let mut remaining = budget;
    let floor = if counts.is_some() { budget / 2 } else { 0 };
    while remaining > floor {
        let mut placed = false;
        for (size, layout) in sizes.iter_mut().zip(layouts) {
            if *size < layout.experts && layout.stride <= remaining - floor {
                *size += 1;
                remaining -= layout.stride;
                placed = true;
            }
        }
        if !placed {
            break;
        }
    }
    if let Some(counts) = counts {
        let ranks = counts
            .iter()
            .map(|layer| {
                let mut values = layer.clone();
                values.sort_unstable_by_key(|&count| Reverse(count));
                values
            })
            .collect::<Vec<_>>();
        while let Some(layer) = layouts
            .iter()
            .enumerate()
            .filter(|&(i, layout)| sizes[i] < layout.experts && layout.stride <= remaining)
            .max_by_key(|&(i, layout)| {
                (
                    u128::from(ranks[i][sizes[i]]) * (1 << 30) / layout.stride as u128,
                    Reverse(sizes[i]),
                    Reverse(i),
                )
            })
            .map(|(i, _)| i)
        {
            sizes[layer] += 1;
            remaining -= layouts[layer].stride;
        }
    }
    sizes
}

fn placement_bytes(layouts: &[Layout], placement: &[ExpertLayerPlacement]) -> io::Result<usize> {
    if placement.len() != layouts.len() {
        return Err(io::Error::other(
            "expert placement layer count does not match model",
        ));
    }
    layouts
        .iter()
        .zip(placement)
        .try_fold(0usize, |bytes, (layout, layer)| {
            if layer.slots > layout.experts || layer.pinned_experts.len() >= layer.slots {
                return Err(io::Error::other(
                    "expert placement must leave at least one replaceable slot per layer",
                ));
            }
            let mut seen = BTreeSet::new();
            if layer
                .pinned_experts
                .iter()
                .any(|&id| id >= layout.experts || !seen.insert(id))
            {
                return Err(io::Error::other(
                    "expert placement has an invalid or duplicate expert ID",
                ));
            }
            layout
                .stride
                .checked_mul(layer.slots)
                .and_then(|size| bytes.checked_add(size))
                .ok_or_else(|| io::Error::other("expert placement size overflow"))
        })
}

fn fits_placement_budget(planned: usize, default: usize, expert_stride: usize) -> bool {
    // A plan is calibrated for this size of cache. Keep the default distribution if
    // available memory shrinks below the plan or grows by more than one slot.
    default
        .checked_sub(planned)
        .is_some_and(|tail| tail <= expert_stride)
}

// Normalize at the independent cache's pin threshold. One recent
// appearance weighs more than the full range of profile scores (1..=7).
#[cfg(feature = "cuda")]
fn warm_prior(counts: &[u32], cutoff: u32) -> Vec<u8> {
    if cutoff == 0 {
        return Vec::new();
    }
    counts
        .iter()
        .map(|&n| {
            let scaled = u64::from(n.min(cutoff)) * 6 / u64::from(cutoff);
            1 + scaled as u8
        })
        .collect()
}

struct Layer {
    #[cfg(feature = "cuda")]
    prior: Vec<u8>,
    #[cfg(feature = "cuda")]
    prior_min_routes: usize,
    start: usize,
    layout: Layout,
    slots: usize,
    by_expert: Vec<Option<(usize, Option<u64>)>>,
    free: Vec<(usize, u64)>,
    #[cfg(feature = "hip")]
    host: Vec<bool>,
    oldest: BTreeSet<(u64, usize, usize)>,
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
    fn warm_victim(
        &self,
        oldest: &BTreeSet<(u64, usize, usize)>,
        prior: &[u8],
    ) -> Option<(u64, usize, usize)> {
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

    fn victim(&self, oldest: &BTreeSet<(u64, usize, usize)>) -> Option<(u64, usize, usize)> {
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

#[derive(Clone, Copy)]
pub(super) struct Claim {
    pub(super) addresses: [*mut c_void; 3],
    pub(super) sizes: [usize; 3],
    pub(super) hit: bool,
    pub(super) copy_safe: bool,
    layer: usize,
    expert: usize,
    slot: usize,
}

impl Claim {
    pub(super) fn route(self) -> (usize, usize) {
        (self.layer, self.expert)
    }
}

/// Each slot contains all three matrices of one expert. Pinned-at-startup experts
/// and the LRU share one fixed device allocation.
pub(super) struct RoutedWeights {
    memory: Buffer,
    layers: Vec<Layer>,
    clock: u64,
    completed_clock: u64,
    preloaded: usize,
    history: Option<Vec<Heat>>,
    windows: Option<Vec<LayerWindows>>,
    profile_placement: bool,
}

#[cfg(feature = "hip")]
fn host_victim(
    oldest: &BTreeSet<(u64, usize, usize)>,
    host: &[bool],
) -> Option<(u64, usize, usize)> {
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
struct Heat {
    scores: Vec<f32>,
    last: Vec<u64>,
    tick: u64,
}
impl Heat {
    fn new(n: usize) -> Self {
        Self {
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
    fn victim(
        &self,
        oldest: &BTreeSet<(u64, usize, usize)>,
        host: &[bool],
    ) -> Option<(u64, usize, usize)> {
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
impl RoutedWeights {
    pub(super) fn enable_history(&mut self) {
        self.history = Some(
            self.layers
                .iter()
                .map(|bank| Heat::new(bank.layout.experts))
                .collect(),
        );
    }
    pub(super) fn observe_routes(
        &mut self,
        experts: &[super::PrefillExpert<'_>],
        uses: &[super::PrefillUse],
        rows: usize,
    ) {
        let Some(history) = &mut self.history else {
            return;
        };
        let mut started = false;
        for work in experts {
            if let Some((l, id)) = work.expert.routed {
                let h = &mut history[l];
                if !started {
                    h.tick += 1;
                    started = true;
                }
                if let Some(group) = uses.get(work.uses.clone()) {
                    let sum: f32 = group.iter().map(|u| u.scale.abs()).sum();
                    h.observe(id, sum / rows.max(1) as f32);
                }
            }
        }
    }

    #[cfg(feature = "hip")]
    pub(super) fn set_host_cache(&mut self, cache: &super::host_experts::HostExperts) {
        for (layer, bank) in self.layers.iter_mut().enumerate() {
            bank.host = (0..bank.layout.experts)
                .map(|id| cache.contains((layer, id)))
                .collect();
        }
    }

    pub(super) fn new(
        model: &Gguf,
        names: &[[&str; 3]],
        profile: RoutedCacheProfile<'_>,
        mut budget: usize,
    ) -> io::Result<Option<Self>> {
        if names.is_empty() || budget == 0 {
            return Ok(None);
        }
        let layouts = names
            .iter()
            .map(|&names| Layout::new(model, names))
            .collect::<io::Result<Vec<_>>>()?;
        let RoutedCacheProfile {
            counts, placement, ..
        } = profile;
        if let Some(counts) = counts
            && (counts.len() != layouts.len()
                || counts
                    .iter()
                    .zip(&layouts)
                    .any(|(layer, layout)| layer.len() != layout.experts))
        {
            return Err(io::Error::other(
                "routing profile geometry does not match model",
            ));
        }
        let planned = placement
            .map(|placement| placement_bytes(&layouts, placement).map(|bytes| (placement, bytes)))
            .transpose()?;
        let largest_slot = layouts
            .iter()
            .map(|layout| layout.stride)
            .max()
            .unwrap_or(0);
        let (memory, sizes, applied) = loop {
            let mut sizes = capacities(&layouts, counts, budget);
            let default_bytes = layouts
                .iter()
                .zip(&sizes)
                .map(|(layout, n)| layout.stride * n)
                .sum();
            let applied = planned
                .filter(|&(_, bytes)| fits_placement_budget(bytes, default_bytes, largest_slot));
            let bytes = if let Some((placement, bytes)) = applied {
                sizes = placement.iter().map(|layer| layer.slots).collect();
                bytes
            } else {
                default_bytes
            };
            if bytes == 0 {
                return Ok(None);
            }
            match Buffer::new(bytes) {
                Ok(buffer) => break (buffer, sizes, applied.map(|(placement, _)| placement)),
                Err(error) if error.kind() == io::ErrorKind::OutOfMemory => budget = bytes / 2,
                Err(error) => return Err(error),
            }
        };
        let mut start = 0;
        let layers = layouts
            .into_iter()
            .zip(sizes)
            .map(|(layout, slots)| {
                let offset = start;
                start += slots * layout.stride;
                Layer {
                    #[cfg(feature = "cuda")]
                    prior: Vec::new(),
                    #[cfg(feature = "cuda")]
                    prior_min_routes: 0,
                    start: offset,
                    by_expert: vec![None; layout.experts],
                    layout,
                    slots,
                    free: (0..slots).rev().map(|slot| (slot, 0)).collect(),
                    #[cfg(feature = "hip")]
                    host: Vec::new(),
                    oldest: BTreeSet::new(),
                }
            })
            .collect();
        let cache = Self {
            memory,
            layers,
            clock: 0,
            completed_clock: 0,
            preloaded: 0,
            history: None,
            windows: None,
            profile_placement: applied.is_some(),
        };
        Ok(Some(cache))
    }

    pub(super) fn preload<'a>(
        &mut self,
        model: &Gguf,
        names: &[[&'a str; 3]],
        profile: RoutedCacheProfile<'_>,
        mut upload: impl FnMut(super::Expert<'a>, Claim) -> io::Result<()>,
    ) -> io::Result<()> {
        let counts = profile.counts;
        let placement = profile.placement.filter(|_| self.profile_placement);
        // A cache without routing statistics can still be warmed if every
        // expert fits. Check actual slots after any allocation retries.
        let unranked = counts.is_none() && placement.is_none();
        if unranked
            && (!profile.warm
                || self
                    .layers
                    .iter()
                    .any(|bank| bank.slots < bank.layout.experts))
        {
            return Ok(());
        }
        for (i, names) in names.iter().enumerate() {
            let mut experts = if let Some(placement) = placement {
                placement[i].pinned_experts.clone()
            } else {
                let fixed = profile.default_fixed_slots(self.layers[i].slots);
                let mut experts = counts
                    .filter(|_| fixed > 0)
                    .map_or_else(Vec::new, |counts| ranked_experts(&counts[i]));
                experts.truncate(fixed);
                experts
            };
            let fixed = experts.len();
            if unranked {
                experts.extend(0..self.layers[i].layout.experts);
            } else if profile.warm
                && let Some(counts) = counts
            {
                let mut extra = ranked_experts(&counts[i]);
                #[cfg(feature = "cuda")]
                if profile.warm_policy != WarmPolicy::Standard
                    && profile.placement.is_none()
                    && self.layers[i].slots > 0
                    && self.layers[i].slots < extra.len()
                {
                    let bank = &mut self.layers[i];
                    let cutoff = extra[bank.slots / STARTUP_FRACTION_DENOMINATOR];
                    bank.prior = warm_prior(&counts[i], counts[i][cutoff]);
                    // Sparse conversation turns benefit from recency alone.
                    // Use the startup distribution only for wide windows.
                    if profile.warm_policy == WarmPolicy::Session {
                        bank.prior_min_routes = bank.slots.div_ceil(2);
                    }
                }
                extra.retain(|id| !experts.contains(id));
                extra.truncate(self.layers[i].slots - fixed);
                // Oldest entries go first. The most popular remain at the
                // recent end of the LRU without becoming permanent.
                experts.extend(extra.into_iter().rev());
            }
            for (position, expert) in experts.into_iter().enumerate() {
                let claim = self
                    .claim(i, expert)
                    .expect("preload has a free reserved slot");
                let mut sources = [("", 0); 3];
                for (source, &name) in sources.iter_mut().zip(names) {
                    *source = (name, expert as u64 * model.tensor(name)?.dimensions[1]);
                }
                upload(
                    super::Expert {
                        sources,
                        routed: Some((i, expert)),
                        scale: 1.0,
                    },
                    claim,
                )?;
                if position < fixed {
                    self.layers[i].by_expert[expert] = Some((claim.slot, None));
                } else {
                    self.complete(claim, true);
                }
                self.preloaded += 1;
            }
        }
        Ok(())
    }

    pub(super) fn bytes(&self) -> usize {
        self.memory.bytes
    }

    pub(super) fn preloaded(&self) -> usize {
        self.preloaded
    }

    pub(super) fn uses_profile_placement(&self) -> bool {
        self.profile_placement
    }

    pub(super) fn compute_completed(&mut self) {
        self.completed_clock = self.clock;
    }

    pub(super) fn enable_recent_windows(&mut self) {
        self.windows.get_or_insert_with(|| {
            self.layers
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

    pub(super) fn record_window(
        &mut self,
        mut routes: impl Iterator<Item = (usize, usize)>,
    ) -> bool {
        let Some(windows) = &mut self.windows else {
            return false;
        };
        if let Some((layer, first)) = routes.next() {
            windows[layer].record(
                first,
                routes.map(|(other, expert)| {
                    debug_assert_eq!(other, layer);
                    expert
                }),
            );
        }
        true
    }

    #[cfg(feature = "cuda")]
    pub(super) fn matrix_capacities(&self) -> [usize; 3] {
        std::array::from_fn(|i| {
            self.layers
                .iter()
                .filter(|l| l.slots > 0)
                .map(|l| l.layout.sizes[i])
                .max()
                .unwrap_or(0)
        })
    }

    pub(super) fn max_expert_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.slots > 0)
            .map(|layer| layer.layout.sizes.iter().sum())
            .max()
            .unwrap_or(0)
    }

    pub(super) fn capacity(&self) -> usize {
        self.layers.iter().map(|layer| layer.slots).sum()
    }

    pub(super) fn is_resident(&self, layer: usize, expert: usize) -> bool {
        self.layers
            .get(layer)
            .and_then(|bank| bank.by_expert.get(expert))
            .is_some_and(Option::is_some)
    }

    pub(super) fn claimable_slots(&self, layer: usize) -> usize {
        self.layers
            .get(layer)
            .map_or(0, |bank| bank.free.len() + bank.oldest.len())
    }

    pub(super) fn missing_sizes(&self, layer: usize, expert: usize) -> Option<[usize; 3]> {
        let bank = self.layers.get(layer)?;
        (bank.by_expert.get(expert)?.is_none()
            && (!bank.free.is_empty() || !bank.oldest.is_empty()))
        .then_some(bank.layout.sizes)
    }

    pub(super) fn claim(&mut self, layer: usize, expert: usize) -> Option<Claim> {
        self.claim_excluding(layer, expert, &[])
    }

    pub(super) fn claim_excluding(
        &mut self,
        layer: usize,
        expert: usize,
        pending: &[Option<Claim>],
    ) -> Option<Claim> {
        let bank = self.layers.get_mut(layer)?;
        let (slot, hit, previous_use) = if let Some((slot, age)) = *bank.by_expert.get(expert)? {
            if let Some(age) = age {
                bank.oldest.remove(&(age, slot, expert));
                self.clock += 1;
                bank.oldest.insert((self.clock, slot, expert));
                bank.by_expert[expert] = Some((slot, Some(self.clock)));
            }
            (slot, true, 0)
        } else if let Some((slot, age)) = bank.free.pop() {
            (slot, false, age)
        } else {
            let victim @ (age, slot, evicted) = if let Some(h) = &self.history {
                #[cfg(feature = "hip")]
                let host = &bank.host[..];
                #[cfg(feature = "cuda")]
                let host = &[][..];
                h[layer].victim(&bank.oldest, host)
            } else {
                match &self.windows {
                    #[cfg(feature = "cuda")]
                    Some(windows)
                        if !bank.prior.is_empty()
                            && windows[layer].routes >= bank.prior_min_routes =>
                    {
                        windows[layer].warm_victim(&bank.oldest, &bank.prior)
                    }
                    Some(windows) => windows[layer].victim(&bank.oldest),
                    #[cfg(feature = "hip")]
                    None if !bank.host.is_empty() => host_victim(&bank.oldest, &bank.host)
                        .or_else(|| bank.oldest.first().copied()),
                    None => bank.oldest.first().copied(),
                }
            }?;
            if pending.iter().flatten().any(|claim| claim.slot == slot) {
                return None;
            }
            bank.oldest.remove(&victim);
            bank.by_expert[evicted] = None;
            (slot, false, age)
        };
        let offset = bank.start + slot * bank.layout.stride;
        Some(Claim {
            addresses: bank
                .layout
                .offsets
                .map(|part| self.memory.at(offset + part)),
            sizes: bank.layout.sizes,
            layer,
            expert,
            slot,
            hit,
            copy_safe: previous_use <= self.completed_clock,
        })
    }

    pub(super) fn invalidate(&mut self, claim: Claim) {
        let bank = &mut self.layers[claim.layer];
        if let Some((slot, Some(age))) = bank.by_expert[claim.expert].take() {
            debug_assert_eq!(claim.slot, slot);
            bank.oldest.remove(&(age, slot, claim.expert));
        }
        self.complete(claim, false);
    }

    pub(super) fn complete(&mut self, claim: Claim, success: bool) {
        if claim.hit {
            return;
        }
        let bank = &mut self.layers[claim.layer];
        self.clock += 1;
        if success {
            bank.by_expert[claim.expert] = Some((claim.slot, Some(self.clock)));
            bank.oldest.insert((self.clock, claim.slot, claim.expert));
        } else {
            bank.free.push((claim.slot, self.clock));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn unplanned_warm_profiles_limit_fixed_slots() {
        let mut profile = RoutedCacheProfile {
            warm_policy: WarmPolicy::Session,
            ..Default::default()
        };
        assert_eq!(profile.default_fixed_slots(9), 4);
        profile.warm = true;
        assert_eq!(profile.default_fixed_slots(9), 0);
        // If a placement cannot fit, retain the normal fallback layout.
        profile.placement = Some(&[]);
        assert_eq!(profile.default_fixed_slots(9), 4);
        profile.placement = None;
        profile.warm_policy = WarmPolicy::Independent;
        assert_eq!(profile.default_fixed_slots(9), 1);
        assert_eq!(profile.default_fixed_slots(10), 2);
        profile.warm_policy = WarmPolicy::Standard;
        assert_eq!(profile.default_fixed_slots(9), 4);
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
    fn warm_priority_is_relative_to_the_replaceable_experts() {
        assert!(warm_prior(&[0, 0], 0).is_empty());
        assert_eq!(warm_prior(&[0, 1, 2, 3, 8], 3), [1, 3, 5, 7, 7]);
        let unit = u32::MAX / 3;
        assert_eq!(
            warm_prior(&[0, unit, unit * 2, u32::MAX], u32::MAX),
            [1, 3, 5, 7]
        );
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
    fn calibrated_placement_requires_valid_geometry_and_matching_budget() {
        let layouts = [Layout {
            offsets: [0, ALIGNMENT, 2 * ALIGNMENT],
            sizes: [ALIGNMENT; 3],
            stride: 3 * ALIGNMENT,
            experts: 5,
        }];
        let mut plan = [ExpertLayerPlacement {
            slots: 3,
            pinned_experts: vec![2, 0],
        }];
        let stride = layouts[0].stride;
        assert_eq!(placement_bytes(&layouts, &plan).unwrap(), 3 * stride);
        assert!(fits_placement_budget(3 * stride, 3 * stride, stride));
        assert!(fits_placement_budget(3 * stride, 4 * stride, stride));
        assert!(!fits_placement_budget(3 * stride, 3 * stride - 1, stride));
        assert!(!fits_placement_budget(3 * stride, 4 * stride + 1, stride));

        plan[0].pinned_experts = vec![0, 0];
        assert!(placement_bytes(&layouts, &plan).is_err());
        plan[0].pinned_experts = vec![0, 5];
        assert!(placement_bytes(&layouts, &plan).is_err());
        plan[0].pinned_experts = vec![0, 1, 2];
        assert!(placement_bytes(&layouts, &plan).is_err());
        assert!(placement_bytes(&layouts, &[]).is_err());
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn expert_batch_yields_before_reusing_its_own_slot() -> io::Result<()> {
        let mut cache = RoutedWeights {
            memory: Buffer::new(2 * 3 * ALIGNMENT)?,
            layers: vec![Layer {
                #[cfg(feature = "cuda")]
                prior: Vec::new(),
                #[cfg(feature = "cuda")]
                prior_min_routes: 0,
                start: 0,
                layout: Layout {
                    offsets: [0, ALIGNMENT, 2 * ALIGNMENT],
                    sizes: [ALIGNMENT; 3],
                    stride: 3 * ALIGNMENT,
                    experts: 3,
                },
                slots: 2,
                by_expert: vec![None; 3],
                free: vec![(1, 0), (0, 0)],
                #[cfg(feature = "hip")]
                host: Vec::new(),
                oldest: BTreeSet::new(),
            }],
            clock: 0,
            completed_clock: 0,
            preloaded: 0,
            history: None,
            windows: None,
            profile_placement: false,
        };
        let first = cache.claim(0, 0).expect("first slot is free");
        cache.complete(first, true);
        let second = cache.claim(0, 1).expect("second slot is free");
        cache.complete(second, true);

        assert!(cache.claim_excluding(0, 2, &[Some(first)]).is_none());
        assert!(cache.is_resident(0, 0));
        assert!(cache.is_resident(0, 1));
        let replacement = cache.claim(0, 2).expect("slot can now be reused");
        assert_eq!(replacement.addresses, first.addresses);
        assert!(!replacement.copy_safe);
        cache.complete(replacement, true);
        cache.invalidate(replacement);
        assert!(!cache.is_resident(0, 2));
        let retry = cache
            .claim(0, 2)
            .expect("failed upload leaves a retry slot");
        assert_eq!(retry.addresses, first.addresses);
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn cold_claims_survive_step_boundaries_and_distinguish_layers() -> io::Result<()> {
        let mut gpu = super::super::PackedMatvec::new(4, 1, 1)?;
        gpu.enable_profile()?;
        let claim = Claim {
            addresses: [std::ptr::null_mut(); 3],
            sizes: [16, 8, 32],
            hit: false,
            copy_safe: true,
            layer: 0,
            expert: 1,
            slot: 0,
        };
        gpu.record_expert_claim(Claim { hit: true, ..claim });
        gpu.record_expert_claim(claim);
        let first = gpu.take_profile();
        assert_eq!(
            (first.first_cold_experts, first.repeat_cold_experts),
            (1, 0)
        );
        assert_eq!(first.first_cold_expert_bytes, 56);
        gpu.record_expert_claim(claim);
        gpu.record_expert_claim(Claim { layer: 1, ..claim });
        let next = gpu.take_profile();
        assert_eq!((next.first_cold_experts, next.repeat_cold_experts), (1, 1));
        assert_eq!(next.repeat_cold_expert_bytes, 56);
        Ok(())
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
