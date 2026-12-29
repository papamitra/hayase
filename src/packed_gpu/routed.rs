use std::{cmp::Reverse, collections::BTreeSet, ffi::c_void, io};

use serde::{Deserialize, Serialize};

use crate::gguf::Gguf;

use super::{Buffer, resident::ALIGNMENT};

#[cfg(feature = "cuda")]
mod cold;
mod eviction;
use eviction::Eviction;

// Ordered by last use, then slot and expert id.
type SlotEntry = (u64, usize, usize);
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
    /// Reserve replaceable VRAM slots for RAM-backed experts in each layer.
    pub(crate) resident_exchange_slots: Option<usize>,
    /// Initial (layer, expert) order across the whole model, hottest first.
    pub(crate) global_order: Option<&'a [(usize, usize)]>,
    #[cfg(feature = "cuda")]
    pub(crate) warm_policy: WarmPolicy,
    #[cfg(feature = "cuda")]
    pub(crate) cold_steps: Option<&'a [u8]>,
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

// Stop at the first expert that does not fit. Each layer needs a slot for
// misses, so fall back to the regular allocation if this budget is too small.
fn global_capacities(
    layouts: &[Layout],
    order: &[(usize, usize)],
    mut budget: usize,
) -> Option<Vec<usize>> {
    let mut sizes = vec![0; layouts.len()];
    for &(l, _) in order {
        let stride = layouts[l].stride;
        if stride > budget {
            break;
        }
        sizes[l] += 1;
        budget -= stride;
    }
    (!sizes.contains(&0)).then_some(sizes)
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
    #[cfg(feature = "hip")]
    loan: Option<*mut c_void>,
    start: usize,
    layout: Layout,
    slots: usize,
    by_expert: Vec<Option<(usize, Option<u64>)>>,
    free: Vec<(usize, u64)>,
    #[cfg(feature = "hip")]
    host: Vec<bool>,
    oldest: BTreeSet<SlotEntry>,
}

impl Layer {
    fn new(layout: Layout, slots: usize, start: usize) -> Self {
        Self {
            #[cfg(feature = "cuda")]
            prior: Vec::new(),
            #[cfg(feature = "cuda")]
            prior_min_routes: 0,
            #[cfg(feature = "hip")]
            loan: None,
            start,
            by_expert: vec![None; layout.experts],
            layout,
            slots,
            free: (0..slots).rev().map(|slot| (slot, 0)).collect(),
            #[cfg(feature = "hip")]
            host: Vec::new(),
            oldest: BTreeSet::new(),
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct Claim {
    #[cfg(feature = "cuda")]
    cold: Option<cold::Slot>,
    pub(super) addresses: [*mut c_void; 3],
    pub(super) sizes: [usize; 3],
    pub(super) hit: bool,
    pub(super) copy_safe: bool,
    layer: usize,
    expert: usize,
    slot: usize,
}

impl Claim {
    #[cfg(feature = "cuda")]
    pub(super) fn is_compact(self) -> bool {
        self.cold.is_some()
    }

    pub(super) fn route(self) -> (usize, usize) {
        (self.layer, self.expert)
    }
}

/// Each slot contains all three matrices of one expert. Pinned-at-startup experts
/// and the LRU share one fixed device allocation.
pub(super) struct RoutedWeights {
    #[cfg(feature = "cuda")]
    cold: Option<cold::Plan>,
    memory: Buffer,
    layers: Vec<Layer>,
    clock: u64,
    completed_clock: u64,
    preloaded: usize,
    eviction: Eviction,
    profile_placement: bool,
    pub(super) global_order: Option<Vec<(usize, usize)>>,
}

#[cfg(feature = "hip")]
impl RoutedWeights {
    // Only change ownership between MoE batches. The caller fences both
    // streams before exposing any bytes to the other use.
    pub(super) fn lend(&mut self, start: *mut c_void, bytes: usize) -> usize {
        let stride_sum: usize = self.layers.iter().map(|b| b.layout.stride).sum();
        let per_layer = bytes.checked_div(stride_sum).unwrap_or(0);
        let mut used = 0;
        for bank in &mut self.layers {
            debug_assert!(bank.loan.is_none());
            let extra = per_layer.min(bank.layout.experts - bank.slots);
            if extra == 0 || bank.slots == 0 {
                continue;
            }
            bank.loan = Some(start.wrapping_byte_add(used));
            used += bank.layout.stride * extra;
            bank.free
                .extend((bank.slots..bank.slots + extra).rev().map(|slot| (slot, 0)));
        }
        used
    }

    pub(super) fn reclaim(&mut self) {
        for bank in &mut self.layers {
            if bank.loan.take().is_none() {
                continue;
            }
            bank.free.retain(|&(slot, _)| slot < bank.slots);
            bank.oldest.retain(|&(_, slot, _)| slot < bank.slots);
            for entry in &mut bank.by_expert {
                if entry.is_some_and(|(slot, _)| slot >= bank.slots) {
                    *entry = None;
                }
            }
        }
    }
}

impl RoutedWeights {
    /// Convert the initial warm set to pinned slots. No misses or eviction
    /// are allowed once the model has committed to a fixed working set.
    pub(super) fn pin_preload(&mut self, min_per_layer: usize) -> io::Result<()> {
        if self.preloaded != self.capacity()
            || self.layers.iter().any(|layer| {
                layer.slots < min_per_layer
                    || !layer.free.is_empty()
                    || layer.by_expert.iter().flatten().count() != layer.slots
            })
        {
            return Err(io::Error::other("incomplete routed expert preload"));
        }
        for layer in &mut self.layers {
            for (_, age) in layer.by_expert.iter_mut().flatten() {
                *age = None;
            }
            layer.oldest.clear();
        }
        Ok(())
    }

    // Between batches only. Pinned slots have no age and never enter
    // oldest. Preserve the last use of each released slot for copy safety.
    pub(super) fn reset_suffix(&mut self, first: usize) {
        self.eviction.reset_suffix(first);
        for layer in self.layers.iter_mut().skip(first) {
            for &(age, slot, id) in &layer.oldest {
                layer.by_expert[id] = None;
                layer.free.push((slot, age));
            }
            layer.oldest.clear();
        }
    }

    #[cfg(feature = "hip")]
    pub(super) fn set_decode(&mut self, decoding: bool) {
        self.eviction.decoding = decoding;
    }

    pub(super) fn enable_history(&mut self) {
        self.eviction.enable_history(&self.layers);
    }

    pub(super) fn enable_recent_windows(&mut self) {
        self.eviction.enable_recent_windows(&self.layers);
    }

    pub(super) fn observe_routes(
        &mut self,
        experts: &[super::PrefillExpert<'_>],
        uses: &[super::PrefillUse],
        rows: usize,
    ) -> bool {
        self.eviction.record(experts, uses, rows)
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
        #[cfg(feature = "cuda")]
        if let Some(steps) = profile.cold_steps {
            if !profile.warm
                || profile.global_order.is_none()
                || placement.is_some()
                || counts.is_none()
            {
                return Err(io::Error::other(
                    "compact experts require a full warm preload",
                ));
            }
            cold::Plan::validate(model, names)?;
            loop {
                let plan = cold::Plan::build(&layouts, steps, budget)?;
                match Buffer::new(plan.bytes()) {
                    Ok(memory) => {
                        return Ok(Some(Self {
                            memory,
                            cold: Some(plan),
                            layers: layouts
                                .into_iter()
                                .map(|l| {
                                    let n = l.experts;
                                    Layer::new(l, n, 0)
                                })
                                .collect(),
                            clock: 0,
                            completed_clock: 0,
                            preloaded: 0,
                            eviction: Eviction::default(),
                            profile_placement: false,
                            global_order: profile.global_order.map(<[_]>::to_vec),
                        }));
                    }
                    Err(e) if e.kind() == io::ErrorKind::OutOfMemory => {
                        budget = plan.bytes().saturating_sub(512 << 20);
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        let planned = placement
            .map(|placement| placement_bytes(&layouts, placement).map(|bytes| (placement, bytes)))
            .transpose()?;
        let largest_slot = layouts
            .iter()
            .map(|layout| layout.stride)
            .max()
            .unwrap_or(0);
        let (memory, sizes, applied, global) = loop {
            let global = profile
                .global_order
                .and_then(|order| global_capacities(&layouts, order, budget));
            let use_global = global.is_some();
            let mut sizes = global.unwrap_or_else(|| capacities(&layouts, counts, budget));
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
                Ok(buffer) => {
                    break (
                        buffer,
                        sizes,
                        applied.map(|(placement, _)| placement),
                        use_global,
                    );
                }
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
                Layer::new(layout, slots, offset)
            })
            .collect();
        let cache = Self {
            #[cfg(feature = "cuda")]
            cold: None,
            memory,
            layers,
            clock: 0,
            completed_clock: 0,
            preloaded: 0,
            eviction: Eviction::default(),
            profile_placement: applied.is_some(),
            global_order: if global {
                profile.global_order.map(<[_]>::to_vec)
            } else {
                None
            },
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
            let mut experts = if let Some(exchange) = profile.resident_exchange_slots {
                let slots = self.layers[i].slots;
                if exchange == 0 || slots == 0 || placement.is_some() {
                    return Err(io::Error::other(
                        "full residency needs replaceable slots and no explicit placement",
                    ));
                }
                let counts = counts.ok_or_else(|| io::Error::other("missing residency ranking"))?;
                let mut ids = ranked_experts(&counts[i]);
                ids.truncate(slots.saturating_sub(exchange));
                ids
            } else if let Some(placement) = placement {
                placement[i].pinned_experts.clone()
            } else {
                let fixed = if self.global_order.is_some() {
                    0
                } else {
                    profile.default_fixed_slots(self.layers[i].slots)
                };
                let mut experts = counts
                    .filter(|_| fixed > 0)
                    .map_or_else(Vec::new, |counts| ranked_experts(&counts[i]));
                experts.truncate(fixed);
                experts
            };
            let fixed = experts.len();
            if unranked {
                experts.extend(0..self.layers[i].layout.experts);
            } else if profile.resident_exchange_slots.is_none()
                && (profile.warm || self.global_order.is_some())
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

    #[cfg(feature = "cuda")]
    pub(super) fn partial_counts(&self) -> [usize; 2] {
        self.cold.as_ref().map_or([0; 2], |p| p.counts)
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

    pub(super) fn storage_kind(&self, layer: usize, expert: usize) -> super::ExpertStorage {
        if !self.is_resident(layer, expert) {
            return super::ExpertStorage::Missing;
        }
        #[cfg(feature = "cuda")]
        if self
            .cold
            .as_ref()
            .is_some_and(|p| p.is_compact(layer, expert))
        {
            return super::ExpertStorage::Compact;
        }
        super::ExpertStorage::Full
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
            let victim @ (age, slot, evicted) = self.eviction.victim(layer, bank)?;
            // A batch must yield before overwriting a slot it still uses.
            if pending.iter().flatten().any(|claim| claim.slot == slot) {
                return None;
            }
            bank.oldest.remove(&victim);
            bank.by_expert[evicted] = None;
            (slot, false, age)
        };
        let base = self.memory.at(bank.start + slot * bank.layout.stride);
        #[cfg(feature = "hip")]
        let base = if slot < bank.slots {
            base
        } else {
            bank.loan
                .expect("borrowed slot must have a backing buffer")
                .wrapping_byte_add((slot - bank.slots) * bank.layout.stride)
        };
        let addresses = bank.layout.offsets.map(|part| base.wrapping_byte_add(part));
        #[cfg(feature = "cuda")]
        let (addresses, cold) = self.cold.as_ref().map_or((addresses, None), |plan| {
            plan.storage(&self.memory, layer, expert)
        });
        Some(Claim {
            #[cfg(feature = "cuda")]
            cold,
            addresses,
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
    fn warm_priority_is_relative_to_the_replaceable_experts() {
        assert!(warm_prior(&[0, 0], 0).is_empty());
        assert_eq!(warm_prior(&[0, 1, 2, 3, 8], 3), [1, 3, 5, 7, 7]);
        let unit = u32::MAX / 3;
        assert_eq!(
            warm_prior(&[0, unit, unit * 2, u32::MAX], u32::MAX),
            [1, 3, 5, 7]
        );
    }

    #[test]
    fn global_vram_uses_a_prefix_and_falls_back_if_a_layer_is_empty() {
        let layouts = [4, 8].map(|stride| Layout {
            stride,
            sizes: [1; 3],
            offsets: [0, 1, 2],
            experts: 3,
        });
        let order = [(1, 2), (0, 0), (1, 1), (0, 2), (0, 1), (1, 0)];
        assert_eq!(global_capacities(&layouts, &order, 16), Some(vec![1, 1]));
        assert_eq!(global_capacities(&layouts, &order, 20), Some(vec![1, 2]));
        assert_eq!(global_capacities(&layouts, &order, 11), None);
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
    fn suffix_reset_keeps_pins_and_copy_fences() -> io::Result<()> {
        let mut cache = RoutedWeights {
            #[cfg(feature = "cuda")]
            cold: None,
            memory: Buffer::new(4 * 3 * ALIGNMENT)?,
            layers: (0..2)
                .map(|i| {
                    Layer::new(
                        Layout {
                            offsets: [0, ALIGNMENT, 2 * ALIGNMENT],
                            sizes: [ALIGNMENT; 3],
                            stride: 3 * ALIGNMENT,
                            experts: 3,
                        },
                        2,
                        i * 6 * ALIGNMENT,
                    )
                })
                .collect(),
            clock: 0,
            completed_clock: 0,
            preloaded: 0,
            eviction: Eviction::default(),
            profile_placement: false,
            global_order: None,
        };
        let lower = cache.claim(0, 0).unwrap();
        cache.complete(lower, true);
        let pin = cache.claim(1, 1).unwrap();
        cache.layers[1].by_expert[1] = Some((pin.slot, None));
        let old = cache.claim(1, 2).unwrap();
        cache.complete(old, true);
        cache.reset_suffix(1);
        cache.reset_suffix(1);
        assert!(cache.is_resident(0, 0));
        assert!(cache.is_resident(1, 1));
        assert!(!cache.is_resident(1, 2));
        assert_eq!(cache.layers[1].free.len(), 1);
        let replacement = cache.claim(1, 0).unwrap();
        assert_eq!(old.addresses, replacement.addresses);
        assert!(!replacement.copy_safe);
        cache.complete(replacement, true);
        cache.compute_completed();
        cache.reset_suffix(1);
        assert!(cache.claim(1, 2).unwrap().copy_safe);
        Ok(())
    }

    fn two_slots() -> io::Result<RoutedWeights> {
        Ok(RoutedWeights {
            #[cfg(feature = "cuda")]
            cold: None,
            memory: Buffer::new(2 * 3 * ALIGNMENT)?,
            layers: vec![Layer::new(
                Layout {
                    offsets: [0, ALIGNMENT, 2 * ALIGNMENT],
                    sizes: [ALIGNMENT; 3],
                    stride: 3 * ALIGNMENT,
                    experts: 3,
                },
                2,
                0,
            )],
            clock: 0,
            completed_clock: 0,
            preloaded: 0,
            eviction: Eviction::default(),
            profile_placement: false,
            global_order: None,
        })
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn pinned_preload_cannot_be_evicted_or_reset() -> io::Result<()> {
        let mut cache = two_slots()?;
        assert!(cache.pin_preload(1).is_err());
        for id in [0, 2] {
            let claim = cache.claim(0, id).unwrap();
            cache.complete(claim, true);
            cache.preloaded += 1;
        }
        assert!(cache.pin_preload(3).is_err());
        cache.pin_preload(2)?;
        assert_eq!(cache.claimable_slots(0), 0);
        cache.reset_suffix(0);
        assert!(cache.claim(0, 0).unwrap().hit);
        assert!(cache.claim(0, 2).unwrap().hit);
        assert!(cache.claim(0, 1).is_none());
        Ok(())
    }

    #[test]
    #[ignore = "requires the configured GPU"]
    fn expert_batch_yields_before_reusing_its_own_slot() -> io::Result<()> {
        let mut cache = two_slots()?;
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
            #[cfg(feature = "cuda")]
            cold: None,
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
}
