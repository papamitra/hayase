use std::{cmp::Reverse, collections::BTreeSet, ffi::c_void, io};

use serde::{Deserialize, Serialize};

use crate::gguf::Gguf;

use super::{Buffer, check, ds_gpu_upload, resident::ALIGNMENT};

const RECENT_WINDOWS: u64 = u8::BITS as u64;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ExpertLayerPlacement {
    pub(crate) slots: usize,
    pub(crate) pinned_experts: Vec<usize>,
}

#[derive(Clone, Copy, Default)]
pub(crate) struct RoutedCacheProfile<'a> {
    pub(crate) counts: Option<&'a [Vec<u32>]>,
    pub(crate) placement: Option<&'a [ExpertLayerPlacement]>,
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

struct Layer {
    start: usize,
    layout: Layout,
    slots: usize,
    by_expert: Vec<Option<(usize, Option<u64>)>>,
    free: Vec<(usize, u64)>,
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
    uses: Vec<ExpertUse>,
}

impl LayerWindows {
    fn record(&mut self, first: usize, remaining: impl Iterator<Item = usize>) {
        self.current += 1;
        for expert in std::iter::once(first).chain(remaining) {
            let usage = &mut self.uses[expert];
            *usage = ExpertUse {
                window: self.current,
                mask: usage.recent(self.current) | 1,
            };
        }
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

#[cfg(feature = "hip")]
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
    windows: Option<Vec<LayerWindows>>,
    profile_placement: bool,
}

impl RoutedWeights {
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
        let RoutedCacheProfile { counts, placement } = profile;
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
                    start: offset,
                    by_expert: vec![None; layout.experts],
                    layout,
                    slots,
                    free: (0..slots).rev().map(|slot| (slot, 0)).collect(),
                    oldest: BTreeSet::new(),
                }
            })
            .collect();
        let mut cache = Self {
            memory,
            layers,
            clock: 0,
            completed_clock: 0,
            preloaded: 0,
            windows: None,
            profile_placement: applied.is_some(),
        };
        if counts.is_some() || applied.is_some() {
            cache.preload(model, names, counts, applied)?;
        }
        Ok(Some(cache))
    }

    fn preload(
        &mut self,
        model: &Gguf,
        names: &[[&str; 3]],
        counts: Option<&[Vec<u32>]>,
        placement: Option<&[ExpertLayerPlacement]>,
    ) -> io::Result<()> {
        let mut staging = Vec::new();
        for (i, names) in names.iter().enumerate() {
            let experts = if let Some(placement) = placement {
                placement[i].pinned_experts.clone()
            } else {
                let mut experts = counts.map_or_else(Vec::new, |counts| ranked_experts(&counts[i]));
                experts.truncate(self.layers[i].slots / 2);
                experts
            };
            for expert in experts {
                let claim = self
                    .claim(i, expert)
                    .expect("preload has a free reserved slot");
                for (matrix, &name) in names.iter().enumerate() {
                    let bytes = self.layers[i].layout.sizes[matrix];
                    let rows = model.tensor(name)?.dimensions[1];
                    staging.resize(bytes, 0);
                    model.read_rows(name, expert as u64 * rows, &mut staging)?;
                    check("preload expert weights", unsafe {
                        ds_gpu_upload(claim.addresses[matrix], staging.as_ptr().cast(), bytes)
                    })?;
                }
                self.layers[i].by_expert[expert] = Some((claim.slot, None));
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

    pub(super) fn max_expert_bytes(&self) -> usize {
        self.layers
            .iter()
            .filter(|layer| layer.slots > 0)
            .map(|layer| layer.layout.sizes.iter().sum())
            .max()
            .unwrap_or(0)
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
            let victim @ (age, slot, evicted) = match &self.windows {
                Some(windows) => windows[layer].victim(&bank.oldest),
                None => bank.oldest.first().copied(),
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
                oldest: BTreeSet::new(),
            }],
            clock: 0,
            completed_clock: 0,
            preloaded: 0,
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
    fn evicts_least_used_expert_and_expires_old_windows() {
        let mut windows = LayerWindows {
            current: 0,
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
