use std::io;

use crate::packed_gpu::{ActivationRow, ExpertInputs, PrefillExpert, PrefillUse, SharedExpertEdit};

use super::{
    CONTEXT, CompressionPending, DIM, DeepSeek41, EXPERTS, ExpertMode, LAYERS, LayerExperts, Mix,
    NORM_EPS, Output, OutputHeadInput, RouterChoice, TOP_EXPERTS, TokenState, VOCAB, block,
    ranked_router_choices,
};

pub(super) const LOOKAHEAD_MIN: usize = if cfg!(feature = "cuda") { 512 } else { 2048 };
// PDScope-inspired prefetch, with predicted reads kept outside the cache.
// https://arxiv.org/abs/2610.39216
pub(super) struct Lookahead(Vec<Vec<f32>>);
impl Lookahead {
    fn new(counts: &[Vec<u32>]) -> Self {
        Self(
            counts
                .iter()
                .map(|row| {
                    let total = row.iter().map(|&n| u64::from(n)).sum::<u64>().max(1);
                    row.iter()
                        .map(|&n| n as f32 * TOP_EXPERTS as f32 / total as f32)
                        .collect()
                })
                .collect(),
        )
    }
    fn predict(&self, layer: usize, id: usize, n: usize) -> bool {
        self.0[layer][id] * n as f32 >= 2.
    }
    fn observe(&mut self, layer: usize, rows: usize, uses: impl Iterator<Item = (usize, usize)>) {
        let freq = &mut self.0[layer];
        for v in freq.iter_mut() {
            *v *= 0.25;
        }
        for (id, n) in uses {
            freq[id] += 0.75 * n as f32 / rows as f32;
        }
    }
}
#[test]
fn prompt_prediction_ages_unseen_routes() {
    let mut state = Lookahead::new(&[vec![100, 0]]);
    assert!(state.predict(0, 0, 2048));
    assert!(!state.predict(0, 1, 2048));
    for _ in 0..8 {
        state.observe(0, 2048, [(1, 8)].into_iter());
    }
    assert!(!state.predict(0, 0, 2048));
    assert!(state.predict(0, 1, 2048));
}
#[derive(Default)]
pub(super) struct VerifyTimes {
    samples: [u128; 6],
    n: usize,
}
impl VerifyTimes {
    fn batch(&self) -> bool {
        if self.n < 6 {
            return self.n % 2 == 1;
        }
        let median = |mut v: [u128; 3]| {
            v.sort_unstable();
            v[1]
        };
        let s = &self.samples;
        median([s[1], s[3], s[5]]) < median([s[0], s[2], s[4]])
    }
    fn record(&mut self, ns: u128) {
        if self.n < 6 {
            self.samples[self.n] = ns;
            self.n += 1;
        }
    }
}
#[test]
fn verify_medians_ignore_outliers() {
    let mut v = VerifyTimes::default();
    for (i, t) in [10, 9, 10, 7, 11, 100].into_iter().enumerate() {
        assert_eq!(v.batch(), i % 2 == 1);
        v.record(t);
    }
    assert!(v.batch());
}
pub(super) type CompressionJournal = [Vec<CompressionPending>; LAYERS];

pub(super) fn expert_plan(
    names: &LayerExperts,
    mut entries: Vec<(usize, PrefillUse)>,
) -> (Vec<PrefillUse>, Vec<PrefillExpert<'_>>) {
    // Routes arrive in token order. Count long batches by expert so a
    // stable scatter preserves the original ordering within each group.
    if entries.len() >= 128 {
        return group_prompt_routes(names, entries);
    }
    entries.sort_unstable_by_key(|(key, usage)| (*key, usage.token));
    let mut uses = Vec::with_capacity(entries.len());
    let mut experts = Vec::new();
    for group in entries.chunk_by(|a, b| a.0 == b.0) {
        let start = uses.len();
        uses.extend(group.iter().map(|&(_, usage)| usage));
        experts.push(PrefillExpert {
            expert: names.expert(group[0].0.checked_sub(1), 1.0),
            uses: start..uses.len(),
        });
    }
    (uses, experts)
}

fn group_prompt_routes(
    names: &LayerExperts,
    entries: Vec<(usize, PrefillUse)>,
) -> (Vec<PrefillUse>, Vec<PrefillExpert<'_>>) {
    debug_assert!(entries.is_sorted_by_key(|(_, usage)| usage.token));
    let mut offsets = [0usize; EXPERTS + 1];
    for &(key, _) in &entries {
        offsets[key] += 1;
    }
    let experts = prompt_ranges(names, &mut offsets);
    let mut uses = vec![entries[0].1; entries.len()];
    for (key, usage) in entries {
        uses[offsets[key]] = usage;
        offsets[key] += 1;
    }
    (uses, experts)
}

// Replace counts with insertion offsets in ascending expert order.
fn prompt_ranges<'a>(
    names: &'a LayerExperts,
    offsets: &mut [usize; EXPERTS + 1],
) -> Vec<PrefillExpert<'a>> {
    let mut experts = Vec::with_capacity(EXPERTS + 1);
    let mut start = 0;
    for (key, count) in offsets.iter_mut().enumerate() {
        if *count == 0 {
            continue;
        }
        let end = start + *count;
        experts.push(PrefillExpert {
            expert: names.expert(key.checked_sub(1), 1.0),
            uses: start..end,
        });
        *count = start;
        start = end;
    }
    experts
}

// The GPU counts every unpruned route. Scatter directly into expert ranges
// in token order and keep the same slot numbers and host FP32 normalization.
fn prompt_plan<'a>(
    names: &'a LayerExperts,
    choices: &[[RouterChoice; TOP_EXPERTS]],
    counts: [usize; EXPERTS],
) -> io::Result<(Vec<PrefillUse>, Vec<PrefillExpert<'a>>)> {
    let rows = choices.len();
    let stride = TOP_EXPERTS + 1;
    if counts.iter().sum::<usize>() != rows * TOP_EXPERTS {
        return Err(io::Error::other("invalid prompt route count"));
    }
    let mut offsets = [rows; EXPERTS + 1];
    offsets[1..].copy_from_slice(&counts);
    let experts = prompt_ranges(names, &mut offsets);
    let mut uses = vec![
        PrefillUse {
            token: 0,
            slot: 0,
            scale: 1.
        };
        rows * stride
    ];
    for (row, &picks) in choices.iter().enumerate() {
        let token = row as u32;
        let slot = (row * stride) as u32;
        uses[row] = PrefillUse {
            token,
            slot,
            scale: 1.,
        };
        for (rank, (id, scale)) in DeepSeek41::weighted_routes(picks)?.into_iter().enumerate() {
            uses[offsets[id + 1]] = PrefillUse {
                token,
                slot: slot + rank as u32 + 1,
                scale,
            };
            offsets[id + 1] += 1;
        }
    }
    Ok((uses, experts))
}

// Select by actual contribution, retaining router order and the original
// weights. A uniform limit allows compact GPU slots without padding.
fn keep_strongest(routes: &mut [(usize, f32); TOP_EXPERTS], keep: usize) {
    for end in (keep + 1..=TOP_EXPERTS).rev() {
        let weakest = (0..end)
            .rev()
            .min_by(|&a, &b| routes[a].1.total_cmp(&routes[b].1))
            .unwrap();
        routes.copy_within(weakest + 1..end, weakest);
    }
}

// After the regular filters, a single remaining disk use costs a whole
// read. Do not drop a repeated use, a rank-one route or any cached expert.
// The router scales sum to 1.5 per row before filtering, excluding shared.
fn prune_lone_ssd(entries: &mut Vec<(usize, PrefillUse)>, cached: impl Fn(usize) -> bool) {
    const MAX_SCALE: f32 = 325.0 * 0.001;
    const MIN_RETAINED: f32 = 950.0 * 0.001;
    let mut candidate = None;
    for (i, &(key, u)) in entries.iter().enumerate() {
        if key == 0 || cached(key - 1) {
            continue;
        }
        if candidate.is_some()
            || u.slot as usize % (TOP_EXPERTS + 1) <= 1
            || !u.scale.is_finite()
            || u.scale > MAX_SCALE
        {
            return;
        }
        candidate = Some((i, u));
    }
    if let Some((i, u)) = candidate {
        let sum: f32 = entries
            .iter()
            .filter(|(key, other)| *key != 0 && other.token == u.token)
            .map(|(_, other)| other.scale)
            .sum();
        if sum.is_finite() && sum - u.scale >= MIN_RETAINED {
            entries.remove(i);
        }
    }
}

fn prune_mapped(
    entries: &mut Vec<(usize, PrefillUse)>,
    skip_from: usize,
    cold: &[bool; EXPERTS],
    cached: impl Fn(usize) -> bool,
) {
    // Slot zero is shared. The other slots still have their one-based router rank.
    entries.retain(|&(key, u)| {
        let rank = u.slot as usize % (TOP_EXPERTS + 1);
        key == 0 || rank < skip_from || !cold[key - 1] || cached(key - 1)
    });
}

// Decide per token, before grouping: an expert shared by two verification
// rows may have very different weights in each. Preserve the original slots
// and scales so no probability mass is redistributed to surviving experts.
fn append_routes(
    entries: &mut Vec<(usize, PrefillUse)>,
    token: usize,
    selected: &[(usize, f32)],
    share: f32,
    cached: impl Fn(usize) -> bool,
) {
    let first_slot = token * (selected.len() + 1);
    entries.push((
        0,
        PrefillUse {
            token: token as u32,
            slot: first_slot as u32,
            scale: 1.0,
        },
    ));
    let cutoff = if share > 0.0 {
        selected.iter().map(|&(_, scale)| scale).sum::<f32>() * share
    } else {
        0.0
    };
    for (rank, &(id, scale)) in selected.iter().enumerate() {
        if scale < cutoff && !cached(id) {
            continue;
        }
        entries.push((
            id + 1,
            PrefillUse {
                token: token as u32,
                slot: (first_slot + rank + 1) as u32,
                scale,
            },
        ));
    }
}

// Apply the cap after residency filtering. Preserve sparse reduction slots,
// the original scales, and the shared expert at the start of each row.
fn cap_ranked_routes(entries: &mut Vec<(usize, PrefillUse)>, limit: usize) {
    let mut end = entries.len();
    while end > 0 {
        let start = entries[..end]
            .iter()
            .rposition(|(key, _)| *key == 0)
            .expect("shared expert");
        while end - start > limit + 1 {
            let weakest = (start + 1..end)
                .min_by(|&a, &b| entries[a].1.scale.total_cmp(&entries[b].1.scale))
                .unwrap();
            entries.remove(weakest);
            end -= 1;
        }
        end = start;
    }
}

// Key 0 is the shared expert. Keep slots (including gaps) and scales
// exactly as selected so the GPU reduces in the same order.
fn keep_resident(entries: &mut Vec<(usize, PrefillUse)>, resident: impl Fn(usize) -> bool) {
    entries.retain(|&(key, _)| key == 0 || resident(key - 1));
}

// Router output is ordered by the bias-adjusted score, not by scale.
// In a verification window use the best rank across all rows, then apply
// the optional SSD cutoff per row. Keep original slots and weights, including gaps.
fn prune_ranked_tail(
    entries: &mut Vec<(usize, PrefillUse)>,
    disk_keep: usize,
    host_keep: usize,
    coverage_pct: u32,
    resident: impl Fn(usize) -> bool,
    cached: impl Fn(usize) -> bool,
) {
    let mut best = [usize::MAX; EXPERTS + 1];
    for &(key, usage) in entries.iter() {
        best[key] = best[key].min(usage.slot as usize % (TOP_EXPERTS + 1));
    }
    let local = |key: usize| {
        if host_keep > 0 && best[key] > host_keep {
            resident(key - 1)
        } else {
            cached(key - 1)
        }
    };
    if coverage_pct == 0 {
        entries.retain(|&(key, _)| key == 0 || best[key] <= disk_keep || local(key));
        return;
    }
    // Called only on complete Q8 routes before grouping. The shared
    // expert contributes to neither side of the routed weight ratio.
    let mut mass = vec![(0f32, 0f32); entries.len() / (TOP_EXPERTS + 1)];
    for &(key, u) in entries.iter() {
        if key == 0 {
            continue;
        }
        let (total, available) = &mut mass[u.token as usize];
        *total += u.scale;
        if local(key) {
            *available += u.scale;
        }
    }
    entries.retain(|&(key, u)| {
        if key == 0 || local(key) {
            return true;
        }
        let (total, available) = mass[u.token as usize];
        best[key] <= disk_keep
            && (available <= 0. || available < total * coverage_pct as f32 / 100.)
    });
}

#[derive(Clone, Copy)]
pub(super) struct DiskTail {
    keep: usize,
    cutoff: f32,
}

// Reduction slots are compacted after selection and no longer encode router
// rank. Record the read decision per expert before grouping the selected rows.
struct DiskBatch {
    policy: DiskTail,
    protected: [bool; EXPERTS],
}

impl DiskBatch {
    fn new(policy: DiskTail) -> Self {
        Self {
            policy,
            protected: [false; EXPERTS],
        }
    }

    fn select(&mut self, routes: &mut [(usize, f32); TOP_EXPERTS], limit: usize) {
        let original = *routes;
        keep_strongest(routes, limit);
        for (rank, &(id, scale)) in original.iter().enumerate() {
            if (rank < self.policy.keep || scale >= self.policy.cutoff)
                && (limit == TOP_EXPERTS || routes[..limit].iter().any(|r| r.0 == id))
            {
                self.protected[id] = true;
            }
        }
    }

    // A single protected use pays for the entire read, including lower
    // ranks in other rows. A discarded route cannot protect another row.
    fn prune(
        &self,
        experts: &mut Vec<PrefillExpert<'_>>,
        cached: impl Fn((usize, usize)) -> bool,
    ) -> u64 {
        let mut skipped = 0;
        experts.retain(|group| {
            let Some(route) = group.expert.routed else {
                return true;
            };
            if self.protected[route.1] || cached(route) {
                return true;
            }
            skipped += group.uses.len() as u64;
            false
        });
        skipped
    }
}

// Each entry in the expert plan writes a distinct slot in the reduction buffer.
// Never prune a weight read shared by multiple tokens, or a cached expert.
fn prune_cold(
    uses: &[PrefillUse],
    experts: &mut Vec<PrefillExpert<'_>>,
    tokens: usize,
    max_share: f32,
    cached: impl Fn((usize, usize)) -> bool,
) -> usize {
    let mut candidates = vec![(0.0f32, f32::INFINITY, usize::MAX); tokens];
    for group in experts.iter() {
        let Some(route) = group.expert.routed else {
            continue;
        };
        let single = group.uses.len() == 1 && !cached(route);
        for usage in &uses[group.uses.clone()] {
            let (total, smallest, index) = &mut candidates[usage.token as usize];
            *total += usage.scale;
            if single && usage.scale < *smallest {
                *smallest = usage.scale;
                *index = group.uses.start;
            }
        }
    }
    let before = experts.len();
    experts.retain(|group| {
        let (total, scale, index) = candidates[uses[group.uses.start].token as usize];
        !(index == group.uses.start && total > 0.0 && scale <= total * max_share)
    });
    before - experts.len()
}

pub struct VerifiedDraft {
    /// Confirmed candidates followed by the target's next token (possibly EOS).
    pub tokens: Vec<u32>,
    pub accepted: usize,
}

impl DeepSeek41<'_> {
    pub(super) fn set_disk_tail(&mut self, keep: usize, share: f32) -> io::Result<()> {
        if !(1..=TOP_EXPERTS).contains(&keep) || !(0.0..=1.0).contains(&share) {
            return Err(io::Error::other("invalid disk expert rank or share"));
        }
        if keep == TOP_EXPERTS || share == 0.0 {
            self.disk_tail = None;
            return Ok(());
        }
        if self.expert_mode != ExpertMode::Q8
            || self.max_cold_share > 0.0
            || self.gpu.routed_cache_bytes() == 0
        {
            return Err(io::Error::other(
                "disk tail pruning requires cached Q8 experts without --max-cold-share",
            ));
        }
        self.disk_tail = Some(DiskTail {
            keep,
            cutoff: share * super::ROUTE_SCALE,
        });
        Ok(())
    }

    /// Reserve work buffers for up to `chunk` prompt tokens at a time.
    pub fn with_prefill_chunk(self, chunk: usize) -> io::Result<Self> {
        if !crate::models::config::valid_prefill_chunk(chunk) || !self.history.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "select a prefill chunk of 1..=128, 256, 512, 1024, 2048, 4096, 8192 or 16384 before processing tokens",
            ));
        }
        self.reserve_prompt_rows(chunk)
    }

    pub(super) fn reserve_prompt_rows(mut self, chunk: usize) -> io::Result<Self> {
        if chunk > CONTEXT {
            self.gpu.reserve_router_window(CONTEXT)?;
        }
        if let Some(index) = self.index.as_mut() {
            index.reserve_queries(chunk, self.context)?;
        }
        self.gpu
            .reserve_prefill(chunk, DIM, self.expert_mode != ExpertMode::Fp32)?;
        Ok(self)
    }

    /// Quantize activations for the supported packed expert projections.
    pub fn with_q8_experts(mut self) -> io::Result<Self> {
        if !self.history.is_empty() {
            return Err(io::Error::other(
                "reserve Q8 experts before processing tokens",
            ));
        }
        self.gpu.reserve_expert_q8(DIM)?;
        self.expert_mode = ExpertMode::Q8;
        Ok(self)
    }

    pub(super) fn prefill_capacity(&self) -> usize {
        self.gpu.prefill_capacity().max(1)
    }

    /// Append prompt tokens and return logits for the last position.
    pub fn prefill(&mut self, tokens: &[u32]) -> io::Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "empty prefill input",
            ));
        }
        self.validate_tokens(tokens)?;
        #[cfg(feature = "hip")]
        self.gpu.set_route_decode(false);
        let mut output = None;
        let mut chunks = tokens.chunks(self.prefill_capacity()).peekable();
        while let Some(chunk) = chunks.next() {
            output = self.prefill_chunk(chunk, chunks.peek().is_none())?;
        }
        #[cfg(feature = "hip")]
        self.gpu.set_route_decode(true);
        output.ok_or_else(|| io::Error::other("missing prefill logits"))
    }

    fn ordered_batch(&self, rows: usize) -> bool {
        rows >= 32
            && self.prefill_capacity() > CONTEXT
            && self.gpu.supports_ordered_mix(rows)
            && (0..LAYERS).all(|l| {
                self.gpu
                    .supports_projection_batch(l, super::residual::ORDERED_ROWS)
            })
    }

    pub(super) fn rebuilds_upper(&self, rows: usize) -> bool {
        super::residual::resets_upper(rows)
            && !self.gpu_residual_prefill
            && self.routing_counts.is_none()
            && self.trims_upper()
            && self.ordered_batch(rows)
    }

    // The caller guarantees another wide batch before any upper state is needed.
    pub(super) fn prefill_interior(&mut self, tokens: &[u32], next: usize) -> io::Result<bool> {
        if !self.rebuilds_upper(next) || !self.ordered_batch(tokens.len()) {
            return Ok(false);
        }
        self.validate_tokens(tokens)?;
        let start = self.history.len();
        self.history.extend_from_slice(tokens);
        #[cfg(feature = "hip")]
        self.warm_engram(start, |model| model.ordered_prefill(start, tokens, true))?;
        #[cfg(not(feature = "hip"))]
        self.ordered_prefill(start, tokens, true)?;
        Ok(true)
    }

    pub(super) fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        logits: bool,
    ) -> io::Result<Option<Vec<f32>>> {
        if let [token] = tokens {
            return self.forward(*token, logits);
        }
        if self.gpu_residual_prefill {
            self.run_residual_window(tokens, None)?;
            return if logits {
                self.token_logits(OutputHeadInput::Residual(tokens.len() - 1))
                    .map(Some)
            } else {
                Ok(None)
            };
        }
        let states = self.run_prefill_chunk(tokens, None)?;
        if logits {
            self.token_logits(OutputHeadInput::Streams(
                states.last().expect("validated prefill chunk"),
            ))
            .map(Some)
        } else {
            Ok(None)
        }
    }

    pub(super) fn prefill_chunk_pick(&mut self, tokens: &[u32]) -> io::Result<u32> {
        if let [token] = tokens {
            return self.forward_pick(*token);
        }
        if self.gpu_residual_prefill {
            self.run_residual_window(tokens, None)?;
            return self.pick_token(OutputHeadInput::Residual(tokens.len() - 1));
        }
        let states = self.run_prefill_chunk(tokens, None)?;
        self.pick_token(OutputHeadInput::Streams(
            states.last().expect("validated prefill chunk"),
        ))
    }

    /// Check candidate continuation tokens with the same greedy target used by forward.
    /// Candidates must exclude EOS. On success, the last returned token is still pending.
    pub fn verify_greedy(&mut self, token: u32, candidates: &[u32]) -> io::Result<VerifiedDraft> {
        if self.gpu.sampling() {
            return Err(io::Error::other("greedy verification during sampling"));
        }
        self.verify_target(token, candidates, false)
    }

    pub(super) fn verify_target(
        &mut self,
        token: u32,
        candidates: &[u32],
        from_dspark: bool,
    ) -> io::Result<VerifiedDraft> {
        let residual = self.uses_gpu_residual();
        if candidates.is_empty()
            || candidates.len() >= self.prefill_capacity()
            || self.routing_counts.is_some()
            || (residual && candidates.len() >= self.gpu.residual_rows())
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid draft"));
        }
        let start = self.history.len();
        let mut input = Vec::with_capacity(candidates.len() + 1);
        input.push(token);
        input.extend_from_slice(candidates);
        let mut pending = std::array::from_fn(|layer| {
            if self.ratios[layer] == 2 && self.sources[layer] == layer {
                vec![self.attention[layer].pending.clone()]
            } else {
                Vec::new()
            }
        });
        let width = input.len();
        let tune = self.auto_verify
            && residual
            && width < self.verify_times.len()
            && (0..LAYERS).all(|l| self.supports_verification_batch(l, width));
        // Copy proposals must keep the ordinary verification policy.
        let saved = if from_dspark {
            None
        } else {
            self.dspark_cold_experts.take()
        };
        let original = self.fast_verify;
        let timer = if tune {
            self.fast_verify = self.verify_times[width].batch();
            Some(std::time::Instant::now())
        } else {
            None
        };
        let result = (|| {
            let states = if residual {
                self.run_residual_window(&input, Some(&mut pending))?;
                None
            } else {
                Some(self.run_prefill_chunk(&input, Some(&mut pending))?)
            };
            let mut tokens = Vec::with_capacity(input.len());
            let window = if residual && self.q8_output_head {
                self.dspark_output_window
            } else {
                0
            };
            let mut projected = 0..0;
            let mut picks = [0; crate::packed_gpu::MAX_OUTPUT_WINDOW];
            for i in 0..input.len() {
                let n = window.min(input.len() - i);
                if i >= projected.end && n >= 2 {
                    projected = i..i + n;
                    self.measure(
                        |profile| &mut profile.output_head_ns,
                        |model| {
                            let mut hidden = vec![0.0; DIM * n];
                            model.gpu.read_residual_output_rows(i, &mut hidden)?;
                            let weights = model.vector("output_norm.weight", DIM)?;
                            for values in hidden.chunks_exact_mut(DIM) {
                                super::apply_rms(&weights, values);
                            }
                            model.gpu.enqueue_resident_output_window(
                                model.model,
                                "output.weight",
                                &hidden,
                                DIM,
                                VOCAB,
                            )?;
                            if let Some(profile) = &mut model.profile {
                                profile.output_head_q8_1 += n as u64;
                            }
                            // Projection can be batched, but sampling must stop on
                            // the first mismatch to keep RNG and penalties in sync.
                            if model.gpu.sampling() {
                                Ok(())
                            } else {
                                model.gpu.greedy_projected_rows(VOCAB, &mut picks[..n])
                            }
                        },
                    )?;
                    self.verification_output_pairs += n / 2;
                }
                let target = if projected.contains(&i) {
                    let token = if self.gpu.sampling() {
                        self.gpu.select_output(VOCAB, i - projected.start)?
                    } else {
                        picks[i - projected.start]
                    };
                    if token as usize >= VOCAB {
                        return Err(io::Error::other("DS returned non-finite logits"));
                    }
                    token
                } else {
                    self.pick_token(match &states {
                        Some(host) => OutputHeadInput::Streams(&host[i]),
                        None => OutputHeadInput::Residual(i),
                    })?
                };
                tokens.push(target);
                if candidates.get(i) != Some(&target) {
                    return Ok(VerifiedDraft {
                        tokens,
                        accepted: i,
                    });
                }
            }
            unreachable!("the target evaluates the last candidate for a bonus token")
        })();
        let retained = result.as_ref().map_or(0, |draft| draft.tokens.len());
        if retained != input.len() {
            self.history.truncate(start + retained);
            for (layer, mut snapshots) in pending.into_iter().enumerate() {
                let state = &mut self.attention[layer];
                state.local.truncate(start + retained);
                let ratio = self.ratios[layer] as usize;
                if ratio != 0 && self.sources[layer] == layer {
                    state.compressed.truncate((start + retained) / ratio);
                    if !snapshots.is_empty() {
                        state.pending = snapshots.swap_remove(retained);
                    }
                }
            }
            // Device KV beyond this position is masked and overwritten on reuse.
        }
        self.fast_verify = original;
        if !from_dspark {
            self.dspark_cold_experts = saved;
        }
        if let Some(timer) = timer
            && result.is_ok()
        {
            self.verify_times[width].record(timer.elapsed().as_nanos());
        }
        result
    }
    fn run_prefill_chunk(
        &mut self,
        tokens: &[u32],
        mut pending: Option<&mut CompressionJournal>,
    ) -> io::Result<Vec<TokenState>> {
        if tokens.is_empty() || tokens.len() > self.prefill_capacity() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid prefill chunk length",
            ));
        }
        self.validate_tokens(tokens)?;
        let start = self.history.len();
        self.history.extend_from_slice(tokens);
        if pending.is_none() && self.ordered_batch(tokens.len()) {
            // Only verification consumes intermediate states and it always
            // supplies a compression journal.
            #[cfg(feature = "hip")]
            let last =
                self.warm_engram(start, |model| model.ordered_prefill(start, tokens, false))?;
            #[cfg(not(feature = "hip"))]
            let last = self.ordered_prefill(start, tokens, false)?;
            return Ok(vec![last.expect("complete prefill")]);
        }
        let mut states = tokens
            .iter()
            .enumerate()
            .map(|(i, &id)| self.start_token(id, start + i))
            .collect::<io::Result<Vec<_>>>()?;
        let mut inputs = Vec::with_capacity(tokens.len() * DIM);
        let mut mixes = Vec::with_capacity(tokens.len());
        for layer in 0..LAYERS {
            self.check_cancelled()?;
            #[cfg(feature = "hip")]
            let batch = pending.is_none() && self.gpu.supports_projection_batch(layer, 32);
            let mut snapshots = pending
                .as_deref_mut()
                .map(|journal| &mut journal[layer])
                .filter(|rows| !rows.is_empty());
            inputs.clear();
            mixes.clear();
            let mut first = 0;
            let mut remaining = states.as_mut_slice();
            #[cfg(feature = "hip")]
            if batch {
                let mut groups = remaining.chunks_exact_mut(32);
                for rows in &mut groups {
                    self.prepare_layer_batch(layer, start + first, rows, &mut mixes, &mut inputs)?;
                    first += rows.len();
                }
                remaining = groups.into_remainder();
            }
            #[cfg(feature = "cuda")]
            if let Some(window) = self.gpu.projection_window(layer, remaining.len(), false) {
                while remaining.len() >= 3 {
                    let n = remaining.len().min(window);
                    let (rows, rest) = remaining.split_at_mut(n);
                    for (mix, input) in self.prepare_layer_window(
                        layer,
                        start + first,
                        rows,
                        snapshots.as_deref_mut(),
                    )? {
                        mixes.push(mix);
                        inputs.extend(input);
                    }
                    first += n;
                    remaining = rest;
                }
            }
            if self.gpu.attention_pair_bytes() != 0 {
                let mut pairs = remaining.chunks_exact_mut(2);
                for pair in &mut pairs {
                    let [left, right] = pair else {
                        unreachable!("attention pair")
                    };
                    for (mix, input) in self.prepare_layer_pair(
                        layer,
                        start + first,
                        [left, right],
                        snapshots.as_deref_mut(),
                    )? {
                        mixes.push(mix);
                        inputs.extend(input);
                    }
                    first += 2;
                }
                remaining = pairs.into_remainder();
            }
            for (i, state) in remaining.iter_mut().enumerate() {
                let (mix, input) = self.prepare_layer(layer, start + first + i, state)?;
                if let Some(rows) = &mut snapshots {
                    rows.push(self.attention[layer].pending.clone());
                }
                mixes.push(mix);
                inputs.extend(input);
            }
            let updates = self.measure(
                |p| &mut p.moe_ns,
                |model| model.prefill_moe(layer, &inputs, pending.is_some()),
            )?;
            for (row, ((state, mix), update)) in states
                .iter_mut()
                .zip(&mixes)
                .zip(updates.chunks_exact(DIM))
                .enumerate()
            {
                self.finish_layer(state, mix, update);
                self.capture_dspark(layer, start + row, &state.streams);
            }
        }
        Ok(states)
    }

    #[cfg(feature = "hip")]
    fn prepare_layer_batch(
        &mut self,
        layer: usize,
        start: usize,
        rows: &mut [TokenState],
        mixes: &mut Vec<Mix>,
        inputs: &mut Vec<f32>,
    ) -> io::Result<()> {
        let mut attn = Vec::with_capacity(rows.len());
        let mut hidden = Vec::with_capacity(rows.len() * DIM);
        let mut phases = Vec::with_capacity(rows.len());
        let compressed = usize::from(self.ratios[layer] != 0);
        for (i, state) in rows.iter_mut().enumerate() {
            let (mix, input) = self.start_layer_attention(layer, start + i, state)?;
            attn.push(mix);
            hidden.extend(input);
            phases.push(state.phases[compressed].device_pairs());
        }
        let mut output = vec![0.; hidden.len()];
        self.measure(
            |p| &mut p.attention_ns,
            |model| {
                let compression = hidden
                    .chunks_exact(DIM)
                    .enumerate()
                    .map(|(i, input)| model.prepare_device_compression(layer, start + i, input))
                    .collect::<io::Result<Vec<_>>>()?;
                let steps = compression
                    .iter()
                    .zip(&phases)
                    .enumerate()
                    .map(|(i, (state, (forward, inverse)))| {
                        state.step(layer, start + i, forward, inverse)
                    })
                    .collect::<Vec<_>>();
                model
                    .gpu
                    .attend_host_batch(&steps, &hidden, &mut output, NORM_EPS)
            },
        )?;
        for ((state, mix), update) in rows.iter_mut().zip(&attn).zip(output.chunks_exact(DIM)) {
            let (mix, input) = self.finish_layer_attention(layer, state, mix, update.to_vec())?;
            mixes.push(mix);
            inputs.extend(input);
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    fn prepare_layer_window(
        &mut self,
        layer: usize,
        start: usize,
        rows: &mut [TokenState],
        mut snapshots: Option<&mut Vec<CompressionPending>>,
    ) -> io::Result<Vec<(Mix, Vec<f32>)>> {
        let mut inputs = Vec::with_capacity(rows.len() * DIM);
        let mut mixes = Vec::with_capacity(rows.len());
        let mut phases = Vec::with_capacity(rows.len());
        let compressed = usize::from(self.ratios[layer] != 0);
        for (i, state) in rows.iter_mut().enumerate() {
            let (mix, input) = self.start_layer_attention(layer, start + i, state)?;
            mixes.push(mix);
            inputs.extend(input);
            phases.push(state.phases[compressed].device_pairs());
        }
        self.measure(
            |profile| &mut profile.attention_ns,
            |model| {
                let mut compression = Vec::with_capacity(rows.len());
                for (i, input) in inputs.chunks_exact(DIM).enumerate() {
                    compression.push(model.prepare_device_compression(layer, start + i, input)?);
                    if let Some(pending) = &mut snapshots {
                        pending.push(model.attention[layer].pending.clone());
                    }
                }
                let steps = compression
                    .iter()
                    .zip(&phases)
                    .enumerate()
                    .map(|(i, (state, (forward, inverse)))| {
                        state.step(layer, start + i, forward, inverse)
                    })
                    .collect::<Vec<_>>();
                model.gpu.attend_host_window(&steps, &mut inputs, NORM_EPS)
            },
        )?;
        rows.iter_mut()
            .zip(&mixes)
            .zip(inputs.chunks_exact(DIM))
            .map(|((state, mix), update)| {
                self.finish_layer_attention(layer, state, mix, update.to_vec())
            })
            .collect()
    }

    fn prepare_layer_pair(
        &mut self,
        layer: usize,
        start: usize,
        [left, right]: [&mut TokenState; 2],
        mut snapshots: Option<&mut Vec<CompressionPending>>,
    ) -> io::Result<[(Mix, Vec<f32>); 2]> {
        let (left_mix, mut inputs) = self.start_layer_attention(layer, start, left)?;
        let (right_mix, input) = self.start_layer_attention(layer, start + 1, right)?;
        inputs.extend(input);
        let compression_flag = usize::from(self.ratios[layer] != 0);
        let (left_forward, left_inverse) = left.phases[compression_flag].device_pairs();
        let (right_forward, right_inverse) = right.phases[compression_flag].device_pairs();
        let mut output = self.measure(
            |profile| &mut profile.attention_ns,
            |model| {
                let a = model.prepare_device_compression(layer, start, &inputs[..DIM])?;
                if let Some(rows) = &mut snapshots {
                    rows.push(model.attention[layer].pending.clone());
                }
                let b = model.prepare_device_compression(layer, start + 1, &inputs[DIM..])?;
                if let Some(rows) = &mut snapshots {
                    rows.push(model.attention[layer].pending.clone());
                }
                let steps = [
                    a.step(layer, start, &left_forward, &left_inverse),
                    b.step(layer, start + 1, &right_forward, &right_inverse),
                ];
                let mut output = vec![0.0; DIM * 2];
                model
                    .gpu
                    .attend_pair_on_device(steps, &inputs, &mut output, NORM_EPS)?;
                Ok::<_, io::Error>(output)
            },
        )?;
        let right_output = output.split_off(DIM);
        Ok([
            self.finish_layer_attention(layer, left, &left_mix, output)?,
            self.finish_layer_attention(layer, right, &right_mix, right_output)?,
        ])
    }

    pub(super) fn prefill_moe(
        &mut self,
        layer: usize,
        inputs: &[f32],
        verification: bool,
    ) -> io::Result<Vec<f32>> {
        let rows = inputs.len() / DIM;
        let prepared = if rows >= 8
            && (cfg!(feature = "cuda") || self.prefill_capacity() > CONTEXT)
            && self.gpu.has_gpu_router()
        {
            self.measure(
                |p| &mut p.router_ns,
                |engine| engine.route_batch(layer, rows, Some(inputs)),
            )?
        } else {
            None
        };
        let route = |engine: &mut Self, token| match &prepared {
            Some(routes) => Ok(routes[token]),
            None => engine.route(
                layer,
                ActivationRow::Host(&inputs[token * DIM..(token + 1) * DIM]),
            ),
        };
        self.run_prefill_moe(layer, rows, verification, route, |engine, uses, experts| {
            // Even with host residuals, the shared contributions are still
            // on the device. Reuse the ordered residual projection if loaded.
            let host_edit;
            let edit_shared = match &engine.ablation {
                Some(edit)
                    if cfg!(feature = "cuda")
                        && rows > 1
                        && engine.gpu.residual_directions_bytes() != 0 =>
                {
                    Some(SharedExpertEdit::Device(
                        edit.strength(layer, Output::SharedExpert),
                    ))
                }
                Some(edit) => {
                    host_edit =
                        |output: &mut [f32]| edit.project(layer, Output::SharedExpert, output);
                    Some(SharedExpertEdit::Host(&host_edit))
                }
                None => None,
            };
            let inputs = if prepared.is_some() {
                ExpertInputs::PrefillRouted(rows)
            } else if inputs.len() == DIM {
                ExpertInputs::Routed(1)
            } else {
                ExpertInputs::Host(inputs)
            };
            engine
                .gpu
                .sum_prefill_experts(engine.model, inputs, uses, experts, edit_shared, None)
        })
    }

    pub(super) fn enable_lookahead(&mut self, counts: Option<&[Vec<u32>]>) -> io::Result<()> {
        self.lookahead = Some(Lookahead::new(counts.ok_or_else(|| {
            io::Error::other("layer lookahead requires an expert profile")
        })?));
        Ok(())
    }
    // Launch reads before this layer's attention. No GPU cache claims until
    // the router confirms the demand. Submission follows expert_plan order.
    pub(super) fn predict_layer_reads(&mut self, layer: usize, n: usize) -> io::Result<()> {
        let names = LayerExperts::new(layer);
        let state = self.lookahead.as_ref().unwrap();
        let plan = (0..EXPERTS)
            .filter(|&id| state.predict(layer, id, n) && !self.gpu.has_cached_expert((layer, id)))
            .take(8)
            .map(|id| names.expert(Some(id), 1.))
            .collect::<Vec<_>>();
        self.gpu.look_ahead(self.model, &plan)
    }
    pub(super) fn residual_moe(
        &mut self,
        layer: usize,
        rows: usize,
        part: usize,
        verification: bool,
    ) -> io::Result<()> {
        let strength = self
            .ablation
            .as_ref()
            .map_or(0.0, |edit| edit.strength(layer, Output::SharedExpert));
        if rows >= 512
            && !verification
            && self.gpu.has_gpu_router()
            && self.prefill_experts == TOP_EXPERTS
            && self.expert_mode == ExpertMode::Q8
            && self.disk_tail.is_none()
            && self.max_cold_share == 0.0
            && let Some((choices, counts)) = self.measure(
                |p| &mut p.router_ns,
                |engine| {
                    let gate = block(layer, "ffn_gate_inp.weight");
                    let bias = engine.vector(&block(layer, "exp_probs_b.bias"), EXPERTS)?;
                    engine.gpu.prompt_routes::<EXPERTS, TOP_EXPERTS>(
                        engine.model,
                        (&gate, layer),
                        rows,
                        |logits| ranked_router_choices(logits, &bias),
                    )
                },
            )?
        {
            let names = LayerExperts::new(layer);
            self.gpu.start_prompt_shared(
                self.model,
                &names.expert(None, 1.0),
                rows,
                strength,
                self.sparse_prefill || self.resident_experts_only,
            )?;
            let (mut uses, mut experts) = prompt_plan(&names, &choices, counts)?;
            if self.resident_experts_only || self.expert_io.is_some() {
                // start_prompt_shared already cleared absent contribution slots.
                let mut cold = 0;
                experts.retain(|e| {
                    let hit = e
                        .expert
                        .routed
                        .is_none_or(|(l, id)| self.gpu.cached_route(l, id));
                    if !hit {
                        cold += e.uses.len() as u64;
                    }
                    hit || !self.resident_experts_only
                });
                if self.resident_experts_only {
                    self.skipped_disk_routes += cold;
                }
                if let Some(io) = &mut self.expert_io {
                    io.routes += (rows * TOP_EXPERTS) as u64;
                    io.nonresident += cold;
                }
            }
            if self.sparse_prefill {
                super::sparse::prune_prompt(rows, &mut uses, &mut experts, |key| {
                    self.gpu.has_cached_expert(key)
                });
            }
            if let Some(stats) = &mut self.routing_stats {
                for &picks in &choices {
                    stats.record(layer, &Self::weighted_routes(picks)?)?;
                }
            }
            if let Some(profile) = &mut self.routing_counts {
                for (total, n) in profile[layer].iter_mut().zip(counts) {
                    *total = total.saturating_add(n as u32);
                }
            }
            self.observe_prompt(layer, rows, &experts);
            return self.gpu.sum_residual_experts(
                self.model,
                ExpertInputs::SharedReady(rows),
                part,
                &uses,
                &experts,
                strength,
            );
        }
        let prepared = if rows > 1 && self.gpu.has_gpu_router() {
            self.measure(
                |profile| &mut profile.router_ns,
                |engine| engine.route_batch(layer, rows, None),
            )?
        } else {
            None
        };
        let route = |engine: &mut Self, row| match &prepared {
            Some(routes) => Ok(routes[row]),
            None => engine.route(layer, ActivationRow::Residual(row)),
        };
        self.run_prefill_moe(layer, rows, verification, route, |engine, uses, experts| {
            engine.gpu.sum_residual_experts(
                engine.model,
                ExpertInputs::Residual { rows, verification },
                part,
                uses,
                experts,
                strength,
            )
        })
    }

    fn route_batch(
        &mut self,
        layer: usize,
        rows: usize,
        host: Option<&[f32]>,
    ) -> io::Result<Option<Vec<[(usize, f32); TOP_EXPERTS]>>> {
        let mut logits = vec![[0.0; EXPERTS]; rows];
        let mut choices = vec![[RouterChoice::default(); TOP_EXPERTS]; rows];
        let gate = block(layer, "ffn_gate_inp.weight");
        let routed = if let Some(input) = host {
            self.gpu.route_prefill_window(
                self.model,
                (&gate, layer),
                input,
                &mut logits,
                &mut choices,
            )?
        } else {
            self.gpu
                .route_residual_window(self.model, (&gate, layer), &mut logits, &mut choices)?
        };
        if !routed {
            return Ok(None);
        }
        if choices.iter().any(|selected| selected[0].id == u32::MAX) {
            let bias = self.vector(&block(layer, "exp_probs_b.bias"), EXPERTS)?;
            for (selected, logits) in choices.iter_mut().zip(&logits) {
                if selected[0].id == u32::MAX {
                    *selected = ranked_router_choices(logits, &bias);
                }
            }
        }
        choices
            .into_iter()
            .map(Self::weighted_routes)
            .collect::<io::Result<_>>()
            .map(Some)
    }

    fn observe_prompt(&mut self, layer: usize, tokens: usize, experts: &[PrefillExpert<'_>]) {
        if tokens >= LOOKAHEAD_MIN
            && let Some(state) = &mut self.lookahead
        {
            state.observe(
                layer,
                tokens,
                experts
                    .iter()
                    .filter_map(|e| Some((e.expert.routed?.1, e.uses.len()))),
            );
        }
    }

    fn run_prefill_moe<T>(
        &mut self,
        layer: usize,
        tokens: usize,
        verification: bool,
        route: impl Fn(&mut Self, usize) -> io::Result<[(usize, f32); TOP_EXPERTS]>,
        execute: impl FnOnce(&mut Self, &[PrefillUse], &[PrefillExpert<'_>]) -> io::Result<T>,
    ) -> io::Result<T> {
        let limit = if !verification && tokens >= super::SLIDING_WINDOW {
            self.prefill_experts
        } else {
            TOP_EXPERTS
        };
        let routed =
            limit.min(TOP_EXPERTS - usize::from(self.expert_mode == ExpertMode::Q8SkipWeakest));
        let names = LayerExperts::new(layer);
        let routes = routed + 1;
        let mut entries = Vec::with_capacity(tokens * routes);
        // V4.1 uses scored routes here. Draft experts have a separate plan.
        use super::routing_profile::VerificationFilter;
        let filter = self.dspark_cold_experts.as_ref().filter(|_| verification);
        let masked = matches!(filter, Some(VerificationFilter::Replace(..)));
        let share = if !masked && (tokens == 1 || verification) {
            self.tail_skip_w
        } else {
            0.0
        };
        let decode_ranked = !masked && self.ssd_tail_keep > 0 && (tokens == 1 || verification);
        let mut disk = self
            .disk_tail
            .filter(|_| !masked && !decode_ranked)
            .map(DiskBatch::new);
        for token in 0..tokens {
            let mut selected = route(self, token)?;
            if let Some(batch) = &mut disk {
                batch.select(&mut selected, limit);
            } else if limit < TOP_EXPERTS {
                keep_strongest(&mut selected, limit);
            } else if routed < TOP_EXPERTS {
                let (weakest, _) = selected
                    .iter()
                    .enumerate()
                    .min_by(|(_, (_, a)), (_, (_, b))| a.total_cmp(b))
                    .expect("router choices");
                selected.copy_within(weakest + 1.., weakest);
            }
            let selected = &selected[..routed];
            if let Some(io) = &mut self.expert_io {
                io.routes += selected.len() as u64;
                io.nonresident += selected
                    .iter()
                    .filter(|&&(id, _)| !self.gpu.cached_route(layer, id))
                    .count() as u64;
            }
            if let Some(stats) = &mut self.routing_stats {
                stats.record(layer, selected)?;
            }
            self.record_routed_experts(layer, selected);
            append_routes(&mut entries, token, selected, share, |id| {
                self.gpu.has_cached_expert((layer, id))
            });
        }
        let filter = self.dspark_cold_experts.as_ref().filter(|_| verification);
        if let Some(VerificationFilter::Replace(rank, map)) = filter {
            prune_mapped(&mut entries, *rank, map.layer(layer), |id| {
                self.gpu.has_cached_expert((layer, id))
            });
        } else if decode_ranked && verification && self.adaptive_verification {
            use super::sparse::{Location, prune_window};
            let cold = match filter {
                Some(VerificationFilter::AfterTail(map)) => Some(map.layer(layer)),
                _ => None,
            };
            prune_window(
                &mut entries,
                !(4..LAYERS - 4).contains(&layer),
                cold,
                |id| {
                    if self.gpu.cached_route(layer, id) {
                        Location::Device
                    } else if self.gpu.has_cached_expert((layer, id)) {
                        Location::Host
                    } else {
                        Location::Disk
                    }
                },
            );
        } else if decode_ranked {
            prune_ranked_tail(
                &mut entries,
                self.ssd_tail_keep,
                self.host_tail_keep,
                self.ssd_skip_coverage_pct,
                |id| self.gpu.cached_route(layer, id),
                |id| self.gpu.has_cached_expert((layer, id)),
            );
            // Original router slots survive tail pruning. Keep the first route.
            if let Some(VerificationFilter::AfterTail(map)) = filter {
                prune_mapped(&mut entries, 2, map.layer(layer), |id| {
                    self.gpu.has_cached_expert((layer, id))
                });
            }
            if self.decode_experts < TOP_EXPERTS {
                cap_ranked_routes(&mut entries, self.decode_experts);
            } else if verification && self.skip_lone_ssd && (2..=5).contains(&tokens) {
                prune_lone_ssd(&mut entries, |id| self.gpu.has_cached_expert((layer, id)));
            }
        }
        if self.resident_experts_only {
            keep_resident(&mut entries, |id| self.gpu.cached_route(layer, id));
        }
        let (mut uses, mut experts) = expert_plan(&names, entries);
        if !verification {
            self.observe_prompt(layer, tokens, &experts);
        }
        let omitted = tokens * routes - uses.len();
        if omitted != 0 {
            // GPU reduction requires the full stride. No expert references
            // the padding, and sum_prefill_experts clears the missing slots.
            uses.resize(tokens * routes, uses[0]);
            self.skipped_disk_routes += omitted as u64;
            if let Some(profile) = &mut self.profile {
                profile.skipped_cold_experts += omitted as u64;
            }
        }
        if let Some(batch) = disk {
            let before = experts.len();
            self.skipped_disk_routes +=
                batch.prune(&mut experts, |route| self.gpu.has_cached_expert(route));
            if let Some(profile) = &mut self.profile {
                profile.skipped_cold_experts += (before - experts.len()) as u64;
            }
        }
        if !masked && self.max_cold_share > 0.0 {
            let skipped = prune_cold(&uses, &mut experts, tokens, self.max_cold_share, |route| {
                self.gpu.has_cached_expert(route)
            });
            if let Some(profile) = &mut self.profile {
                profile.skipped_cold_experts += skipped as u64;
            }
        }
        execute(self, &uses, &experts)
    }
}

#[cfg(test)]
mod pruning_tests {
    use super::*;

    #[test]
    fn resident_only_allows_a_shared_only_row_and_preserves_gaps() {
        let mut entries = vec![];
        append_routes(&mut entries, 0, &[(0, 1.), (1, 0.5)], 0., |_| false);
        append_routes(&mut entries, 1, &[(0, 1.), (2, 0.5)], 0., |_| false);
        keep_resident(&mut entries, |id| id == 2);
        let kept = entries
            .iter()
            .map(|(k, u)| (*k, u.slot, u.scale))
            .collect::<Vec<_>>();
        assert_eq!(kept, [(0, 0, 1.), (0, 3, 1.), (3, 5, 0.5)]);
    }

    #[test]
    fn only_one_weak_disk_use_in_a_well_covered_row_can_be_omitted() {
        let row = |id, slot, scale| {
            (
                id,
                PrefillUse {
                    token: slot / 7,
                    slot,
                    scale,
                },
            )
        };
        let entries = vec![
            row(0, 0, 1.0),
            row(1, 1, 0.7),
            row(3, 4, 0.65),
            row(0, 7, 1.0),
            row(4, 8, 0.64),
            row(9, 9, 0.31),
            row(1, 11, 0.36),
        ];
        let sig = |v: &[(usize, PrefillUse)]| {
            v.iter()
                .map(|(k, u)| (*k, u.token, u.slot, u.scale.to_bits()))
                .collect::<Vec<_>>()
        };
        let mut work = entries.clone();
        prune_lone_ssd(&mut work, |id| id != 8);
        assert_eq!(sig(&work), sig(&[&entries[..5], &entries[6..]].concat()));
        for case in 0..6 {
            let mut work = entries.clone();
            match case {
                0 => work[5].1.slot = 8,
                1 => work[5].1.scale = 0.33,
                2 => work[6].1.scale = 0.30,
                3 => work[2].0 = 9,
                4 => work[2].0 = 10,
                _ => work[5].0 = 2,
            }
            let before = sig(&work);
            prune_lone_ssd(&mut work, |id| id != 8 && id != 9);
            assert_eq!(sig(&work), before, "case {case}");
        }
    }

    #[test]
    fn cold_map_preserves_shared_cached_and_unlisted_routes() {
        let mut entries = Vec::new();
        let mut cold = [false; EXPERTS];
        cold[..3].fill(true);
        let choices = [(0, 0.02), (1, 0.4), (2, 0.1), (3, 0.2), (4, 0.1), (5, 0.18)];
        for row in 0..2 {
            append_routes(&mut entries, row, &choices, 0., |_| false);
        }
        prune_mapped(&mut entries, 2, &cold, |id| id == 2);
        assert_eq!(
            entries.iter().map(|(_, u)| u.slot).collect::<Vec<_>>(),
            [0, 1, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13]
        );
        assert_eq!(entries[1].1.scale, 0.02);
    }

    #[test]
    fn prompt_histogram_preserves_weight_bits_and_slots() {
        let names = LayerExperts::new(2);
        let mut counts = [0usize; EXPERTS];
        let mut entries = Vec::new();
        let picks: Vec<_> = (0..519)
            .map(|row| {
                let choices = std::array::from_fn(|rank| {
                    let id = (row * 17 + rank * 3) % 91;
                    counts[id] += 1;
                    RouterChoice {
                        id: id as u32,
                        logit: (row % 193) as f32 / 17. - rank as f32,
                    }
                });
                append_routes(
                    &mut entries,
                    row,
                    &DeepSeek41::weighted_routes(choices).unwrap(),
                    0.,
                    |_| unreachable!(),
                );
                choices
            })
            .collect();
        let (expected, groups) = expert_plan(&names, entries);
        let (uses, plan) = prompt_plan(&names, &picks, counts).unwrap();
        assert_eq!(uses.len(), expected.len());
        assert_eq!(groups.len(), plan.len());
        for (a, b) in expected.iter().zip(uses) {
            assert_eq!(
                (a.slot, a.token, a.scale.to_bits()),
                (b.slot, b.token, b.scale.to_bits())
            );
        }
        for (a, b) in groups.iter().zip(plan) {
            assert_eq!((a.expert.routed, &a.uses), (b.expert.routed, &b.uses));
        }
    }

    #[test]
    fn prompt_groups_preserve_expert_token_and_slot_order() {
        let names = LayerExperts::new(3);
        for n in [127, 128, 129, 35000] {
            let mut entries = Vec::new();
            for i in 0..n {
                let token = i / 5;
                let key = match i % 5 {
                    0 => 0,
                    1 => EXPERTS,
                    _ => 1 + (token * 17 + i) % (EXPERTS - 1),
                };
                entries.push((
                    key,
                    PrefillUse {
                        token: token as u32,
                        slot: (token * 7 + i % 5) as u32,
                        scale: (i + 1) as f32 / 13.,
                    },
                ));
            }
            let (uses, groups) = expert_plan(&names, entries.clone());
            entries.sort_unstable_by_key(|(key, u)| (*key, u.token));
            let mut cursor = 0;
            for group in groups {
                let key = group.expert.routed.map_or(0, |(layer, id)| {
                    assert_eq!(layer, 3);
                    id + 1
                });
                assert_eq!(group.uses.start, cursor);
                for u in &uses[group.uses] {
                    let (expected, v) = entries[cursor];
                    assert_eq!(
                        (key, u.token, u.slot, u.scale.to_bits()),
                        (expected, v.token, v.slot, v.scale.to_bits())
                    );
                    cursor += 1;
                }
            }
            assert_eq!(cursor, n);
            assert_eq!(uses.len(), n);
        }
    }

    #[test]
    fn strongest_keeps_earlier_ties_and_router_order() {
        let mut routes = [(1, 1.), (3, 2.), (2, 1.), (4, 2.), (5, 5.), (6, 2.)];
        keep_strongest(&mut routes, 3);
        assert_eq!(&routes[..3], &[(3, 2.), (4, 2.), (5, 5.)]);
    }
    #[test]
    fn disk_tail_is_per_row_and_preserves_cached_and_boundary_weights() {
        let mut entries = Vec::new();
        let mut routes = [(0, 1.), (1, 1.), (2, 1.), (3, 2.), (4, 45.), (5, 50.)];
        append_routes(&mut entries, 0, &routes, 0.02, |id| id == 2);
        routes.swap(0, 4);
        // Keep the expert id fixed while swapping its share.
        routes[0].0 = 0;
        routes[4].0 = 4;
        append_routes(&mut entries, 1, &routes, 0.02, |id| id == 2);
        assert_eq!(
            entries
                .iter()
                .map(|(id, u)| (*id, u.slot, u.scale))
                .collect::<Vec<_>>(),
            [
                (0, 0, 1.),
                (3, 3, 1.),
                (4, 4, 2.),
                (5, 5, 45.),
                (6, 6, 50.),
                (0, 7, 1.),
                (1, 8, 45.),
                (3, 10, 1.),
                (4, 11, 2.),
                (6, 13, 50.)
            ]
        );
        entries.clear();
        append_routes(&mut entries, 0, &routes, 0.0, |_| panic!("disabled"));
        assert_eq!(entries.len(), 7);
    }

    #[test]
    fn coverage_excludes_shared_and_pruned_host_routes_per_row() {
        let mut entries = Vec::new();
        for (i, local) in [9., 10., 0.].into_iter().enumerate() {
            let routes = [
                (0, 40. - local),
                (1, local),
                (2, 30.),
                (3, 10.),
                (4, 10.),
                (5, 10.),
            ];
            append_routes(&mut entries, i, &routes, 0., |_| false);
        }
        prune_ranked_tail(&mut entries, 1, 2, 10, |_| false, |id| id == 1 || id == 2);
        assert_eq!(
            entries.iter().map(|(_, u)| u.slot).collect::<Vec<_>>(),
            [0, 1, 2, 7, 9, 14, 15, 16]
        );
        assert_eq!(entries[4].1.scale, 10.);
    }

    #[test]
    fn cap_preserves_shared_and_sparse_slots() {
        let mut entries = Vec::new();
        let routes = [
            (0, 0.01),
            (1, 0.4),
            (2, 0.2),
            (3, 0.3),
            (4, 0.07),
            (5, 0.02),
        ];
        for token in 0..3 {
            append_routes(&mut entries, token, &routes, 0., |_| false);
        }
        entries.retain(|(key, u)| *key == 0 || u.token == 0 || (u.token == 2 && *key != 2));
        cap_ranked_routes(&mut entries, 2);
        assert_eq!(
            entries.iter().map(|(_, u)| u.slot).collect::<Vec<_>>(),
            [0, 2, 4, 7, 14, 17, 18]
        );
        assert_eq!(entries[5].1.scale, 0.2);
    }

    #[test]
    fn rank_is_window_wide_without_reweighting() {
        let mut entries = Vec::new();
        let mut routes = [
            (0, 0.01),
            (1, 0.02),
            (2, 0.03),
            (3, 0.04),
            (4, 0.05),
            (5, 0.85),
        ];
        append_routes(&mut entries, 0, &routes, 0., |_| false);
        routes.swap(0, 5);
        append_routes(&mut entries, 1, &routes, 0., |_| false);
        let mut tiered = entries.clone();
        prune_ranked_tail(
            &mut tiered,
            1,
            3,
            0,
            |id| id == 4,
            |id| matches!(id, 1 | 3 | 4),
        );
        assert_eq!(
            tiered.iter().map(|(_, u)| u.slot).collect::<Vec<_>>(),
            [0, 1, 2, 5, 6, 7, 8, 9, 12, 13]
        );
        for keep in 1..=5 {
            let mut plan = entries.clone();
            prune_ranked_tail(&mut plan, keep, 0, 0, |_| false, |id| id == 4);
            let slots = plan.iter().map(|(_, u)| u.slot).collect::<Vec<_>>();
            let expected = (0..14)
                .filter(|s| s % 7 <= keep as u32 || s % 7 >= 5)
                .collect::<Vec<_>>();
            assert_eq!(slots, expected);
            assert_eq!(
                plan.iter().find(|(_, u)| u.slot == 6).unwrap().1.scale,
                0.85
            );
        }
    }
    #[test]
    fn nearly_resident_models_disable_tail_skip() {
        use super::super::effective_tail_skip;
        let boundary = LAYERS * EXPERTS * 9 / 10;
        assert_eq!(effective_tail_skip(0.02, 0), 0.);
        assert_eq!(effective_tail_skip(0.02, boundary - 1), 0.02);
        assert_eq!(effective_tail_skip(0.02, boundary), 0.);
    }

    #[test]
    fn disk_rank_survives_every_prefill_width() {
        let names = LayerExperts::new(5);
        for limit in 1..=TOP_EXPERTS {
            for keep in 1..TOP_EXPERTS {
                let mut batch = DiskBatch::new(DiskTail { keep, cutoff: 1.5 });
                let mut entries = vec![];
                for token in 0..128 {
                    let mut routes =
                        std::array::from_fn(|i| ((token * 3 + i) % EXPERTS, 0.4 - 0.06 * i as f32));
                    batch.select(&mut routes, limit);
                    append_routes(&mut entries, token, &routes[..limit], 0., |_| false);
                }
                let (uses, mut experts) = expert_plan(&names, entries);
                let skipped = batch.prune(&mut experts, |_| false);
                // Ranks 4..6 repeat as ranks 1..3 in the next row.
                let expected = limit.min(keep).min(3) * 128;
                assert_eq!(experts.len(), 1 + expected, "limit={limit}, keep={keep}");
                assert!(experts[0].expert.routed.is_none());
                assert!(
                    experts[1..]
                        .iter()
                        .all(|group| group.expert.routed.unwrap().1 % 3 < limit.min(keep))
                );
                assert_eq!(
                    skipped as usize + experts.iter().map(|e| e.uses.len()).sum::<usize>(),
                    uses.len()
                );
            }
        }
    }

    #[test]
    fn compact_slots_do_not_promote_or_resurrect_routes() {
        let names = LayerExperts::new(5);
        let mut batch = DiskBatch::new(DiskTail {
            keep: 1,
            cutoff: 0.5,
        });
        let mut entries = vec![];
        // ID 0 loses rank 1 to compaction in row 0. Its rank 2 use in row 1
        // must not inherit that protection. ID 1 moves to slot 1 but stays rank 2.
        for (token, mut routes) in [
            [
                (0, 0.01),
                (1, 0.45),
                (2, 0.5),
                (3, 0.2),
                (4, 0.18),
                (5, 0.16),
            ],
            [
                (6, 0.4),
                (0, 0.35),
                (7, 0.3),
                (8, 0.2),
                (9, 0.15),
                (10, 0.1),
            ],
        ]
        .into_iter()
        .enumerate()
        {
            batch.select(&mut routes, 3);
            append_routes(&mut entries, token, &routes[..3], 0., |_| false);
        }
        let (uses, mut experts) = expert_plan(&names, entries);
        assert_eq!(batch.prune(&mut experts, |route| route == (5, 7)), 3);
        let kept = experts
            .iter()
            .flat_map(|e| uses[e.uses.clone()].iter().map(|u| (u.slot, u.scale)))
            .collect::<Vec<_>>();
        assert_eq!(kept, [(0, 1.), (4, 1.), (2, 0.5), (5, 0.4), (7, 0.3)]);
    }

    #[test]
    fn disk_tail_protects_shared_cached_and_high_priority_reads() {
        let names = LayerExperts::new(5);
        let mut entries = vec![];
        let mut batch = DiskBatch::new(DiskTail {
            keep: 2,
            cutoff: 0.15,
        });
        // Expert key 1 is ranked first in one row and last in the other.
        // Key 3 stays at the threshold. Key 4 is cached. Key 5 is always weak.
        for (token, keys) in [[1, 2, 3, 4, 5, 6], [7, 8, 3, 4, 5, 1]]
            .into_iter()
            .enumerate()
        {
            let mut routes =
                keys.map(|key| (key - 1, if key == 3 && token == 1 { 0.15 } else { 0.01 }));
            batch.select(&mut routes, TOP_EXPERTS);
            append_routes(&mut entries, token, &routes, 0., |_| false);
        }
        let (uses, mut experts) = expert_plan(&names, entries);
        assert_eq!(batch.prune(&mut experts, |_| true), 0);
        assert_eq!(batch.prune(&mut experts, |route| route == (5, 3)), 3);
        let mut slots = experts
            .iter()
            .flat_map(|e| uses[e.uses.clone()].iter().map(|u| u.slot))
            .collect::<Vec<_>>();
        slots.sort_unstable();
        assert_eq!(slots, [0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 13]);
    }

    #[test]
    fn skip_only_one_weak_miss_per_token_and_keep_shared_reads() {
        let names = LayerExperts::new(5);
        let mut entries = Vec::new();
        for token in 0..2 {
            // The smallest route is used twice. The second smallest is cached.
            let base = token * 10;
            let ids = [0, 1, base + 2, base + 3, base + 4, base + 5, base + 6];
            let scales = [1.0, 0.01, 0.02, 0.04, 0.05, 0.38, 0.5];
            for (i, (id, scale)) in ids.into_iter().zip(scales).enumerate() {
                entries.push((
                    id,
                    PrefillUse {
                        token: token as u32,
                        slot: (token * 7 + i) as u32,
                        scale,
                    },
                ));
            }
        }
        let (uses, mut experts) = expert_plan(&names, entries);
        let cached = |(layer, id)| layer == 5 && matches!(id, 1 | 11);
        assert_eq!(prune_cold(&uses, &mut experts, 2, 0.03, cached), 0);
        assert_eq!(prune_cold(&uses, &mut experts, 2, 0.06, cached), 2);
        let mut slots = experts
            .iter()
            .flat_map(|w| uses[w.uses.clone()].iter().map(|u| u.slot))
            .collect::<Vec<_>>();
        slots.sort_unstable();
        assert_eq!(slots, [0, 1, 2, 4, 5, 6, 7, 8, 9, 11, 12, 13]);
        assert!(experts[0].expert.routed.is_none());
        assert_eq!(prune_cold(&uses, &mut experts, 2, 0.15, |_| true), 0);
    }
}
