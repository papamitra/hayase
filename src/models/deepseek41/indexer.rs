//! DeepSeek V4.1 two-level compressed attention index.
use super::{
    CONTEXT, CompressionPending, DeepSeek41, PendingPair, QUERY_RANK, block, invalid, meta_array,
    rotary, rotary_sin_cos,
};
use crate::{
    gguf::{Gguf, Value},
    packed_gpu::{IndexInput, IndexKeys, IndexLow, IndexMap, IndexRows},
};
use std::{io, ops::Range};

mod clusters;
const SOURCES: [usize; 8] = [2, 8, 14, 20, 24, 28, 32, 36];
const CANDIDATE: usize = 20;
const BLOCK: usize = 8;
const BLOCKS: usize = 2048;
// PHOTON's hierarchical reuse (https://arxiv.org/abs/2512.20687)
// motivated scoring only the model's existing candidate blocks. No
// learned compressor or change to DeepSeek's candidate set is involved.
// On HIP the extra map upload costs more than the saved scalar work
// close to the candidate cutoff. Keep that region dense.
const COMPACT_AFTER: usize = if cfg!(feature = "hip") {
    24 * 1024
} else {
    BLOCKS * BLOCK
};
const TOP: usize = 512;
const HEADS: usize = 32;
const WIDTH: usize = 128;

pub(super) fn source(layer: usize) -> bool {
    SOURCES.contains(&layer)
}

#[derive(Default)]
struct Selection {
    device: bool,
    #[cfg(feature = "hip")]
    device_blocks: bool,
    candidates: Vec<bool>,
    blocks: Vec<u32>,
    rows: Vec<u32>,
}

// Unsigned ascending order matches descending f32::total_cmp (including
// signed zero and NaNs), then the earliest position for equal scores.
fn score_key(score: f32) -> u32 {
    let bits = score.to_bits();
    let sign = ((bits as i32 >> 31) as u32) | 0x8000_0000;
    !(bits ^ sign)
}

fn rank(id: u32, score: f32) -> u64 {
    (u64::from(score_key(score)) << 32) | u64::from(id)
}

const BITMAP_ROWS: usize = 32768;

// Emit the selected positions in time order without sorting or rescoring.
fn ordered_positions(selected: &[u64], count: usize, rows: &mut Vec<u32>) {
    let mut bits = [0u64; BITMAP_ROWS / 64];
    for &key in selected {
        let pos = key as u32 as usize;
        bits[pos / 64] |= 1 << (pos % 64);
    }
    rows.clear();
    rows.reserve(selected.len());
    for (i, &word) in bits[..count.div_ceil(64)].iter().enumerate() {
        let mut remaining = word;
        while remaining != 0 {
            rows.push((64 * i) as u32 + remaining.trailing_zeros());
            remaining &= remaining - 1;
        }
    }
}

// Build one 64-position bitmap per cache-line group. The unsigned
// comparison is equivalent to score_key(x) <= cutoff, even for NaNs.
#[cfg(all(feature = "hip", target_arch = "x86_64"))]
#[target_feature(enable = "avx512f")]
fn shortlist_wide(scores: &[f32], cutoff: u32, keys: &mut Vec<u64>) -> usize {
    use std::arch::x86_64::*;
    let mut chunks = scores.chunks_exact(64);
    for (group, chunk) in chunks.by_ref().enumerate() {
        let mask = |i| {
            // The four unaligned loads each read 16 elements of this full chunk.
            let raw = unsafe { _mm512_loadu_si512(chunk.as_ptr().add(i).cast()) };
            let sign = _mm512_or_si512(_mm512_srai_epi32::<31>(raw), _mm512_set1_epi32(i32::MIN));
            let ordered = _mm512_xor_si512(raw, sign);
            u64::from(_mm512_cmpge_epu32_mask(
                ordered,
                _mm512_set1_epi32(!cutoff as i32),
            ))
        };
        let mut bits = mask(0) | (mask(16) << 16) | (mask(32) << 32) | (mask(48) << 48);
        while bits != 0 {
            let j = bits.trailing_zeros() as usize;
            keys.push(rank((group * 64 + j) as u32, chunk[j]));
            bits &= bits - 1;
        }
    }
    scores.len() - chunks.remainder().len()
}

// Use a sample only to choose a cutoff. Every score at or above it
// participates, with the original position as the tie breaker. If the
// sample was too optimistic, rank the entire row instead.
fn shortlist(scores: &[f32]) -> Option<Vec<u64>> {
    const SAMPLE: usize = 512;
    if scores.len() < 8192 {
        return None;
    }
    let stride = scores.len() / SAMPLE;
    let mut sample: [u32; SAMPLE] = std::array::from_fn(|i| score_key(scores[i * stride]));
    // Aim for 50% slack to keep a fallback uncommon even on a skewed row.
    let cutoff = *sample.select_nth_unstable((TOP + TOP / 2) / stride).1;
    let mut keys = Vec::with_capacity(TOP * 2);
    #[cfg(all(feature = "hip", target_arch = "x86_64"))]
    let scanned = if is_x86_feature_detected!("avx512f") {
        // SAFETY: AVX-512F was checked on this CPU.
        unsafe { shortlist_wide(scores, cutoff, &mut keys) }
    } else {
        shortlist_portable(scores, cutoff, &mut keys)
    };
    #[cfg(not(all(feature = "hip", target_arch = "x86_64")))]
    let scanned = shortlist_portable(scores, cutoff, &mut keys);
    let tail = &scores[scanned..];
    for (i, &score) in tail.iter().enumerate() {
        if score_key(score) <= cutoff {
            keys.push(rank((scores.len() - tail.len() + i) as u32, score));
        }
    }
    (keys.len() >= TOP).then_some(keys)
}

fn shortlist_portable(scores: &[f32], cutoff: u32, keys: &mut Vec<u64>) -> usize {
    let mut chunks = scores.chunks_exact(16);
    for (group, chunk) in chunks.by_ref().enumerate() {
        let mut bits = 0u32;
        for (j, &score) in chunk.iter().enumerate() {
            bits |= u32::from(score_key(score) <= cutoff) << j;
        }
        while bits != 0 {
            let j = bits.trailing_zeros() as usize;
            keys.push(rank((group * 16 + j) as u32, chunk[j]));
            bits &= bits - 1;
        }
    }
    scores.len() - chunks.remainder().len()
}

fn best(scores: &[f32], candidates: &[bool], limit: usize, rows: &mut Vec<u32>) {
    let keys = scores
        .iter()
        .enumerate()
        .map(|(i, &score)| rank(i as u32, score));
    let mut ranked: Vec<_> = if candidates.is_empty() && limit == TOP {
        shortlist(scores).unwrap_or_else(|| keys.collect())
    } else if candidates.is_empty() {
        keys.collect()
    } else {
        let mut out = Vec::with_capacity(BLOCKS * BLOCK);
        for (b, chunk) in scores.chunks(BLOCK).enumerate() {
            if candidates[b] {
                out.extend(
                    chunk
                        .iter()
                        .enumerate()
                        .map(|(i, &score)| rank((b * BLOCK + i) as u32, score)),
                );
            }
        }
        out
    };
    if ranked.len() > limit {
        let (selected, &mut cutoff, _) = ranked.select_nth_unstable(limit);
        if limit == TOP && (1280..=BITMAP_ROWS).contains(&scores.len()) {
            return ordered_positions(selected, scores.len(), rows);
        }
        // For short unfiltered histories a linear scan beats sorting the
        // winners. One spare slot absorbs rejected keys after the last hit.
        if candidates.is_empty() && scores.len() <= 4096 {
            rows.resize(limit + 1, 0);
            let mut n = 0;
            for (i, &score) in scores.iter().enumerate() {
                rows[n] = i as u32;
                n += usize::from(rank(i as u32, score) < cutoff);
            }
            rows.truncate(n);
            return;
        }
        ranked.truncate(limit);
    }
    rows.clear();
    rows.extend(ranked.iter().map(|&key| key as u32));
    // Block IDs only set bits in the candidate mask. Only attention rows need time order.
    if limit == TOP {
        rows.sort_unstable();
    }
}

impl Selection {
    #[cfg(feature = "hip")]
    fn restore_blocks(
        &mut self,
        gpu: &mut crate::packed_gpu::PackedMatvec,
        pos: usize,
    ) -> io::Result<()> {
        if self.device_blocks {
            let mut ids = [0; BLOCKS];
            gpu.read_candidate_blocks(pos, &mut ids)?;
            self.candidates = vec![false; (pos + 1).div_ceil(BLOCK)];
            for &id in &ids {
                self.candidates[id as usize] = true;
            }
            if pos + 1 > COMPACT_AFTER {
                self.blocks = ids.to_vec();
            }
            self.device_blocks = false;
        }
        Ok(())
    }

    fn update_visible(&mut self, layer: usize, position: usize, ratio: usize, scores: &[f32]) {
        self.device = false;
        #[cfg(feature = "hip")]
        if layer == CANDIDATE {
            self.device_blocks = false;
        }
        let visible = (position + 1) / ratio;
        if visible > scores.len() {
            // Compact rows follow the original time order. Discard any padding
            // only if the partial block actually survived the cutoff.
            let last = *self.blocks.last().unwrap() as usize * BLOCK;
            let valid = scores.len() - BLOCK + (visible - last).min(BLOCK);
            best(&scores[..valid], &[], TOP, &mut self.rows);
            for row in &mut self.rows {
                *row = self.blocks[*row as usize / BLOCK] * BLOCK as u32 + *row % BLOCK as u32;
            }
        } else if visible > TOP {
            self.update(layer, &scores[..visible]);
        }
    }

    fn update(&mut self, layer: usize, scores: &[f32]) {
        if layer == CANDIDATE {
            self.candidates.clear();
            self.blocks.clear();
            if scores.len() > BLOCKS * BLOCK {
                let mut blocks: Vec<_> = scores
                    .chunks(BLOCK)
                    .map(|c| c.iter().copied().fold(f32::NEG_INFINITY, f32::max))
                    .collect();
                *blocks.last_mut().unwrap() = f32::INFINITY;
                self.candidates.resize(blocks.len(), false);
                best(&blocks, &[], BLOCKS, &mut self.rows);
                for &i in &self.rows {
                    self.candidates[i as usize] = true;
                }
                if scores.len() > COMPACT_AFTER {
                    self.blocks.extend(
                        self.candidates
                            .iter()
                            .enumerate()
                            .filter_map(|(i, &yes)| yes.then_some(i as u32)),
                    );
                }
            }
        }
        let mask = if layer > CANDIDATE {
            self.candidates.as_slice()
        } else {
            &[]
        };
        best(scores, mask, TOP, &mut self.rows);
    }
}

fn update_batch(
    slots: &mut [Selection],
    layer: usize,
    start: usize,
    ratio: usize,
    scores: &[f32],
    count: usize,
    pool: Option<&rayon::ThreadPool>,
) {
    use rayon::prelude::*;
    let update = |i: usize, slot: &mut Selection, row: &[f32]| {
        slot.update_visible(layer, start + i, ratio, row);
    };
    let n = scores.len() / count;
    if let Some(pool) = pool.filter(|_| n >= 8 && n <= slots.len() && count >= 1024) {
        let (left, right) = slots.split_at_mut(start % slots.len());
        pool.install(|| {
            right
                .par_iter_mut()
                .chain(left.par_iter_mut())
                .zip(scores.par_chunks_exact(count))
                .enumerate()
                .for_each(|(i, (slot, row))| update(i, slot, row));
        });
    } else {
        for (i, row) in scores.chunks_exact(count).enumerate() {
            update(i, &mut slots[(start + i) % slots.len()], row);
        }
    }
}

// Keep GPU submissions on the inference thread. Workers can rank completed
// query groups while the GPU projects and scores the next group.
fn score_groups(
    slots: &mut [Selection],
    layer: usize,
    positions: Range<usize>,
    ratio: usize,
    scores: &mut [f32],
    pool: Option<&rayon::ThreadPool>,
    mut project: impl FnMut(Range<usize>, &mut [f32]) -> io::Result<bool>,
) -> io::Result<bool> {
    use rayon::prelude::*;
    let start = positions.start;
    let n = positions.len();
    let count = scores.len() / n;
    let offset = start % slots.len();
    // Up to 16K, one wide launch is cheaper than splitting the work.
    let Some(pool) = pool.filter(|_| positions.end > 16384 && n >= 64 && offset + n <= slots.len())
    else {
        if !project(0..n, scores)? {
            return Ok(false);
        }
        update_batch(slots, layer, start, ratio, scores, count, pool);
        return Ok(true);
    };
    pool.in_place_scope(|scope| {
        for (i, (group, output)) in slots[offset..offset + n]
            .chunks_mut(32)
            .zip(scores.chunks_mut(32 * count))
            .enumerate()
        {
            let base = i * 32;
            if !project(base..base + group.len(), output)? {
                return Ok(false);
            }
            scope.spawn(move |_| {
                group
                    .par_iter_mut()
                    .zip(output.par_chunks_exact(count))
                    .enumerate()
                    .for_each(|(j, (slot, row))| {
                        slot.update_visible(layer, start + base + j, ratio, row);
                    })
            });
        }
        Ok(true)
    })
}

pub(super) struct Index {
    clusters: Option<clusters::Lists>,
    keys: Vec<IndexKeys>,
    // Prefill visits layers before moving to the next chunk. Keep one selection per query.
    slots: Vec<Selection>,
    map: Option<IndexMap>,
    scores: Vec<f32>,
}
impl Index {
    pub(super) fn enable_clusters(&mut self) {
        self.clusters = Some(clusters::Lists::new());
    }
    fn refine(&mut self, layer: usize, start: usize, n: usize) {
        if layer == CANDIDATE
            && let Some(clusters) = &self.clusters
        {
            let width = self.slots.len();
            for i in start..start + n {
                clusters.refine(i + 1, &mut self.slots[i % width]);
            }
        }
    }

    pub(super) fn reserve_queries(&mut self, width: usize, context: usize) -> io::Result<()> {
        if width > self.slots.len() {
            self.slots.resize_with(width, Selection::default);
        }
        if context > COMPACT_AFTER && width >= 64 && self.map.is_none() {
            self.map = match IndexMap::reserve(width * BLOCKS) {
                Ok(map) => Some(map),
                Err(e) if e.kind() == io::ErrorKind::OutOfMemory => None,
                Err(e) => return Err(e),
            };
        }
        Ok(())
    }

    pub(super) fn reserve(
        model: &Gguf,
        context: usize,
        ratios: &[u64],
        half: bool,
    ) -> io::Result<Option<Self>> {
        if context <= TOP {
            return Ok(None);
        }
        for (name, value) in [
            ("head_count", HEADS),
            ("key_length", WIDTH),
            ("candidate_source_layer", CANDIDATE),
            ("candidate_block_size", BLOCK),
            ("candidate_top_k_blocks", BLOCKS),
        ] {
            if model
                .metadata
                .get(&format!("deepseek41.attention.indexer.{name}"))
                .and_then(Value::as_u64)
                != Some(value as u64)
            {
                return Err(invalid("unsupported sparse index geometry"));
            }
        }
        if meta_array(model, "deepseek41.attention.indexer.source_layers")?
            != SOURCES.map(|s| s as u64)
            || ratios.iter().enumerate().any(|(i, &r)| {
                r != match i {
                    0..=1 => 0,
                    2..=19 => 2,
                    _ => 1,
                }
            })
        {
            return Err(invalid("unsupported sparse index schedule"));
        }
        let keys = SOURCES[..4]
            .iter()
            .map(|&layer| IndexKeys::reserve(context / ratios[layer] as usize, half))
            .collect::<io::Result<_>>()?;
        Ok(Some(Self {
            keys,
            scores: Vec::new(),
            clusters: None,
            map: None,
            slots: (0..CONTEXT).map(|_| Selection::default()).collect(),
        }))
    }
}

impl DeepSeek41<'_> {
    fn bank(&self, layer: usize) -> usize {
        SOURCES[..4]
            .iter()
            .position(|&l| l == self.sources[layer])
            .unwrap()
    }
    pub(super) fn store_index_key(
        &mut self,
        layer: usize,
        position: usize,
        latent: &[f32],
    ) -> io::Result<()> {
        let ratio = self.ratios[layer] as usize;
        if self.context / ratio <= TOP {
            return Ok(());
        }
        let mut key = self.matrix(&block(layer, "indexer.attn_k.weight"), 0, latent, WIDTH)?;
        self.norm(&block(layer, "indexer.k_norm.weight"), &mut key)?;
        rotary(&mut key, &rotary_sin_cos(position + 1 - ratio, true, false));
        if layer == CANDIDATE
            && let Some(lists) = &mut self.index.as_mut().unwrap().clusters
        {
            lists.store(position, &key);
        }
        self.index.as_ref().unwrap().keys[self.bank(layer)].store(
            &mut self.gpu,
            position / ratio,
            &key,
        )
    }
    pub(super) fn select_rows(
        &mut self,
        layer: usize,
        position: usize,
        input: super::ActivationRow<'_>,
        visible: usize,
    ) -> io::Result<Option<Vec<u32>>> {
        if visible <= TOP {
            return Ok(None);
        }
        let slot = position % self.index.as_ref().unwrap().slots.len();
        if source(layer) {
            let (mut qr, w) = self.compression_pair(
                input,
                (&block(layer, "attn_q_a.weight"), QUERY_RANK),
                Some((&block(layer, "indexer.proj.weight"), HEADS)),
            )?;
            self.norm(&block(layer, "attn_q_a_norm.weight"), &mut qr)?;
            let mut q = self.matrix(
                &block(layer, "indexer.attn_q_b.weight"),
                0,
                &qr,
                HEADS * WIDTH,
            )?;
            let phases = rotary_sin_cos(position, true, false);
            for head in q.chunks_exact_mut(WIDTH) {
                rotary(head, &phases);
            }

            let bank = self.bank(layer);
            let index = self.index.as_mut().unwrap();
            #[cfg(feature = "hip")]
            if layer > CANDIDATE {
                index.slots[slot].restore_blocks(&mut self.gpu, position)?;
            }
            let blocks = if layer > CANDIDATE && visible > COMPACT_AFTER {
                &index.slots[slot].blocks[..]
            } else {
                &[]
            };
            let plan = IndexRows::new(visible, blocks);
            let mut scores = vec![0.; plan.count(1)];
            index.keys[bank].scores(&mut self.gpu, &q, &w, &mut scores, plan)?;
            index.slots[slot].update_visible(layer, visible - 1, 1, &scores);
            index.refine(layer, position, 1);
        }
        let selection = &self.index.as_ref().unwrap().slots[slot];
        Ok((!selection.device).then(|| selection.rows.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_selection_matches_dense_filter_with_ties_and_padding() {
        let mut slot = Selection::default();
        for n in [
            COMPACT_AFTER + 1,
            COMPACT_AFTER + 7,
            COMPACT_AFTER + 8,
            65535,
            262144,
        ] {
            for tied in [false, true] {
                let source: Vec<_> = (0..n)
                    .map(|i| {
                        if tied {
                            f32::INFINITY
                        } else {
                            ((i * 37) % 311) as f32
                        }
                    })
                    .collect();
                slot.update(CANDIDATE, &source);
                let scores: Vec<_> = (0..n).map(|i| ((i * 7) % 19) as f32).collect();
                let compact: Vec<_> = slot
                    .blocks
                    .iter()
                    .flat_map(|&b| {
                        let start = b as usize * BLOCK;
                        (start..start + BLOCK)
                            .map(|i| scores.get(i).copied().unwrap_or(f32::INFINITY))
                    })
                    .collect();
                slot.update(24, &scores);
                let expected = slot.rows.clone();
                slot.update_visible(24, n - 1, 1, &compact);
                assert_eq!(slot.rows, expected);
            }
        }
    }

    #[cfg(all(feature = "hip", target_arch = "x86_64"))]
    #[test]
    fn wide_cutoff_matches_every_portable_candidate() {
        if !is_x86_feature_detected!("avx512f") {
            return;
        }
        let mut seed = 1u32;
        let data: Vec<_> = (0..16448)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                match i % 11 {
                    0 => 0.,
                    1 => -0.,
                    2 => f32::NAN,
                    3 => -f32::NAN,
                    _ => f32::from_bits(seed),
                }
            })
            .collect();
        for n in [8192, 8193, 8208, 8239, 8255, 16384, 16447] {
            let row = &data[..n];
            for cutoff in [
                0,
                1,
                score_key(0.),
                score_key(-0.),
                score_key(f32::NAN),
                score_key(1.25),
                u32::MAX,
            ] {
                let mut actual = Vec::new();
                // SAFETY: checked above.
                let scanned = unsafe { shortlist_wide(row, cutoff, &mut actual) };
                assert_eq!(scanned, n / 64 * 64);
                let mut expected = Vec::new();
                shortlist_portable(&row[..scanned], cutoff, &mut expected);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn shortlist_checks_unsampled_rows_and_falls_back_on_biased_samples() {
        let mut rows = Vec::new();
        let mut scores = vec![0.; 8199];
        for i in (0..8192).step_by(16) {
            scores[i] = i as f32;
        }
        scores[8198] = 1e5;
        assert!(shortlist(&scores).is_none());
        best(&scores, &[], TOP, &mut rows);
        assert_eq!(rows[TOP - 1], 8198);
        scores.fill(0.);
        scores[8198] = 1.;
        best(&scores, &[], TOP, &mut rows);
        assert_eq!(rows, (0..511).chain([8198]).collect::<Vec<_>>());
    }

    #[test]
    fn ranking_matches_total_order_and_earliest_ties() {
        let mut state = 1u32;
        for n in [
            512, 513, 1024, 1279, 1280, 1281, 4096, 4097, 16383, 16384, 16385, 28435, 32768, 32769,
            65536,
        ] {
            let mut rows = Vec::new();
            let scores: Vec<_> = (0..n)
                .map(|i| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    match i % 8 {
                        0 => -0.0,
                        1 => 0.0,
                        2 => f32::NAN,
                        3 => -f32::NAN,
                        4 => f32::INFINITY,
                        5 => f32::NEG_INFINITY,
                        _ => f32::from_bits(state),
                    }
                })
                .collect();
            let mask: Vec<_> = (0..scores.len().div_ceil(BLOCK))
                .map(|i| i % 3 != 1)
                .collect();
            for candidates in [&[][..], &mask[..]] {
                let mut ids: Vec<_> = (0..n as u32)
                    .filter(|&i| candidates.is_empty() || candidates[i as usize / BLOCK])
                    .collect();
                ids.sort_by(|&a, &b| scores[b as usize].total_cmp(&scores[a as usize]));
                ids.truncate(TOP);
                ids.sort_unstable();
                best(&scores, candidates, TOP, &mut rows);
                assert_eq!(rows, ids);
            }
        }
    }

    #[test]
    fn parallel_queries_wrap_and_ignore_future_keys() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let mut slots: Vec<_> = (0..13).map(|_| Selection::default()).collect();
        let start = 4096;
        let count = (start + 12) / 4;
        let scores: Vec<_> = (0..12 * count).map(|x| x as f32).collect();
        update_batch(&mut slots, 2, start, 4, &scores, count, Some(&pool));
        for i in 0..12 {
            let end = (start + i + 1) / 4;
            assert_eq!(
                slots[(start + i) % slots.len()].rows,
                ((end - TOP) as u32..end as u32).collect::<Vec<_>>()
            );
        }
        assert!(slots[(start + 12) % slots.len()].rows.is_empty());
    }

    #[test]
    fn grouped_scoring_preserves_causal_rows_and_block_masks() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        for (start, n, ratio) in [
            (8192, 128, 2),
            (16256, 128, 1),
            (16384, 128, 2),
            (16384, 96, 1),
            (16464, 64, 1),
            (4096, 32, 1),
        ] {
            let count = (start + n) / ratio;
            let mut scores = vec![f32::NAN; count * n];
            let slots = || (0..128).map(|_| Selection::default()).collect::<Vec<_>>();
            let (mut expected, mut actual) = (slots(), slots());
            for layer in [CANDIDATE, CANDIDATE + 4] {
                let mut seen = 0;
                assert!(
                    score_groups(
                        &mut actual,
                        layer,
                        start..start + n,
                        ratio,
                        &mut scores,
                        Some(&pool),
                        |range, output| {
                            let grouped = start + n > 16384 && n >= 64 && start % 128 + n <= 128;
                            assert_eq!(range.len(), if grouped { 32 } else { n });
                            assert_eq!(range.start, seen);
                            seen = range.end;
                            for (i, x) in output.iter_mut().enumerate() {
                                *x = ((range.start * count + i) * (layer + 3) % 1009) as f32;
                            }
                            Ok(true)
                        }
                    )
                    .unwrap()
                );
                assert_eq!(seen, n);
                update_batch(&mut expected, layer, start, ratio, &scores, count, None);
                for (a, b) in actual.iter().zip(&expected) {
                    assert_eq!(a.rows, b.rows);
                    assert_eq!(a.candidates, b.candidates);
                }
            }
        }
    }

    #[test]
    fn pipelined_shortlist_matches_dense_with_a_partial_group() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(3)
            .build()
            .unwrap();
        let start = COMPACT_AFTER;
        let n = 73;
        let mut slots: Vec<_> = (0..128).map(|_| Selection::default()).collect();
        let dense: Vec<_> = (0..start + n).map(|i| ((i * 11) % 29) as f32).collect();
        let mut expected = Vec::new();
        let mut blocks = Vec::new();
        for i in 0..n {
            let slot = &mut slots[(start + i) % 128];
            slot.update(CANDIDATE, &dense[..=start + i]);
            blocks.extend_from_slice(&slot.blocks);
            slot.update(24, &dense[..=start + i]);
            expected.push(std::mem::take(&mut slot.rows));
        }
        let mut compact = vec![f32::INFINITY; n * BLOCKS * BLOCK];
        let ok = score_groups(
            &mut slots,
            24,
            start..start + n,
            1,
            &mut compact,
            Some(&pool),
            |range, output| {
                let lists = &blocks[range.start * BLOCKS..range.end * BLOCKS];
                for (chunk, &b) in output.chunks_exact_mut(BLOCK).zip(lists) {
                    let pos = b as usize * BLOCK;
                    let take = (dense.len() - pos).min(BLOCK);
                    chunk[..take].copy_from_slice(&dense[pos..pos + take]);
                }
                Ok(true)
            },
        )
        .unwrap();
        assert!(ok);
        for (i, rows) in expected.iter().enumerate() {
            assert_eq!(&slots[(start + i) % 128].rows, rows);
        }
    }

    #[test]
    fn candidate_filter_pins_last_partial_block_and_preserves_time_order() {
        let mut selection = Selection::default();
        let mut scores: Vec<_> = (0..262143).map(|i| -(i as f32)).collect();
        selection.update(20, &scores);
        assert_eq!(selection.rows, (0..512).collect::<Vec<_>>());
        assert_eq!(selection.candidates.iter().filter(|&&x| x).count(), BLOCKS);
        scores[20000] = 1e6;
        *scores.last_mut().unwrap() = 1e5;
        selection.update(24, &scores);
        assert_eq!(selection.rows.last(), Some(&262142));
        assert!(!selection.rows.contains(&20000));
        selection.update(20, &scores[..513]);
        assert!(selection.candidates.is_empty());
        assert_eq!(selection.rows.len(), TOP);
    }
}

// Save the unpaired input at every possible draft rollback boundary.
// A leading half-pair belongs to the previous invocation and is not a draft row.
fn journal_pairs(
    pending: &mut CompressionPending,
    snapshots: &mut Vec<CompressionPending>,
    values: &mut Vec<f32>,
    gates: &mut Vec<f32>,
) {
    use super::HEAD_DIM;
    let offset = usize::from(pending.is_some());
    for (i, (v, g)) in values
        .chunks_exact(HEAD_DIM)
        .zip(gates.chunks_exact(HEAD_DIM))
        .enumerate()
    {
        snapshots.push((i % 2 == offset).then(|| PendingPair::Host((v.to_vec(), g.to_vec()))));
    }
    if let Some(PendingPair::Host((v, g))) = pending.take() {
        values.splice(..0, v);
        gates.splice(..0, g);
    }
    *pending = snapshots.last().unwrap().clone();
}

#[test]
fn paired_draft_can_roll_back_at_each_boundary() {
    use super::HEAD_DIM;
    let pair = |i: usize| (vec![i as f32; HEAD_DIM], vec![-(i as f32); HEAD_DIM]);
    for start in [512, 513] {
        for count in 2..=6 {
            let mut pending = (start % 2 != 0).then(|| PendingPair::Host(pair(start - 1)));
            let mut snapshots = vec![pending.clone()];
            let (mut values, mut gates) = (Vec::new(), Vec::new());
            for i in start..start + count {
                let (v, g) = pair(i);
                values.extend(v);
                gates.extend(g);
            }
            journal_pairs(&mut pending, &mut snapshots, &mut values, &mut gates);
            assert_eq!(values.len(), (count + start % 2) * HEAD_DIM);
            assert_eq!(gates.len(), values.len());
            assert_eq!(snapshots.len(), count + 1);
            for (n, snapshot) in snapshots.iter().enumerate() {
                assert_eq!(
                    *snapshot,
                    ((start + n) % 2 != 0).then(|| PendingPair::Host(pair(start + n - 1)))
                );
            }
            assert_eq!(pending, snapshots[count]);
            for (i, (v, g)) in values
                .chunks_exact(HEAD_DIM)
                .zip(gates.chunks_exact(HEAD_DIM))
                .enumerate()
            {
                assert_eq!((v.to_vec(), g.to_vec()), pair(512 + i));
            }
        }
    }
}

impl DeepSeek41<'_> {
    fn index_matrix(
        &mut self,
        layer: usize,
        role: &str,
        x: IndexInput<'_>,
        cols: usize,
        rows: usize,
    ) -> io::Result<Vec<f32>> {
        self.gpu
            .index_projection(self.model, &block(layer, role), x, cols, rows)
    }

    #[cfg(feature = "hip")]
    pub(super) fn reserve_index_windows(&mut self) -> io::Result<()> {
        if self.index.is_none()
            || self.context <= 1024
            || std::env::var("HAYASE_INDEX_WINDOW").as_deref() != Ok("1")
        {
            return Ok(());
        }
        for (bank, &layer) in SOURCES[..4].iter().enumerate() {
            let mut norms = self.vector(&block(layer, "attn_compressor_norm.weight"), 512)?;
            norms.extend(self.vector(&block(layer, "indexer.k_norm.weight"), 128)?);
            self.index.as_mut().unwrap().keys[bank].reserve_window(&mut self.gpu, &norms)?;
        }
        Ok(())
    }
    #[cfg(feature = "hip")]
    pub(super) fn restore_pending_pair(&mut self, layer: usize) -> io::Result<()> {
        if let Some(PendingPair::Device(pos)) = self.attention[layer].pending {
            let pair = self.index.as_ref().unwrap().keys[self.bank(layer)]
                .pending_pair(&mut self.gpu, pos)?;
            self.attention[layer].pending = Some(PendingPair::Host(pair));
        }
        Ok(())
    }

    fn compress_batch<'a>(
        &mut self,
        layer: usize,
        start: usize,
        inputs: Range<usize>,
        phase: impl Fn(usize) -> &'a super::RotarySinCos,
        ratio: usize,
        snapshots: Option<&mut Vec<CompressionPending>>,
    ) -> io::Result<Vec<Vec<f32>>> {
        use super::{DIM, HEAD_DIM, apply_rms, sigmoid};
        #[cfg(feature = "hip")]
        if (ratio == 1 || snapshots.is_some())
            && (1..=6).contains(&inputs.len())
            && self.index.as_ref().unwrap().clusters.is_none()
            && self.index.as_ref().unwrap().keys[self.bank(layer)].has_window()
        {
            let bank = &self.index.as_ref().unwrap().keys[self.bank(layer)];
            if let Some(PendingPair::Host((v, g))) = &self.attention[layer].pending {
                bank.seed_pending(&mut self.gpu, start - 1, v, g)?;
            }
            let offset = start % ratio;
            let count = (inputs.len() + offset) / ratio;
            let phases: Vec<_> = (0..count)
                .map(|i| {
                    let prev;
                    let p = if i == 0 && offset != 0 {
                        prev = rotary_sin_cos(start - offset, true, false);
                        &prev
                    } else {
                        phase(i * ratio - offset)
                    };
                    p.map(|(s, c)| [s, c])
                })
                .collect();
            if bank.compress_window(
                &mut self.gpu,
                self.model,
                layer,
                [
                    &block(layer, "attn_compressor_kv.weight"),
                    &block(layer, "attn_compressor_gate.weight"),
                    &block(layer, "indexer.attn_k.weight"),
                ],
                inputs.clone(),
                start,
                ratio,
                &phases,
                super::NORM_EPS,
            )? {
                if ratio == 2 {
                    let journal = snapshots.unwrap();
                    for pos in start..start + inputs.len() {
                        journal.push((pos % 2 == 0).then_some(PendingPair::Device(pos)));
                    }
                    self.attention[layer].pending = journal.last().unwrap().clone();
                }
                self.attention[layer]
                    .compressed
                    .resize_with((start + inputs.len()) / ratio, Vec::new);
                return Ok(Vec::new());
            }
        }
        #[cfg(feature = "hip")]
        self.restore_pending_pair(layer)?;
        let mut latent = self.index_matrix(
            layer,
            "attn_compressor_kv.weight",
            IndexInput::Residual(inputs.clone()),
            DIM,
            HEAD_DIM,
        )?;
        let mut values = if ratio == 2 {
            let mut gates = self.index_matrix(
                layer,
                "attn_compressor_gate.weight",
                IndexInput::Residual(inputs.clone()),
                DIM,
                HEAD_DIM,
            )?;
            if let Some(journal) = snapshots {
                journal_pairs(
                    &mut self.attention[layer].pending,
                    journal,
                    &mut latent,
                    &mut gates,
                );
            }
            let mut combined = Vec::with_capacity(latent.len() / 2);
            for (v, g) in latent
                .chunks_exact(2 * HEAD_DIM)
                .zip(gates.chunks_exact(2 * HEAD_DIM))
            {
                for i in 0..HEAD_DIM {
                    let weight = sigmoid(g[i + HEAD_DIM] - g[i]);
                    combined.push(v[i] * (1. - weight) + v[i + HEAD_DIM] * weight);
                }
            }
            combined
        } else {
            latent
        };
        let norm = self.vector(&block(layer, "attn_compressor_norm.weight"), HEAD_DIM)?;
        for v in values.chunks_exact_mut(HEAD_DIM) {
            apply_rms(&norm, v);
        }
        // A pair spanning two windows rotates at its first position.
        let offset = start % ratio;
        let previous = (offset != 0).then(|| rotary_sin_cos(start - offset, true, false));
        let key_phase = |i: usize| match (i, &previous) {
            (0, Some(prev)) => prev,
            _ => phase(i * ratio - offset),
        };
        if self.context / ratio > TOP {
            let mut keys = self.index_matrix(
                layer,
                "indexer.attn_k.weight",
                IndexInput::Host(&values),
                HEAD_DIM,
                WIDTH,
            )?;
            let norm = self.vector(&block(layer, "indexer.k_norm.weight"), WIDTH)?;
            for (i, key) in keys.chunks_exact_mut(WIDTH).enumerate() {
                apply_rms(&norm, key);
                rotary(key, key_phase(i));
            }
            if layer == CANDIDATE
                && let Some(lists) = &mut self.index.as_mut().unwrap().clusters
            {
                lists.store(start, &keys);
            }
            self.index.as_ref().unwrap().keys[self.bank(layer)].store_batch(
                &mut self.gpu,
                start / ratio,
                &keys,
            )?;
        }
        let mut result = Vec::with_capacity(values.len() / HEAD_DIM);
        for (i, v) in values.chunks_exact_mut(HEAD_DIM).enumerate() {
            rotary(v, key_phase(i));
            result.push(v.to_vec());
        }
        self.attention[layer]
            .compressed
            .resize_with((start + inputs.len()) / ratio, Vec::new);
        Ok(result)
    }

    fn select_batch<'a>(
        &mut self,
        layer: usize,
        start: usize,
        inputs: Range<usize>,
        phase: impl Fn(usize) -> &'a super::RotarySinCos,
        ratio: usize,
    ) -> io::Result<()> {
        use super::{DIM, apply_rms};
        let count = (start + inputs.len()) / ratio;
        let host_low = |this: &mut Self| -> io::Result<Vec<f32>> {
            let mut low = this.index_matrix(
                layer,
                "attn_q_a.weight",
                IndexInput::Residual(inputs.clone()),
                DIM,
                QUERY_RANK,
            )?;
            let norm = this.vector(&block(layer, "attn_q_a_norm.weight"), QUERY_RANK)?;
            for v in low.chunks_exact_mut(QUERY_RANK) {
                apply_rms(&norm, v);
            }
            Ok(low)
        };
        let low = if cfg!(feature = "hip") && inputs.len() <= 6 {
            None
        } else {
            Some(host_low(self)?)
        };
        #[cfg(feature = "hip")]
        let qa = block(layer, "attn_q_a.weight");
        let bank = self.bank(layer);
        let phases: Vec<_> = (0..inputs.len())
            .map(|i| phase(i).map(|(sin, cos)| [sin, cos]))
            .collect();
        let index = self.index.as_mut().unwrap();
        let n = inputs.len();
        #[cfg(feature = "hip")]
        let long = start >= BLOCKS * BLOCK;
        #[cfg(feature = "hip")]
        let compact = long && layer > CANDIDATE;
        #[cfg(feature = "hip")]
        if n <= 6
            && (layer < CANDIDATE
                || start + n <= BLOCKS * BLOCK
                || (long && start % 128 + n <= 128))
            && (!compact
                || (start..start + n).all(|pos| index.slots[pos % index.slots.len()].device_blocks))
            && index.clusters.is_none()
            && index.keys[bank].select_window(
                &mut self.gpu,
                self.model,
                [
                    &qa,
                    &block(layer, "indexer.attn_q_b.weight"),
                    &block(layer, "indexer.proj.weight"),
                ],
                inputs.clone(),
                layer,
                long && layer == CANDIDATE,
                compact,
                start,
                ratio,
                &phases,
                super::NORM_EPS,
            )?
        {
            let len = index.slots.len();
            for pos in start..start + n {
                let slot = &mut index.slots[pos % len];
                slot.device = true;
                slot.device_blocks = long && layer >= CANDIDATE;
                slot.rows.clear();
                slot.blocks.clear();
                slot.candidates.clear();
            }
            return Ok(());
        }
        #[cfg(feature = "hip")]
        if layer > CANDIDATE && start + n > BLOCKS * BLOCK && n <= 6 {
            let len = index.slots.len();
            for pos in start..start + n {
                index.slots[pos % len].restore_blocks(&mut self.gpu, pos)?;
            }
        }
        let mut blocks = Vec::new();
        if layer > CANDIDATE && start >= COMPACT_AFTER {
            let width = if index.clusters.is_some() {
                clusters::PROBES
            } else {
                BLOCKS
            };
            blocks.reserve(n * width);
            for i in 0..n {
                let list = &index.slots[(start + i) % index.slots.len()].blocks;
                if list.len() != width {
                    blocks.clear();
                    break;
                }
                blocks.extend_from_slice(list);
            }
        }
        let mut plan = IndexRows::new(count, &blocks);
        if !blocks.is_empty()
            && let Some(map) = index.map.as_mut()
        {
            plan = plan.stage(&mut self.gpu, map, (start % index.slots.len()) * BLOCKS)?;
        }
        let stride = plan.count(n);
        // Each projection overwrites its entire slice. Keep the high-water mark.
        let size = stride * n;
        if size > index.scores.len() {
            index.scores.resize(size, 0.);
        }
        let pool = self.gpu.shared_cpu_workers();
        let q_b = block(layer, "indexer.attn_q_b.weight");
        let proj = block(layer, "indexer.proj.weight");
        let projected = score_groups(
            &mut index.slots,
            layer,
            start..start + n,
            ratio,
            &mut index.scores[..size],
            pool.as_deref(),
            |range, out| {
                index.keys[bank].projected_scores(
                    &mut self.gpu,
                    (self.model, [&q_b, &proj]),
                    inputs.start + range.start..inputs.start + range.end,
                    match &low {
                        Some(v) => {
                            IndexLow::Host(&v[range.start * QUERY_RANK..range.end * QUERY_RANK])
                        }
                        #[cfg(feature = "hip")]
                        None => IndexLow::Resident {
                            name: &qa,
                            layer,
                            epsilon: super::NORM_EPS,
                        },
                        #[cfg(not(feature = "hip"))]
                        None => unreachable!(),
                    },
                    &phases[range.clone()],
                    (out, plan.group(n, range)),
                )
            },
        )?;
        if !projected {
            let low = match low {
                Some(v) => v,
                None => host_low(self)?,
            };
            let mut q = self.index_matrix(
                layer,
                "indexer.attn_q_b.weight",
                IndexInput::Host(&low),
                QUERY_RANK,
                HEADS * WIDTH,
            )?;
            for (i, query) in q.chunks_exact_mut(HEADS * WIDTH).enumerate() {
                let phases = phase(i);
                for head in query.chunks_exact_mut(WIDTH) {
                    rotary(head, phases);
                }
            }
            let w = self.index_matrix(
                layer,
                "indexer.proj.weight",
                IndexInput::Residual(inputs),
                DIM,
                HEADS,
            )?;
            let scores = self.index.as_ref().unwrap().keys[bank].score_batch(
                &mut self.gpu,
                &q,
                &w,
                IndexRows::new(count, &blocks),
            )?;
            update_batch(
                &mut self.index.as_mut().unwrap().slots,
                layer,
                start,
                ratio,
                &scores[..size],
                stride,
                self.gpu.cpu_workers(),
            );
        }
        self.index.as_mut().unwrap().refine(layer, start, n);
        Ok(())
    }

    pub(super) fn wide_compression<'a>(
        &mut self,
        layer: usize,
        start: usize,
        inputs: Range<usize>,
        phase: impl Fn(usize) -> &'a super::RotarySinCos,
        snapshots: Option<&mut Vec<CompressionPending>>,
        kv_only: bool,
    ) -> io::Result<Vec<super::DeviceCompression>> {
        use super::{ActivationRow, DeviceCompression};
        let ratio = self.ratios[layer] as usize;
        let rows = inputs.len();
        let src = self.sources[layer];
        if ratio == 0
            || (snapshots.is_none()
                && (!start.is_multiple_of(ratio)
                    || !rows.is_multiple_of(ratio)
                    || self.attention[layer].pending.is_some()))
            || self.index.is_none()
            || !source(layer)
        {
            return inputs
                .enumerate()
                .map(|(i, row)| {
                    self.prepare_compression_from(layer, start + i, ActivationRow::Residual(row))
                })
                .collect();
        }
        let mut latents = if src == layer {
            self.compress_batch(layer, start, inputs.clone(), &phase, ratio, snapshots)?
        } else {
            Vec::new()
        }
        .into_iter();
        if !kv_only && (start + rows) / ratio > TOP {
            self.select_batch(layer, start, inputs, phase, ratio)?;
        }
        let index = self.index.as_ref().unwrap();
        let mut result = Vec::with_capacity(rows);
        for pos in start..start + rows {
            let visible = (pos + 1) / ratio;
            let selected =
                (!kv_only && visible > TOP && !index.slots[pos % index.slots.len()].device)
                    .then(|| index.slots[pos % index.slots.len()].rows.clone());
            let appended = if (pos + 1).is_multiple_of(ratio) {
                latents.next()
            } else {
                None
            };
            result.push(DeviceCompression {
                visible,
                selected,
                appended,
            });
        }
        Ok(result)
    }
}
